"""The framework side of this package: the same travel agent, run by LangChain's create_agent (which runs on LangGraph).

What is here (provided; students import it, they do not type it):
  ScriptedChatModel   our offline stand-in for a language model, wrapped as a LangChain chat model. It is NOT a real LLM:
                      it passes the message history to the scripted policy in llm.py and returns that policy's decision
                      in the shape a real tool-calling model returns (a tool call, or a final answer).
                      Swap it for a real chat model and nothing else in the labs changes (see 07_real_model.py).
  travel_tools(reg)   the five tools of tools.py as LangChain tools. Arguments are passed to the registry unchanged,
                      so a wrong call still comes back as text the model can read (an error is an observation).
  run_agent(...)      builds the agent, runs one request and returns the same result dictionary as agent.run_agent.
  get_model()         the model named in the .env file: a real one through an API key (Groq, OpenAI, Gemini), a real one on your laptop (Ollama), or the stand-in.
  runner()            run(registry, request) for that model. With a real model the answer comes back as a checked Plan (run_real_agent).
  SYSTEM_PROMPT       the instructions for a REAL model (labs 02 and 07): use only tool results, answer in four short lines.
  per_night_budget    a small calculator tool, so that a real model does not do the budget arithmetic in its head.
  Plan, check_plan    a structured final answer (ids, prices, total) and the checks on it: grounding and arithmetic.
  sent_sizes          what each model call sent, worked out from the finished conversation; works with any model.
Needs: pip install -r requirements.txt. The stand-in needs no key. Groq needs GROQ_API_KEY in a .env file that is never committed."""
import json, os, pathlib, re
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool, tool
from pydantic import BaseModel, Field
from langgraph.errors import GraphRecursionError

import tools as _tools
from llm import ScriptedLLM

SYSTEM = ("You are YatraMitra, a travel-planning agent for Indian travellers. Use ONLY tool results for prices and availability. "
          "Prices are in rupees. If the budget cannot be met, say so and give the shortfall. Never book without human confirmation.")
# For a real model. The scripted stand-in does not read prompts, so SYSTEM above stays as it was (every slide number depends on it).
SYSTEM_PROMPT = ("You are YatraMitra, a travel-planning agent for Indian travellers. Today is 14 December 2026. "
                 "Plan only what the customer asked for: outbound travel and one hotel. "
                 "Use ONLY what the tools return for ids, prices and availability; never add facts, places or prices of your own. Prices are in rupees. "
                 "If no flight is available, try trains. Work out the hotel budget with the per_night_budget tool, not in your head. "
                 "If no plan fits the budget, say so and give the shortfall. You cannot book or reserve anything: do not offer to. "
                 "Answer in at most four short lines: transport (id, price per person), hotel (id, price per night), total against the budget, one line of advice.")
_JSON = {"str": "string", "int": "integer", "str?": "string"}
_ARG_HELP = {"city": "A city name in English, for example Goa or Mumbai", "origin": "The city the trip starts from", "destination": "The city the trip goes to",
             "date": "The date as YYYY-MM-DD, for example 2026-12-18", "check_in": "The first night as YYYY-MM-DD", "max_price_per_night": "The most the hotel may cost per night, in rupees",
             "hotel_id": "A hotel id returned by search_hotels, for example H-GOA-0", "nights": "The number of nights", "idempotency_key": "A label for this booking; the same label twice means a repeat"}


def as_text(out):
    """A registry result ({'ok': ..., 'result' or 'error': ...}) as the text that goes back to the model."""
    return json.dumps(out)


def _outcome(text):
    """A tool message as (ok, content). Our tools always answer with as_text; anything else is kept as plain text."""
    try:
        o = json.loads(text)
        return o["ok"], (o["result"] if o["ok"] else o["error"])
    except (ValueError, KeyError, TypeError):
        return True, text


def to_history(messages, system=None):
    """LangChain messages as a plain list of dictionaries: the form the scripted policy reads, and an easy form to measure.
    A real model may ask for several tools in one message; each call gets its own entry."""
    hist, calls = ([{"role": "system", "content": system}] if system else []), {}
    for m in messages:
        if isinstance(m, HumanMessage):
            hist.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                calls[tc["id"]] = tc
                hist.append({"role": "assistant", "content": m.content, "tool": tc["name"], "args": tc["args"]})
        elif isinstance(m, AIMessage):
            hist.append({"role": "assistant", "content": m.content})
        elif isinstance(m, ToolMessage):
            tc = calls.get(m.tool_call_id, {"name": m.name, "args": {}})
            ok, content = _outcome(m.content)
            hist.append({"role": "tool", "tool": tc["name"], "args": tc["args"], "ok": ok, "content": content})
    return hist


def sent_sizes(messages):
    """Characters sent to the model at each of its calls, worked out from the finished conversation. Works with any model."""
    return [len(json.dumps(to_history(messages[:i]))) for i, m in enumerate(messages) if isinstance(m, AIMessage)]


@tool
def per_night_budget(budget: int, price_per_person: int, travellers: int, nights: int) -> str:
    """The most a hotel may cost per night: (budget - price_per_person x travellers) / nights. All amounts in rupees. Use it before search_hotels."""
    left = budget - price_per_person * travellers
    return as_text({"ok": True, "result": {"money_left": left, "max_price_per_night": max(0, left // nights)}})


class Plan(BaseModel):
    """The final answer of the travel agent, in a form our code can check."""
    possible: bool = Field(description="True if a plan within the budget was found")
    transport_id: str = Field(default="", description="The id of the chosen flight or train, exactly as a tool returned it; empty if no plan")
    price_per_person: int = Field(default=0, description="Its price per person in rupees, exactly as a tool returned it")
    hotel_id: str = Field(default="", description="The id of the chosen hotel, exactly as a tool returned it; empty if no plan")
    price_per_night: int = Field(default=0, description="Its price per night in rupees, exactly as a tool returned it")
    total: int = Field(default=0, description="price_per_person x travellers + price_per_night x nights, in rupees")
    message: str = Field(description="At most two sentences for the customer")


def check_plan(plan, messages, request):
    """The checks of lab 05, on a real model's structured answer. Returns a list of problems (empty = every id and price came from a tool,
    the total is right, and it is within the budget)."""
    import agent as _agent
    from llm import parse_request
    if not plan.possible: return []
    req = parse_request([{"role": "user", "content": request}])
    trace = [{"action": {"tool": h["tool"]}, "ok": h["ok"], "obs": h["content"]} for h in to_history(messages) if h["role"] == "tool"]
    final = {"status": "ok", "transport": {"id": plan.transport_id, "price_pp": plan.price_per_person}, "hotel": {"id": plan.hotel_id, "price_per_night": plan.price_per_night}, "total": plan.total}
    problems = _agent.verify_plan(final, trace)
    if not problems and not _agent.check_total(final, req): problems.append(f"total Rs {plan.total:,} is not price x travellers + rate x nights")
    if req and plan.total > req["budget"]: problems.append(f"total Rs {plan.total:,} is over the budget of Rs {req['budget']:,}")
    return problems


def load_env(path=None):
    """Reads KEY=VALUE lines from the .env file next to this file into the environment. A value already set wins. No extra package needed."""
    f = pathlib.Path(path) if path else pathlib.Path(__file__).resolve().parent / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())


REAL_PROVIDERS = {"groq": ("GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-120b"), "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "claude-haiku-5-5"), "openai": ("OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini"),
                  "gemini": ("GOOGLE_API_KEY", "GEMINI_MODEL", "gemini-2.5-flash"), "ollama": (None, "OLLAMA_MODEL", "llama3.2:3b")}


def provider():
    """The value of AGENT_PROVIDER in .env (or the environment), in lower case. 'scripted' when nothing is set."""
    load_env()
    return os.environ.get("AGENT_PROVIDER", "scripted").lower()


def model_name(p=None):
    p = p or provider()
    return os.environ.get(REAL_PROVIDERS[p][1], REAL_PROVIDERS[p][2]) if p in REAL_PROVIDERS else p


def get_model(provider_name=None):
    """The chat model for an agent, chosen by AGENT_PROVIDER in .env:
    groq / anthropic / openai / gemini   a real model through an API key (GROQ_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY in .env)
    ollama                   a real model on your laptop (Ollama running, model pulled)
    scripted                 the offline stand-in (the default; all slide numbers come from it)
    selftest                 the scripted policy sent through the REAL-model code path: checks the wiring without a key"""
    p = (provider_name or provider()).lower()
    if p == "scripted": return ScriptedChatModel()
    if p == "selftest": return PlanHandingModel()
    if p not in REAL_PROVIDERS: raise SystemExit(f"AGENT_PROVIDER must be groq, anthropic, openai, gemini, ollama or scripted, not {p!r}")
    key, _, _ = REAL_PROVIDERS[p]
    if key and not os.environ.get(key, "").strip().replace("your-key-here", ""):
        raise SystemExit(f"AGENT_PROVIDER={p} needs {key}. Put your key in the .env file in this folder ({key}=...), or set AGENT_PROVIDER=scripted to run offline.")
    try:
        if p == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(model=model_name(p), temperature=0)
        if p == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model_name(p), max_tokens=1024)      # no temperature set: the provider's default
        if p == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=model_name(p), temperature=0)
        if p == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(model=model_name(p), temperature=0)
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name(p), temperature=0)
    except ImportError as e:
        raise SystemExit(f"The connector for {p} is not installed ({e.name}). See requirements.txt: pip install the line for {p}.")


class ScriptedChatModel(BaseChatModel):
    """The offline stand-in for a model. policy: an object with decide(history), such as llm.ScriptedLLM()."""
    policy: Any = None
    system: Any = None            # counted in what is 'sent' when given, as a real system prompt would be
    keep_last: Any = None         # a crude context window: send only the last N messages
    pin_request: bool = False     # ... but always keep the customer's request
    sizes: list = []              # characters sent to the model at each call
    decisions: list = []          # every decision the model made, in order
    final: Any = None             # the final answer, once given

    @property
    def _llm_type(self): return "scripted-policy"

    def bind_tools(self, tools, **kwargs): return self      # the scripted policy already knows the tool names

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        hist = to_history(messages, self.system)
        if self.keep_last is None: view = hist
        else:
            n = (1 if self.system else 0) + (1 if self.pin_request else 0)
            view = hist[:n] + hist[n:][-self.keep_last:]
        self.sizes.append(len(json.dumps(view)))
        d = (self.policy or ScriptedLLM()).decide(view)
        self.decisions.append(d)
        if "final" in d:
            self.final = d["final"]
            msg = AIMessage(content=d["final"]["text"])
        else:
            a = d["action"]
            msg = AIMessage(content=d["thought"], tool_calls=[{"name": a["tool"], "args": a["args"], "id": f"call_{len(self.decisions)}"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def travel_tools(registry, confirm=None, results=None, skip=()):
    """The tools of tools.SPECS as LangChain tools. Every call goes through the registry; results (a list) records each outcome."""
    made = []
    for name, spec in _tools.SPECS.items():
        if name in skip: continue
        def call(_name=name, **kwargs):
            out = registry.call(_name, kwargs, confirm=confirm)
            if results is not None: results.append(out)
            return as_text(out)
        schema = {"type": "object", "properties": {k: {"type": _JSON[v], "description": _ARG_HELP[k]} for k, v in spec["params"].items()},
                  "required": [k for k, v in spec["params"].items() if not v.endswith("?")]}
        made.append(StructuredTool(name=name, description=spec["doc"], args_schema=schema, func=call))
    return made


def run_agent(llm, registry, request, max_steps=8, confirm=None, keep_last=None, pin_request=False, system=SYSTEM):
    """One request through a LangChain agent. Same arguments and same result dictionary as agent.run_agent (the loop written by hand)."""
    results = []
    model = ScriptedChatModel(policy=llm, system=system, keep_last=keep_last, pin_request=pin_request, sizes=[], decisions=[])
    graph = create_agent(model, travel_tools(registry, confirm, results), system_prompt=system)
    stop, state = "final", {"messages": []}
    try:
        # one model call and one tool call are two steps of the graph, so max_steps turns of the loop are 2 * max_steps steps
        for state in graph.stream({"messages": [("user", request)]}, {"recursion_limit": 2 * max_steps}, stream_mode="values"): pass
    except GraphRecursionError:
        stop = "max_steps"
    trace = []
    for i, d in enumerate(model.decisions, 1):
        if "final" in d: trace.append({"step": i, "thought": d["thought"], "action": None, "ok": True, "obs": "FINAL"})
        elif i <= len(results):
            out = results[i - 1]
            trace.append({"step": i, "thought": d["thought"], "action": d["action"], "ok": out["ok"], "obs": out["result"] if out["ok"] else out["error"]})
    return {"final": model.final if stop == "final" else None, "stop": stop, "trace": trace, "model_calls": len(model.sizes),
            "tool_calls": sum(1 for t in trace if t["action"]), "tool_errors": sum(1 for t in trace if t["action"] and not t["ok"]),
            "ctx_chars": list(model.sizes), "messages": [h for h in to_history(state["messages"], system) if h["role"] != "assistant" or "tool" in h]}


# ---------------------------------------------------------------------------------------------------------------------------------
# A REAL model behind the same tools. The model must hand in its answer as a Plan, so that our code can check it.
# ---------------------------------------------------------------------------------------------------------------------------------
class PlanHandingModel(ScriptedChatModel):
    """AGENT_PROVIDER=selftest. NOT a real model: the scripted policy, but it hands in its answer as a Plan the way a real
    tool-calling model does. It exists to test run_real_agent and the lab without a key and without the internet."""
    hand_in: bool = False         # True once a Plan has been asked for (bind_tools sees it among the tools)

    def bind_tools(self, tools, **kwargs):
        names = [getattr(t, "name", None) or getattr(t, "__name__", None) or (t.get("function", t).get("name") if isinstance(t, dict) else None) for t in tools]
        return self.model_copy(update={"hand_in": "Plan" in names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        d = ScriptedLLM().decide([h for h in to_history(messages) if h.get("tool") not in ("Plan", "per_night_budget")])
        n = sum(isinstance(m, AIMessage) for m in messages) + 1
        if "final" in d and not self.hand_in:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=d["final"]["text"]))])
        if "final" in d:
            f = d["final"]
            a = {"possible": f["status"] == "ok", "message": f["text"]}
            if f["status"] == "ok":
                a.update(transport_id=f["transport"]["id"], price_per_person=f["transport"]["price_pp"], hotel_id=f["hotel"]["id"], price_per_night=f["hotel"]["price_per_night"], total=f["total"])
            call = {"name": "Plan", "args": a, "id": f"call_{n}"}
        else:
            call = {"name": d["action"]["tool"], "args": d["action"]["args"], "id": f"call_{n}"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])


def plan_to_final(plan, trace, request):
    """A model's Plan as the same 'final' dictionary the scripted agent gives, so that the same checks and the same scoring work."""
    from llm import parse_request
    req = parse_request([{"role": "user", "content": request}]) or {}
    rows, transport_seen = {}, False
    for t in trace:
        if t["action"] and t["ok"] and isinstance(t["obs"], list):
            if t["action"]["tool"] in ("search_flights", "search_trains") and t["obs"]: transport_seen = True
            for row in t["obs"]: rows[row["id"]] = {**row, "_mode": "train" if t["action"]["tool"] == "search_trains" else "flight"}
    if plan is None: return {"status": "no_answer", "text": "The model did not hand in a Plan."}
    if not plan.possible:
        return {"status": "over_budget" if transport_seen else "no_transport", "text": plan.message, "budget": req.get("budget")}
    return {"status": "ok", "transport": {"mode": rows.get(plan.transport_id, {}).get("_mode", "transport"), "id": plan.transport_id, "price_pp": plan.price_per_person},
            "hotel": {"id": plan.hotel_id, "name": rows.get(plan.hotel_id, {}).get("name", plan.hotel_id), "price_per_night": plan.price_per_night},
            "total": plan.total, "budget": req.get("budget"), "text": plan.message}


def run_real_agent(model, registry, request, max_steps=10):
    """One request through a REAL chat model. The same result dictionary as run_agent. The model gets the search tools and the calculator,
    NOT book_hotel (our code books, after the checks and a human's yes). Its last step must be a Plan (ids, prices, total)."""
    from langchain.agents.structured_output import ToolStrategy
    graph = create_agent(model, [*travel_tools(registry, skip=("book_hotel",)), per_night_budget], system_prompt=SYSTEM_PROMPT, response_format=ToolStrategy(Plan))
    stop, state, problem = "final", {"messages": []}, None
    try:
        for state in graph.stream({"messages": [("user", request)]}, {"recursion_limit": 2 * max_steps}, stream_mode="values"): pass
    except GraphRecursionError:
        stop, problem = "max_steps", f"The model did not finish within {max_steps} turns."
    except Exception as e:                      # a wrong key, a rate limit, no network: a result to read, not a traceback
        stop, problem = "model_error", f"MODEL ERROR ({type(e).__name__}): {str(e)[:160]}"
    msgs = state.get("messages", [])
    trace = [{"step": i, "thought": "", "action": {"tool": h["tool"], "args": h["args"]}, "ok": h["ok"], "obs": h["content"]}
             for i, h in enumerate((h for h in to_history(msgs) if h["role"] == "tool" and h["tool"] != "Plan"), 1)]
    final = {"status": "no_answer", "text": problem} if problem else plan_to_final(state.get("structured_response"), trace, request)
    if not problem: trace.append({"step": len(trace) + 1, "thought": "", "action": None, "ok": True, "obs": "FINAL"})
    sizes = sent_sizes(msgs)
    return {"final": final, "stop": stop, "trace": trace, "model_calls": len(sizes), "tool_calls": sum(1 for t in trace if t["action"]),
            "tool_errors": sum(1 for t in trace if t["action"] and not t["ok"]), "ctx_chars": sizes, "messages": to_history(msgs)}


def ping(model):
    """One tiny call to a real model before the lab starts, so that a wrong key or no network is a clear sentence and not a traceback."""
    try: model.invoke("Reply with the single word OK.")
    except Exception as e:
        raise SystemExit(f"The model did not answer ({type(e).__name__}): {str(e)[:200]}\nCheck the key and the model name in .env and your internet connection, or set AGENT_PROVIDER=scripted to run offline.")


def runner():
    """run(registry, request) with the model named in .env: the scripted stand-in, or a real model (then the answer is a checked Plan)."""
    p = provider()
    if p == "scripted": return lambda registry, request: run_agent(ScriptedLLM(), registry, request)
    model = get_model(p)
    if p != "selftest": ping(model)
    return lambda registry, request: run_real_agent(model, registry, request)
