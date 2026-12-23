"""The agent loop: decide, act, observe, repeat, with guards. This is the whole 'framework'."""
import json
from llm import parse_request

SYSTEM = ("You are YatraMitra, a travel-planning agent for Indian travellers. Use ONLY tool results for prices and availability. "
          "Prices are in rupees. If the budget cannot be met, say so and give the shortfall. Never book without human confirmation.")

def run_agent(llm, registry, request, max_steps=8, confirm=None, keep_last=None, pin_request=False, system=SYSTEM):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    trace, ctx_chars, final, stop = [], [], None, "max_steps"
    for step in range(1, max_steps + 1):
        if keep_last is None: view = messages
        else:                                   # a crude context window: keep only the last N messages
            head = messages[:2] if pin_request else messages[:1]
            view = head + messages[len(head):][-keep_last:]
        ctx_chars.append(len(json.dumps(view)))
        d = llm.decide(view)
        if "final" in d:
            final, stop = d["final"], "final"; trace.append({"step": step, "thought": d["thought"], "action": None, "ok": True, "obs": "FINAL"}); break
        a = d["action"]
        out = registry.call(a["tool"], a["args"], confirm=confirm)
        obs = out["result"] if out["ok"] else out["error"]
        trace.append({"step": step, "thought": d["thought"], "action": a, "ok": out["ok"], "obs": obs})
        messages.append({"role": "assistant", "content": d["thought"], "tool": a["tool"], "args": a["args"]})
        messages.append({"role": "tool", "tool": a["tool"], "args": a["args"], "ok": out["ok"], "content": obs})
    return {"final": final, "stop": stop, "trace": trace, "model_calls": len(ctx_chars), "tool_calls": sum(1 for t in trace if t["action"]),
            "tool_errors": sum(1 for t in trace if t["action"] and not t["ok"]), "ctx_chars": ctx_chars, "messages": messages}

def verify_plan(final, trace):
    """Grounding check: every price and id in the answer must come from a tool result, and the arithmetic must hold."""
    if not final or final.get("status") not in ("ok", "over_budget"): return []
    seen = {}
    for t in trace:
        if t["action"] and t["ok"] and isinstance(t["obs"], list):
            for row in t["obs"]: seen[row["id"]] = row
    problems = []
    tr, ho = final["transport"], final["hotel"]
    for kind, item, key in (("transport", tr, "price_pp"), ("hotel", ho, "price_per_night")):
        if item["id"] not in seen: problems.append(f"{kind} id {item['id']} was never returned by a tool")
        elif seen[item["id"]][key] != item[key]: problems.append(f"{kind} {item['id']} price {item[key]} differs from tool result {seen[item['id']][key]}")
    return problems

def check_total(final, req):
    return final["total"] == final["transport"]["price_pp"] * req["travellers"] + final["hotel"]["price_per_night"] * req["nights"]
