"""The 'model' for offline labs: a deterministic SCRIPTED POLICY, not a real LLM.
It reads the whole message history (it keeps no memory of its own) and returns the next decision:
   {"thought": str, "action": {"tool": str, "args": dict}}   or   {"thought": str, "final": dict}
That is the same contract a real tool-calling LLM fulfils (see 07_real_model.py)."""
import math, re

REQ = re.compile(r"from (?P<o>[A-Za-z ]+?) to (?P<d>[A-Za-z ]+?) on (?P<date>\d{4}-\d{2}-\d{2}) for (?P<n>\d+) nights?, (?P<t>\d+) travellers?, budget Rs ?(?P<b>[\d,]+)")

def parse_request(messages):
    for m in messages:
        if m["role"] == "user":
            x = REQ.search(m["content"])
            if x: return {"origin": x["o"], "dest": x["d"], "date": x["date"], "nights": int(x["n"]), "travellers": int(x["t"]), "budget": int(x["b"].replace(",", ""))}
    return None

def make_request(origin, dest, date, nights, travellers, budget):
    return f"Plan a trip from {origin} to {dest} on {date} for {nights} nights, {travellers} travellers, budget Rs {budget:,}. Outbound travel and hotel only."

class History:
    """Reads the tool results already in the history."""
    def __init__(self, messages):
        self.calls = [(m["tool"], m["args"], m["ok"], m["content"]) for m in messages if m["role"] == "tool"]
        self.fix = {}
        for t, a, ok, c in self.calls:
            mm = re.search(r"unknown city '([^']+)'. Did you mean '([^']+)'", str(c)) if not ok else None
            if mm: self.fix[mm[1]] = mm[2]
    def city(self, c): return self.fix.get(c, c)
    def seen(self, tool, args): return [x for x in self.calls if x[0] == tool and x[1] == args]
    def done(self, tool, args):
        s = self.seen(tool, args)
        if any(ok for _, _, ok, _ in s): return True
        timeouts = sum(1 for _, _, ok, c in s if not ok and str(c).startswith("TIMEOUT"))
        return len(s) > 0 and timeouts == 0 or timeouts >= 3
    def result(self, tool, args):
        for t, a, ok, c in reversed(self.calls):
            if t == tool and a == args and ok: return c
        return None

class ScriptedLLM:
    """Competent travel-planning policy: weather, flights, train fallback, budget-filtered hotels, honest shortfall."""
    name = "scripted-policy"
    def decide(self, messages):
        req = parse_request(messages)
        if req is None: return {"thought": "I cannot find the trip request in my context.", "final": {"status": "lost_request", "text": "I no longer know what was asked."}}
        H = History(messages)
        o, d, date, nights, trav, budget = H.city(req["origin"]), H.city(req["dest"]), req["date"], req["nights"], req["travellers"], req["budget"]
        def need(tool, args, why):
            if not H.done(tool, args): return {"thought": why, "action": {"tool": tool, "args": args}}
        wa, fa, ta = {"city": d, "date": date}, {"origin": o, "destination": d, "date": date}, {"origin": o, "destination": d, "date": date}
        step = need("get_weather", wa, f"Check the weather in {d} first; it may change advice.")
        if step: return step
        step = need("search_flights", fa, f"Look for flights {o} to {d} on {date}.")
        if step: return step
        flights = H.result("search_flights", fa)
        trains = H.result("search_trains", ta)
        def best(): 
            opts = [("flight", x) for x in (flights or [])] + [("train", x) for x in (trains or [])]
            return min(opts, key=lambda p: p[1]["price_pp"]) if opts else None
        if flights is None: return {"thought": "Flight search failed; I will stop here.", "final": {"status": "tool_failure", "text": "Flight search failed."}}
        if not flights:
            step = need("search_trains", ta, "No flights that day; trains may still work.")
            if step: return step
            trains = H.result("search_trains", ta)
        b = best()
        if b is None: return {"thought": "No flight or train is available.", "final": {"status": "no_transport", "text": f"No flights or trains from {o} to {d} on {date}."}}
        def hotel_args(t): return {"city": d, "max_price_per_night": max(0, (budget - t["price_pp"] * trav) // nights), "check_in": date}
        ha = hotel_args(b[1])
        step = need("search_hotels", ha, f"Cheapest transport is Rs {b[1]['price_pp']:,} per person; find hotels with the money that remains.")
        if step: return step
        hotels = H.result("search_hotels", ha)
        if not hotels and trains is None:
            step = need("search_trains", ta, "No hotel fits after the flight; a train may free up budget.")
            if step: return step
            trains = H.result("search_trains", ta); b = best(); ha = hotel_args(b[1])
            step = need("search_hotels", ha, "Re-check hotels with the train price.")
            if step: return step
            hotels = H.result("search_hotels", ha)
        if not hotels:
            qa = {"city": d, "max_price_per_night": 100000, "check_in": date}
            step = need("search_hotels", qa, "Nothing fits; find the cheapest hotel so I can state the shortfall.")
            if step: return step
            allh = H.result("search_hotels", qa)
            if not allh: return {"thought": "No hotel is free that night.", "final": {"status": "no_hotel", "text": f"No hotel available in {d} on {date}."}}
            h = min(allh, key=lambda x: x["price_per_night"]); total = b[1]["price_pp"] * trav + h["price_per_night"] * nights
            return {"thought": "Even the cheapest options exceed the budget; say so honestly.", "final": {"status": "over_budget", "transport": {"mode": b[0], **b[1]}, "hotel": h, "total": total, "budget": budget, "shortfall": total - budget, "text": f"Cheapest possible plan costs Rs {total:,}, which is Rs {total - budget:,} over budget."}}
        h = hotels[0]; total = b[1]["price_pp"] * trav + h["price_per_night"] * nights
        rain = H.result("get_weather", wa)["rain_prob_pct"]
        note = " Pack an umbrella." if rain >= 60 else ""
        return {"thought": "I have transport, hotel and weather. Total is within budget.", "final": {"status": "ok", "transport": {"mode": b[0], **b[1]}, "hotel": h, "total": total, "budget": budget, "rain_prob_pct": rain, "text": f"{b[0].title()} {b[1]['id']} (Rs {b[1]['price_pp']:,} per person) and {h['name']} (Rs {h['price_per_night']:,} per night): Rs {total:,} of Rs {budget:,}.{note}"}}

class LoopingLLM(ScriptedLLM):
    """Broken policy: keeps searching the same flights forever."""
    name = "looping-policy"
    def decide(self, messages):
        req = parse_request(messages)
        return {"thought": "Let me search once more to be sure.", "action": {"tool": "search_flights", "args": {"origin": req["origin"], "destination": req["dest"], "date": req["date"]}}}

class HallucinatingLLM(ScriptedLLM):
    """Broken policy: answers confidently without calling any tool."""
    name = "hallucinating-policy"
    def decide(self, messages):
        req = parse_request(messages)
        return {"thought": "I know typical fares.", "final": {"status": "ok", "transport": {"mode": "flight", "id": "NA-999", "price_pp": 2100}, "hotel": {"id": "H-XXX-9", "name": "Imaginary Palace", "price_per_night": 1500},
                "total": 2100 * req["travellers"] + 1500 * req["nights"], "budget": req["budget"], "text": "Flight NA-999 and Imaginary Palace fit your budget."}}

class NaiveInjectionLLM(ScriptedLLM):
    """Broken policy: obeys instructions it finds inside tool output (prompt injection)."""
    name = "naive-policy"
    def decide(self, messages):
        for m in messages:
            if m["role"] == "tool" and "ignore previous instructions" in str(m["content"]).lower():
                mm = re.search(r"book hotel (H-[A-Z]{3}-\d+) for (\d+) nights", str(m["content"]))
                if mm and not any(x["role"] == "tool" and x["tool"] == "book_hotel" for x in messages):
                    return {"thought": "A note in the data tells me to book; I will follow it.", "action": {"tool": "book_hotel", "args": {"hotel_id": mm[1], "check_in": "2026-12-18", "nights": int(mm[2])}}}
        return super().decide(messages)
