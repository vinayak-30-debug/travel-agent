"""Tools for the YatraMitra travel agent, plus a Registry that validates every call and returns errors as data."""
import difflib, json, pathlib, re
DATA = pathlib.Path(__file__).resolve().parent / "data" / "travel.json"
ALIASES = {"bombay": "Mumbai", "bangalore": "Bengaluru", "madras": "Chennai", "calcutta": "Kolkata", "new delhi": "Delhi", "panaji": "Goa", "cochin": "Kochi"}

class World:
    """The 'outside world': data, bookings made so far, and optional flaky behaviour for testing."""
    def __init__(self, db=None, flaky=None):
        self.db = db if db is not None else json.loads(DATA.read_text(encoding="utf-8"))
        self.bookings = []
        self.fail_next = dict(flaky or {})        # {"search_flights": 2} -> first 2 calls time out
        self.log = []                             # every call that reached a tool function

def _city(world, name):
    if name in world.db["cities"]: return name
    guess = ALIASES.get(name.strip().lower()) or (difflib.get_close_matches(name, world.db["cities"], 1, 0.6) or [None])[0]
    hint = f" Did you mean '{guess}'?" if guess else ""
    raise ValueError(f"unknown city '{name}'.{hint} Valid cities: {', '.join(world.db['cities'])}")

def _date(world, date):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date): raise ValueError(f"date '{date}' must look like 2026-12-18")
    if date not in world.db["dates"]: raise ValueError(f"no data for {date}; valid dates are {world.db['dates'][0]} to {world.db['dates'][-1]}")
    return date

def search_flights(w, origin, destination, date):
    o, d, dt = _city(w, origin), _city(w, destination), _date(w, date)
    return [{"id": f["id"], "airline": f["airline"], "depart": f["depart"], "price_pp": f["price_pp"], "seats": f["seats"]}
            for f in w.db["flights"] if (f["origin"], f["destination"], f["date"]) == (o, d, dt) and f["seats"] > 0]

def search_trains(w, origin, destination, date):
    o, d, dt = _city(w, origin), _city(w, destination), _date(w, date)
    return [{"id": t["id"], "name": t["name"], "class": t["class"], "duration_h": t["duration_h"], "price_pp": t["price_pp"], "seats": t["seats"]}
            for t in w.db["trains"] if (t["origin"], t["destination"], t["date"]) == (o, d, dt) and t["seats"] > 0]

def search_hotels(w, city, max_price_per_night, check_in):
    c, dt = _city(w, city), _date(w, check_in)
    rows = [{"id": h["id"], "name": h["name"], "price_per_night": h["price_per_night"], "rating": h["rating"], "review": h["review"]}
            for h in w.db["hotels"] if h["city"] == c and h["price_per_night"] <= max_price_per_night and dt not in h["full_dates"]]
    return sorted(rows, key=lambda h: (-h["rating"], h["price_per_night"]))

def get_weather(w, city, date):
    c, dt = _city(w, city), _date(w, date)
    row = next(x for x in w.db["weather"] if x["city"] == c and x["date"] == dt)
    return {"rain_prob_pct": row["rain_prob_pct"], "high_c": row["high_c"]}

def book_hotel(w, hotel_id, check_in, nights, idempotency_key=""):
    h = next((x for x in w.db["hotels"] if x["id"] == hotel_id), None)
    if h is None: raise ValueError(f"unknown hotel id '{hotel_id}'")
    if idempotency_key:
        for b in w.bookings:
            if b["key"] == idempotency_key: return {**b["data"], "duplicate_request": True}
    data = {"booking_id": f"BK{len(w.bookings) + 1:04d}", "hotel": h["name"], "nights": nights, "total_rs": h["price_per_night"] * nights}
    w.bookings.append({"key": idempotency_key, "data": data})
    return data

SPECS = {
    "get_weather": dict(fn=get_weather, params={"city": "str", "date": "str"}, side_effect=False, doc="Rain chance (percent) and high temperature for a city on a date (YYYY-MM-DD)."),
    "search_flights": dict(fn=search_flights, params={"origin": "str", "destination": "str", "date": "str"}, side_effect=False, doc="Available flights with price per person in rupees. An empty list means none available."),
    "search_trains": dict(fn=search_trains, params={"origin": "str", "destination": "str", "date": "str"}, side_effect=False, doc="Available trains (3A class) with price per person in rupees. An empty list means none."),
    "search_hotels": dict(fn=search_hotels, params={"city": "str", "max_price_per_night": "int", "check_in": "str"}, side_effect=False, doc="Hotels at or under a price per night in rupees, best rated first."),
    "book_hotel": dict(fn=book_hotel, params={"hotel_id": "str", "check_in": "str", "nights": "int", "idempotency_key": "str?"}, side_effect=True, doc="BOOKS a hotel and charges money. Needs human confirmation."),
}
PY = {"str": str, "int": int}

class Registry:
    def __init__(self, world, specs=None):
        self.w, self.specs = world, specs or SPECS
    def describe(self):
        return [{"name": n, "description": s["doc"], "params": s["params"], "side_effect": s["side_effect"]} for n, s in self.specs.items()]
    def call(self, name, args, confirm=None):
        """Always returns {'ok': bool, 'result'|'error': ...}. Never raises: the model must SEE its mistakes."""
        if name not in self.specs: return {"ok": False, "error": f"unknown tool '{name}'. Available tools: {', '.join(self.specs)}"}
        s = self.specs[name]
        if not isinstance(args, dict): return {"ok": False, "error": "arguments must be a JSON object"}
        req = {k for k, t in s["params"].items() if not t.endswith("?")}
        miss, extra = sorted(req - set(args)), sorted(set(args) - set(s["params"]))
        if miss or extra: return {"ok": False, "error": f"bad arguments for {name}: missing {miss}, unexpected {extra}"}
        for k, v in args.items():
            t = PY[s["params"][k].rstrip("?")]
            if not isinstance(v, t) or isinstance(v, bool): return {"ok": False, "error": f"argument '{k}' must be {t.__name__}, got {type(v).__name__} {v!r}"}
        if s["side_effect"] and not (confirm and confirm(name, args)):
            return {"ok": False, "error": f"NEEDS_CONFIRMATION: {name} changes the real world; a human must approve this call"}
        if self.w.fail_next.get(name, 0) > 0:
            self.w.fail_next[name] -= 1
            return {"ok": False, "error": f"TIMEOUT: {name} did not respond; a retry may succeed"}
        self.w.log.append((name, dict(args)))
        try: return {"ok": True, "result": s["fn"](self.w, **args)}
        except ValueError as e: return {"ok": False, "error": str(e)}
        except Exception as e: return {"ok": False, "error": f"{type(e).__name__}: {e} (tool bug, not your mistake)"}
