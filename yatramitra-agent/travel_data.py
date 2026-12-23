"""Generates data/travel.json: a fictional Indian travel market (YatraMitra). All data is synthetic, seed 2026.
Run: python travel_data.py"""
import json, math, pathlib, random
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "data" / "travel.json"
CITIES = {"Delhi": (28.61, 77.21), "Mumbai": (19.08, 72.88), "Bengaluru": (12.97, 77.59), "Chennai": (13.08, 80.27),
          "Hyderabad": (17.39, 78.49), "Kolkata": (22.57, 88.36), "Pune": (18.52, 73.86), "Goa": (15.50, 73.83),
          "Kochi": (9.93, 76.27), "Jaipur": (26.91, 75.79)}
DATES = [f"2026-12-{d}" for d in range(15, 23)]
RAINY = {"Kochi": 45, "Chennai": 40}      # the north-east monsoon; Goa and Mumbai are dry in December
ADJ = ["Royal", "Lotus", "Coastal", "Heritage", "Green", "Sunrise", "Palm", "Pearl", "Maple", "Saffron"]
NOUN = ["Residency", "Inn", "Suites", "Palace", "Retreat", "Stay"]
REVIEWS = ["Clean rooms and helpful staff.", "Good breakfast, slow lift.", "Great location near the market.",
           "Noisy at night but fair price.", "Lovely view, polite staff.", "Wi-Fi was patchy, rooms were fine."]

def km(a, b):
    (la1, lo1), (la2, lo2) = CITIES[a], CITIES[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))

def build():
    r = random.Random(2026)
    flights, trains, hotels, weather = [], [], [], []
    for o in CITIES:
        for d in CITIES:
            if o == d: continue
            dist = km(o, d)
            for date in DATES:
                for k, airline in enumerate(["Nilgiri Air", "Ganga Jet"]):
                    price = int(round((2200 + 3.1 * dist * r.uniform(0.85, 1.3)) / 50) * 50)
                    seats = 0 if r.random() < 0.12 else r.randint(2, 30)
                    flights.append({"id": f"F{len(flights):05d}", "airline": airline, "origin": o, "destination": d, "date": date,
                                    "depart": f"{r.choice([6, 9, 13, 18, 21]):02d}:00", "price_pp": price, "seats": seats})
                if dist < 1800:
                    price = int(round((250 + 0.9 * dist * r.uniform(0.9, 1.15)) / 10) * 10)
                    trains.append({"id": f"T{len(trains):05d}", "name": f"{o}-{d} Express", "origin": o, "destination": d, "date": date,
                                   "class": "3A", "duration_h": round(dist * 1.25 / 55, 1), "price_pp": price,
                                   "seats": 0 if r.random() < 0.15 else r.randint(2, 40)})
    for c in CITIES:
        for i in range(6):
            q = r.uniform(0, 1)
            hotels.append({"id": f"H-{c[:3].upper()}-{i}", "city": c, "name": f"{r.choice(ADJ)} {r.choice(NOUN)}",
                           "price_per_night": int(round((1200 + 7800 * q ** 1.4) / 50) * 50),
                           "rating": round(min(4.9, 3.2 + 1.5 * q + r.uniform(-0.2, 0.2)), 1),
                           "review": r.choice(REVIEWS), "full_dates": r.sample(DATES, r.randint(0, 2))})
        for date in DATES:
            weather.append({"city": c, "date": date, "rain_prob_pct": min(95, int(r.uniform(0, 40) + RAINY.get(c, 5))),
                            "high_c": int(r.uniform(22, 30) if c not in ("Delhi", "Jaipur") else r.uniform(18, 24))})
    db = {"cities": sorted(CITIES), "dates": DATES, "flights": flights, "trains": trains, "hotels": hotels, "weather": weather}
    # --- planted demo conditions (asserted below) ---
    for f in flights:
        if f["origin"] == "Bengaluru" and f["destination"] == "Kochi" and f["date"] == "2026-12-19": f["seats"] = 0
        if f["origin"] == "Pune" and f["destination"] == "Goa" and f["date"] == "2026-12-18" and f["airline"] == "Nilgiri Air": f["seats"] = 12
        if f["origin"] == "Mumbai" and f["destination"] == "Delhi" and f["date"] == "2026-12-20": f["price_pp"] = 5900 if f["airline"] == "Nilgiri Air" else 6400; f["seats"] = 9
    for t in trains:
        if t["origin"] == "Bengaluru" and t["destination"] == "Kochi" and t["date"] == "2026-12-19": t["seats"] = 20
        if t["origin"] == "Mumbai" and t["destination"] == "Delhi" and t["date"] == "2026-12-20": t["seats"] = 20; t["price_pp"] = 1750
    for h in hotels:
        if h["id"] == "H-DEL-0": h.update(price_per_night=7500, rating=4.9, full_dates=[])
        if h["id"] == "H-DEL-1": h.update(price_per_night=2400, rating=4.0, full_dates=[])
        if h["id"] == "H-DEL-2": h.update(price_per_night=1800, rating=3.6, full_dates=[])
        if h["id"] in ("H-GOA-0", "H-GOA-1", "H-KOC-0", "H-KOC-1"): h["full_dates"] = []
    ok = [f for f in flights if f["origin"] == "Pune" and f["destination"] == "Goa" and f["date"] == "2026-12-18" and f["seats"] > 0]
    assert ok and not any(f["seats"] for f in flights if (f["origin"], f["destination"], f["date"]) == ("Bengaluru", "Kochi", "2026-12-19"))
    return db

if __name__ == "__main__":
    db = build()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(db), encoding="utf-8")
    print("=== Synthetic YatraMitra market written ===")
    print(f"cities {len(db['cities'])}, flights {len(db['flights'])}, trains {len(db['trains'])}, hotels {len(db['hotels'])}, weather rows {len(db['weather'])}")
    print(f"flights sold out: {sum(f['seats'] == 0 for f in db['flights'])} of {len(db['flights'])} ({100 * sum(f['seats'] == 0 for f in db['flights']) / len(db['flights']):.1f}%)")
