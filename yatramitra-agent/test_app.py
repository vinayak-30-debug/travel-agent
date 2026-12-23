"""Tests for the web app. Run: python -m pytest -q   (they use the offline stand-in: no key, no network)"""
import importlib, os, pathlib
import pytest
from fastapi.testclient import TestClient

TRIP = dict(origin="Delhi", destination="Jaipur", date="2026-12-17", nights=3, travellers=2, budget=20000)


def load(**env):
    for k in ("GROQ_API_KEY", "ACCESS_CODE", "AGENT_PROVIDER"): os.environ.pop(k, None)
    os.environ["GROQ_API_KEY"] = ""                    # an empty value wins over a .env file on a laptop
    os.environ.update(env)
    import app
    return TestClient(importlib.reload(app).app)


@pytest.fixture
def client():
    return load()


def test_page_and_info(client):
    assert "YatraMitra" in client.get("/").text
    info = client.get("/api/info").json()
    assert info["real_model"] is False and len(info["cities"]) == 10 and info["needs_access_code"] is False


def test_plan_is_checked_and_booked_once(client):
    p = client.post("/api/plan", json=TRIP).json()
    assert p["bookable"] and p["checks"] == {"grounded": True, "problems": [], "arithmetic": True, "within_budget": True}
    assert p["final"]["total"] <= TRIP["budget"] and p["model_calls"] == p["tool_calls"] + 1
    no = client.post("/api/book", json={"plan_id": p["plan_id"], "approve": False}).json()
    assert no["booked"] is False and "NEEDS_CONFIRMATION" in no["message"] and no["bookings_on_record"] == 0
    first = client.post("/api/book", json={"plan_id": p["plan_id"], "approve": True}).json()
    again = client.post("/api/book", json={"plan_id": p["plan_id"], "approve": True}).json()
    assert first["booked"] and not first["duplicate_request"] and again["duplicate_request"] and again["bookings_on_record"] == 1


def test_itinerary_details_come_from_the_travel_data(client):
    p = client.post("/api/plan", json=TRIP).json()
    d = p["details"]
    assert p["trip"] == TRIP and d["transport"]["id"] == p["final"]["transport"]["id"] and d["transport"]["mode"] == "flight"
    assert d["hotel"]["name"] == p["final"]["hotel"]["name"] and 0 <= d["weather"]["rain_prob_pct"] <= 100


def test_budget_too_small_is_an_honest_no(client):
    p = client.post("/api/plan", json=dict(TRIP, budget=5000)).json()
    assert p["final"]["status"] == "over_budget" and p["bookable"] is False
    assert client.post("/api/book", json={"plan_id": p["plan_id"], "approve": True}).status_code == 404


def test_no_red_line_for_the_tab_icon(client):
    assert client.get("/favicon.ico").status_code == 204


def test_bad_input_is_refused(client):
    assert client.post("/api/plan", json=dict(TRIP, destination="Paris")).status_code == 422
    assert client.post("/api/plan", json=dict(TRIP, date="2027-01-05")).status_code == 422
    assert client.post("/api/plan", json=dict(TRIP, nights=40)).status_code == 422


def test_access_code():
    c = load(ACCESS_CODE="chai-2026")
    assert c.get("/api/info").json()["needs_access_code"] is True
    assert c.post("/api/plan", json=TRIP).status_code == 401
    assert c.post("/api/plan", json=TRIP, headers={"X-Access-Code": "chai-2026"}).status_code == 200


def test_real_model_code_path_without_a_key():
    """AGENT_PROVIDER=selftest sends the scripted policy through the code path a real model uses (a Plan that our code checks)."""
    c = load(AGENT_PROVIDER="selftest")
    p = c.post("/api/plan", json=TRIP).json()
    assert p["bookable"] and p["final"]["total"] == 19800


def test_helper_files_match_the_class_code():
    code = pathlib.Path(__file__).resolve().parent.parent / "code"
    if not code.exists(): pytest.skip("only in the course repo")
    for f in ("fw.py", "tools.py", "llm.py", "agent.py", "travel_data.py"):
        assert (code / f).read_bytes() == (pathlib.Path(__file__).parent / f).read_bytes(), f
