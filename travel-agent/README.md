# YatraMitra travel agent on the web

The travel agent from the AI Agents Fundamentals class, behind a small FastAPI service with one web page in front of it. You deploy it yourself on Render.
**YatraMitra is fictional. All travel data is synthetic (made by `travel_data.py`, seed 2026). Nothing is really booked.**

Follow the step-by-step guide: `student/Lab-Guide_Deploy-Agent-on-Render.pdf` in the course material.

## Run it on your laptop (Python 3.10+)
```
pip install -r requirements.txt
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## Deploy it on Render (a Web Service)
| Setting | Value |
|---|---|
| Language | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/health` |

## Which model runs the agent
Settings are environment variables: a `.env` file on your laptop (copy `.env.example`), the **Environment** page on Render.

| Variable | Meaning |
|---|---|
| `GROQ_API_KEY` | With a key the agent runs on a REAL model through Groq. Without one, the offline scripted stand-in runs (NOT a real LLM), so the app always works. |
| `GROQ_MODEL` | Which Groq model (it must support tool calling). Default `openai/gpt-oss-120b`. |
| `ACCESS_CODE` | If set, the page asks for this code before it runs the agent. Set one whenever a real key is in use: every run spends your quota. |
| `MAX_PLANS_PER_MINUTE` | With a real model: the most plans the whole app makes in a minute. Default 6. |

The badge at the top of the page says which model is running. A wrong key does not crash the app: it falls back to the stand-in and says why.

## Files
| File | Role |
|---|---|
| `app.py` | the API: `/api/plan` runs the agent and checks its answer in code; `/api/book` books only after a person approves |
| `static/index.html` | the page: one file, no build step, no outside libraries |
| `fw.py`, `tools.py`, `llm.py`, `agent.py`, `travel_data.py` | the same files as in the class `code` folder (do not edit) |
| `test_app.py` | tests: `pip install pytest httpx`, then `python -m pytest -q` |

Never commit a real `.env`. Bookings are kept in memory and are lost when the app restarts.
