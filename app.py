import json
import os
import uuid
from datetime import date

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(f"{HERE}/.env"):  # optional settings file, see .env.example
    for line in open(f"{HERE}/.env"):
        if "=" in line and not line.startswith("#"):
            k, v = line.strip().split("=", 1)
            if v:
                os.environ.setdefault(k, v)
from nclighthouse import DEMOS, build_graph, chat_agent, get_llm, run_agent  # noqa: E402 (after .env is read)

app = FastAPI()
runs = {}  # run id -> (graph, config)
SERVER_KEY = os.getenv("GEMINI_API_KEY", "")  # optional: set on the server so users don't need their own key


def key(body):
    return body.get("api_key") or SERVER_KEY


@app.get("/")
def home():
    return FileResponse(f"{HERE}/index.html")


@app.get("/flow.png")
def flow():
    return FileResponse(f"{HERE}/flow.png")


@app.get("/setup")
def setup():
    return {"demos": DEMOS, "server_key": bool(SERVER_KEY)}


@app.post("/test_key")
def test_key(body: dict):
    try:
        get_llm(key(body)).invoke("Reply with the word OK.")
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


def stream(graph, payload, config, run_id):
    """Send each agent's result to the page as soon as it finishes (one JSON per line)."""
    try:
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node, out in update.items():
                if node != "__interrupt__":
                    yield json.dumps({"node": node, "log": (out or {}).get("log", [])}) + "\n"
        state = graph.get_state(config)
        result = {k: state.values.get(k) for k in ["intake", "answer", "review", "plan", "trend"]}
        yield json.dumps({"run_id": run_id, "waiting": bool(state.next), **result}) + "\n"
    except Exception as e:
        yield json.dumps({"error": str(e)}) + "\n"


@app.post("/run")
def run(body: dict):
    nc = {"nc_id": "NC-NEW", "date": body.get("date") or str(date.today()), "description": body["description"]}
    graph = build_graph(get_llm(key(body)))
    run_id = uuid.uuid4().hex
    runs[run_id] = (graph, {"configurable": {"thread_id": run_id}})
    return StreamingResponse(stream(graph, {"nc": nc}, runs[run_id][1], run_id), media_type="application/x-ndjson")


@app.post("/decide")
def decide(body: dict):
    graph, config = runs[body["run_id"]]
    answer = Command(resume={"action": body["action"], "comment": body.get("comment", "")})
    return StreamingResponse(stream(graph, answer, config, body["run_id"]), media_type="application/x-ndjson")


@app.post("/ask")
def ask_question(body: dict):
    try:
        agent = chat_agent(get_llm(key(body)))
        history = [tuple(m) for m in body.get("history", [])]
        answer, calls = run_agent(agent, history + [("user", body["question"])])
        return {"answer": answer, "tools": calls}
    except Exception as e:
        return {"answer": f"Error: {str(e)[:200]}", "tools": []}
