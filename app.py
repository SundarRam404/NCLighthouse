import json
import os
import uuid
from datetime import date

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(f"{HERE}/.env"):
    for line in open(f"{HERE}/.env"):
        if "=" in line and not line.startswith("#"):
            k, v = line.strip().split("=", 1)
            if v:
                os.environ.setdefault(k, v)
from nclighthouse import DEMOS, build_graph, chat_agent, get_llm, run_agent

app = FastAPI()
runs = {}
KEY = os.getenv("GEMINI_API_KEY", "").strip().strip("\"'").strip()


@app.get("/")
def home():
    return FileResponse(f"{HERE}/index.html")


@app.get("/flow.png")
def flow():
    return FileResponse(f"{HERE}/flow.png")


@app.get("/hero.jpg")
def hero():
    return FileResponse(f"{HERE}/hero.jpg")


@app.get("/setup")
def setup():
    return {"demos": DEMOS, "has_key": bool(KEY)}


def stream(graph, payload, config, run_id):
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
    graph = build_graph(get_llm(KEY))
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
        agent = chat_agent(get_llm(KEY))
        history = [tuple(m) for m in body.get("history", [])]
        answer, calls = run_agent(agent, history + [("user", body["question"])])
        return {"answer": answer, "tools": calls}
    except Exception as e:
        return {"answer": f"Error: {str(e)[:200]}", "tools": []}
