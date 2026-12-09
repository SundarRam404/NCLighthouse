from typing import Annotated, Literal, TypedDict
import json
import operator
import os
import time

import pandas as pd
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- data: 500 past NCs of the company (with root cause and fix) ----
HERE = os.path.dirname(os.path.abspath(__file__))
PAST = pd.read_csv(f"{HERE}/data/past_ncs.csv").fillna("")
DEMOS = json.load(open(f"{HERE}/data/demos.json"))
TODAY = PAST.date.max()                                      # the data ends here

vectorizer = TfidfVectorizer(stop_words="english")
PAST_VECTORS = vectorizer.fit_transform(PAST.description + " " + PAST.root_cause)


# ---- tools ----
@tool
def search_past_ncs(query: str, k: int = 5) -> str:
    """Search the 500 past NCs and return the k most similar ones (id, report, root cause)."""
    scores = cosine_similarity(vectorizer.transform([query]), PAST_VECTORS)[0]
    rows = PAST.iloc[scores.argsort()[::-1][:k]]
    return rows[["nc_id", "description", "root_cause_category", "root_cause"]].to_json(orient="records")


@tool
def get_nc_details(nc_id: str) -> str:
    """Full record of one past NC: report, root cause, the fix applied, and whether the problem came back."""
    row = PAST[PAST.nc_id == nc_id]
    return row.iloc[0].to_json() if len(row) else f"No NC with id {nc_id}"


@tool
def count_past_defects(defect_type: str, category: str = "") -> str:
    """Count NCs of a defect type in the last 12 months, and how many had the given 6M cause category."""
    start = str(pd.Timestamp(TODAY) - pd.DateOffset(months=12))[:10]
    rows = PAST[(PAST.defect_type == defect_type) & (PAST.date >= start)]
    return json.dumps({"total": len(rows), "same_cause": int((rows.root_cause_category == category).sum())})


@tool
def nc_statistics(group_by: Literal["defect_type", "root_cause_category", "root_cause", "month"], defect_type: str = "") -> str:
    """Counts of past NCs grouped by defect type, 6M category, root cause or month, with how often the fix failed.
    Optionally only for one defect type."""
    rows = PAST if not defect_type else PAST[PAST.defect_type == defect_type]
    key = rows.date.str[:7] if group_by == "month" else rows[group_by]
    stats = rows.groupby(key).agg(ncs=("nc_id", "count"), fix_failed=("recurred_within_150d", "mean"))
    stats = stats.sort_index() if group_by == "month" else stats.sort_values("ncs", ascending=False).head(10)
    return stats.round(2).to_json(orient="index")


# ---- LLM: Gemini API ----
def get_llm(api_key=""):
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, google_api_key=api_key)


def ask(llm, schema, prompt):
    """Ask the LLM to fill a pydantic schema. Retries on bad JSON, and waits if Gemini's per-minute limit is hit."""
    for attempt in range(4):
        try:
            return llm.with_structured_output(schema).invoke(prompt).model_dump()
        except Exception as e:
            error = e
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                time.sleep(20)
            elif attempt >= 1:
                break
    raise RuntimeError(f"The model could not answer: {str(error)[:300]}")


def run_agent(agent, message):
    """Run a tool-using agent. Returns its final text and the list of tool calls it made."""
    for attempt in range(3):
        try:
            result = agent.invoke({"messages": message}, {"recursion_limit": 16})
            break
        except Exception as e:
            if "429" not in str(e) and "RESOURCE_EXHAUSTED" not in str(e):
                return f"(investigation stopped early: {str(e)[:100]})", []
            time.sleep(20)
    else:
        return "(investigation stopped: rate limit)", []
    calls = [f"{c['name']}({', '.join(str(v) for v in c['args'].values())})"
             for m in result["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    return result["messages"][-1].text, calls


# ---- what each agent must return ----
class Intake(BaseModel):
    defect_type: Literal["dimension", "surface finish", "crack", "hardness", "burr", "thread",
                         "assembly", "rust", "wrong material", "documentation"]
    severity: Literal["Minor", "Major", "Critical"]
    observations: list[str]


class Why(BaseModel):
    why: str = Field(description="the question, e.g. Why did the part rust?")
    because: str = Field(description="the short answer")


class RootCause(BaseModel):
    category: Literal["Man", "Machine", "Method", "Material", "Measurement", "Environment"]
    root_cause: str
    five_whys: list[Why] = Field(min_length=5, max_length=5, description="exactly 5 steps, each asking why about the previous answer")
    evidence: list[str]


class Review(BaseModel):
    approved: bool
    reason: str


class Plan(BaseModel):
    containment: str
    corrective: list[str]
    preventive: list[str]


class State(TypedDict, total=False):
    nc: dict
    intake: dict
    past: list
    answer: dict
    review: dict
    tries: int
    feedback: Annotated[list, operator.add]
    plan: dict
    trend: dict
    decision: dict
    log: Annotated[list, operator.add]


def short(past):
    return json.dumps([{k: p[k] for k in ("nc_id", "description", "root_cause")} for p in past])


ANALYST = """You are the root-cause analyst of a CNC machining company. Investigate the new NC with your tools:
search the past NCs (try different words), open the most relevant ones, and check how often this happened.
Past NCs can share a symptom but have different causes, so match the OBSERVATIONS, not the symptom.
Always make at least two tool calls before you answer.
Finish with: the root cause in one sentence, its 6M category, 5 whys, and the ids of the past NCs that prove it."""


# ---- agents ----
def build_graph(llm):
    investigator = create_agent(llm, [search_past_ncs, get_nc_details, count_past_defects], system_prompt=ANALYST)

    def intake_agent(s):
        out = ask(llm, Intake, f"Read this defect report. Give the defect type, the severity and the facts that were observed (short phrases).\n\n{s['nc']['description']}")
        return {"intake": out, "log": [f"Intake: {out['defect_type']}, {out['severity']}, {len(out['observations'])} observations"]}

    def retriever(s):
        past = json.loads(search_past_ncs.invoke({"query": s["nc"]["description"], "k": 6}))
        return {"past": past, "log": [f"Retriever: found {len(past)} similar past NCs"]}

    def analyst(s):
        task = f"New NC: {s['nc']['description']}\nObservations: {s['intake']['observations']}\nFirst search results: {short(s['past'])}"
        if s.get("feedback"):
            task += f"\nRejected before (find a different cause): {s['feedback']}"
        findings, calls = run_agent(investigator, [("user", task)])   # the agent decides which tools to use
        out = ask(llm, RootCause, f"Write this investigation as the answer.\nNC: {s['nc']['description']}\n"
                                  f"Findings: {findings}\nSimilar past NCs: {short(s['past'])}")
        return {"answer": out, "log": [f"Analyst used {c}" for c in calls] + [f"Analyst: ({out['category']}) {out['root_cause']}"]}

    def critic(s):
        a = s["answer"]
        if not a["evidence"] or not set(a["evidence"]) <= set(PAST.nc_id):
            out = {"approved": False, "reason": "Evidence ids missing or not real past NCs."}
        else:
            cited = PAST[PAST.nc_id.isin(a["evidence"])][["nc_id", "description", "root_cause"]].to_dict("records")
            out = ask(llm, Review, f"""Check this root-cause answer before it goes to the shop floor.
New NC: {s['nc']['description']}
Proposed: {a['root_cause']}
Cited past NCs: {json.dumps(cited)}
Other similar past NCs: {short(s['past'])}
Approve if the new NC's observations match the cited past NCs and no other past cause clearly fits better.
One odd detail is not a reason to reject. Give the reason in one short sentence.""")
        tries = s.get("tries", 0) + 1
        update = {"review": out, "tries": tries, "log": [f"Critic: {'approved' if out['approved'] else 'rejected'} - {out['reason']}"]}
        if not out["approved"]:
            update["feedback"] = [f"{a['root_cause']} ({out['reason']})"]
        return update

    def planner(s):
        a = s["answer"]
        fixes = PAST[PAST.nc_id.isin(a["evidence"])][["corrective_action", "preventive_action", "recurred_within_150d"]]
        out = ask(llm, Plan, f"""Write the action plan for this root cause: {a['root_cause']}
Defect: {s['nc']['description']}
Past fixes for the same cause (recurred_within_150d = true means that fix FAILED): {fixes.to_json(orient="records")}
Give one containment step, corrective actions and preventive actions. Keep each short. Do not repeat fixes that failed.""")
        return {"plan": out, "log": [f"Planner: {len(out['corrective'])} corrective, {len(out['preventive'])} preventive actions"]}

    def trend_agent(s):
        t = json.loads(count_past_defects.invoke({"defect_type": s["intake"]["defect_type"], "category": s["answer"]["category"]}))
        t["repeat"] = t["same_cause"] >= 3
        note = " - REPEAT problem, escalate" if t["repeat"] else ""
        return {"trend": t, "log": [f"Trend: {t['total']} {s['intake']['defect_type']} NCs in the last 12 months{note}"]}

    def approval(s):
        decision = interrupt({"answer": s["answer"], "plan": s["plan"]})  # wait for the QA head
        if decision["action"] == "reject":
            return {"decision": decision, "feedback": [f"QA head: {decision.get('comment', '')}"],
                    "log": [f"You: rejected - {decision.get('comment', '')}"]}
        return {"decision": decision, "log": ["You: approved"]}

    g = StateGraph(State)
    for name, fn in [("intake", intake_agent), ("retriever", retriever), ("analyst", analyst), ("critic", critic),
                     ("planner", planner), ("trend", trend_agent), ("approval", approval)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "retriever")
    g.add_edge("retriever", "analyst")
    g.add_edge("analyst", "critic")
    # critic loop: back to the analyst until approved (max 3 tries)
    g.add_conditional_edges("critic", lambda s: "planner" if s["review"]["approved"] or s["tries"] >= 3 else "analyst")
    g.add_edge("planner", "trend")
    g.add_edge("trend", "approval")
    g.add_conditional_edges("approval", lambda s: "analyst" if s["decision"]["action"] == "reject" else END)
    return g.compile(checkpointer=InMemorySaver())


# ---- "Ask NCLighthouse": a chat agent over the company's NC history ----
def chat_agent(llm):
    return create_agent(llm, [search_past_ncs, get_nc_details, count_past_defects, nc_statistics], system_prompt=(
        "You answer questions about the company's 500 past non-conformances (NCs). Always use the tools to get the "
        "facts, never guess numbers. For 'how many', 'most often', 'which causes come back' or trends use nc_statistics; "
        "for a specific problem use search_past_ncs; for one NC use get_nc_details. "
        "Answer in a few short sentences and mention NC ids when useful."))

