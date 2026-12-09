# NCLighthouse

**A Multi-Agent AI System that Finds the Root Cause of Manufacturing Defects, Suggests Corrective Actions and Prevents Them from Repeating**

Sundar Ram R · 230200040 · CDS405 Agentic AI & Autonomous Intelligence (individual project)

- **Live demo:** https://nclighthouse.onrender.com (free server: the first visit can take ~1 minute to wake up)
- **GitHub:** https://github.com/SundarRam404/NCLighthouse
- **Video:** `<paste your video link>`

## What it does

When a part fails a quality check, a Non-Conformance (NC) report is written. NCLighthouse reads the NC, and a team of AI agents:

1. finds similar past NCs,
2. finds the root cause (5 Whys with evidence) using its own tools,
3. checks its own answer and retries if it is weak,
4. plans containment, corrective and preventive actions,
5. warns if the same cause keeps repeating,
6. waits for a human to approve or reject.

An **Ask NCLighthouse** chat button answers questions about past defects, using tools.

![Flow chart](flow.png)

## Agents and tools

| Step | Type | Job |
|---|---|---|
| Intake | LLM agent | Turns the free text into a form: defect type, severity, observations |
| Retriever | Tool | TF-IDF search over 500 past NCs |
| Analyst | ReAct agent | Calls `search_past_ncs`, `get_nc_details`, `count_past_defects` to find the root cause |
| Critic | LLM agent | Checks the evidence; sends weak answers back to the Analyst (max 3 tries) |
| Planner | LLM agent | Writes the action plan, avoids past fixes that failed |
| Trend | Tool | Counts the same cause in the last 12 months |
| You | Human | Approve, or reject with a reason (goes back to the Analyst) |
| Ask NCLighthouse | ReAct agent | Chat with 4 tools, incl. `nc_statistics` |

**Built with:** LangGraph (StateGraph, conditional loop, `interrupt` for human approval, checkpointer memory), LangChain `create_agent` + `@tool`, Pydantic structured output, scikit-learn TF-IDF, FastAPI, plain HTML/JS.

**Model:** `gemini-2.5-flash` through the Gemini API.

## Run it locally

Easiest: double-click

- Mac: `Start NCLighthouse.command`
- Windows: `Start NCLighthouse (Windows).bat` (extract the zip first)

This installs Python 3.12 and the packages into `.venv`, asks for your Gemini API key once (saved to `.env`), and opens http://localhost:8000. The first run needs internet and takes a few minutes.

Manual:

```bash
pip install -r requirements.txt
cp .env.example .env      # then put your key in .env
uvicorn app:app --port 8000
```

Then open http://localhost:8000, type a defect or click a demo case, and press **Analyse NC**.

## Configuration

The app reads its Gemini API key only from the environment variable `GEMINI_API_KEY` (free key: https://aistudio.google.com/apikey). No keys are stored in this repo.

- **Local:** copy `.env.example` to `.env` and fill in the key (the Start files do this for you).
- **Hosting:** set `GEMINI_API_KEY` in the dashboard (e.g. Render → Environment).

| Variable | Needed? | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Your Gemini API key. Without it the app shows a red banner |

## Deploy

`Live on Render (free web service). To deploy your own: New → Web Service → this repo → Build `pip install -r requirements.txt` → Start `uvicorn app:app --host 0.0.0.0 --port $PORT` → add `GEMINI_API_KEY`. `render.yaml` and `Dockerfile` are also included.

## Files

| File | What it holds |
|---|---|
| `nclighthouse.py` | The agents, their tools and the LangGraph workflow |
| `app.py` | FastAPI server that connects the page to the agents |
| `index.html` | The web page |
| `flow.png` | Flow chart |
| `hero.jpg` | Lighthouse photo used on the page |
| `data/past_ncs.csv` | 500 dummy past NC records (real data is confidential) |
| `data/demos.json` | 6 demo cases |
| `requirements.txt` | Python packages |
| `.env.example` | Settings template |
| `Dockerfile`, `render.yaml` | Deployment |
| `Start NCLighthouse.*` | One-click launchers |
| `NCLighthouse_Report_SundarRamR.docx` | Project documentation |
