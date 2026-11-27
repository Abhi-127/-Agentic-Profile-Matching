# Demo Script (5–6 minutes) – Resume Matching LangGraph Agent

Record using **OBS Studio** or **Windows Snipping Tool / Game Bar (Win+G)**. Run from VS Code terminal in `C:\Resume-RAG`.

## Setup (before recording)
```powershell
cd C:\Resume-RAG
.\.venv\Scripts\Activate.ps1
# optional: ensure DB exists
# .\.venv\Scripts\python.exe .\src\resume_rag.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Timeline & narration

### 0:00–0:40 — Intro & architecture
- **Show:** VS Code with `src/matching_agent.py`, `src/agent_state.py`, `docs/state_machine.md` (Mermaid diagram).
- **Say:** “This is a LangGraph-based resume matching agent. It tracks conversation history, job requirements, shortlist, and reasoning in state. The workflow is Parse JD → Extract Requirements → Search Resumes (RAG over ChromaDB) → Rank Candidates → Generate Report → Human Feedback Loop, with routing for refinement, comparison, explanation, and deep analysis.”

### 0:40–1:40 — Start screening (JD → shortlist/report)
- **Do:** In Streamlit sidebar load a JD (e.g. `job_001_python_backend_engineer.txt`) and send it, or paste the JD text.
- **Show:** Agent returns shortlisted candidates, scores, mandatory-pass status, and a report summary (strengths/gaps/suggestions).
- **Say:** “The agent extracts must-have vs nice-to-have requirements, searches resumes via the existing RAG pipeline, ranks candidates, and generates an explainable report.”

### 1:40–2:30 — Compare & explain (conversational)
- **Do:** Ask: `Compare the top 3 matches side by side`
- **Show:** Head-to-head comparison/verdict.
- **Do:** Ask: `Why did <Candidate A> rank higher than <Candidate B>?` (use names from shortlist)
- **Show:** Ranking explanation citing score, mandatory requirements, and gaps.
- **Say:** “The agent supports natural language comparison and explains ranking decisions.”

### 2:30–3:30 — Iterative refinement & re-ranking
- **Do:** Ask: `Refine requirements: must have 3+ years experience and React, then re-rank candidates`
- **Show:** Updated requirements/analysis and re-ranked shortlist with changed pass/fail or ordering explained.
- **Say:** “Users can adjust criteria mid-conversation; the agent updates requirement understanding and re-ranks candidates accordingly.”

### 3:30–4:20 — Interview questions & explainability
- **Do:** Ask: `Generate screening interview questions for <top candidate>`
- **Show:** Candidate-specific screening questions and focus gaps.
- **Say:** “For each candidate the agent can generate targeted interview questions and highlight strengths and gaps.”

### 4:20–5:15 — Multi-round deep analysis & final recommendation
- **Do:** Ask: `Run deep analysis and give final hire/no-hire recommendation`
- **Show:** Deep analysis of top 10 with hire/consider/no-hire decisions and rationale; report snapshot in UI expander/JSON.
- **Say:** “Multi-round screening performs deep analysis on the top candidates and produces final hire/no-hire recommendations with rationale.”

### 5:15–5:40 — Tests & wrap-up
- **Show:** Terminal running `.\.venv\Scripts\python.exe tests\test_conversation_flows.py` (or pre-recorded output showing 6/6 PASS).
- **Say:** “Six scripted conversation flows validate search, comparison, explanation, refinement, interview questions, and final recommendations. The state machine diagram and implementation files are included for submission.”

## Key files to show on screen
- `src/matching_agent.py` (graph/workflow, tools, human feedback loop)
- `src/agent_state.py` (state schema)
- `docs/state_machine.md` (Mermaid diagram)
- `app.py` (Streamlit chat)
- `tests/test_conversation_flows.py` (5+ flows)
- `outputs/agent_screening_report.json` (generated report, if present)
