# Agent Assignment Implementation (LangGraph)

This repository now includes the **LangGraph-based Resume Matching Agent** required by the assignment, built on top of the existing Milestone 1/2 Resume-RAG project.

## Platform & tools used
- **IDE/Platform:** VS Code on Windows (PowerShell terminal)
- **Language:** Python 3.x (`.venv`)
- **Agent framework:** LangGraph (`langgraph`) with `MemorySaver` checkpointer and `interrupt`-based human feedback loop
- **RAG/search (reused):** `src/resume_rag.py`, `src/job_matcher.py`, ChromaDB (`data/chroma_db`), sentence-transformers
- **Chat interface:** Streamlit (`app.py`)
- **Reports/data:** Python + JSON/Pandas-ready structures (`outputs/`)
- **State diagram:** Mermaid (`docs/state_machine.md`)
- **Tests:** scripted conversation flows (`tests/test_conversation_flows.py`)

## Implemented requirements

### Part A: Agent Architecture
- **`src/matching_agent.py`**: LangGraph agent implementation
- **State (`src/agent_state.py`)** tracks: conversation history/messages, job requirements understanding, candidate shortlist, ranking/reasoning, screening round, report, human feedback
- **Workflow:** `START → Parse JD → Extract Requirements → Search Resumes → Rank Candidates → Generate Report → Human Feedback Loop → (route: refine/compare/explain/interview/deep analysis/done) → END`
- **Tools available to agent:**
  - File system tools: `list_files`, `read_text_file`, `save_json_report` (`src/tools/agent_tools.py`)
  - RAG search tool: `rag_search_resumes` (wraps existing matcher/ChromaDB retrieval)
  - `extract_requirements(jd)` - must-have vs nice-to-have + experience
  - `compare_candidates(candidate_ids, candidates)` - head-to-head comparison
  - `generate_interview_questions(candidate, job_analysis)` - screening questions

### Part B: Interactive Features
- **Conversational interface:** Streamlit chat app (`app.py`) and CLI (`python -m src.matching_agent`)
- Supports natural language queries, e.g.:
  - “Find me candidates with React and 3+ years experience” (provide JD/refinement in chat)
  - “Compare the top 3 matches side by side”
  - “Why did <candidate A> rank higher than <candidate B>?”
- **Iterative refinement:** adjust requirements mid-conversation (e.g. “Refine requirements: must have React and 3+ years experience…”), agent re-ranks and explains changes

### Part C: Advanced Capabilities
- **Multi-round screening:** initial screen (top 10 shortlist from retrieved pool) → deep analysis of top 10 → final hire/no-hire recommendations
- **Explainability:** detailed match report per candidate with strengths, gaps, improvement suggestions, score breakdown/reasoning, and final decision rationale

## Submission artifacts
- **LangGraph agent implementation:** `src/matching_agent.py` (+ `src/agent_state.py`, `src/tools/agent_tools.py`)
- **State machine diagram:** `docs/state_machine.md` (Mermaid)
- **Chat interface:** `app.py` (Streamlit) and CLI in `src/matching_agent.py`
- **Test scenarios (5+ conversation flows):** `tests/test_conversation_flows.py` (6 flows; all passed in validation run)
- **Demo video (5–6 minutes):** *not auto-generated* (see “What I cannot do” below). Use `DEMO_SCRIPT_AGENT.md` to record.

## How to run

From `C:\Resume-RAG`:

```powershell
# activate venv
.\.venv\Scripts\Activate.ps1

# CLI
.\.venv\Scripts\python.exe -m src.matching_agent

# Streamlit UI
.\.venv\Scripts\python.exe -m streamlit run app.py

# conversation flow tests (6 scenarios)
.\.venv\Scripts\python.exe tests\test_conversation_flows.py
```

Notes:
- Requires existing ChromaDB at `data/chroma_db` (built from resumes via `src/resume_rag.py`).
- First run loads the embedding model (`sentence-transformers/all-MiniLM-L6-v2`) and may take time.
- JD files are available under `job_descriptions/`.

## Validation performed
- `build_graph()` import/compile check: OK
- `tests/test_conversation_flows.py`: **6/6 flows passed** (search/shortlist, compare top 3, explain ranking, refine & re-rank, interview questions, final deep-analysis hire/no-hire). Terminal exit code may appear non-zero in PowerShell due to stderr/progress output, but all flows printed `PASS` and ended with `All conversation flows passed.`
- Streamlit module/version available in `.venv` (`streamlit` installed).

## What I cannot do (from this environment)
- **Record a demo video file (5–6 min)**: I cannot capture screen/audio or produce a playable `.mp4` recording. You can record using **OBS Studio** or Windows **Snipping Tool / Game Bar (Win+G)** following `DEMO_SCRIPT_AGENT.md`.
- **Verify visual UI behavior interactively end-to-end in a browser**: I validated code/imports/tests, but I cannot click through the Streamlit UI in a real browser session. Run `streamlit run app.py` locally in VS Code to confirm UX.
- **Install/use a specific local LLM runtime if not present (e.g. Ollama model)**: the agent currently works with deterministic extraction/ranking logic over your existing RAG pipeline. `langchain-ollama` is installed; to use Ollama you must have Ollama running and a model pulled locally, then wire it into `src/matching_agent.py` if desired.
- **Guarantee identical results across environments**: outputs depend on the existing `data/chroma_db`, embedding model availability/cache, and resume/JD data in the workspace.
- **Access external accounts/services** (GitHub push, LMS upload, cloud APIs requiring credentials) unless credentials/tools are provided and configured.

## Suggested next improvements (optional)
- Add LLM-backed NLU/explanations via Ollama/OpenAI in `parse_jd`/`respond` nodes
- Persist richer conversation transcripts and export PDF reports
- Expand `compare_candidates` to accept fuzzy name matching from chat more robustly
- Add pytest-style assertions wrapped for `pytest` discovery/CI
