# Resume Matching Agent - State Machine (LangGraph)

## Workflow Diagram

```mermaid
flowchart TD
    START([START]) --> parse_jd[Parse JD]
    parse_jd --> extract_req[Extract Requirements]
    extract_req --> search[Search Resumes<br/>RAG tool]
    search --> rank[Rank Candidates]
    rank --> report[Generate Report]
    report --> human[Human Feedback Loop<br/>interrupt]

    human --> apply[Apply Feedback / Detect Intent]
    apply -->|refine requirements| extract_req
    apply -->|new JD/search| parse_jd
    apply -->|final / deep analysis| deep[Deep Analysis<br/>Top 10 → Hire/No-Hire]
    apply -->|compare / explain / interview / report / chat| respond[Conversational Response]
    apply -->|done| END([END])

    deep --> respond
    respond --> human
```

## State Tracked (`AgentState`)
- **Conversation:** `messages`, `user_query`
- **Job understanding:** `job_description`, `job_analysis` (must-have, nice-to-have, experience), `requirements_feedback`
- **Candidates & reasoning:** `all_candidates`, `shortlisted_candidates`, `comparison`, `ranking_explanations`
- **Multi-round screening:** `screening_round` (1 initial top 10, 2 deep analysis, 3 final), `final_recommendations`, `report`
- **Human loop:** `human_feedback`, `next_action`, `awaiting_human_feedback`

## Nodes
- **Parse JD:** loads/parses job description from user input or file path.
- **Extract Requirements:** `extract_requirements(jd)` to split must-have vs nice-to-have; applies refinements.
- **Search Resumes:** uses RAG search tool (ChromaDB + embeddings over existing Milestone 2 data).
- **Rank Candidates:** scores/sorts shortlist and records explanations.
- **Generate Report:** produces structured match report with strengths, gaps, suggestions.
- **Human Feedback Loop:** pauses via LangGraph `interrupt` for user input.
- **Apply Feedback:** classifies intent (compare/explain/refine/interview/final) and routes.
- **Deep Analysis:** multi-round final screening of top 10 with hire/no-hire recommendations and interview questions.
- **Respond:** generates conversational answers and returns to feedback loop.

## Tools Used
- File system tools: list/read/save (project files, JDs, reports)
- RAG search tool: `rag_search_resumes` (reuses `resume_rag.py` / `job_matcher.py` / ChromaDB)
- `extract_requirements(jd)`
- `compare_candidates(candidate_ids, candidates)`
- `generate_interview_questions(candidate_id/candidate)`
