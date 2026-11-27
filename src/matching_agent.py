"""
LangGraph-based Resume Matching Agent.

Implements:
- State tracking (conversation, requirements, shortlist, reasoning)
- Workflow: START -> Parse JD -> Extract Requirements -> Search Resumes ->
  Rank Candidates -> Generate Report -> Human Feedback Loop -> END
- Tools: file system, RAG search, extract_requirements, compare_candidates,
  generate_interview_questions
- Conversational queries and iterative refinement (heuristic + optional LLM)
- Multi-round screening and explainability
"""

from __future__ import annotations

import json
import operator
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agent_state import AgentState
from src.tools.agent_tools import (
    BASE_DIR,
    compare_candidates as compare_candidates_tool,
    extract_requirements as extract_requirements_tool,
    generate_interview_questions as gen_questions_tool,
    list_files,
    rag_search_resumes,
    read_text_file,
    save_json_report,
)


# -----------------------------
# Helpers
# -----------------------------

def _last_user_text(messages: List[Any]) -> str:
    for m in reversed(messages or []):
        role = getattr(m, "type", None) or (m.get("role") if isinstance(m, dict) else None)
        content = getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
        if role in ("human", "user") and content:
            return str(content)
    # fallback: any last content
    if messages:
        m = messages[-1]
        content = getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
        return str(content or "")
    return ""


def _append_assistant(state: AgentState, text: str) -> Dict[str, Any]:
    msgs = list(state.get("messages", []))
    msgs.append({"role": "assistant", "content": text})
    return {"messages": msgs}


def _load_jd_from_query(text: str) -> Optional[str]:
    # if user passed a path to a .txt jd
    m = re.search(r"([\w\-./\\]+job_[\w\-]+\.txt)", text, re.IGNORECASE)
    if m:
        p = m.group(1)
        try:
            return read_text_file(p if not os.path.isabs(p) else str(Path(p)))
        except Exception:
            try:
                return read_text_file(str(Path("job_descriptions") / Path(p).name))
            except Exception:
                pass
    # if looks like a JD block
    if len(text) > 200 and ("must" in text.lower() or "experience" in text.lower() or "requirements" in text.lower()):
        return text
    return None


def _extract_candidate_refs(text: str, candidates: List[Dict[str, Any]]) -> List[str]:
    refs = []
    # quoted names
    refs += re.findall(r"['\"]([^'\"]{3,40})['\"]", text)
    # known names present
    for c in candidates or []:
        name = c.get("candidate_name", "")
        if name and name.lower() in text.lower():
            refs.append(name)
    # numbers like top 3 / candidate 2
    nums = re.findall(r"\b(?:candidate|#)?\s*(\d+)\b", text.lower())
    refs += nums
    # dedupe preserve order
    seen = set()
    out = []
    for r in refs:
        k = str(r).strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(str(r).strip())
    return out


def _detect_intent(text: str, state: AgentState) -> str:
    t = text.lower()
    if any(k in t for k in ["compare", "side by side", "head to head", "vs"]):
        return "compare"
    if any(k in t for k in ["why did", "why is", "why does", "rank higher", "explain ranking", "reason"]):
        return "explain"
    if any(k in t for k in ["interview question", "screening question", "questions for"]):
        return "interview"
    if any(k in t for k in ["adjust", "change requirement", "refine", "instead", "now require", "update criteria", "re-rank", "rerank", "add requirement", "remove requirement"]):
        return "refine"
    if any(k in t for k in ["final", "hire/no-hire", "hire no hire", "recommendation", "deep analysis", "screening report", "multi-round", "second round", "final round"]):
        return "final"
    if any(k in t for k in ["report", "summary", "shortlist"]):
        return "report"
    if any(k in t for k in ["find", "search", "candidates", "match", "top", "job description", "jd", "resume"]):
        return "search"
    # if no candidates yet and text looks substantial, treat as JD/search
    if not state.get("shortlisted_candidates") and not state.get("all_candidates"):
        return "search"
    return "chat"


# -----------------------------
# Graph nodes
# -----------------------------

def parse_jd_node(state: AgentState) -> Dict[str, Any]:
    query = state.get("user_query") or _last_user_text(state.get("messages", []))
    jd = state.get("job_description") or ""
    loaded = _load_jd_from_query(query)
    if loaded:
        jd = loaded
    elif not jd and query:
        # allow setting JD directly in conversation if substantial
        if len(query) > 120:
            jd = query
    return {
        "user_query": query,
        "job_description": jd,
        "screening_round": state.get("screening_round", 0),
    }


def extract_requirements_node(state: AgentState) -> Dict[str, Any]:
    jd = state.get("job_description", "")
    if not jd:
        return {"job_analysis": state.get("job_analysis", {}), "error": "No job description provided yet."}
    analysis = extract_requirements_tool(jd)
    # apply feedback-based refinements heuristically
    feedback = (state.get("human_feedback") or state.get("requirements_feedback") or "").strip()
    if feedback:
        analysis = _apply_feedback_to_requirements(analysis, feedback, jd)
    return {"job_analysis": analysis, "error": None}


def _apply_feedback_to_requirements(analysis: Dict[str, Any], feedback: str, jd: str) -> Dict[str, Any]:
    a = json.loads(json.dumps(analysis))
    fb = feedback.lower()
    # add required years e.g. "3+ years" or "5 years"
    m = re.search(r"(\d+)\s*\+?\s*years?", fb)
    if m and any(k in fb for k in ["require", "need", "must", "at least", "minimum", "now"]):
        a["required_experience_years"] = int(m.group(1))
    # add skill keywords as must-have hints
    common_skills = ["react", "node", "python", "java", "aws", "docker", "kubernetes", "sql", "typescript", "django", "flask", "fastapi", "pytorch", "tensorflow"]
    for sk in common_skills:
        if sk in fb and any(k in fb for k in ["require", "must", "need", "with", "and"]):
            if sk not in [x.lower() for x in a.get("must_have", [])]:
                a.setdefault("must_have", []).append(sk)
    a["refinement_feedback"] = feedback
    a["summary"] = (
        f"Must-have: {', '.join(a.get('must_have', []) or []) or 'None'}. "
        f"Nice-to-have: {', '.join(a.get('nice_to_have', []) or []) or 'None'}. "
        f"Experience: {a.get('required_experience_years', 'Not specified')} years. "
        f"(Refined with feedback)"
    )
    return a


def search_resumes_node(state: AgentState) -> Dict[str, Any]:
    jd = state.get("job_description", "")
    if not jd:
        return {"all_candidates": [], "shortlisted_candidates": []}
    # incorporate refined must-haves into an augmented query for retrieval context
    analysis = state.get("job_analysis") or {}
    aug = jd
    extras = []
    if analysis.get("must_have"):
        extras.append("Must-have skills: " + ", ".join(analysis.get("must_have", [])))
    if analysis.get("required_experience_years"):
        extras.append(f"Minimum experience: {analysis.get('required_experience_years')} years")
    if analysis.get("refinement_feedback"):
        extras.append(f"Refinements: {analysis.get('refinement_feedback')}")
    if extras:
        aug = jd + "\n\n" + "\n".join(extras)
    result = rag_search_resumes(aug, top_k=30)
    all_c = result.get("top_matches", [])
    # if analysis was refined, re-annotate pass/fail heuristically against stated years/skills
    all_c = _apply_refined_filters(all_c, analysis)
    # initial screen: top 10
    top10 = sorted(all_c, key=lambda c: (bool((c.get("must_have_check") or {}).get("passed")), float(c.get("match_score") or 0)), reverse=True)[:10]
    return {
        "all_candidates": all_c,
        "shortlisted_candidates": top10,
        "screening_round": 1,
        "job_analysis": state.get("job_analysis") or result.get("analysis", {}),
    }


def _apply_refined_filters(candidates: List[Dict[str, Any]], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    req_exp = analysis.get("required_experience_years")
    musts = [m.lower() for m in (analysis.get("must_have") or [])]
    out = []
    for c in candidates:
        c = json.loads(json.dumps(c))
        mh = c.get("must_have_check") or {}
        missing = list(mh.get("missing_requirements") or [])
        passed = bool(mh.get("passed", False))
        # exp check
        try:
            cexp = float(c.get("experience_years") or 0)
        except Exception:
            cexp = 0.0
        if req_exp is not None and cexp < float(req_exp):
            msg = f"{int(req_exp)}+ years of experience required"
            if msg not in missing:
                missing.append(msg)
            passed = False
        # skill keyword presence in matched/resume text proxy
        text_blob = " ".join([
            " ".join(c.get("matched_skills") or []),
            " ".join((mh.get("matched_required_skills") or [])),
            " ".join(c.get("relevant_excerpts") or []),
            str(c.get("reasoning") or ""),
        ]).lower()
        for sk in musts:
            if sk and sk not in text_blob:
                label = f"Required skill: {sk}"
                if label not in missing and sk not in [m.lower() for m in missing]:
                    # avoid duplicating existing group labels too aggressively
                    if not any(sk in m.lower() for m in missing):
                        missing.append(label)
                        passed = False
        mh["missing_requirements"] = missing
        mh["passed"] = passed and len(missing) == 0
        c["must_have_check"] = mh
        if not mh["passed"]:
            c["match_score"] = min(float(c.get("match_score") or 0), 59.0)
        c["reasoning"] = (c.get("reasoning") or "") + f" | Refined-check passed={mh['passed']}."
        out.append(c)
    return out


def rank_candidates_node(state: AgentState) -> Dict[str, Any]:
    candidates = state.get("shortlisted_candidates") or state.get("all_candidates") or []
    ranked = sorted(
        candidates,
        key=lambda c: (bool((c.get("must_have_check") or {}).get("passed")), float(c.get("match_score") or 0)),
        reverse=True,
    )
    explanations = {}
    for i, c in enumerate(ranked, 1):
        mh = c.get("must_have_check") or {}
        why = [f"Rank {i}: score {c.get('match_score')}."]
        if mh.get("passed"):
            why.append("Meets all mandatory requirements checked.")
        else:
            miss = mh.get("missing_requirements") or []
            if miss:
                why.append("Gaps: " + "; ".join(miss[:4]))
        bd = c.get("score_breakdown") or {}
        if bd:
            why.append(f"Breakdown (semantic/keyword/exp): {bd.get('semantic')}/{bd.get('keyword')}/{bd.get('experience')}.")
        explanations[c.get("candidate_name", f"candidate_{i}")] = " ".join(why)
    return {"shortlisted_candidates": ranked, "ranking_explanations": explanations}


def generate_report_node(state: AgentState) -> Dict[str, Any]:
    ranked = state.get("shortlisted_candidates") or []
    analysis = state.get("job_analysis") or {}
    round_no = int(state.get("screening_round") or 1)
    report = {
        "screening_round": round_no,
        "job_analysis": analysis,
        "total_shortlisted": len(ranked),
        "candidates": [],
    }
    for c in ranked:
        mh = c.get("must_have_check") or {}
        missing = mh.get("missing_requirements") or []
        strengths = []
        if mh.get("passed"):
            strengths.append("Passes mandatory requirements")
        strengths += (c.get("matched_skills") or [])[:6]
        suggestions = []
        for gap in missing[:5]:
            suggestions.append(f"Address gap: {gap} (training, project evidence, or clarification)")
        if float(c.get("match_score") or 0) >= 75 and mh.get("passed"):
            rec = "Advance / potential hire"
        elif float(c.get("match_score") or 0) >= 60:
            rec = "Borderline - consider interview or more evidence"
        else:
            rec = "No-hire for current requirements"
        report["candidates"].append({
            "candidate_name": c.get("candidate_name"),
            "resume_path": c.get("resume_path"),
            "match_score": c.get("match_score"),
            "mandatory_passed": mh.get("passed"),
            "strengths": strengths,
            "gaps": missing,
            "improvement_suggestions": suggestions,
            "recommendation": rec,
            "reasoning": c.get("reasoning"),
        })
    # save
    try:
        save_json_report(report, "agent_screening_report.json")
    except Exception:
        pass
    return {"report": report}


def human_feedback_node(state: AgentState) -> Dict[str, Any]:
    """Pause for human feedback/next instruction; route via returned feedback."""
    ranked = state.get("shortlisted_candidates") or []
    summary_lines = [f"Shortlisted {len(ranked)} candidates (round {state.get('screening_round',1)})."]
    for i, c in enumerate(ranked[:10], 1):
        mh = c.get("must_have_check") or {}
        summary_lines.append(f"{i}. {c.get('candidate_name')} - {c.get('match_score')} - mandatory_passed={mh.get('passed')}")
    prompt = (
        "\n".join(summary_lines)
        + "\n\nProvide feedback or a question (e.g. 'compare top 3', 'why did X rank higher than Y', "
        + "'adjust requirements ...', 'generate interview questions for X', 'run final recommendation', or 'done')."
    )
    feedback = interrupt({"prompt": prompt, "state_hint": "awaiting_human_feedback"})
    if feedback is None:
        feedback = "done"
    feedback = str(feedback).strip()
    return {"human_feedback": feedback, "awaiting_human_feedback": False}


def apply_feedback_node(state: AgentState) -> Dict[str, Any]:
    feedback = state.get("human_feedback") or ""
    intent = _detect_intent(feedback, state)
    updates: Dict[str, Any] = {"next_action": intent, "user_query": feedback}
    # multi-round progression
    if intent == "final":
        updates["screening_round"] = max(int(state.get("screening_round") or 1), 2)
    if intent == "refine":
        updates["requirements_feedback"] = feedback
        updates["screening_round"] = 1
    return updates


def deep_analysis_node(state: AgentState) -> Dict[str, Any]:
    """Second round: deep analysis of top 10 -> produce final hire/no-hire recommendations."""
    ranked = list(state.get("shortlisted_candidates") or [])[:10]
    # enrich with interview questions and detailed notes
    finals = []
    for c in ranked:
        qs = gen_questions_tool(c, state.get("job_analysis"))
        mh = c.get("must_have_check") or {}
        passed = bool(mh.get("passed"))
        score = float(c.get("match_score") or 0)
        gaps = mh.get("missing_requirements") or []
        if passed and score >= 75:
            decision = "hire"
            rationale = "Strong match: meets mandatory requirements with high overall score."
        elif passed and score >= 60:
            decision = "consider"
            rationale = "Meets mandatory requirements but has moderate score; validate depth in interview."
        else:
            decision = "no-hire"
            rationale = "Gaps in mandatory requirements or insufficient overall fit for current criteria."
        finals.append({
            "candidate_name": c.get("candidate_name"),
            "resume_path": c.get("resume_path"),
            "match_score": score,
            "decision": decision,
            "rationale": rationale,
            "strengths": (c.get("matched_skills") or [])[:8],
            "gaps": gaps,
            "interview_questions": qs.get("questions", []),
        })
    # update report
    report = dict(state.get("report") or {})
    report["deep_analysis_top_10"] = finals
    report["final_recommendations"] = finals
    report["screening_round"] = 3
    try:
        save_json_report(report, "agent_screening_report.json")
    except Exception:
        pass
    return {
        "shortlisted_candidates": ranked,
        "final_recommendations": finals,
        "report": report,
        "screening_round": 3,
    }


def respond_node(state: AgentState) -> Dict[str, Any]:
    """Generate a conversational response for compare/explain/interview/chat intents."""
    intent = state.get("next_action") or "chat"
    feedback = state.get("human_feedback") or state.get("user_query") or ""
    ranked = state.get("shortlisted_candidates") or []
    analysis = state.get("job_analysis") or {}
    response = ""

    if intent == "compare":
        refs = _extract_candidate_refs(feedback, ranked)
        if "top 3" in feedback.lower() or not refs:
            refs = [c.get("candidate_name") for c in ranked[:3]]
        comp = compare_candidates_tool(refs, ranked)
        if comp.get("error"):
            response = comp["error"]
        else:
            lines = ["Head-to-head comparison:"]
            for c in comp.get("candidates", []):
                lines.append(
                    f"- {c.get('candidate_name')}: score={c.get('match_score')}, exp={c.get('experience_years')}y, "
                    f"mandatory_passed={c.get('mandatory_passed')}, missing={c.get('missing_requirements')}"
                )
            if comp.get("verdict"):
                lines.append(f"Verdict: {comp['verdict']}")
            response = "\n".join(lines)

    elif intent == "explain":
        refs = _extract_candidate_refs(feedback, ranked)
        # try to find two names for "X higher than Y"
        names = [c.get("candidate_name") for c in ranked]
        mentioned = [n for n in names if n and n.lower() in feedback.lower()]
        if len(mentioned) >= 2:
            a_name, b_name = mentioned[0], mentioned[1]
            comp = compare_candidates_tool([a_name, b_name], ranked)
            response = comp.get("verdict") or "Comparison unavailable."
            # add detail
            for c in comp.get("candidates", []):
                response += f"\n- {c.get('candidate_name')}: {c.get('reasoning')}"
        elif mentioned:
            c = next((x for x in ranked if x.get("candidate_name") == mentioned[0]), None)
            if c:
                response = f"Why {mentioned[0]} is ranked here: {c.get('reasoning')}"
            else:
                response = "Candidate not found in current shortlist."
        else:
            # explain top
            if ranked:
                c = ranked[0]
                response = f"Top candidate {c.get('candidate_name')}: {c.get('reasoning')}"
            else:
                response = "No candidates ranked yet. Provide a job description first."

    elif intent == "interview":
        refs = _extract_candidate_refs(feedback, ranked)
        target = None
        if refs:
            found = [c for c in ranked if c.get("candidate_name") and c.get("candidate_name").lower() in " ".join(refs).lower()]
            if found:
                target = found[0]
        if not target and ranked:
            target = ranked[0]
        if target:
            qs = gen_questions_tool(target, analysis)
            response = f"Screening questions for {qs.get('candidate_name')}:\n" + "\n".join([f"{i+1}. {q}" for i, q in enumerate(qs.get('questions', []))])
            if qs.get('focus_gaps'):
                response += "\nFocus gaps: " + ", ".join(qs.get('focus_gaps'))
        else:
            response = "No candidate available to generate interview questions for."

    elif intent == "final":
        finals = state.get("final_recommendations") or []
        if finals:
            lines = ["Final hire/no-hire recommendations (top 10 deep analysis):"]
            for f in finals:
                lines.append(f"- {f.get('candidate_name')}: {f.get('decision').upper()} (score {f.get('match_score')}) - {f.get('rationale')}")
            response = "\n".join(lines)
        else:
            report = state.get("report") or {}
            lines = ["Screening report summary:"]
            for c in (report.get("candidates") or [])[:10]:
                lines.append(f"- {c.get('candidate_name')}: {c.get('recommendation')} (score {c.get('match_score')})")
            response = "\n".join(lines) if len(lines) > 1 else "No report available yet."

    elif intent == "report":
        report = state.get("report") or {}
        response = json.dumps({
            "screening_round": report.get("screening_round"),
            "total_shortlisted": report.get("total_shortlisted"),
            "top_candidates": [
                {"name": c.get("candidate_name"), "score": c.get("match_score"), "recommendation": c.get("recommendation")}
                for c in (report.get("candidates") or [])[:10]
            ],
        }, indent=2)

    elif intent == "refine":
        response = "Requirements updated. Re-ranked candidates based on new criteria (see updated shortlist above)."

    else:
        # general chat / search summary
        if ranked:
            lines = [f"Found/shortlisted {len(ranked)} candidates."]
            for i, c in enumerate(ranked[:5], 1):
                mh = c.get("must_have_check") or {}
                lines.append(f"{i}. {c.get('candidate_name')} (score {c.get('match_score')}, mandatory_passed={mh.get('passed')})")
            lines.append("You can ask to compare candidates, explain rankings, refine requirements, generate interview questions, or request a final recommendation.")
            response = "\n".join(lines)
        elif analysis:
            response = "Job requirements extracted: " + (analysis.get("summary") or json.dumps(analysis, indent=2))
        else:
            response = "Please provide a job description (paste text or a path under job_descriptions/) so I can find and rank candidates."

    return _append_assistant(state, response)


# -----------------------------
# Routing
# -----------------------------

def route_after_feedback(state: AgentState) -> str:
    fb = (state.get("human_feedback") or "").strip().lower()
    if fb in {"done", "exit", "quit", "end", "stop"}:
        return "end"
    intent = state.get("next_action") or _detect_intent(fb, state)
    if intent == "refine":
        return "extract"
    if intent == "final":
        return "deep"
    if intent in {"compare", "explain", "interview", "report", "chat", "search"}:
        # if user asks new search with new JD, go parse; else respond
        if intent == "search" and _load_jd_from_query(fb):
            return "parse"
        return "respond"
    return "respond"


def route_entry(state: AgentState) -> str:
    # if coming with human feedback processed, handled elsewhere; initial entry does full pipeline
    if state.get("human_feedback"):
        return route_after_feedback(state)
    return "parse"


# -----------------------------
# Build graph
# -----------------------------

def build_graph(with_memory: bool = True):
    builder = StateGraph(AgentState)

    builder.add_node("parse_jd", parse_jd_node)
    builder.add_node("extract_requirements", extract_requirements_node)
    builder.add_node("search_resumes", search_resumes_node)
    builder.add_node("rank_candidates", rank_candidates_node)
    builder.add_node("generate_report", generate_report_node)
    builder.add_node("human_feedback", human_feedback_node)
    builder.add_node("apply_feedback", apply_feedback_node)
    builder.add_node("deep_analysis", deep_analysis_node)
    builder.add_node("respond", respond_node)

    builder.add_edge(START, "parse_jd")
    builder.add_edge("parse_jd", "extract_requirements")
    builder.add_edge("extract_requirements", "search_resumes")
    builder.add_edge("search_resumes", "rank_candidates")
    builder.add_edge("rank_candidates", "generate_report")
    builder.add_edge("generate_report", "human_feedback")
    builder.add_edge("human_feedback", "apply_feedback")

    builder.add_conditional_edges(
        "apply_feedback",
        route_after_feedback,
        {
            "extract": "extract_requirements",
            "parse": "parse_jd",
            "deep": "deep_analysis",
            "respond": "respond",
            "end": END,
        },
    )

    builder.add_edge("deep_analysis", "respond")
    # after responding, go back to human feedback for continued conversation unless done
    builder.add_edge("respond", "human_feedback")

    memory = MemorySaver() if with_memory else None
    graph = builder.compile(checkpointer=memory)
    return graph


# Convenience singleton for simple use
_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph(with_memory=True)
    return _GRAPH


def start_conversation(job_description_text: str, thread_id: Optional[str] = None):
    """Start a new agent run with a JD; returns (final_state_or_interrupt, thread_id, graph)."""
    graph = get_graph()
    thread_id = thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    init_state = {
        "messages": [{"role": "user", "content": job_description_text}],
        "user_query": job_description_text,
        "job_description": job_description_text,
    }
    result = graph.invoke(init_state, config=config)
    return result, thread_id, graph


def send_feedback(feedback: str, thread_id: str):
    """Resume after human feedback interrupt."""
    from langgraph.types import Command
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume=feedback), config=config)
    return result


def run_cli():
    """Simple CLI chat interface for the agent."""
    print("Resume Matching Agent (LangGraph). Type 'quit' to exit.")
    print("Provide a job description (paste text, or path like job_descriptions/job_001_python_backend_engineer.txt):")
    first = input("You: ").strip()
    if not first:
        print("No input provided.")
        return
    # if path
    if first.endswith('.txt') and len(first) < 260:
        try:
            first_text = read_text_file(first if not os.path.isabs(first) else first)
        except Exception:
            try:
                first_text = read_text_file(str(Path('job_descriptions')/Path(first).name))
            except Exception:
                first_text = first
    else:
        first_text = first

    result, thread_id, graph = start_conversation(first_text)
    # conversation loop: when interrupted, graph returns state with interrupt info in some runtimes;
    # but with invoke+MemorySaver it pauses at interrupt and returns state snapshot including tasks.
    while True:
        state = graph.get_state({"configurable": {"thread_id": thread_id}})
        tasks = getattr(state, 'tasks', []) or []
        interrupts = []
        for t in tasks:
            ints = getattr(t, 'interrupts', None) or []
            interrupts.extend(ints)
        if interrupts:
            payload = interrupts[0].value if hasattr(interrupts[0], 'value') else interrupts[0]
            prompt = payload.get('prompt') if isinstance(payload, dict) else str(payload)
            print("\nAgent:\n" + (prompt or "(awaiting feedback)"))
            fb = input("You: ").strip()
            if fb.lower() in {"quit", "exit"}:
                print("Bye.")
                break
            result = send_feedback(fb, thread_id)
            # print latest assistant message
            msgs = (result or {}).get('messages', [])
            if msgs:
                last = msgs[-1]
                content = last.get('content') if isinstance(last, dict) else getattr(last, 'content', '')
                if last.get('role','') == 'assistant' or getattr(last,'type','')=='ai':
                    print("\nAgent:\n" + str(content))
            if fb.lower() in {"done", "end", "stop"}:
                print("Session ended.")
                break
        else:
            # finished
            msgs = (result or {}).get('messages', [])
            if msgs:
                last = msgs[-1]
                content = last.get('content') if isinstance(last, dict) else getattr(last, 'content', '')
                print("\nAgent:\n" + str(content))
            break


if __name__ == "__main__":
    run_cli()
