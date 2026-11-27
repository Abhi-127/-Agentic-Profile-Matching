"""
Scripted conversation flow tests for the LangGraph matching agent.

Covers 5+ flows:
1. Search/match from JD
2. Compare top candidates
3. Explain ranking
4. Refine requirements and re-rank
5. Interview question generation
6. Final hire/no-hire recommendation (deep analysis)
"""

import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.types import Command

from src.matching_agent import build_graph
from src.tools.agent_tools import read_text_file


def run_until_interrupt(graph, result, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    # after invoke, check interrupts
    state = graph.get_state(config)
    tasks = getattr(state, "tasks", []) or []
    interrupts = []
    for t in tasks:
        interrupts.extend(getattr(t, "interrupts", None) or [])
    return interrupts


def start(jd_text):
    graph = build_graph(with_memory=True)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [{"role": "user", "content": jd_text}], "user_query": jd_text, "job_description": jd_text}, config=config)
    return graph, thread_id, result


def resume(graph, thread_id, feedback):
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume=feedback), config=config)
    return result


def get_state_values(graph, thread_id):
    return graph.get_state({"configurable": {"thread_id": thread_id}}).values


def test_flow_1_search_and_shortlist():
    jd = read_text_file("job_descriptions/job_001_python_backend_engineer.txt")
    graph, tid, _ = start(jd)
    ints = run_until_interrupt(graph, None, tid)
    assert ints, "Should pause for human feedback after initial screening"
    vals = get_state_values(graph, tid)
    assert vals.get("shortlisted_candidates"), "Should produce shortlist"
    assert vals.get("report"), "Should generate report"
    resume(graph, tid, "done")


def test_flow_2_compare_top_3():
    jd = read_text_file("job_descriptions/job_001_python_backend_engineer.txt")
    graph, tid, _ = start(jd)
    _ = resume(graph, tid, "Compare the top 3 matches side by side")
    vals = get_state_values(graph, tid)
    msgs = vals.get("messages", [])
    last = msgs[-1]
    content = last.get("content") if isinstance(last, dict) else getattr(last, "content", "")
    assert "comparison" in content.lower() or "verdict" in content.lower() or "score" in content.lower()
    resume(graph, tid, "done")


def test_flow_3_explain_ranking():
    jd = read_text_file("job_descriptions/job_002_machine_learning_engineer.txt")
    graph, tid, _ = start(jd)
    vals = get_state_values(graph, tid)
    ranked = vals.get("shortlisted_candidates") or []
    assert len(ranked) >= 2
    a, b = ranked[0]["candidate_name"], ranked[1]["candidate_name"]
    _ = resume(graph, tid, f"Why did {a} rank higher than {b}?")
    vals = get_state_values(graph, tid)
    msgs = vals.get("messages", [])
    content = msgs[-1].get("content") if isinstance(msgs[-1], dict) else getattr(msgs[-1], "content", "")
    assert a.split()[0].lower() in content.lower() or "rank" in content.lower() or "score" in content.lower()
    resume(graph, tid, "done")


def test_flow_4_refine_requirements_rerank():
    jd = read_text_file("job_descriptions/job_001_python_backend_engineer.txt")
    graph, tid, _ = start(jd)
    before = [c.get("candidate_name") for c in (get_state_values(graph, tid).get("shortlisted_candidates") or [])]
    _ = resume(graph, tid, "Refine requirements: must have React and 3+ years experience, re-rank candidates")
    vals = get_state_values(graph, tid)
    after = vals.get("shortlisted_candidates") or []
    assert after, "Should have candidates after refinement"
    # refined analysis recorded
    analysis = vals.get("job_analysis") or {}
    assert analysis.get("required_experience_years") == 3 or "react" in " ".join(analysis.get("must_have", [])).lower() or analysis.get("refinement_feedback")
    resume(graph, tid, "done")


def test_flow_5_interview_questions():
    jd = read_text_file("job_descriptions/job_003_production_engineer.txt")
    graph, tid, _ = start(jd)
    vals = get_state_values(graph, tid)
    top = (vals.get("shortlisted_candidates") or [{}])[0].get("candidate_name")
    _ = resume(graph, tid, f"Generate interview questions for {top}")
    vals = get_state_values(graph, tid)
    msgs = vals.get("messages", [])
    content = msgs[-1].get("content") if isinstance(msgs[-1], dict) else getattr(msgs[-1], "content", "")
    assert "question" in content.lower() or "?" in content
    resume(graph, tid, "done")


def test_flow_6_final_recommendation_deep_analysis():
    jd = read_text_file("job_descriptions/job_001_python_backend_engineer.txt")
    graph, tid, _ = start(jd)
    _ = resume(graph, tid, "Run deep analysis and give final hire/no-hire recommendation")
    vals = get_state_values(graph, tid)
    finals = vals.get("final_recommendations") or []
    report = vals.get("report") or {}
    assert finals or report.get("final_recommendations"), "Should produce final recommendations"
    if finals:
        assert finals[0].get("decision") in {"hire", "no-hire", "consider"}
    resume(graph, tid, "done")


if __name__ == "__main__":
    tests = [
        test_flow_1_search_and_shortlist,
        test_flow_2_compare_top_3,
        test_flow_3_explain_ranking,
        test_flow_4_refine_requirements_rerank,
        test_flow_5_interview_questions,
        test_flow_6_final_recommendation_deep_analysis,
    ]
    for t in tests:
        print(f"Running {t.__name__}...")
        t()
        print("PASS")
    print("All conversation flows passed.")
