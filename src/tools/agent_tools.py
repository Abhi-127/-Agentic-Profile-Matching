"""Tools for the resume matching agent (reusing Milestone 1/2 components)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
RESUMES_DIR = BASE_DIR / "resumes"
JD_DIR = BASE_DIR / "job_descriptions"
OUTPUTS_DIR = BASE_DIR / "outputs"


def list_files(directory: str = ".") -> List[str]:
    """List files in a directory relative to project root (file system tool)."""
    path = (BASE_DIR / directory).resolve()
    if not path.exists() or not path.is_dir():
        return []
    return sorted([str(p.relative_to(BASE_DIR)) for p in path.iterdir() if p.is_file()])


def read_text_file(path: str) -> str:
    """Read a text file relative to project root (file system tool)."""
    p = (BASE_DIR / path).resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return p.read_text(encoding="utf-8", errors="ignore")


def save_json_report(data: Dict[str, Any], filename: str) -> str:
    """Save a JSON report into outputs/ and return path."""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    out = OUTPUTS_DIR / filename
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(out)


def rag_search_resumes(job_description: str, top_k: int = 10) -> Dict[str, Any]:
    """RAG search tool: retrieve and rank candidates using existing Milestone 2 matcher."""
    from src.job_matcher import analyze_job_description, get_ranked_candidates

    analysis = analyze_job_description(job_description)
    ranked = get_ranked_candidates(job_description, top_k=top_k)
    return {"analysis": analysis, **ranked}


def extract_requirements(jd: str) -> Dict[str, Any]:
    """Parse must-have vs nice-to-have requirements from a job description."""
    from src.job_matcher import analyze_job_description

    analysis = analyze_job_description(jd)
    must = analysis.get("must_have", [])
    nice = analysis.get("nice_to_have", [])
    exp = analysis.get("required_experience")
    return {
        "must_have": must,
        "nice_to_have": nice,
        "required_experience_years": exp,
        "job_type": analysis.get("job_type"),
        "mandatory_requirement_groups": [
            {"label": r.get("label"), "alternatives": r.get("any", [])}
            for r in analysis.get("mandatory_requirements", [])
        ],
        "summary": (
            f"Must-have: {', '.join(must) or 'None detected'}. "
            f"Nice-to-have: {', '.join(nice) or 'None detected'}. "
            f"Experience: {exp if exp is not None else 'Not specified'} years."
        ),
    }


def _find_candidates(candidates: List[Dict[str, Any]], candidate_ids: List[str]) -> List[Dict[str, Any]]:
    ids_norm = {str(x).strip().lower() for x in candidate_ids}
    found = []
    for c in candidates:
        name = str(c.get("candidate_name", "")).strip().lower()
        path = str(c.get("resume_path", "")).strip().lower()
        base = Path(path).stem.lower() if path else ""
        if name in ids_norm or path in ids_norm or base in ids_norm or any(i in name or name in i for i in ids_norm if i):
            found.append(c)
    # fallback by index if user passed "1", "2"
    if not found:
        for cid in candidate_ids:
            if cid.strip().isdigit():
                idx = int(cid.strip()) - 1
                if 0 <= idx < len(candidates):
                    found.append(candidates[idx])
    return found


def compare_candidates(candidate_ids: List[str], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Head-to-head comparison of candidates by name/index/path."""
    selected = _find_candidates(candidates, candidate_ids)
    if not selected:
        return {"error": "No matching candidates found for comparison.", "requested": candidate_ids}
    comparison = []
    for c in selected:
        mh = c.get("must_have_check", {}) or {}
        comparison.append({
            "candidate_name": c.get("candidate_name"),
            "resume_path": c.get("resume_path"),
            "match_score": c.get("match_score"),
            "experience_years": c.get("experience_years"),
            "education": c.get("education"),
            "matched_skills": c.get("matched_skills", []),
            "mandatory_passed": mh.get("passed"),
            "missing_requirements": mh.get("missing_requirements", []),
            "matched_required_evidence": mh.get("matched_required_skills", []),
            "score_breakdown": c.get("score_breakdown", {}),
            "reasoning": c.get("reasoning", ""),
        })
    # simple verdict
    ranked = sorted(comparison, key=lambda x: (bool(x.get("mandatory_passed")), float(x.get("match_score") or 0)), reverse=True)
    verdict = None
    if len(ranked) >= 2:
        a, b = ranked[0], ranked[1]
        reasons = []
        if a.get("mandatory_passed") != b.get("mandatory_passed"):
            reasons.append("mandatory requirements coverage differs")
        if (a.get("match_score") or 0) != (b.get("match_score") or 0):
            reasons.append(f"overall score {a.get('match_score')} vs {b.get('match_score')}")
        verdict = f"{a.get('candidate_name')} ranks above {b.get('candidate_name')} due to: " + ", ".join(reasons or ["overall fit"])
    return {"candidates": comparison, "ranked_order": [c.get("candidate_name") for c in ranked], "verdict": verdict}


def generate_interview_questions(candidate: Dict[str, Any], job_analysis: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generate screening questions (heuristic/template-based, LLM may refine in agent)."""
    job_analysis = job_analysis or {}
    name = candidate.get("candidate_name", "Candidate")
    missing = (candidate.get("must_have_check") or {}).get("missing_requirements", [])
    matched = candidate.get("matched_skills", [])
    exp = candidate.get("experience_years", 0)
    questions = []
    questions.append(f"Can you walk me through your most relevant experience for this role, {name}?")
    if matched:
        questions.append(f"You list experience with {', '.join(matched[:5])}. Can you describe a project where you applied these skills and the outcome?")
    if exp:
        questions.append(f"Your resume indicates about {exp} years of experience. What are the most impactful responsibilities you handled recently?")
    for gap in missing[:3]:
        questions.append(f"The role requires '{gap}'. What exposure or transferable experience do you have in this area?")
    questions.append("Describe a challenging situation you faced in a similar role and how you resolved it.")
    questions.append("Do you have any questions about the team, expectations, or success metrics for this position?")
    return {"candidate_name": name, "questions": questions, "focus_gaps": missing}
