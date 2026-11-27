"""Agent state definition for the resume matching LangGraph agent."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """State tracked across the matching workflow."""

    # Conversation
    messages: Annotated[list, add_messages]
    user_query: str

    # Job / requirements understanding
    job_description: str
    job_analysis: Dict[str, Any]  # must_have, nice_to_have, experience, etc.
    requirements_feedback: Optional[str]

    # Candidates and reasoning
    all_candidates: List[Dict[str, Any]]
    shortlisted_candidates: List[Dict[str, Any]]
    comparison: Dict[str, Any]
    ranking_explanations: Dict[str, str]

    # Multi-round screening
    screening_round: int  # 0 init, 1 top10, 2 deep analysis, 3 final rec
    final_recommendations: List[Dict[str, Any]]
    report: Dict[str, Any]

    # Human feedback loop
    awaiting_human_feedback: bool
    human_feedback: Optional[str]
    next_action: str  # e.g. rank, compare, explain, interview, refine, final
    selected_candidate_ids: List[str]
    error: Optional[str]
