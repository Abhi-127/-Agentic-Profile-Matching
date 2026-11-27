"""Streamlit conversational interface for the Resume Matching LangGraph agent."""

import json
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from src.matching_agent import get_graph
from src.tools.agent_tools import read_text_file, BASE_DIR


st.set_page_config(page_title="Resume Matching Agent", layout="wide")
st.title("Resume Matching Agent (LangGraph)")
st.caption("Parse JD → Extract Requirements → Search Resumes → Rank → Report → Human Feedback Loop")


def init_session():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []  # UI messages {role, content}
    if "pending_interrupt" not in st.session_state:
        st.session_state.pending_interrupt = None
    if "graph" not in st.session_state:
        st.session_state.graph = get_graph()


def get_interrupt_prompt(thread_id: str):
    graph = st.session_state.graph
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    tasks = getattr(state, "tasks", []) or []
    for t in tasks:
        ints = getattr(t, "interrupts", None) or []
        if ints:
            val = ints[0].value if hasattr(ints[0], "value") else ints[0]
            return val.get("prompt") if isinstance(val, dict) else str(val)
    return None


def latest_assistant_content(result):
    msgs = (result or {}).get("messages", [])
    for m in reversed(msgs):
        role = m.get("role") if isinstance(m, dict) else getattr(m, "type", "")
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        if role in ("assistant", "ai") and content:
            return str(content)
    return None


def run_agent(user_text: str):
    graph = st.session_state.graph
    if st.session_state.thread_id is None:
        # start new conversation
        import uuid
        thread_id = str(uuid.uuid4())
        st.session_state.thread_id = thread_id
        config = {"configurable": {"thread_id": thread_id}}
        init_state = {"messages": [{"role": "user", "content": user_text}], "user_query": user_text, "job_description": user_text}
        result = graph.invoke(init_state, config=config)
    else:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        result = graph.invoke(Command(resume=user_text), config=config)

    # capture assistant response if any
    content = latest_assistant_content(result)
    if content:
        st.session_state.messages.append({"role": "assistant", "content": content})

    # capture interrupt
    prompt = get_interrupt_prompt(st.session_state.thread_id)
    st.session_state.pending_interrupt = prompt
    return result


init_session()

with st.sidebar:
    st.header("Job Description")
    jd_files = sorted([p.name for p in (BASE_DIR / "job_descriptions").glob("*.txt")]) if (BASE_DIR / "job_descriptions").exists() else []
    selected_jd = st.selectbox("Load JD file", ["(none)"] + jd_files)
    if st.button("Load selected JD into chat") and selected_jd != "(none)":
        try:
            jd_text = read_text_file(f"job_descriptions/{selected_jd}")
            st.session_state["jd_prefill"] = jd_text
            st.success(f"Loaded {selected_jd}")
        except Exception as e:
            st.error(str(e))
    st.divider()
    st.markdown("**Try asking:**\n- Find me candidates with React and 3+ years experience\n- Compare the top 3 matches side by side\n- Why did John rank higher than Jane?\n- Generate interview questions for <candidate>\n- Run final hire/no-hire recommendation\n- Refine: require Docker and 5+ years")
    if st.button("Reset conversation"):
        st.session_state.thread_id = None
        st.session_state.messages = []
        st.session_state.pending_interrupt = None
        st.rerun()

# display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.pending_interrupt:
    with st.chat_message("assistant"):
        st.markdown("**Agent status / prompt:**")
        st.markdown(st.session_state.pending_interrupt)

prefill = st.session_state.pop("jd_prefill", "")
user_input = st.chat_input("Ask about candidates or provide a job description...")
if prefill and not user_input:
    # show prefill as a message user can send by button
    st.info("JD loaded in sidebar. Paste or send it below to start.")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    with st.spinner("Agent working..."):
        try:
            run_agent(user_input)
        except Exception as e:
            err = f"Error: {e}"
            st.session_state.messages.append({"role": "assistant", "content": err})
    st.rerun()

# allow quick-send of prefilled JD
if prefill:
    if st.button("Send loaded JD to agent"):
        st.session_state.messages.append({"role": "user", "content": prefill})
        with st.spinner("Agent working..."):
            try:
                run_agent(prefill)
            except Exception as e:
                st.session_state.messages.append({"role": "assistant", "content": f"Error: {e}"})
        st.rerun()

with st.expander("Current shortlist & report snapshot"):
    if st.session_state.thread_id:
        try:
            state = st.session_state.graph.get_state({"configurable": {"thread_id": st.session_state.thread_id}}).values
            ranked = state.get("shortlisted_candidates") or []
            if ranked:
                st.write("### Shortlisted candidates")
                st.table([
                    {
                        "name": c.get("candidate_name"),
                        "score": c.get("match_score"),
                        "experience": c.get("experience_years"),
                        "mandatory_passed": (c.get("must_have_check") or {}).get("passed"),
                    }
                    for c in ranked[:10]
                ])
            report = state.get("report")
            if report:
                st.write("### Report")
                st.json(report)
            finals = state.get("final_recommendations")
            if finals:
                st.write("### Final recommendations")
                st.json(finals)
        except Exception as e:
            st.write(str(e))
    else:
        st.write("No active session.")
