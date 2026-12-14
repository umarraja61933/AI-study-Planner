from __future__ import annotations

import io
import os
from typing import Any
from urllib.parse import quote_plus

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

import workflow as wf

load_dotenv()

DEFAULT_PRIMARY_MODEL = getattr(wf, "DEFAULT_PRIMARY_MODEL", "openai/gpt-oss-120b")
DEFAULT_FAST_MODEL = getattr(wf, "DEFAULT_FAST_MODEL", "openai/gpt-oss-20b")
StudyPackState = wf.StudyPackState
WorkflowError = wf.WorkflowError
render_study_pack_markdown = wf.render_study_pack_markdown
run_study_pack_workflow = wf.run_study_pack_workflow


def _fallback_video_url(topic: str, subject: str = "", level: str = "") -> str:
    query = " ".join(p.strip() for p in (topic, subject, level, "tutorial lecture") if p and p.strip())
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


def _fallback_reading_url(topic: str, subject: str = "", level: str = "") -> str:
    query = " ".join(p.strip() for p in (topic, subject, level, "study guide notes explanation") if p and p.strip())
    return f"https://www.google.com/search?q={quote_plus(query)}"


build_topic_video_url = getattr(wf, "build_topic_video_url", _fallback_video_url)
build_topic_reading_url = getattr(wf, "build_topic_reading_url", _fallback_reading_url)


st.set_page_config(
    page_title="AuraStudy AI — Smart Study Schedule & Pack Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================================
# Light, High-Contrast EdTech UI Theme with Smooth Animations
# =====================================================================

CUSTOM_CSS = """
<style>
@keyframes softGradient {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes floatSlow {
  0%, 100% { transform: translateY(0px) rotate(0deg); }
  50% { transform: translateY(-6px) rotate(2deg); }
}

@keyframes revealUp {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

.stApp {
  background: linear-gradient(135deg, #fdfbff 0%, #f3f6ff 48%, #fff8f2 100%);
  background-size: 240% 240%;
  animation: softGradient 18s ease infinite;
  color: #1e293b;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #ffffff 0%, #f6f8ff 100%) !important;
  border-right: 1px solid #e2e8f0 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
  color: #1e293b !important;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  color: #0f172a !important;
  font-weight: 700;
}

.stApp label, .stApp p, .stApp .stMarkdown {
  color: #1e293b !important;
}

.stApp textarea,
.stApp input[type="text"],
.stApp input[type="number"] {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border: 1.5px solid #cbd5e1 !important;
  border-radius: 12px !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}

.stApp textarea:focus,
.stApp input[type="text"]:focus,
.stApp input[type="number"]:focus {
  border-color: #7c3aed !important;
  box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.14) !important;
}

[data-baseweb="select"] > div {
  background-color: #ffffff !important;
  color: #0f172a !important;
  border: 1.5px solid #cbd5e1 !important;
  border-radius: 12px !important;
}

[data-baseweb="popover"] div,
[data-baseweb="menu"] div,
ul[role="listbox"] li {
  background-color: #ffffff !important;
  color: #0f172a !important;
}

[data-testid="stFileUploaderDropzone"] {
  background: linear-gradient(135deg, #ffffff 0%, #f5f3ff 100%) !important;
  border: 2px dashed #8b5cf6 !important;
  border-radius: 16px !important;
  padding: 1.25rem !important;
  transition: transform 0.2s ease, border-color 0.2s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
  transform: translateY(-2px);
  border-color: #ec4899 !important;
}

[data-testid="stFileUploaderDropzone"] * {
  color: #1e293b !important;
}

[data-testid="stFileUploaderDropzone"] button {
  background: linear-gradient(90deg, #7c3aed, #ec4899) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 9px !important;
  font-weight: 600 !important;
}

.hero-surface {
  position: relative;
  overflow: hidden;
  background: linear-gradient(120deg, #ffffff 0%, #eef2ff 50%, #fdf2f8 100%);
  border: 1.5px solid #e0e7ff;
  border-radius: 22px;
  padding: 1.7rem 2rem;
  margin-bottom: 1.15rem;
  box-shadow: 0 12px 28px rgba(79, 70, 229, 0.08);
  animation: revealUp 0.45s ease-out;
}

.hero-orb {
  position: absolute;
  right: -28px;
  top: -28px;
  width: 140px;
  height: 140px;
  border-radius: 999px;
  background: radial-gradient(circle, rgba(236, 72, 153, 0.22), rgba(124, 58, 237, 0.06));
  animation: floatSlow 5s ease-in-out infinite;
  pointer-events: none;
}

.hero-chip {
  display: inline-block;
  background: linear-gradient(90deg, #ede9fe, #fce7f3);
  color: #5b21b6 !important;
  border: 1px solid #ddd6fe;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 0.28rem 0.75rem;
  border-radius: 999px;
  margin-bottom: 0.6rem;
}

.hero-title {
  font-size: 2rem;
  font-weight: 800;
  color: #0f172a !important;
  margin: 0 0 0.35rem 0;
}

.hero-subtitle {
  font-size: 1rem;
  color: #334155 !important;
  margin: 0;
  max-width: 820px;
}

.stages-row {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.75rem;
  margin: 0.75rem 0 1.25rem 0;
}

.stage-box {
  background-color: #ffffff;
  border: 1.5px solid #e2e8f0;
  border-radius: 14px;
  padding: 0.75rem 0.85rem;
  text-align: center;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
  transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
  animation: revealUp 0.4s ease-out;
}

.stage-box:hover {
  transform: translateY(-3px);
  box-shadow: 0 8px 18px rgba(124, 58, 237, 0.12);
  border-color: #a78bfa;
}

.stage-box.active {
  background: linear-gradient(135deg, #ede9fe, #e0f2fe);
  border-color: #7c3aed;
}

.stage-box.done {
  background: linear-gradient(135deg, #ecfdf5, #f0fdfa);
  border-color: #10b981;
}

.stage-name {
  font-size: 0.86rem;
  font-weight: 700;
  color: #0f172a !important;
}

.stage-state {
  font-size: 0.76rem;
  font-weight: 600;
  color: #475569 !important;
  margin-top: 0.2rem;
}

.light-card {
  background-color: #ffffff;
  border: 1.5px solid #e2e8f0;
  border-radius: 16px;
  padding: 1.1rem 1.25rem;
  margin-bottom: 0.9rem;
  box-shadow: 0 6px 16px rgba(15, 23, 42, 0.04);
  transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
  animation: revealUp 0.35s ease-out;
}

.light-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 10px 22px rgba(124, 58, 237, 0.1);
  border-color: #c4b5fd;
}

.badge-pill {
  display: inline-block;
  padding: 0.18rem 0.6rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  background: #f3e8ff;
  color: #6b21a8 !important;
  margin-right: 0.4rem;
}

.badge-time {
  display: inline-block;
  padding: 0.18rem 0.6rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  background: #e0f2fe;
  color: #0369a1 !important;
}

.fc-question {
  color: #5b21b6 !important;
  font-weight: 700;
  font-size: 1rem;
  margin-bottom: 0.35rem;
}

.fc-answer {
  color: #1e293b !important;
  font-size: 0.95rem;
}

.resource-links {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  margin-top: 0.75rem;
}

.res-link-btn {
  display: inline-block;
  text-decoration: none !important;
  font-size: 0.84rem;
  font-weight: 700;
  padding: 0.42rem 0.85rem;
  border-radius: 10px;
  transition: transform 0.15s ease, filter 0.2s ease;
}

.res-link-btn:hover {
  transform: translateY(-1px);
  filter: brightness(0.97);
}

.res-video {
  background: #fef2f2;
  color: #b91c1c !important;
  border: 1px solid #fecaca;
}

.res-reading {
  background: #eef2ff;
  color: #3730a3 !important;
  border: 1px solid #c7d2fe;
}

.stButton > button,
.stDownloadButton > button {
  background: linear-gradient(90deg, #7c3aed 0%, #db2777 100%) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 12px !important;
  font-weight: 700 !important;
  padding: 0.62rem 1.2rem !important;
  box-shadow: 0 8px 20px rgba(124, 58, 237, 0.22) !important;
  transition: transform 0.18s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 24px rgba(219, 39, 119, 0.28) !important;
  filter: brightness(1.05);
}

@media (max-width: 900px) {
  .stages-row {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =====================================================================
# Helpers: Secrets Resolution, File Extraction & Stage Bar
# =====================================================================

def get_groq_api_key() -> str:
    try:
        secret_val = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_val = ""
    return (secret_val or os.getenv("GROQ_API_KEY", "")).strip()


def extract_uploaded_text(uploaded_files: list[Any]) -> str:
    chunks: list[str] = []
    for file in uploaded_files:
        name = file.name.lower()
        data = file.getvalue()
        if name.endswith((".txt", ".md")):
            chunks.append(f"--- {file.name} ---\n" + data.decode("utf-8", errors="replace"))
        elif name.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(data))
            pages = [page.extract_text() or "" for page in reader.pages]
            chunks.append(f"--- {file.name} ---\n" + "\n".join(pages))
        elif name.endswith(".docx"):
            doc = Document(io.BytesIO(data))
            paras = [p.text for p in doc.paragraphs if p.text.strip()]
            chunks.append(f"--- {file.name} ---\n" + "\n".join(paras))
    return "\n\n".join(chunks).strip()


def render_stage_bar(completed_stages: set[str], active_stage: str | None) -> None:
    stage_defs = [
        ("planning", "1. Planning"),
        ("content", "2. Content"),
        ("assessment", "3. Assessment"),
        ("review", "4. Review"),
        ("refinement", "5. Refinement"),
    ]
    html_parts: list[str] = ['<div class="stages-row">']
    for key, label in stage_defs:
        cls = "stage-box"
        state_txt = "Pending"
        if key in completed_stages:
            cls += " done"
            state_txt = "Completed ✓"
        elif active_stage == key:
            cls += " active"
            state_txt = "In Progress..."
        html_parts.append(
            f'<div class="{cls}">'
            f'<div class="stage-name">{label}</div>'
            f'<div class="stage-state">{state_txt}</div>'
            f"</div>"
        )
    html_parts.append("</div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


# =====================================================================
# Session State
# =====================================================================

if "study_state" not in st.session_state:
    st.session_state.study_state = None
if "completed_stages" not in st.session_state:
    st.session_state.completed_stages = set()
if "active_stage" not in st.session_state:
    st.session_state.active_stage = None


# =====================================================================
# Sidebar: Learner Profile, Plan Days & Daily Timings Only
# =====================================================================

with st.sidebar:
    st.markdown("### 🎯 Study Plan & Timings")

    learner_level = st.selectbox(
        "Learner Level",
        options=["Beginner", "Intermediate", "Advanced", "Exam Prep"],
        index=1,
    )

    day_preset = st.selectbox(
        "Plan Duration (Days)",
        options=["1 Day Sprint", "3 Days", "5 Days", "7 Days", "14 Days", "Custom Days"],
        index=2,
    )
    if day_preset == "Custom Days":
        plan_days = st.number_input("Number of Days", min_value=1, max_value=60, value=6, step=1)
    else:
        plan_days = int(day_preset.split()[0])

    time_preset = st.selectbox(
        "Daily Study Timing",
        options=[
            "30 mins / day",
            "45 mins / day",
            "60 mins (1 hr) / day",
            "90 mins (1.5 hrs) / day",
            "120 mins (2 hrs) / day",
            "Custom Minutes / day",
        ],
        index=2,
    )
    if time_preset == "Custom Minutes / day":
        daily_minutes = st.number_input(
            "Minutes per Day", min_value=15, max_value=600, value=75, step=15
        )
    else:
        daily_minutes = int(time_preset.split()[0])

    study_goal = st.text_input(
        "Study Goal",
        value="Master key concepts, retain definitions & practice quiz",
    )

    st.markdown("---")
    st.caption(f"Total Planned Time: **{plan_days * daily_minutes} mins** across **{plan_days} day(s)**.")


# =====================================================================
# Hero Banner & 5-Stage Tracker
# =====================================================================

st.markdown(
    """
    <div class="hero-surface">
        <div class="hero-orb"></div>
        <div class="hero-chip">✨ 5-STAGE MULTI-AGENT STUDY WORKFLOW</div>
        <div class="hero-title">AuraStudy AI — Personalized Study Pack Studio</div>
        <p class="hero-subtitle">
            Turn your notes, PDFs, or docs into a timed day-by-day study schedule, structured guide, flashcards, and quiz—refined automatically across five stages.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

stage_slot = st.empty()
with stage_slot.container():
    render_stage_bar(st.session_state.completed_stages, st.session_state.active_stage)


# =====================================================================
# Inputs: Notes + File Upload
# =====================================================================

col_notes, col_files = st.columns([1.25, 1.0], gap="large")

with col_notes:
    st.markdown("### 📝 Paste Study Notes")
    raw_notes = st.text_area(
        "Lecture notes, textbook excerpts, or bullet points",
        height=225,
        placeholder="Paste your study notes or chapter summary here...",
    )

with col_files:
    st.markdown("### 📂 Upload Study Material")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    uploaded_text = extract_uploaded_text(uploaded_files) if uploaded_files else ""
    if uploaded_text:
        st.success(f"Extracted {len(uploaded_text):,} characters from uploaded files.")

source_text = "\n\n".join(part for part in (raw_notes.strip(), uploaded_text.strip()) if part)

if st.button("✨ Generate Personalized Study Pack", use_container_width=True):
    st.session_state.completed_stages = set()
    st.session_state.active_stage = "planning"
    status_box = st.status("Running 5-stage study pack workflow...", expanded=True)

    def handle_stage(stage_key: str, msg: str, current_state: StudyPackState) -> None:
        order = ["planning", "content", "assessment", "review", "refinement"]
        if stage_key in order:
            idx = order.index(stage_key)
            st.session_state.completed_stages = set(order[:idx])
            st.session_state.active_stage = stage_key
        elif stage_key == "complete":
            st.session_state.completed_stages = set(order)
            st.session_state.active_stage = None

        with stage_slot.container():
            render_stage_bar(st.session_state.completed_stages, st.session_state.active_stage)
        status_box.write(msg)

    try:
        api_key = get_groq_api_key()
        final_state = run_study_pack_workflow(
            api_key=api_key,
            source_text=source_text,
            learner_level=learner_level,
            study_goal=study_goal,
            plan_days=int(plan_days),
            daily_minutes=int(daily_minutes),
            primary_model=DEFAULT_PRIMARY_MODEL,
            fallback_model=DEFAULT_FAST_MODEL,
            on_stage_update=handle_stage,
        )
        st.session_state.study_state = final_state
        status_box.update(label="Study pack ready!", state="complete", expanded=False)
    except WorkflowError as err:
        st.session_state.active_stage = None
        status_box.update(label="Workflow error", state="error", expanded=True)
        st.error(str(err))
    except Exception as err:
        st.session_state.active_stage = None
        status_box.update(label="Unexpected error", state="error", expanded=True)
        st.error(f"Unexpected error: {err}")


# =====================================================================
# Study Pack Output Viewer
# =====================================================================

state: StudyPackState | None = st.session_state.study_state
if state and state.final_pack:
    fp = state.final_pack
    subject_name = state.plan.subject if state.plan else ""
    st.markdown("---")

    top_l, top_r = st.columns([2.5, 1.0])
    with top_l:
        st.markdown(f"## 📚 {fp.pack_title}")
        st.markdown(f'<div class="light-card">{fp.executive_summary}</div>', unsafe_allow_html=True)
    with top_r:
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Plan Duration", f"{state.plan_days}d")
        with m2:
            if state.review:
                st.metric("Quality Score", f"{state.review.quality_score}/100")
        st.download_button(
            label="⬇️ Download Study Pack (.md)",
            data=render_study_pack_markdown(state),
            file_name="personalized_study_pack.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab_plan, tab_guide, tab_cards, tab_quiz, tab_review = st.tabs(
        ["🗓️ Day & Time Plan", "📘 Study Guide", "🃏 Flashcards", "✍️ Quiz", "🔍 Review & Logs"]
    )

    with tab_plan:
        if state.plan:
            st.markdown(
                f"### ⏱️ {state.plan.plan_days}-Day Schedule ({state.plan.daily_minutes} mins/day · {state.plan.total_planned_minutes} mins total)"
            )
            for slot in state.plan.schedule:
                st.markdown(
                    f'<div class="light-card">'
                    f'<span class="badge-pill">{slot.day_label}</span>'
                    f'<span class="badge-time">🕒 {slot.time_slot} ({slot.allocated_minutes} min)</span>'
                    f'<span class="badge-pill">{slot.priority}</span>'
                    f'<div style="margin-top:0.55rem;font-weight:700;color:#0f172a;">{slot.focus_topic}</div>'
                    f'<div style="color:#334155;margin-top:0.2rem;">{slot.study_activity}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    with tab_guide:
        for sec in fp.sections:
            vid_url = getattr(sec, "video_search_url", "") or build_topic_video_url(
                sec.heading, subject_name, state.learner_level
            )
            read_url = getattr(sec, "reading_search_url", "") or build_topic_reading_url(
                sec.heading, subject_name, state.learner_level
            )
            with st.expander(f"{sec.heading}  —  {sec.recommended_window}", expanded=True):
                st.write(sec.explanation)
                st.markdown("**Key Takeaways:**")
                for tip in sec.key_takeaways:
                    st.markdown(f"- {tip}")
                st.markdown(
                    f'<div class="resource-links">'
                    f'<a class="res-link-btn res-video" href="{vid_url}" target="_blank" rel="noopener noreferrer">🎥 Watch Topic Videos</a>'
                    f'<a class="res-link-btn res-reading" href="{read_url}" target="_blank" rel="noopener noreferrer">📚 Topic Notes & Guides</a>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("### ✅ Revision Checklist")
        for idx, chk in enumerate(fp.revision_checklist):
            st.checkbox(chk, key=f"rev_chk_{idx}")

    with tab_cards:
        for idx, card in enumerate(fp.flashcards, start=1):
            st.markdown(
                f'<div class="light-card">'
                f'<div class="fc-question">Card {idx} · {card.topic}: {card.front}</div>'
                f'<div class="fc-answer">{card.back}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    with tab_quiz:
        score = 0
        for idx, q in enumerate(fp.quiz, start=1):
            st.markdown(f"**Q{idx} ({q.topic}):** {q.question}")
            picked = st.radio(
                f"Select answer for Q{idx}:",
                options=q.options,
                key=f"quiz_ans_{idx}",
                label_visibility="collapsed",
            )
            if picked:
                if picked == q.correct_option:
                    score += 1
                    st.success(f"Correct! {q.explanation}")
                else:
                    st.error(f"Correct Answer: {q.correct_option} — {q.explanation}")
            st.markdown("---")
        st.info(f"Your Quiz Score: **{score} / {len(fp.quiz)}**")

    with tab_review:
        if state.review:
            st.markdown("### 🔎 Quality Review Report")
            st.markdown("**Strengths:**")
            for s in state.review.strengths:
                st.markdown(f"- {s}")
            if state.review.gaps_or_issues:
                st.markdown("**Gaps Addressed:**")
                for g in state.review.gaps_or_issues:
                    st.markdown(f"- {g}")
            st.markdown("**Refinement Notes Applied:**")
            for r in state.review.refinement_instructions:
                st.markdown(f"- {r}")

        st.markdown("### ⚙️ Pipeline Logs")
        for log in state.stage_logs:
            st.markdown(f"- {log}")
