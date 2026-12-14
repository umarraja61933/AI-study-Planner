from __future__ import annotations

import io
import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

from workflow import (
    DEFAULT_FAST_MODEL,
    DEFAULT_PRIMARY_MODEL,
    StudyPackState,
    WorkflowError,
    render_study_pack_markdown,
    run_study_pack_workflow,
)

load_dotenv()

st.set_page_config(
    page_title="AuraStudy AI — Multi-Stage Study Pack Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================================
# High-Contrast Animated Gradient Theme (All Widgets Styled Cleanly)
# =====================================================================

CUSTOM_CSS = """
<style>
@keyframes gradientFlow {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes subtleFloat {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-2px); }
}

@keyframes fadeInUp {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Main App Animated Background */
.stApp {
  background: linear-gradient(-45deg, #0b1120, #111b33, #17203f, #0d2238);
  background-size: 300% 300%;
  animation: gradientFlow 15s ease infinite;
  color: #f1f5f9;
}

/* Sidebar High-Contrast Styling */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #162038 100%) !important;
  border-right: 1px solid rgba(148, 163, 184, 0.25) !important;
}

[data-testid="stSidebar"] * {
  color: #f1f5f9 !important;
}

/* Global Text & Headings */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp p, .stMarkdown {
  color: #f8fafc !important;
}

/* Inputs, Textareas, Selectboxes */
.stApp textarea,
.stApp input[type="text"],
.stApp input[type="password"] {
  background-color: #1e293b !important;
  color: #f8fafc !important;
  border: 1.5px solid #475569 !important;
  border-radius: 10px !important;
}

.stApp textarea:focus,
.stApp input[type="text"]:focus,
.stApp input[type="password"]:focus {
  border-color: #38bdf8 !important;
  box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25) !important;
}

[data-baseweb="select"] > div {
  background-color: #1e293b !important;
  color: #f8fafc !important;
  border: 1.5px solid #475569 !important;
  border-radius: 10px !important;
}

[data-baseweb="popover"] div,
[data-baseweb="menu"] div,
ul[role="listbox"] li {
  background-color: #1e293b !important;
  color: #f8fafc !important;
}

/* File Uploader Dropzone High-Contrast Fix */
[data-testid="stFileUploaderDropzone"] {
  background: linear-gradient(135deg, #162038 0%, #1e293b 100%) !important;
  border: 2px dashed #38bdf8 !important;
  border-radius: 14px !important;
  padding: 1.2rem !important;
}

[data-testid="stFileUploaderDropzone"] * {
  color: #f1f5f9 !important;
}

[data-testid="stFileUploaderDropzone"] button {
  background-color: #0284c7 !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
}

/* Hero Banner */
.hero-box {
  background: linear-gradient(125deg, #132238 0%, #1e2952 55%, #11364b 100%);
  border: 1px solid rgba(125, 211, 252, 0.32);
  border-radius: 18px;
  padding: 1.5rem 1.8rem;
  margin-bottom: 1.1rem;
  box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
  animation: fadeInUp 0.45s ease-out, subtleFloat 6s ease-in-out infinite;
}

.hero-tag {
  display: inline-block;
  background: linear-gradient(90deg, #38bdf8, #34d399);
  color: #06101d !important;
  font-size: 0.75rem;
  font-weight: 800;
  letter-spacing: 0.05em;
  padding: 0.25rem 0.7rem;
  border-radius: 999px;
  margin-bottom: 0.55rem;
}

.hero-heading {
  font-size: 1.9rem;
  font-weight: 800;
  color: #ffffff !important;
  margin: 0 0 0.35rem 0;
}

.hero-desc {
  font-size: 0.98rem;
  color: #e2e8f0 !important;
  margin: 0;
}

/* 5-Stage Progress Grid */
.stage-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.7rem;
  margin: 0.75rem 0 1.25rem 0;
}

.stage-card {
  background-color: #162038;
  border: 1.5px solid #334155;
  border-radius: 12px;
  padding: 0.75rem 0.8rem;
  text-align: center;
  transition: transform 0.2s ease, border-color 0.2s ease;
  animation: fadeInUp 0.4s ease-out;
}

.stage-card:hover {
  transform: translateY(-2px);
  border-color: #7dd3fc;
}

.stage-card.active {
  background: linear-gradient(135deg, #0369a1, #3730a3);
  border-color: #7dd3fc;
}

.stage-card.done {
  background: linear-gradient(135deg, #065f46, #134e4a);
  border-color: #34d399;
}

.stage-title {
  font-size: 0.86rem;
  font-weight: 700;
  color: #ffffff !important;
}

.stage-sub {
  font-size: 0.76rem;
  font-weight: 600;
  color: #e2e8f0 !important;
  margin-top: 0.2rem;
}

/* Output Content Cards */
.content-card {
  background-color: #162038;
  border: 1px solid #334155;
  border-radius: 14px;
  padding: 1.1rem 1.25rem;
  margin-bottom: 0.9rem;
  animation: fadeInUp 0.35s ease-out;
}

.card-front {
  color: #7dd3fc !important;
  font-weight: 700;
  font-size: 1rem;
  margin-bottom: 0.35rem;
}

.card-back {
  color: #f8fafc !important;
  font-size: 0.95rem;
}

/* Primary Action Buttons */
.stButton > button,
.stDownloadButton > button {
  background: linear-gradient(90deg, #0284c7, #2563eb) !important;
  color: #ffffff !important;
  border: 1px solid rgba(186, 230, 253, 0.35) !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  padding: 0.6rem 1.15rem !important;
  transition: transform 0.15s ease, filter 0.2s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
  transform: translateY(-1px);
  filter: brightness(1.12);
}

@media (max-width: 900px) {
  .stage-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =====================================================================
# File Extraction & Secrets Resolution
# =====================================================================

def resolve_groq_api_key(sidebar_key: str) -> str:
    """Resolve Groq API key from Streamlit secrets, environment, or sidebar."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""

    env_key = os.getenv("GROQ_API_KEY", "")
    for candidate in (sidebar_key, secret_key, env_key):
        if candidate and candidate.strip():
            return candidate.strip()
    return ""


def extract_uploaded_text(uploaded_files: list[Any]) -> str:
    """Extract text from uploaded .txt, .md, .pdf, or .docx files."""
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


def render_stage_grid(completed_stages: set[str], active_stage: str | None) -> None:
    """Render animated 5-stage progress cards."""
    stage_defs = [
        ("planning", "1. Planning"),
        ("content", "2. Content"),
        ("assessment", "3. Assessment"),
        ("review", "4. Review"),
        ("refinement", "5. Refinement"),
    ]
    parts: list[str] = ['<div class="stage-grid">']
    for key, label in stage_defs:
        cls = "stage-card"
        status = "Pending"
        if key in completed_stages:
            cls += " done"
            status = "Completed ✓"
        elif active_stage == key:
            cls += " active"
            status = "Running..."
        parts.append(
            f'<div class="{cls}">'
            f'<div class="stage-title">{label}</div>'
            f'<div class="stage-sub">{status}</div>'
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


# =====================================================================
# Session State Initialization
# =====================================================================

if "study_state" not in st.session_state:
    st.session_state.study_state = None
if "completed_stages" not in st.session_state:
    st.session_state.completed_stages = set()
if "active_stage" not in st.session_state:
    st.session_state.active_stage = None


# =====================================================================
# Sidebar Configuration
# =====================================================================

with st.sidebar:
    st.markdown("### 🔐 Groq API & Models")
    sidebar_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Add GROQ_API_KEY in Streamlit Secrets or enter here.",
    )

    primary_model = st.selectbox(
        "Primary Model",
        options=[DEFAULT_PRIMARY_MODEL, DEFAULT_FAST_MODEL],
        index=0,
    )
    fallback_model = st.selectbox(
        "Fallback Model",
        options=[DEFAULT_FAST_MODEL, DEFAULT_PRIMARY_MODEL],
        index=0,
    )

    st.markdown("### 🎯 Learner Settings")
    learner_level = st.selectbox(
        "Learner Level",
        options=["Beginner", "Intermediate", "Advanced", "Exam Crunch"],
        index=1,
    )
    study_goal = st.text_input(
        "Study Goal",
        value="Master core concepts, key definitions, and practice questions",
    )

    resolved_key = resolve_groq_api_key(sidebar_api_key)
    if resolved_key:
        st.success("Groq API Key Ready ✓")
    else:
        st.warning("Add GROQ_API_KEY in Secrets or above.")


# =====================================================================
# Hero & Stage Tracker
# =====================================================================

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-tag">5-STAGE AGENTIC STUDY WORKFLOW</div>
        <div class="hero-heading">AuraStudy AI — Personalized Study Pack Studio</div>
        <p class="hero-desc">
            Transforms study notes, PDFs, or docs through <strong>Planning → Content → Assessment → Review → Refinement</strong> with Groq structured outputs.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

stage_placeholder = st.empty()
with stage_placeholder.container():
    render_stage_grid(st.session_state.completed_stages, st.session_state.active_stage)


# =====================================================================
# Inputs
# =====================================================================

left_col, right_col = st.columns([1.25, 1.0], gap="large")

with left_col:
    st.markdown("### 📝 Paste Study Notes")
    raw_notes = st.text_area(
        "Paste notes or lecture material",
        height=230,
        placeholder="Paste textbook notes, lecture summaries, or study material here...",
    )

with right_col:
    st.markdown("### 📂 Upload Study Files")
    uploaded_files = st.file_uploader(
        "Supported: PDF, DOCX, TXT, MD",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    extracted_file_text = extract_uploaded_text(uploaded_files) if uploaded_files else ""
    if extracted_file_text:
        st.success(f"Loaded {len(extracted_file_text):,} characters from uploaded files.")

combined_source_text = "\n\n".join(
    part for part in (raw_notes.strip(), extracted_file_text.strip()) if part
)

if st.button("🚀 Generate Personalized Study Pack", use_container_width=True):
    st.session_state.completed_stages = set()
    st.session_state.active_stage = "planning"
    status_box = st.status("Running 5-stage workflow...", expanded=True)

    def on_stage_update(stage_key: str, message: str, current_state: StudyPackState) -> None:
        order = ["planning", "content", "assessment", "review", "refinement"]
        if stage_key in order:
            idx = order.index(stage_key)
            st.session_state.completed_stages = set(order[:idx])
            st.session_state.active_stage = stage_key
        elif stage_key == "complete":
            st.session_state.completed_stages = set(order)
            st.session_state.active_stage = None

        with stage_placeholder.container():
            render_stage_grid(st.session_state.completed_stages, st.session_state.active_stage)
        status_box.write(message)

    try:
        final_state = run_study_pack_workflow(
            api_key=resolved_key,
            source_text=combined_source_text,
            learner_level=learner_level,
            study_goal=study_goal,
            primary_model=primary_model,
            fallback_model=fallback_model,
            on_stage_update=on_stage_update,
        )
        st.session_state.study_state = final_state
        status_box.update(label="All 5 stages completed!", state="complete", expanded=False)
    except WorkflowError as err:
        st.session_state.active_stage = None
        status_box.update(label="Workflow error", state="error", expanded=True)
        st.error(str(err))
    except Exception as err:
        st.session_state.active_stage = None
        status_box.update(label="Unexpected error", state="error", expanded=True)
        st.error(f"Unexpected error: {err}")


# =====================================================================
# Generated Study Pack Viewer
# =====================================================================

state: StudyPackState | None = st.session_state.study_state
if state and state.final_pack:
    fp = state.final_pack
    st.markdown("---")

    head_left, head_right = st.columns([2.5, 1.0])
    with head_left:
        st.markdown(f"## 📚 {fp.pack_title}")
        st.markdown(f'<div class="content-card">{fp.executive_summary}</div>', unsafe_allow_html=True)
    with head_right:
        if state.review:
            st.metric("Quality Score", f"{state.review.quality_score}/100")
        st.download_button(
            label="⬇️ Download Markdown (.md)",
            data=render_study_pack_markdown(state),
            file_name="personalized_study_pack.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab_guide, tab_cards, tab_quiz, tab_review = st.tabs(
        ["📖 Plan & Guide", "🃏 Flashcards", "✍️ Quiz", "🔍 Review & Logs"]
    )

    with tab_guide:
        if state.plan:
            st.markdown("### 🗓️ Study Plan Modules")
            for mod in state.plan.modules:
                st.markdown(
                    f'<div class="content-card">'
                    f"<strong>{mod.title}</strong> · <span>{mod.priority}</span> · "
                    f"<span>~{mod.estimated_minutes} min</span><br/>"
                    f"<span>{mod.objective}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("### 📘 Study Guide Sections")
        for sec in fp.sections:
            with st.expander(sec.heading, expanded=True):
                st.write(sec.explanation)
                st.markdown("**Key Takeaways:**")
                for tip in sec.key_takeaways:
                    st.markdown(f"- {tip}")

        st.markdown("### ✅ Revision Checklist")
        for idx, item in enumerate(fp.revision_checklist):
            st.checkbox(item, key=f"chk_{idx}_{hash(item)}")

    with tab_cards:
        st.markdown("### 🃏 Active Recall Flashcards")
        for idx, card in enumerate(fp.flashcards, start=1):
            st.markdown(
                f'<div class="content-card">'
                f'<div class="card-front">Card {idx} [{card.topic}]: {card.front}</div>'
                f'<div class="card-back">{card.back}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    with tab_quiz:
        st.markdown("### ✍️ Practice Quiz")
        score = 0
        for idx, q in enumerate(fp.quiz, start=1):
            st.markdown(f"**Q{idx} ({q.topic}):** {q.question}")
            ans = st.radio(
                f"Choose option for Q{idx}:",
                options=q.options,
                key=f"q_radio_{idx}",
                label_visibility="collapsed",
            )
            if ans:
                if ans == q.correct_option:
                    score += 1
                    st.success(f"Correct! {q.explanation}")
                else:
                    st.error(f"Correct Answer: {q.correct_option} — {q.explanation}")
            st.markdown("---")
        st.info(f"Score: **{score} / {len(fp.quiz)}**")

    with tab_review:
        if state.review:
            st.markdown("### 🔎 Review Report")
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

        st.markdown("### ⚙️ Stage Logs")
        for entry in state.stage_logs:
            st.markdown(f"- {entry}")
