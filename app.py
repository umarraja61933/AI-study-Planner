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
# High-Contrast Animated Gradient UI Theme
# =====================================================================

CUSTOM_CSS = """
<style>
@keyframes gradientShift {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes pulseGlow {
  0%, 100% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.35); }
  50% { box-shadow: 0 0 22px 4px rgba(167, 139, 250, 0.35); }
}

@keyframes fadeSlideUp {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

.stApp {
  background: linear-gradient(-45deg, #090d16, #111827, #17153b, #0c192c);
  background-size: 320% 320%;
  animation: gradientShift 16s ease infinite;
  color: #f8fafc;
}

/* High-contrast typography overrides */
h1, h2, h3, h4, p, label, .stMarkdown {
  color: #f8fafc !important;
}

.hero-banner {
  background: linear-gradient(120deg, rgba(15, 23, 42, 0.92), rgba(30, 27, 75, 0.90), rgba(12, 74, 110, 0.88));
  border: 1px solid rgba(148, 163, 184, 0.28);
  border-radius: 18px;
  padding: 1.6rem 1.8rem;
  margin-bottom: 1.2rem;
  animation: fadeSlideUp 0.5s ease-out, pulseGlow 5s ease-in-out infinite;
}

.hero-badge {
  display: inline-block;
  padding: 0.28rem 0.75rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: #090d16 !important;
  background: linear-gradient(90deg, #38bdf8, #34d399);
  margin-bottom: 0.6rem;
}

.hero-title {
  font-size: 2rem;
  font-weight: 800;
  line-height: 1.2;
  margin: 0 0 0.45rem 0;
  color: #ffffff !important;
}

.hero-sub {
  font-size: 1rem;
  color: #e2e8f0 !important;
  margin: 0;
}

.stage-strip {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.65rem;
  margin: 0.8rem 0 1.3rem 0;
}

.stage-pill {
  background: rgba(15, 23, 42, 0.88);
  border: 1px solid rgba(148, 163, 184, 0.25);
  border-radius: 12px;
  padding: 0.7rem 0.8rem;
  text-align: center;
  transition: transform 0.2s ease, border-color 0.2s ease;
  animation: fadeSlideUp 0.4s ease-out;
}

.stage-pill:hover {
  transform: translateY(-2px);
  border-color: #38bdf8;
}

.stage-pill.active {
  border-color: #38bdf8;
  background: linear-gradient(135deg, rgba(14, 116, 144, 0.55), rgba(79, 70, 229, 0.45));
}

.stage-pill.done {
  border-color: #34d399;
  background: linear-gradient(135deg, rgba(6, 95, 70, 0.5), rgba(15, 23, 42, 0.9));
}

.stage-name {
  font-size: 0.82rem;
  font-weight: 700;
  color: #f8fafc !important;
}

.stage-status {
  font-size: 0.74rem;
  color: #cbd5e1 !important;
  margin-top: 0.2rem;
}

.glass-card {
  background: rgba(15, 23, 42, 0.88);
  border: 1px solid rgba(148, 163, 184, 0.24);
  border-radius: 14px;
  padding: 1.1rem 1.25rem;
  margin-bottom: 0.9rem;
  animation: fadeSlideUp 0.35s ease-out;
}

.flashcard-front {
  color: #7dd3fc !important;
  font-weight: 700;
  font-size: 1rem;
  margin-bottom: 0.4rem;
}

.flashcard-back {
  color: #f8fafc !important;
  font-size: 0.95rem;
}

/* Button styling with high contrast */
.stButton > button {
  background: linear-gradient(90deg, #0284c7, #4f46e5) !important;
  color: #ffffff !important;
  border: 1px solid rgba(255, 255, 255, 0.2) !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  padding: 0.55rem 1.1rem !important;
  transition: transform 0.15s ease, filter 0.2s ease !important;
}

.stButton > button:hover {
  transform: translateY(-1px);
  filter: brightness(1.12);
}

/* Input contrast */
textarea, input[type="text"], input[type="password"] {
  background-color: #0f172a !important;
  color: #f8fafc !important;
  border: 1px solid rgba(148, 163, 184, 0.38) !important;
}

@media (max-width: 900px) {
  .stage-strip {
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


def render_stage_strip(completed_stages: set[str], active_stage: str | None) -> None:
    """Render animated 5-stage progress pills."""
    stage_defs = [
        ("planning", "1. Planning"),
        ("content", "2. Content"),
        ("assessment", "3. Assessment"),
        ("review", "4. Review"),
        ("refinement", "5. Refinement"),
    ]
    pills_html: list[str] = ['<div class="stage-strip">']
    for key, label in stage_defs:
        css_cls = "stage-pill"
        status_text = "Pending"
        if key in completed_stages:
            css_cls += " done"
            status_text = "Completed"
        elif active_stage == key:
            css_cls += " active"
            status_text = "Running..."
        pills_html.append(
            f'<div class="{css_cls}">'
            f'<div class="stage-name">{label}</div>'
            f'<div class="stage-status">{status_text}</div>'
            f"</div>"
        )
    pills_html.append("</div>")
    st.markdown("".join(pills_html), unsafe_allow_html=True)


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
# Sidebar Configuration (API Key + Models + Learner Settings)
# =====================================================================

with st.sidebar:
    st.markdown("### 🔐 Groq API & Model Settings")
    sidebar_api_key = st.text_input(
        "Groq API Key (optional if set in Secrets)",
        type="password",
        placeholder="gsk_...",
        help="Add GROQ_API_KEY in Streamlit Secrets on deploy, or enter here.",
    )

    primary_model = st.selectbox(
        "Primary Reasoning Model",
        options=[DEFAULT_PRIMARY_MODEL, DEFAULT_FAST_MODEL],
        index=0,
    )
    fallback_model = st.selectbox(
        "Fallback Model",
        options=[DEFAULT_FAST_MODEL, DEFAULT_PRIMARY_MODEL],
        index=0,
    )

    st.markdown("### 🎯 Personalization")
    learner_level = st.selectbox(
        "Learner Level",
        options=["Beginner", "Intermediate", "Advanced", "Exam Crunch"],
        index=1,
    )
    study_goal = st.text_input(
        "Study Objective",
        value="Master core concepts, memorize key definitions, and test recall",
    )

    resolved_key = resolve_groq_api_key(sidebar_api_key)
    if resolved_key:
        st.success("Groq API key detected.")
    else:
        st.warning("No API key found yet. Add GROQ_API_KEY in Secrets or above.")


# =====================================================================
# Hero Header & Stage Tracker
# =====================================================================

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">5-STAGE AGENTIC STUDY PIPELINE</div>
        <div class="hero-title">AuraStudy AI — Personalized Study Pack Studio</div>
        <p class="hero-sub">
            Decomposes raw notes, PDFs, or docs into <strong>Plan -> Content -> Quiz -> Review -> Refined Pack</strong>
            with structured context passing and Groq inference.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

stage_slot = st.empty()
with stage_slot.container():
    render_stage_strip(st.session_state.completed_stages, st.session_state.active_stage)


# =====================================================================
# Input Area
# =====================================================================

col_left, col_right = st.columns([1.25, 1.0], gap="large")

with col_left:
    st.markdown("### 📝 Paste Study Notes or Lecture Material")
    raw_notes = st.text_area(
        "Source Notes",
        height=240,
        placeholder="Paste textbook chapters, lecture transcripts, or bulleted study notes here...",
    )

with col_right:
    st.markdown("### 📂 Upload Study Files (.pdf, .docx, .txt, .md)")
    uploaded_files = st.file_uploader(
        "Upload one or more files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    extracted_file_text = extract_uploaded_text(uploaded_files) if uploaded_files else ""
    if extracted_file_text:
        st.info(f"Extracted {len(extracted_file_text):,} characters from uploaded files.")

combined_source_text = "\n\n".join(
    part for part in (raw_notes.strip(), extracted_file_text.strip()) if part
)

generate_clicked = st.button("🚀 Generate Personalized Study Pack", use_container_width=True)

if generate_clicked:
    st.session_state.completed_stages = set()
    st.session_state.active_stage = "planning"
    status_box = st.status("Running 5-stage study pack workflow...", expanded=True)

    def handle_stage_update(stage_key: str, message: str, current_state: StudyPackState) -> None:
        order = ["planning", "content", "assessment", "review", "refinement"]
        if stage_key in order:
            idx = order.index(stage_key)
            st.session_state.completed_stages = set(order[:idx])
            st.session_state.active_stage = stage_key
        elif stage_key == "complete":
            st.session_state.completed_stages = set(order)
            st.session_state.active_stage = None

        with stage_slot.container():
            render_stage_strip(st.session_state.completed_stages, st.session_state.active_stage)
        status_box.write(message)

    try:
        final_state = run_study_pack_workflow(
            api_key=resolved_key,
            source_text=combined_source_text,
            learner_level=learner_level,
            study_goal=study_goal,
            primary_model=primary_model,
            fallback_model=fallback_model,
            on_stage_update=handle_stage_update,
        )
        st.session_state.study_state = final_state
        status_box.update(label="Study pack generation complete!", state="complete", expanded=False)
    except WorkflowError as err:
        st.session_state.active_stage = None
        status_box.update(label="Workflow encountered an error", state="error", expanded=True)
        st.error(str(err))
    except Exception as err:
        st.session_state.active_stage = None
        status_box.update(label="Unexpected error", state="error", expanded=True)
        st.error(f"Unexpected error: {err}")


# =====================================================================
# Study Pack Output & Interactive Practice
# =====================================================================

state: StudyPackState | None = st.session_state.study_state
if state and state.final_pack:
    fp = state.final_pack

    st.markdown("---")
    top_left, top_right = st.columns([2.4, 1.0])
    with top_left:
        st.markdown(f"## 📚 {fp.pack_title}")
        st.markdown(f'<div class="glass-card">{fp.executive_summary}</div>', unsafe_allow_html=True)
    with top_right:
        if state.review:
            st.metric("Quality Audit Score", f"{state.review.quality_score}/100")
        md_export = render_study_pack_markdown(state)
        st.download_button(
            label="⬇️ Download Study Pack (.md)",
            data=md_export,
            file_name="personalized_study_pack.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab_guide, tab_cards, tab_quiz, tab_audit = st.tabs(
        ["📖 Study Guide & Plan", "🃏 Flashcards", "✍️ Interactive Quiz", "🔍 Review & Stage Logs"]
    )

    with tab_guide:
        if state.plan:
            st.markdown("### 🗓️ Planned Modules")
            for mod in state.plan.modules:
                st.markdown(
                    f'<div class="glass-card">'
                    f"<strong>{mod.title}</strong> · <em>{mod.priority}</em> · "
                    f"<span>~{mod.estimated_minutes} min</span><br/>"
                    f"<span>{mod.objective}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("### 📘 Refined Guide Sections")
        for sec in fp.sections:
            with st.expander(sec.heading, expanded=True):
                st.write(sec.explanation)
                st.markdown("**Key Takeaways:**")
                for takeaway in sec.key_takeaways:
                    st.markdown(f"- {takeaway}")

        st.markdown("### ✅ Revision Checklist")
        for item in fp.revision_checklist:
            st.checkbox(item, key=f"rev_{hash(item)}")

    with tab_cards:
        st.markdown("### 🃏 Active Recall Flashcards")
        for idx, card in enumerate(fp.flashcards, start=1):
            st.markdown(
                f'<div class="glass-card">'
                f'<div class="flashcard-front">Card {idx} [{card.topic}]: {card.front}</div>'
                f'<div class="flashcard-back">{card.back}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    with tab_quiz:
        st.markdown("### ✍️ Self-Assessment Quiz")
        score = 0
        for idx, q in enumerate(fp.quiz, start=1):
            st.markdown(f"**Q{idx} ({q.topic}):** {q.question}")
            choice = st.radio(
                f"Select an answer for Q{idx}:",
                options=q.options,
                key=f"quiz_q_{idx}",
                label_visibility="collapsed",
            )
            if choice:
                if choice == q.correct_option:
                    score += 1
                    st.success(f"Correct! {q.explanation}")
                else:
                    st.error(f"Answer: {q.correct_option} — {q.explanation}")
            st.markdown("---")
        st.info(f"Current Quiz Score: **{score} / {len(fp.quiz)}**")

    with tab_audit:
        if state.review:
            st.markdown("### 🔎 Quality Review Findings")
            st.markdown("**Strengths:**")
            for s in state.review.strengths:
                st.markdown(f"- {s}")
            if state.review.gaps_or_issues:
                st.markdown("**Gaps Addressed During Refinement:**")
                for g in state.review.gaps_or_issues:
                    st.markdown(f"- {g}")
            st.markdown("**Refinement Directives Applied:**")
            for r in state.review.refinement_instructions:
                st.markdown(f"- {r}")

        st.markdown("### ⚙️ Pipeline Execution Logs")
        for log in state.stage_logs:
            st.markdown(f"- {log}")
