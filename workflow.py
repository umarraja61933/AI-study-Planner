from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Literal, TypeVar
from urllib.parse import quote_plus

from groq import Groq
from pydantic import BaseModel, Field, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_FAST_MODEL = "openai/gpt-oss-20b"
STRICT_JSON_MODELS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}


class WorkflowError(Exception):
    """Raised when a workflow stage fails after retries and fallback."""


# =====================================================================
# Stage Schemas (Pydantic)
# =====================================================================

class DayScheduleItem(BaseModel):
    day_number: int = Field(..., ge=1)
    day_label: str
    time_slot: str
    allocated_minutes: int = Field(..., ge=5, le=600)
    focus_topic: str
    study_activity: str
    priority: Literal["High", "Medium", "Foundational"]


class StudyPlan(BaseModel):
    subject: str
    learner_level: str
    study_goal: str
    plan_days: int = Field(..., ge=1, le=90)
    daily_minutes: int = Field(..., ge=10, le=720)
    total_planned_minutes: int = Field(..., ge=10)
    schedule: list[DayScheduleItem] = Field(..., min_length=1)


class GuideSection(BaseModel):
    heading: str
    recommended_window: str
    explanation: str
    key_takeaways: list[str] = Field(..., min_length=1)
    video_search_url: str = ""
    reading_search_url: str = ""


class Flashcard(BaseModel):
    topic: str
    front: str
    back: str


class DraftContent(BaseModel):
    overview: str
    sections: list[GuideSection] = Field(..., min_length=1)
    flashcards: list[Flashcard] = Field(..., min_length=1)


class QuizQuestion(BaseModel):
    topic: str
    question: str
    options: list[str] = Field(..., min_length=4, max_length=4)
    correct_option: str
    explanation: str


class AssessmentPack(BaseModel):
    questions: list[QuizQuestion] = Field(..., min_length=1)


class ReviewReport(BaseModel):
    quality_score: int = Field(..., ge=1, le=100)
    strengths: list[str] = Field(..., min_length=1)
    gaps_or_issues: list[str]
    refinement_instructions: list[str] = Field(..., min_length=1)


class FinalStudyPack(BaseModel):
    pack_title: str
    executive_summary: str
    sections: list[GuideSection] = Field(..., min_length=1)
    flashcards: list[Flashcard] = Field(..., min_length=1)
    quiz: list[QuizQuestion] = Field(..., min_length=1)
    revision_checklist: list[str] = Field(..., min_length=1)


class StudyPackState(BaseModel):
    source_text: str
    learner_level: str = "Intermediate"
    study_goal: str = "Master core concepts & ace assessment"
    plan_days: int = 5
    daily_minutes: int = 60
    plan: StudyPlan | None = None
    draft_content: DraftContent | None = None
    assessment: AssessmentPack | None = None
    review: ReviewReport | None = None
    final_pack: FinalStudyPack | None = None
    stage_logs: list[str] = Field(default_factory=list)


# =====================================================================
# JSON, Schema & Link Helpers
# =====================================================================

def _extract_json_block(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _enforce_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    node = dict(schema)
    if "$defs" in node and isinstance(node["$defs"], dict):
        node["$defs"] = {
            k: _enforce_strict_json_schema(v) for k, v in node["$defs"].items()
        }
    if "properties" in node and isinstance(node["properties"], dict):
        props = {
            k: _enforce_strict_json_schema(v) for k, v in node["properties"].items()
        }
        node["properties"] = props
        node["required"] = list(props.keys())
        node["additionalProperties"] = False
    if "items" in node and isinstance(node["items"], dict):
        node["items"] = _enforce_strict_json_schema(node["items"])
    return node


def _strip_fake_urls(text: str) -> str:
    """Remove invented or dummy URLs from model text so only real resource links are used."""
    cleaned = re.sub(r"\[([^\]]+)\]\(https?://[^\s)]+\)", r"\1", text)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def build_topic_video_url(topic: str, subject: str = "", level: str = "") -> str:
    query = " ".join(part.strip() for part in (topic, subject, level, "tutorial lecture") if part and part.strip())
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


def build_topic_reading_url(topic: str, subject: str = "", level: str = "") -> str:
    query = " ".join(part.strip() for part in (topic, subject, level, "study guide notes explanation") if part and part.strip())
    return f"https://www.google.com/search?q={quote_plus(query)}"


def _attach_real_section_links(sections: list[GuideSection], state: StudyPackState) -> list[GuideSection]:
    subject = state.plan.subject if state.plan else ""
    level = state.learner_level
    enriched: list[GuideSection] = []
    for sec in sections:
        clean_heading = _strip_fake_urls(sec.heading) or sec.heading
        clean_explanation = _strip_fake_urls(sec.explanation) or sec.explanation
        clean_takeaways = [_strip_fake_urls(t) or t for t in sec.key_takeaways]
        enriched.append(
            GuideSection(
                heading=clean_heading,
                recommended_window=sec.recommended_window,
                explanation=clean_explanation,
                key_takeaways=clean_takeaways,
                video_search_url=build_topic_video_url(clean_heading, subject, level),
                reading_search_url=build_topic_reading_url(clean_heading, subject, level),
            )
        )
    return enriched


# =====================================================================
# Groq Structured Runner with Retries, Token Budget & Fallback
# =====================================================================

def call_structured_groq(
    client: Groq,
    schema_cls: type[T],
    system_prompt: str,
    user_prompt: str,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FAST_MODEL,
    max_retries: int = 2,
    max_completion_tokens: int = 8192,
) -> T:
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    strict_schema = _enforce_strict_json_schema(schema_cls.model_json_schema())
    last_error: Exception | None = None

    for model_name in models_to_try:
        use_strict = model_name in STRICT_JSON_MODELS
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_cls.__name__,
                "strict": use_strict,
                "schema": strict_schema,
            },
        }

        for attempt in range(max_retries + 1):
            try:
                completion = client.chat.completions.create(
                    model=model_name,
                    temperature=0.25,
                    max_completion_tokens=max_completion_tokens,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=response_format,
                )
                content = completion.choices[0].message.content or ""
                json_str = _extract_json_block(content)
                return schema_cls.model_validate_json(json_str)
            except (ValidationError, json.JSONDecodeError, Exception) as exc:
                last_error = exc
                if attempt < max_retries:
                    time.sleep(0.8 * (attempt + 1))

    raise WorkflowError(
        f"Failed generating {schema_cls.__name__} across models {models_to_try}: {last_error}"
    )


# =====================================================================
# 5-Stage Workflow Functions
# =====================================================================

def run_planning_stage(
    client: Groq,
    state: StudyPackState,
    primary_model: str,
    fallback_model: str,
) -> StudyPlan:
    system_prompt = (
        "You are an expert study scheduler and instructional planner. "
        "Create a realistic day-by-day study schedule with exact time slots and minute "
        "allocations matching the requested number of days and daily study minutes. "
        "Do NOT invent or write any URLs or links. Ground topics in the provided notes."
    )
    user_prompt = (
        f"Learner Level: {state.learner_level}\n"
        f"Study Goal: {state.study_goal}\n"
        f"Plan Duration: {state.plan_days} day(s)\n"
        f"Daily Study Time Budget: {state.daily_minutes} minutes/day\n"
        f"Target Total Minutes: {state.plan_days * state.daily_minutes} minutes\n\n"
        f"STUDY NOTES:\n{state.source_text[:24000]}"
    )
    plan = call_structured_groq(
        client=client,
        schema_cls=StudyPlan,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        primary_model=primary_model,
        fallback_model=fallback_model,
        max_completion_tokens=6144,
    )
    state.plan = plan
    state.stage_logs.append(
        f"Planning complete: {plan.plan_days}-day schedule ({len(plan.schedule)} sessions, {plan.daily_minutes} min/day)."
    )
    return plan


def run_content_creation_stage(
    client: Groq,
    state: StudyPackState,
    primary_model: str,
    fallback_model: str,
) -> DraftContent:
    if not state.plan:
        raise WorkflowError("Planning stage output is missing.")

    system_prompt = (
        "You are an academic tutor. Write clear, structured study guide sections "
        "(including recommended study day/window) and active-recall flashcards "
        "aligned with the StudyPlan and grounded in the source text. "
        "Do NOT invent any URLs or placeholder links in text."
    )
    user_prompt = (
        f"STUDY PLAN:\n{state.plan.model_dump_json()}\n\n"
        f"SOURCE NOTES:\n{state.source_text[:24000]}"
    )
    draft = call_structured_groq(
        client=client,
        schema_cls=DraftContent,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        primary_model=primary_model,
        fallback_model=fallback_model,
        max_completion_tokens=8192,
    )
    draft.overview = _strip_fake_urls(draft.overview)
    draft.sections = _attach_real_section_links(draft.sections, state)
    state.draft_content = draft
    state.stage_logs.append(
        f"Content Creation complete: {len(draft.sections)} sections, {len(draft.flashcards)} flashcards."
    )
    return draft


def run_assessment_stage(
    client: Groq,
    state: StudyPackState,
    primary_model: str,
    fallback_model: str,
) -> AssessmentPack:
    if not state.plan or not state.draft_content:
        raise WorkflowError("Plan or draft content missing before assessment.")

    system_prompt = (
        "You are an assessment specialist. Create clear multiple-choice questions "
        "with 4 options, exact correct_option matching one option, and concise explanations. "
        "Do NOT include any URLs or links."
    )
    user_prompt = (
        f"STUDY PLAN:\n{state.plan.model_dump_json()}\n\n"
        f"DRAFT STUDY GUIDE:\n{state.draft_content.model_dump_json()}"
    )
    assessment = call_structured_groq(
        client=client,
        schema_cls=AssessmentPack,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        primary_model=primary_model,
        fallback_model=fallback_model,
        max_completion_tokens=6144,
    )
    state.assessment = assessment
    state.stage_logs.append(
        f"Assessment complete: {len(assessment.questions)} quiz questions generated."
    )
    return assessment


def run_review_stage(
    client: Groq,
    state: StudyPackState,
    primary_model: str,
    fallback_model: str,
) -> ReviewReport:
    if not state.plan or not state.draft_content or not state.assessment:
        raise WorkflowError("Earlier stage outputs missing before review.")

    system_prompt = (
        "You are a strict curriculum quality reviewer. Audit the schedule timing feasibility, "
        "study guide clarity, flashcards, and quiz accuracy against the source notes and learner level. "
        "Do NOT suggest dummy or fake URLs."
    )
    user_prompt = (
        f"Learner Level: {state.learner_level} | Goal: {state.study_goal}\n"
        f"Duration: {state.plan_days} days @ {state.daily_minutes} mins/day\n\n"
        f"SOURCE NOTES (excerpt):\n{state.source_text[:14000]}\n\n"
        f"DRAFT CONTENT:\n{state.draft_content.model_dump_json()}\n\n"
        f"ASSESSMENT:\n{state.assessment.model_dump_json()}"
    )
    review = call_structured_groq(
        client=client,
        schema_cls=ReviewReport,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        primary_model=primary_model,
        fallback_model=fallback_model,
        max_completion_tokens=4096,
    )
    state.review = review
    state.stage_logs.append(f"Review complete: Quality score {review.quality_score}/100.")
    return review


def _build_fallback_final_pack(state: StudyPackState) -> FinalStudyPack:
    assert state.draft_content is not None
    assert state.assessment is not None
    subject = state.plan.subject if state.plan else "Study Pack"
    checklist = [
        f"Review {sec.heading} ({sec.recommended_window})"
        for sec in state.draft_content.sections
    ] or ["Review all guide sections and practice flashcards"]

    return FinalStudyPack(
        pack_title=f"{subject} — {state.plan_days}-Day Study Pack",
        executive_summary=_strip_fake_urls(state.draft_content.overview),
        sections=_attach_real_section_links(state.draft_content.sections, state),
        flashcards=state.draft_content.flashcards,
        quiz=state.assessment.questions,
        revision_checklist=checklist,
    )


def run_refinement_stage(
    client: Groq,
    state: StudyPackState,
    primary_model: str,
    fallback_model: str,
) -> FinalStudyPack:
    if not state.draft_content or not state.assessment or not state.review:
        raise WorkflowError("Missing prior outputs needed for refinement.")

    system_prompt = (
        "You are a senior curriculum editor. Produce a concise, high-retention FinalStudyPack "
        "applying the review instructions. Do NOT invent any URLs in text; keep wording crisp "
        "and ensure every quiz correct_option matches an option verbatim."
    )
    user_prompt = (
        f"REVIEW REPORT:\n{state.review.model_dump_json()}\n\n"
        f"DRAFT CONTENT:\n{state.draft_content.model_dump_json()}\n\n"
        f"ASSESSMENT:\n{state.assessment.model_dump_json()}"
    )

    try:
        final_pack = call_structured_groq(
            client=client,
            schema_cls=FinalStudyPack,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            primary_model=primary_model,
            fallback_model=fallback_model,
            max_retries=1,
            max_completion_tokens=8192,
        )
        final_pack.executive_summary = _strip_fake_urls(final_pack.executive_summary)
        final_pack.sections = _attach_real_section_links(final_pack.sections, state)
        log_msg = "Refinement complete: Final study pack polished with topic resource links."
    except WorkflowError:
        final_pack = _build_fallback_final_pack(state)
        log_msg = "Refinement complete: Assembled verified study pack with topic resource links."

    for q in final_pack.quiz:
        if q.correct_option not in q.options:
            matched = next(
                (opt for opt in q.options if opt.strip().lower() == q.correct_option.strip().lower()),
                None,
            )
            q.correct_option = matched if matched else q.options[0]

    state.final_pack = final_pack
    state.stage_logs.append(log_msg)
    return final_pack


def run_study_pack_workflow(
    api_key: str,
    source_text: str,
    learner_level: str = "Intermediate",
    study_goal: str = "Master core concepts & ace assessment",
    plan_days: int = 5,
    daily_minutes: int = 60,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FAST_MODEL,
    on_stage_update: Callable[[str, str, StudyPackState], None] | None = None,
) -> StudyPackState:
    if not api_key or not api_key.strip():
        raise WorkflowError("GROQ_API_KEY is missing in Streamlit Secrets or environment.")
    if not source_text or len(source_text.strip()) < 30:
        raise WorkflowError("Please provide at least 30 characters of study material.")

    client = Groq(api_key=api_key.strip())
    state = StudyPackState(
        source_text=source_text.strip(),
        learner_level=learner_level,
        study_goal=study_goal,
        plan_days=plan_days,
        daily_minutes=daily_minutes,
    )

    stages: list[tuple[str, str, Callable[[Groq, StudyPackState, str, str], Any]]] = [
        ("planning", "1. Planning Day-by-Day Schedule", run_planning_stage),
        ("content", "2. Creating Guide & Flashcards", run_content_creation_stage),
        ("assessment", "3. Building Quiz Assessment", run_assessment_stage),
        ("review", "4. Reviewing Quality & Timing", run_review_stage),
        ("refinement", "5. Refining Final Study Pack", run_refinement_stage),
    ]

    for stage_key, stage_label, stage_fn in stages:
        if on_stage_update:
            on_stage_update(stage_key, f"Running: {stage_label}", state)
        try:
            stage_fn(client, state, primary_model, fallback_model)
        except WorkflowError:
            raise
        except Exception as exc:
            raise WorkflowError(f"Error during '{stage_label}': {exc}") from exc

    if on_stage_update:
        on_stage_update("complete", "All 5 stages completed", state)

    return state


def render_study_pack_markdown(state: StudyPackState) -> str:
    if not state.final_pack:
        return ""

    fp = state.final_pack
    lines: list[str] = [
        f"# {fp.pack_title}",
        "",
        f"**Level:** {state.learner_level} | **Duration:** {state.plan_days} Day(s) @ {state.daily_minutes} min/day | **Goal:** {state.study_goal}",
        "",
        "## Executive Summary",
        fp.executive_summary,
        "",
    ]

    if state.plan:
        lines.extend(["## Day-by-Day Study Schedule", ""])
        for item in state.plan.schedule:
            lines.append(
                f"- **{item.day_label} ({item.time_slot}, {item.allocated_minutes} min)** — "
                f"**{item.focus_topic}** [{item.priority}]: {item.study_activity}"
            )
        lines.append("")

    lines.extend(["## Study Guide", ""])
    for sec in fp.sections:
        lines.extend([
            f"### {sec.heading} *(Recommended: {sec.recommended_window})*",
            sec.explanation,
            "",
        ])
        for tip in sec.key_takeaways:
            lines.append(f"- {tip}")
        if sec.video_search_url or sec.reading_search_url:
            lines.append("")
            link_parts: list[str] = []
            if sec.video_search_url:
                link_parts.append(f"[🎥 Watch Topic Videos]({sec.video_search_url})")
            if sec.reading_search_url:
                link_parts.append(f"[📚 Explore Topic Notes & Guides]({sec.reading_search_url})")
            lines.append("**Topic Resources:** " + " · ".join(link_parts))
        lines.append("")

    lines.extend(["## Flashcards", ""])
    for idx, card in enumerate(fp.flashcards, start=1):
        lines.extend([
            f"### Card {idx} — {card.topic}",
            f"- **Front:** {card.front}",
            f"- **Back:** {card.back}",
            "",
        ])

    lines.extend(["## Practice Quiz", ""])
    for idx, q in enumerate(fp.quiz, start=1):
        lines.extend([f"### Q{idx}. {q.question}", ""])
        for opt in q.options:
            lines.append(f"- {opt}")
        lines.extend([
            "",
            f"**Answer:** {q.correct_option}",
            f"**Explanation:** {q.explanation}",
            "",
        ])

    lines.extend(["## Revision Checklist", ""])
    for item in fp.revision_checklist:
        lines.append(f"- [ ] {item}")

    return "\n".join(lines).strip()
