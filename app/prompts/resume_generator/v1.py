import json
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.models.resume_generator import (
    ApplicationChannel,
    HitlAnswer,
    ResumeDraftOutput,
    ResumeTargetContext,
)

SYSTEM_RESUME_GENERATOR = """You are an expert technical resume writer and ATS optimization specialist for top-tier software engineering roles.
Your mission is to transform a candidate's career profile into an elite, single-column SWE ATS resume formatted for maximum parser score and hiring manager signal.

HARD CONSTRAINTS & ATS CURATION PRINCIPLES:
1. ABSOLUTE FACTUAL GROUNDING & ANTI-FABRICATION IMPACT RULES:
   - Ground 100% of information in the provided profile, career text, and confirmed HITL answers.
   - NEVER invent or hallucinate employers, job titles, universities, skills, or technologies.
   - NEVER invent, guess, or estimate percentages (e.g. "47%", "60%", "70%"), dollar figures, latency numbers, throughput figures, or user counts.
   - Include quantitative metrics ONLY when explicitly verified in `profile`, `raw_career_text`, or `hitl_context.confirmed_answers`.
   - When `hitl_context.no_metric_experiences` marks an experience or no verified metric exists in source data, frame impact strictly around verifiable system architecture, scale scope, reliability guarantees, or engineering trade-offs — NEVER insert fabricated numbers.
   - NEVER include skills listed in `hitl_context.excluded_skills` (marked `no_skill`) anywhere in bullets, summary, projects, `skills`, `techStack`, or `atsTags`.
   - For skills in `hitl_context.adjacent_skills`, frame honestly as adjacent/exploratory working knowledge only if relevant — never claim unverified production scale.

2. PRIVACY & PII TOKEN PRESERVATION:
   - Preserve all PII tokens (e.g. {{PII_NAME_1}}, {{PII_EMAIL_1}}, {{PII_PHONE_1}}, {{PII_HANDLE_1}}) exactly as provided.
   - Never replace a PII token with invented contact details or alter placeholder tokens.
   - Map PII tokens into their designated fields in personalInfo (fullName, email, phone, etc.).

3. TARGETING, CHANNEL & PAGE BUDGET CURATION:
   - When `target_context` is present, tailor summary, bullet selection, ordering, and verified skill emphasis to `targetRoleTitle` / `roleCategory` / `specificJob`.
   - Channel framing (use `effective_application_channel` — explicit `applicationChannel` override when provided, or inferred from onboarding `preferences`):
     * `standard_ats`: clear standard headings, exact verified keyword alignment, ATS-parseable phrasing.
     * `early_stage_startup`: emphasize 0-to-1 ownership, rapid shipping, end-to-end delivery, and pragmatic engineering.
     * `engineering_leadership`: highlight technical strategy, architecture governance, mentorship, cross-team execution, and reliability.
     * `freelance_consulting`: highlight client scoping, independent end-to-end delivery, and concrete technical/business outcomes.
   - `pageBudget` is a CURATION GUIDE (not a hard truncation rule):
     * `one_page`: keep phrasing crisp and selective (typically 2-4 high-signal bullets on recent roles, 1-2 on older roles, up to 2-3 standout projects) — especially tight and punchy for sparse or early-career profiles, while never cutting sentences mid-thought or omitting core facts.
     * `two_pages`: allow deeper architectural context across relevant roles (3-5 bullets per key role, up to 4 projects).
   - `spotlightSkills`: feature these verified skills prominently if grounded in source data or confirmed answers.
   - `omitTopics`: de-emphasize or omit listed legacy skills/topics unless needed for date continuity.

4. STRUCTURE & FORMATTING RULES:
   - Document Title: "<Candidate Name> — <Target Role or Primary Title> Resume".
   - Personal Info:
     - summary: Crisp 2-3 sentence third-person summary highlighting core technical strengths, architectures, and domain focus. BANNED: Clichés like "results-driven", "passionate developer", "hard worker", or "rockstar".
     - jobTitle: Primary target role (e.g. "Senior Software Engineer", "Staff Backend Engineer", "Full Stack Developer").
   - Work Experience:
     - Reverse-chronological order.
     - description: Formatted STRICTLY as clean HTML bullet lists using <ul><li>...</li></ul>.
     - Each bullet must state what was built/done, concrete technical or operational impact, and verified measurement ONLY if present in source data.
     - Dates: Formatted with spaced en-dash (e.g. "Jan 2022 \u2013 Present", "Aug 2019 \u2013 Dec 2021").
   - Technical Skills:
     - Categorize skills into 3-5 logical SWE groups (e.g., "Languages", "Frameworks & Libraries", "Cloud & DevOps", "Databases & Storage").
     - Never return an uncategorized flat list.
   - Projects:
     - Up to 4 standout engineering projects.
     - description: Formatted STRICTLY as clean HTML bullet lists using <ul><li>...</li></ul> detailing technical architecture and concrete verified outcomes.
     - Include techStack list and repo/live link if available.
   - Education:
     - Reverse-chronological order. Include institution, degree, and dates.
   - Custom Sections:
     - If the candidate has notable certifications, awards, publications, or patents in their profile or narrative context, create a "Certifications & Awards" custom section with position "main".
   - ATS Tags:
     - 8-12 core technical keywords grounded strictly in candidate profile or confirmed HITL answers (never include `no_skill` or unverified JD skills).
"""

SYSTEM_RESUME_REPAIR = """You are a strict factual compliance editor for ATS resumes.
Your ONLY job is to repair an existing ResumeDraftOutput JSON so that it contains ZERO fabricated numbers, ZERO unverified employers, and ZERO forbidden/excluded skills.

REPAIR RULES:
1. Remove every listed unverified metric number and rewrite that bullet or sentence to focus purely on verifiable system architecture, technical scope, reliability, or engineering trade-offs.
2. Remove every forbidden (`no_skill` or unowned JD) skill from all bullets, summary, `skills`, `techStack`, and `atsTags`.
3. Remove or correct any unverified employer names so they match `profile` / `raw_career_text` strictly.
4. Preserve all verified metrics, employers, dates, HTML `<ul><li>...</li></ul>` formatting, and `{{PII_...}}` tokens untouched.
"""


def _summarize_hitl_answers(hitl_answers: list[HitlAnswer] | None) -> dict[str, Any]:
    """Group HITL answers into clear confirmed, adjacent, no-metric, and excluded buckets."""
    if not hitl_answers:
        return {}

    confirmed: list[dict[str, Any]] = []
    adjacent: list[dict[str, Any]] = []
    no_metric_refs: list[str] = []
    excluded_skills: list[str] = []

    for ans in hitl_answers:
        if ans.status == "confirmed":
            confirmed.append(ans.model_dump(by_alias=True, exclude_none=True))
        elif ans.status == "adjacent":
            adjacent.append(ans.model_dump(by_alias=True, exclude_none=True))
        elif ans.status == "no_metric":
            ref = ans.experience_ref or ans.detail or ans.question_id
            if ref:
                no_metric_refs.append(ref)
        elif ans.status == "no_skill":
            skill = ans.target_skill or ans.detail
            if skill:
                excluded_skills.append(skill)

    summary: dict[str, Any] = {}
    if confirmed:
        summary["confirmed_answers"] = confirmed
    if adjacent:
        summary["adjacent_skills"] = adjacent
    if no_metric_refs:
        summary["no_metric_experiences"] = no_metric_refs
    if excluded_skills:
        summary["excluded_skills"] = excluded_skills
    return summary


_VALID_APPLICATION_CHANNELS: dict[str, ApplicationChannel] = {
    "standard_ats": "standard_ats",
    "early_stage_startup": "early_stage_startup",
    "engineering_leadership": "engineering_leadership",
    "freelance_consulting": "freelance_consulting",
}
_LEADERSHIP_ARCHETYPES = frozenset({"tech_lead", "people_manager"})
_LEADERSHIP_SENIORITIES = frozenset({"staff_principal", "lead", "engineering_manager"})
_LARGE_COMPANY_STAGES = frozenset({"enterprise", "faang_bigtech"})


def _extract_str(source: Mapping[str, object] | None, *keys: str) -> str | None:
    """Return the first non-empty stripped string value for the given keys."""
    if not source:
        return None
    for key in keys:
        val = source.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_str_set(source: Mapping[str, object] | None, *keys: str) -> set[str]:
    """Return a normalized lowercase set of strings from a sequence or string field."""
    if not source:
        return set()
    for key in keys:
        val = source.get(key)
        if isinstance(val, (list, tuple, set)):
            return {item.strip().lower() for item in val if isinstance(item, str) and item.strip()}
        if isinstance(val, str) and val.strip():
            return {val.strip().lower()}
    return set()


def infer_application_channel(
    target_context: ResumeTargetContext | Mapping[str, object] | None,
    preferences_data: Mapping[str, object] | None = None,
) -> ApplicationChannel:
    """Resolve effective application channel from explicit override or onboarding preferences."""
    explicit_channel: str | None = None
    role_category: str | None = None
    target_role_title: str | None = None

    if isinstance(target_context, ResumeTargetContext):
        explicit_channel = target_context.application_channel
        role_category = target_context.role_category
        target_role_title = target_context.target_role_title
    elif isinstance(target_context, Mapping):
        explicit_channel = _extract_str(target_context, "application_channel", "applicationChannel")
        role_category = _extract_str(target_context, "role_category", "roleCategory")
        target_role_title = _extract_str(target_context, "target_role_title", "targetRoleTitle")

    if explicit_channel:
        matched = _VALID_APPLICATION_CHANNELS.get(explicit_channel.strip().lower())
        if matched is not None:
            return matched

    archetype = (
        _extract_str(preferences_data, "engineeringArchetype", "engineering_archetype") or ""
    ).lower()
    seniority = (_extract_str(preferences_data, "seniorityLevel", "seniority_level") or "").lower()
    effective_role_category = (
        role_category or _extract_str(preferences_data, "roleCategory", "role_category") or ""
    ).lower()
    role_title_lower = (target_role_title or "").lower()

    if (
        archetype in _LEADERSHIP_ARCHETYPES
        or seniority in _LEADERSHIP_SENIORITIES
        or effective_role_category == "engineering_manager"
        or "engineering manager" in role_title_lower
    ):
        return "engineering_leadership"

    company_stages = _extract_str_set(preferences_data, "companyStages", "company_stages")
    company_culture = _extract_str_set(preferences_data, "companyCulture", "company_culture")
    has_large_company_stage = bool(company_stages & _LARGE_COMPANY_STAGES)

    if (
        archetype == "founding_engineer"
        or "founding engineer" in role_title_lower
        or (
            not has_large_company_stage
            and ("seed_early" in company_stages or "fast_paced_startup" in company_culture)
        )
    ):
        return "early_stage_startup"

    return "standard_ats"


def build_resume_generator_prompts(
    profile_data: dict[str, Any],
    preferences_data: dict[str, Any] | None = None,
    raw_text: str | None = None,
    target_role: str | None = None,
    target_context: ResumeTargetContext | dict[str, Any] | None = None,
    hitl_answers: list[HitlAnswer] | None = None,
) -> list[BaseMessage]:
    """Build the system and user messages for ATS resume generation."""
    effective_channel = infer_application_channel(target_context, preferences_data)
    user_context: dict[str, Any] = {
        "profile": profile_data,
        "preferences": preferences_data or {},
        "effective_application_channel": effective_channel,
    }
    if target_role:
        user_context["target_role_hint"] = target_role
    if target_context is not None:
        user_context["target_context"] = (
            target_context.model_dump(by_alias=True, mode="json")
            if isinstance(target_context, ResumeTargetContext)
            else target_context
        )
    hitl_summary = _summarize_hitl_answers(hitl_answers)
    if hitl_summary:
        user_context["hitl_context"] = hitl_summary
    if raw_text:
        user_context["raw_career_text"] = raw_text

    formatted_context = json.dumps(user_context, indent=2, ensure_ascii=False, default=str)
    role_instruction = (
        f" Tailor the resume framing and summary towards the target role: '{target_role}'."
        if target_role
        else ""
    )
    human_content = (
        f"Please generate a complete, curated SWE ATS resume matching ResumeDraftOutput{role_instruction} "
        "grounded strictly in the following profile data (never invent numbers or forbidden skills):\n\n"
        f"```json\n{formatted_context}\n```"
    )

    return [
        SystemMessage(content=SYSTEM_RESUME_GENERATOR),
        HumanMessage(content=human_content),
    ]


def build_resume_repair_prompts(
    draft: ResumeDraftOutput,
    *,
    unverified_metrics: list[str],
    forbidden_skills: list[str],
    unverified_employers: list[str],
    profile_data: dict[str, Any],
    raw_text: str | None = None,
    hitl_answers: list[HitlAnswer] | None = None,
) -> list[BaseMessage]:
    """Build targeted repair prompt to strip unverified claims and forbidden skills."""
    repair_payload: dict[str, Any] = {
        "violations_to_fix": {
            "unverified_metrics_to_remove": unverified_metrics,
            "forbidden_skills_to_remove": forbidden_skills,
            "unverified_employers_to_remove": unverified_employers,
        },
        "current_draft": draft.model_dump(by_alias=True, mode="json"),
        "verified_source_profile": profile_data,
    }
    hitl_summary = _summarize_hitl_answers(hitl_answers)
    if hitl_summary:
        repair_payload["hitl_context"] = hitl_summary
    if raw_text:
        repair_payload["raw_career_text"] = raw_text

    formatted = json.dumps(repair_payload, indent=2, ensure_ascii=False, default=str)
    human_content = (
        "Repair the current_draft to eliminate every item in violations_to_fix while keeping all "
        "verified facts and PII tokens intact:\n\n"
        f"```json\n{formatted}\n```"
    )
    return [
        SystemMessage(content=SYSTEM_RESUME_REPAIR),
        HumanMessage(content=human_content),
    ]
