import re
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from app.models.jobs import JobParseJobRequest, JobParseOutput, ParsedJobDetails

__all__ = [
    "ApplicationChannel",
    "GapAnalysisRequest",
    "GapAnalysisResponse",
    "GapQuestion",
    "GapQuestionKind",
    "GroundingAudit",
    "HitlAnswer",
    "HitlAnswerStatus",
    "JobParseJobRequest",
    "JobParseOutput",
    "PageBudget",
    "ParsedJobDetails",
    "ResumeCustomSection",
    "ResumeDraftOutput",
    "ResumeEducation",
    "ResumeExperience",
    "ResumeGenerateJobRequest",
    "ResumeGenerationOutput",
    "ResumePersonalInfo",
    "ResumeProject",
    "ResumeSkillCategory",
    "ResumeTargetContext",
    "SpecificJobTargetInput",
    "TargetType",
    "default_id",
    "format_html_bullets",
]

TargetType = Literal["general", "specific_job"]
ApplicationChannel = Literal[
    "standard_ats",
    "early_stage_startup",
    "engineering_leadership",
    "freelance_consulting",
]
PageBudget = Literal["one_page", "two_pages"]
GapQuestionKind = Literal["metric", "skill_gap", "ownership"]
HitlAnswerStatus = Literal["confirmed", "no_metric", "no_skill", "adjacent"]


def default_id() -> str:
    """Generate short unique identifier for resume sub-items."""
    return str(uuid.uuid4())[:8]


def format_html_bullets(text: str) -> str:
    """Ensure bullet text is formatted as valid, clean HTML <ul><li>...</li></ul>."""
    if not text or not text.strip():
        return ""
    stripped = text.strip()
    if stripped.startswith("<ul>") and stripped.endswith("</ul>"):
        return stripped

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    cleaned_items: list[str] = []
    for line in lines:
        cleaned = re.sub(r"^[-*•\d.]+\s*", "", line).strip()
        # Strip potential lingering <li> tags
        cleaned = re.sub(r"^<\/?li>", "", cleaned).strip()
        if cleaned:
            cleaned_items.append(f"<li>{cleaned}</li>")

    if cleaned_items:
        return f"<ul>{''.join(cleaned_items)}</ul>"
    return f"<ul><li>{stripped}</li></ul>"


class SpecificJobTargetInput(BaseModel):
    """Optional specific job posting details used to target a resume."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    job_url: str | None = Field(default=None, description="Job posting URL")
    job_description: str | None = Field(default=None, description="Raw or cleaned JD text")
    job_title: str | None = Field(default=None, description="Target job title")
    company: str | None = Field(default=None, description="Target company name")
    extracted_skills: list[str] = Field(default_factory=list, description="Extracted JD skills")
    required_skills: list[str] = Field(default_factory=list, description="Must-have JD skills")
    nice_to_have_skills: list[str] = Field(
        default_factory=list, description="Nice-to-have JD skills"
    )
    experience_level: str | None = Field(default=None, description="Target seniority level")
    keywords: list[str] = Field(default_factory=list, description="Important JD keywords")
    technologies: list[str] = Field(default_factory=list, description="Target technologies")
    summary: str | None = Field(default=None, description="Concise JD summary")
    cleaned_description: str | None = Field(
        default=None, description="Cleaned JD text if parsed from URL"
    )
    source_url: str | None = Field(default=None, description="Parsed source URL")
    parsed_at: str | None = Field(default=None, description="ISO timestamp of JD parsing")


class ResumeTargetContext(BaseModel):
    """Per-resume targeting context captured during resume creation."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    target_type: TargetType = Field(default="general", description="General role vs specific job")
    role_category: str | None = Field(default=None, description="Primary role category")
    target_role_title: str | None = Field(default=None, description="Explicit target role title")
    application_channel: ApplicationChannel | None = Field(
        default=None,
        description="Optional legacy override for application audience / channel; inferred from userPreferences when omitted",
    )
    page_budget: PageBudget = Field(
        default="one_page",
        description="Curation page budget guide ('one_page' or 'two_pages')",
    )
    specific_job: SpecificJobTargetInput | None = Field(
        default=None,
        description="Specific job details when target_type is 'specific_job'",
    )
    spotlight_skills: list[str] = Field(
        default_factory=list,
        description="2-3 verified skills or themes to emphasize prominently",
    )
    omit_topics: list[str] = Field(
        default_factory=list,
        description="Legacy skills or topics to de-emphasize or omit",
    )
    curate_similar_jobs: bool = Field(
        default=False,
        description="Whether to use this resume target context for job recommendations",
    )


class GapQuestion(BaseModel):
    """Prioritized HITL micro-prompt surfaced before resume generation."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str = Field(default_factory=default_id, description="Unique question identifier")
    kind: GapQuestionKind = Field(description="Prompt category: metric, skill_gap, or ownership")
    prompt: str = Field(description="User-facing micro-prompt text")
    experience_ref: str | None = Field(
        default=None,
        description="Referenced company/role or project if applicable",
    )
    target_skill: str | None = Field(
        default=None,
        description="Target JD/role skill being verified if kind is 'skill_gap'",
    )
    unit_hints: list[str] = Field(
        default_factory=list,
        description="Suggested measurement categories (e.g. 'Latency / Speed', 'Scale / Traffic')",
    )


class GapAnalysisRequest(BaseModel):
    """Request payload for pre-generation HITL gap analysis."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    uid: str = Field(min_length=1, description="Firebase Auth UID (must match X-User-Id)")
    target_context: ResumeTargetContext | None = Field(
        default=None,
        description="Per-resume targeting context to analyze against profile/{uid}",
    )
    model: str = Field(default="gemini", description="AI provider ('gemini' or 'mistral')")

    @model_validator(mode="after")
    def validate_uid(self) -> "GapAnalysisRequest":
        self.uid = self.uid.strip()
        if not self.uid or "/" in self.uid:
            raise ValueError("uid must be a non-empty Firebase user ID")
        return self


class GapAnalysisResponse(BaseModel):
    """Structured HITL gap analysis result."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    coverage_score: int = Field(
        default=0,
        description="Estimated profile-to-target coverage score from 0 to 100",
    )
    questions: list[GapQuestion] = Field(
        default_factory=list,
        description="Up to 4 prioritized HITL micro-prompts",
    )
    missing_required_skills: list[str] = Field(
        default_factory=list,
        description="Critical target/JD skills absent from candidate profile",
    )
    unquantified_experiences: list[str] = Field(
        default_factory=list,
        description="Experience or project entries lacking concrete numeric impact metrics",
    )

    @field_validator("coverage_score", mode="before")
    @classmethod
    def clamp_coverage_score(cls, v: object) -> int:
        try:
            score = int(float(str(v)))
        except (TypeError, ValueError):
            return 0
        return max(0, min(100, score))

    @field_validator("questions", mode="after")
    @classmethod
    def cap_questions(cls, v: list[GapQuestion]) -> list[GapQuestion]:
        return v[:4]


class HitlAnswer(BaseModel):
    """Candidate's response to a pre-generation HITL micro-prompt."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    question_id: str = Field(description="ID of the answered GapQuestion")
    kind: GapQuestionKind = Field(description="Question kind: metric, skill_gap, or ownership")
    status: HitlAnswerStatus = Field(
        description="Confirmation status: confirmed, no_metric, no_skill, or adjacent"
    )
    experience_ref: str | None = Field(default=None, description="Referenced experience or project")
    target_skill: str | None = Field(default=None, description="Target skill addressed")
    metric_category: str | None = Field(
        default=None, description="Measurement category if metric provided"
    )
    value: str | None = Field(default=None, description="Confirmed metric or concise answer value")
    detail: str | None = Field(default=None, description="Supporting context or project detail")


class GroundingAudit(BaseModel):
    """Post-generation factual grounding audit comparing resume claims against source evidence."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    verified_metrics: list[str] = Field(
        default_factory=list,
        description="Quantitative metrics present in output and verified against source data",
    )
    flagged_claims: list[str] = Field(
        default_factory=list,
        description="Residual unverified claims or numbers requiring user confirmation",
    )
    skill_gaps_for_prep: list[str] = Field(
        default_factory=list,
        description="Missing or excluded JD skills saved for off-resume interview prep",
    )
    ai_reframed_items: list[str] = Field(
        default_factory=list,
        description="Unverified items caught during verification and reframed qualitatively",
    )


class ResumeGenerateJobRequest(BaseModel):
    """Payload to trigger background ATS resume generation."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    uid: str = Field(description="Firebase Auth UID (reads profile/{uid} & userPreferences/{uid})")
    user_email: str = Field(
        description="Session email (written as resumes.userId in Firestore for Next.js compatibility)"
    )
    resume_id: str | None = Field(
        default=None,
        description="Optional existing resume doc ID to populate or regenerate in-place",
    )
    template_id: str = Field(default="clean-ats", description="Target TemplateId")
    target_role: str | None = Field(
        default=None, description="Optional role tailoring hint from preferences or modal"
    )
    target_context: ResumeTargetContext | None = Field(
        default=None,
        description="Per-resume targeting context (role, channel, page budget, specific JD)",
    )
    hitl_answers: list[HitlAnswer] = Field(
        default_factory=list,
        description="Candidate's answers to pre-generation HITL gap & metric prompts",
    )
    save_to_profile: bool = Field(
        default=True,
        description="Whether confirmed HITL answers should enrich profile/{uid}",
    )
    model: str = Field(default="gemini", description="AI provider ('gemini')")


class ResumePersonalInfo(BaseModel):
    """Candidate contact info, header links, and ATS summary."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    full_name: str = Field(default="", description="Candidate's full name")
    email: str = Field(default="", description="Candidate's email address")
    phone: str = Field(default="", description="Candidate's phone number")
    location: str | None = Field(default=None, description="Location (City, State / Country)")
    linkedin: str | None = Field(default=None, description="LinkedIn profile URL")
    github: str | None = Field(default=None, description="GitHub profile URL")
    website: str | None = Field(default=None, description="Personal site or portfolio URL")
    summary: str = Field(default="", description="Crisp 2-3 sentence third-person ATS summary")
    job_title: str | None = Field(default=None, description="Target or primary engineering title")

    @field_validator("phone", "email", "full_name", "summary", mode="before")
    @classmethod
    def coerce_none_to_str(cls, v: object) -> str:
        return str(v).strip() if v is not None else ""


class ResumeExperience(BaseModel):
    """Work experience entry with HTML action-metric-impact bullets."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str = Field(default_factory=default_id, description="Unique experience identifier")
    company: str = Field(description="Company or employer name")
    role: str = Field(description="Job title / engineering role")
    start_date: str = Field(description="Start date (e.g. 'Jan 2022')")
    end_date: str | None = Field(
        default=None, description="End date (e.g. 'Present' or 'Dec 2023')"
    )
    current: bool = Field(default=False, description="Whether this is the current job")
    description: str = Field(
        description="HTML formatted bullets <ul><li>...</li></ul> with action verbs and metrics"
    )
    tech_stack: list[str] = Field(
        default_factory=list, description="Technologies and frameworks used"
    )

    @field_validator("description", mode="before")
    @classmethod
    def ensure_html_bullets(cls, v: object) -> str:
        return format_html_bullets(str(v) if v is not None else "")


class ResumeSkillCategory(BaseModel):
    """Categorized technical skills group."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    category: str = Field(
        description="Category name (e.g. 'Languages', 'Frameworks & Libraries', 'Backend & Cloud')"
    )
    items: list[str] = Field(default_factory=list, description="List of technical skills")


class ResumeProject(BaseModel):
    """High-signal engineering project entry."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str = Field(default_factory=default_id, description="Unique project identifier")
    name: str = Field(description="Project name")
    description: str = Field(
        description="HTML formatted bullets <ul><li>...</li></ul> detailing architecture and impact"
    )
    link: str | None = Field(default=None, description="GitHub repository or live demo URL")
    tech_stack: list[str] = Field(
        default_factory=list, description="Technologies and frameworks used"
    )

    @field_validator("description", mode="before")
    @classmethod
    def ensure_html_bullets(cls, v: object) -> str:
        return format_html_bullets(str(v) if v is not None else "")


class ResumeEducation(BaseModel):
    """Academic history entry."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str = Field(default_factory=default_id, description="Unique education identifier")
    institution: str = Field(description="College or university name")
    degree: str = Field(description="Degree and major (e.g. 'B.S. in Computer Science')")
    start_date: str = Field(default="", description="Start year or date")
    end_date: str = Field(default="", description="Graduation year or date")
    grade: str | None = Field(default=None, description="GPA or academic honors if notable")

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def coerce_none_to_str(cls, v: object) -> str:
        return str(v).strip() if v is not None else ""


class ResumeCustomSection(BaseModel):
    """Dynamic custom section, e.g. Certifications & Awards."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    id: str = Field(default_factory=default_id, description="Unique section identifier")
    title: str = Field(description="Section heading, e.g. 'Certifications & Awards'")
    content: str = Field(description="Content formatted as HTML or text")
    position: Literal["main", "sidebar"] = Field(default="main", description="Layout position")


class ResumeDraftOutput(BaseModel):
    """Structured LLM output for ATS resume curation (pre-grounding audit)."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    title: str = Field(description="Resume document title, e.g. '<Name> — <Role> Resume'")
    personal_info: ResumePersonalInfo = Field(
        description="Candidate contact info, header links, and summary"
    )
    experience: list[ResumeExperience] = Field(
        default_factory=list,
        description="Work experience reverse-chronological with HTML <ul><li> bullets",
    )
    skills: list[ResumeSkillCategory] = Field(
        default_factory=list,
        description="3-5 categorized technical skill groups",
    )
    projects: list[ResumeProject] = Field(
        default_factory=list,
        description="Up to 4 high-signal engineering projects with HTML <ul><li> bullets",
    )
    education: list[ResumeEducation] = Field(
        default_factory=list,
        description="Education history reverse-chronological",
    )
    custom_sections: list[ResumeCustomSection] = Field(
        default_factory=list,
        description="Dynamic sections e.g. Certifications & Awards",
    )
    ats_tags: list[str] = Field(
        default_factory=list,
        description="8-12 core technical keywords grounded strictly in candidate profile",
    )


class ResumeGenerationOutput(ResumeDraftOutput):
    """Final ATS resume output including post-generation grounding audit and prep gaps."""

    grounding_audit: GroundingAudit | None = Field(
        default=None,
        description="Post-generation factual grounding audit",
    )
    skill_gaps_for_prep: list[str] = Field(
        default_factory=list,
        description="Off-resume target skills recorded for interview preparation",
    )
