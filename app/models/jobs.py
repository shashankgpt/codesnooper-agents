from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel


class JobParseJobRequest(BaseModel):
    """Request payload for asynchronous job posting URL or description parsing."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    uid: str = Field(min_length=1, description="Firebase user UID (must match X-User-Id)")
    job_url: str | None = Field(
        default=None,
        description="Optional public HTTP(S) URL of the job posting",
    )
    job_description: str | None = Field(
        default=None,
        description="Optional raw job description text (bypasses URL scraping if provided)",
    )
    model: str = Field(default="gemini", description="AI provider ('gemini' or 'mistral')")

    @model_validator(mode="after")
    def validate_source(self) -> "JobParseJobRequest":
        self.uid = self.uid.strip()
        if not self.uid or "/" in self.uid:
            raise ValueError("uid must be a non-empty Firebase user ID")

        self.job_url = self.job_url.strip() if self.job_url and self.job_url.strip() else None
        self.job_description = (
            self.job_description.strip()
            if self.job_description and self.job_description.strip()
            else None
        )
        if not self.job_url and not self.job_description:
            raise ValueError("Provide either job_url or job_description")
        return self


class ParsedJobDetails(BaseModel):
    """Structured job posting extraction output."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    job_title: str = Field(default="", description="Extracted job title")
    company: str | None = Field(default=None, description="Hiring company or organization name")
    required_skills: list[str] = Field(
        default_factory=list,
        description="Core required technical and domain skills",
    )
    nice_to_have_skills: list[str] = Field(
        default_factory=list,
        description="Preferred or bonus skills",
    )
    experience_level: str | None = Field(
        default=None,
        description="Normalized seniority level (e.g. 'entry', 'mid', 'senior', 'lead')",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="High-signal ATS domain and role keywords",
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="Specific languages, frameworks, tools, and cloud platforms",
    )
    summary: str = Field(default="", description="Concise 1-2 sentence role summary")
    cleaned_description: str = Field(
        default="",
        description="Cleaned plain-text description of the job posting",
    )
    source_url: str | None = Field(default=None, description="Original job posting URL if any")


class JobParseOutput(BaseModel):
    """Completed async job result for POST /api/v1/jobs/parse."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    success: bool = True
    job: ParsedJobDetails
    model_used: str = Field(default="gemini")
    error: str | None = None
