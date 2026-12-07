import logging
from datetime import UTC, datetime
from typing import Any

from langsmith import tracing_context

from app.agents.job_parser_agent import JobParserAgent
from app.config import Settings, flush_tracing
from app.models.jobs import JobParseJobRequest, JobParseOutput
from app.repositories.firebase_client import firebase_service

logger = logging.getLogger(__name__)


class JobParserController:
    """Orchestrates asynchronous job URL/JD parsing and Firestore job completion."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.agent = JobParserAgent(model_name=settings.gemini_model)

    async def parse_job(self, request: JobParseJobRequest, job_id: str) -> dict[str, Any]:
        """Execute job parsing and persist completion status in resume_parse_jobs/{job_id}."""
        logger.info("Starting job parse %s for uid %s", job_id, request.uid)
        provider = request.model or "gemini"

        project_name = (
            None if self.settings.langsmith_uses_agent_address else self.settings.langsmith_project
        )
        try:
            with tracing_context(
                enabled=bool(self.settings.langsmith_api_key and self.settings.langsmith_tracing),
                project_name=project_name,
            ):
                parsed_job = await self.agent.parse_job(
                    job_url=request.job_url,
                    job_description=request.job_description,
                    model=provider,
                )
        finally:
            if self.settings.langsmith_api_key and self.settings.langsmith_tracing:
                flush_tracing()

        output = JobParseOutput(
            success=True,
            job=parsed_job,
            model_used=provider,
            error=None,
        )
        result_payload = output.model_dump(by_alias=True, mode="json")

        now_iso = datetime.now(UTC).isoformat()
        await firebase_service.async_merge(
            f"resume_parse_jobs/{job_id}",
            {
                "status": "completed",
                "result": result_payload,
                "updated_at": now_iso,
            },
        )
        logger.info("Job parse %s completed successfully", job_id)
        return result_payload
