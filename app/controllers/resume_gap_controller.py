import logging
from datetime import UTC, datetime
from typing import Any, cast

from langsmith import tracing_context

from app.agents.resume_gap_agent import ResumeGapAgent
from app.config import Settings, flush_tracing
from app.core.pii_anonymizer import PIIVault
from app.core.profile_context import anonymize_profile_context, sanitize_timestamps
from app.models.resume_generator import GapAnalysisRequest, GapAnalysisResponse
from app.repositories.firebase_client import firebase_service

logger = logging.getLogger(__name__)


class ResumeGapController:
    """Orchestrates pre-generation HITL gap analysis with PII anonymization and Firestore completion."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.agent = ResumeGapAgent(model_name=settings.gemini_model)

    async def analyze_gaps(
        self,
        request: GapAnalysisRequest,
        job_id: str,
    ) -> dict[str, Any]:
        """Run PII-protected gap analysis against profile/{uid} and complete job doc."""
        logger.info("Starting resume gap analysis job %s for uid %s", job_id, request.uid)

        raw_profile = await firebase_service.async_get(f"profile/{request.uid}")
        if not raw_profile or not isinstance(raw_profile, dict):
            raise ValueError(
                "Career profile not found for this user. "
                "Please import or complete career profile first."
            )
        profile_data: dict[str, Any] = sanitize_timestamps(cast("dict[str, Any]", raw_profile))

        raw_prefs = await firebase_service.async_get(f"userPreferences/{request.uid}")
        preferences_data: dict[str, Any] = (
            sanitize_timestamps(cast("dict[str, Any]", raw_prefs))
            if isinstance(raw_prefs, dict)
            else {}
        )

        ctx = anonymize_profile_context(profile_data)

        project_name = (
            None if self.settings.langsmith_uses_agent_address else self.settings.langsmith_project
        )
        try:
            with tracing_context(
                enabled=bool(self.settings.langsmith_api_key and self.settings.langsmith_tracing),
                project_name=project_name,
            ):
                gap_output = await self.agent.analyze_gaps(
                    profile_data=ctx.anonymized_profile_data,
                    preferences_data=preferences_data,
                    raw_text=ctx.anonymized_raw_text,
                    target_context=request.target_context,
                    model=request.model or "gemini",
                )
        finally:
            if self.settings.langsmith_api_key and self.settings.langsmith_tracing:
                flush_tracing()

        raw_json = gap_output.model_dump_json(by_alias=True)
        restored_json = ctx.vault.restore_raw_json(raw_json)
        residuals = PIIVault.find_residuals_in_text(restored_json)
        if residuals:
            raise ValueError(f"Restoration failed: residual placeholders remaining: {residuals}")

        restored_output = GapAnalysisResponse.model_validate_json(restored_json)
        result_payload: dict[str, Any] = {
            "success": True,
            **restored_output.model_dump(by_alias=True, mode="json"),
        }

        now_iso = datetime.now(UTC).isoformat()
        await firebase_service.async_merge(
            f"resume_parse_jobs/{job_id}",
            {
                "status": "completed",
                "result": result_payload,
                "updated_at": now_iso,
            },
        )
        logger.info(
            "Resume gap analysis job %s completed (score=%d, questions=%d)",
            job_id,
            restored_output.coverage_score,
            len(restored_output.questions),
        )
        return result_payload
