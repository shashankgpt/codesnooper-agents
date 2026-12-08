import logging
import uuid
from datetime import UTC, datetime
from typing import Any, cast

from langsmith import tracing_context

from app.agents.resume_generator_agent import ResumeGeneratorAgent
from app.config import Settings, flush_tracing
from app.core.pii_anonymizer import PIIVault
from app.core.profile_context import (
    anonymize_hitl_answers,
    anonymize_profile_context,
    merge_confirmed_hitl_answers_into_profile,
    sanitize_timestamps,
)
from app.models.resume_generator import (
    ResumeCustomSection,
    ResumeGenerateJobRequest,
    ResumeGenerationOutput,
)
from app.repositories.firebase_client import firebase_service

logger = logging.getLogger(__name__)


class ResumeGeneratorController:
    """Orchestrates ATS resume curation, HITL profile enrichment, PII protection, and persistence."""

    sanitize_timestamps = staticmethod(sanitize_timestamps)

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.agent = ResumeGeneratorAgent(model_name=settings.gemini_model)

    async def generate_resume(
        self,
        request: ResumeGenerateJobRequest,
        job_id: str,
    ) -> dict[str, Any]:
        """Execute async ATS resume generation job and persist resume doc in Firestore."""
        logger.info("Starting resume generation job %s for uid %s", job_id, request.uid)

        # 1. Fetch user's profile and preferences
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

        # Check existing resume ownership upfront if resume_id is provided
        target_id = request.resume_id or str(uuid.uuid4())
        existing_doc: dict[str, Any] | None = None
        if request.resume_id:
            raw_existing = await firebase_service.async_get(f"resumes/{target_id}")
            if raw_existing and isinstance(raw_existing, dict):
                sanitized = sanitize_timestamps(raw_existing)
                if isinstance(sanitized, dict):
                    existing_doc = cast("dict[str, Any]", sanitized)
            if not existing_doc:
                raise ValueError("Resume not found.")

            doc_user = existing_doc.get("userId")
            doc_uid = existing_doc.get("uid")
            if (not doc_user and not doc_uid) or (
                (doc_user and doc_user != request.user_email)
                or (doc_uid and doc_uid != request.uid)
            ):
                raise ValueError("Forbidden: You do not have permission to modify this resume.")

        # 2. Enrich profile/{uid} with confirmed HITL answers when save_to_profile is enabled
        active_profile = profile_data
        if request.save_to_profile and request.hitl_answers:
            enriched_profile, profile_changed = merge_confirmed_hitl_answers_into_profile(
                profile_data, request.hitl_answers
            )
            if profile_changed:
                profile_patch = {
                    k: enriched_profile[k]
                    for k in ("skills", "experience", "narrative_context", "raw_text", "updatedAt")
                    if k in enriched_profile
                }
                await firebase_service.async_merge(f"profile/{request.uid}", profile_patch)
                active_profile = enriched_profile

        # 3. Extract contact hints and anonymize PII with PIIVault
        ctx = anonymize_profile_context(active_profile, fallback_email=request.user_email)
        anonymized_hitl = (
            anonymize_hitl_answers(request.hitl_answers, ctx.vault, ctx.name_hint)
            if request.hitl_answers
            else []
        )

        target_role = (
            request.target_role
            or (request.target_context.target_role_title if request.target_context else None)
            or (
                request.target_context.specific_job.job_title
                if request.target_context and request.target_context.specific_job
                else None
            )
            or (request.target_context.role_category if request.target_context else None)
            or preferences_data.get("targetRole")
            or active_profile.get("target_role")
            or active_profile.get("jobTitle")
        )

        # 4. Invoke LangGraph curation + grounding audit agent
        project_name = (
            None if self.settings.langsmith_uses_agent_address else self.settings.langsmith_project
        )
        agent_kwargs: dict[str, Any] = {}
        if request.target_context is not None:
            agent_kwargs["target_context"] = request.target_context
        if anonymized_hitl:
            agent_kwargs["hitl_answers"] = anonymized_hitl

        try:
            with tracing_context(
                enabled=bool(self.settings.langsmith_api_key and self.settings.langsmith_tracing),
                project_name=project_name,
            ):
                curated_output = await self.agent.generate_resume(
                    profile_data=ctx.anonymized_profile_data,
                    preferences_data=preferences_data,
                    raw_text=ctx.anonymized_raw_text,
                    target_role=target_role,
                    model=request.model or "gemini",
                    **agent_kwargs,
                )
        finally:
            if self.settings.langsmith_api_key and self.settings.langsmith_tracing:
                flush_tracing()

        # 5. Restore real PII into curated output
        raw_json = curated_output.model_dump_json(by_alias=True)
        try:
            restored_json = ctx.vault.restore_raw_json(raw_json)
        except ValueError as exc:
            if "residual placeholders" in str(exc):
                raise ValueError(
                    f"Restoration failed: residual placeholders remaining: {exc}"
                ) from exc
            raise

        restored_output = ResumeGenerationOutput.model_validate_json(restored_json)

        # Verify zero residual tokens
        residuals = PIIVault.find_residuals_in_text(restored_json)
        if residuals:
            raise ValueError(f"Restoration failed: residual placeholders remaining: {residuals}")

        # Ensure contact info is preserved
        if (
            not restored_output.personal_info.email
            or not restored_output.personal_info.email.strip()
            or "@" not in restored_output.personal_info.email
        ):
            restored_output.personal_info.email = ctx.email_clean or request.user_email
        if ctx.phone_clean and (
            not restored_output.personal_info.phone
            or not restored_output.personal_info.phone.strip()
        ):
            restored_output.personal_info.phone = ctx.phone_clean
        if ctx.name_hint and (
            not restored_output.personal_info.full_name
            or not restored_output.personal_info.full_name.strip()
        ):
            restored_output.personal_info.full_name = ctx.name_hint

        # If custom_sections is empty but profile has certificates, backfill a section
        certs = active_profile.get("certificates") or active_profile.get("certifications")
        if not restored_output.custom_sections and certs and isinstance(certs, list):
            cert_lines: list[str] = []
            for cert in certs:
                if isinstance(cert, dict):
                    name = cert.get("name") or cert.get("title") or ""
                    issuer = cert.get("issuer") or cert.get("issuing_organization") or ""
                    year = cert.get("date") or cert.get("year") or cert.get("issue_date") or ""
                    line = f"{name} — {issuer} ({year})" if year else f"{name} — {issuer}"
                    if line.strip(" —"):
                        cert_lines.append(f"<li>{line.strip(' —')}</li>")
                elif isinstance(cert, str) and cert.strip():
                    cert_lines.append(f"<li>{cert.strip()}</li>")
            if cert_lines:
                restored_output.custom_sections.append(
                    ResumeCustomSection(
                        id=str(uuid.uuid4())[:8],
                        title="Certifications & Awards",
                        content=f"<ul>{''.join(cert_lines)}</ul>",
                        position="main",
                    )
                )

        # 6. Persistence logic
        now_iso = datetime.now(UTC).isoformat()
        content_dict = restored_output.model_dump(by_alias=True, mode="json")

        created_at = existing_doc.get("createdAt", now_iso) if existing_doc else now_iso

        full_resume_doc: dict[str, Any] = {
            **content_dict,
            "id": target_id,
            "userId": request.user_email,
            "uid": request.uid,
            "templateId": request.template_id
            or (existing_doc.get("templateId") if existing_doc else "clean-ats")
            or "clean-ats",
            "source": "ai_generated",
            "createdAt": created_at,
            "updatedAt": now_iso,
        }

        target_context_payload = (
            request.target_context.model_dump(by_alias=True, mode="json")
            if request.target_context is not None
            else (existing_doc.get("targetContext") if existing_doc else None)
        )
        if target_context_payload is not None:
            full_resume_doc["targetContext"] = target_context_payload

        if request.resume_id and existing_doc:
            await firebase_service.async_merge(f"resumes/{target_id}", full_resume_doc)
        else:
            await firebase_service.async_set(f"resumes/{target_id}", full_resume_doc)

        result_payload = {
            "success": True,
            "resume_id": target_id,
            "resumeId": target_id,
            "resume": full_resume_doc,
        }

        # 7. Complete job status in resume_parse_jobs/{job_id}
        await firebase_service.async_merge(
            f"resume_parse_jobs/{job_id}",
            {
                "status": "completed",
                "result": result_payload,
                "updated_at": now_iso,
            },
        )
        logger.info(
            "Resume generation job %s completed successfully for resume %s", job_id, target_id
        )
        return result_payload
