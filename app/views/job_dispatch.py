import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, Request, status
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ResumeJobResponse(BaseModel):
    """Standard async 202 response returning queued job ID."""

    job_id: str
    status: str


def extract_request_uid(request: Request) -> str:
    """Read required X-User-Id header or raise 400 Bad Request."""
    uid = request.headers.get("x-user-id", "").strip()
    if not uid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing X-User-Id header",
        )
    return uid


def verify_uid_ownership(request: Request, body_uid: str) -> None:
    """Enforce that X-User-Id matches the request payload uid."""
    if extract_request_uid(request) != body_uid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User ID does not match request",
        )


async def enqueue_background_job(
    *,
    raw_request: Request,
    uid: str,
    job_type: str | None,
    agent_name: str,
    payload: dict[str, Any],
    error_detail: str,
    create_or_get_job: Callable[[str, str | None, dict[str, Any]], Awaitable[tuple[str, bool]]],
    merge_job: Callable[[str, dict[str, Any]], Awaitable[None]],
    spawn_job: Callable[..., Awaitable[None]],
) -> ResumeJobResponse:
    """Create or reuse an idempotent job doc and dispatch it to Modal/local runner."""
    idempotency_key = raw_request.headers.get("idempotency-key", "").strip() or None
    if idempotency_key and (
        len(idempotency_key) > 128 or any(char.isspace() for char in idempotency_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Idempotency-Key header",
        )

    job_doc: dict[str, Any] = {
        "uid": uid,
        "status": "queued",
        "result": None,
        "updated_at": datetime.now(UTC).isoformat(),
        "idempotency_key": raw_request.headers.get("idempotency-key"),
    }
    if job_type:
        job_doc["job_type"] = job_type

    job_id, created = await create_or_get_job(uuid4().hex, idempotency_key, job_doc)
    if not created:
        return ResumeJobResponse(job_id=job_id, status="queued")

    try:
        if agent_name == "resume_parse":
            await spawn_job(job_id, payload)
        else:
            await spawn_job(job_id, payload, agent_name=agent_name)
    except Exception as exc:
        logger.exception("Could not dispatch %s job %s", agent_name, job_id)
        await merge_job(
            f"resume_parse_jobs/{job_id}",
            {"status": "failed", "result": {"error": str(exc)}},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=error_detail,
        ) from exc

    return ResumeJobResponse(job_id=job_id, status="queued")
