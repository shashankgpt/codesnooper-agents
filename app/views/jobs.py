from fastapi import APIRouter, Request, status

from app.core.resume_jobs import spawn_resume_parse
from app.models.jobs import JobParseJobRequest
from app.repositories.firebase_client import firebase_service
from app.views.job_dispatch import (
    ResumeJobResponse,
    enqueue_background_job,
    verify_uid_ownership,
)

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post(
    "/parse",
    response_model=ResumeJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an asynchronous job posting URL/JD parse job",
    description=(
        "Fetches public job URL (SSRF-safe) or reads provided jobDescription and extracts "
        "structured skills/requirements. Poll GET /api/v1/resume/jobs/{job_id}."
    ),
)
async def parse_job_posting(
    request: JobParseJobRequest,
    raw_request: Request,
) -> ResumeJobResponse:
    """Validate user and queue background job posting extraction."""
    verify_uid_ownership(raw_request, request.uid)
    return await enqueue_background_job(
        raw_request=raw_request,
        uid=request.uid,
        job_type="job_parse",
        agent_name="job_parse",
        payload=request.model_dump(mode="json"),
        error_detail="Could not start job parsing",
        create_or_get_job=firebase_service.async_create_or_get_resume_job,
        merge_job=firebase_service.async_merge,
        spawn_job=spawn_resume_parse,
    )
