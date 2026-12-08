import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from app.core.resume_jobs import spawn_resume_parse
from app.models.resume import (
    ResumeCombineJobRequest,
    ResumeParseRequest,
    ResumeParseResponse,
    ResumeSchema,
    ResumeSyncJobRequest,
)
from app.models.resume_generator import GapAnalysisRequest, ResumeGenerateJobRequest
from app.repositories.firebase_client import firebase_service
from app.views.job_dispatch import (
    ResumeJobResponse,
    enqueue_background_job,
    extract_request_uid,
    verify_uid_ownership,
)

router = APIRouter(tags=["resume"])
logger = logging.getLogger(__name__)

ResumeParseJobResponse = ResumeJobResponse


class ResumeParseJobStatusResponse(BaseModel):
    job_id: str
    status: str
    result: ResumeParseResponse | dict[str, Any] | None = None


@router.post(
    "/resume/combine",
    response_model=ResumeParseJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an asynchronous source import and profile combine job",
)
async def combine_resume_profiles(
    request: ResumeCombineJobRequest, raw_request: Request
) -> ResumeParseJobResponse:
    """Validate profile state, then queue source parsing and profile combination."""
    verify_uid_ownership(raw_request, request.uid)
    try:
        current_profile = await firebase_service.async_get(f"profile/{request.uid}")
        if not current_profile:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No saved career profile was found to combine",
            )
        ResumeSchema.model_validate(current_profile)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not load existing profile for combine")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The saved career profile is not valid for combining",
        ) from exc

    payload = {
        "uid": request.uid,
        "url": request.url,
        "blob_id": request.blob_id,
        "model": request.model,
        "combine_model": request.combine_model,
    }
    return await enqueue_background_job(
        raw_request=raw_request,
        uid=request.uid,
        job_type="resume_combine",
        agent_name="resume_combine",
        payload=payload,
        error_detail="Could not start profile combination",
        create_or_get_job=firebase_service.async_create_or_get_resume_job,
        merge_job=firebase_service.async_merge,
        spawn_job=spawn_resume_parse,
    )


@router.post(
    "/resume/sync",
    response_model=ResumeParseJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an asynchronous career profile sync job",
)
async def sync_career_profile(
    request: ResumeSyncJobRequest, raw_request: Request
) -> ResumeParseJobResponse:
    """Validate user and queue background career profile synchronization."""
    verify_uid_ownership(raw_request, request.uid)
    return await enqueue_background_job(
        raw_request=raw_request,
        uid=request.uid,
        job_type="resume_sync",
        agent_name="resume_sync",
        payload=request.model_dump(mode="json"),
        error_detail="Could not start profile synchronization",
        create_or_get_job=firebase_service.async_create_or_get_resume_job,
        merge_job=firebase_service.async_merge,
        spawn_job=spawn_resume_parse,
    )


@router.post(
    "/resume/analyze-gaps",
    response_model=ResumeParseJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an asynchronous HITL gap analysis job",
    description=(
        "Analyzes gaps between career profile and target context, returning up to 4 "
        "HITL micro-prompts. Poll GET /api/v1/resume/jobs/{job_id}."
    ),
)
async def analyze_resume_gaps(
    request: GapAnalysisRequest,
    raw_request: Request,
) -> ResumeParseJobResponse:
    """Validate user and queue pre-generation HITL gap analysis."""
    verify_uid_ownership(raw_request, request.uid)
    return await enqueue_background_job(
        raw_request=raw_request,
        uid=request.uid,
        job_type="resume_gap_analyze",
        agent_name="resume_gap_analyze",
        payload=request.model_dump(mode="json"),
        error_detail="Could not start resume gap analysis",
        create_or_get_job=firebase_service.async_create_or_get_resume_job,
        merge_job=firebase_service.async_merge,
        spawn_job=spawn_resume_parse,
    )


@router.post(
    "/resume/generate",
    response_model=ResumeParseJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an asynchronous resume generation job",
    description="Queue ATS resume curation from career profile and preferences. Poll GET /api/v1/resume/jobs/{job_id}.",
)
async def generate_resume(
    request: ResumeGenerateJobRequest,
    raw_request: Request,
) -> ResumeParseJobResponse:
    """Validate user and queue background ATS resume generation."""
    verify_uid_ownership(raw_request, request.uid)
    return await enqueue_background_job(
        raw_request=raw_request,
        uid=request.uid,
        job_type="resume_generate",
        agent_name="resume_generate",
        payload=request.model_dump(mode="json"),
        error_detail="Could not start resume generation",
        create_or_get_job=firebase_service.async_create_or_get_resume_job,
        merge_job=firebase_service.async_merge,
        spawn_job=spawn_resume_parse,
    )


@router.post(
    "/resume/parse",
    response_model=ResumeParseJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a resume parse job",
    description=(
        "Queues parsing from a public LinkedIn/resume URL or a private uploaded PDF, DOC, or DOCX. "
        "Poll GET /api/v1/resume/jobs/{job_id} for the structured result."
    ),
)
async def parse_resume(
    request: ResumeParseRequest,
    raw_request: Request,
) -> ResumeParseJobResponse:
    """Queue a resume parse from a public URL or a private uploaded Blob."""
    verify_uid_ownership(raw_request, request.uid)
    return await enqueue_background_job(
        raw_request=raw_request,
        uid=request.uid,
        job_type=None,
        agent_name="resume_parse",
        payload=request.model_dump(mode="json"),
        error_detail="Could not start resume parsing",
        create_or_get_job=firebase_service.async_create_or_get_resume_job,
        merge_job=firebase_service.async_merge,
        spawn_job=spawn_resume_parse,
    )


@router.get("/resume/jobs/{job_id}", response_model=ResumeParseJobStatusResponse)
async def get_resume_parse_job(job_id: str, request: Request) -> ResumeParseJobStatusResponse:
    """Return the current status and final result for a queued parse."""
    job = await firebase_service.async_get(f"resume_parse_jobs/{job_id}")
    if not job or job.get("uid") != extract_request_uid(request):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume parse job not found",
        )
    return ResumeParseJobStatusResponse(
        job_id=job_id,
        status=job.get("status", "queued"),
        result=job.get("result"),
    )


@router.delete("/resume/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_resume_parse_job(job_id: str, request: Request) -> None:
    """Remove the pollable job result after the client has consumed it."""
    job = await firebase_service.async_get(f"resume_parse_jobs/{job_id}")
    if not job or job.get("uid") != extract_request_uid(request):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume parse job not found",
        )
    await firebase_service.async_delete(f"resume_parse_jobs/{job_id}")
