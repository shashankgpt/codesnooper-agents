from collections.abc import Generator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.resume_jobs import run_local_resume_job
from app.main import create_app


@pytest.fixture
def auth_client() -> Generator[TestClient, None, None]:
    """Test client configured with gateway bearer credentials."""
    settings = Settings(
        api_gateway_token="test-secret-token-12345678901234567890",
        m2m_signing_secret="",
    )
    with (
        patch("app.core.middleware.get_settings", return_value=settings),
        patch("app.config.get_settings", return_value=settings),
    ):
        app = create_app()
        with TestClient(app) as test_client:
            yield test_client


def _headers(uid: str = "valid-user", idempotency_key: str | None = None) -> dict[str, str]:
    headers = {
        "Authorization": "Bearer test-secret-token-12345678901234567890",
        "X-User-Id": uid,
    }
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    return headers


def test_analyze_gaps_unauthenticated_returns_401(auth_client: TestClient) -> None:
    resp = auth_client.post("/api/v1/resume/analyze-gaps", json={"uid": "u1"})
    assert resp.status_code == 401


def test_analyze_gaps_uid_mismatch_returns_403(auth_client: TestClient) -> None:
    resp = auth_client.post(
        "/api/v1/resume/analyze-gaps",
        headers=_headers(uid="other-user"),
        json={"uid": "target-user"},
    )
    assert resp.status_code == 403


def test_analyze_gaps_queues_job_and_returns_202(auth_client: TestClient) -> None:
    with (
        patch(
            "app.views.resume.firebase_service.async_create_or_get_resume_job",
            new_callable=AsyncMock,
            return_value=("gap-job-101", True),
        ) as mock_create_job,
        patch("app.views.resume.spawn_resume_parse", new_callable=AsyncMock) as mock_spawn,
    ):
        resp = auth_client.post(
            "/api/v1/resume/analyze-gaps",
            headers=_headers(uid="valid-user", idempotency_key="gap-idem-1"),
            json={
                "uid": "valid-user",
                "targetContext": {
                    "targetType": "specific_job",
                    "targetRoleTitle": "Senior Backend Engineer",
                    "applicationChannel": "standard_ats",
                    "pageBudget": "one_page",
                    "spotlightSkills": ["Go", "Kafka"],
                },
            },
        )
    assert resp.status_code == 202
    assert resp.json() == {"job_id": "gap-job-101", "status": "queued"}

    job_doc = mock_create_job.call_args[0][2]
    assert job_doc["job_type"] == "resume_gap_analyze"
    assert job_doc["uid"] == "valid-user"

    mock_spawn.assert_awaited_once()
    assert mock_spawn.call_args[1]["agent_name"] == "resume_gap_analyze"
    assert (
        mock_spawn.call_args[0][1]["target_context"]["target_role_title"]
        == "Senior Backend Engineer"
    )


def test_jobs_parse_unauthenticated_and_validation(auth_client: TestClient) -> None:
    assert (
        auth_client.post(
            "/api/v1/jobs/parse", json={"uid": "u1", "jobUrl": "https://a.com"}
        ).status_code
        == 401
    )

    resp_missing = auth_client.post(
        "/api/v1/jobs/parse",
        headers=_headers(uid="u1"),
        json={"uid": "u1"},
    )
    assert resp_missing.status_code == 422

    resp_mismatch = auth_client.post(
        "/api/v1/jobs/parse",
        headers=_headers(uid="other"),
        json={"uid": "u1", "jobDescription": "Python engineer"},
    )
    assert resp_mismatch.status_code == 403


def test_jobs_parse_queues_job_and_returns_202(auth_client: TestClient) -> None:
    with (
        patch(
            "app.views.jobs.firebase_service.async_create_or_get_resume_job",
            new_callable=AsyncMock,
            return_value=("job-parse-202", True),
        ) as mock_create_job,
        patch("app.views.jobs.spawn_resume_parse", new_callable=AsyncMock) as mock_spawn,
    ):
        resp = auth_client.post(
            "/api/v1/jobs/parse",
            headers=_headers(uid="valid-user", idempotency_key="parse-idem-1"),
            json={
                "uid": "valid-user",
                "jobUrl": "https://boards.greenhouse.io/acme/jobs/42",
            },
        )
    assert resp.status_code == 202
    assert resp.json() == {"job_id": "job-parse-202", "status": "queued"}

    job_doc = mock_create_job.call_args[0][2]
    assert job_doc["job_type"] == "job_parse"
    assert job_doc["uid"] == "valid-user"

    mock_spawn.assert_awaited_once()
    assert mock_spawn.call_args[1]["agent_name"] == "job_parse"
    assert mock_spawn.call_args[0][1]["job_url"] == "https://boards.greenhouse.io/acme/jobs/42"


def test_resume_generate_accepts_target_context_hitl_and_save_to_profile(
    auth_client: TestClient,
) -> None:
    with (
        patch(
            "app.views.resume.firebase_service.async_create_or_get_resume_job",
            new_callable=AsyncMock,
            return_value=("gen-job-303", True),
        ),
        patch("app.views.resume.spawn_resume_parse", new_callable=AsyncMock) as mock_spawn,
    ):
        resp = auth_client.post(
            "/api/v1/resume/generate",
            headers=_headers(uid="valid-user"),
            json={
                "uid": "valid-user",
                "userEmail": "valid@example.com",
                "templateId": "clean-ats",
                "targetContext": {
                    "targetType": "general",
                    "roleCategory": "backend",
                    "targetRoleTitle": "Senior Backend Engineer",
                    "applicationChannel": "standard_ats",
                    "pageBudget": "one_page",
                    "curateSimilarJobs": True,
                },
                "hitlAnswers": [
                    {
                        "questionId": "q1",
                        "kind": "metric",
                        "status": "confirmed",
                        "value": "50k RPS",
                    }
                ],
                "saveToProfile": False,
            },
        )
    assert resp.status_code == 202
    spawned_payload: dict[str, Any] = mock_spawn.call_args[0][1]
    assert spawned_payload["save_to_profile"] is False
    assert spawned_payload["target_context"]["curate_similar_jobs"] is True
    assert spawned_payload["hitl_answers"][0]["value"] == "50k RPS"


@pytest.mark.asyncio
async def test_local_runner_dispatches_gap_analyze_and_job_parse_and_records_errors() -> None:
    """Verify run_local_resume_job routes new agents and marks failed on ValueError."""
    with (
        patch(
            "app.repositories.firebase_client.firebase_service.async_merge", new_callable=AsyncMock
        ) as mock_merge,
        patch(
            "app.core.resume_jobs.run_resume_gap_analyze_job",
            new_callable=AsyncMock,
            return_value={"success": True, "coverageScore": 80},
        ) as mock_gap_runner,
        patch(
            "app.core.resume_jobs.run_job_parse_job",
            new_callable=AsyncMock,
            side_effect=ValueError("Unsafe or private job URL"),
        ) as mock_job_runner,
    ):
        await run_local_resume_job(
            "gap-local-1",
            {"uid": "u1"},
            agent_name="resume_gap_analyze",
        )
        mock_gap_runner.assert_awaited_once()

        await run_local_resume_job(
            "parse-local-1",
            {"uid": "u1", "job_url": "http://127.0.0.1/secret"},
            agent_name="job_parse",
        )
        mock_job_runner.assert_awaited_once()

    failed_calls = [
        call[0][1]
        for call in mock_merge.call_args_list
        if call[0][0] == "resume_parse_jobs/parse-local-1" and call[0][1].get("status") == "failed"
    ]
    assert len(failed_calls) == 1
    assert "Unsafe or private job URL" in failed_calls[0]["result"]["error"]


def test_analyze_gaps_succeeds_when_application_channel_omitted(
    auth_client: TestClient,
) -> None:
    """POST /api/v1/resume/analyze-gaps accepts targetContext without applicationChannel."""
    with (
        patch(
            "app.views.resume.firebase_service.async_create_or_get_resume_job",
            new_callable=AsyncMock,
            return_value=("gap-job-no-channel", True),
        ),
        patch("app.views.resume.spawn_resume_parse", new_callable=AsyncMock) as mock_spawn,
    ):
        resp = auth_client.post(
            "/api/v1/resume/analyze-gaps",
            headers=_headers(uid="valid-user", idempotency_key="gap-idem-no-channel"),
            json={
                "uid": "valid-user",
                "targetContext": {
                    "targetType": "specific_job",
                    "targetRoleTitle": "Senior Backend Engineer",
                    "pageBudget": "one_page",
                    "spotlightSkills": ["Go", "Kafka"],
                },
            },
        )
    assert resp.status_code == 202
    assert resp.json() == {"job_id": "gap-job-no-channel", "status": "queued"}
    spawned_payload: dict[str, Any] = mock_spawn.call_args[0][1]
    assert spawned_payload["target_context"]["application_channel"] is None
    assert spawned_payload["target_context"]["target_role_title"] == "Senior Backend Engineer"


def test_resume_generate_succeeds_when_application_channel_omitted(
    auth_client: TestClient,
) -> None:
    """POST /api/v1/resume/generate accepts targetContext without applicationChannel."""
    with (
        patch(
            "app.views.resume.firebase_service.async_create_or_get_resume_job",
            new_callable=AsyncMock,
            return_value=("gen-job-no-channel", True),
        ),
        patch("app.views.resume.spawn_resume_parse", new_callable=AsyncMock) as mock_spawn,
    ):
        resp = auth_client.post(
            "/api/v1/resume/generate",
            headers=_headers(uid="valid-user"),
            json={
                "uid": "valid-user",
                "userEmail": "valid@example.com",
                "templateId": "clean-ats",
                "targetContext": {
                    "targetType": "general",
                    "roleCategory": "backend",
                    "targetRoleTitle": "Senior Backend Engineer",
                    "pageBudget": "one_page",
                    "curateSimilarJobs": True,
                },
                "saveToProfile": True,
            },
        )
    assert resp.status_code == 202
    assert resp.json() == {"job_id": "gen-job-no-channel", "status": "queued"}
    spawned_payload: dict[str, Any] = mock_spawn.call_args[0][1]
    assert spawned_payload["target_context"]["application_channel"] is None
    assert spawned_payload["target_context"]["role_category"] == "backend"
