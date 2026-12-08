import json
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.resume_gap_agent import ResumeGapAgent
from app.config import Settings
from app.controllers.resume_gap_controller import ResumeGapController
from app.models.resume_generator import (
    GapAnalysisRequest,
    GapAnalysisResponse,
    GapQuestion,
    ResumeTargetContext,
    SpecificJobTargetInput,
)
from app.prompts.resume_gap.v1 import build_resume_gap_prompts


@pytest.mark.asyncio
async def test_resume_gap_agent_caps_questions_to_four_and_adds_unit_hints() -> None:
    """Gap agent enforces <= 4 questions and populates default unitHints on metric questions."""
    six_questions = [
        GapQuestion(id=f"q{i}", kind="metric", prompt=f"Metric prompt {i}", experience_ref="Acme")
        for i in range(1, 7)
    ]
    llm_response = GapAnalysisResponse(
        coverage_score=58,
        questions=six_questions,
        missing_required_skills=["Kafka", "Kubernetes"],
        unquantified_experiences=["Acme — Backend Engineer"],
    )

    mock_structured = AsyncMock()
    mock_structured.ainvoke = AsyncMock(return_value=llm_response)
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    agent = ResumeGapAgent(model_name="gemini")
    with patch("app.agents.base.create_llm_for_provider", return_value=mock_llm):
        result = await agent.analyze_gaps(
            profile_data={"full_name": "{{PII_NAME_1}}", "skills": ["Python"]},
            target_context=ResumeTargetContext(target_role_title="Senior Backend Engineer"),
        )

    assert result.coverage_score == 58
    assert len(result.questions) == 4
    assert all(q.unit_hints for q in result.questions)
    assert result.missing_required_skills == ["Kafka", "Kubernetes"]


@pytest.mark.asyncio
async def test_resume_gap_agent_returns_zero_questions_when_profile_strongly_covers_target() -> (
    None
):
    """Strong profiles with >=90 coverage and no gaps yield 0 questions."""
    llm_response = GapAnalysisResponse(
        coverage_score=94,
        questions=[GapQuestion(id="q1", kind="ownership", prompt="Optional?")],
        missing_required_skills=[],
        unquantified_experiences=[],
    )
    mock_structured = AsyncMock()
    mock_structured.ainvoke = AsyncMock(return_value=llm_response)
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    agent = ResumeGapAgent(model_name="gemini")
    with patch("app.agents.base.create_llm_for_provider", return_value=mock_llm):
        result = await agent.analyze_gaps(profile_data={"skills": ["Go", "Kafka"]})

    assert result.coverage_score == 94
    assert result.questions == []


@pytest.mark.asyncio
async def test_resume_gap_controller_anonymizes_and_restores_pii() -> None:
    """Verify PIIVault scrubs candidate PII before LLM and restores placeholders on questions."""
    settings = Settings()
    controller = ResumeGapController(settings)

    mock_profile: dict[str, Any] = {
        "full_name": "Elena Rostova",
        "email": "elena@example.com",
        "phone": "+1 (555) 888-9999",
        "raw_text": "Elena Rostova built billing APIs at StripeScale.",
        "experience": [
            {
                "company": "StripeScale",
                "title": "Senior Backend Engineer",
                "description": "Elena led migration of payment webhooks.",
            }
        ],
    }

    async def _mock_analyze(
        profile_data: dict[str, Any],
        preferences_data: dict[str, Any] | None = None,
        raw_text: str | None = None,
        target_context: ResumeTargetContext | None = None,
        model: str = "gemini",
    ) -> GapAnalysisResponse:
        # Ensure PII was scrubbed before agent call
        assert "Elena Rostova" not in str(profile_data)
        assert "elena@example.com" not in str(profile_data)
        assert "Elena Rostova" not in (raw_text or "")
        name_token = str(profile_data.get("full_name") or "{{PII_NAME_1}}")
        return GapAnalysisResponse(
            coverage_score=65,
            questions=[
                GapQuestion(
                    id="q1",
                    kind="metric",
                    prompt=f"At StripeScale, how did {name_token}'s webhook migration impact latency or volume?",
                    experience_ref="StripeScale — Senior Backend Engineer",
                    unit_hints=["Latency / Speed", "Scale / Traffic"],
                ),
                GapQuestion(
                    id="q2",
                    kind="skill_gap",
                    prompt="This Staff Backend opening emphasizes Kafka. Do you have production experience with it?",
                    target_skill="Kafka",
                ),
            ],
            missing_required_skills=["Kafka"],
            unquantified_experiences=["StripeScale — Senior Backend Engineer"],
        )

    with (
        patch(
            "app.controllers.resume_gap_controller.firebase_service.async_get",
            new_callable=AsyncMock,
        ) as mock_get,
        patch(
            "app.controllers.resume_gap_controller.firebase_service.async_merge",
            new_callable=AsyncMock,
        ) as mock_merge,
        patch.object(
            controller.agent,
            "analyze_gaps",
            new_callable=AsyncMock,
            side_effect=_mock_analyze,
        ),
    ):

        def _get_impl(path: str) -> dict[str, Any]:
            return mock_profile if "profile/" in path else {}

        mock_get.side_effect = _get_impl

        request = GapAnalysisRequest(
            uid="uid-elena",
            target_context=ResumeTargetContext(
                target_type="specific_job",
                target_role_title="Staff Backend Engineer",
                specific_job=SpecificJobTargetInput(
                    job_title="Staff Backend Engineer",
                    required_skills=["Kafka"],
                ),
            ),
        )
        result = await controller.analyze_gaps(request, "gap-job-1")

    assert result["success"] is True
    assert result["coverageScore"] == 65
    assert len(result["questions"]) == 2
    assert "Elena Rostova" in result["questions"][0]["prompt"]
    assert "{{PII_" not in str(result)

    mock_merge.assert_awaited_once()
    job_path, job_doc = mock_merge.call_args[0]
    assert job_path == "resume_parse_jobs/gap-job-1"
    assert job_doc["status"] == "completed"
    assert job_doc["result"]["coverageScore"] == 65


@pytest.mark.asyncio
async def test_resume_gap_controller_fails_when_profile_missing() -> None:
    """Missing profile/{uid} raises actionable ValueError."""
    controller = ResumeGapController(Settings())
    with (
        patch(
            "app.controllers.resume_gap_controller.firebase_service.async_get",
            new_callable=AsyncMock,
            return_value=None,
        ),
        pytest.raises(ValueError, match="Career profile not found"),
    ):
        await controller.analyze_gaps(GapAnalysisRequest(uid="uid-missing"), "gap-job-missing")


def test_build_resume_gap_prompts_infers_effective_application_channel() -> None:
    """Gap prompts infer effective_application_channel when targetContext omits applicationChannel."""
    profile: dict[str, object] = {"full_name": "{{PII_NAME_1}}", "skills": ["Python", "Go"]}
    omitted_target = ResumeTargetContext(target_role_title="Senior Backend Engineer")
    assert omitted_target.application_channel is None

    for prefs, expected_channel in (
        ({"engineeringArchetype": "founding_engineer"}, "early_stage_startup"),
        ({"seniorityLevel": "staff_principal"}, "engineering_leadership"),
        ({}, "standard_ats"),
    ):
        messages = build_resume_gap_prompts(
            profile_data=profile,
            preferences_data=prefs,
            target_context=omitted_target,
        )
        human_content = str(messages[1].content)
        json_block = human_content.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
        payload = cast("dict[str, object]", json.loads(json_block))
        assert payload["effective_application_channel"] == expected_channel
        assert cast("dict[str, object]", payload["target_context"])["applicationChannel"] is None

    override_messages = build_resume_gap_prompts(
        profile_data=profile,
        preferences_data={"engineeringArchetype": "founding_engineer"},
        target_context=ResumeTargetContext(application_channel="freelance_consulting"),
    )
    override_json = str(override_messages[1].content).split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    override_payload = cast("dict[str, object]", json.loads(override_json))
    assert override_payload["effective_application_channel"] == "freelance_consulting"
