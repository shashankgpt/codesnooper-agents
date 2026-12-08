import json
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import BaseMessage

from app.agents.resume_generator_agent import ResumeGeneratorAgent
from app.agents.resume_grounding import analyze_resume_grounding
from app.config import Settings
from app.controllers.resume_generator_controller import ResumeGeneratorController
from app.models.resume_generator import (
    GroundingAudit,
    HitlAnswer,
    ResumeCustomSection,
    ResumeDraftOutput,
    ResumeExperience,
    ResumeGenerateJobRequest,
    ResumeGenerationOutput,
    ResumePersonalInfo,
    ResumeProject,
    ResumeSkillCategory,
    ResumeTargetContext,
    SpecificJobTargetInput,
)
from app.prompts.resume_generator.v1 import (
    SYSTEM_RESUME_GENERATOR,
    build_resume_generator_prompts,
)


def test_anti_fabrication_prompt_rules_and_target_context_injection() -> None:
    """Verify prompt prohibits fabricated metrics and injects targetContext + hitlAnswers."""
    assert "47%" in SYSTEM_RESUME_GENERATOR
    assert "NEVER invent, guess, or estimate percentages" in SYSTEM_RESUME_GENERATOR
    assert "Action Verb + Context/Problem + Metric/Impact formula" not in SYSTEM_RESUME_GENERATOR

    target = ResumeTargetContext(
        target_type="specific_job",
        role_category="backend",
        target_role_title="Staff Distributed Systems Engineer",
        application_channel="early_stage_startup",
        page_budget="one_page",
        specific_job=SpecificJobTargetInput(
            job_title="Staff Backend Engineer",
            company="Acme AI",
            required_skills=["Go", "Kafka", "Rust"],
        ),
        spotlight_skills=["Go", "Kafka"],
        omit_topics=["PHP"],
        curate_similar_jobs=True,
    )
    answers = [
        HitlAnswer(
            question_id="q1",
            kind="metric",
            status="confirmed",
            experience_ref="CloudCorp — Staff Backend Engineer",
            metric_category="Scale / Traffic",
            value="50k RPS",
            detail="Scaled Kafka ingestion to 50k RPS",
        ),
        HitlAnswer(
            question_id="q2",
            kind="metric",
            status="no_metric",
            experience_ref="StartupX — Software Engineer",
        ),
        HitlAnswer(
            question_id="q3",
            kind="skill_gap",
            status="no_skill",
            target_skill="Rust",
        ),
    ]

    messages = build_resume_generator_prompts(
        profile_data={"full_name": "{{PII_NAME_1}}", "skills": ["Go", "Kafka"]},
        target_role="Staff Distributed Systems Engineer",
        target_context=target,
        hitl_answers=answers,
    )
    human_content = str(messages[1].content)
    assert "early_stage_startup" in human_content
    assert "one_page" in human_content
    assert "confirmed_answers" in human_content
    assert "no_metric_experiences" in human_content
    assert "excluded_skills" in human_content
    assert "Rust" in human_content
    assert "50k RPS" in human_content


def _extract_prompt_payload(messages: list[BaseMessage]) -> dict[str, object]:
    """Parse JSON context payload embedded in the human prompt message."""
    content = str(messages[1].content)
    json_block = content.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    return cast("dict[str, object]", json.loads(json_block))


def test_resume_target_context_defaults_and_application_channel_inference() -> None:
    """ResumeTargetContext omits applicationChannel by default and prompts infer effective channel."""
    default_target = ResumeTargetContext()
    assert default_target.application_channel is None
    assert "effective_application_channel" in SYSTEM_RESUME_GENERATOR
    assert "applicationChannel" in SYSTEM_RESUME_GENERATOR

    profile: dict[str, object] = {"full_name": "Alex Rivera", "skills": ["Go"]}

    # 1. early_stage_startup via founding_engineer, seed_early, and fast_paced_startup
    for startup_prefs in (
        {"engineeringArchetype": "founding_engineer"},
        {"companyStages": ["seed_early"]},
        {"companyCulture": ["fast_paced_startup"]},
        {"engineering_archetype": "founding_engineer"},
    ):
        target = ResumeTargetContext(target_role_title="Backend Engineer")
        payload = _extract_prompt_payload(
            build_resume_generator_prompts(
                profile_data=profile,
                preferences_data=startup_prefs,
                target_context=target,
            )
        )
        assert payload["effective_application_channel"] == "early_stage_startup"
        assert target.application_channel is None
        assert cast("dict[str, object]", payload["target_context"])["applicationChannel"] is None

    # 2. enterprise / faang_bigtech prevents seed_early / fast_paced_startup inference
    for large_org_prefs in (
        {"companyStages": ["seed_early", "enterprise"]},
        {"companyStages": ["faang_bigtech"], "companyCulture": ["fast_paced_startup"]},
    ):
        payload = _extract_prompt_payload(
            build_resume_generator_prompts(
                profile_data=profile,
                preferences_data=large_org_prefs,
                target_context=ResumeTargetContext(target_role_title="Backend Engineer"),
            )
        )
        assert payload["effective_application_channel"] == "standard_ats"

    # 3. engineering_leadership via archetype, seniorityLevel, or role_category
    for leadership_target, leadership_prefs in (
        (ResumeTargetContext(), {"engineeringArchetype": "tech_lead"}),
        (ResumeTargetContext(), {"engineeringArchetype": "people_manager"}),
        (ResumeTargetContext(), {"seniorityLevel": "staff_principal"}),
        (ResumeTargetContext(), {"seniority_level": "lead"}),
        (ResumeTargetContext(role_category="engineering_manager"), {}),
    ):
        payload = _extract_prompt_payload(
            build_resume_generator_prompts(
                profile_data=profile,
                preferences_data=leadership_prefs,
                target_context=leadership_target,
            )
        )
        assert payload["effective_application_channel"] == "engineering_leadership"

    # 4. standard_ats fallback when neither target nor preferences signal startup/leadership
    fallback_payload = _extract_prompt_payload(
        build_resume_generator_prompts(
            profile_data=profile,
            preferences_data={},
            target_context=ResumeTargetContext(target_role_title="Senior Backend Engineer"),
        )
    )
    assert fallback_payload["effective_application_channel"] == "standard_ats"

    # 5. explicit application_channel overrides inferred preferences (both model and dict)
    explicit_model_payload = _extract_prompt_payload(
        build_resume_generator_prompts(
            profile_data=profile,
            preferences_data={"engineeringArchetype": "founding_engineer"},
            target_context=ResumeTargetContext(application_channel="standard_ats"),
        )
    )
    assert explicit_model_payload["effective_application_channel"] == "standard_ats"

    explicit_dict_payload = _extract_prompt_payload(
        build_resume_generator_prompts(
            profile_data=profile,
            preferences_data={"engineeringArchetype": "tech_lead"},
            target_context={"applicationChannel": "freelance_consulting"},
        )
    )
    assert explicit_dict_payload["effective_application_channel"] == "freelance_consulting"


@pytest.mark.asyncio
async def test_resume_generator_agent_repair_loop_strips_fabricated_47_percent_and_no_skill() -> (
    None
):
    """Fabricated 47% metric and no_skill leak trigger repair_ungrounded and are removed."""
    profile: dict[str, Any] = {
        "full_name": "{{PII_NAME_1}}",
        "skills": ["Go", "Kafka", "PostgreSQL"],
        "experience": [
            {
                "company": "CloudCorp",
                "title": "Staff Backend Engineer",
                "description": "Built distributed event pipelines handling 50k RPS.",
            }
        ],
    }
    target = ResumeTargetContext(
        target_type="specific_job",
        target_role_title="Staff Backend Engineer",
        specific_job=SpecificJobTargetInput(
            job_title="Staff Backend Engineer",
            required_skills=["Go", "Kafka", "Rust"],
            job_description="Must handle 10M DAU and write Rust services.",
        ),
    )
    hitl = [
        HitlAnswer(
            question_id="q1",
            kind="skill_gap",
            status="no_skill",
            target_skill="Rust",
        )
    ]

    fabricated_draft = ResumeDraftOutput(
        title="{{PII_NAME_1}} — Staff Backend Engineer Resume",
        personal_info=ResumePersonalInfo(
            full_name="{{PII_NAME_1}}",
            email="{{PII_EMAIL_1}}",
            summary="Backend engineer specializing in Go, Kafka, and Rust systems.",
        ),
        experience=[
            ResumeExperience(
                company="CloudCorp",
                role="Staff Backend Engineer",
                start_date="Jan 2021",
                end_date="Present",
                current=True,
                description=(
                    "<ul><li>Reduced p95 latency by 47% while serving 50k RPS.</li>"
                    "<li>Built Rust sidecar services.</li></ul>"
                ),
                tech_stack=["Go", "Kafka", "Rust"],
            )
        ],
        skills=[
            ResumeSkillCategory(category="Languages", items=["Go", "Rust"]),
            ResumeSkillCategory(category="Streaming", items=["Kafka"]),
        ],
        ats_tags=["Go", "Kafka", "Rust", "PostgreSQL"],
    )

    repaired_draft = ResumeDraftOutput(
        title="{{PII_NAME_1}} — Staff Backend Engineer Resume",
        personal_info=ResumePersonalInfo(
            full_name="{{PII_NAME_1}}",
            email="{{PII_EMAIL_1}}",
            summary="Backend engineer specializing in distributed Go and Kafka systems.",
        ),
        experience=[
            ResumeExperience(
                company="CloudCorp",
                role="Staff Backend Engineer",
                start_date="Jan 2021",
                end_date="Present",
                current=True,
                description=(
                    "<ul><li>Architected high-throughput event pipelines serving 50k RPS "
                    "with deterministic backpressure handling.</li></ul>"
                ),
                tech_stack=["Go", "Kafka"],
            )
        ],
        skills=[
            ResumeSkillCategory(category="Languages", items=["Go"]),
            ResumeSkillCategory(category="Streaming", items=["Kafka"]),
        ],
        ats_tags=["Go", "Kafka", "PostgreSQL"],
    )

    mock_structured = AsyncMock()
    mock_structured.ainvoke = AsyncMock(side_effect=[fabricated_draft, repaired_draft])
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    agent = ResumeGeneratorAgent(model_name="gemini")
    with patch("app.agents.base.create_llm_for_provider", return_value=mock_llm):
        result = await agent.generate_resume(
            profile_data=profile,
            raw_text="CloudCorp Staff Backend Engineer handling 50k RPS.",
            target_role="Staff Backend Engineer",
            target_context=target,
            hitl_answers=hitl,
        )

    # Curate + Repair = 2 LLM invocations
    assert mock_structured.ainvoke.await_count == 2
    assert "47%" not in result.experience[0].description
    assert "50k RPS" in result.experience[0].description
    assert "Rust" not in result.ats_tags
    assert all("Rust" not in cat.items for cat in result.skills)

    assert result.grounding_audit is not None
    assert "50k RPS" in result.grounding_audit.verified_metrics
    assert result.grounding_audit.flagged_claims == []
    assert "Rust" in result.grounding_audit.skill_gaps_for_prep
    assert "Rust" in result.skill_gaps_for_prep
    assert any("47%" in item for item in result.grounding_audit.ai_reframed_items)


@pytest.mark.asyncio
async def test_resume_generator_agent_flags_residual_metrics_and_scrubs_structured_no_skill() -> (
    None
):
    """If repair leaves an unverified metric or no_skill in tags, deterministic audit flags & scrubs."""
    profile: dict[str, Any] = {
        "full_name": "Alex Rivera",
        "skills": ["Python"],
        "experience": [{"company": "DataCo", "title": "Backend Engineer"}],
    }
    hitl = [
        HitlAnswer(
            question_id="q1",
            kind="skill_gap",
            status="no_skill",
            target_skill="Kubernetes",
        )
    ]

    bad_draft = ResumeDraftOutput(
        title="Alex Rivera — Backend Engineer Resume",
        personal_info=ResumePersonalInfo(
            full_name="Alex Rivera",
            email="alex@example.com",
            summary="Backend engineer building Python services.",
        ),
        experience=[
            ResumeExperience(
                company="DataCo",
                role="Backend Engineer",
                start_date="2022",
                end_date="Present",
                current=True,
                description="<ul><li>Cut cloud spend by 60% and served 10M DAU.</li></ul>",
                tech_stack=["Python", "Kubernetes"],
            )
        ],
        skills=[
            ResumeSkillCategory(category="Core", items=["Python", "Kubernetes"]),
        ],
        ats_tags=["Python", "Kubernetes"],
    )

    mock_structured = AsyncMock()
    # Both initial draft and repair return the unfixed draft
    mock_structured.ainvoke = AsyncMock(side_effect=[bad_draft, bad_draft])
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    agent = ResumeGeneratorAgent(model_name="gemini")
    with patch("app.agents.base.create_llm_for_provider", return_value=mock_llm):
        result = await agent.generate_resume(
            profile_data=profile,
            raw_text="DataCo Backend Engineer using Python.",
            hitl_answers=hitl,
        )

    assert mock_structured.ainvoke.await_count == 2
    # Deterministic scrub still strips Kubernetes from structured skills/atsTags/techStack
    assert "Kubernetes" not in result.ats_tags
    assert all("Kubernetes" not in cat.items for cat in result.skills)
    assert "Kubernetes" not in result.experience[0].tech_stack

    assert result.grounding_audit is not None
    flagged_joined = " ".join(result.grounding_audit.flagged_claims)
    assert "60%" in flagged_joined
    assert "10M DAU" in flagged_joined
    assert "Kubernetes" in result.skill_gaps_for_prep


def test_grounding_verifier_ignores_tech_numbers_and_matches_normalized_units() -> None:
    """Ensure K8s/Web3/HTML5/HTTP2/years are not flagged, while 50k==50,000 and 1.5s==1500ms match."""
    draft = ResumeDraftOutput(
        title="Sam Lee — Fullstack Engineer Resume",
        personal_info=ResumePersonalInfo(
            full_name="Sam Lee",
            email="sam@example.com",
            summary="Engineer shipping Web3, HTML5, HTTP/2, and K8s applications in 2024.",
        ),
        experience=[
            ResumeExperience(
                company="Acme Systems",
                role="Senior Engineer",
                start_date="2021",
                end_date="Present",
                current=True,
                description=(
                    "<ul><li>Handled 50k RPS on 0-to-1 S3 pipeline with 1.5s batch sync.</li></ul>"
                ),
            )
        ],
        projects=[
            ResumeProject(
                name="Edge Proxy",
                description="<ul><li>Maintained 99.9% uptime across Web3 nodes.</li></ul>",
            )
        ],
        custom_sections=[
            ResumeCustomSection(
                title="Notes",
                content="<ul><li>HTTP/2 gateway deployed on EC2.</li></ul>",
            )
        ],
    )
    check = analyze_resume_grounding(
        draft,
        profile_data={
            "experience": [{"company": "Acme Systems, Inc.", "title": "Senior Engineer"}],
        },
        raw_text="Handled 50,000 RPS with 1500ms batch sync and 99.9% uptime.",
    )
    assert check.unverified_metrics == []
    assert check.unverified_employers == []
    assert "50k" in check.verified_metrics or "50k RPS" in check.verified_metrics
    assert "1.5s" in check.verified_metrics
    assert "99.9%" in check.verified_metrics


@pytest.mark.asyncio
async def test_controller_save_to_profile_true_enriches_firestore_and_persists_target_context() -> (
    None
):
    """Verify save_to_profile=True merges confirmed HITL answers into profile/{uid} and persists targetContext."""
    settings = Settings()
    controller = ResumeGeneratorController(settings)

    mock_profile: dict[str, Any] = {
        "full_name": "Jordan Smith",
        "email": "jordan@example.com",
        "skills": ["Go", "PostgreSQL"],
        "experience": [
            {
                "company": "CloudCorp",
                "title": "Staff Backend Engineer",
                "start_date": "Jan 2021",
                "end_date": "Present",
                "is_current": True,
                "highlights": ["Designed multi-region event pipeline"],
            }
        ],
    }

    target_context = ResumeTargetContext(
        target_type="specific_job",
        role_category="backend",
        target_role_title="Principal Backend Engineer",
        application_channel="engineering_leadership",
        page_budget="two_pages",
        spotlight_skills=["Go", "Kafka"],
    )
    hitl_answers = [
        HitlAnswer(
            question_id="q1",
            kind="skill_gap",
            status="confirmed",
            target_skill="Kafka",
            experience_ref="CloudCorp — Staff Backend Engineer",
            detail="Operated multi-AZ Kafka clusters",
        ),
        HitlAnswer(
            question_id="q2",
            kind="metric",
            status="confirmed",
            experience_ref="CloudCorp — Staff Backend Engineer",
            metric_category="Scale / Traffic",
            value="50k RPS",
            detail="Sustained 50k RPS at p99 12ms",
        ),
        HitlAnswer(
            question_id="q3",
            kind="skill_gap",
            status="no_skill",
            target_skill="Rust",
        ),
    ]

    mock_output = ResumeGenerationOutput(
        title="Jordan Smith — Principal Backend Engineer Resume",
        personal_info=ResumePersonalInfo(
            full_name="Jordan Smith",
            email="jordan@example.com",
            summary="Backend leader specializing in Go and Kafka.",
        ),
        grounding_audit=GroundingAudit(
            verified_metrics=["50k RPS", "12ms"],
            flagged_claims=[],
            skill_gaps_for_prep=["Rust"],
            ai_reframed_items=[],
        ),
        skill_gaps_for_prep=["Rust"],
    )

    with (
        patch(
            "app.controllers.resume_generator_controller.firebase_service.async_get",
            new_callable=AsyncMock,
        ) as mock_get,
        patch(
            "app.controllers.resume_generator_controller.firebase_service.async_set",
            new_callable=AsyncMock,
        ) as mock_set,
        patch(
            "app.controllers.resume_generator_controller.firebase_service.async_merge",
            new_callable=AsyncMock,
        ) as mock_merge,
        patch.object(
            controller.agent,
            "generate_resume",
            new_callable=AsyncMock,
            return_value=mock_output,
        ) as mock_agent_gen,
    ):

        def _get_impl(path: str) -> dict[str, Any]:
            return mock_profile if "profile/" in path else {}

        mock_get.side_effect = _get_impl

        request = ResumeGenerateJobRequest(
            uid="uid-jordan",
            user_email="jordan@example.com",
            target_context=target_context,
            hitl_answers=hitl_answers,
            save_to_profile=True,
        )
        result = await controller.generate_resume(request, "job-enrich-1")

    assert result["success"] is True

    # Profile write-back occurred via async_merge("profile/uid-jordan", ...)
    profile_merges = [
        call for call in mock_merge.call_args_list if call[0][0] == "profile/uid-jordan"
    ]
    assert len(profile_merges) == 1
    patch_doc = profile_merges[0][0][1]
    assert "Kafka" in patch_doc["skills"]
    assert "Go" in patch_doc["skills"]
    exp_highlights = patch_doc["experience"][0]["highlights"]
    assert any("50k RPS" in h for h in exp_highlights)
    assert "raw_text" in patch_doc and "50k RPS" in patch_doc["raw_text"]

    # Agent received target_context & hitl_answers
    agent_kwargs = mock_agent_gen.call_args[1]
    assert agent_kwargs["target_context"] == target_context
    assert len(agent_kwargs["hitl_answers"]) == 3

    # Persisted resume doc contains targetContext, groundingAudit, skillGapsForPrep
    _, saved_resume = mock_set.call_args[0]
    assert saved_resume["targetContext"]["targetRoleTitle"] == "Principal Backend Engineer"
    assert saved_resume["groundingAudit"]["verifiedMetrics"] == ["50k RPS", "12ms"]
    assert saved_resume["skillGapsForPrep"] == ["Rust"]


@pytest.mark.asyncio
async def test_controller_save_to_profile_false_skips_profile_writeback() -> None:
    """Verify save_to_profile=False leaves profile/{uid} untouched while persisting resume metadata."""
    settings = Settings()
    controller = ResumeGeneratorController(settings)

    mock_profile: dict[str, Any] = {
        "full_name": "Jordan Smith",
        "email": "jordan@example.com",
        "skills": ["Go"],
    }
    hitl_answers = [
        HitlAnswer(
            question_id="q1",
            kind="skill_gap",
            status="confirmed",
            target_skill="Kafka",
        )
    ]
    mock_output = ResumeGenerationOutput(
        title="Jordan Smith — Resume",
        personal_info=ResumePersonalInfo(
            full_name="Jordan Smith",
            email="jordan@example.com",
            summary="Backend engineer.",
        ),
    )

    with (
        patch(
            "app.controllers.resume_generator_controller.firebase_service.async_get",
            new_callable=AsyncMock,
            return_value=mock_profile,
        ),
        patch(
            "app.controllers.resume_generator_controller.firebase_service.async_set",
            new_callable=AsyncMock,
        ),
        patch(
            "app.controllers.resume_generator_controller.firebase_service.async_merge",
            new_callable=AsyncMock,
        ) as mock_merge,
        patch.object(
            controller.agent,
            "generate_resume",
            new_callable=AsyncMock,
            return_value=mock_output,
        ),
    ):
        request = ResumeGenerateJobRequest(
            uid="uid-jordan",
            user_email="jordan@example.com",
            hitl_answers=hitl_answers,
            save_to_profile=False,
        )
        await controller.generate_resume(request, "job-no-save-1")

    profile_merges = [
        call for call in mock_merge.call_args_list if call[0][0] == "profile/uid-jordan"
    ]
    assert len(profile_merges) == 0
