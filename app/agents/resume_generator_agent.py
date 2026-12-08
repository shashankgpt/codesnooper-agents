import logging
from typing import Any, Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.base import invoke_structured_with_retry
from app.agents.resume_grounding import (
    analyze_resume_grounding,
    build_grounding_audit,
    scrub_forbidden_structured_skills,
)
from app.models.resume_generator import (
    HitlAnswer,
    ResumeDraftOutput,
    ResumeGenerationOutput,
    ResumeTargetContext,
)
from app.prompts.resume_generator.v1 import (
    build_resume_generator_prompts,
    build_resume_repair_prompts,
)

logger = logging.getLogger(__name__)


class ResumeAgentState(TypedDict):
    """Execution state for the resume generator LangGraph agent."""

    profile_data: dict[str, Any]
    preferences_data: NotRequired[dict[str, Any]]
    raw_text: NotRequired[str | None]
    target_role: NotRequired[str | None]
    target_context: NotRequired[ResumeTargetContext | None]
    hitl_answers: NotRequired[list[HitlAnswer]]
    model: NotRequired[str]
    draft_output: NotRequired[ResumeDraftOutput | None]
    resume_output: NotRequired[ResumeGenerationOutput | None]
    repair_attempts: NotRequired[int]
    needs_repair: NotRequired[bool]
    unverified_metrics: NotRequired[list[str]]
    forbidden_skills: NotRequired[list[str]]
    unverified_employers: NotRequired[list[str]]
    initial_flagged_claims: NotRequired[list[str]]
    error: NotRequired[str | None]
    model_used: NotRequired[str]


class ResumeGeneratorAgent:
    """Agent that curates high-signal SWE ATS resumes with anti-fabrication grounding audit."""

    def __init__(self, model_name: str = "gemini") -> None:
        self.default_model = model_name
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        workflow = StateGraph(ResumeAgentState)
        workflow.add_node("curate_resume", self._curate_resume_node)
        workflow.add_node("verify_grounding", self._verify_grounding_node)
        workflow.add_node("repair_ungrounded", self._repair_ungrounded_node)

        workflow.add_edge(START, "curate_resume")
        workflow.add_edge("curate_resume", "verify_grounding")
        workflow.add_conditional_edges(
            "verify_grounding",
            self._route_after_verification,
            {
                "repair_ungrounded": "repair_ungrounded",
                "end": END,
            },
        )
        workflow.add_edge("repair_ungrounded", "verify_grounding")
        return workflow.compile()

    @staticmethod
    def _route_after_verification(
        state: ResumeAgentState,
    ) -> Literal["repair_ungrounded", "end"]:
        if state.get("error") or not state.get("draft_output"):
            return "end"
        if state.get("needs_repair") and state.get("repair_attempts", 0) < 1:
            return "repair_ungrounded"
        return "end"

    async def _curate_resume_node(self, state: ResumeAgentState) -> ResumeAgentState:
        """Call LLM with structured output to generate curated ATS resume draft."""
        provider = state.get("model") or self.default_model
        messages = build_resume_generator_prompts(
            profile_data=state["profile_data"],
            preferences_data=state.get("preferences_data"),
            raw_text=state.get("raw_text"),
            target_role=state.get("target_role"),
            target_context=state.get("target_context"),
            hitl_answers=state.get("hitl_answers"),
        )

        try:
            draft = await invoke_structured_with_retry(
                provider,
                ResumeDraftOutput,
                messages,
                empty_error_message="LLM returned empty or unparseable resume output",
            )
            return {
                **state,
                "draft_output": draft,
                "repair_attempts": 0,
                "needs_repair": False,
                "model_used": provider,
                "error": None,
            }
        except Exception as exc:
            logger.error("Failed to curate resume with provider '%s': %s", provider, exc)
            return {
                **state,
                "draft_output": None,
                "resume_output": None,
                "error": str(exc),
                "model_used": provider,
            }

    def _verify_grounding_node(self, state: ResumeAgentState) -> ResumeAgentState:
        """Deterministically verify draft against profile, raw_text, and HITL answers."""
        draft = state.get("draft_output")
        if state.get("error") or draft is None:
            return state
        repair_attempts = state.get("repair_attempts", 0)
        profile_data = state["profile_data"]
        raw_text = state.get("raw_text")
        hitl_answers = state.get("hitl_answers") or []
        target_context = state.get("target_context")

        check = analyze_resume_grounding(
            draft,
            profile_data=profile_data,
            raw_text=raw_text,
            hitl_answers=hitl_answers,
            target_context=target_context,
        )

        forbidden_skills = list(
            dict.fromkeys(
                [
                    *check.leaked_no_skills_prose,
                    *check.leaked_no_skills_structured,
                    *check.leaked_jd_skills_structured,
                ]
            )
        )

        # Pass 1: trigger one LLM repair if any unverified metrics, employers, or forbidden skills appear
        if check.has_repairable_issues and repair_attempts < 1:
            logger.info(
                "Grounding check found issues on pass 1 (metrics=%s, skills=%s, employers=%s); repairing",
                check.unverified_metrics,
                forbidden_skills,
                check.unverified_employers,
            )
            return {
                **state,
                "needs_repair": True,
                "unverified_metrics": check.unverified_metrics,
                "forbidden_skills": forbidden_skills,
                "unverified_employers": check.unverified_employers,
                "initial_flagged_claims": check.all_flagged_claims(),
            }

        # Pass 2 (or clean Pass 1): hard-scrub any forbidden skills from structured tags/lists
        scrubbed_skills: list[str] = []
        final_draft = draft
        if forbidden_skills:
            final_draft, scrubbed_skills = scrub_forbidden_structured_skills(
                draft, forbidden_skills
            )
            check = analyze_resume_grounding(
                final_draft,
                profile_data=profile_data,
                raw_text=raw_text,
                hitl_answers=hitl_answers,
                target_context=target_context,
            )

        audit = build_grounding_audit(
            check,
            initial_claims=state.get("initial_flagged_claims"),
            scrubbed_skills=scrubbed_skills,
        )
        final_output = ResumeGenerationOutput.model_validate(
            {
                **final_draft.model_dump(),
                "grounding_audit": audit,
                "skill_gaps_for_prep": list(audit.skill_gaps_for_prep),
            }
        )
        return {
            **state,
            "draft_output": final_draft,
            "resume_output": final_output,
            "needs_repair": False,
        }

    async def _repair_ungrounded_node(self, state: ResumeAgentState) -> ResumeAgentState:
        """Run one targeted repair pass to eliminate unverified metrics and forbidden skills."""
        draft = state.get("draft_output")
        if draft is None:
            return {**state, "repair_attempts": state.get("repair_attempts", 0) + 1}

        provider = state.get("model") or self.default_model
        messages = build_resume_repair_prompts(
            draft,
            unverified_metrics=state.get("unverified_metrics") or [],
            forbidden_skills=state.get("forbidden_skills") or [],
            unverified_employers=state.get("unverified_employers") or [],
            profile_data=state["profile_data"],
            raw_text=state.get("raw_text"),
            hitl_answers=state.get("hitl_answers"),
        )

        try:
            repaired_draft = await invoke_structured_with_retry(
                provider,
                ResumeDraftOutput,
                messages,
                empty_error_message="LLM returned empty repair output",
            )
            return {
                **state,
                "draft_output": repaired_draft,
                "repair_attempts": state.get("repair_attempts", 0) + 1,
                "needs_repair": False,
            }
        except Exception as exc:
            # Keep original draft and let final verify_grounding scrub structured tags & flag residual claims
            logger.warning("Repair pass failed, falling back to deterministic audit: %s", exc)
            return {
                **state,
                "repair_attempts": state.get("repair_attempts", 0) + 1,
                "needs_repair": False,
            }

    async def generate_resume(
        self,
        profile_data: dict[str, Any],
        preferences_data: dict[str, Any] | None = None,
        raw_text: str | None = None,
        target_role: str | None = None,
        model: str = "gemini",
        target_context: ResumeTargetContext | None = None,
        hitl_answers: list[HitlAnswer] | None = None,
    ) -> ResumeGenerationOutput:
        """Execute resume curation + grounding verification workflow and return output."""
        initial_state: ResumeAgentState = {
            "profile_data": profile_data,
            "preferences_data": preferences_data or {},
            "raw_text": raw_text,
            "target_role": target_role,
            "target_context": target_context,
            "hitl_answers": hitl_answers or [],
            "model": model,
            "repair_attempts": 0,
            "needs_repair": False,
        }
        final_state: ResumeAgentState = await self._graph.ainvoke(initial_state)

        resume_output = final_state.get("resume_output")
        if final_state.get("error") or resume_output is None:
            error_msg = final_state.get("error") or "Unknown resume generation error"
            raise RuntimeError(f"Resume curation failed: {error_msg}")

        return resume_output
