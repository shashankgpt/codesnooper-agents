import logging
from typing import Any, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.base import invoke_structured_with_retry
from app.models.resume_generator import (
    GapAnalysisResponse,
    GapQuestion,
    ResumeTargetContext,
)
from app.prompts.resume_gap.v1 import build_resume_gap_prompts

logger = logging.getLogger(__name__)

_DEFAULT_METRIC_HINTS = [
    "Latency / Speed",
    "Scale / Traffic",
    "Cost / Time Saved",
    "Revenue / Conversion",
]


class ResumeGapState(TypedDict):
    """Execution state for the pre-generation HITL gap analysis workflow."""

    profile_data: dict[str, Any]
    preferences_data: NotRequired[dict[str, Any]]
    raw_text: NotRequired[str | None]
    target_context: NotRequired[ResumeTargetContext | None]
    model: NotRequired[str]
    gap_output: NotRequired[GapAnalysisResponse | None]
    error: NotRequired[str | None]


def _normalize_gap_response(response: GapAnalysisResponse) -> GapAnalysisResponse:
    """Enforce deterministic <=4 question cap, unique IDs, and default metric unit hints."""
    score = max(0, min(100, response.coverage_score))
    if (
        score >= 90
        and not response.missing_required_skills
        and not response.unquantified_experiences
    ):
        return GapAnalysisResponse(
            coverage_score=score,
            questions=[],
            missing_required_skills=[],
            unquantified_experiences=[],
        )

    normalized_questions: list[GapQuestion] = []
    seen_ids: set[str] = set()
    for idx, q in enumerate(response.questions[:4], start=1):
        qid = (q.id or "").strip() or f"q{idx}"
        if qid in seen_ids:
            qid = f"q{idx}"
        seen_ids.add(qid)

        unit_hints = list(q.unit_hints)
        if q.kind == "metric" and not unit_hints:
            unit_hints = list(_DEFAULT_METRIC_HINTS)

        normalized_questions.append(q.model_copy(update={"id": qid, "unit_hints": unit_hints}))

    return GapAnalysisResponse(
        coverage_score=score,
        questions=normalized_questions,
        missing_required_skills=list(dict.fromkeys(response.missing_required_skills)),
        unquantified_experiences=list(dict.fromkeys(response.unquantified_experiences)),
    )


class ResumeGapAgent:
    """Agent that detects skill & metric gaps between a profile and resume target context."""

    def __init__(self, model_name: str = "gemini") -> None:
        self.default_model = model_name
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        workflow = StateGraph(ResumeGapState)
        workflow.add_node("analyze_gaps", self._analyze_gaps_node)
        workflow.add_edge(START, "analyze_gaps")
        workflow.add_edge("analyze_gaps", END)
        return workflow.compile()

    async def _analyze_gaps_node(self, state: ResumeGapState) -> ResumeGapState:
        provider = state.get("model") or self.default_model
        messages = build_resume_gap_prompts(
            profile_data=state["profile_data"],
            preferences_data=state.get("preferences_data"),
            raw_text=state.get("raw_text"),
            target_context=state.get("target_context"),
        )

        try:
            raw_output = await invoke_structured_with_retry(
                provider,
                GapAnalysisResponse,
                messages,
                empty_error_message="LLM returned empty or unparseable gap analysis output",
            )
            normalized = _normalize_gap_response(raw_output)
            return {
                **state,
                "gap_output": normalized,
                "error": None,
            }
        except Exception as exc:
            logger.error("Failed to analyze resume gaps with provider '%s': %s", provider, exc)
            return {
                **state,
                "gap_output": None,
                "error": str(exc),
            }

    async def analyze_gaps(
        self,
        profile_data: dict[str, Any],
        preferences_data: dict[str, Any] | None = None,
        raw_text: str | None = None,
        target_context: ResumeTargetContext | None = None,
        model: str = "gemini",
    ) -> GapAnalysisResponse:
        """Execute gap analysis workflow and return normalized GapAnalysisResponse."""
        initial_state: ResumeGapState = {
            "profile_data": profile_data,
            "preferences_data": preferences_data or {},
            "raw_text": raw_text,
            "target_context": target_context,
            "model": model,
        }
        final_state: ResumeGapState = await self._graph.ainvoke(initial_state)

        gap_output = final_state.get("gap_output")
        if final_state.get("error") or gap_output is None:
            error_msg = final_state.get("error") or "Unknown gap analysis error"
            raise RuntimeError(f"Resume gap analysis failed: {error_msg}")

        return gap_output
