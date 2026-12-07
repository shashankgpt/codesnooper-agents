"""Deterministic grounding verifier for anti-fabrication resume guardrails."""

import re
from dataclasses import dataclass
from typing import Any, cast

from app.models.resume_generator import (
    GroundingAudit,
    HitlAnswer,
    ResumeDraftOutput,
    ResumeTargetContext,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PII_TOKEN_RE = re.compile(r"\{\{PII_[A-Za-z0-9_]+\}\}")
_TECH_NUMBER_IGNORE_RE = re.compile(
    r"\b(?:web3|html5|css3|es6|s3|ec2|k8s|oauth2|http/?[123](?:\.\d)?|ipv[46]|sha-?\d+|0-to-1|24/7|b2[bc])\b",
    re.IGNORECASE,
)
_DECADE_RE = re.compile(r"^(?:19|20)\d{2}s$", re.IGNORECASE)
_COMPANY_SUFFIX_RE = re.compile(
    r"\b(?:inc|incorporated|llc|ltd|limited|corp|corporation|co|plc|gmbh|pvt|sa)\b\.?",
    re.IGNORECASE,
)

# Quantitative claim patterns: %, $, latency/time, multipliers, unit counts (with optional k/M/B), k/M/B scale, comma counts
_METRIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d+(?:\.\d+)?\s*%"),
    re.compile(r"\$\s*\d+(?:[.,]\d+)?(?:\s*[kKmMbB])?\+?"),
    re.compile(
        r"(?<![0-9A-Za-z])\d+(?:\.\d+)?\s*(?:ms|msec|us|µs|secs?|seconds?|mins?|minutes?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d+(?:\.\d+)?s\b"),
    re.compile(r"(?<![0-9A-Za-z])\d+(?:\.\d+)?x\b", re.IGNORECASE),
    re.compile(
        r"\b\d+(?:[.,]\d+)?\s*[kKmMbB]?\+?\s*(?:users|customers|clients|requests|rps|qps|tps|dau|mau|services|microservices|endpoints|engineers|developers|servers|nodes|regions|deployments|transactions)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d+(?:[.,]\d+)?\s*[kKmMbB]\+?(?![A-Za-z0-9])"),
    re.compile(r"\b\d{1,3}(?:,\d{3})+\+?\b"),
)

_SCALE_FACTORS = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}
_NUMBER_IN_TEXT_RE = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB])?")


@dataclass(slots=True)
class GroundingCheckResult:
    """Detailed verification findings for a generated resume draft."""

    verified_metrics: list[str]
    unverified_metrics: list[str]
    leaked_no_skills_prose: list[str]
    leaked_no_skills_structured: list[str]
    leaked_jd_skills_structured: list[str]
    unverified_employers: list[str]
    skill_gaps_for_prep: list[str]

    @property
    def has_repairable_issues(self) -> bool:
        return bool(
            self.unverified_metrics
            or self.leaked_no_skills_prose
            or self.leaked_no_skills_structured
            or self.leaked_jd_skills_structured
            or self.unverified_employers
        )

    def all_flagged_claims(self) -> list[str]:
        claims: list[str] = []
        for metric in self.unverified_metrics:
            claims.append(f"Unverified metric: {metric}")
        for skill in dict.fromkeys(
            [*self.leaked_no_skills_prose, *self.leaked_no_skills_structured]
        ):
            claims.append(f"Excluded skill present: {skill}")
        for skill in self.leaked_jd_skills_structured:
            claims.append(f"Unverified JD skill present: {skill}")
        for emp in self.unverified_employers:
            claims.append(f"Unverified employer: {emp}")
        return list(dict.fromkeys(claims))


def _flatten_strings(obj: object) -> list[str]:
    if isinstance(obj, str):
        return [obj] if obj.strip() else []
    if isinstance(obj, dict):
        items: list[str] = []
        obj_dict = cast("dict[object, object]", obj)
        for val in obj_dict.values():
            items.extend(_flatten_strings(val))
        return items
    if isinstance(obj, list):
        items = []
        obj_list = cast("list[object]", obj)
        for val in obj_list:
            items.extend(_flatten_strings(val))
        return items
    return []


def _strip_html_and_tokens(text: str) -> str:
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = _PII_TOKEN_RE.sub(" ", cleaned)
    return _TECH_NUMBER_IGNORE_RE.sub(" ", cleaned)


def _contains_skill(text: str, skill: str) -> bool:
    clean_skill = skill.strip()
    if not clean_skill:
        return False
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(clean_skill)}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return bool(pattern.search(text))


def _normalize_company(name: str) -> str:
    cleaned = _COMPANY_SUFFIX_RE.sub("", name.lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return " ".join(cleaned.split())


def _extract_metrics_from_text(text: str) -> list[str]:
    clean = _strip_html_and_tokens(text)
    found: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []

    for pattern in _METRIC_PATTERNS:
        for match in pattern.finditer(clean):
            token = " ".join(match.group(0).split())
            if _DECADE_RE.match(token):
                continue
            start, end = match.span()
            if any(s <= start and end <= e for s, e in occupied):
                continue
            occupied.append((start, end))
            found.append((start, token))

    found.sort(key=lambda item: item[0])
    return list(dict.fromkeys(token for _, token in found))


def _parse_scaled_number(token: str) -> float | None:
    match = _NUMBER_IN_TEXT_RE.search(token)
    if not match:
        return None
    raw_num = float(match.group(1).replace(",", ""))
    suffix = (match.group(2) or "").lower()
    return raw_num * _SCALE_FACTORS.get(suffix, 1.0)


def _is_metric_verified(metric: str, source_corpus: str) -> bool:
    metric_norm = " ".join(metric.lower().split()).replace(",", "")
    source_lower = source_corpus.lower()
    source_compact = source_lower.replace(",", "").replace(" ", "")

    if metric_norm.replace(" ", "") in source_compact:
        return True

    value = _parse_scaled_number(metric)
    if value is None:
        return False

    num_str = f"{value:g}"
    if "%" in metric_norm:
        base_num = metric_norm.rstrip("%").strip()
        return bool(re.search(rf"(?<!\d){re.escape(base_num)}\s*(?:%|percent)\b", source_lower))

    if "$" in metric_norm:
        for src_match in re.finditer(
            r"(?:\$|usd\s*)\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmMbB]|million|billion|thousand)?",
            source_lower,
        ):
            src_val = float(src_match.group(1).replace(",", ""))
            unit = (src_match.group(2) or "").lower()
            factor = {
                "k": 1e3,
                "thousand": 1e3,
                "m": 1e6,
                "million": 1e6,
                "b": 1e9,
                "billion": 1e9,
            }.get(unit, 1.0)
            if abs(src_val * factor - value) < 1e-6:
                return True
        return False

    if re.fullmatch(
        r"\d+(?:\.\d+)?\s*(?:ms|msec|us|µs|s|secs?|seconds?|mins?|minutes?)",
        metric_norm,
    ):
        # Normalize to milliseconds for cross-unit checks (e.g. 1.5s <-> 1500ms)
        target_ms = (
            value
            if ("ms" in metric_norm or "msec" in metric_norm)
            else (value * 60_000.0 if "min" in metric_norm else value * 1000.0)
        )
        for src_match in re.finditer(
            r"(\d+(?:\.\d+)?)\s*(ms|msec|milliseconds?|s|secs?|seconds?|mins?|minutes?)\b",
            source_lower,
        ):
            src_val = float(src_match.group(1))
            src_unit = src_match.group(2)
            src_ms = (
                src_val
                if src_unit.startswith("ms") or "milli" in src_unit
                else (src_val * 60_000.0 if src_unit.startswith("min") else src_val * 1000.0)
            )
            if abs(src_ms - target_ms) < 1e-6:
                return True
        return False

    if metric_norm.endswith("x"):
        base_num = metric_norm[:-1].strip()
        return bool(
            re.search(rf"(?<!\d){re.escape(base_num)}\s*(?:x|times|-?fold)\b", source_lower)
        )

    # Scale magnitude (k/M/B) or comma/unit counts (e.g. 50k RPS <-> 50,000 RPS)
    words = metric_norm.split()
    unit_word = words[-1] if len(words) > 1 and words[-1].isalpha() else None
    if unit_word and unit_word not in source_lower:
        return False

    for src_match in _NUMBER_IN_TEXT_RE.finditer(source_lower):
        src_val = float(src_match.group(1).replace(",", ""))
        src_suffix = (src_match.group(2) or "").lower()
        src_scaled = src_val * _SCALE_FACTORS.get(src_suffix, 1.0)
        if value >= 1000 and abs(src_scaled - value) < 1e-6:
            return True
        if abs(src_scaled - value) < 1e-6 and (num_str in source_lower or words[0] in source_lower):
            return True

    return False


def build_verified_source_corpus(
    profile_data: dict[str, Any],
    raw_text: str | None = None,
    hitl_answers: list[HitlAnswer] | None = None,
) -> str:
    """Assemble candidate-verified text corpus excluding JD text and rejected HITL answers."""
    parts = _flatten_strings(profile_data)
    if raw_text:
        parts.append(raw_text)
    if hitl_answers:
        for ans in hitl_answers:
            if ans.status in {"confirmed", "adjacent"}:
                for field in (ans.value, ans.detail, ans.target_skill, ans.experience_ref):
                    if field and field.strip():
                        parts.append(field.strip())
    return "\n".join(parts)


def collect_no_skills(hitl_answers: list[HitlAnswer] | None) -> list[str]:
    """Return deduplicated skills marked 'no_skill' by the candidate."""
    if not hitl_answers:
        return []
    skills = [
        ans.target_skill.strip()
        for ans in hitl_answers
        if ans.status == "no_skill" and ans.target_skill and ans.target_skill.strip()
    ]
    return list(dict.fromkeys(skills))


def compute_skill_gaps_for_prep(
    source_corpus: str,
    hitl_answers: list[HitlAnswer] | None,
    target_context: ResumeTargetContext | None,
) -> tuple[list[str], list[str]]:
    """Return (skill_gaps_for_prep, unowned_jd_skills)."""
    no_skills = collect_no_skills(hitl_answers)
    confirmed_or_adjacent = {
        ans.target_skill.strip().lower()
        for ans in (hitl_answers or [])
        if ans.status in {"confirmed", "adjacent"} and ans.target_skill and ans.target_skill.strip()
    }

    prep_gaps: list[str] = list(no_skills)
    unowned_jd_skills: list[str] = []

    if target_context and target_context.specific_job:
        jd = target_context.specific_job
        for req_skill in jd.required_skills:
            clean = req_skill.strip()
            if not clean or len(clean) > 45:
                continue
            if clean.lower() not in confirmed_or_adjacent and not _contains_skill(
                source_corpus, clean
            ):
                if not any(g.lower() == clean.lower() for g in prep_gaps):
                    prep_gaps.append(clean)
                if not any(s.lower() == clean.lower() for s in unowned_jd_skills):
                    unowned_jd_skills.append(clean)

        for jd_skill in [*jd.nice_to_have_skills, *jd.extracted_skills, *jd.technologies]:
            clean = jd_skill.strip()
            if not clean or len(clean) > 45:
                continue
            if (
                clean.lower() not in confirmed_or_adjacent
                and not _contains_skill(source_corpus, clean)
                and not any(s.lower() == clean.lower() for s in unowned_jd_skills)
            ):
                unowned_jd_skills.append(clean)

    return prep_gaps, unowned_jd_skills


def analyze_resume_grounding(
    output: ResumeDraftOutput,
    *,
    profile_data: dict[str, Any],
    raw_text: str | None = None,
    hitl_answers: list[HitlAnswer] | None = None,
    target_context: ResumeTargetContext | None = None,
) -> GroundingCheckResult:
    """Deterministically verify metrics, employers, and excluded/unowned skills in a resume draft."""
    source_corpus = build_verified_source_corpus(profile_data, raw_text, hitl_answers)
    no_skills = collect_no_skills(hitl_answers)
    prep_gaps, unowned_jd_skills = compute_skill_gaps_for_prep(
        source_corpus, hitl_answers, target_context
    )

    # 1. Extract and verify numeric metrics from resume prose fields
    prose_segments: list[str] = [output.personal_info.summary]
    prose_segments.extend(exp.description for exp in output.experience)
    prose_segments.extend(proj.description for proj in output.projects)
    prose_segments.extend(sec.content for sec in output.custom_sections)

    extracted_metrics: list[str] = []
    for seg in prose_segments:
        for metric in _extract_metrics_from_text(seg):
            if metric not in extracted_metrics:
                extracted_metrics.append(metric)

    verified_metrics: list[str] = []
    unverified_metrics: list[str] = []
    for metric in extracted_metrics:
        if _is_metric_verified(metric, source_corpus):
            verified_metrics.append(metric)
        else:
            unverified_metrics.append(metric)

    # 2. Check no_skill leaks in prose AND structured skills/atsTags/techStack
    combined_prose = "\n".join(prose_segments)
    leaked_no_skills_prose = [
        skill for skill in no_skills if _contains_skill(combined_prose, skill)
    ]

    structured_skill_tokens: list[str] = []
    for group in output.skills:
        structured_skill_tokens.extend(group.items)
    structured_skill_tokens.extend(output.ats_tags)
    for exp in output.experience:
        structured_skill_tokens.extend(exp.tech_stack)
    for proj in output.projects:
        structured_skill_tokens.extend(proj.tech_stack)

    structured_joined = "\n".join(structured_skill_tokens)
    leaked_no_skills_structured = [
        skill
        for skill in no_skills
        if any(skill.lower() == tok.strip().lower() for tok in structured_skill_tokens)
        or _contains_skill(structured_joined, skill)
    ]
    leaked_jd_skills_structured = [
        skill
        for skill in unowned_jd_skills
        if any(skill.lower() == tok.strip().lower() for tok in structured_skill_tokens)
    ]

    # 3. Verify employers against profile_data + raw_text
    raw_source_companies: list[str] = []
    raw_exps = profile_data.get("experience") or profile_data.get("experiences") or []
    if isinstance(raw_exps, list):
        for entry in raw_exps:
            if isinstance(entry, dict):
                comp = entry.get("company") or entry.get("employer") or entry.get("organization")
                if isinstance(comp, str) and comp.strip():
                    raw_source_companies.append(_normalize_company(comp))

    normalized_corpus = _normalize_company(source_corpus)
    unverified_employers: list[str] = []
    for exp in output.experience:
        comp_name = exp.company.strip()
        if not comp_name or _PII_TOKEN_RE.search(comp_name):
            continue
        norm_comp = _normalize_company(comp_name)
        if not norm_comp:
            continue
        in_list = any(
            norm_comp == src or norm_comp in src or src in norm_comp
            for src in raw_source_companies
            if src
        )
        in_corpus = norm_comp in normalized_corpus
        if not in_list and not in_corpus:
            unverified_employers.append(comp_name)

    return GroundingCheckResult(
        verified_metrics=verified_metrics,
        unverified_metrics=unverified_metrics,
        leaked_no_skills_prose=leaked_no_skills_prose,
        leaked_no_skills_structured=leaked_no_skills_structured,
        leaked_jd_skills_structured=leaked_jd_skills_structured,
        unverified_employers=list(dict.fromkeys(unverified_employers)),
        skill_gaps_for_prep=prep_gaps,
    )


def scrub_forbidden_structured_skills(
    output: ResumeDraftOutput,
    forbidden_skills: list[str],
) -> tuple[ResumeDraftOutput, list[str]]:
    """Deterministically strip forbidden skills from skills, atsTags, and techStack lists."""
    if not forbidden_skills:
        return output, []

    forbidden_lower = {s.strip().lower() for s in forbidden_skills if s.strip()}
    removed: list[str] = []

    def _keep(token: str) -> bool:
        norm = token.strip().lower()
        if norm in forbidden_lower or any(_contains_skill(token, f) for f in forbidden_skills):
            removed.append(token.strip())
            return False
        return True

    new_skills = []
    for group in output.skills:
        kept_items = [item for item in group.items if _keep(item)]
        if kept_items:
            new_skills.append(group.model_copy(update={"items": kept_items}))

    new_ats_tags = [tag for tag in output.ats_tags if _keep(tag)]
    new_experience = [
        exp.model_copy(update={"tech_stack": [t for t in exp.tech_stack if _keep(t)]})
        for exp in output.experience
    ]
    new_projects = [
        proj.model_copy(update={"tech_stack": [t for t in proj.tech_stack if _keep(t)]})
        for proj in output.projects
    ]

    cleaned = output.model_copy(
        update={
            "skills": new_skills,
            "ats_tags": new_ats_tags,
            "experience": new_experience,
            "projects": new_projects,
        }
    )
    return cleaned, list(dict.fromkeys(removed))


def build_grounding_audit(
    check: GroundingCheckResult,
    *,
    initial_claims: list[str] | None = None,
    scrubbed_skills: list[str] | None = None,
) -> GroundingAudit:
    """Assemble final GroundingAudit from post-repair check and initial repair findings."""
    residual_flagged = check.all_flagged_claims()
    residual_set = set(residual_flagged)

    reframed: list[str] = []
    for claim in initial_claims or []:
        if claim not in residual_set:
            reframed.append(f"Reframed/removed: {claim}")
    for skill in scrubbed_skills or []:
        reframed.append(f"Removed unverified skill from structured tags: {skill}")

    return GroundingAudit(
        verified_metrics=check.verified_metrics,
        flagged_claims=residual_flagged,
        skill_gaps_for_prep=check.skill_gaps_for_prep,
        ai_reframed_items=list(dict.fromkeys(reframed)),
    )
