"""Shared helpers for profile sanitization, PII anonymization, and HITL profile enrichment."""

import copy
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, cast

from app.core.pii_anonymizer import PIIVault
from app.models.resume import ResumeSchema
from app.models.resume_generator import HitlAnswer


def sanitize_timestamps(obj: Any) -> Any:
    """Recursively convert datetime, date, or Firestore timestamp objects to ISO strings."""
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "isoformat") and callable(obj.isoformat):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: sanitize_timestamps(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_timestamps(v) for v in obj]
    return obj


@dataclass(slots=True)
class AnonymizedProfileContext:
    """Anonymized profile artifacts and metadata needed for LLM calls and PII restoration."""

    vault: PIIVault
    anonymized_profile_data: dict[str, Any]
    anonymized_raw_text: str | None
    name_hint: str | None
    email_clean: str
    phone_clean: str


def anonymize_profile_context(
    profile_data: dict[str, Any],
    fallback_email: str = "",
) -> AnonymizedProfileContext:
    """Extract contact hints and anonymize profile data + raw/narrative text with PIIVault."""
    safe_profile: dict[str, Any] = copy.deepcopy(profile_data)
    basic_info = safe_profile.get("basicInfo")
    basic_dict = basic_info if isinstance(basic_info, dict) else {}

    name_val = safe_profile.get("full_name") or safe_profile.get("name") or basic_dict.get("name")
    name_hint = str(name_val).strip() if isinstance(name_val, str) and name_val.strip() else None

    email_val = safe_profile.get("email") or basic_dict.get("email") or fallback_email
    email_clean = str(email_val).strip() if isinstance(email_val, str) and email_val.strip() else ""

    phone_val = safe_profile.get("phone") or basic_dict.get("phone")
    phone_clean = str(phone_val).strip() if isinstance(phone_val, str) and phone_val.strip() else ""

    vault = PIIVault()
    raw_text_val = safe_profile.pop("raw_text", None)
    narrative_val = safe_profile.pop("narrative_context", None)
    if raw_text_val and narrative_val:
        if str(narrative_val).strip() and str(narrative_val).strip() not in str(raw_text_val):
            raw_text = f"{raw_text_val}\n\n## Additional Context & Highlights\n{narrative_val}"
        else:
            raw_text = str(raw_text_val)
    elif raw_text_val:
        raw_text = str(raw_text_val)
    elif narrative_val:
        raw_text = str(narrative_val)
    else:
        raw_text = ""

    anonymized_raw_text = (
        vault.anonymize_text(raw_text, candidate_name=name_hint) if raw_text else None
    )

    profile_json = json.dumps(safe_profile, ensure_ascii=False, default=str)
    anonymized_profile_json = vault.anonymize_text(profile_json, candidate_name=name_hint)
    anonymized_profile_data: dict[str, Any] = json.loads(anonymized_profile_json)

    # Ensure contact placeholders exist in vault even if not masked in JSON
    if email_clean and not any(v.lower() == email_clean.lower() for v in vault.vault_map.values()):
        vault.register("EMAIL", email_clean)
    if phone_clean and not any(v.lower() == phone_clean.lower() for v in vault.vault_map.values()):
        vault.register("PHONE", phone_clean)
    if name_hint and not any(v.lower() == name_hint.lower() for v in vault.vault_map.values()):
        vault.register("NAME", name_hint)

    return AnonymizedProfileContext(
        vault=vault,
        anonymized_profile_data=anonymized_profile_data,
        anonymized_raw_text=anonymized_raw_text,
        name_hint=name_hint,
        email_clean=email_clean,
        phone_clean=phone_clean,
    )


def anonymize_hitl_answers(
    answers: list[HitlAnswer],
    vault: PIIVault,
    name_hint: str | None,
) -> list[HitlAnswer]:
    """Scrub any accidental PII inside free-text HITL answer fields before LLM invocation."""
    sanitized: list[HitlAnswer] = []
    for ans in answers:
        sanitized.append(
            ans.model_copy(
                update={
                    "experience_ref": (
                        vault.anonymize_text(ans.experience_ref, candidate_name=name_hint)
                        if ans.experience_ref
                        else None
                    ),
                    "value": (
                        vault.anonymize_text(ans.value, candidate_name=name_hint)
                        if ans.value
                        else None
                    ),
                    "detail": (
                        vault.anonymize_text(ans.detail, candidate_name=name_hint)
                        if ans.detail
                        else None
                    ),
                }
            )
        )
    return sanitized


def _format_confirmed_highlight(answer: HitlAnswer) -> str:
    """Build a concise factual highlight line from a confirmed HITL answer."""
    value = (answer.value or "").strip()
    detail = (answer.detail or "").strip()
    target_skill = (answer.target_skill or "").strip()

    if value and detail:
        text = detail if value.lower() in detail.lower() else f"{value} — {detail}"
    else:
        text = value or detail

    if answer.kind == "skill_gap" and target_skill:
        if not text:
            return f"Verified production experience with {target_skill}"
        if target_skill.lower() not in text.lower():
            return f"{target_skill}: {text}"
    return text


def _match_experience_index(experience_list: list[object], ref: str | None) -> int | None:
    """Locate the best matching experience entry index for a HITL experience_ref."""
    if not ref or not ref.strip():
        return None
    ref_norm = ref.strip().lower()
    for idx, entry in enumerate(experience_list):
        if not isinstance(entry, dict):
            continue
        entry_dict = cast("dict[str, object]", entry)
        company = str(entry_dict.get("company") or "").strip().lower()
        title = str(entry_dict.get("title") or entry_dict.get("role") or "").strip().lower()
        if company and company in ref_norm and (not title or title in ref_norm):
            return idx
    for idx, entry in enumerate(experience_list):
        if not isinstance(entry, dict):
            continue
        entry_dict = cast("dict[str, object]", entry)
        company = str(entry_dict.get("company") or "").strip().lower()
        title = str(entry_dict.get("title") or entry_dict.get("role") or "").strip().lower()
        if (company and (company in ref_norm or ref_norm in company)) or (
            title and title in ref_norm
        ):
            return idx
    return None


def merge_confirmed_hitl_answers_into_profile(
    profile_data: dict[str, Any],
    hitl_answers: list[HitlAnswer],
) -> tuple[dict[str, Any], bool]:
    """Merge confirmed HITL skills and verified highlights into a profile dict.

    Returns (updated_profile, changed). Refreshes raw_text via ResumeSchema when valid.
    """
    confirmed = [ans for ans in hitl_answers if ans.status == "confirmed"]
    if not confirmed:
        return profile_data, False

    updated: dict[str, Any] = copy.deepcopy(profile_data)
    changed = False

    # 1. Merge confirmed skills into profile.skills
    raw_skills = updated.get("skills")
    skills_list: list[str] = (
        [str(s).strip() for s in cast("list[object]", raw_skills) if s and str(s).strip()]
        if isinstance(raw_skills, list)
        else []
    )
    existing_skill_keys = {s.lower() for s in skills_list}

    for ans in confirmed:
        skill = (ans.target_skill or "").strip()
        if ans.kind == "skill_gap" and skill and skill.lower() not in existing_skill_keys:
            skills_list.append(skill)
            existing_skill_keys.add(skill.lower())
            changed = True

    if changed:
        updated["skills"] = skills_list

    # 2. Merge confirmed metric / ownership / skill context highlights
    raw_experiences = updated.get("experience")
    exp_list: list[object] = (
        list(cast("list[object]", raw_experiences)) if isinstance(raw_experiences, list) else []
    )
    narrative_additions: list[str] = []

    for ans in confirmed:
        highlight = _format_confirmed_highlight(ans)
        if not highlight:
            continue

        matched_idx = _match_experience_index(exp_list, ans.experience_ref)
        if matched_idx is not None and isinstance(exp_list[matched_idx], dict):
            entry = dict(cast("dict[str, object]", exp_list[matched_idx]))
            raw_highlights = entry.get("highlights")
            highlights: list[str] = (
                [
                    str(h).strip()
                    for h in cast("list[object]", raw_highlights)
                    if h and str(h).strip()
                ]
                if isinstance(raw_highlights, list)
                else []
            )
            if not any(highlight.lower() == h.lower() for h in highlights):
                highlights.append(highlight)
                entry["highlights"] = highlights
                exp_list[matched_idx] = entry
                updated["experience"] = exp_list
                changed = True
        else:
            ref_prefix = f"[{ans.experience_ref.strip()}] " if ans.experience_ref else ""
            narrative_line = f"- {ref_prefix}{highlight}"
            existing_narrative = str(updated.get("narrative_context") or "")
            if highlight.lower() not in existing_narrative.lower():
                narrative_additions.append(narrative_line)

    if narrative_additions:
        existing_narrative = str(updated.get("narrative_context") or "").strip()
        addition_block = "\n".join(narrative_additions)
        updated["narrative_context"] = (
            f"{existing_narrative}\n{addition_block}".strip()
            if existing_narrative
            else f"### Verified Highlights\n{addition_block}"
        )
        changed = True

    if not changed:
        return profile_data, False

    updated["updatedAt"] = datetime.now(UTC).isoformat()

    # 3. Refresh raw_text via ResumeSchema when schema validates, with safe fallback
    try:
        recomputed = ResumeSchema.model_validate(updated).refresh_raw_text()
        if recomputed.raw_text:
            updated["raw_text"] = recomputed.raw_text
    except Exception:
        existing_raw = str(updated.get("raw_text") or "").strip()
        fallback_parts = [existing_raw] if existing_raw else []
        if narrative_additions:
            fallback_parts.extend(narrative_additions)
        if skills_list:
            fallback_parts.append(f"Skills: {', '.join(skills_list)}")
        if fallback_parts:
            updated["raw_text"] = "\n".join(fallback_parts)

    return updated, True
