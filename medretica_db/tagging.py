"""Deterministic Tier-1 cleaning, subject normalization, and tagging for MedMCQA.

Produces normalized tags and Medretica-compatible `provenance`, `classification`,
and `intelligence` JSON payloads without overwriting NMC CBME canonical topics.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

# Canonical 19 MBBS subjects aligned with NEET PG / NMC CBME 2024
SUBJECT_ALIASES: dict[str, str] = {
    "anatomy": "Anatomy",
    "physiology": "Physiology",
    "biochemistry": "Biochemistry",
    "pathology": "Pathology",
    "pharmacology": "Pharmacology",
    "microbiology": "Microbiology",
    "forensic medicine": "Forensic Medicine",
    "forensic medicine (fm)": "Forensic Medicine",
    "fm": "Forensic Medicine",
    "social & preventive medicine": "Community Medicine",
    "preventive & social medicine (psm)": "Community Medicine",
    "preventive & social medicine": "Community Medicine",
    "psm": "Community Medicine",
    "community medicine": "Community Medicine",
    "ent": "ENT",
    "ophthalmology": "Ophthalmology",
    "medicine": "Medicine",
    "general medicine": "Medicine",
    "surgery": "Surgery",
    "general surgery": "Surgery",
    "gynaecology & obstetrics": "OBG",
    "obstetrics and gynecology (o&g)": "OBG",
    "obstetrics & gynaecology": "OBG",
    "o&g": "OBG",
    "obg": "OBG",
    "pediatrics": "Pediatrics",
    "paediatrics": "Pediatrics",
    "orthopaedics": "Orthopedics",
    "orthopedics": "Orthopedics",
    "skin": "Dermatology",
    "dermatology": "Dermatology",
    "psychiatry": "Psychiatry",
    "anaesthesia": "Anesthesia",
    "anesthesia": "Anesthesia",
    "radiology": "Radiology",
}

EXCLUDED_SUBJECTS = {"dental", "unknown", ""}

OPTION_IDS = ("A", "B", "C", "D")

RE_NEGATION = re.compile(
    r"\b(except|not\s+true|not\s+seen|not\s+a|not\s+found|not\s+associated|"
    r"false\s+regarding|false\s+about|incorrect|least\s+likely|all\s+are\s+true\s+except|"
    r"which\s+of\s+the\s+following\s+is\s+not)\b",
    re.IGNORECASE,
)

RE_ALL_OR_NONE = re.compile(
    r"\b(all\s+of\s+the\s+above|none\s+of\s+the\s+above|both\s+[ab]\s+and\s+[bc]|all\s+are\s+correct)\b",
    re.IGNORECASE,
)

RE_MISSING_IMAGE = re.compile(
    r"\b(shown\s+in\s+(the\s+)?(image|figure|picture|photograph|diagram|graph|ecg|x-?ray|ct|mri|slide)|"
    r"given\s+(image|figure|picture|photograph|diagram|ecg|x-?ray|ct|mri|histopathology)|"
    r"identify\s+the\s+(marked|labeled|labelled|arrowed|shown)|"
    r"as\s+shown\s+below|see\s+image|refer\s+to\s+(the\s+)?(image|figure))\b",
    re.IGNORECASE,
)

RE_CLINICAL_VIGNETTE = re.compile(
    r"\b(\d+\s*[- ]?(year|yr|month|mo|week|wk|day)s?[- ]?old|"
    r"presents?\s+with|presented\s+with|complaining\s+of|chief\s+complaint|"
    r"on\s+examination|vital\s+signs|bp\s*[:=]?\s*\d{2,3}/\d{2,3})\b",
    re.IGNORECASE,
)

RE_HIGH_YIELD_SUPERLATIVE = re.compile(
    r"\b(most\s+common|drug\s+of\s+choice|treatment\s+of\s+choice|"
    r"investigation\s+of\s+choice|gold\s+standard|first[- ]line|best\s+initial)\b",
    re.IGNORECASE,
)

RE_NUMERIC_CUTOFF = re.compile(
    r"\b\d+(?:\.\d+)?\s*(mg|mcg|ug|g|kg|ml|dl|l|mmhg|mmol|meq|iu|%|cm|mm|hours?|hrs?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)


def slugify(text: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return cleaned[:max_len] or "unknown"


def normalize_text_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_subject(raw_subject: str | None) -> tuple[str, bool]:
    """Return (normalized_subject, is_excluded)."""
    raw = (raw_subject or "").strip()
    key = raw.lower()
    if key in EXCLUDED_SUBJECTS:
        return (raw or "Unknown"), True
    if key in SUBJECT_ALIASES:
        return SUBJECT_ALIASES[key], False
    return raw, False


def resolve_answer_option_id(cop: Any, one_indexed: bool = False) -> str | None:
    """Convert MedMCQA `cop` (0-3 for HF Parquet or 1-4 for legacy CSV) to 'A'..'D'."""
    if cop is None or cop == "" or (isinstance(cop, float) and cop != cop):
        return None
    try:
        idx = int(cop)
    except (ValueError, TypeError):
        return None
    if one_indexed:
        idx -= 1
    if 0 <= idx < 4:
        return OPTION_IDS[idx]
    return None


@dataclass
class TagSpec:
    namespace: str
    slug: str
    label: str
    confidence: float = 1.0
    tag_source: str = "rule"


@dataclass
class TaggedQuestion:
    question_id: str
    question_version_id: str
    source_split: str
    source_row_id: str
    stem: str
    options: list[dict[str, str]]
    answer_option_id: str | None
    choice_type: str
    explanation: str
    subject_raw: str
    subject_normalized: str
    topic_raw: str
    stem_word_count: int
    stem_sha256: str
    is_clean: int
    quality_flags: list[str]
    tags: list[TagSpec] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    classification: dict[str, Any] = field(default_factory=dict)
    intelligence: dict[str, Any] = field(default_factory=dict)


def tag_question(
    row: dict[str, Any],
    *,
    split: str,
    one_indexed_cop: bool = False,
    is_duplicate_stem: bool = False,
    dataset_version: str = "openlifescienceai/medmcqa@hf",
) -> TaggedQuestion:
    row_id = str(row.get("id") or "").strip()
    stem = str(row.get("question") or "").strip()
    explanation = str(row.get("exp") or "").strip()
    subject_raw = str(row.get("subject_name") or "").strip()
    topic_raw = str(row.get("topic_name") or "").strip()

    raw_choice = str(row.get("choice_type") or "single").strip().lower()
    choice_type = "multi" if "multi" in raw_choice else "single"

    options = [
        {"id": "A", "text": str(row.get("opa") or "").strip()},
        {"id": "B", "text": str(row.get("opb") or "").strip()},
        {"id": "C", "text": str(row.get("opc") or "").strip()},
        {"id": "D", "text": str(row.get("opd") or "").strip()},
    ]
    all_options_text = " ".join(o["text"] for o in options)

    answer_option_id = resolve_answer_option_id(row.get("cop"), one_indexed=one_indexed_cop)
    subject_norm, is_excluded_subject = normalize_subject(subject_raw)

    words = stem.split()
    stem_word_count = len(words)
    stem_sha = sha256_hex(normalize_text_for_hash(stem))

    tags: list[TagSpec] = []
    quality_flags: list[str] = []

    def add_tag(ns: str, key: str, label: str, source: str = "rule") -> None:
        tags.append(TagSpec(namespace=ns, slug=f"{ns}:{slugify(key)}", label=label, tag_source=source))

    # 1. Subject & source metadata tags
    add_tag("subject", subject_norm, subject_norm, source="source")
    split_tag_label = {
        "validation": "NEET PG (Validation)",
        "train": "Mock / Test Series (Train)",
        "test": "AIIMS PG (Test)",
    }.get(split, split)
    add_tag("source_split", split, split_tag_label, source="source")

    if topic_raw:
        add_tag("source_topic", topic_raw, topic_raw, source="source")

    # 2. Format tags
    add_tag("format", f"{choice_type}_choice", f"{choice_type.title()} Choice")
    if RE_CLINICAL_VIGNETTE.search(stem) or stem_word_count >= 35:
        stem_style = "clinical_vignette"
        add_tag("format", "clinical_vignette", "Clinical Vignette")
    elif stem_word_count <= 15:
        stem_style = "one_liner"
        add_tag("format", "one_liner", "One-Liner")
    else:
        stem_style = "medium_stem"
        add_tag("format", "medium_stem", "Medium Stem")

    # 3. Exam & mistake-intelligence trap tags
    traps: list[str] = []
    if RE_NEGATION.search(stem):
        traps.append("negation")
        add_tag("trap", "negation", "Negation / EXCEPT Trap")
    if RE_ALL_OR_NONE.search(all_options_text):
        traps.append("all_or_none")
        add_tag("trap", "all_or_none", "All/None of the Above")
    if RE_HIGH_YIELD_SUPERLATIVE.search(stem):
        traps.append("superlative")
        add_tag("trap", "superlative", "Most Common / DOC / Gold Standard")
    if RE_NUMERIC_CUTOFF.search(stem) or RE_NUMERIC_CUTOFF.search(all_options_text):
        traps.append("numeric_cutoff")
        add_tag("trap", "numeric_cutoff", "Numeric Cutoff / Dosage / Value")

    # 4. Quality & hygiene flags
    if is_excluded_subject:
        quality_flags.append("excluded_subject")
        add_tag("quality", "excluded_subject", "Excluded Subject (Non-MBBS/Unknown)")

    if answer_option_id is None:
        quality_flags.append("missing_or_invalid_answer")
        add_tag("quality", "missing_or_invalid_answer", "Missing or Invalid Answer Key")

    if any(not o["text"] for o in options):
        quality_flags.append("blank_option")
        add_tag("quality", "blank_option", "Contains Blank Option")

    if not explanation:
        quality_flags.append("missing_explanation")
        add_tag("quality", "missing_explanation", "Missing Explanation")
    elif len(explanation) < 40:
        quality_flags.append("short_explanation")
        add_tag("quality", "short_explanation", "Short Explanation (<40 chars)")
    else:
        add_tag("quality", "has_explanation", "Has Explanation")

    if RE_MISSING_IMAGE.search(stem):
        quality_flags.append("possible_missing_image")
        add_tag("quality", "possible_missing_image", "References Missing Image")

    if is_duplicate_stem:
        quality_flags.append("duplicate_stem")
        add_tag("quality", "duplicate_stem", "Duplicate Stem")

    # Blocking flags prevent automatic inclusion in clean Medretica drafts
    blocking_flags = {
        "excluded_subject",
        "missing_or_invalid_answer",
        "blank_option",
        "possible_missing_image",
        "duplicate_stem",
    }
    is_clean = 0 if any(f in blocking_flags for f in quality_flags) else 1

    question_id = f"medmcqa-{row_id}"
    provenance_kind = "recalled_pyq" if split in ("validation", "test") else "licensed_pyq"
    provenance = {
        "kind": provenance_kind,
        "dataset": "medmcqa",
        "datasetVersion": dataset_version,
        "split": split,
        "sourceRowId": row_id,
        "license": "MIT",
    }

    classification = {
        "subject": subject_norm,
        "sourceSubjectRaw": subject_raw,
        "sourceTopicRaw": topic_raw,
        "choiceType": choice_type,
        "stemStyle": stem_style,
        "tags": [t.slug for t in tags],
    }

    intelligence = {
        "stemWordCount": stem_word_count,
        "hasExplanation": bool(explanation),
        "explanationLength": len(explanation),
        "traps": traps,
        "qualityFlags": quality_flags,
        "isClean": bool(is_clean),
        "cbmeMappingStatus": "pending",
    }

    return TaggedQuestion(
        question_id=question_id,
        question_version_id=f"{question_id}@1",
        source_split=split,
        source_row_id=row_id,
        stem=stem,
        options=options,
        answer_option_id=answer_option_id,
        choice_type=choice_type,
        explanation=explanation,
        subject_raw=subject_raw,
        subject_normalized=subject_norm,
        topic_raw=topic_raw,
        stem_word_count=stem_word_count,
        stem_sha256=stem_sha,
        is_clean=is_clean,
        quality_flags=quality_flags,
        tags=tags,
        provenance=provenance,
        classification=classification,
        intelligence=intelligence,
    )
