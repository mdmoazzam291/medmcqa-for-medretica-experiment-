"""Phase 1 high-precision cleaning, answer verification, deduplication, and tagging for MedMCQA.

Produces normalized tags and Medretica-compatible `provenance`, `classification`,
and `intelligence` JSON payloads without overwriting NMC CBME canonical topics.
"""
from __future__ import annotations

import hashlib
import html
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

# Strict HTML tag whitelist so medical inequalities like "<2 mm" or "<10%" are NEVER touched
_HTML_TAG_NAMES = (
    "p|br|div|span|b|i|u|strong|em|ul|ol|li|a|img|table|thead|tbody|tr|td|th|"
    "h[1-6]|sup|sub|font|hr|blockquote|pre|code|small|big|center|mark|del|ins"
)
RE_REAL_HTML_TAG = re.compile(rf"</?(?:{_HTML_TAG_NAMES})(?:\s[^>]*)?/?>", re.IGNORECASE)
RE_HTML_IMG_TAG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
RE_HTML_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
RE_HTML_BLOCK_END = re.compile(r"</(?:p|div|li|tr|h[1-6]|blockquote)>", re.IGNORECASE)
RE_HTML_SUP = re.compile(r"<sup[^>]*>(.*?)</sup>", re.IGNORECASE | re.DOTALL)
RE_HTML_SUB = re.compile(r"<sub[^>]*>(.*?)</sub>", re.IGNORECASE | re.DOTALL)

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

# High-precision missing-image detector: requires a deictic visual reference (this/given/below/marked/arrow)
# so text-only imaging questions like "Egg on side appearance is seen in the radiograph of?" are NOT falsely excluded.
RE_MISSING_IMAGE = re.compile(
    r"\b("
    r"(?:shown|depicted|marked|indicated|highlighted|pointed|demonstrated|illustrated)\s+(?:in|by)\s+(?:the\s+)?(?:above\s+|below\s+|given\s+|following\s+|attached\s+|this\s+)?(?:image|figure|fig\.?|picture|photograph|photo|diagram|graph|ecg|ekg|x-?ray|radiograph|ct|mri|ultrasound|usg|slide|smear|histopathology|micrograph|specimen|instrument|arrow)"
    r"|(?:seen)\s+in\s+(?:the\s+)?(?:above|below|given|following|attached|this)\s+(?:image|figure|fig\.?|picture|photograph|photo|diagram|graph|ecg|ekg|x-?ray|radiograph|ct|mri|ultrasound|usg|slide|smear|histopathology|micrograph|specimen)"
    r"|(?:given|above|below|following|attached|this)\s+(?:image|figure|fig\.?|picture|photograph|photo|diagram|graph|radiograph|histopathology|micrograph|smear|x-?ray|ecg|ct\s+scan|mri\s+scan)\s+(?:shows?|depicts?|represents?|illustrates?|is\s+of|demonstrates?)"
    r"|given\s+below\s+is\s+(?:the\s+|a\s+|an\s+)?(?:image|figure|fig\.?|picture|photograph|photo|diagram|diagrammatic|graph|radiograph|x-?ray|ecg|ct|mri|histopathology|micrograph|smear)"
    r"|what\s+is\s+(?:seen|shown)\s+in\s+(?:the\s+)?(?:x-?ray|radiograph|image|figure|photograph|ecg|ct|mri|diagram|picture)(?:\s+of\s+[a-z\s]+)?\s+(?:below|above|given)"
    r"|identify\s+(?:the\s+)?(?:marked|labeled|labelled|arrowed|shown|given|above|below|following)\s+(?:structure|sign|instrument|lesion|finding|condition|image|figure|photograph|x-?ray|ecg|nerve|muscle|artery|vein|organ|cell|parasite|organism|anomaly)"
    r"|(?:black|white|red|blue|yellow)?\s*arrow\s+(?:in\s+the\s+|points?\s+to|indicates?|marks?|shows?)"
    r"|(?:as\s+shown|as\s+seen)\s+(?:below|above|in\s+fig)"
    r"|refer\s+to\s+(?:the\s+)?(?:image|figure|diagram|photograph|x-?ray)"
    r")\b",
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

# Inline answer header patterns (checked only in the opening 140 chars of explanation for high precision)
_OPT_TOKEN = r"(?:[\(\['\"]\s*[A-Da-d]\s*[\)\]'\"]|[A-Da-d](?=[\s.,;:)&]|$))"
RE_INLINE_ANS_HEADER = re.compile(
    r"(?:^|[\n\r.;:\s])(?:ans(?:wer)?\.?\s*(?:is|=|:|-)?\s*(?:option\s*)?)"
    rf"({_OPT_TOKEN}(?:(?:\s*,\s*(?:and\s+|&\s*)?|\s+(?:and|&)\s+|\s*;\s*){_OPT_TOKEN})*)",
    re.IGNORECASE,
)
RE_MULTI_IE_PATTERN = re.compile(
    r"ans(?:wer)?\.?\s*(?:is|=|:|-)?\s*[\(\['\"]?[A-Da-d][\)\]'\"].{1,60};\s*[\(\['\"]?[A-Da-d][\)\]'\"]\s*i\.?e\.?",
    re.IGNORECASE,
)
RE_LETTER = re.compile(r"[A-Da-d]")


def slugify(text: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return cleaned[:max_len] or "unknown"


def normalize_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def normalize_text_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_mcq_dedup_key(stem: str, options: list[dict[str, str]]) -> str:
    """High-precision dedup key combining alphanumeric stem + sorted option texts.

    Prevents false deduplication when distinct questions share a generic stem
    (e.g., 'All of the following are true EXCEPT:') with different options.
    """
    norm_stem = normalize_alnum(stem)
    norm_opts = sorted(normalize_alnum(o["text"]) for o in options)
    joined = norm_stem + "||" + "|".join(norm_opts)
    return sha256_hex(joined)


def clean_html_preserve_math(text: str) -> tuple[str, bool, bool]:
    """Strip real HTML tags & unescape entities while preserving medical inequalities (<2, <10%).

    Returns (cleaned_text, was_html_cleaned, had_img_tag).
    """
    if not text:
        return "", False, False
    had_img = bool(RE_HTML_IMG_TAG.search(text))
    cleaned = text
    has_real_tag = bool(RE_REAL_HTML_TAG.search(cleaned))
    if has_real_tag:
        cleaned = RE_HTML_SUP.sub(r"^\1", cleaned)
        cleaned = RE_HTML_SUB.sub(r"\1", cleaned)
        cleaned = RE_HTML_BR.sub("\n", cleaned)
        cleaned = RE_HTML_BLOCK_END.sub("\n", cleaned)
        cleaned = RE_REAL_HTML_TAG.sub("", cleaned)
    unescaped = html.unescape(cleaned)
    # Normalize non-breaking spaces and excessive blank lines
    unescaped = unescaped.replace("\xa0", " ")
    unescaped = re.sub(r"[ \t]+\n", "\n", unescaped)
    unescaped = re.sub(r"\n{3,}", "\n\n", unescaped).strip()
    was_cleaned = has_real_tag or (unescaped != text.strip())
    return unescaped, was_cleaned, had_img


def verify_inline_answer(explanation: str, answer_option_id: str | None) -> tuple[str, list[str]]:
    """Cross-check opening inline `Ans. X` in explanation against `cop`.

    Returns (status, parsed_letters) where status is one of:
    'unverified', 'inline_verified', 'inline_conflict', 'multi_answer_explanation'.
    """
    if not explanation or not answer_option_id:
        return "unverified", []
    head = explanation[:140]
    if RE_MULTI_IE_PATTERN.search(head):
        letters = sorted(set(x.upper() for x in RE_LETTER.findall(head[:80])))
        return "multi_answer_explanation", letters
    m = RE_INLINE_ANS_HEADER.search(head)
    if not m:
        return "unverified", []
    raw_match = m.group(1)
    end_pos = m.end(1)
    if end_pos < len(head) and head[end_pos].isalpha():
        return "unverified", []
    # Reject English article "A <word>" when unbracketed single 'A' is followed by a lowercase word (except i.e.)
    tail = head[end_pos:].lstrip()
    if raw_match.strip().upper() == "A" and re.match(r"^(?!i\.?e\.?\b)[a-z]{2,}", tail):
        return "unverified", []
    letters = []
    for ch in RE_LETTER.findall(raw_match):
        up = ch.upper()
        if up not in letters:
            letters.append(up)
    if not letters:
        return "unverified", []
    if len(letters) > 1:
        return "multi_answer_explanation", letters
    if letters[0] == answer_option_id:
        return "inline_verified", letters
    return "inline_conflict", letters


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
    dedup_key: str
    canonical_of: str | None
    answer_verification: str
    is_clean: int
    quality_flags: list[str]
    html_cleaned: bool
    tags: list[TagSpec] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    classification: dict[str, Any] = field(default_factory=dict)
    intelligence: dict[str, Any] = field(default_factory=dict)


def tag_question(
    row: dict[str, Any],
    *,
    split: str,
    one_indexed_cop: bool = False,
    canonical_of: str | None = None,
    dataset_version: str = "openlifescienceai/medmcqa@hf",
) -> TaggedQuestion:
    row_id = str(row.get("id") or "").strip()
    raw_stem = str(row.get("question") or "").strip()
    raw_exp = str(row.get("exp") or "").strip()
    subject_raw = str(row.get("subject_name") or "").strip()
    topic_raw = str(row.get("topic_name") or "").strip()

    stem, stem_html_cleaned, stem_had_img = clean_html_preserve_math(raw_stem)
    explanation, exp_html_cleaned, _ = clean_html_preserve_math(raw_exp)

    raw_choice = str(row.get("choice_type") or "single").strip().lower()
    choice_type = "multi" if "multi" in raw_choice else "single"

    options: list[dict[str, str]] = []
    opt_html_cleaned = False
    for opt_id, key in zip(OPTION_IDS, ("opa", "opb", "opc", "opd")):
        cleaned_opt, was_c, _ = clean_html_preserve_math(str(row.get(key) or "").strip())
        opt_html_cleaned = opt_html_cleaned or was_c
        options.append({"id": opt_id, "text": cleaned_opt})
    all_options_text = " ".join(o["text"] for o in options)
    html_cleaned = stem_html_cleaned or exp_html_cleaned or opt_html_cleaned

    answer_option_id = resolve_answer_option_id(row.get("cop"), one_indexed=one_indexed_cop)
    subject_norm, is_excluded_subject = normalize_subject(subject_raw)

    words = stem.split()
    stem_word_count = len(words)
    stem_sha = sha256_hex(normalize_text_for_hash(stem))
    dedup_key = compute_mcq_dedup_key(stem, options)

    answer_verification, parsed_inline_letters = verify_inline_answer(explanation, answer_option_id)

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
    elif stem_word_count < 3:
        stem_style = "ultra_short_stem"
        add_tag("format", "ultra_short_stem", "Ultra-Short Stem (<3 words)")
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

    # 4. Trust & inline answer verification tags
    if answer_verification == "inline_verified":
        add_tag("trust", "inline_key_verified", "Inline Explanation Key Matches Answer")
    elif answer_verification == "inline_conflict":
        quality_flags.append("answer_key_conflict")
        add_tag("quality", "answer_key_conflict", "Inline Explanation Answer Contradicts Key")
    elif answer_verification == "multi_answer_explanation":
        quality_flags.append("multi_answer_in_explanation")
        add_tag("quality", "multi_answer_in_explanation", "Explanation Lists Multiple Correct Options")

    # 5. Quality & hygiene flags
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

    if stem_had_img or RE_MISSING_IMAGE.search(stem):
        quality_flags.append("possible_missing_image")
        add_tag("quality", "possible_missing_image", "References Missing Image")

    if html_cleaned:
        add_tag("quality", "html_cleaned", "HTML/Entities Cleaned")

    if canonical_of is not None:
        quality_flags.append("duplicate_mcq")
        add_tag("quality", "duplicate_mcq", "Near-Duplicate MCQ (Stem + Options)")

    # Blocking flags prevent automatic inclusion in clean Medretica drafts
    blocking_flags = {
        "excluded_subject",
        "missing_or_invalid_answer",
        "blank_option",
        "possible_missing_image",
        "duplicate_mcq",
        "answer_key_conflict",
        "multi_answer_in_explanation",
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
        "answerVerification": answer_verification,
        "inlineParsedAnswers": parsed_inline_letters,
        "htmlCleaned": html_cleaned,
        "dedupKey": dedup_key,
        "canonicalOf": canonical_of,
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
        dedup_key=dedup_key,
        canonical_of=canonical_of,
        answer_verification=answer_verification,
        is_clean=is_clean,
        quality_flags=quality_flags,
        html_cleaned=html_cleaned,
        tags=tags,
        provenance=provenance,
        classification=classification,
        intelligence=intelligence,
    )
