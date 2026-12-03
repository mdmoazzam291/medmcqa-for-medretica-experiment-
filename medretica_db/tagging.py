"""Phase 2 MedMCQA cleaner, answer verifier, quality tiering, textbook/exam & organ-system tagger.

Produces normalized tags (`subject:*`, `source_split:*`, `source_topic:*`, `format:*`, `trap:*`,
`trust:*`, `quality:*`, `tier:*`, `ref:*`, `exam:*`, `system:*`) and Medretica-compatible JSON.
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

TEXTBOOK_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("harrison", "Harrison's Medicine", re.compile(r"\bharrison(?:'s)?\b", re.I)),
    ("robbins", "Robbins Pathology", re.compile(r"\brobbins\b", re.I)),
    ("park", "Park's PSM", re.compile(r"\b(?:k\.?\s*)?park(?:'s)?\s*(?:textbook|psm|preventive|\d+(?:st|nd|rd|th)?\s*ed|/\s*\d+|p\.?\s*\d+|:|\b)", re.I)),
    ("bailey", "Bailey & Love Surgery", re.compile(r"\bbailey\s*(?:&|and)?\s*love|\bbailey(?:'s)?\s*\d", re.I)),
    ("sabiston", "Sabiston Surgery", re.compile(r"\bsabiston\b", re.I)),
    ("ganong", "Ganong Physiology", re.compile(r"\bganong\b", re.I)),
    ("guyton", "Guyton & Hall Physiology", re.compile(r"\bguyton\b", re.I)),
    ("harper", "Harper Biochemistry", re.compile(r"\bharper(?:'s)?\b", re.I)),
    ("katzung", "Katzung Pharmacology", re.compile(r"\bkatzung\b", re.I)),
    ("kd_tripathi", "KD Tripathi Pharmacology", re.compile(r"\b(?:k\.?\s*d\.?\s*)?tripathi\b", re.I)),
    ("goodman_gilman", "Goodman & Gilman", re.compile(r"\bgoodman\s*(?:&|and)\s*gilman\b", re.I)),
    ("ananthanarayan", "Ananthanarayan Microbiology", re.compile(r"\bananthanarayan\b", re.I)),
    ("ghai", "OP Ghai Pediatrics", re.compile(r"\b(?:o\.?\s*p\.?\s*)?ghai\b", re.I)),
    ("nelson", "Nelson Pediatrics", re.compile(r"\bnelson(?:'s)?\s*(?:textbook|pediatrics|\d|p\.?|:|\b)", re.I)),
    ("dutta", "DC Dutta OBG", re.compile(r"\b(?:d\.?\s*c\.?\s*)?dutta\b", re.I)),
    ("williams", "Williams Obstetrics/Gynecology", re.compile(r"\bwilliams\s*(?:obstetrics|gynecology|gynaecology|\d)", re.I)),
    ("dhingra", "PL Dhingra ENT", re.compile(r"\bdhingra\b", re.I)),
    ("parsons", "Parsons Ophthalmology", re.compile(r"\bparsons(?:'s)?\b", re.I)),
    ("khurana", "AK Khurana Ophthalmology", re.compile(r"\bkhurana\b", re.I)),
    ("bd_chaurasia", "BD Chaurasia Anatomy", re.compile(r"\bb\.?\s*d\.?\s*chaurasia\b|\bchaurasia\b", re.I)),
    ("grays", "Gray's Anatomy", re.compile(r"\bgray(?:'s)?\s*anatomy\b", re.I)),
    ("reddy", "Narayan Reddy Forensic", re.compile(r"\b(?:narayan\s*)?reddy(?:'s)?\b", re.I)),
    ("apley", "Apley's Orthopedics", re.compile(r"\bapley(?:'s)?\b", re.I)),
    ("maheshwari", "Maheshwari Orthopedics", re.compile(r"\bmaheshwari\b", re.I)),
    ("neena_khanna", "Neena Khanna Dermatology", re.compile(r"\bneena\s*khanna\b", re.I)),
    ("kaplan_sadock", "Kaplan & Sadock Psychiatry", re.compile(r"\bkaplan\s*(?:&|and)\s*sadock\b", re.I)),
    ("miller", "Miller's Anesthesia", re.compile(r"\bmiller(?:'s)?\s*(?:anesthesia|anaesthesia|\d)", re.I)),
]

EXAM_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("aiims", "AIIMS PG", re.compile(r"\bAIIMS\b", re.I)),
    ("neet_pg", "NEET PG", re.compile(r"\bNEET[\s-]*PG\b|\bNEET\s*20\d{2}\b", re.I)),
    ("inicet", "INI-CET", re.compile(r"\bINI[\s-]*CET\b", re.I)),
    ("pgi", "PGI Chandigarh", re.compile(r"\bPGI\b", re.I)),
    ("jipmer", "JIPMER", re.compile(r"\bJIPMER\b", re.I)),
    ("fmge", "FMGE", re.compile(r"\bFMGE\b", re.I)),
    ("dnb", "DNB", re.compile(r"\bDNB\b", re.I)),
    ("usmle", "USMLE", re.compile(r"\bUSMLE\b", re.I)),
]

SYSTEM_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "cardiovascular",
        "Cardiovascular",
        re.compile(
            r"\b(myocard\w*|pericard\w*|endocard\w*|coronary|arrhythmi\w*|bradycardi\w*|tachycardi\w*|"
            r"atrial\s+fibrillation|ventricular|aort\w*|mitral|tricuspid|hypertension|heart\s+failure|"
            r"angina|infarction|ecg|ekg|murmur|cardiomyopath\w*|rheumatic\s+heart|fallot|coarctation|"
            r"vasculitis|aneurysm|atherosclero\w*|statin|beta[- ]blocker|ace\s+inhibitor|digoxin)\b",
            re.I,
        ),
    ),
    (
        "respiratory",
        "Respiratory",
        re.compile(
            r"\b(pulmonary|pneumoni\w*|asthma|copd|bronch\w*|pleur\w*|pneumothorax|emphysema|"
            r"tuberculosis|alveol\w*|trachea\w*|dyspnea|dyspnoea|hemoptysis|haemoptysis|spirometry|"
            r"ards|sarcoidosis|silicosis|asbestosis|mesothelioma|surfactant|lung\s+cancer)\b",
            re.I,
        ),
    ),
    (
        "cns_neuro",
        "CNS & Neurology",
        re.compile(
            r"\b(cerebr\w*|cerebell\w*|brainstem|medulla|pons|midbrain|spinal\s+cord|mening\w*|"
            r"seizure|epilep\w*|stroke|hemipleg\w*|parkinson\w*|alzheimer\w*|dementia|myasthenia|"
            r"guillain|multiple\s+sclerosis|cranial\s+nerve|trigeminal|facial\s+nerve|vagus|"
            r"neuropath\w*|hydrocephalus|glioma|schizophrenia|depression|bipolar|antipsychotic|ssri)\b",
            re.I,
        ),
    ),
    (
        "gastrointestinal",
        "GI & Hepatobiliary",
        re.compile(
            r"\b(esophag\w*|oesophag\w*|gastric|stomach|peptic\s+ulcer|duoden\w*|jejun\w*|ileum|colon\w*|"
            r"rectal|rectum|appendi\w*|hepat\w*|cirrhosis|jaundice|bilirubin|gallbladder|cholecyst\w*|"
            r"biliary|pancrea\w*|celiac|coeliac|crohn|ulcerative\s+colitis|hernia|peritonitis|ascites|portal\s+hypertension)\b",
            re.I,
        ),
    ),
    (
        "renal_urology",
        "Renal & Urology",
        re.compile(
            r"\b(renal|kidney|nephro\w*|glomerul\w*|tubul\w*|ureter\w*|bladder|urethr\w*|prostat\w*|"
            r"hematuria|haematuria|proteinuria|dialysis|azotemia|uremia|diuretic|furosemide|thiazide|"
            r"urolithiasis|hydronephrosis|polycystic\s+kidney|acidosis|alkalosis)\b",
            re.I,
        ),
    ),
    (
        "endocrine_metabolic",
        "Endocrine & Metabolic",
        re.compile(
            r"\b(thyroid\w*|parathyroid|pituitary|adrenal|cushing|addison|pheochromocytoma|diabetes\s+mellitus|"
            r"insulin|glucagon|ketoacidosis|acromegaly|prolactinoma|cortisol|aldosterone|hypercalcemia|"
            r"hypocalcemia|vitamin\s+[a-ek]|scurvy|rickets|pellagra|beriberi|glycolysis|krebs|urea\s+cycle)\b",
            re.I,
        ),
    ),
    (
        "hematology_oncology",
        "Hematology & Oncology",
        re.compile(
            r"\b(anemia|anaemia|thalassemia|sickle\s+cell|leukemia|leukaemia|lymphoma|hodgkin|myeloma|"
            r"platelet|thrombocytopen\w*|coagul\w*|hemophilia|haemophilia|warfarin|heparin|fibrinolys\w*|"
            r"bone\s+marrow|erythropoie\w*|leukocytosis|neutropenia|pancytopenia|carcinoma|sarcoma|metastas\w*|oncogene)\b",
            re.I,
        ),
    ),
    (
        "infectious_disease",
        "Infectious Disease",
        re.compile(
            r"\b(staphylococc\w*|streptococc\w*|pseudomonas|escherichia|salmonella|shigella|vibrio|cholera|"
            r"mycobacteri\w*|clostridium|treponema|syphilis|malaria|plasmodium|leishmania|dengue|"
            r"hiv|aids|hepatitis\s+[a-e]|herpes|rabies|influenza|candida|aspergillus|antibiotic|penicillin|cephalosporin|vaccine|immunization)\b",
            re.I,
        ),
    ),
    (
        "musculoskeletal",
        "Musculoskeletal",
        re.compile(
            r"\b(fracture|dislocation|femur|tibia|fibula|humerus|radius|ulna|clavicle|scapula|pelvis|"
            r"vertebra\w*|osteoarthritis|rheumatoid|osteomyelitis|osteoporosis|gout|sarcoma|brachial\s+plexus|"
            r"sciatic|carpal\s+tunnel|meniscus|cruciate|rotator\s+cuff|myopathy|dystrophy)\b",
            re.I,
        ),
    ),
    (
        "reproductive_obg",
        "Reproductive & OBG",
        re.compile(
            r"\b(pregnan\w*|placenta\w*|fetal|foetal|uterus|uterine|cervix|cervical|ovar\w*|fallopian|"
            r"ectopic|preeclampsia|eclampsia|labor|labour|postpartum|amenorrhea|menstrua\w*|endometriosis|"
            r"pcos|contracepti\w*|testis|testicular|spermatogenesis|prostate|breast\s+cancer|lactation)\b",
            re.I,
        ),
    ),
    (
        "dermatology_integument",
        "Dermatology & Integument",
        re.compile(
            r"\b(psoriasis|lichen\s+planus|pemphigus|bullous|eczema|dermatitis|urticaria|vitiligo|"
            r"melanoma|basal\s+cell|squamous\s+cell|scabies|tinea|leprosy|alopecia|acne|erythema\s+nodosum|stevens[- ]johnson)\b",
            re.I,
        ),
    ),
    (
        "eye_ent_head_neck",
        "Eye, ENT & Head/Neck",
        re.compile(
            r"\b(retina\w*|cornea\w*|glaucoma|cataract|uveitis|conjunctiv\w*|optic\s+nerve|strabismus|"
            r"tympanic|otitis|cochlea\w*|vestibul\w*|larynx|laryngeal|pharynx|tonsil\w*|sinusitis|"
            r"epistaxis|cholesteatoma|otosclerosis|meniere|vocal\s+cord|parotid|salivary)\b",
            re.I,
        ),
    ),
]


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
    norm_stem = normalize_alnum(stem)
    norm_opts = sorted(normalize_alnum(o["text"]) for o in options)
    return sha256_hex(norm_stem + "||" + "|".join(norm_opts))


def clean_html_preserve_math(text: str) -> tuple[str, bool, bool]:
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
    unescaped = html.unescape(cleaned).replace("\xa0", " ")
    unescaped = re.sub(r"[ \t]+\n", "\n", unescaped)
    unescaped = re.sub(r"\n{3,}", "\n\n", unescaped).strip()
    was_cleaned = has_real_tag or (unescaped != text.strip())
    return unescaped, was_cleaned, had_img


def verify_inline_answer(explanation: str, answer_option_id: str | None) -> tuple[str, list[str]]:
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


def extract_textbook_refs(explanation: str) -> list[tuple[str, str]]:
    if not explanation:
        return []
    return [(slug, label) for slug, label, pat in TEXTBOOK_PATTERNS if pat.search(explanation)]


def extract_exam_mentions(text: str) -> list[tuple[str, str]]:
    if not text:
        return []
    return [(slug, label) for slug, label, pat in EXAM_PATTERNS if pat.search(text)]


def extract_organ_systems(stem: str, options_text: str, topic_raw: str, subject_norm: str) -> list[tuple[str, str]]:
    haystack = f"{stem} {options_text} {topic_raw}"
    scored: list[tuple[int, str, str]] = []
    for slug, label, pat in SYSTEM_PATTERNS:
        hits = len(set(m.lower() for m in pat.findall(haystack)))
        if hits >= 1:
            scored.append((hits, slug, label))
    if not scored:
        subj_fallback = {
            "Dermatology": ("dermatology_integument", "Dermatology & Integument"),
            "Ophthalmology": ("eye_ent_head_neck", "Eye, ENT & Head/Neck"),
            "ENT": ("eye_ent_head_neck", "Eye, ENT & Head/Neck"),
            "Psychiatry": ("cns_neuro", "CNS & Neurology"),
            "OBG": ("reproductive_obg", "Reproductive & OBG"),
            "Orthopedics": ("musculoskeletal", "Musculoskeletal"),
        }
        if subject_norm in subj_fallback:
            return [subj_fallback[subject_norm]]
        return []
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(slug, label) for _, slug, label in scored[:2]]


def normalize_subject(raw_subject: str | None) -> tuple[str, bool]:
    raw = (raw_subject or "").strip()
    key = raw.lower()
    if key in EXCLUDED_SUBJECTS:
        return (raw or "Unknown"), True
    if key in SUBJECT_ALIASES:
        return SUBJECT_ALIASES[key], False
    return raw, False


def resolve_answer_option_id(cop: Any, one_indexed: bool = False) -> str | None:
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


def compute_quality_tier(
    *,
    is_clean: int,
    choice_type: str,
    explanation_len: int,
    answer_verification: str,
    source_split: str,
    has_textbook_ref: bool,
) -> str:
    if not is_clean:
        return "excluded"
    if (
        choice_type == "single"
        and explanation_len >= 80
        and (answer_verification == "inline_verified" or source_split == "validation" or has_textbook_ref)
    ):
        return "gold"
    if choice_type == "single" and explanation_len >= 40:
        return "silver"
    return "bronze"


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
    quality_tier: str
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
    textbook_refs = extract_textbook_refs(explanation)
    exam_mentions = extract_exam_mentions(f"{stem} {explanation}")
    organ_systems = extract_organ_systems(stem, all_options_text, topic_raw, subject_norm)

    tags: list[TagSpec] = []
    quality_flags: list[str] = []

    def add_tag(ns: str, key: str, label: str, source: str = "rule", conf: float = 1.0) -> None:
        tags.append(TagSpec(namespace=ns, slug=f"{ns}:{slugify(key)}", label=label, confidence=conf, tag_source=source))

    add_tag("subject", subject_norm, subject_norm, source="source")
    split_tag_label = {
        "validation": "NEET PG (Validation)",
        "train": "Mock / Test Series (Train)",
        "test": "AIIMS PG (Test)",
    }.get(split, split)
    add_tag("source_split", split, split_tag_label, source="source")
    if topic_raw:
        add_tag("source_topic", topic_raw, topic_raw, source="source")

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

    for slug, label in textbook_refs:
        add_tag("ref", slug, label)
    for slug, label in exam_mentions:
        add_tag("exam", slug, label)
    for slug, label in organ_systems:
        add_tag("system", slug, label, conf=0.85)

    if answer_verification == "inline_verified":
        add_tag("trust", "inline_key_verified", "Inline Explanation Key Matches Answer")
    elif answer_verification == "inline_conflict":
        quality_flags.append("answer_key_conflict")
        add_tag("quality", "answer_key_conflict", "Inline Explanation Answer Contradicts Key")
    elif answer_verification == "multi_answer_explanation":
        quality_flags.append("multi_answer_in_explanation")
        add_tag("quality", "multi_answer_in_explanation", "Explanation Lists Multiple Correct Options")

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

    quality_tier = compute_quality_tier(
        is_clean=is_clean,
        choice_type=choice_type,
        explanation_len=len(explanation),
        answer_verification=answer_verification,
        source_split=split,
        has_textbook_ref=bool(textbook_refs),
    )
    add_tag("tier", quality_tier, f"Quality Tier: {quality_tier.title()}")

    question_id = f"medmcqa-{row_id}"
    provenance_kind = "recalled_pyq" if split in ("validation", "test") else "licensed_pyq"
    provenance = {
        "kind": provenance_kind,
        "dataset": "medmcqa",
        "datasetVersion": dataset_version,
        "split": split,
        "sourceRowId": row_id,
        "license": "MIT",
        "textbookRefs": [s for s, _ in textbook_refs],
        "examMentions": [s for s, _ in exam_mentions],
    }

    classification = {
        "subject": subject_norm,
        "sourceSubjectRaw": subject_raw,
        "sourceTopicRaw": topic_raw,
        "organSystems": [s for s, _ in organ_systems],
        "choiceType": choice_type,
        "stemStyle": stem_style,
        "qualityTier": quality_tier,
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
        "qualityTier": quality_tier,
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
        quality_tier=quality_tier,
        quality_flags=quality_flags,
        html_cleaned=html_cleaned,
        tags=tags,
        provenance=provenance,
        classification=classification,
        intelligence=intelligence,
    )
