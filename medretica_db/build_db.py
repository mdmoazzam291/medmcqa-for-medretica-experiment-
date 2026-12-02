"""Build a Phase-2 refined, FTS5-indexed SQLite / Cloudflare D1-ready MedMCQA DB for Medretica.

Improvements over Phase 1:
  - Quality Tiers (`gold` / `silver` / `bronze` / `excluded`) + `medretica_gold_drafts.jsonl` export
  - Textbook (`ref:*`), Exam (`exam:*`), and Organ-System (`system:*`) tags
  - Slim SQLite storage (omits redundant `payload_json`, reconstructs it during export)
  - Populated `medmcqa_fts` FTS5 full-text search index + `VACUUM` optimization

Prints aggregate stats only (never raw question text) so logs stay safe in public CI.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

from tagging import TaggedQuestion, sha256_hex, tag_question

DATASET_ID = "medmcqa"
DATASET_VERSION = "openlifescienceai/medmcqa@hf"
RAW_FIELDS = [
    "id",
    "question",
    "opa",
    "opb",
    "opc",
    "opd",
    "cop",
    "choice_type",
    "exp",
    "subject_name",
    "topic_name",
]


def iter_file_rows(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        for row in table.to_pylist():
            yield {k: row.get(k) for k in RAW_FIELDS}
    elif suffix in (".jsonl", ".ndjson", ".json"):
        with path.open("r", encoding="utf-8") as f:
            first_non_ws = ""
            while True:
                ch = f.read(1)
                if not ch:
                    break
                if not ch.isspace():
                    first_non_ws = ch
                    break
            f.seek(0)
            if first_non_ws == "[":
                for row in json.load(f):
                    yield {k: row.get(k) for k in RAW_FIELDS}
            else:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    yield {k: row.get(k) for k in RAW_FIELDS}
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                yield {k: row.get(k) for k in RAW_FIELDS}
    else:
        raise ValueError(f"Unsupported input format: {path.suffix}")


def iter_hf_rows(splits: list[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    from datasets import load_dataset

    ds = load_dataset("openlifescienceai/medmcqa")
    for split in splits:
        if split not in ds:
            raise ValueError(f"Split '{split}' not found in openlifescienceai/medmcqa")
        for row in ds[split]:
            yield split, {k: row.get(k) for k in RAW_FIELDS}


def detect_one_indexed_cop(sample_rows: list[dict[str, Any]]) -> bool:
    cops: set[int] = set()
    for r in sample_rows:
        val = r.get("cop")
        if val is None or val == "":
            continue
        try:
            cops.add(int(val))
        except (ValueError, TypeError):
            continue
    return 4 in cops and 0 not in cops


def sql_quote(val: str | None) -> str:
    if val is None:
        return "NULL"
    return "'" + val.replace("'", "''") + "'"


TIER_RANK = {"gold": 3, "silver": 2, "bronze": 1, "excluded": 0}


def canonical_priority(tq: TaggedQuestion) -> tuple[int, int, int, int, int, int, str]:
    """Higher tuple wins canonical status within a stem+options duplicate cluster."""
    return (
        TIER_RANK.get(tq.quality_tier, 0),
        1 if tq.source_split == "validation" else 0,
        1 if tq.choice_type == "single" else 0,
        1 if tq.answer_verification == "inline_verified" else 0,
        len(tq.explanation),
        1 if tq.topic_raw else 0,
        tq.source_row_id,
    )


def build_database(
    sources: Iterable[tuple[str, dict[str, Any]]],
    *,
    out_db: Path,
    schema_path: Path,
    export_dir: Path | None = None,
    force_one_indexed: bool | None = None,
    max_rows: int | None = None,
) -> dict[str, Any]:
    out_db.parent.mkdir(parents=True, exist_ok=True)
    if out_db.exists():
        out_db.unlink()

    raw_items: list[tuple[str, dict[str, Any]]] = []
    seen_row_ids: set[str] = set()
    for split, raw in sources:
        if max_rows is not None and len(raw_items) >= max_rows:
            break
        row_id = str(raw.get("id") or "").strip()
        stem = str(raw.get("question") or "").strip()
        if not row_id or not stem or row_id in seen_row_ids:
            continue
        seen_row_ids.add(row_id)
        raw_items.append((split, raw))

    one_indexed = (
        force_one_indexed
        if force_one_indexed is not None
        else detect_one_indexed_cop([r for _, r in raw_items[:200]])
    )

    initial: list[tuple[str, dict[str, Any], TaggedQuestion]] = []
    best_by_dedup: dict[str, tuple[tuple[int, int, int, int, int, int, str], str]] = {}

    for split, raw in raw_items:
        tq = tag_question(raw, split=split, one_indexed_cop=one_indexed, dataset_version=DATASET_VERSION)
        initial.append((split, raw, tq))
        score = canonical_priority(tq)
        prev = best_by_dedup.get(tq.dedup_key)
        if prev is None or score > prev[0]:
            best_by_dedup[tq.dedup_key] = (score, tq.question_id)

    winners: list[tuple[str, dict[str, Any], TaggedQuestion]] = []
    duplicates: list[tuple[str, dict[str, Any], TaggedQuestion]] = []

    for split, raw, tq in initial:
        winner_qid = best_by_dedup[tq.dedup_key][1]
        if tq.question_id == winner_qid:
            winners.append((split, raw, tq))
        else:
            dup_tq = tag_question(
                raw,
                split=split,
                one_indexed_cop=one_indexed,
                canonical_of=winner_qid,
                dataset_version=DATASET_VERSION,
            )
            duplicates.append((split, raw, dup_tq))

    ordered_records = winners + duplicates

    conn = sqlite3.connect(out_db)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA journal_mode = MEMORY;")
    conn.executescript(schema_path.read_text(encoding="utf-8"))

    tag_cache: dict[str, int] = {}
    stats: dict[str, Any] = {
        "total_processed": len(raw_items),
        "inserted": 0,
        "by_tier": Counter(),
        "by_split": Counter(),
        "by_answer_verification": Counter(),
        "by_system_clean": Counter(),
        "top_textbooks_clean": Counter(),
        "top_exams_clean": Counter(),
        "by_subject_gold": Counter(),
        "by_quality_flag": Counter(),
        "top_traps": Counter(),
    }

    def get_or_create_tag(ns: str, slug: str, label: str) -> int:
        if slug in tag_cache:
            return tag_cache[slug]
        cur = conn.execute(
            "INSERT OR IGNORE INTO tags (namespace, slug, label) VALUES (?, ?, ?)",
            (ns, slug, label),
        )
        if cur.lastrowid and cur.rowcount > 0:
            tag_id = int(cur.lastrowid)
        else:
            row = conn.execute("SELECT tag_id FROM tags WHERE slug = ?", (slug,)).fetchone()
            tag_id = int(row[0])
        tag_cache[slug] = tag_id
        return tag_id

    staging_jsonl_f = None
    gold_jsonl_f = None
    single_jsonl_f = None
    d1_staging_sql_f = None
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        staging_jsonl_f = (export_dir / "questions_staging.jsonl").open("w", encoding="utf-8")
        gold_jsonl_f = (export_dir / "medretica_gold_drafts.jsonl").open("w", encoding="utf-8")
        single_jsonl_f = (export_dir / "medretica_single_best_drafts.jsonl").open("w", encoding="utf-8")
        d1_staging_sql_f = (export_dir / "d1_staging_import.sql").open("w", encoding="utf-8")
        d1_staging_sql_f.write("-- Auto-generated Phase-2 refined MedMCQA staging import for Medretica (ADR-145)\n")

    try:
        with conn:
            for split, raw, tagged in ordered_records:
                canonical_payload = {k: raw.get(k) for k in RAW_FIELDS}
                if tagged.answer_option_id is not None:
                    canonical_payload["cop"] = ("A", "B", "C", "D").index(tagged.answer_option_id)
                payload_json = json.dumps(
                    canonical_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                payload_sha = sha256_hex(payload_json)

                options_json = json.dumps(tagged.options, ensure_ascii=False, separators=(",", ":"))
                quality_flags_json = json.dumps(tagged.quality_flags, ensure_ascii=False)
                provenance_json = json.dumps(tagged.provenance, ensure_ascii=False, sort_keys=True)
                classification_json = json.dumps(tagged.classification, ensure_ascii=False, sort_keys=True)
                intelligence_json = json.dumps(tagged.intelligence, ensure_ascii=False, sort_keys=True)
                import_status = "draft" if tagged.is_clean else "excluded"

                conn.execute(
                    """
                    INSERT INTO medmcqa_questions (
                      question_id, question_version_id, source_dataset, source_version,
                      source_split, source_row_id, stem, options_json, answer_option_id,
                      choice_type, explanation, subject_raw, subject_normalized, topic_raw,
                      stem_word_count, stem_sha256, dedup_key, canonical_of, answer_verification,
                      payload_sha256, is_clean, quality_tier, quality_flags_json,
                      provenance_json, classification_json, intelligence_json, import_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tagged.question_id,
                        tagged.question_version_id,
                        DATASET_ID,
                        DATASET_VERSION,
                        tagged.source_split,
                        tagged.source_row_id,
                        tagged.stem,
                        options_json,
                        tagged.answer_option_id,
                        tagged.choice_type,
                        tagged.explanation,
                        tagged.subject_raw,
                        tagged.subject_normalized,
                        tagged.topic_raw,
                        tagged.stem_word_count,
                        tagged.stem_sha256,
                        tagged.dedup_key,
                        tagged.canonical_of,
                        tagged.answer_verification,
                        payload_sha,
                        tagged.is_clean,
                        tagged.quality_tier,
                        quality_flags_json,
                        provenance_json,
                        classification_json,
                        intelligence_json,
                        import_status,
                    ),
                )

                for t in tagged.tags:
                    tag_id = get_or_create_tag(t.namespace, t.slug, t.label)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO question_tags (question_id, tag_id, confidence, tag_source)
                        VALUES (?, ?, ?, ?)
                        """,
                        (tagged.question_id, tag_id, t.confidence, t.tag_source),
                    )

                stats["inserted"] += 1
                stats["by_tier"][tagged.quality_tier] += 1
                stats["by_split"][split] += 1
                stats["by_answer_verification"][tagged.answer_verification] += 1
                if tagged.is_clean:
                    for s in tagged.classification.get("organSystems", []):
                        stats["by_system_clean"][s] += 1
                    for r in tagged.provenance.get("textbookRefs", []):
                        stats["top_textbooks_clean"][r] += 1
                    for e in tagged.provenance.get("examMentions", []):
                        stats["top_exams_clean"][e] += 1
                    if tagged.quality_tier == "gold":
                        stats["by_subject_gold"][tagged.subject_normalized] += 1
                for fl in tagged.quality_flags:
                    stats["by_quality_flag"][fl] += 1
                for tr in tagged.intelligence.get("traps", []):
                    stats["top_traps"][tr] += 1

                if staging_jsonl_f is not None and tagged.is_clean:
                    staging_jsonl_f.write(
                        json.dumps(
                            {
                                "dataset_id": DATASET_ID,
                                "row_id": tagged.source_row_id,
                                "subject_label": tagged.subject_raw,
                                "topic_label": tagged.topic_raw,
                                "payload": canonical_payload,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                if tagged.is_clean and tagged.choice_type == "single" and (single_jsonl_f or gold_jsonl_f):
                    draft_obj = json.dumps(
                        {
                            "question_id": tagged.question_id,
                            "question_version_id": tagged.question_version_id,
                            "status": "draft",
                            "quality_tier": tagged.quality_tier,
                            "stem": tagged.stem,
                            "options": tagged.options,
                            "answer_option_id": tagged.answer_option_id,
                            "explanation": tagged.explanation,
                            "answer_verification": tagged.answer_verification,
                            "provenance": tagged.provenance,
                            "classification": tagged.classification,
                            "intelligence": tagged.intelligence,
                            "tags": [t.slug for t in tagged.tags],
                        },
                        ensure_ascii=False,
                    )
                    if single_jsonl_f is not None:
                        single_jsonl_f.write(draft_obj + "\n")
                    if gold_jsonl_f is not None and tagged.quality_tier == "gold":
                        gold_jsonl_f.write(draft_obj + "\n")

                if d1_staging_sql_f is not None and tagged.is_clean:
                    d1_staging_sql_f.write(
                        "INSERT OR IGNORE INTO dataset_question_staging "
                        "(dataset_id, dataset_version, split, row_id, subject_label, topic_label, choice_type, payload, payload_sha256) "
                        f"VALUES ({sql_quote(DATASET_ID)}, {sql_quote(DATASET_VERSION)}, {sql_quote(split)}, "
                        f"{sql_quote(tagged.source_row_id)}, {sql_quote(tagged.subject_raw)}, "
                        f"{sql_quote(tagged.topic_raw)}, {sql_quote(tagged.choice_type)}, "
                        f"{sql_quote(payload_json)}, {sql_quote(payload_sha)});\n"
                    )

            conn.execute("INSERT INTO medmcqa_fts(medmcqa_fts) VALUES('rebuild');")
    finally:
        if staging_jsonl_f:
            staging_jsonl_f.close()
        if gold_jsonl_f:
            gold_jsonl_f.close()
        if single_jsonl_f:
            single_jsonl_f.close()
        if d1_staging_sql_f:
            d1_staging_sql_f.close()
        conn.close()

    stats["unique_tags"] = len(tag_cache)
    stats["by_tier"] = dict(stats["by_tier"])
    stats["by_split"] = dict(stats["by_split"])
    stats["by_answer_verification"] = dict(stats["by_answer_verification"])
    stats["by_system_clean"] = dict(stats["by_system_clean"].most_common())
    stats["top_textbooks_clean"] = dict(stats["top_textbooks_clean"].most_common(15))
    stats["top_exams_clean"] = dict(stats["top_exams_clean"].most_common())
    stats["by_subject_gold"] = dict(stats["by_subject_gold"].most_common())
    stats["by_quality_flag"] = dict(stats["by_quality_flag"].most_common())
    stats["top_traps"] = dict(stats["top_traps"].most_common())
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase-2 refined Medretica MedMCQA question & tag database.")
    parser.add_argument("--hf-download", action="store_true", help="Download openlifescienceai/medmcqa from Hugging Face")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["validation"],
        choices=["validation", "train", "test"],
        help="Splits to load when using --hf-download (default: validation)",
    )
    parser.add_argument("--val-file", type=Path, help="Local validation/dev file (.parquet, .csv, .json, .jsonl)")
    parser.add_argument("--train-file", type=Path, help="Local train file (.parquet, .csv, .json, .jsonl)")
    parser.add_argument("--out-db", type=Path, default=Path("out/medmcqa_medretica.db"), help="Output SQLite DB path")
    parser.add_argument("--export-dir", type=Path, help="Optional directory for Medretica JSONL & D1 SQL exports")
    parser.add_argument("--one-indexed-cop", action="store_true", help="Force 1..4 `cop` parsing")
    parser.add_argument("--zero-indexed-cop", action="store_true", help="Force 0..3 `cop` parsing")
    parser.add_argument("--max-rows", type=int, help="Optional row cap for quick smoke tests")
    args = parser.parse_args()

    schema_path = Path(__file__).resolve().parent / "schema.sql"

    def collect_sources() -> Iterator[tuple[str, dict[str, Any]]]:
        if args.hf_download:
            yield from iter_hf_rows(args.splits)
        if args.val_file:
            for r in iter_file_rows(args.val_file):
                yield "validation", r
        if args.train_file:
            for r in iter_file_rows(args.train_file):
                yield "train", r

    if not args.hf_download and not args.val_file and not args.train_file:
        parser.error("Provide --hf-download or at least one of --val-file / --train-file.")

    force_one = True if args.one_indexed_cop else (False if args.zero_indexed_cop else None)
    summary = build_database(
        collect_sources(),
        out_db=args.out_db,
        schema_path=schema_path,
        export_dir=args.export_dir,
        force_one_indexed=force_one,
        max_rows=args.max_rows,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
