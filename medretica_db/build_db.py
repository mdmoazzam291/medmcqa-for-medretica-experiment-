"""Build a tagged SQLite / Cloudflare D1-ready MedMCQA question database for Medretica.

Supports Hugging Face Parquet files, local CSV/JSONL files, or direct download from
`openlifescienceai/medmcqa` via `datasets`. Prints aggregate stats only (never raw
question text) so logs stay safe in public CI workflows.

Examples:
  # 1) Build from Hugging Face directly (validation/NEET-PG split only)
  python3 medretica_db/build_db.py --hf-download --splits validation --out-db out/medmcqa.db --export-dir out/medretica_export

  # 2) Build from local parquet files (validation + train)
  python3 medretica_db/build_db.py --val-file data/validation.parquet --train-file data/train.parquet \
      --out-db out/medmcqa.db --export-dir out/medretica_export

  # 3) Build from legacy MedMCQA CSV/JSONL (auto-detects 1-indexed `cop`)
  python3 medretica_db/build_db.py --val-file data/dev.json --out-db out/medmcqa.db
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

from tagging import normalize_text_for_hash, sha256_hex, tag_question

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
        import pyarrow.parquet as pq  # optional dependency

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
    from datasets import load_dataset  # optional dependency

    ds = load_dataset("openlifescienceai/medmcqa")
    for split in splits:
        if split not in ds:
            raise ValueError(f"Split '{split}' not found in openlifescienceai/medmcqa")
        for row in ds[split]:
            yield split, {k: row.get(k) for k in RAW_FIELDS}


def detect_one_indexed_cop(sample_rows: list[dict[str, Any]]) -> bool:
    """Detect legacy 1..4 `cop` indexing vs Hugging Face 0..3 indexing."""
    cops: set[int] = set()
    for r in sample_rows:
        val = r.get("cop")
        if val is None or val == "":
            continue
        try:
            cops.add(int(val))
        except (ValueError, TypeError):
            continue
    if 4 in cops and 0 not in cops:
        return True
    return False


def sql_quote(val: str | None) -> str:
    if val is None:
        return "NULL"
    return "'" + val.replace("'", "''") + "'"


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

    conn = sqlite3.connect(out_db)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(schema_path.read_text(encoding="utf-8"))

    # Buffer first 200 rows to auto-detect 0..3 vs 1..4 `cop` indexing
    source_iter = iter(sources)
    head: list[tuple[str, dict[str, Any]]] = []
    for _ in range(200):
        try:
            head.append(next(source_iter))
        except StopIteration:
            break

    one_indexed = (
        force_one_indexed
        if force_one_indexed is not None
        else detect_one_indexed_cop([r for _, r in head])
    )

    def all_rows() -> Iterator[tuple[str, dict[str, Any]]]:
        yield from head
        yield from source_iter

    tag_cache: dict[str, int] = {}
    seen_row_ids: set[str] = set()
    seen_stem_hashes: set[str] = set()

    stats: dict[str, Any] = {
        "total_processed": 0,
        "inserted": 0,
        "clean_questions": 0,
        "excluded_or_flagged": 0,
        "one_indexed_cop": one_indexed,
        "by_split": Counter(),
        "by_subject": Counter(),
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
    metadata_jsonl_f = None
    d1_staging_sql_f = None
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        staging_jsonl_f = (export_dir / "questions_staging.jsonl").open("w", encoding="utf-8")
        metadata_jsonl_f = (export_dir / "medretica_metadata_bundle.jsonl").open("w", encoding="utf-8")
        d1_staging_sql_f = (export_dir / "d1_staging_import.sql").open("w", encoding="utf-8")
        d1_staging_sql_f.write("-- Auto-generated MedMCQA staging import for Medretica (ADR-145)\n")

    try:
        with conn:
            for split, raw in all_rows():
                if max_rows is not None and stats["total_processed"] >= max_rows:
                    break
                stats["total_processed"] += 1

                row_id = str(raw.get("id") or "").strip()
                stem = str(raw.get("question") or "").strip()
                if not row_id or not stem or row_id in seen_row_ids:
                    continue
                seen_row_ids.add(row_id)

                stem_sha = sha256_hex(normalize_text_for_hash(stem))
                is_dup = stem_sha in seen_stem_hashes
                seen_stem_hashes.add(stem_sha)

                tagged = tag_question(
                    raw,
                    split=split,
                    one_indexed_cop=one_indexed,
                    is_duplicate_stem=is_dup,
                    dataset_version=DATASET_VERSION,
                )

                # Canonical raw payload matching Medical_Learning_OS/scripts/load-dataset-staging.py
                canonical_payload = {k: raw.get(k) for k in RAW_FIELDS}
                # Normalize cop in exported payload to 0-indexed integer when valid (matches map-dataset-concepts.js)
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
                      stem_word_count, stem_sha256, payload_json, payload_sha256,
                      is_clean, quality_flags_json, provenance_json, classification_json,
                      intelligence_json, import_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        payload_json,
                        payload_sha,
                        tagged.is_clean,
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
                stats["by_split"][split] += 1
                stats["by_subject"][tagged.subject_normalized] += 1
                if tagged.is_clean:
                    stats["clean_questions"] += 1
                else:
                    stats["excluded_or_flagged"] += 1
                for fl in tagged.quality_flags:
                    stats["by_quality_flag"][fl] += 1
                for tr in tagged.intelligence.get("traps", []):
                    stats["top_traps"][tr] += 1

                if staging_jsonl_f is not None:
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

                if metadata_jsonl_f is not None and tagged.is_clean:
                    metadata_jsonl_f.write(
                        json.dumps(
                            {
                                "question_id": tagged.question_id,
                                "question_version_id": tagged.question_version_id,
                                "status": "draft",
                                "stem": tagged.stem,
                                "options": tagged.options,
                                "answer_option_id": tagged.answer_option_id,
                                "explanation": tagged.explanation,
                                "provenance": tagged.provenance,
                                "classification": tagged.classification,
                                "intelligence": tagged.intelligence,
                                "tags": [t.slug for t in tagged.tags],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                if d1_staging_sql_f is not None:
                    d1_staging_sql_f.write(
                        "INSERT OR IGNORE INTO dataset_question_staging "
                        "(dataset_id, dataset_version, split, row_id, subject_label, topic_label, choice_type, payload, payload_sha256) "
                        f"VALUES ({sql_quote(DATASET_ID)}, {sql_quote(DATASET_VERSION)}, {sql_quote(split)}, "
                        f"{sql_quote(tagged.source_row_id)}, {sql_quote(tagged.subject_raw)}, "
                        f"{sql_quote(tagged.topic_raw)}, {sql_quote(tagged.choice_type)}, "
                        f"{sql_quote(payload_json)}, {sql_quote(payload_sha)});\n"
                    )
    finally:
        if staging_jsonl_f:
            staging_jsonl_f.close()
        if metadata_jsonl_f:
            metadata_jsonl_f.close()
        if d1_staging_sql_f:
            d1_staging_sql_f.close()
        conn.close()

    stats["unique_tags"] = len(tag_cache)
    stats["by_split"] = dict(stats["by_split"])
    stats["by_subject"] = dict(stats["by_subject"].most_common())
    stats["by_quality_flag"] = dict(stats["by_quality_flag"].most_common())
    stats["top_traps"] = dict(stats["top_traps"].most_common())
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Medretica-compatible MedMCQA question & tag database.")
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
    parser.add_argument("--one-indexed-cop", action="store_true", help="Force 1..4 `cop` parsing (legacy CSV/JSON)")
    parser.add_argument("--zero-indexed-cop", action="store_true", help="Force 0..3 `cop` parsing (HF Parquet)")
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

    force_one: bool | None = None
    if args.one_indexed_cop:
        force_one = True
    elif args.zero_indexed_cop:
        force_one = False

    summary = build_database(
        collect_sources(),
        out_db=args.out_db,
        schema_path=schema_path,
        export_dir=args.export_dir,
        force_one_indexed=force_one,
        max_rows=args.max_rows,
    )
    # Print aggregate counts only (never question prose)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
