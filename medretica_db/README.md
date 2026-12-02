# MedMCQA → Medretica Question & Tag Database

This directory builds a clean, tagged **SQLite `STRICT`** question database from MedMCQA that aligns directly with `Medical_Learning_OS` (Cloudflare D1 `CONTENT_DB`, ADR-145 staging, ADR-150 NMC concept mapping, and ADR-160 `catalog_questions`).

## What It Generates

1. **`medmcqa_medretica.db`** — Local SQLite database with:
   - `medmcqa_questions`: cleaned stems, structured `options_json` (`A`–`D`), normalized 19 MBBS subjects, quality flags, and Medretica-compatible `provenance_json`, `classification_json`, and `intelligence_json`.
   - `tags` & `question_tags`: normalized many-to-many tags across namespaces (`subject`, `source_split`, `source_topic`, `format`, `trap`, `quality`).
   - `v_medretica_staging` & `v_medretica_clean_drafts`: SQL views mirroring `Medical_Learning_OS` tables.
2. **Medretica Export Bundle** (when `--export-dir` is passed):
   - `questions_staging.jsonl`: exact input format expected by `Medical_Learning_OS/scripts/map-dataset-concepts.js`.
   - `d1_staging_import.sql`: idempotent `INSERT OR IGNORE` statements for `dataset_question_staging` (ADR-145).
   - `medretica_metadata_bundle.jsonl`: clean `draft`-status questions with `provenance`, `classification`, `intelligence`, and `tags` ready for `catalog_questions` + `content_library_question_metadata`.

## Quick Start

### 1. Run the built-in tests (no extra packages required)
```bash
python3 medretica_db/test_pipeline.py -v
```

### 2. Build from Hugging Face (recommended: start with the 6,150-question NEET PG `validation` split)
```bash
pip install datasets pyarrow
python3 medretica_db/build_db.py \
  --hf-download \
  --splits validation \
  --out-db out/medmcqa_val.db \
  --export-dir out/medretica_export
```

To include the full ~189k labeled dataset (`validation` + `train`):
```bash
python3 medretica_db/build_db.py \
  --hf-download \
  --splits validation train \
  --out-db out/medmcqa_full.db \
  --export-dir out/medretica_export_full
```

### 3. Build from local Parquet / CSV / JSONL files
```bash
python3 medretica_db/build_db.py \
  --val-file /path/to/validation.parquet \
  --train-file /path/to/train.parquet \
  --out-db out/medmcqa.db \
  --export-dir out/medretica_export
```
*(Legacy 1-indexed `cop` values `1..4` from the original Google Drive archive and 0-indexed `0..3` values from Hugging Face Parquet are auto-detected.)*

## Importing into `Medical_Learning_OS`

1. **Map to NMC CBME 2024 concepts** (inside `Medical_Learning_OS`):
   ```bash
   node scripts/map-dataset-concepts.js concepts.jsonl /path/to/questions_staging.jsonl results.jsonl medmcqa-val-01
   ```
2. **Load into Cloudflare D1 staging** (optional, ADR-145):
   ```bash
   wrangler d1 execute CONTENT_DB --remote --file=/path/to/d1_staging_import.sql
   ```
3. **Query tags locally in SQLite**:
   ```sql
   SELECT t.slug, COUNT(*) AS n
   FROM question_tags qt
   JOIN tags t ON t.tag_id = qt.tag_id
   JOIN medmcqa_questions q ON q.question_id = qt.question_id
   WHERE q.is_clean = 1
   GROUP BY t.slug
   ORDER BY n DESC
   LIMIT 25;
   ```
