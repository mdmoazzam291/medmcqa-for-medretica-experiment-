-- MedMCQA -> Medretica Question & Tag Database Schema (SQLite 3.37+ / Cloudflare D1 STRICT)
-- Designed for easy import into Medical_Learning_OS (ADR-145 staging + ADR-160 catalog_questions
-- + content_library_question_metadata).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS medmcqa_questions (
  question_id TEXT NOT NULL PRIMARY KEY CHECK (length(trim(question_id)) >= 1),
  question_version_id TEXT NOT NULL UNIQUE CHECK (question_version_id = question_id || '@1'),
  source_dataset TEXT NOT NULL DEFAULT 'medmcqa',
  source_version TEXT NOT NULL DEFAULT 'openlifescienceai/medmcqa@hf',
  source_split TEXT NOT NULL CHECK (source_split IN ('validation', 'train', 'test')),
  source_row_id TEXT NOT NULL UNIQUE CHECK (length(trim(source_row_id)) >= 1),

  stem TEXT NOT NULL CHECK (length(trim(stem)) >= 1),
  options_json TEXT NOT NULL CHECK (json_valid(options_json) AND json_type(options_json) = 'array' AND json_array_length(options_json) >= 2),
  answer_option_id TEXT CHECK (answer_option_id IS NULL OR answer_option_id IN ('A', 'B', 'C', 'D')),
  choice_type TEXT NOT NULL DEFAULT 'single' CHECK (choice_type IN ('single', 'multi')),
  explanation TEXT NOT NULL DEFAULT '',

  subject_raw TEXT NOT NULL DEFAULT '',
  subject_normalized TEXT NOT NULL DEFAULT 'Unknown',
  topic_raw TEXT NOT NULL DEFAULT '',

  stem_word_count INTEGER NOT NULL DEFAULT 0 CHECK (stem_word_count >= 0),
  stem_sha256 TEXT NOT NULL CHECK (length(stem_sha256) = 64),
  payload_json TEXT NOT NULL CHECK (json_valid(payload_json) AND json_type(payload_json) = 'object'),
  payload_sha256 TEXT NOT NULL CHECK (length(payload_sha256) = 64),

  is_clean INTEGER NOT NULL DEFAULT 1 CHECK (is_clean IN (0, 1)),
  quality_flags_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(quality_flags_json) AND json_type(quality_flags_json) = 'array'),

  -- Medretica-compatible JSON payloads (0003_catalog.sql & 0001_content_schema.sql)
  provenance_json TEXT NOT NULL CHECK (json_valid(provenance_json) AND json_type(provenance_json) = 'object'),
  classification_json TEXT NOT NULL CHECK (json_valid(classification_json) AND json_type(classification_json) = 'object'),
  intelligence_json TEXT NOT NULL CHECK (json_valid(intelligence_json) AND json_type(intelligence_json) = 'object'),

  -- Never 'published' on raw import; aligns with Medretica review workflow
  import_status TEXT NOT NULL DEFAULT 'draft' CHECK (import_status IN ('draft', 'in_review', 'excluded')),
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_subject_clean
  ON medmcqa_questions (subject_normalized, is_clean);
CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_split_clean
  ON medmcqa_questions (source_split, is_clean);
CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_stem_sha
  ON medmcqa_questions (stem_sha256);

CREATE TABLE IF NOT EXISTS tags (
  tag_id INTEGER PRIMARY KEY AUTOINCREMENT,
  namespace TEXT NOT NULL CHECK (length(trim(namespace)) >= 1),
  slug TEXT NOT NULL UNIQUE CHECK (length(trim(slug)) >= 1),
  label TEXT NOT NULL CHECK (length(trim(label)) >= 1)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_tags_namespace ON tags (namespace);

CREATE TABLE IF NOT EXISTS question_tags (
  question_id TEXT NOT NULL REFERENCES medmcqa_questions (question_id) ON DELETE CASCADE,
  tag_id INTEGER NOT NULL REFERENCES tags (tag_id) ON DELETE CASCADE,
  confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
  tag_source TEXT NOT NULL DEFAULT 'rule' CHECK (tag_source IN ('source', 'rule', 'llm', 'manual')),
  PRIMARY KEY (question_id, tag_id)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_question_tags_tag_id ON question_tags (tag_id, question_id);

-- View 1: Projects directly into Medical_Learning_OS dataset_question_staging (ADR-145)
CREATE VIEW IF NOT EXISTS v_medretica_staging AS
SELECT
  source_dataset AS dataset_id,
  source_version AS dataset_version,
  source_split AS split,
  source_row_id AS row_id,
  subject_raw AS subject_label,
  topic_raw AS topic_label,
  choice_type,
  payload_json AS payload,
  payload_sha256
FROM medmcqa_questions;

-- View 2: Projects clean, labeled questions into Medretica catalog_questions + metadata draft shape
CREATE VIEW IF NOT EXISTS v_medretica_clean_drafts AS
SELECT
  q.question_id,
  q.question_version_id,
  1 AS version,
  q.stem,
  q.options_json AS options,
  q.answer_option_id,
  q.explanation,
  q.provenance_json AS provenance,
  q.classification_json AS classification,
  q.intelligence_json AS intelligence,
  q.import_status AS status,
  q.subject_normalized,
  q.source_split
FROM medmcqa_questions q
WHERE q.is_clean = 1
  AND q.answer_option_id IS NOT NULL;
