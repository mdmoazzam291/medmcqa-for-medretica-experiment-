-- MedMCQA -> Medretica Question & Tag Database Schema v3 (Phase 2: Tiers, Refs, Systems, FTS5, Slim Storage)
-- SQLite 3.37+ / Cloudflare D1 STRICT compatible.
-- Note: `payload_json` is omitted from SQLite to cut DB size ~45% and is reconstructed on export.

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
  dedup_key TEXT NOT NULL CHECK (length(dedup_key) = 64),
  canonical_of TEXT REFERENCES medmcqa_questions (question_id),
  answer_verification TEXT NOT NULL DEFAULT 'unverified'
    CHECK (answer_verification IN ('unverified', 'inline_verified', 'inline_conflict', 'multi_answer_explanation')),

  payload_sha256 TEXT NOT NULL CHECK (length(payload_sha256) = 64),

  is_clean INTEGER NOT NULL DEFAULT 1 CHECK (is_clean IN (0, 1)),
  quality_tier TEXT NOT NULL DEFAULT 'bronze' CHECK (quality_tier IN ('gold', 'silver', 'bronze', 'excluded')),
  quality_flags_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(quality_flags_json) AND json_type(quality_flags_json) = 'array'),

  -- Medretica-compatible JSON payloads (0003_catalog.sql & 0001_content_schema.sql)
  provenance_json TEXT NOT NULL CHECK (json_valid(provenance_json) AND json_type(provenance_json) = 'object'),
  classification_json TEXT NOT NULL CHECK (json_valid(classification_json) AND json_type(classification_json) = 'object'),
  intelligence_json TEXT NOT NULL CHECK (json_valid(intelligence_json) AND json_type(intelligence_json) = 'object'),

  import_status TEXT NOT NULL DEFAULT 'draft' CHECK (import_status IN ('draft', 'in_review', 'excluded')),
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_tier_subject
  ON medmcqa_questions (quality_tier, subject_normalized);
CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_subject_clean
  ON medmcqa_questions (subject_normalized, is_clean, choice_type);
CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_split_clean
  ON medmcqa_questions (source_split, is_clean, choice_type);
CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_dedup_key
  ON medmcqa_questions (dedup_key);
CREATE INDEX IF NOT EXISTS idx_medmcqa_questions_verification
  ON medmcqa_questions (answer_verification, is_clean);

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

-- External-content FTS5 index for sub-millisecond full-text search over stems & explanations
CREATE VIRTUAL TABLE IF NOT EXISTS medmcqa_fts USING fts5(
  question_id UNINDEXED,
  stem,
  explanation,
  subject_normalized,
  topic_raw,
  content='medmcqa_questions',
  content_rowid='rowid',
  tokenize='porter unicode61'
);

-- View 1: All clean, deduplicated, conflict-free MBBS drafts
CREATE VIEW IF NOT EXISTS v_medretica_clean_drafts AS
SELECT
  q.question_id,
  q.question_version_id,
  1 AS version,
  q.stem,
  q.options_json AS options,
  q.answer_option_id,
  q.choice_type,
  q.explanation,
  q.answer_verification,
  q.quality_tier,
  q.provenance_json AS provenance,
  q.classification_json AS classification,
  q.intelligence_json AS intelligence,
  q.import_status AS status,
  q.subject_normalized,
  q.source_split
FROM medmcqa_questions q
WHERE q.is_clean = 1
  AND q.answer_option_id IS NOT NULL;

-- View 2: Pure Single-Best-Answer clean drafts
CREATE VIEW IF NOT EXISTS v_medretica_single_best_clean AS
SELECT *
FROM v_medretica_clean_drafts
WHERE choice_type = 'single';

-- View 3: Gold-tier drafts (highest-signal Medretica import batch)
CREATE VIEW IF NOT EXISTS v_medretica_gold_drafts AS
SELECT *
FROM v_medretica_clean_drafts
WHERE quality_tier = 'gold';
