"""Unit tests for the MedMCQA -> Medretica question & tag database pipeline."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from build_db import build_database


SAMPLE_ROWS = [
    (
        "validation",
        {
            "id": "q-clean-vignette",
            "question": (
                "A 40-year-old man presents with 5 days of productive cough and fever. "
                "CBC shows marked leukocytosis (50,000/mm3) with left shift. "
                "Which of the following is the most common finding?"
            ),
            "opa": "Leukemoid reaction",
            "opb": "Leukopenia",
            "opc": "Myeloid metaplasia",
            "opd": "Neutrophilia",
            "cop": 0,
            "choice_type": "single",
            "exp": "Extreme elevations of WBC (>50,000/mm3) with left shift in infection represent a leukemoid reaction.",
            "subject_name": "Pathology",
            "topic_name": "Acute Inflammation",
        },
    ),
    (
        "validation",
        {
            "id": "q-negation-skin",
            "question": "All of the following are true regarding psoriasis EXCEPT:",
            "opa": "Auspitz sign",
            "opb": "Munro microabscess",
            "opc": "Wickham striae",
            "opd": "None of the above",
            "cop": 2,
            "choice_type": "single",
            "exp": "Wickham striae are characteristic of lichen planus, not psoriasis.",
            "subject_name": "Skin",
            "topic_name": "Papulosquamous Disorders",
        },
    ),
    (
        "train",
        {
            "id": "q-dental-excluded",
            "question": "Which tooth erupts first in deciduous dentition?",
            "opa": "Lower central incisor",
            "opb": "Upper central incisor",
            "opc": "Canine",
            "opd": "First molar",
            "cop": 0,
            "choice_type": "single",
            "exp": "Lower central incisor erupts around 6 months.",
            "subject_name": "Dental",
            "topic_name": "Pedodontics",
        },
    ),
    (
        "train",
        {
            "id": "q-missing-image",
            "question": "Identify the marked structure shown in the image below.",
            "opa": "Aorta",
            "opb": "Pulmonary trunk",
            "opc": "SVC",
            "opd": "IVC",
            "cop": 1,
            "choice_type": "single",
            "exp": "",
            "subject_name": "Anatomy",
            "topic_name": "Thorax",
        },
    ),
    (
        "train",
        {
            "id": "q-duplicate",
            "question": "All of the following are true regarding psoriasis EXCEPT:",
            "opa": "Auspitz sign",
            "opb": "Munro microabscess",
            "opc": "Wickham striae",
            "opd": "None of the above",
            "cop": 2,
            "choice_type": "single",
            "exp": "Duplicate item.",
            "subject_name": "Dermatology",
            "topic_name": "Psoriasis",
        },
    ),
]


class TestMedreticaPipeline(unittest.TestCase):
    def test_build_and_exports(self) -> None:
        schema_path = Path(__file__).resolve().parent / "schema.sql"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "medmcqa.db"
            export_dir = tmp_dir / "exports"

            stats = build_database(
                SAMPLE_ROWS,
                out_db=db_path,
                schema_path=schema_path,
                export_dir=export_dir,
            )

            self.assertEqual(stats["inserted"], 5)
            self.assertEqual(stats["clean_questions"], 2)
            self.assertEqual(stats["excluded_or_flagged"], 3)
            self.assertFalse(stats["one_indexed_cop"])

            conn = sqlite3.connect(db_path)
            try:
                # Subject normalization: Skin -> Dermatology
                row = conn.execute(
                    "SELECT subject_normalized, answer_option_id, is_clean FROM medmcqa_questions WHERE source_row_id = ?",
                    ("q-negation-skin",),
                ).fetchone()
                self.assertEqual(row, ("Dermatology", "C", 1))

                # Tagging checks
                tags = {
                    r[0]
                    for r in conn.execute(
                        """
                        SELECT t.slug
                        FROM question_tags qt
                        JOIN tags t ON t.tag_id = qt.tag_id
                        WHERE qt.question_id = 'medmcqa-q-negation-skin'
                        """
                    ).fetchall()
                }
                self.assertIn("subject:dermatology", tags)
                self.assertIn("trap:negation", tags)
                self.assertIn("trap:all_or_none", tags)
                self.assertIn("quality:has_explanation", tags)

                # Views match Medretica expectations
                draft_count = conn.execute("SELECT COUNT(*) FROM v_medretica_clean_drafts").fetchone()[0]
                self.assertEqual(draft_count, 2)
                staging_count = conn.execute("SELECT COUNT(*) FROM v_medretica_staging").fetchone()[0]
                self.assertEqual(staging_count, 5)
            finally:
                conn.close()

            # Verify Medretica export artifacts
            staging_lines = (export_dir / "questions_staging.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(staging_lines), 5)
            first_staging = json.loads(staging_lines[0])
            self.assertEqual(first_staging["dataset_id"], "medmcqa")
            self.assertEqual(first_staging["row_id"], "q-clean-vignette")
            self.assertEqual(first_staging["payload"]["cop"], 0)

            meta_lines = (export_dir / "medretica_metadata_bundle.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(meta_lines), 2)
            first_meta = json.loads(meta_lines[0])
            self.assertEqual(first_meta["status"], "draft")
            self.assertEqual(first_meta["provenance"]["kind"], "recalled_pyq")

            sql_text = (export_dir / "d1_staging_import.sql").read_text(encoding="utf-8")
            self.assertIn("INSERT OR IGNORE INTO dataset_question_staging", sql_text)

    def test_legacy_one_indexed_cop_autodetect(self) -> None:
        schema_path = Path(__file__).resolve().parent / "schema.sql"
        legacy_rows = [
            (
                "validation",
                {
                    "id": "legacy-1",
                    "question": "Which vitamin deficiency causes scurvy?",
                    "opa": "Vitamin A",
                    "opb": "Vitamin B1",
                    "opc": "Vitamin C",
                    "opd": "Vitamin D",
                    "cop": 4,  # 1-indexed -> D
                    "choice_type": "single",
                    "exp": "Test explanation for legacy 1-indexed answer key detection.",
                    "subject_name": "Biochemistry",
                    "topic_name": "Vitamins",
                },
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            stats = build_database(legacy_rows, out_db=db_path, schema_path=schema_path)
            self.assertTrue(stats["one_indexed_cop"])
            conn = sqlite3.connect(db_path)
            ans = conn.execute(
                "SELECT answer_option_id FROM medmcqa_questions WHERE source_row_id = 'legacy-1'"
            ).fetchone()[0]
            conn.close()
            self.assertEqual(ans, "D")


if __name__ == "__main__":
    unittest.main()
