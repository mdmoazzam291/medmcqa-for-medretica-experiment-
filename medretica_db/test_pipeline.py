"""Precision unit tests for Phase 2 MedMCQA -> Medretica pipeline."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from build_db import build_database
from tagging import clean_html_preserve_math, extract_organ_systems, extract_textbook_refs, verify_inline_answer


SAMPLE_ROWS = [
    (
        "validation",
        {
            "id": "q-gold-1",
            "question": "<p>A 40-year-old man has WBC &gt; 50,000/mm<sup>3</sup> and fever &lt;2 days with Pseudomonas pneumonia. Most common finding?</p>",
            "opa": "Leukemoid reaction",
            "opb": "Leukopenia",
            "opc": "Myeloid metaplasia",
            "opd": "Neutrophilia",
            "cop": 0,
            "choice_type": "single",
            "exp": "Ans. (a) Ref: Harrison's 20th ed. Extreme elevations of WBC (>50,000/mm3) with left shift in bacterial infection represent a leukemoid reaction. (AIIMS 2019)",
            "subject_name": "Pathology",
            "topic_name": "",
        },
    ),
    (
        "train",
        {
            "id": "q-silver-1",
            "question": "Which hormone increases blood glucose via gluconeogenesis?",
            "opa": "Insulin",
            "opb": "Cortisol",
            "opc": "Somatostatin",
            "opd": "Aldosterone",
            "cop": 1,
            "choice_type": "single",
            "exp": "Cortisol promotes hepatic gluconeogenesis and raises blood glucose levels.",
            "subject_name": "Physiology",
            "topic_name": "",
        },
    ),
    (
        "train",
        {
            "id": "q-bronze-1",
            "question": "Egg on side appearance of heart is seen in the radiograph of?",
            "opa": "TGA",
            "opb": "TOF",
            "opc": "TAPVC",
            "opd": "Ebstein anomaly",
            "cop": 0,
            "choice_type": "single",
            "exp": "",
            "subject_name": "Radiology",
            "topic_name": "",
        },
    ),
    (
        "train",
        {
            "id": "q-excluded-conflict",
            "question": "Which of the following is true about Coxa vara?",
            "opa": "Increased angle",
            "opb": "Normal angle",
            "opc": "No change",
            "opd": "Reduced neck-shaft angle",
            "cop": 0,
            "choice_type": "single",
            "exp": "Ans. is 'd' i.e., Reduced neck-shaft angle between femoral neck and shaft.",
            "subject_name": "Orthopaedics",
            "topic_name": "Hip",
        },
    ),
]


class TestPhase2Pipeline(unittest.TestCase):
    def test_textbook_and_system_extractors(self) -> None:
        refs = [s for s, _ in extract_textbook_refs("Ref: Robbins 10th ed and Park's Textbook of PSM p. 220")]
        self.assertIn("robbins", refs)
        self.assertIn("park", refs)

        systems = [s for s, _ in extract_organ_systems("Patient with atrial fibrillation and mitral stenosis", "Digoxin", "", "Medicine")]
        self.assertIn("cardiovascular", systems)

    def test_phase2_tiers_and_fts5(self) -> None:
        schema_path = Path(__file__).resolve().parent / "schema.sql"
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "medmcqa_p2.db"
            export_dir = Path(tmp) / "exports"
            stats = build_database(SAMPLE_ROWS, out_db=db_path, schema_path=schema_path, export_dir=export_dir)

            self.assertEqual(stats["by_tier"]["gold"], 1)
            self.assertEqual(stats["by_tier"]["silver"], 1)
            self.assertEqual(stats["by_tier"]["bronze"], 1)
            self.assertEqual(stats["by_tier"]["excluded"], 1)

            conn = sqlite3.connect(db_path)
            try:
                gold_ids = [r[0] for r in conn.execute("SELECT question_id FROM v_medretica_gold_drafts").fetchall()]
                self.assertEqual(gold_ids, ["medmcqa-q-gold-1"])

                fts_hits = conn.execute(
                    "SELECT question_id FROM medmcqa_fts WHERE medmcqa_fts MATCH 'gluconeogenesis'"
                ).fetchall()
                self.assertEqual(fts_hits, [("medmcqa-q-silver-1",)])

                tags = {
                    r[0]
                    for r in conn.execute(
                        """
                        SELECT t.slug FROM question_tags qt
                        JOIN tags t ON t.tag_id = qt.tag_id
                        WHERE qt.question_id = 'medmcqa-q-gold-1'
                        """
                    ).fetchall()
                }
                self.assertIn("tier:gold", tags)
                self.assertIn("ref:harrison", tags)
                self.assertIn("exam:aiims", tags)
                self.assertTrue(any(t.startswith("system:") for t in tags))
            finally:
                conn.close()

            gold_lines = (export_dir / "medretica_gold_drafts.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(gold_lines), 1)
            gold_obj = json.loads(gold_lines[0])
            self.assertEqual(gold_obj["quality_tier"], "gold")
            self.assertIn("harrison", gold_obj["provenance"]["textbookRefs"])


if __name__ == "__main__":
    unittest.main()
