"""Precision unit tests for Phase 1 MedMCQA -> Medretica pipeline."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from build_db import build_database
from tagging import clean_html_preserve_math, verify_inline_answer


SAMPLE_ROWS = [
    (
        "validation",
        {
            "id": "q-clean-vignette",
            "question": "<p>A 40-year-old man has WBC &gt; 50,000/mm<sup>3</sup> and fever &lt;2 days. Most common finding?</p>",
            "opa": "Leukemoid reaction",
            "opb": "Leukopenia",
            "opc": "Myeloid metaplasia",
            "opd": "Neutrophilia",
            "cop": 0,
            "choice_type": "single",
            "exp": "Ans. (a) Extreme elevations of WBC (>50,000/mm3) with left shift represent a leukemoid reaction.",
            "subject_name": "Pathology",
            "topic_name": "Acute Inflammation",
        },
    ),
    (
        "validation",
        {
            "id": "q-generic-1",
            "question": "All of the following are true EXCEPT:",
            "opa": "Auspitz sign",
            "opb": "Munro microabscess",
            "opc": "Wickham striae",
            "opd": "Koebner phenomenon",
            "cop": 2,
            "choice_type": "single",
            "exp": "Ans. is 'c' i.e., Wickham striae are seen in lichen planus.",
            "subject_name": "Skin",
            "topic_name": "Psoriasis",
        },
    ),
    (
        "train",
        {
            "id": "q-generic-2",
            "question": "All of the following are true EXCEPT:",
            "opa": "Insulin lowers glucose",
            "opb": "Glucagon raises glucose",
            "opc": "Cortisol lowers glucose",
            "opd": "Growth hormone raises glucose",
            "cop": 2,
            "choice_type": "single",
            "exp": "Cortisol increases blood glucose via gluconeogenesis.",
            "subject_name": "Physiology",
            "topic_name": "Endocrine",
        },
    ),
    (
        "train",
        {
            "id": "q-generic-1-dup",
            "question": "All of the following are true EXCEPT ?",
            "opa": "Koebner phenomenon",
            "opb": "Auspitz sign",
            "opc": "Munro microabscess",
            "opd": "Wickham striae",
            "cop": 3,
            "choice_type": "single",
            "exp": "Short dup.",
            "subject_name": "Dermatology",
            "topic_name": "Psoriasis",
        },
    ),
    (
        "train",
        {
            "id": "q-key-conflict",
            "question": "Which of the following is true about Coxa vara?",
            "opa": "Increased neck-shaft angle",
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
    (
        "train",
        {
            "id": "q-multi-ans-exp",
            "question": "True about nephrotic syndrome:",
            "opa": "Proteinuria",
            "opb": "Hyperlipidemia",
            "opc": "Edema",
            "opd": "Hematuria",
            "cop": 3,
            "choice_type": "multi",
            "exp": "Ans. is 'a' i.e., Proteinuria; 'b' i.e., Hyperlipidemia; 'c' i.e., Edema",
            "subject_name": "Medicine",
            "topic_name": "Renal",
        },
    ),
    (
        "validation",
        {
            "id": "q-text-radiograph-ok",
            "question": "Egg on side appearance of heart is seen in the radiograph of?",
            "opa": "TGA",
            "opb": "TOF",
            "opc": "TAPVC",
            "opd": "Ebstein anomaly",
            "cop": 0,
            "choice_type": "single",
            "exp": "Egg on a string / egg on side appearance on chest X-ray is classic for TGA.",
            "subject_name": "Radiology",
            "topic_name": "CVS",
        },
    ),
    (
        "train",
        {
            "id": "q-missing-img-real",
            "question": "The specific anomaly shown in the following radiograph is:",
            "opa": "TGA",
            "opb": "TOF",
            "opc": "TAPVC",
            "opd": "CoA",
            "cop": 0,
            "choice_type": "single",
            "exp": "Classic finding.",
            "subject_name": "Radiology",
            "topic_name": "CVS",
        },
    ),
]


class TestPhase1Precision(unittest.TestCase):
    def test_html_cleaner_preserves_medical_inequalities(self) -> None:
        cleaned, was_c, had_img = clean_html_preserve_math(
            "<p>WBC &gt; 10<sup>6</sup> and lesion &lt;2 mm with CO<sub>2</sub></p>"
        )
        self.assertTrue(was_c)
        self.assertFalse(had_img)
        self.assertEqual(cleaned, "WBC > 10^6 and lesion <2 mm with CO2")

        _, _, had_img2 = clean_html_preserve_math("Identify <img src='x.png'> structure")
        self.assertTrue(had_img2)

    def test_inline_answer_verification(self) -> None:
        self.assertEqual(verify_inline_answer("Ans. (a) Because of X", "A")[0], "inline_verified")
        self.assertEqual(verify_inline_answer("Ans. is 'd' i.e., All of the above", "A")[0], "inline_conflict")
        self.assertEqual(verify_inline_answer("Answer is A, B, and C", "D")[0], "multi_answer_explanation")
        self.assertEqual(
            verify_inline_answer("Ans. is 'a' i.e., Foo; 'b' i.e., Bar", "D")[0],
            "multi_answer_explanation",
        )
        self.assertEqual(verify_inline_answer("Regular explanation without header.", "A")[0], "unverified")

    def test_phase1_build_precision(self) -> None:
        schema_path = Path(__file__).resolve().parent / "schema.sql"
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "medmcqa_p1.db"
            export_dir = Path(tmp) / "exports"
            stats = build_database(SAMPLE_ROWS, out_db=db_path, schema_path=schema_path, export_dir=export_dir)

            self.assertEqual(stats["inserted"], 8)
            self.assertEqual(stats["clean_questions"], 4)
            self.assertEqual(stats["clean_single_choice"], 4)
            self.assertEqual(stats["excluded_or_flagged"], 4)

            conn = sqlite3.connect(db_path)
            try:
                dup_row = conn.execute(
                    "SELECT is_clean, canonical_of FROM medmcqa_questions WHERE source_row_id = 'q-generic-1-dup'"
                ).fetchone()
                self.assertEqual(dup_row, (0, "medmcqa-q-generic-1"))

                gen2 = conn.execute(
                    "SELECT is_clean, canonical_of FROM medmcqa_questions WHERE source_row_id = 'q-generic-2'"
                ).fetchone()
                self.assertEqual(gen2, (1, None))

                rad_ok = conn.execute(
                    "SELECT is_clean FROM medmcqa_questions WHERE source_row_id = 'q-text-radiograph-ok'"
                ).fetchone()[0]
                self.assertEqual(rad_ok, 1)

                rad_bad = conn.execute(
                    "SELECT is_clean FROM medmcqa_questions WHERE source_row_id = 'q-missing-img-real'"
                ).fetchone()[0]
                self.assertEqual(rad_bad, 0)

                sb_count = conn.execute("SELECT COUNT(*) FROM v_medretica_single_best_clean").fetchone()[0]
                self.assertEqual(sb_count, 4)
            finally:
                conn.close()

            single_drafts = (export_dir / "medretica_single_best_drafts.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(single_drafts), 4)
            first = json.loads(single_drafts[0])
            self.assertEqual(first["answer_verification"], "inline_verified")
            self.assertIn("<2 days", first["stem"])
            self.assertIn("50,000/mm^3", first["stem"])


if __name__ == "__main__":
    unittest.main()
