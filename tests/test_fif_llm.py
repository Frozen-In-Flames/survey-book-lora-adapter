"""Tests for the Frozen In Flames LLM phase-one build.

Run:  .venv/bin/python -m pytest tests/ -q   (or unittest discover)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fif_llm import eligibility as el
from fif_llm.build_dataset import git_show, sha256_text

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset" / "v1"


class TestEligibility(unittest.TestCase):
    def test_eligible_set_is_exactly_the_four_clean_current_editions(self):
        got = {(e.slug, e.version) for e in el.eligible_editions()}
        self.assertEqual(
            got,
            {
                ("the-porch-light", "v0.1.0"),
                ("the-cold-room", "v0.2.1"),
                ("the-keeping-book", "v0.3.1"),
                ("the-keeping-table", "v0.4.0"),
            },
        )

    def test_gate_failing_current_editions_are_refused(self):
        for slug, version in [("the-day-book", "v0.5.0"), ("the-kept-hours", "v0.6.1")]:
            with self.assertRaises(el.IneligibleError) as ctx:
                el.require_edition(slug, version)
            self.assertIn("gate failures", str(ctx.exception))

    def test_superseded_and_excluded_are_refused(self):
        for slug, version in [
            ("the-cold-room", "v0.2.0"),
            ("the-keeping-book", "v0.3.0"),
            ("the-kept-hours", "v0.6.0"),
        ]:
            with self.assertRaises(el.IneligibleError):
                el.require_edition(slug, version)

    def test_flag_disagreement_is_ambiguous_and_excludes(self):
        e = el.Edition(
            book="Fake", slug="fake", genre="memoir", version="v9",
            status="current", directory="books/fake", commit="0" * 40,
            words=1, gate_failures=[], stored_flag=False,
        )
        self.assertFalse(e.eligible)
        self.assertIn("ambiguous", e.exclusion_reason)

    def test_all_stored_flags_agree_with_derivation_today(self):
        for e in el.load_editions():
            self.assertEqual(
                e.stored_flag, e.derived_eligible,
                f"{e.slug} {e.version}: corpus.json flag disagrees with derivation",
            )


class TestManifestIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((DATASET / "manifest.json").read_text())

    def test_edition_hashes_match_git_at_recorded_commit(self):
        for s in self.manifest["sources"]:
            if s["category"] != "edition":
                continue
            edition = el.require_edition(
                {"The Porch Light": "the-porch-light",
                 "The Cold Room": "the-cold-room",
                 "The Keeping Book": "the-keeping-book",
                 "The Keeping Table": "the-keeping-table"}[s["book"]],
                s["version"],
            )
            text = git_show(el.SOURCE_TREE, s["commit"], f"{edition.directory}/manuscript.md")
            self.assertEqual(sha256_text(text), s["manuscript_sha256"], s["book"])

    def test_totals_match_jsonl_files(self):
        sft = (DATASET / "sft.jsonl").read_text().strip().split("\n")
        plain = (DATASET / "plain.jsonl").read_text().strip().split("\n")
        self.assertEqual(len(sft), self.manifest["totals"]["sft_pairs"])
        self.assertEqual(len(plain), self.manifest["totals"]["plain_docs"])
        self.assertEqual(self.manifest["totals"]["sft_pairs"], 400)

    def test_no_ineligible_edition_text_in_dataset(self):
        sft = (DATASET / "sft.jsonl").read_text()
        for slug in ["the-day-book", "the-kept-hours"]:
            self.assertNotIn(slug, sft)
        excluded = json.loads((DATASET / "excluded.json").read_text())
        self.assertEqual(len(excluded), 5)
        for row in excluded:
            self.assertTrue(row["reason"])


class TestIncrementalAppend(unittest.TestCase):
    def test_next_version_naming(self):
        from fif_llm.append_edition import next_version
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "v1").mkdir()
            (root / "v1" / "manifest.json").write_text("{}")
            cur, nxt = next_version(root)
            self.assertEqual(cur.name, "v1")
            self.assertEqual(nxt.name, "v2")

    def test_append_refuses_the_next_devotional_until_it_clears(self):
        # v0.6.1 is the current devotional and it is gate-failing: the
        # append path must refuse it today, and will accept a future
        # corrected edition only when corpus.json derives it eligible.
        with self.assertRaises(el.IneligibleError):
            el.require_edition("the-kept-hours", "v0.6.1")

    def test_refresh_append_produces_larger_wellformed_version(self):
        # Full functional run of the append tool in a temporary root:
        # v1 copied in, refresh-framework produces v2 with a manifest,
        # tokenized sequences, and no fewer SFT pairs.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "dataset"
            root.mkdir()
            shutil_ok = subprocess.run(
                ["cp", "-r", str(DATASET), str(root / "v1")], check=True
            )
            out = subprocess.run(
                [sys.executable, "-m", "fif_llm.append_edition",
                 "--refresh-framework", "--dataset-root", str(root),
                 "--tokenizer", str(ROOT / "tokenizer")],
                capture_output=True, text=True, cwd=str(ROOT),
                env={**os.environ, "PYTHONPATH": str(ROOT)},
            )
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            v2 = root / "v2"
            self.assertTrue((v2 / "manifest.json").exists())
            self.assertTrue((v2 / "sequences.npz").exists())
            m1 = json.loads((root / "v1" / "manifest.json").read_text())
            m2 = json.loads((v2 / "manifest.json").read_text())
            self.assertGreaterEqual(
                m2["totals"]["sft_pairs"], m1["totals"]["sft_pairs"]
            )


if __name__ == "__main__":
    unittest.main()
