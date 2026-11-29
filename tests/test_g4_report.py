"""g4_report writes its findings as UTF-8 on every platform and reproduces the committed text."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import g4_report

TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
INPUTS = ("g4_primary_decisions.csv", "g4_pseudo_cutoffs.csv", "g4_zone_coverage.csv", "g4_contrasts.csv",
          "g4_completion_metadata.json")


class ReportTest(unittest.TestCase):
    def test_findings_are_utf8_and_match_the_committed_file(self):
        with tempfile.TemporaryDirectory() as t:
            tables, figures = Path(t) / "tables", Path(t) / "figures"
            tables.mkdir()
            for name in INPUTS:
                (tables / name).write_bytes((TABLES / name).read_bytes())
            g4_report.render(tables, figures)
            text = (tables / "g4_findings.txt").read_text(encoding="utf-8")
        self.assertIn("—", text)
        committed = (TABLES / "g4_findings.txt").read_text(encoding="utf-8")
        self.assertEqual(text.replace("\r\n", "\n"), committed.replace("\r\n", "\n"))


if __name__ == "__main__":
    unittest.main()
