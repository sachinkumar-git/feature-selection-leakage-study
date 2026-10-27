"""Checks that conference_paper.tex matches the saved results and is complete.

The manuscript embeds number macros and tables generated from the saved
results. These tests regenerate them from ``results/core`` and
``results/consensus`` and require the manuscript to contain them verbatim,
so a changed result cannot silently disagree with the paper. They also check
the structure a LaTeX build depends on (labels, citations, macros, figures,
environments), since no TeX engine runs in CI.
"""

import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path, PureWindowsPath

import pandas as pd

from helpers import ROOT, file_hash
import analyze_consensus_results as consensus
import analyze_core_results as core

PAPER = ROOT / "conference_paper.tex"
CORE = ROOT / "results" / "core"
CONSENSUS = ROOT / "results" / "consensus"


# The manuscript is a private local file (git-ignored); without it these
# checks are skipped rather than failed.
@unittest.skipUnless(PAPER.exists(), "local manuscript conference_paper.tex not present")
class ConferencePaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PAPER.read_text(encoding="utf-8").replace("\r\n", "\n")

    def test_core_macros_and_tables_match_saved_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            core.write_latex(
                pd.read_csv(CORE / "core_performance_summary.csv"),
                pd.read_csv(CORE / "core_paired_contrasts.csv"),
                pd.read_csv(CORE / "core_stability_summary.csv"),
                pd.read_csv(CORE / "core_selection_consistency.csv"),
                Path(tmp),
            )
            for name in ("table_performance", "table_leakage", "table_stability"):
                fragment = (Path(tmp) / f"{name}.tex").read_text(encoding="utf-8")
                self.assertIn(fragment.rstrip("\n"), self.text, name)
            macros = (Path(tmp) / "numbers.tex").read_text(encoding="utf-8")
        for line in macros.splitlines()[1:]:
            self.assertIn(line, self.text)

    def test_consensus_macros_and_table_match_saved_results(self):
        config = json.loads(
            (ROOT / "configs" / "consensus_experiment_config.json").read_text(
                encoding="utf-8"))
        fragments = consensus.latex_fragments(
            pd.read_csv(CONSENSUS / "consensus_performance_summary.csv"),
            pd.read_csv(CONSENSUS / "consensus_paired_differences.csv"),
            pd.read_csv(CONSENSUS / "consensus_stability_outer.csv"),
            config,
        )
        self.assertIn(fragments["table"], self.text)
        for line in fragments["macros"].splitlines():
            self.assertIn(line, self.text)

    def test_figures_are_the_recorded_core_figures(self):
        recorded = {}
        steps = json.loads((CORE / "steps.json").read_text(encoding="utf-8"))
        for relative, digest in steps["analysis"]["outputs"].items():
            recorded[PureWindowsPath(relative).name] = digest
        names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", self.text)
        self.assertEqual(len(names), 3)
        for name in names:
            path = ROOT / "figures" / name
            self.assertTrue(path.is_file(), name)
            self.assertEqual(file_hash(path), recorded[name], name)

    def test_references_citations_and_macros_resolve(self):
        labels = set(re.findall(r"\\label\{([^}]+)\}", self.text))
        for ref in re.findall(r"\\ref\{([^}]+)\}", self.text):
            self.assertIn(ref, labels)
        bibitems = re.findall(r"\\bibitem\{([^}]+)\}", self.text)
        self.assertEqual(len(bibitems), len(set(bibitems)))
        cited = {key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", self.text)
                 for key in group.split(",")}
        self.assertEqual(cited, set(bibitems))
        defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", self.text))
        used = set(re.findall(r"\\((?:Leak|Sel|Perf|Stab|Overlap|Cons)[A-Za-z]+)",
                              self.text))
        self.assertLessEqual(used, defined)
        self.assertNotIn("\\input", self.text)

    def test_environments_and_braces_are_balanced(self):
        body = re.sub(r"(?<!\\)%.*", "", self.text)
        body = body.replace("\\{", "").replace("\\}", "")
        self.assertEqual(body.count("{"), body.count("}"))
        begins = Counter(re.findall(r"\\begin\{([^}]+)\}", body))
        ends = Counter(re.findall(r"\\end\{([^}]+)\}", body))
        self.assertEqual(begins, ends)


if __name__ == "__main__":
    unittest.main()
