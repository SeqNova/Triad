"""Regression checks for the numeric reports. No external packages required."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import reproduce as run


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run.calculate()

    def test_folds_are_matched_by_id(self):
        rows = [{"fold": k} for k in [4, 1, 3, 2, 0]]
        self.assertEqual([x["fold"] for x in run.by_fold(rows)[()]], list(range(5)))
        with self.assertRaises(ValueError):
            run.by_fold(rows[:-1] + [rows[1]])
        with self.assertRaises(ValueError):
            run.paired([0.1, 0.2, 0.3, 0.4])

    def test_holm_monotonicity(self):
        p = [0.04, 0.01, 0.011, 0.012]
        values = run.holm([dict(p_raw=x) for x in p])
        self.assertEqual([r["p_Holm"] for r in values], [0.04] * 4)

    def test_table2_coverage(self):
        usable = self.out["table2_available"]
        self.assertEqual(len(usable), 60)
        self.assertEqual(len(set((r["dataset"], r["protocol"], r["model"]) for r in usable)), 60)
        self.assertTrue(all(r["model"] not in ("Triad", "MML-DTI")
                            for r in usable if r["dataset"] != "DrugBank"
                            and r["protocol"] != "cold-drug"))

    def test_cold_drug(self):
        table = self.out["table3"]
        self.assertEqual(len(table), 104)
        self.assertEqual({r["metric"] for r in table if r["model"] == "DACMF-DTI"}, {"AUROC", "AUPRC"})
        match = next(r for r in table if r["dataset"] == "DrugBank"
                     and r["metric"] == "AUROC" and r["model"] == "Triad")
        self.assertAlmostEqual(match["mean"], 0.8636631815270908)
        self.assertAlmostEqual(match["sample_sd"], 0.013078544579440654)

    def test_drugbank_holm(self):
        p = [round(r["p_Holm"], 4) for r in self.out["table4"]]
        self.assertEqual(p[:4], [0.0002] * 4)
        self.assertEqual(p[4:8], [0.0007, 0.0002, 0.0000, 0.0001])
        self.assertEqual(p[8:], [0.1349, 0.0120, 0.0008, 0.0019])
        self.assertAlmostEqual(self.out["table4"][6]["p_Holm"], 1.9097053430096986e-5, places=12)

    def test_fusion_auroc(self):
        selected = [r for r in self.out["tableS2_exploratory"]
                    if r["comparator"] == "FusionDTI-CAN" and r["metric"] == "AUROC"]
        self.assertEqual(len(selected), 3)
        self.assertTrue(all(r["ci_low"] < 0 < r["ci_high"] for r in selected))
        self.assertEqual([round(selected[2][k], 9) for k in ("delta", "ci_low", "ci_high")],
                         [0.001928228, -0.002042525, 0.005898982])

    def test_ablation_and_transfer(self):
        self.assertEqual([round(r["p_Holm"], 4) for r in self.out["table6"]],
                         [0.4468, 0.0545, 0.3044, 0.0390, 0.4468, 0.0666, 0.1438, 0.0282])
        self.assertEqual([round(r["p_Holm"], 4) for r in self.out["table7"]],
                         [0.0011, 0.0053, 0.1422, 0.1422, 0.0808, 0.0011])
        table = {row["dataset"]: row for row in self.out["table7"]}
        self.assertEqual(self.out["figure7"], [table[k] for k in ("SNAP", "DRH", "Kinase")])
        self.assertEqual([round(r["p_Holm"], 4) for r in self.out["figure7"]],
                         [0.0011, 0.0053, 0.1422])

    def test_filtering(self):
        total = self.out["tableS3"][-1]
        self.assertEqual(list(total.values()), ["Total", 35022, 341, 102, 443, 34526, 0])
        self.assertEqual(self.out["overlap_summary"][1]["outside_test_sets"], 215)
        self.assertEqual([round(r["filtered"], 4) for r in self.out["tableS4"]
                          if r["model"] == "Triad"], [0.9167, 0.9175])

    def test_paired_sensitivity(self):
        table = self.out["tableS4"]
        keys = [(model, metric) for metric in ("AUROC", "AUPRC")
                for model in ("Triad", "DACMF-DTI", "DrugBAN", "BINDTI", "NFSA-DTI")]
        self.assertEqual([(r["model"], r["metric"]) for r in table], keys)
        self.assertEqual([r["folds_lower"] for r in table], [4, 3, 5, 5, 4, 5, 3, 5, 5, 3])
        self.assertTrue(all(r["n_folds"] == 5 for r in table))
        for i, expected in [(0, [-0.0023, -0.0065, 0.0020]),
                            (5, [-0.0041, -0.0088, 0.0005])]:
            self.assertEqual([round(table[i][k], 4)
                              for k in ("filtered_minus_original", "ci_low", "ci_high")], expected)
        self.assertEqual(round(table[0]["filtered"] - table[1]["filtered"], 4), 0.0425)
        self.assertGreater(table[8]["original"], table[9]["original"])
        self.assertLess(table[8]["filtered"], table[9]["filtered"])

    def test_decisions(self):
        self.assertEqual([round(r["mean"], 4) for r in self.out["tableS5"]],
                         [0.7966, 0.7979, 0.7871, 0.7921, 0.7947, 0.7734, 0.8265, 0.7990])

    def test_all_reports(self):
        expected = {"table1": 7, "table2_available": 60, "table3": 104, "table4": 12,
                    "table5": 30, "table6": 8, "table7": 6, "figure7": 3,
                    "tableS2": 18, "tableS2_exploratory": 12, "tableS3": 6, "tableS4": 10,
                    "tableS5": 8, "optimizer_exploratory": 2, "entropy_independent": 7,
                    "overlap_summary": 6}
        self.assertEqual({name: len(rows) for name, rows in self.out.items()}, expected)

    def test_export_and_overwrite_guard(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reports"
            run.save(self.out, path)
            self.assertEqual(len(list(path.glob("*.csv"))), len(self.out))
            with (path / "table4.csv").open(encoding="utf-8", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 12)
            with self.assertRaises(ValueError):
                run.save(self.out, path)


if __name__ == "__main__":
    unittest.main()
