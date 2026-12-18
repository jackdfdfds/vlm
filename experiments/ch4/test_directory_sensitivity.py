"""Test isolation of matched original prompts, lengths and labels."""
import unittest

import numpy as np

from experiments.ch4 import directory_sensitivity as sensitivity


class SensitivityTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(dataset="TabMWP", formatted=[0]*7, truncated=[True]+[False]*6),
            dict(dataset="TextVQA", formatted=[0]*7, truncated=[False]*7)]
        self.cells = {
            "legacy_64": dict(formatted=np.zeros((1, 7), int), truncated=np.eye(1, 7, dtype=bool)),
            "legacy_128": dict(formatted=np.eye(1, 7, dtype=int), truncated=np.zeros((1, 7), bool)),
            "number_128": dict(formatted=np.ones((1, 7), int), truncated=np.zeros((1, 7), bool))}

    def test_cap_isolation(self):
        y, cut = sensitivity.assemble(self.rows, self.cells, 128)
        self.assertEqual(y.sum(), 1)
        self.assertEqual(y[0, 0], 1)
        self.assertFalse(cut.any())
        y, cut = sensitivity.assemble(self.rows, self.cells, 64)
        self.assertEqual((y.sum(), cut.sum()), (0, 1))
        with self.assertRaises(ValueError):
            sensitivity.assemble(self.rows, self.cells, 100)

    def test_eos_and_coverage(self):
        self.cells["legacy_128"]["formatted"][0, 2] = 1
        with self.assertRaisesRegex(ValueError, "completed response"):
            sensitivity.assemble(self.rows, self.cells, 128)
        self.rows[1]["truncated"][-1] = True
        with self.assertRaisesRegex(ValueError, "non-table"):
            sensitivity.assemble(self.rows, self.cells, 64)

    def test_endpoint_view_is_separate(self):
        agreement = sensitivity.report.ENDINGS.index("agree_correct")
        cell = self.cells["legacy_128"]
        cell["ending"] = np.array([[0, agreement, 0, 0, 0, 0, 0]])
        y, _ = sensitivity.endpoint_view(self.rows, self.cells)
        self.assertEqual(y.sum(), 2)
        self.assertEqual(cell["formatted"].sum(), 1)
        cell["ending"][0, 0], cell["truncated"][0, 0], cell["formatted"][0, 0] = agreement, 1, 0
        with self.assertRaisesRegex(ValueError, "censored"):
            sensitivity.endpoint_view(self.rows, self.cells)

    def test_same_size_tables_cannot_exchange_pages_under_peak(self):
        rows = [dict(dataset="TabMWP", image=i) for i in range(20)]
        k = np.tile([2, 3, 4, 6], (20, 1))
        result = sensitivity.table_space(rows, k, k*2048)
        for row in result.values():
            self.assertEqual(row["flexible_questions"], 0)

    def test_anchor_and_reversals(self):
        a = np.eye(3)
        y = np.array([[1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 0, 0]])
        out = sensitivity.predict(a, a, y)
        self.assertTrue((out[sensitivity.RESCUE][:, :, 1] == 0).all())
        self.assertTrue((out[sensitivity.RESCUE][:, :, 0] < 0).all())
        self.assertTrue((out[sensitivity.D2] > 0).all())


if __name__ == "__main__":
    unittest.main()
