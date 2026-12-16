"""CPU checks for the untimed on-device replay controls."""
import unittest

import numpy as np

from experiments.ch4.mask_replay import agreement, check_visibility, page_agreement


def schedule():
    return [(t, i, np.array([[0, 1], [3, 2]]))
            for t in (0, 20) for i in (4, 12, 20, 28)]


class MaskReplayTests(unittest.TestCase):
    def test_predictions_exclude_prefill_and_use_one_based_steps(self):
        a = np.zeros((23, 3), dtype=int)
        b = a.copy()
        b[20:, 0] = 1
        b[1, 2] = 1
        result = agreement(a, b)
        self.assertEqual(result["first_difference"], [20, None, 1])
        self.assertEqual(result["predictions"], 66)
        self.assertEqual(result["identical"], 62)
        self.assertEqual(result["identical_by_request"], [19, 22, 21])
        self.assertEqual(result["refresh_predictions"], 3)
        self.assertEqual(result["identical_at_refresh"], 2)
        b[0, 0] = 1
        for invalid in (b, a[:19], a[:, :0], a[:, 0]):
            with self.assertRaises(ValueError):
                agreement(a, invalid)
        with self.assertRaises(ValueError):
            agreement(a[:, :0], a[:, :0])

    def test_overlap_excludes_initial_sets_and_ignores_slot_order(self):
        flipped = [(t, i, p[:, ::-1]) for t, i, p in schedule()]
        flipped[-1][2][1, 0] = 0
        result = page_agreement(schedule(), flipped, 35, 4)
        self.assertEqual(result, dict(head_sets=8, identical_head_sets=7, page_slots=16,
                                      common_pages=15, overlap=15/16))

    def test_bad_page_history(self):
        for item in [(19, 28, np.array([[1, 0], [2, 3]])),
                     (20, 12, np.array([[1, 0], [2, 3]])),
                     (20, 28, np.array([[0, 0], [2, 3]])),
                     (20, 28, np.array([[0, 1], [4, 3]])),
                     (20, 28, np.array([[0, 1], [-1, 3]])),
                     (20, 28, np.array([[0., 1.], [2., 3.]])),
                     (20, 28, np.array([[0, 1]]))]:
            with self.assertRaises(ValueError):
                page_agreement(schedule(), schedule()[:-1]+[item], 20, 4)
        left = schedule()
        left[0][2][0, 0] = 3
        with self.assertRaises(ValueError):
            page_agreement(left, schedule(), 20, 4)
        for steps in (19, 40):
            with self.assertRaises(ValueError):
                page_agreement(schedule(), schedule(), steps, 4)

    def test_visibility_checks_text_anchors_and_page_tokens_per_head(self):
        index = np.array([1, 2, 4, 5, 6, 7, 9, 10])
        selected = np.array([[1], [0]])
        mask = np.ones((1, 2, 15), dtype=bool)
        mask[0, 0, index[:4]] = False
        mask[0, 1, index[4:]] = False
        check_visibility(mask, index, selected)
        for pos in (0, 1, 9, 14):
            broken = mask.copy()
            broken[0, 0, pos] ^= True
            with self.assertRaises(AssertionError):
                check_visibility(broken, index, selected)
