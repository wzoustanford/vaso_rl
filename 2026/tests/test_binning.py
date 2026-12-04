"""Tests of the action binning, vaso.data.discretise_actions (user, 2026-12-04).

    ../venv/bin/python -m unittest tests.test_binning -v        (from 2026/)

Intended bins of norepinephrine (mcg/kg/min): [0, 0.1), [0.1, 0.2), [0.2, 0.3), [0.3, 0.4), [0.4, inf); each lower edge
belongs to the bin above it. action = 5 * vasopressin + bin, so 0-4 without vasopressin and 5-9 with it.
"""
import unittest

import numpy as np

from vaso import data

bin_of = lambda dose, vaso=0: int(data.discretise_actions(np.array([vaso]), np.array([dose], dtype=float))[0])


def legacy(vasopressin, norepinephrine):
    """The binning of the earlier papers' code (is_block_discrete.py, lines 280-292), copied."""
    edges = np.linspace(0, 0.5, 5 + 1)
    vp2 = np.clip(norepinephrine, 0, 0.5)
    idx = np.clip(np.digitize(vp2, edges) - 1, 0, len(edges) - 2)
    return vasopressin.astype(int) * 5 + idx


class Binning(unittest.TestCase):
    def test_bin_middles(self):
        self.assertEqual([bin_of(d) for d in (0.05, 0.15, 0.25, 0.35, 0.45)], [0, 1, 2, 3, 4])

    def test_zero_and_negative_doses_are_bin_0(self):
        self.assertEqual([bin_of(0.0), bin_of(-0.2)], [0, 0])

    def test_lower_edges_belong_to_the_bin_above(self):
        for dose, expected in ((0.1, 1), (0.2, 2), (0.3, 3), (0.4, 4)):
            with self.subTest(dose=dose):
                self.assertEqual(bin_of(dose), expected)

    def test_doses_just_below_an_edge(self):
        for dose, expected in ((0.0999, 0), (0.1999, 1), (0.2999, 2), (0.3999, 3)):
            with self.subTest(dose=dose):
                self.assertEqual(bin_of(dose), expected)

    def test_doses_at_or_above_the_cap_are_the_top_bin(self):
        self.assertEqual([bin_of(d) for d in (0.5, 0.5001, 0.75, 21.0)], [4, 4, 4, 4])

    def test_vasopressin_adds_five(self):
        self.assertEqual([bin_of(0.05, 1), bin_of(0.25, 1), bin_of(21.0, 1)], [5, 7, 9])

    def test_every_action_is_between_0_and_9(self):
        rng = np.random.default_rng(0)
        a = data.discretise_actions(rng.integers(0, 2, 10_000), rng.uniform(-1, 30, 10_000))
        self.assertTrue(((a >= 0) & (a < data.N_ACTIONS)).all())

    def test_same_as_the_earlier_papers_code_except_at_0_3(self):
        """The earlier code puts a dose of exactly 0.3 one bin lower (its 0.3 edge is 0.30000000000000004); nothing else differs."""
        rng = np.random.default_rng(1)
        doses = np.concatenate([rng.uniform(0, 1, 5_000), np.round(rng.uniform(0, 0.6, 5_000), 2), [0.1, 0.2, 0.3, 0.4, 0.5]])
        vaso = rng.integers(0, 2, len(doses))
        ours, theirs, at = data.discretise_actions(vaso, doses), legacy(vaso, doses), doses == 0.3
        np.testing.assert_array_equal(ours[~at], theirs[~at])
        np.testing.assert_array_equal(ours[at], theirs[at] + 1)

    def test_missing_dose_is_rejected(self):
        with self.assertRaises(ValueError):
            data.discretise_actions(np.array([0]), np.array([np.nan]))

    def test_vasopressin_other_than_0_or_1_is_rejected(self):
        with self.assertRaises(ValueError):
            data.discretise_actions(np.array([2]), np.array([0.05]))


if __name__ == "__main__":
    unittest.main()
