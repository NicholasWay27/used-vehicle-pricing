import csv
import unittest

import numpy as np

from prepare import split, verify
from pricing import ROOT, read_totals, report


class PricingTests(unittest.TestCase):
    def test_published_scores(self):
        totals = read_totals(ROOT / "fold_totals.csv")
        with (ROOT / "scores.csv").open(encoding="utf-8") as handle:
            self.assertEqual(report(totals), list(csv.reader(handle)))
        self.assertEqual(totals[:, 0, 0].sum(), 596)

    def test_aggregate_scores_against_row_predictions(self):
        rng = np.random.default_rng(11)
        folds = []
        for n in [120, 120, 120, 118, 118]:
            year = rng.integers(0, 18, n)
            miles = rng.uniform(1, 160, n)
            city = np.arange(n) % 2
            price = 35 - year - 0.07 * miles + rng.normal(size=n)
            folds.append(np.column_stack([np.ones(n), year, miles, city,
                                          year * miles, city * miles, price]))
        verify(folds, np.stack([x.T @ x for x in folds]))

    def test_remove_both_sides_of_matches(self):
        def market(city, values):
            return [(1, 1, m, city, m, city * m, 10) for m in values]

        folds, pairs = split(market(1, range(300)), market(0, range(298, 598)))
        self.assertEqual([len(x) for x in folds], [120, 120, 120, 118, 118])
        self.assertEqual([len(x) for x in pairs], [2, 2])
        self.assertFalse(set(np.concatenate(folds)[:, 2]) & {298, 299})

    def test_unexpected_overlap_stops_build(self):
        with self.assertRaises(ValueError):
            split([], [])
