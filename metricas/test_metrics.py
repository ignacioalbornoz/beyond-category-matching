"""Synthetic analytic/permutation oracles, not independent review of real data."""
import itertools
import math
import unittest
from fractions import Fraction

from metrics import aggregates, complete_mean, rank_metrics, task_metrics


def enumerate_ties(scores, relevance, grades, ks):
    groups = [[i for i, s in enumerate(scores) if s == level] for level in sorted(set(scores), reverse=True)]
    output = []
    for orders in itertools.product(*(itertools.permutations(group) for group in groups)):
        ids = sum((list(order) for order in orders), [])
        y, gains = [relevance[i] for i in ids], [2 ** grades[i] - 1 for i in ids]
        p = sum(y)
        row = {'rr_expected': 1 / (y.index(1) + 1) if p else None,
               'r_precision_expected': sum(y[:p]) / p if p else None}
        for k in ks:
            ideal_b = sum(1 / math.log2(j + 2) for j in range(min(k, p)))
            ideal_g = sum(g / math.log2(j + 2) for j, g in enumerate(sorted(gains, reverse=True)[:k]))
            row.update({f'p@{k}': sum(y[:k]) / k,
                        f'recall@{k}': sum(y[:k]) / p if p else None,
                        f'hit@{k}_expected': float(any(y[:k])) if p else None,
                        f'ndcg@{k}_binary': sum(v / math.log2(j + 2) for j, v in enumerate(y[:k])) / ideal_b if ideal_b else None,
                        f'ndcg@{k}_graded': sum(g / math.log2(j + 2) for j, g in enumerate(gains[:k])) / ideal_g if ideal_g else None})
        output.append(row)
    return {m: sum(r[m] for r in output) / len(output) if output[0][m] is not None else None for m in output[0]}


class MetricTests(unittest.TestCase):
    def test_permutation_oracles_all_relevance_patterns(self):
        for scores in ([1, 1, 0, 0], [2, 1, 1, 1], [1, 1, 1, 1]):
            for bits in itertools.product((0, 1), repeat=4):
                grades = [3 if b else (i % 3) for i, b in enumerate(bits)]
                expected = enumerate_ties(scores, bits, grades, (1, 2, 3, 4))
                actual = rank_metrics(scores, list(bits), grades, (1, 2, 3, 4))['values']
                for metric, value in expected.items():
                    with self.subTest(scores=scores, bits=bits, metric=metric):
                        if value is None:
                            self.assertIsNone(actual[metric])
                        else:
                            self.assertAlmostEqual(actual[metric], value, places=13)

    def test_grouped_ap_is_not_mean_order_broken_ap(self):
        self.assertEqual(rank_metrics([1, 1], [1, 0], ks=(1, 2))['values']['ap_grouped'], .5)
        # The average of order-broken APs would be (1 + 1/2) / 2 = 3/4.
        self.assertNotEqual(.5, .75)

    def test_ap_independent_fraction_formula(self):
        scores, y = [9, 7, 7, 5, 5, 5], [0, 1, 0, 1, 1, 0]
        expected = sum(Fraction(sum(y[j] for j, t in enumerate(scores) if t >= score),
                                sum(t >= score for t in scores)) for i, score in enumerate(scores) if y[i]) / sum(y)
        self.assertAlmostEqual(rank_metrics(scores, y, ks=(1,))['values']['ap_grouped'], float(expected))

    def test_auc_pairwise_oracle(self):
        scores, y = [3, 2, 2, 1, 0], [1, 0, 1, 0, 1]
        pairs = [(scores[i], scores[j]) for i in range(5) for j in range(5) if y[i] and not y[j]]
        expected = sum((a > b) + .5 * (a == b) for a, b in pairs) / len(pairs)
        self.assertAlmostEqual(rank_metrics(scores, y, ks=(1,))['values']['roc_auc'], expected)

    def test_order_invariance_every_permutation(self):
        scores, y, grades = [2, 2, 1, 0, 0], [1, 0, 1, 0, 0], [3, 2, 3, 1, 0]
        original = rank_metrics(scores, y, grades, (1, 3, 5))
        for order in itertools.permutations(range(5)):
            actual = rank_metrics([scores[i] for i in order], [y[i] for i in order], [grades[i] for i in order], (1, 3, 5))
            self.assertEqual(actual, original)

    def test_empty_relevance_visible(self):
        result = rank_metrics([2, 1], [0, 0], ks=(1,))
        self.assertIsNone(result['values']['ap_grouped'])
        self.assertIn('ap_grouped', result['undefined'])
        self.assertIsNone(result['values']['recall@1'])
        self.assertIsNone(result['values']['hit@1_expected'])
        self.assertEqual(result['values']['p@1'], 0)
        self.assertEqual(result['n_positive'], 0)

    def test_all_positive_auc_undefined_only(self):
        result = rank_metrics([1, 1], [1, 1], ks=(1,))
        self.assertIsNone(result['values']['roc_auc'])
        self.assertEqual(result['values']['ap_grouped'], 1)
        self.assertEqual(result['values']['rr_expected'], 1)

    def test_category_and_pose_are_different_tasks(self):
        category = task_metrics([4, 3, 2, 1], [1, 2, 3, 0], 'category', [1, 2])
        pose = task_metrics([4, 3, 2, 1], [1, 2, 3, 0], 'object_pose', [1, 2])
        self.assertEqual(category['values']['ap_grouped'], 1)
        self.assertEqual(pose['values']['ap_grouped'], 1 / 3)
        self.assertEqual(pose['values']['roc_auc_within_category'], 0)
        self.assertNotEqual(pose['values']['ndcg@1_graded'], pose['values']['ndcg@1_binary'])

    def test_within_category_auc_undefined_visible(self):
        result = task_metrics([1, 0], [3, 0], 'object_pose', [1])
        self.assertIsNone(result['values']['roc_auc_within_category'])
        self.assertIn('roc_auc_within_category', result['undefined'])

    def test_no_silent_cutoff_clamping(self):
        with self.assertRaisesRegex(ValueError, 'cutoff'):
            rank_metrics([1, 0], [1, 0], ks=(5,))

    def test_invalid_vectors(self):
        for scores, relevance in [([], []), ([1], [1, 0]), ([float('nan')], [1]),
                                  ([float('inf')], [1]), ([10 ** 1000], [1]), ([True], [1]), ([1], [2]), ([1], [True])]:
            with self.subTest(scores=scores, relevance=relevance), self.assertRaises(ValueError):
                rank_metrics(scores, relevance, ks=(1,))

    def test_distinct_floats_not_rounded_to_tie(self):
        result = rank_metrics([1, 1 + 1e-12], [1, 0], ks=(1,))
        self.assertEqual(result['distinct_scores'], 2)
        self.assertEqual(result['values']['p@1'], 0)

    def test_no_silent_undefined_dropping(self):
        summary = complete_mean([1, None])
        self.assertIsNone(summary['mean'])
        self.assertEqual(summary['mean_defined_only_secondary'], 1)
        self.assertEqual(summary['n_defined'], 1)
        self.assertEqual(summary['n_total'], 2)

    def test_instance_weighting_not_query_weighting(self):
        rows = [{'instance_id': ident, 'category': cat, 'clip_id': cat, 'drawer_id': 'D',
                 'metrics': {'values': {'ap_grouped': value}}}
                for ident, cat, value in [('a', 'cat', 1), ('a', 'cat', 1), ('b', 'dog', 0)]]
        result = aggregates(rows)
        self.assertEqual(result['macro_instance_primary']['ap_grouped']['mean'], .5)
        self.assertEqual(result['query_mean_secondary']['ap_grouped']['mean'], 2 / 3)

    def test_large_all_tie_rr_formula(self):
        n = 3214
        result = rank_metrics([0] * n, [1] + [0] * (n - 1), ks=(1, 10))
        self.assertAlmostEqual(result['values']['rr_expected'], sum(1 / j for j in range(1, n + 1)) / n)
        self.assertAlmostEqual(result['values']['hit@10_expected'], 10 / n)


if __name__ == '__main__':
    unittest.main()
