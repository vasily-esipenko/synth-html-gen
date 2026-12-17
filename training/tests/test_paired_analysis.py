import unittest

import numpy as np

from paired_analysis import aggregate_metrics, bootstrap_weights, document_stats, families


class PairedAnalysisTest(unittest.TestCase):
    def test_ancestry_and_duplicate_links_merge_transitively(self):
        names = ['a', 'aa', 'b', 'bb', 'c']
        groups, links = families(names, [{'src': 'a', 'dst': 'aa'}, {'src': 'b', 'dst': 'bb'}],
                                {'a': 'same', 'aa': 'x', 'b': 'same', 'bb': 'y', 'c': 'z'})
        self.assertEqual(sorted(map(len, groups)), [1, 4])
        self.assertEqual(len(links), 3)

    def test_cluster_members_always_share_multiplicity(self):
        w, draws = bootstrap_weights([['a', 'aa'], ['b']], ['a', 'aa', 'b'], 50, 7)
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        again, _ = bootstrap_weights([['a', 'aa'], ['b']], ['a', 'aa', 'b'], 50, 7)
        np.testing.assert_array_equal(w, again)
        self.assertEqual(draws.shape, (50, 2))

    def test_target_exact_ignores_unknown_fields_and_empty_vs_absent(self):
        r = document_stats({'a': 'x', 'b': None}, {'a': 'x', 'weird': 'z'}, ['a', 'b'], ['a'])
        self.assertEqual(r['all_exact'], 1)
        self.assertEqual(r['extra_fp'], 1)
        self.assertEqual(r['critical_exact'], 1)

    def test_invalid_and_extra_known_row_fail_exact(self):
        self.assertEqual(document_stats({'a': 'x'}, None, ['a'], ['a'])['all_exact'], 0)
        r = document_stats({'items': [{'q': '1'}]}, {'items': [{'q': '1'}, {'q': '2'}]}, ['items[].q'], [])
        self.assertEqual(r['all_exact'], 0)
        self.assertEqual(r['counts'][0, 1], 1)

    def test_recomputed_corpus_f1_is_not_mean_document_f1(self):
        counts = np.array([[[[1, 0, 0]], [[0, 0, 9]]]])
        result = aggregate_metrics(np.ones((1, 2), dtype=int), counts, [[0, 0]], [[1, 0]], [[1, 0]], [[1, 1]], {})
        self.assertAlmostEqual(result['fixed_micro_f1'][0, 0], 2 / 11)
        self.assertNotEqual(result['fixed_micro_f1'][0, 0], .5)

    def test_repeated_documents_recompute_counts_and_identical_models_pair(self):
        one = np.array([[[1, 0, 0], [0, 1, 1]], [[0, 1, 1], [1, 0, 0]]])
        counts = np.stack([one, one])
        result = aggregate_metrics(np.array([[2, 0], [0, 2]]), counts,
                                   [[0, 0], [0, 0]], [[0, 0], [0, 0]], [[1, 0], [1, 0]], [[1, 1], [1, 1]], {})
        for value in result.values():
            np.testing.assert_array_equal(value[:, 0] - value[:, 1], [0, 0])
        self.assertEqual(result['critical_exact_rate'][0, 0], 1)
        self.assertEqual(result['critical_exact_rate'][1, 0], 0)

    def test_fixed_macro_keeps_absent_field_denominator(self):
        result = aggregate_metrics(np.ones((1, 1), dtype=int), np.array([[[[1, 0, 0], [0, 0, 0]]]]),
                                   [[0]], [[1]], [[1]], [[1]], {})
        self.assertEqual(result['fixed_macro_f1'][0, 0], .5)
        self.assertEqual(result['fixed_micro_f1'][0, 0], 1)


if __name__ == '__main__':
    unittest.main()
