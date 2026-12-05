import json
import unittest

from metrics import parse_prediction
from schema_metrics import inspect_raw_json, inspect_schema, score_records


def record(target, prediction, text=None):
    return {'file_name': 'test.jpg', 'target': target, 'prediction': prediction,
            'text': text if text is not None else json.dumps(prediction)}


class SchemaMetricsTest(unittest.TestCase):
    def test_extra_key_changes_legacy_macro_but_not_fixed_macro(self):
        rows = [record({'a': 'x', 'b': 'y'}, {'a': 'x', 'b': 'y', 'extra': 'z'})]
        r = score_records(rows, {'a': None, 'b': None})
        self.assertEqual(r['fixed_macro_f1'], 1)
        self.assertEqual(r['legacy_macro_f1'], 2 / 3)
        self.assertEqual(r['fixed_micro']['f1'], 1)
        self.assertEqual(r['micro_with_extra_nonempty_fp']['f1'], 4 / 5)

    def test_wrong_value_is_fp_and_fn(self):
        r = score_records([record({'a': 'x'}, {'a': 'wrong'})], {'a': None})
        self.assertEqual(r['fixed_micro'], {'tp': 0, 'fp': 1, 'fn': 1, 'precision': 0, 'recall': 0, 'f1': 0})

    def test_invalid_json_is_not_excluded(self):
        r = score_records([record({'a': 'x'}, None, 'not JSON'), record({'a': 'x'}, {'a': 'x'})], {'a': None})
        self.assertEqual(r['fixed_micro']['recall'], .5)
        self.assertEqual(r['legacy_json_valid_rate'], .5)
        self.assertEqual(r['strict_schema_valid_rate'], .5)

    def test_unknown_null_and_empty_objects_still_break_schema(self):
        r = score_records([record({'a': 'x'}, {'a': 'x', 'new': None, 'empty': {}})], {'a': None})
        self.assertEqual(r['unknown_keys']['occurrences'], 2)
        self.assertEqual(r['extra_nonempty_fp'], 0)
        self.assertEqual(r['legacy_macro_field_count'], 1)
        self.assertEqual(r['strict_schema_valid_rate'], 0)

    def test_array_occurrences_and_unknown_branch_leaves_are_distinct(self):
        target = {'items': [{'q': '1'}, {'q': '2'}]}
        guess = {'items': [{'q': '1', 'extra': {'a': 'x', 'b': 'y'}}, {'q': '2', 'extra': 'z'}]}
        r = score_records([record(target, guess)], {'items': [{'q': None}]})
        self.assertEqual(r['unknown_keys']['occurrences'], 2)
        self.assertEqual(r['unknown_keys']['distinct_types'], 1)
        self.assertEqual(r['extra_nonempty_fp'], 3)
        self.assertEqual(r['fixed_micro']['tp'], 2)
        self.assertEqual(r['fixed_field_count'], 1)

    def test_extra_rows_in_known_fields_are_fixed_fp(self):
        r = score_records([record({'items': [{'q': '1'}]}, {'items': [{'q': '1'}, {'q': '2'}]})], {'items': [{'q': None}]})
        self.assertEqual(r['fixed_micro']['fp'], 1)
        self.assertEqual(r['extra_nonempty_fp'], 0)
        self.assertEqual(r['strict_schema_valid_rate'], 1)

    def test_missing_and_wrong_types_are_schema_violations(self):
        e, u = inspect_schema({'a': 12}, {'a': None, 'b': None})
        self.assertEqual({x['kind'] for x in e}, {'missing', 'type'})
        self.assertEqual(u, [])
        e, u = inspect_schema({'a': {'weird': 'x'}}, {'a': None})
        self.assertEqual(u, ['a.weird'])

    def test_fences_preserve_historical_extraction_but_are_not_raw_json(self):
        text = '```json\n{"a":"x"}\n```'
        r = score_records([record({'a': 'x'}, parse_prediction(text), text)], {'a': None})
        self.assertEqual(r['legacy_json_valid_rate'], 1)
        self.assertEqual(r['schema_valid_after_legacy_parsing_rate'], 1)
        self.assertEqual(r['raw_json_syntax_valid_rate'], 0)
        self.assertEqual(r['strict_schema_valid_rate'], 0)
        self.assertEqual(r['markdown_fenced_documents'], 1)
        fenced = '```json\n{"a":"x","a":"x"}\n```'
        r = score_records([record({'a': 'x'}, parse_prediction(fenced), fenced)], {'a': None})
        self.assertEqual(r['documents_with_duplicate_names'], 1)

    def test_duplicate_names_and_nonfinite_values(self):
        raw = inspect_raw_json('{"a":"x","a":"x"}')
        self.assertTrue(raw['syntax_valid'])
        self.assertEqual(raw['duplicate_names'], ['a'])
        r = score_records([record({'a': 'x'}, {'a': 'x'}, '{"a":"x","a":"x"}')], {'a': None})
        self.assertEqual(r['strict_schema_valid_rate'], 0)
        self.assertFalse(inspect_raw_json('{"a":NaN}')['syntax_valid'])

    def test_empty_items_and_array_root(self):
        self.assertEqual(inspect_schema({'items': []}, {'items': [{'a': None}]}), ([], []))
        self.assertTrue(inspect_raw_json('[]')['syntax_valid'])
        self.assertFalse(inspect_raw_json('[]')['object_root'])


if __name__ == '__main__':
    unittest.main()
