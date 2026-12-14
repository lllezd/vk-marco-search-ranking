import json
import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments import (
    confirmed_gain,
    context_features,
    extra_passages,
    numeric_features,
    passage_features,
    plan_rereads,
    query_groups,
    query_term_features,
    save_extra,
    select_rereads,
    validation_quality,
)
from neural import select_passage
from number_context import constraints, context_values, extract_features, observed_numbers
from input_coverage import visible_text
from source_features import address_features, query_source, split_address, url_words
from term_sensitivity import erase_query_word
from solution import STATIC_NAMES, load_extra_features, validation_mask


def small_data():
    queries = {"q1": "school 4 x12", "q2": "plain query", "q3": "model 5"}
    qids = ["q1", "q1", "q2", "q2", "q3", "q3"]
    titles = ["school 4 x12", "school", "plain query", "", "model 5", "model"]
    bodies = ["school", "4", "", "query", "", "5"]
    vocabulary = sorted({term for text in queries.values() for term in text.split()})
    row_numbers, terms, title_tf, body_tf = [], [], [], []
    for row, qid in enumerate(qids):
        for term in set(queries[qid].split()):
            title_count, body_count = (
                titles[row].split().count(term),
                bodies[row].split().count(term),
            )
            if title_count or body_count:
                row_numbers.append(row)
                terms.append(vocabulary.index(term))
                title_tf.append(title_count)
                body_tf.append(body_count)
    data = {
        "query_ids": np.asarray(qids),
        "labels": np.asarray([3, 0, 2, 1, -1, -1]),
        "object_ids": np.arange(1, 7),
        "n_train": np.asarray(4),
        "match_rows": np.asarray(row_numbers),
        "match_terms": np.asarray(terms),
        "title_tf": np.asarray(title_tf),
        "body_tf": np.asarray(body_tf),
        "idf": np.ones(len(vocabulary)),
        "static": np.zeros((6, len(STATIC_NAMES))),
        "manifest": np.asarray(json.dumps({"version": 1, "files": {}})),
    }
    return data, queries


class ExperimentTests(unittest.TestCase):
    def test_query_erasure_preserves_document_and_special_tokens(self):
        text = "school 5 samara"
        tokens = [0, 11, 12, 13, 2, 2, 20, 21, 2]
        offsets = [(0, 0), (0, 6), (7, 8), (9, 15), (0, 0), (0, 0), (0, 6), (7, 8), (0, 0)]
        sequence = [None, 0, 0, 0, None, None, 1, 1, None]
        self.assertEqual(
            erase_query_word(text, "5", tokens, offsets, sequence), [0, 11, 13, 2, 2, 20, 21, 2]
        )
        self.assertIsNone(
            erase_query_word(
                "school",
                "school",
                [0, 11, 2, 2, 20, 2],
                [(0, 0), (0, 6), (0, 0), (0, 0), (0, 6), (0, 0)],
                [None, 0, None, None, 1, None],
            )
        )

    def test_source_features_separate_host_and_article_keywords(self):
        query = ([("bank", "bank", 1.0)], True)
        self.assertEqual(address_features("bank.ru/login", query), (1.0, 1.0, 1.0, 0.0))
        self.assertEqual(address_features("forum.ru/bank", query), (1.0, 1.0, 0.0, 1.0))
        self.assertEqual(address_features("forum.ru/?q=bank", query), (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(address_features("bank.ru", (query[0], False)), (1.0, 1.0, 0.0, 0.0))

    def test_source_features_decode_russian_addresses(self):
        words = url_words("%D1%88%D0%BA%D0%BE%D0%BB%D0%B0")
        self.assertNotIn("shkola", words)
        host, path = split_address("https://xn--e1afmkfd.xn--p1ai/%D1%88%D0%BA%D0%BE%D0%BB%D0%B0")
        self.assertIn("shkola", url_words(path))
        self.assertIn("primer", url_words(host))
        query = query_source(
            "школа официальный сайт", {"школа": 3.0, "официальный": 1.0, "сайт": 1.0}
        )
        values = address_features("shkola5.ru", query)
        self.assertAlmostEqual(values[1], 0.6)
        self.assertAlmostEqual(values[2], 0.6)

    def test_visible_text_respects_document_sequence_and_word_boundaries(self):
        offsets = [(0, 0), (0, 5), (0, 0), (0, 3), (4, 8), (0, 0)]
        sequence_ids = [None, 0, None, 1, 1, None]
        self.assertEqual(visible_text("red bluebird", offsets, sequence_ids), "red ")
        self.assertEqual(visible_text("red blue", offsets, sequence_ids), "red blue")
        self.assertEqual(visible_text("red blue", [(0, 3)], [0]), "")

    def test_number_context_separates_same_number_elsewhere(self):
        pairs = constraints("school 5 samara")
        self.assertEqual(pairs, [("school", "5")])
        correct = observed_numbers("school 5 in samara".split(), {"school"})
        misleading = observed_numbers("school 15 in samara rating out of 5".split(), {"school"})
        self.assertEqual(context_values(pairs, correct), (1.0, 0.0))
        self.assertEqual(context_values(pairs, misleading), (0.0, 1.0))
        self.assertEqual(context_values(pairs, {"school": set()}), (0.0, 0.0))

    def test_number_context_handles_models_and_comparisons(self):
        pairs = constraints("gadget x12")
        self.assertEqual(context_values(pairs, {"gadget": {"x13"}}), (0.0, 1.0))
        self.assertEqual(context_values(pairs, {"gadget": {"x12", "x13"}}), (1.0, 0.0))
        self.assertEqual(context_values(pairs, {"gadget": {"2020"}}), (0.0, 0.0))
        self.assertEqual(constraints("5 school"), [("school", "5")])
        self.assertEqual(constraints("school number 5"), [("school", "5")])
        self.assertEqual(constraints("plain query"), [])
        self.assertEqual(constraints("5"), [])

    def test_number_context_extraction_needs_no_labels(self):
        queries = {"a": "school 5", "b": "school 15", "c": "plain query"}
        data = {
            "query_ids": np.asarray(["a", "b", "c"]),
            "document_ids": np.asarray(["d1", "d1", "d2"]),
            "n_train": np.asarray(2),
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "vkmarco-docs.tsv").write_text(
                "d1\thttps://example.org\tschool 15\tschool 5\n"
                "d2\thttps://example.org\tplain\tquery\n",
                encoding="utf-8",
            )
            matrix, diagnostics = extract_features(path, data, queries)
        np.testing.assert_array_equal(matrix, [[0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0]])
        self.assertEqual(diagnostics["train_queries_with_constraints"], 2)

    def test_local_terms_distinguish_candidates_without_labels(self):
        data, queries = small_data()
        variants, diagnostics = query_term_features(data)
        vocabulary = sorted({term for text in queries.values() for term in text.split()})
        self.assertEqual(diagnostics["global_anchor_terms"][0], vocabulary.index("4"))
        self.assertEqual(diagnostics["local_anchor_terms"][0], vocabulary.index("x12"))
        np.testing.assert_array_equal(variants["global_anchor"][0][:2], [[1, 0], [0, 1]])
        np.testing.assert_array_equal(variants["local_anchor"][0][:2], [[1, 0], [0, 0]])
        np.testing.assert_array_equal(variants["local_coverage"][0][:2], [[1, 0], [0, 0]])
        np.testing.assert_array_equal(variants["local_coverage"][0][4:], np.zeros((2, 2)))
        data["labels"] = data["labels"][::-1]
        data["idf"] = np.r_[data["idf"], 1000000.0]
        repeated, _ = query_term_features(data)
        for name in variants:
            np.testing.assert_array_equal(variants[name][0], repeated[name][0])

    def test_local_terms_handle_no_matches(self):
        data, _ = small_data()
        for name in ("match_rows", "match_terms", "title_tf", "body_tf"):
            data[name] = data[name][:0]
        variants, diagnostics = query_term_features(data)
        for matrix, names in variants.values():
            np.testing.assert_array_equal(matrix, np.zeros((6, 2)))
        self.assertTrue((diagnostics["local_anchor_terms"] == -1).all())

    def test_confirmation_requires_repeated_positive_gain(self):
        candidate = {"bootstrap_low": 0.001}
        self.assertFalse(confirmed_gain(candidate, [{"delta": 0.001}]))
        self.assertTrue(confirmed_gain(candidate, [{"delta": 0.001}, {"delta": 0.002}]))
        self.assertFalse(confirmed_gain(candidate, [{"delta": 0.001}, {"delta": -0.0001}]))
        self.assertFalse(
            confirmed_gain({"bootstrap_low": -0.001}, [{"delta": 0.01}, {"delta": 0.01}])
        )
        self.assertTrue(
            confirmed_gain(
                candidate, [{"delta": 0.002}, {"delta": 0.002}, {"delta": 0.002}, {"delta": -0.001}]
            )
        )

    def test_validation_uses_requested_split(self):
        data, _ = small_data()
        original = validation_mask(data)
        seed = next(
            value
            for value in range(1, 100)
            if not np.array_equal(validation_mask(data, seed=value), original)
        )
        rows = np.flatnonzero(validation_mask(data, seed=seed))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "validation.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["ObjectId", "QueryId", "Label", "Score"])
                for row in rows:
                    writer.writerow(
                        [
                            int(data["object_ids"][row]),
                            data["query_ids"][row],
                            int(data["labels"][row]),
                            int(data["labels"][row]),
                        ]
                    )
            self.assertEqual(len(validation_quality(path, data, seed=seed)), 1)
            with self.assertRaises(ValueError):
                validation_quality(path, data)
            with ZipFile(path.parent / "validation_predictions.zip", "w") as archive:
                archive.write(path, path.name)
            path.unlink()
            self.assertEqual(len(validation_quality(path, data, seed=seed)), 1)

    def test_numeric_coverage_and_no_label_dependence(self):
        data, queries = small_data()
        matrix, names = numeric_features(data, queries)
        column = {name: matrix[:, i] for i, name in enumerate(names)}
        np.testing.assert_array_equal(column["numeric_query_terms"], [2, 2, 0, 0, 1, 1])
        np.testing.assert_array_equal(column["numeric_title_coverage"], [1, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(column["numeric_body_coverage"], [0, 0.5, 0, 0, 0, 1])
        np.testing.assert_array_equal(column["identifier_title_coverage"], [1, 0, 0, 0, 0, 0])
        data["labels"] = data["labels"][::-1]
        np.testing.assert_array_equal(numeric_features(data, queries)[0], matrix)

    def test_same_passage_as_baseline_and_new_evidence(self):
        body = "alpha alpha beta filler gamma filler beta beta beta"
        terms = ["alpha", "beta", "gamma"]
        idf = {"alpha": 2, "beta": 1, "gamma": 0.5}
        self.assertEqual(select_passage(body, terms, idf, 3), "alpha alpha beta")
        second, complement, old_coverage, new_coverage = extra_passages(body, terms, idf, 3)
        self.assertEqual(second, "beta beta beta")
        self.assertEqual(complement, "filler gamma filler")
        self.assertEqual(old_coverage, 0)
        self.assertGreater(new_coverage, 0)
        no_missing = extra_passages(body, ["alpha", "beta"], idf, 3)
        self.assertEqual(no_missing[0], no_missing[1])
        self.assertIsNone(extra_passages("short body", terms, idf, 3))

    def test_equal_budgets_in_train_validation_and_test(self):
        size = 24 * 12
        data = {
            "query_ids": np.repeat([f"q{i:02}" for i in range(24)], 12),
            "labels": np.zeros(size),
            "object_ids": np.arange(size),
            "n_train": np.asarray(20 * 12),
            "static": np.full((size, len(STATIC_NAMES)), 300),
        }
        groups = query_groups(data)
        scores = np.tile(np.arange(12, dtype=float), 24)
        uncertainty = {f"q{i:02}": float(i) for i in range(24)}
        uniform, adaptive, counts = select_rereads(data, scores, groups, uncertainty, 4)
        self.assertEqual(set(counts), {"train", "valid", "test"})
        self.assertTrue(all(value["uniform"] == value["adaptive"] for value in counts.values()))
        self.assertEqual(int(uniform.sum()), int(adaptive.sum()))
        self.assertFalse(np.array_equal(uniform, adaptive))
        _, random_mask, random_counts = select_rereads(
            data, scores, groups, uncertainty, 4, priority="random"
        )
        self.assertTrue(
            all(value["uniform"] == value["random"] for value in random_counts.values())
        )
        self.assertFalse(np.array_equal(random_mask, adaptive))
        np.testing.assert_array_equal(
            select_rereads(data, scores, groups, uncertainty, 4, priority="random")[1], random_mask
        )
        planned = plan_rereads(data, scores, groups, uncertainty, 4.5, 100000, 40)
        large_uniform, _, planned_random, small_masks, plan = planned
        self.assertEqual(plan["top_k"], 12)
        self.assertIsNotNone(planned_random)
        self.assertEqual(plan["small_top_k"], 4)
        self.assertTrue(all(not np.any(mask & ~large_uniform) for mask in small_masks.values()))
        short_plan = plan_rereads(data, scores, groups, uncertainty, 2, 100000, 40)
        self.assertEqual(short_plan[-1]["top_k"], 4)
        self.assertIsNone(short_plan[2])
        self.assertEqual(short_plan[3], {})
        data["labels"] = np.arange(size) % 4
        other = select_rereads(data, scores, groups, uncertainty, 4)
        np.testing.assert_array_equal(other[1], adaptive)
        np.testing.assert_array_equal(
            select_rereads(data, scores, groups, uncertainty, 4, priority="random")[1], random_mask
        )

    def test_relative_scores_use_only_their_own_query(self):
        data, _ = small_data()
        groups = query_groups(data)
        scores = np.asarray([3, 1, 4, 2, -1, -3], dtype=float)
        lexical = np.arange(6, dtype=float)
        matrix, _, _ = context_features(data, scores, lexical, groups)
        changed = scores.copy()
        changed[2:4] += 100
        other, _, _ = context_features(data, changed, lexical, groups)
        np.testing.assert_array_equal(matrix[:2], other[:2])
        np.testing.assert_array_equal(matrix[4:], other[4:])
        self.assertTrue(np.isfinite(matrix).all())

    def test_missing_extra_passages_do_not_make_nan_features(self):
        base = np.asarray([1, 2, 3], dtype=np.float32)
        arrays = {
            "uniform": np.asarray([True, False, False]),
            "adaptive": np.asarray([False, True, False]),
            "random": np.asarray([True, False, False]),
            "uniform_small": np.asarray([True, False, False]),
            "adaptive_small": np.asarray([False, True, False]),
            "has_second": np.asarray([True, True, False]),
            "bm25_score": np.asarray([4, np.nan, np.nan]),
            "complement_score": np.asarray([5, 6, np.nan]),
            "bm25_new_coverage": np.zeros(3),
            "complement_new_coverage": np.zeros(3),
        }
        matrix, _ = passage_features(base, arrays, "adaptive_complement")
        self.assertTrue(np.isfinite(matrix).all())
        np.testing.assert_array_equal(matrix[:, 0], [1, 6, 3])
        np.testing.assert_array_equal(matrix[:, 3], [0, 1, 0])
        for mode, expected in (
            ("random_complement", [5, 2, 3]),
            ("second_complement_small", [5, 2, 3]),
            ("adaptive_complement_small", [1, 6, 3]),
        ):
            matrix, _ = passage_features(base, arrays, mode)
            self.assertTrue(np.isfinite(matrix).all())
            np.testing.assert_array_equal(matrix[:, 0], expected)

    def test_extra_feature_cache_rejects_other_data(self):
        data, _ = small_data()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "extra.npz"
            save_extra(path, data, np.ones((6, 1)), ["new_feature"], "check", {})
            matrix, names, digest = load_extra_features(data, path)
            self.assertEqual(matrix.shape, (6, 1))
            self.assertEqual(names, ["new_feature"])
            self.assertEqual(len(digest), 64)
            save_extra(
                path, data, np.ones((6, 1)), ["new_feature"], "check", {"elapsed_seconds": 123}
            )
            self.assertEqual(load_extra_features(data, path)[2], digest)
            changed = data | {"manifest": np.asarray(json.dumps({"version": 2, "files": {}}))}
            with self.assertRaises(ValueError):
                load_extra_features(changed, path)


if __name__ == "__main__":
    unittest.main()
