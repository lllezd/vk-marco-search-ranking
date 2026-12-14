import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from catboost import CatBoostRanker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import mean_ndcg, ndcg_at_k
from neural import load_scores, save_scores, select_passage
from solution import (
    data_manifest,
    load_extra_features,
    neural_signature,
    predict_ranker,
    prepare_features,
    ranking_features,
    read_pairs,
    tokenize,
    validation_mask,
)
from train import ranking_pool
from url_features import (
    address_coverage,
    prepare_url_features,
    split_address,
    url_words,
    weighted_query,
)


class MetricTests(unittest.TestCase):
    def test_gain_discount_and_id_tie(self):
        expected = (3 + 7 / math.log2(3)) / (7 + 3 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k([3, 2, 0], [1, 1, 0], [20, 10, 30]), expected)
        self.assertEqual(ndcg_at_k([3, 2, 0], [1, 1, 0], [10, 20, 30]), 1)
        self.assertEqual(ndcg_at_k([0, 0], [0, 1]), 0)

    def test_equal_query_weight_and_invalid_input(self):
        self.assertEqual(mean_ndcg([3, 0, 3], [0, 1, 1], ["a", "a", "b"], k=1), 0.5)
        for labels, scores, ids in (
            ([4], [1], [1]),
            ([3], [np.nan], [1]),
            ([3, 1], [1, 0], [1, 1]),
        ):
            with self.assertRaises(ValueError):
                ndcg_at_k(labels, scores, ids)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data_dir = self.root / "raw"
        self.data_dir.mkdir()
        files = {
            "vkmarco-doctrain-queries.tsv": "q1\tcat dog\nq2\tdog\nq3\tcat\n",
            "vkmarco-doceval-queries.tsv": "test\tcat\n",
            "vkmarco-doctrain-qrels.tsv": "q1 0 1 3\nq1 0 2 0\nq2 0 1 1\nq2 0 2 3\nq3 0 1 3\n",
            "objects.csv": "ObjectId,QueryId,DocumentId\n9,test,2\n3,test,1\n",
            "sample_submission.csv": "ObjectId,Score\n9,0\n3,0\n",
            "vkmarco-docs.tsv": "1\thttps://cat.ru/cat_dog\tcat\tdog cat\n"
            "2\thttps://dog.ru/\tdog\tdog\n"
            "3\thttps://unused.ru/\tcat\tcat cat\n",
        }
        for name, value in files.items():
            (self.data_dir / name).write_text(value, encoding="utf-8")
        self.data = prepare_features(self.data_dir, self.root / "text.npz")

    def tearDown(self):
        self.temp.cleanup()

    def test_full_corpus_statistics_and_mapping(self):
        data = self.data
        self.assertEqual(int(data["n_documents"]), 3)
        self.assertEqual(int(data["n_train"]), 5)
        self.assertEqual(data["object_ids"].tolist(), [1, 2, 3, 4, 5, 9, 3])
        self.assertEqual(data["labels"].tolist(), [3, 0, 1, 3, 3, -1, -1])
        # Неиспользуемый кандидатами документ 3 всё равно участвует в DF и средних длинах.
        np.testing.assert_allclose(data["idf"], [math.log1p(1.5 / 2.5)] * 2)
        self.assertAlmostEqual(float(data["average_body_length"]), 5 / 3)
        x, names = ranking_features(data)
        self.assertEqual(x.shape, (7, 24))
        changed = dict(data, labels=np.zeros(7, dtype=np.int8))
        np.testing.assert_array_equal(x, ranking_features(changed)[0])
        self.assertNotIn("Label", names)

    def test_query_split_pool_and_duplicate_rejection(self):
        data = self.data
        mask = validation_mask(data, seed=42)
        train_q = set(data["query_ids"][:5][~mask])
        valid_q = set(data["query_ids"][:5][mask])
        self.assertFalse(train_q & valid_q)
        x, names = ranking_features(data)
        pool, rows = ranking_pool(data, x, names, np.flatnonzero(~mask))
        self.assertTrue((rows < 5).all())
        self.assertTrue((np.asarray(pool.get_label()) >= 0).all())
        objects = self.data_dir / "objects.csv"
        objects.write_text("ObjectId,QueryId,DocumentId\n1,test,1\n1,test,2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate test ObjectId"):
            read_pairs(self.data_dir)

    def test_url_from_raw_and_partial_neural_inference(self):
        data = self.data
        extra = self.root / "url.npz"
        matrix = prepare_url_features(self.data_dir, data, extra)
        self.assertEqual(matrix.shape, (7, 1))
        self.assertEqual(matrix[5, 0], 0)
        self.assertEqual(matrix[6, 0], 1)
        scores_file = self.root / "neural.npz"
        manifest = {
            "version": 1,
            "data": data_manifest(self.data_dir),
            "model_sha256": "test",
            "max_length": 512,
            "passage_words": 200,
            "model_files": {},
        }
        save_scores(scores_file, np.arange(7, dtype=np.float32), manifest)
        features, names = ranking_features(data, scores_file, extra_features_file=extra)
        _, _, extra_sig = load_extra_features(data, extra)
        model = CatBoostRanker(
            iterations=2,
            depth=2,
            loss_function="YetiRank",
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
            metadata={
                "neural_signature": json.dumps(neural_signature(manifest)),
                "extra_signature": extra_sig,
            },
        )
        pool, _ = ranking_pool(data, features, names, np.arange(5))
        model.fit(pool)
        path = self.root / "ranker.cbm"
        model.save_model(str(path))
        values = np.arange(7, dtype=np.float32)
        values[:5] = np.nan
        save_scores(scores_file, values, manifest)
        actual = predict_ranker(data, path, scores_file, extra)
        np.testing.assert_array_equal(actual, model.predict(features[5:]))
        save_scores(scores_file, values, manifest | {"model_sha256": "wrong"})
        with self.assertRaisesRegex(ValueError, "Neural score settings differ"):
            predict_ranker(data, path, scores_file, extra)


class NormalizationTests(unittest.TestCase):
    def test_unicode_url_terms_and_denominator(self):
        self.assertEqual(tokenize("Й Ё кот\u0301"), ["й", "е", "кот"])
        host, path = split_address("https://xn--e1afmkfd.xn--p1ai/%D0%BA%D0%BE%D1%82?dog=1#dog")
        self.assertEqual(host, "пример.рф")
        self.assertEqual(path, "/кот")
        self.assertTrue({"cnel4713", "cnel", "4713"} <= url_words("cnel4713"))
        weighted = weighted_query("кот в", {"кот": 2.0, "в": 1.0})
        self.assertAlmostEqual(address_coverage("https://kot.ru/", weighted), 2 / 3)
        self.assertEqual(address_coverage("https://example.ru/?кот=1", weighted), 0)

    def test_passage_selection_and_first_tie(self):
        self.assertEqual(select_passage("a a dog dog", ["dog"], {"dog": 1}, 2), "dog dog")
        self.assertEqual(select_passage("a a b b", ["cat"], {"cat": 1}, 2), "a a")

    def test_model_mtime_does_not_invalidate_identical_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.npz"
            manifest = {
                "version": 1,
                "data": {},
                "model_sha256": "same",
                "max_length": 512,
                "passage_words": 200,
                "model_files": {"a": {"mtime_ns": 1}},
            }
            save_scores(path, np.asarray([1.0], dtype=np.float32), manifest)
            changed_time = manifest | {"model_files": {"a": {"mtime_ns": 999}}}
            np.testing.assert_array_equal(load_scores(path, changed_time, 1), [1.0])
            with self.assertRaises(ValueError):
                load_scores(path, changed_time | {"model_sha256": "different"}, 1)


if __name__ == "__main__":
    unittest.main()
