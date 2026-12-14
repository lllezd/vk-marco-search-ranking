#!/usr/bin/env python
"""Признаки пары запрос-документ и предсказание сохранённого ранжировщика."""

import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluate import ndcg_per_query


WORD_RE = re.compile(r"\w+")
ACCENTS = {ord("\u0300"): None, ord("\u0301"): None}
CACHE_VERSION = 1
ROOT = Path(__file__).resolve().parent
DATA_FILES = (
    "vkmarco-docs.tsv",
    "vkmarco-doctrain-queries.tsv",
    "vkmarco-doctrain-qrels.tsv",
    "vkmarco-doceval-queries.tsv",
    "objects.csv",
    "sample_submission.csv",
)
STATIC_NAMES = (
    "query_length",
    "query_unique_terms",
    "title_length",
    "body_length",
    "title_characters",
    "body_characters",
    "url_characters",
    "title_phrase",
    "body_phrase",
    "title_proximity",
    "body_proximity",
    "title_window_density",
    "body_window_density",
    "title_first_match",
    "body_first_match",
)


def tokenize(text):
    """Нормализация из семинара 5"""
    text = unicodedata.normalize("NFD", text.lower()).translate(ACCENTS)
    text = unicodedata.normalize("NFC", text).replace("ё", "е")
    return WORD_RE.findall(text)


def read_queries(path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            query_id, text = line.rstrip("\r\n").split("\t", 1)
            if query_id in result:
                raise ValueError(f"Duplicate QueryId in {path.name}: {query_id}")
            result[query_id] = tokenize(text)
    return result


def read_pairs(data_dir):
    train_queries = read_queries(data_dir / "vkmarco-doctrain-queries.tsv")
    test_queries = read_queries(data_dir / "vkmarco-doceval-queries.tsv")
    if train_queries.keys() & test_queries.keys():
        raise ValueError("Training and test QueryId overlap")
    queries = train_queries | test_queries
    rows = []
    with (data_dir / "vkmarco-doctrain-qrels.tsv").open(encoding="utf-8") as stream:
        for object_id, line in enumerate(stream, 1):
            query_id, marker, document_id, label = line.split()
            if query_id not in train_queries or marker != "0" or int(label) not in range(4):
                raise ValueError(f"Invalid qrel line: {object_id}")
            # В qrels нет ObjectId. Для равных скоров сохраняем порядок строк.
            rows.append((query_id, document_id, int(label), object_id))
    n_train = len(rows)
    with (data_dir / "objects.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ObjectId", "QueryId", "DocumentId"]:
            raise ValueError("Unexpected objects.csv columns")
        for row in reader:
            if row["QueryId"] not in test_queries:
                raise ValueError(f"Unknown test QueryId: {row['QueryId']}")
            rows.append((row["QueryId"], row["DocumentId"], -1, int(row["ObjectId"])))
    if not n_train or n_train == len(rows):
        raise ValueError("Both training and test pairs are required")
    if len({(row[0], row[1]) for row in rows}) != len(rows):
        raise ValueError("Duplicate query-document pair")
    test_ids = [row[3] for row in rows[n_train:]]
    if len(set(test_ids)) != len(test_ids):
        raise ValueError("Duplicate test ObjectId")
    return queries, rows, n_train


def word_positions(tokens, needed_terms):
    positions = {term: [] for term in needed_terms}
    for position, term in enumerate(tokens):
        if term in positions:
            positions[term].append(position)
    return positions


def positional_features(tokens, query, positions):
    """Фраза, ближайшая пара и покрывающее окно"""
    terms = set(query)
    matches = sorted((position, term) for term in terms for position in positions.get(term, []))
    if not matches:
        return 0.0, 0.0, 0.0, 0.0

    phrase = any(
        tokens[start : start + len(query)] == query for start in positions.get(query[0], [])
    )
    gaps = [right[0] - left[0] for left, right in zip(matches, matches[1:]) if left[1] != right[1]]
    proximity = 1.0 / min(gaps) if gaps else 0.0

    min_window = len(tokens) + 1
    counts = defaultdict(int)
    left = 0
    for right, (position, term) in enumerate(matches):
        counts[term] += 1
        while len(counts) == len(terms):
            min_window = min(min_window, position - matches[left][0] + 1)
            left_term = matches[left][1]
            counts[left_term] -= 1
            if counts[left_term] == 0:
                del counts[left_term]
            left += 1
    density = len(terms) / min_window if min_window <= len(tokens) else 0.0
    return float(phrase), proximity, density, matches[0][0] / max(len(tokens), 1)


def data_manifest(data_dir):
    return {
        "version": CACHE_VERSION,
        "files": {
            name: {
                "size": (data_dir / name).stat().st_size,
                "mtime_ns": (data_dir / name).stat().st_mtime_ns,
            }
            for name in DATA_FILES
        },
    }


def prepare_features(data_dir, cache_file):
    """Один проход по корпусу; храним частоты только слов запросов."""
    started = perf_counter()
    queries, rows, n_train = read_pairs(data_dir)
    query_terms = {query_id: sorted(set(tokens)) for query_id, tokens in queries.items()}
    vocabulary = {
        term: column
        for column, term in enumerate(
            sorted({term for terms in query_terms.values() for term in terms})
        )
    }
    candidates = defaultdict(list)
    for row_number, (_, document_id, _, _) in enumerate(rows):
        candidates[document_id].append(row_number)

    static = np.zeros((len(rows), len(STATIC_NAMES)), dtype=np.float32)
    document_frequency = np.zeros(len(vocabulary), dtype=np.int64)
    match_rows, match_terms = array("i"), array("i")
    title_tf, body_tf = array("f"), array("f")
    found = set()
    total_title_length = total_body_length = n_documents = 0
    print(
        f"[prepare] pairs={len(rows)}, needed_documents={len(candidates)}, "
        f"query_terms={len(vocabulary)}",
        flush=True,
    )

    with (data_dir / "vkmarco-docs.tsv").open(encoding="utf-8") as stream:
        for n_documents, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t", 3)
            if len(fields) != 4:
                raise ValueError(f"Corpus line {n_documents}: expected four fields")
            document_id, url, title, body = fields
            title_tokens, body_tokens = tokenize(title), tokenize(body)
            title_counts, body_counts = Counter(title_tokens), Counter(body_tokens)
            total_title_length += len(title_tokens)
            total_body_length += len(body_tokens)

            # DF и средние длины считаем по всему корпусу, без оценок релевантности.
            present = vocabulary.keys() & title_counts.keys()
            present.update(vocabulary.keys() & body_counts.keys())
            columns = [vocabulary[term] for term in present]
            document_frequency[columns] += 1

            if document_id in candidates:
                if document_id in found:
                    raise ValueError(f"Duplicate candidate DocumentId: {document_id}")
                found.add(document_id)
                document_rows = candidates[document_id]
                needed_terms = {term for row in document_rows for term in query_terms[rows[row][0]]}
                title_positions = word_positions(title_tokens, needed_terms)
                body_positions = word_positions(body_tokens, needed_terms)
                for row_number in document_rows:
                    query_id = rows[row_number][0]
                    query = queries[query_id]
                    title_pos = positional_features(title_tokens, query, title_positions)
                    body_pos = positional_features(body_tokens, query, body_positions)
                    static[row_number] = (
                        len(query),
                        len(query_terms[query_id]),
                        len(title_tokens),
                        len(body_tokens),
                        len(title),
                        len(body),
                        len(url),
                        title_pos[0],
                        body_pos[0],
                        title_pos[1],
                        body_pos[1],
                        title_pos[2],
                        body_pos[2],
                        title_pos[3],
                        body_pos[3],
                    )
                    for term in query_terms[query_id]:
                        title_count = title_counts.get(term, 0)
                        body_count = body_counts.get(term, 0)
                        if title_count or body_count:
                            match_rows.append(row_number)
                            match_terms.append(vocabulary[term])
                            title_tf.append(title_count)
                            body_tf.append(body_count)

            if n_documents % 50_000 == 0:
                print(
                    f"[prepare] documents={n_documents}, "
                    f"found={len(found)}/{len(candidates)}, "
                    f"elapsed_seconds={perf_counter() - started:.1f}",
                    flush=True,
                )

    missing = candidates.keys() - found
    if missing:
        raise ValueError(f"Missing {len(missing)} candidate documents: {sorted(missing)[:5]}")
    if not n_documents:
        raise ValueError("The document corpus is empty")

    idf = np.log1p((n_documents - document_frequency + 0.5) / (document_frequency + 0.5))
    query_idf = {
        qid: sum(idf[vocabulary[term]] for term in terms) for qid, terms in query_terms.items()
    }
    data = {
        "query_ids": np.asarray([row[0] for row in rows]),
        "document_ids": np.asarray([row[1] for row in rows]),
        "labels": np.asarray([row[2] for row in rows], dtype=np.int8),
        "object_ids": np.asarray([row[3] for row in rows], dtype=np.int64),
        "n_train": np.asarray(n_train),
        "static": static,
        "match_rows": np.asarray(match_rows, dtype=np.int32),
        "match_terms": np.asarray(match_terms, dtype=np.int32),
        "title_tf": np.asarray(title_tf, dtype=np.float32),
        "body_tf": np.asarray(body_tf, dtype=np.float32),
        "idf": idf,
        "query_idf": np.asarray([query_idf[row[0]] for row in rows]),
        "n_documents": np.asarray(n_documents),
        "average_title_length": np.asarray(total_title_length / n_documents),
        "average_body_length": np.asarray(total_body_length / n_documents),
        "manifest": np.asarray(json.dumps(data_manifest(data_dir), sort_keys=True)),
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_name(cache_file.stem + ".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(cache_file)
    print(
        f"[cache] saved={cache_file}, documents={n_documents}, "
        f"elapsed_seconds={perf_counter() - started:.1f}",
        flush=True,
    )
    return data


def load_features(data_dir, cache_file, rebuild=False):
    if cache_file.exists() and not rebuild:
        with np.load(cache_file, allow_pickle=False) as archive:
            if json.loads(str(archive["manifest"].item())) == data_manifest(data_dir):
                print(f"[cache] loading={cache_file}", flush=True)
                return {name: archive[name] for name in archive.files}
        print("[cache] input files changed; rebuilding", flush=True)
    return prepare_features(data_dir, cache_file)


def bm25f_scores(data, k1=0.9, b_title=0.5, b_body=0.75, title_weight=3.0):
    """нормировка зон, сумма TF, одно насыщение."""
    if not all(math.isfinite(value) for value in (k1, b_title, b_body, title_weight)):
        raise ValueError("BM25F parameters must be finite")
    if k1 < 0 or title_weight < 0 or not 0 <= b_title <= 1 or not 0 <= b_body <= 1:
        raise ValueError("Expected k1 >= 0, title_weight >= 0, 0 <= b_title,b_body <= 1")
    rows = data["match_rows"]
    title_length = data["static"][:, STATIC_NAMES.index("title_length")]
    body_length = data["static"][:, STATIC_NAMES.index("body_length")]
    average_title = float(data["average_title_length"]) or 1.0
    average_body = float(data["average_body_length"]) or 1.0
    title_norm = 1 - b_title + b_title * title_length[rows].astype(np.float64) / average_title
    body_norm = 1 - b_body + b_body * body_length[rows].astype(np.float64) / average_body
    pseudo_tf = title_weight * data["title_tf"] / np.where(title_norm > 0, title_norm, 1.0) + data[
        "body_tf"
    ] / np.where(body_norm > 0, body_norm, 1.0)
    values = data["idf"][data["match_terms"]] * pseudo_tf * (k1 + 1) / (pseudo_tf + k1 + 1e-30)
    return np.bincount(rows, weights=values, minlength=len(data["labels"]))


def load_neural_scores(data, path, required_rows=None):
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"].item()))
        scores = archive["scores"]
    if manifest["data"] != json.loads(str(data["manifest"].item())):
        raise ValueError("Neural scores use different input data")
    if scores.shape != (len(data["labels"]),):
        raise ValueError("Neural score count differs from the text feature cache")
    selected = scores if required_rows is None else scores[required_rows]
    missing = int((~np.isfinite(selected)).sum())
    if missing:
        raise ValueError(f"Missing {missing} neural scores; finish the full neural.py run first")
    return scores, manifest


def neural_signature(manifest):
    if "model_sha256" not in manifest:
        raise ValueError("Update the neural score cache with neural.py before training")
    return {
        name: manifest[name] for name in ("version", "model_sha256", "max_length", "passage_words")
    }


def load_extra_features(data, path, selected_rows=None):
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"].item()))
        matrix = archive["features"]
        names = archive["names"].tolist()
    if manifest["data"] != json.loads(str(data["manifest"].item())):
        raise ValueError("Extra features use different input data")
    if matrix.shape != (len(data["labels"]), len(names)) or len(set(names)) != len(names):
        raise ValueError("Invalid extra feature matrix")
    selected = matrix if selected_rows is None else matrix[selected_rows]
    if not np.isfinite(selected).all():
        raise ValueError("Extra features contain non-finite values")
    digest = hashlib.sha256(json.dumps(names, ensure_ascii=True).encode("utf-8"))
    digest.update(np.asarray(matrix, dtype=np.float32).tobytes(order="C"))
    signature = digest.hexdigest()
    return selected, names, signature


def ranking_features(data, neural_scores_file=None, selected_rows=None, extra_features_file=None):
    """Текстовые признаки и дополнительный скор cross-encoder."""
    rows, terms = data["match_rows"], data["match_terms"]
    size = len(data["labels"])
    names = list(STATIC_NAMES)
    columns = [data["static"][:, i] for i in range(len(STATIC_NAMES))]
    for name, weight in (("bm25f", 3.0), ("bm25f_equal_fields", 1.0), ("bm25f_body_only", 0.0)):
        names.append(name)
        columns.append(bm25f_scores(data, title_weight=weight))
    query_size = data["static"][:, STATIC_NAMES.index("query_unique_terms")]
    for zone in ("title", "body"):
        counts = data[zone + "_tf"]
        present = counts > 0
        matched = np.bincount(rows, weights=present, minlength=size)
        weighted = np.bincount(rows, weights=present * data["idf"][terms], minlength=size)
        log_tf_idf = np.bincount(
            rows, weights=np.log1p(counts) * data["idf"][terms], minlength=size
        )
        names.extend((zone + "_coverage", zone + "_idf_coverage", zone + "_log_tf_idf"))
        columns.extend(
            (
                matched / np.maximum(query_size, 1),
                weighted / np.maximum(data["query_idf"], 1e-30),
                log_tf_idf,
            )
        )
    if neural_scores_file is not None:
        scores, _ = load_neural_scores(data, neural_scores_file, selected_rows)
        names.append("cross_encoder")
        columns.append(scores)
    matrix = np.column_stack(columns).astype(np.float32)
    if selected_rows is not None:
        matrix = matrix[selected_rows]
    if extra_features_file is not None:
        extra, extra_names, _ = load_extra_features(data, extra_features_file, selected_rows)
        if set(names) & set(extra_names):
            raise ValueError("Extra feature names overlap with base features")
        matrix = np.column_stack((matrix, extra)).astype(np.float32)
        names.extend(extra_names)
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values")
    return matrix, names


def validation_mask(data, fraction=0.2, seed=42):
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    n_train = int(data["n_train"])
    query_ids = np.unique(data["query_ids"][:n_train])
    if len(query_ids) < 2:
        raise ValueError("At least two training queries are required")
    rng = np.random.default_rng(seed)
    n_valid = min(len(query_ids) - 1, max(1, int(len(query_ids) * fraction)))
    held_out = rng.permutation(query_ids)[:n_valid]
    return np.isin(data["query_ids"][:n_train], held_out)


def write_submission(path, data, scores):
    n_train = int(data["n_train"])
    object_ids = data["object_ids"][n_train:]
    if len(scores) != len(object_ids) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score for each test object")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ObjectId", "Score"])
        for object_id, score in zip(object_ids, scores):
            writer.writerow([int(object_id), format(float(score), ".17g")])


def predict_ranker(data, model_file, neural_scores_file=None, extra_features_file=None):
    from catboost import CatBoostRanker

    model = CatBoostRanker()
    model.load_model(str(model_file))
    uses_neural = "cross_encoder" in model.feature_names_
    test_rows = np.arange(int(data["n_train"]), len(data["labels"]))
    if uses_neural:
        if neural_scores_file is None:
            raise ValueError("This model requires an explicit neural score cache")
        _, manifest = load_neural_scores(data, neural_scores_file, test_rows)
        expected = model.get_metadata().get("neural_signature")
        if expected is None or json.loads(expected) != neural_signature(manifest):
            raise ValueError("Neural score settings differ from those used to train this model")
    elif neural_scores_file is not None:
        raise ValueError("This model uses text features without a cross-encoder score")
    expected_extra = model.get_metadata().get("extra_signature")
    if expected_extra is not None:
        if extra_features_file is None:
            raise ValueError("This model requires --extra_features from its experiment")
        _, _, signature = load_extra_features(data, extra_features_file, test_rows)
        if signature != expected_extra:
            raise ValueError("Extra features differ from those used to train this model")
    elif extra_features_file is not None:
        raise ValueError("This model was trained without extra features")
    features, names = ranking_features(data, neural_scores_file, test_rows, extra_features_file)
    if model.feature_names_ != names:
        raise ValueError("Model features differ from the current feature matrix")
    print(f"[model] loaded={model_file}, trees={model.tree_count_}", flush=True)
    return model.predict(features)


def final_config():
    with (ROOT / "artifacts/final_config.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def prepare_final_inputs(
    data_dir, data, neural_file, extra_file, required_rows, cached_only=False, model_dir=None
):
    """Подготовить входы финальной модели, не меняя сохранённые результаты исследований."""
    if extra_file is not None and not extra_file.exists():
        if cached_only:
            raise FileNotFoundError(f"Missing URL cache: {extra_file}")
        from url_features import prepare_url_features

        prepare_url_features(data_dir, data, extra_file)
    if neural_file is not None:
        if neural_file.exists():
            with np.load(neural_file, allow_pickle=False) as archive:
                complete = np.isfinite(archive["scores"][required_rows]).all()
            if complete:
                load_neural_scores(data, neural_file, required_rows)
                return
        if cached_only:
            raise FileNotFoundError(f"Missing or incomplete BGE cache: {neural_file}")
        from neural import ensure_scores

        config = final_config()
        ensure_scores(
            data_dir,
            data,
            required_rows,
            model_dir or ROOT / config["bge_model_dir"],
            neural_file,
            batch_size=config["batch_size"],
            max_length=config["max_length"],
            passage_words=config["passage_words"],
        )


def main():
    parser = argparse.ArgumentParser(description="Project: document reranking")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--submission_file", type=Path)
    parser.add_argument("--model_file", type=Path)
    parser.add_argument("--neural_scores", type=Path)
    parser.add_argument("--extra_features", type=Path)
    parser.add_argument("--cache_file", type=Path, default=ROOT / "outputs/cache/text_features.npz")
    parser.add_argument("--model_dir", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Run the historical BM25F baseline")
    parser.add_argument(
        "--cached_only", action="store_true", help="Fail instead of starting missing computations"
    )
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--k1", type=float, default=0.9)
    parser.add_argument("--b_title", type=float, default=0.5)
    parser.add_argument("--b_body", type=float, default=0.75)
    parser.add_argument("--title_weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid_fraction", type=float, default=0.2)
    args = parser.parse_args()
    started = perf_counter()
    use_final = not args.baseline and args.model_file is None
    if args.baseline and any((args.model_file, args.neural_scores, args.extra_features)):
        parser.error("--baseline cannot be combined with model inputs")
    if use_final:
        config = final_config()
        args.model_file = ROOT / config["model_file"]
        args.neural_scores = args.neural_scores or ROOT / config["cache_dir"] / "bge_scores.npz"
        args.extra_features = args.extra_features or ROOT / config["cache_dir"] / "url_features.npz"
        actual_hash = hashlib.sha256(args.model_file.read_bytes()).hexdigest()
        if actual_hash != config["model_sha256"]:
            raise ValueError("The frozen final model checksum differs")
    if args.submission_file is None:
        filename = (
            "final_submission.csv"
            if use_final
            else (
                args.model_file.stem + "_submission.csv"
                if args.model_file
                else "baseline_submission.csv"
            )
        )
        args.submission_file = ROOT / "outputs" / filename

    if args.cached_only and (not args.cache_file.exists() or args.rebuild):
        raise FileNotFoundError(
            "--cached_only requires an existing text feature cache without --rebuild"
        )
    if args.cached_only:
        with np.load(args.cache_file, allow_pickle=False) as archive:
            if json.loads(str(archive["manifest"].item())) != data_manifest(args.data_dir):
                raise ValueError("Text cache uses different data; --cached_only forbids rebuilding")
    data = load_features(args.data_dir, args.cache_file, args.rebuild)
    n_train = int(data["n_train"])
    if use_final:
        prepare_final_inputs(
            args.data_dir,
            data,
            args.neural_scores,
            args.extra_features,
            np.arange(n_train, len(data["labels"])),
            args.cached_only,
            args.model_dir,
        )
    if args.model_file:
        test_scores = predict_ranker(data, args.model_file, args.neural_scores, args.extra_features)
        metrics = {"method": "CatBoost_YetiRank", "model_file": str(args.model_file)}
    else:
        scores = bm25f_scores(data, args.k1, args.b_title, args.b_body, args.title_weight)
        valid_rows = np.flatnonzero(validation_mask(data, args.valid_fraction, args.seed))
        quality = ndcg_per_query(
            data["labels"][valid_rows],
            scores[valid_rows],
            data["query_ids"][valid_rows],
            data["object_ids"][valid_rows],
        )
        valid_ndcg = sum(quality.values()) / len(quality)
        print(
            f"[validation] queries={len(quality)}, pairs={len(valid_rows)}, "
            f"nDCG@10={valid_ndcg:.6f}",
            flush=True,
        )
        test_scores = scores[n_train:]
        metrics = {
            "method": "BM25F_exact",
            "validation_ndcg_at_10": valid_ndcg,
            "validation_queries": len(quality),
            "validation_pairs": len(valid_rows),
            "seed": args.seed,
            "valid_fraction": args.valid_fraction,
            "parameters": {
                "k1": args.k1,
                "b_title": args.b_title,
                "b_body": args.b_body,
                "title_weight": args.title_weight,
            },
        }

    write_submission(args.submission_file, data, test_scores)
    metrics.update(
        {
            "corpus_documents": int(data["n_documents"]),
            "test_objects": len(test_scores),
            "elapsed_seconds": perf_counter() - started,
        }
    )
    metrics_file = args.submission_file.with_suffix(".metrics.json")
    metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[finished] submission={args.submission_file}, rows={len(test_scores)}, "
        f"elapsed_seconds={metrics['elapsed_seconds']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
