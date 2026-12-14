"""Обучение CatBoostRanker с YetiRank и выбор числа деревьев."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import catboost
import numpy as np
from catboost import CatBoostRanker, Pool

from evaluate import ndcg_per_query
from solution import (
    bm25f_scores,
    load_extra_features,
    load_features,
    load_neural_scores,
    neural_signature,
    ranking_features,
    validation_mask,
    write_submission,
    ROOT,
    prepare_final_inputs,
)


def ranking_pool(data, features, names, rows):
    # CatBoost требует, чтобы документы одного запроса шли подряд
    rows = rows[np.argsort(data["query_ids"][rows], kind="stable")]
    pool = Pool(
        features[rows],
        label=data["labels"][rows],
        group_id=data["query_ids"][rows].tolist(),
        feature_names=names,
    )
    return pool, rows


def save_validation(path, data, rows, baseline, predictions, cross_scores=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        header = ["ObjectId", "QueryId", "DocumentId", "Label", "BM25FScore", "Score"]
        if cross_scores is not None:
            header.append("CrossEncoderScore")
        writer.writerow(header)
        for index, (row, base_score, score) in enumerate(zip(rows, baseline, predictions)):
            values = [
                int(data["object_ids"][row]),
                data["query_ids"][row],
                data["document_ids"][row],
                int(data["labels"][row]),
                format(float(base_score), ".17g"),
                format(float(score), ".17g"),
            ]
            if cross_scores is not None:
                values.append(format(float(cross_scores[index]), ".17g"))
            writer.writerow(values)


def train(args):
    started = perf_counter()
    data = load_features(args.data_dir, args.cache_file)
    extra_file = getattr(args, "extra_features", None)
    features, names = ranking_features(data, args.neural_scores, extra_features_file=extra_file)
    cross_scores, cross_manifest = (None, None)
    if args.neural_scores is not None:
        cross_scores, cross_manifest = load_neural_scores(data, args.neural_scores)
    n_train = int(data["n_train"])
    valid_mask = validation_mask(data, args.valid_fraction, args.seed)
    train_pool, train_rows = ranking_pool(data, features, names, np.flatnonzero(~valid_mask))
    valid_pool, valid_rows = ranking_pool(data, features, names, np.flatnonzero(valid_mask))
    print(
        f"[train] pairs={len(train_rows)}, queries={len(set(data['query_ids'][train_rows]))}, "
        f"features={len(names)}, device=CPU, threads={args.threads}",
        flush=True,
    )

    parameters = {
        "iterations": args.iterations,
        "depth": args.depth,
        "learning_rate": args.learning_rate,
        "l2_leaf_reg": 8,
        "loss_function": "YetiRank",
        "random_seed": args.seed,
        "eval_metric": "NDCG:top=10;type=Exp;denominator=LogPosition",
        "task_type": "CPU",
        "thread_count": args.threads,
        "allow_writing_files": False,
    }
    if cross_manifest is not None:
        parameters["metadata"] = {
            "neural_signature": json.dumps(neural_signature(cross_manifest), sort_keys=True)
        }
    if extra_file is not None:
        _, _, signature = load_extra_features(data, extra_file)
        parameters.setdefault("metadata", {})["extra_signature"] = signature
    model = CatBoostRanker(**parameters)
    model.fit(
        train_pool,
        eval_set=valid_pool,
        use_best_model=True,
        early_stopping_rounds=args.early_stopping_rounds,
        verbose=100,
    )
    validation_seconds = perf_counter() - started

    predictions = model.predict(valid_pool)
    baseline = bm25f_scores(data)[valid_rows]
    labels = data["labels"][valid_rows]
    query_ids = data["query_ids"][valid_rows]
    object_ids = data["object_ids"][valid_rows]
    baseline_quality = ndcg_per_query(labels, baseline, query_ids, object_ids)
    model_quality = ndcg_per_query(labels, predictions, query_ids, object_ids)
    baseline_ndcg = sum(baseline_quality.values()) / len(baseline_quality)
    model_ndcg = sum(model_quality.values()) / len(model_quality)
    cross_ndcg = None
    if cross_scores is not None:
        cross_quality = ndcg_per_query(labels, cross_scores[valid_rows], query_ids, object_ids)
        cross_ndcg = sum(cross_quality.values()) / len(cross_quality)
    best_trees = model.tree_count_
    comparison = f"BM25F={baseline_ndcg:.6f}, YetiRank={model_ndcg:.6f}, delta={model_ndcg - baseline_ndcg:+.6f}"
    if cross_ndcg is not None:
        comparison += (
            f", CrossEncoder={cross_ndcg:.6f}, delta_vs_neural={model_ndcg - cross_ndcg:+.6f}"
        )
    print(f"[validation] {comparison}, trees={best_trees}", flush=True)

    args.model_file.parent.mkdir(parents=True, exist_ok=True)
    validation_file = args.model_file.with_suffix(".validation.csv")
    save_validation(
        validation_file,
        data,
        valid_rows,
        baseline,
        predictions,
        cross_scores[valid_rows] if cross_scores is not None else None,
    )
    importance = model.get_feature_importance(type="PredictionValuesChange")
    feature_importance = sorted(
        [{"feature": name, "importance": float(value)} for name, value in zip(names, importance)],
        key=lambda item: item["importance"],
        reverse=True,
    )

    print(
        f"[refit] queries={len(set(data['query_ids'][:n_train]))}, "
        f"pairs={n_train}, trees={best_trees}",
        flush=True,
    )
    all_pool, _ = ranking_pool(data, features, names, np.arange(n_train))
    final_parameters = parameters | {"iterations": best_trees}
    final_model = CatBoostRanker(**final_parameters)
    refit_started = perf_counter()
    final_model.fit(all_pool, verbose=100)
    final_model.save_model(str(args.model_file))
    test_scores = final_model.predict(features[n_train:])
    write_submission(args.submission_file, data, test_scores)

    metrics = {
        "method": "CatBoost_YetiRank_neural" if cross_scores is not None else "CatBoost_YetiRank",
        "validation_ndcg_at_10": model_ndcg,
        "baseline_ndcg_at_10": baseline_ndcg,
        "delta": model_ndcg - baseline_ndcg,
        "validation_queries": len(model_quality),
        "validation_pairs": len(valid_rows),
        "training_queries": len(set(data["query_ids"][train_rows])),
        "training_pairs": len(train_rows),
        "final_training_pairs": n_train,
        "test_objects": len(test_scores),
        "features": names,
        "best_trees": best_trees,
        "seed": args.seed,
        "valid_fraction": args.valid_fraction,
        "parameters": final_parameters,
        "maximum_iterations": args.iterations,
        "early_stopping_rounds": args.early_stopping_rounds,
        "validation_seconds": validation_seconds,
        "refit_seconds": perf_counter() - refit_started,
        "elapsed_seconds": perf_counter() - started,
        "numpy_version": np.__version__,
        "catboost_version": catboost.__version__,
        "feature_importance": feature_importance,
    }
    if cross_ndcg is not None:
        metrics.update(
            {
                "cross_encoder_ndcg_at_10": cross_ndcg,
                "delta_vs_cross_encoder": model_ndcg - cross_ndcg,
                "neural_scores_file": str(args.neural_scores),
            }
        )
    if extra_file is not None:
        metrics.update({"extra_features_file": str(extra_file), "extra_signature": signature})
    metrics_file = args.model_file.with_suffix(".training.json")
    metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[finished] model={args.model_file}, submission={args.submission_file}, "
        f"elapsed_seconds={metrics['elapsed_seconds']:.1f}",
        flush=True,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train a YetiRank document reranker")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--cache_file", type=Path, default=ROOT / "outputs/cache/text_features.npz")
    parser.add_argument("--neural_scores", type=Path)
    parser.add_argument("--extra_features", type=Path)
    parser.add_argument("--model_dir", type=Path)
    parser.add_argument("--text_only", action="store_true", help="Historical 24-feature model")
    parser.add_argument("--without_url", action="store_true", help="Historical 25-feature hybrid")
    parser.add_argument("--cached_only", action="store_true")
    parser.add_argument("--model_file", type=Path)
    parser.add_argument("--submission_file", type=Path)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--early_stopping_rounds", type=int, default=100)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid_fraction", type=float, default=0.2)
    args = parser.parse_args()
    if args.text_only and (args.neural_scores or args.extra_features):
        parser.error("--text_only cannot be combined with neural or extra features")
    if not args.text_only:
        args.neural_scores = args.neural_scores or ROOT / "outputs/cache/bge_scores.npz"
        if not args.without_url:
            args.extra_features = args.extra_features or ROOT / "outputs/cache/url_features.npz"
    if args.cached_only and not args.cache_file.exists():
        raise FileNotFoundError(f"Missing text cache: {args.cache_file}")
    if args.cached_only:
        from solution import data_manifest

        with np.load(args.cache_file, allow_pickle=False) as archive:
            if json.loads(str(archive["manifest"].item())) != data_manifest(args.data_dir):
                raise ValueError("Text cache uses different data; --cached_only forbids rebuilding")
    if args.neural_scores is not None or args.extra_features is not None:
        data = load_features(args.data_dir, args.cache_file)
        prepare_final_inputs(
            args.data_dir,
            data,
            args.neural_scores,
            args.extra_features,
            np.arange(len(data["labels"])),
            args.cached_only,
            args.model_dir,
        )
    if args.model_file is None:
        stem = "text_ranker" if args.text_only else "final_ranker"
        if args.neural_scores:
            prefix = args.neural_scores.stem.removesuffix("_scores")
            stem = "final_ranker" if args.extra_features else prefix + "_hybrid"
        args.model_file = ROOT / "outputs/retrained" / (stem + ".cbm")
    if args.submission_file is None:
        args.submission_file = args.model_file.with_name(args.model_file.stem + "_submission.csv")
    train(args)


if __name__ == "__main__":
    main()
