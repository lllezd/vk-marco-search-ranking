"""Проверка выбора дополняющего фрагмента на пяти частях запросов."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker

from experiments import (
    ROOT,
    Tee,
    compare_quality,
    fit_variant,
    passage_features,
    save_best,
    save_extra,
    validation_quality,
    write_json,
)
from evaluate import ndcg_per_query
from neural import read_query_texts
from solution import load_features, load_neural_scores, neural_signature, ranking_features
from train import ranking_pool


def run(args):
    run_dir = args.run_dir.resolve()
    data = load_features(ROOT / "data", ROOT / "outputs/text_features.npz")
    queries = read_query_texts(ROOT / "data")
    source = ROOT / "outputs/research_20261205_191809_293804"
    reference = ROOT / "outputs/number_context_20261206_152441_080199"
    plan = {
        "folds": 5,
        "split_seed": args.split_seed,
        "model_seed": 42,
        "trees": 264,
        "tree_count_source": "Earlier seed42 selection for second_complement, before this check",
        "variants": (
            ["second_bm25", "second_complement"]
            if args.policies_only
            else ["baseline_264", "second_bm25", "second_complement"]
        ),
        "source": str(source / "passage_scores.npz"),
        "selection_rule": "Complement must beat baseline_264, baseline_395, baseline_539 and "
        "second_bm25 with positive paired query bootstrap intervals; "
        "beat second_bm25 in at least 4/5 folds",
        "note": "Additional robustness check after earlier exploration, not an untouched test",
    }
    plan_file = run_dir / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text(encoding="utf-8")) != plan:
        raise ValueError("Passage confirmation settings changed")
    write_json(plan_file, plan)
    scores, score_info = load_neural_scores(data, ROOT / "outputs/bge_scores.npz")
    with np.load(source / "passage_scores.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files if key != "manifest"}
        original_info = json.loads(str(archive["manifest"].item()))
    if original_info["data"] != json.loads(str(data["manifest"].item())):
        raise ValueError("Passage cache uses different data")
    if original_info["neural_signature"] != neural_signature(score_info):
        raise ValueError("Passage cache uses a different neural model or token limit")
    with np.load(reference / "cv_predictions.npz", allow_pickle=False) as archive:
        if not archive["completed"].all():
            raise ValueError("Baseline cross-validation is incomplete")
        assignments = archive["assignments"]
        baseline_scores = archive["scores"][:, :2]
    if args.split_seed != 20261206:
        assignments = np.full(int(data["n_train"]), -1, dtype=np.int8)
        qids = np.unique(data["query_ids"][: int(data["n_train"])])
        groups = np.array_split(np.random.default_rng(args.split_seed).permutation(qids), 5)
        for fold, held_out in enumerate(groups):
            assignments[np.isin(data["query_ids"][: int(data["n_train"])], held_out)] = fold
        baseline_scores = None
    base, base_names = ranking_features(data, ROOT / "outputs/bge_scores.npz")
    variants = {}
    for mode in plan["variants"]:
        if mode == "baseline_264":
            variants[mode] = (None, [], base, base_names)
            continue
        extra, names = passage_features(scores, arrays, mode)
        variants[mode] = (extra, names, np.column_stack((base, extra)), base_names + names)
        save_extra(run_dir / (mode + ".features.npz"), data, extra, names, mode, plan)
    names = plan["variants"]
    n_train = int(data["n_train"])
    predicted = np.full((n_train, len(names)), np.nan, dtype=np.float64)
    completed = np.zeros((5, len(names)), dtype=bool)
    checkpoint = run_dir / "cv_predictions.npz"
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as archive:
            if not np.array_equal(archive["assignments"], assignments):
                raise ValueError("Passage confirmation fold mismatch")
            predicted, completed = archive["scores"], archive["completed"]
    for fold in range(5):
        train_rows = np.flatnonzero(assignments != fold)
        valid_rows = np.flatnonzero(assignments == fold)
        if set(data["query_ids"][train_rows]) & set(data["query_ids"][valid_rows]):
            raise ValueError("Query leakage between folds")
        for column, mode in enumerate(names):
            if completed[fold, column]:
                continue
            _, _, matrix, feature_names = variants[mode]
            pool, _ = ranking_pool(data, matrix, feature_names, train_rows)
            model = CatBoostRanker(
                iterations=264,
                depth=6,
                learning_rate=0.05,
                l2_leaf_reg=8,
                loss_function="YetiRank",
                random_seed=42,
                task_type="CPU",
                thread_count=args.threads,
                allow_writing_files=False,
            )
            print(f"[cv] fold={fold + 1}/5, variant={mode}, trees=264", flush=True)
            model.fit(pool, verbose=100)
            predicted[valid_rows, column] = model.predict(matrix[valid_rows])
            completed[fold, column] = True
            temporary = checkpoint.with_name("cv_predictions.tmp.npz")
            np.savez_compressed(
                temporary, scores=predicted, completed=completed, assignments=assignments
            )
            temporary.replace(checkpoint)
            quality = ndcg_per_query(
                data["labels"][valid_rows],
                predicted[valid_rows, column],
                data["query_ids"][valid_rows],
                data["object_ids"][valid_rows],
            )
            print(
                f"[cv_result] fold={fold + 1}, variant={mode}, "
                f"nDCG@10={np.mean(list(quality.values())):.6f}",
                flush=True,
            )
            del pool, model
    quality = {
        name: ndcg_per_query(
            data["labels"][:n_train],
            predicted[:, column],
            data["query_ids"][:n_train],
            data["object_ids"][:n_train],
        )
        for column, name in enumerate(names)
    }
    if baseline_scores is not None:
        for column, name in enumerate(("baseline_395", "baseline_539")):
            quality[name] = ndcg_per_query(
                data["labels"][:n_train],
                baseline_scores[:, column],
                data["query_ids"][:n_train],
                data["object_ids"][:n_train],
            )
    candidate = quality["second_complement"]
    comparisons = {
        name: compare_quality(values, candidate, queries)
        for name, values in quality.items()
        if name != "second_complement"
    }
    deltas = [
        float(
            np.mean(
                [
                    candidate[str(qid)] - quality["second_bm25"][str(qid)]
                    for qid in np.unique(data["query_ids"][:n_train][assignments == fold])
                ]
            )
        )
        for fold in range(5)
    ]
    selected = (
        all(value["bootstrap_low"] > 0 for value in comparisons.values())
        and sum(x > 0 for x in deltas) >= 4
    )
    report = {
        "plan": plan,
        "queries": len(candidate),
        "mean_ndcg": {
            name: float(np.mean(list(values.values()))) for name, values in quality.items()
        },
        "comparisons": comparisons,
        "fold_deltas_vs_bm25": deltas,
        "selected": bool(selected),
    }
    write_json(run_dir / "cv_report.json", report)
    if selected and not args.policies_only:
        original = validation_quality(ROOT / "outputs/bge_hybrid.validation.csv", data)
        extra, extra_names, _, _ = variants["second_complement"]
        result = fit_variant(
            "second_complement",
            extra,
            extra_names,
            data,
            queries,
            original,
            run_dir,
            plan,
            args.threads,
        )
        save_best(run_dir, result, {"selection": "complement_cv_confirmed"})
    print("[finished] " + json.dumps(report, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Confirm complementary passage selection")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--split_seed", type=int, default=20261206)
    parser.add_argument("--policies_only", action="store_true")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = (
            ROOT / "outputs" / datetime.now().strftime("passage_confirmation_%Y%m%d_%H%M%S_%f")
        )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "run.log").open("a", encoding="utf-8") as log:
        original = sys.stdout
        sys.stdout = Tee(original, log)
        try:
            run(args)
        finally:
            sys.stdout = original
