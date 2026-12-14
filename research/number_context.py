"""Проверка чисел вместе с соседними словами, без нового инференса BGE."""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import (
    ROOT,
    HYPOTHESES,
    Tee,
    compare_quality,
    fit_variant,
    numeric_features,
    save_best,
    save_extra,
    save_summary,
    validation_quality,
    write_json,
)
from neural import read_query_texts
from solution import load_features, ranking_features, tokenize


def cross_validate(run_dir, data, queries, matrix, threads):
    """Пять непересекающихся групп запросов; число деревьев здесь не подбирается."""
    from catboost import CatBoostRanker
    from evaluate import ndcg_per_query
    from train import ranking_pool

    plan = {
        "folds": 5,
        "split_seed": 20261206,
        "model_seed": 42,
        "variants": {
            "baseline_395": 395,
            "baseline_539": 539,
            "presence_539": 539,
            "context_539": 539,
        },
        "reason": "Primary gain +0.000961 has an interval crossing zero; "
        "check fixed settings on all queries without further feature tuning",
        "selection_rule": "Context must beat all three controls with positive paired query "
        "bootstrap intervals; beat baseline_395 on at least 4/5 folds; "
        "mean delta versus baseline_395 > 0.0005; "
        "positive mean delta on queries with numeric constraints",
        "note": "Cross validation reuses the project training collection. "
        "It is a robustness check after exploration, not an untouched test",
    }
    plan_path = run_dir / "cv_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Cross-validation settings changed")
    write_json(plan_path, plan)
    n_train = int(data["n_train"])
    qids = np.unique(data["query_ids"][:n_train])
    groups = np.array_split(np.random.default_rng(plan["split_seed"]).permutation(qids), 5)
    assignments = np.full(n_train, -1, dtype=np.int8)
    for fold, held_out in enumerate(groups):
        assignments[np.isin(data["query_ids"][:n_train], held_out)] = fold
    if np.any(assignments < 0):
        raise ValueError("Missing fold assignment")
    base, base_names = ranking_features(data, ROOT / "outputs/bge_scores.npz")
    presence, presence_names = numeric_features(data, queries)
    features = {
        "baseline_395": (base, base_names),
        "baseline_539": (base, base_names),
        "presence_539": (np.column_stack((base, presence)), base_names + presence_names),
        "context_539": (np.column_stack((base, matrix)), base_names + FEATURE_NAMES),
    }
    names = list(plan["variants"])
    scores = np.full((n_train, len(names)), np.nan, dtype=np.float64)
    completed = np.zeros((5, len(names)), dtype=bool)
    cache = run_dir / "cv_predictions.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            if not np.array_equal(archive["assignments"], assignments):
                raise ValueError("Cross-validation folds changed")
            scores, completed = archive["scores"], archive["completed"]
    for fold in range(5):
        train_rows = np.flatnonzero(assignments != fold)
        valid_rows = np.flatnonzero(assignments == fold)
        if set(data["query_ids"][train_rows]) & set(data["query_ids"][valid_rows]):
            raise ValueError("Query leakage between folds")
        for column, name in enumerate(names):
            if completed[fold, column]:
                continue
            values, feature_names = features[name]
            pool, _ = ranking_pool(data, values, feature_names, train_rows)
            model = CatBoostRanker(
                iterations=plan["variants"][name],
                depth=6,
                learning_rate=0.05,
                l2_leaf_reg=8,
                loss_function="YetiRank",
                random_seed=42,
                task_type="CPU",
                thread_count=threads,
                allow_writing_files=False,
            )
            print(
                f"[cv] fold={fold + 1}/5, variant={name}, "
                f"trees={plan['variants'][name]}, features={len(feature_names)}",
                flush=True,
            )
            model.fit(pool, verbose=100)
            scores[valid_rows, column] = model.predict(values[valid_rows])
            completed[fold, column] = True
            temporary = cache.with_name("cv_predictions.tmp.npz")
            np.savez_compressed(
                temporary, scores=scores, completed=completed, assignments=assignments
            )
            temporary.replace(cache)
            quality = ndcg_per_query(
                data["labels"][valid_rows],
                scores[valid_rows, column],
                data["query_ids"][valid_rows],
                data["object_ids"][valid_rows],
            )
            print(
                f"[cv_result] fold={fold + 1}, variant={name}, "
                f"nDCG@10={np.mean(list(quality.values())):.6f}",
                flush=True,
            )
            del model, pool
    if not np.isfinite(scores).all() or not completed.all():
        raise ValueError("Cross-validation predictions are incomplete")
    quality = {
        name: ndcg_per_query(
            data["labels"][:n_train],
            scores[:, column],
            data["query_ids"][:n_train],
            data["object_ids"][:n_train],
        )
        for column, name in enumerate(names)
    }
    candidate = quality["context_539"]
    comparisons = {name: compare_quality(quality[name], candidate, queries) for name in names[:-1]}
    fold_deltas = [
        float(
            np.mean([candidate[str(qid)] - quality["baseline_395"][str(qid)] for qid in held_out])
        )
        for held_out in groups
    ]
    numeric_ids = [qid for qid in candidate if constraints(queries[qid])]
    numeric_delta = float(
        np.mean([candidate[qid] - quality["baseline_395"][qid] for qid in numeric_ids])
    )
    selected = (
        all(item["bootstrap_low"] > 0 for item in comparisons.values())
        and sum(value > 0 for value in fold_deltas) >= 4
        and comparisons["baseline_395"]["delta"] > 0.0005
        and numeric_delta > 0
    )
    report = {
        "plan": plan,
        "queries": len(qids),
        "mean_ndcg": {
            name: float(np.mean(list(values.values()))) for name, values in quality.items()
        },
        "comparisons": comparisons,
        "fold_deltas": fold_deltas,
        "numeric_constraint_queries": len(numeric_ids),
        "numeric_constraint_delta": numeric_delta,
        "selected": bool(selected),
    }
    write_json(run_dir / "cv_report.json", report)
    with (run_dir / "cv_query_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["QueryId", "Fold", *names])
        fold_of = {str(qid): fold + 1 for fold, held_out in enumerate(groups) for qid in held_out}
        for qid in sorted(candidate):
            writer.writerow(
                [qid, fold_of[qid], *(format(quality[name][qid], ".17g") for name in names)]
            )
    if selected:
        primary = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))
        write_json(run_dir / "primary_decision.json", primary)
        result = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))[0]
        save_best(
            run_dir,
            result,
            {
                "selection": "number_context_cv_confirmed",
                "cv_report": str(run_dir / "cv_report.json"),
            },
        )
    print("[cv_finished] " + json.dumps(report, ensure_ascii=True), flush=True)


RADIUS = 2
DIGIT_RE = re.compile(r"\d+")
STOP_WORDS = set(
    (
        "и в во на по с со к ко у о об от до для из за при а но или как что это "
        "где когда какой какая какие сколько его ее их он она они не ли же "
        "номер номера купить скачать цена официальный сайт "
        "the a an of in on for to and or with how what buy download number"
    ).split()
)
FEATURE_NAMES = [
    "number_context_title_match",
    "number_context_title_conflict",
    "number_context_body_match",
    "number_context_body_conflict",
]
HYPOTHESES.update(
    {
        "number_context": "Совпадение или замена числа рядом с тем же словом запроса",
        "number_presence": "Контроль: простое покрытие чисел и обозначений моделей",
    }
)


def constraints(text):
    """Для каждого числа выбираем ближайшее содержательное слово в двух позициях."""
    tokens = tokenize(text)
    pairs = set()
    for i, token in enumerate(tokens):
        if not DIGIT_RE.search(token):
            continue
        nearby = [
            j
            for j in range(max(0, i - RADIUS), min(len(tokens), i + RADIUS + 1))
            if j != i
            and len(tokens[j]) >= 3
            and tokens[j].isalpha()
            and tokens[j] not in STOP_WORDS
        ]
        if nearby:
            j = min(nearby, key=lambda position: (abs(position - i), position))
            pairs.add((tokens[j], token))
    return sorted(pairs)


def observed_numbers(tokens, anchors):
    found = {anchor: set() for anchor in anchors}
    for i, token in enumerate(tokens):
        if token in found:
            for other in tokens[max(0, i - RADIUS) : i + RADIUS + 1]:
                if DIGIT_RE.search(other):
                    found[token].add(other)
    return found


def context_values(pairs, observed):
    if not pairs:
        return 0.0, 0.0
    matches, conflicts = 0, 0
    for anchor, expected in pairs:
        values = observed.get(anchor, set())
        if expected in values:
            matches += 1
        else:
            family = DIGIT_RE.sub("#", expected)
            conflicts += any(DIGIT_RE.sub("#", value) == family for value in values)
    return matches / len(pairs), conflicts / len(pairs)


def extract_features(data_dir, data, queries):
    pairs = {qid: constraints(text) for qid, text in queries.items()}
    pending = defaultdict(list)
    for row, (qid, did) in enumerate(zip(data["query_ids"], data["document_ids"])):
        if pairs[str(qid)]:
            pending[str(did)].append(row)
    expected_documents = len(pending)
    matrix = np.zeros((len(data["query_ids"]), len(FEATURE_NAMES)), dtype=np.float32)
    started = perf_counter()
    with (data_dir / "vkmarco-docs.tsv").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t", 3)
            if len(fields) != 4:
                raise ValueError(f"Invalid corpus row {number}")
            did, _, title, body = fields
            rows = pending.pop(did, None)
            if rows is not None:
                anchors = {
                    anchor for row in rows for anchor, _ in pairs[str(data["query_ids"][row])]
                }
                title_numbers = observed_numbers(tokenize(title), anchors)
                body_numbers = observed_numbers(tokenize(body), anchors)
                for row in rows:
                    query_pairs = pairs[str(data["query_ids"][row])]
                    matrix[row] = (
                        *context_values(query_pairs, title_numbers),
                        *context_values(query_pairs, body_numbers),
                    )
            if number % 250_000 == 0:
                print(
                    f"[scan] documents={number}, remaining={len(pending)}, "
                    f"seconds={perf_counter() - started:.1f}",
                    flush=True,
                )
            if not pending:
                break
    if pending:
        raise ValueError(f"Missing {len(pending)} candidate documents")
    n_train = int(data["n_train"])
    diagnostics = {
        "documents_read": expected_documents,
        "train_queries_with_constraints": len(
            {str(qid) for qid in data["query_ids"][:n_train] if pairs[str(qid)]}
        ),
        "nonzero_train_rows": int(np.any(matrix[:n_train] != 0, axis=1).sum()),
        "nonzero_test_rows": int(np.any(matrix[n_train:] != 0, axis=1).sum()),
        "feature_nonzero_rows": dict(zip(FEATURE_NAMES, (matrix != 0).sum(axis=0).tolist())),
        "extraction_seconds": perf_counter() - started,
    }
    return matrix, diagnostics


def run(args):
    started = perf_counter()
    run_dir = (
        args.run_dir.resolve()
        if args.run_dir
        else (ROOT / "outputs" / datetime.now().strftime("number_context_%Y%m%d_%H%M%S_%f"))
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    data = load_features(ROOT / "data", ROOT / "outputs/text_features.npz")
    queries = read_query_texts(ROOT / "data")
    plan_path = run_dir / "plan.json"
    plan = {
        "hypothesis": HYPOTHESES["number_context"],
        "radius": RADIUS,
        "stop_words": sorted(STOP_WORDS),
        "primary_seed": 42,
        "confirmation_seeds": [31415, 27182, 16180],
        "selection_rule": "Primary paired bootstrap low > 0 versus baseline and presence control; "
        "then 3/3 confirmation deltas positive versus baseline, mean > 0.0005",
        "confirmation_note": "Repeated splits check robustness; queries overlap and are not an independent test",
        "reference": "https://aclanthology.org/2024.findings-emnlp.707/",
        "parameters_fixed_before_results": True,
    }
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("An existing experiment has a different plan")
    else:
        write_json(plan_path, plan)
    feature_file = run_dir / "number_context.features.npz"
    if feature_file.exists():
        with np.load(feature_file, allow_pickle=False) as archive:
            if json.loads(str(archive["manifest"].item()))["data"] != json.loads(
                str(data["manifest"].item())
            ):
                raise ValueError("Saved feature data differs from the current input")
            matrix = archive["features"]
    else:
        matrix, diagnostics = extract_features(ROOT / "data", data, queries)
        save_extra(feature_file, data, matrix, FEATURE_NAMES, HYPOTHESES["number_context"], plan)
        write_json(run_dir / "diagnostics.json", diagnostics)
        print("[features] " + json.dumps(diagnostics), flush=True)
    if args.prepare_only:
        print(f"[prepared] directory={run_dir}", flush=True)
        return
    if args.cross_validate:
        cross_validate(run_dir, data, queries, matrix, args.threads)
        return

    results = []
    baseline = validation_quality(ROOT / "outputs/bge_hybrid.validation.csv", data)
    control_matrix, control_names = numeric_features(data, queries)
    for name, values, names in (
        ("number_context", matrix, FEATURE_NAMES),
        ("number_presence", control_matrix, control_names),
    ):
        result = fit_variant(
            name, values, names, data, queries, baseline, run_dir, plan, args.threads
        )
        results.append(result)
        save_summary(run_dir, results)
    candidate, control = results
    candidate_quality = validation_quality(run_dir / "number_context.validation.csv", data)
    control_quality = validation_quality(run_dir / "number_presence.validation.csv", data)
    comparison = compare_quality(control_quality, candidate_quality, queries)
    write_json(run_dir / "comparison_with_presence.json", comparison)
    confirmations = []
    if candidate["bootstrap_low"] > 0 and comparison["bootstrap_low"] > 0:
        for seed in plan["confirmation_seeds"]:
            prefix = f"seed{seed}_"
            base_result = fit_variant(
                "baseline_repeat",
                None,
                [],
                data,
                queries,
                None,
                run_dir,
                plan,
                args.threads,
                seed,
                prefix + "baseline",
            )
            base_quality = validation_quality(
                run_dir / (prefix + "baseline.validation.csv"), data, seed
            )
            new_result = fit_variant(
                "number_context",
                matrix,
                FEATURE_NAMES,
                data,
                queries,
                base_quality,
                run_dir,
                plan,
                args.threads,
                seed,
                prefix + "number_context",
            )
            results.extend((base_result, new_result))
            confirmations.append(
                {
                    "seed": seed,
                    "delta": new_result["delta"],
                    "bootstrap_low": new_result["bootstrap_low"],
                    "bootstrap_high": new_result["bootstrap_high"],
                }
            )
            save_summary(run_dir, results)
            write_json(run_dir / "confirmations.json", confirmations)
    passed = (
        len(confirmations) == 3
        and all(item["delta"] > 0 for item in confirmations)
        and np.mean([item["delta"] for item in confirmations]) > 0.0005
    )
    original = {
        "variant": "baseline",
        "model": str(ROOT / "outputs/bge_hybrid.cbm"),
        "extra_features": "",
        "submission": str(ROOT / "outputs/bge_hybrid_submission.csv"),
        "ndcg_at_10": float(np.mean(list(baseline.values()))),
    }
    save_best(
        run_dir,
        candidate if passed else original,
        {
            "selection": "number_context_confirmed" if passed else "baseline_kept",
            "confirmations": confirmations,
        },
    )
    print(
        f"[finished] directory={run_dir}, confirmed={passed}, "
        f"minutes={(perf_counter() - started) / 60:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check number-word associations")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--cross_validate", action="store_true")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = ROOT / "outputs" / datetime.now().strftime("number_context_%Y%m%d_%H%M%S_%f")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_name = "cross_validation.log" if args.cross_validate else "run.log"
    with (args.run_dir / log_name).open("a", encoding="utf-8") as log:
        original = sys.stdout
        sys.stdout = Tee(original, log)
        try:
            run(args)
        finally:
            sys.stdout = original
