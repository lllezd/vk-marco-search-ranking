"""Проверка гипотез на одном разбиении с общим бюджетом времени."""

import argparse
import csv
import gc
import json
import io
import os
import re
import shutil
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import ndcg_per_query
from neural import check_gpu, read_query_texts, score_manifest
from solution import (
    STATIC_NAMES,
    bm25f_scores,
    load_features,
    load_neural_scores,
    neural_signature,
    predict_ranker,
    tokenize,
    validation_mask,
)
from train import train


HYPOTHESES = {
    "baseline": "Текущий гибрид BGE и 24 текстовых признаков",
    "exact_terms": "Отдельный учёт чисел и обозначений моделей в запросе",
    "query_context": "Оценка документа относительно конкурентов того же запроса",
    "two_encoders": "Контроль: полезна ли оценка первой нейросети дополнительно к BGE",
    "second_bm25": "Контроль: второй по BM25 фрагмент для фиксированного числа кандидатов",
    "second_complement": "Фрагмент, содержащий недостающие в первом фрагменте слова",
    "adaptive_complement": "Тот же бюджет фрагментов направляется на запросы с близкими оценками лидеров",
    "random_complement": "Контроль: тот же бюджет распределяется между запросами случайно",
    "second_complement_small": "Дополняющий фрагмент при малом фиксированном бюджете",
    "adaptive_complement_small": "Выборочное чтение при том же малом бюджете",
    "combined_features": "Совместная проверка полезных групп признаков после отдельных сравнений",
    "global_anchor": "Контроль: совпадение самого редкого в корпусе слова запроса",
    "local_anchor": "Совпадение слова запроса, различающего кандидатов текущей выдачи",
    "local_coverage": "Покрытие запроса с весами по редкости слов среди его кандидатов",
    "baseline_repeat": "Повтор базового гибрида на другом разбиении",
}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def query_groups(data):
    order = np.argsort(data["query_ids"], kind="stable")
    boundaries = np.flatnonzero(data["query_ids"][order][1:] != data["query_ids"][order][:-1]) + 1
    return np.split(order, boundaries)


def numeric_features(data, queries):
    words = {qid: sorted(set(tokenize(text))) for qid, text in queries.items()}
    vocabulary = sorted({term for terms in words.values() for term in terms})
    if len(vocabulary) != len(data["idf"]):
        raise ValueError("Query vocabulary differs from the text cache")
    result, names = [], []
    match_rows, match_terms = data["match_rows"], data["match_terms"]
    for kind, predicate in (
        ("numeric", lambda term: any(char.isdigit() for char in term)),
        (
            "identifier",
            lambda term: (
                any(char.isdigit() for char in term) and any(char.isalpha() for char in term)
            ),
        ),
    ):
        term_flags = np.asarray([predicate(term) for term in vocabulary])
        query_count = {qid: sum(predicate(term) for term in terms) for qid, terms in words.items()}
        denominator = np.asarray([query_count[qid] for qid in data["query_ids"]], dtype=np.float32)
        names.append(kind + "_query_terms")
        result.append(denominator)
        for zone in ("title", "body"):
            matches = np.bincount(
                match_rows,
                weights=(data[zone + "_tf"] > 0) * term_flags[match_terms],
                minlength=len(denominator),
            )
            names.append(kind + "_" + zone + "_coverage")
            result.append(matches / np.maximum(denominator, 1))
    return np.column_stack(result).astype(np.float32), names


def query_term_features(data):
    """Два признака; локальная частота считается отдельно для каждого запроса."""
    query_ids, row_groups, group_sizes = np.unique(
        data["query_ids"], return_inverse=True, return_counts=True
    )
    rows, terms = data["match_rows"], data["match_terms"]
    vocabulary_size = len(data["idf"])
    keys, inverse, frequencies = np.unique(
        row_groups[rows].astype(np.int64) * vocabulary_size + terms,
        return_inverse=True,
        return_counts=True,
    )
    key_groups = keys // vocabulary_size
    key_terms = keys % vocabulary_size
    if np.any(frequencies > group_sizes[key_groups]):
        raise ValueError("A query term occurs more than once per candidate in the sparse cache")
    local_idf = np.log((group_sizes[key_groups] + 1.0) / (frequencies + 1.0))
    global_idf = data["idf"][key_terms]
    choices = {}
    for name, order in (
        ("global_anchor", np.lexsort((key_terms, -global_idf, key_groups))),
        ("local_anchor", np.lexsort((key_terms, -global_idf, -local_idf, key_groups))),
    ):
        first = np.r_[True, key_groups[order][1:] != key_groups[order][:-1]]
        selected = np.full(len(query_ids), -1, dtype=np.int64)
        if len(order):
            selected[key_groups[order[first]]] = order[first]
        choices[name] = selected
    variants = {}
    size = len(data["labels"])
    for name, selected in choices.items():
        is_anchor = inverse == selected[row_groups[rows]]
        columns = [
            np.bincount(rows, weights=is_anchor * (data[zone + "_tf"] > 0), minlength=size)
            for zone in ("title", "body")
        ]
        variants[name] = (
            np.column_stack(columns).astype(np.float32),
            ["key_title_match", "key_body_match"],
        )
    denominator = np.bincount(key_groups, weights=local_idf, minlength=len(query_ids))[row_groups]
    columns = [
        np.bincount(rows, weights=local_idf[inverse] * (data[zone + "_tf"] > 0), minlength=size)
        / np.maximum(denominator, 1e-30)
        for zone in ("title", "body")
    ]
    variants["local_coverage"] = (
        np.column_stack(columns).astype(np.float32),
        ["local_idf_title_coverage", "local_idf_body_coverage"],
    )
    diagnostics = {"query_ids": query_ids, "candidate_counts": group_sizes}
    for name, selected in choices.items():
        valid = selected >= 0
        chosen_terms = np.full(len(query_ids), -1, dtype=np.int64)
        chosen_df = np.zeros(len(query_ids), dtype=np.int64)
        chosen_terms[valid] = key_terms[selected[valid]]
        chosen_df[valid] = frequencies[selected[valid]]
        diagnostics[name + "_terms"] = chosen_terms
        diagnostics[name + "_df"] = chosen_df
    return variants, diagnostics


def context_features(data, scores, lexical, groups):
    names = [
        "neural_query_zscore",
        "neural_gap_to_best",
        "neural_rank_fraction",
        "lexical_rank_fraction",
        "neural_lexical_rank_difference",
        "query_neural_top_gap",
        "query_top5_agreement",
    ]
    result = np.zeros((len(scores), len(names)), dtype=np.float32)
    uncertainty = {}
    for rows in groups:
        count = len(rows)
        values = scores[rows].astype(np.float64)
        scale = max(float(values.std()), 1e-6)
        neural_order = np.lexsort((data["object_ids"][rows], -values))
        lexical_order = np.lexsort((data["object_ids"][rows], -lexical[rows]))
        neural_rank = np.empty(count)
        lexical_rank = np.empty(count)
        neural_rank[neural_order] = np.arange(count) / max(count - 1, 1)
        lexical_rank[lexical_order] = np.arange(count) / max(count - 1, 1)
        gap = (
            float((values[neural_order[0]] - values[neural_order[1]]) / scale) if count > 1 else 0.0
        )
        top = min(5, count)
        agreement = len(set(neural_order[:top]) & set(lexical_order[:top])) / top
        result[rows] = np.column_stack(
            (
                (values - values.mean()) / scale,
                values.max() - values,
                neural_rank,
                lexical_rank,
                neural_rank - lexical_rank,
                np.full(count, gap),
                np.full(count, agreement),
            )
        )
        uncertainty[str(data["query_ids"][rows[0]])] = gap
    return result, names, uncertainty


def select_rereads(data, scores, groups, uncertainty, top_k, priority="uncertainty"):
    """В каждом разделе adaptive получает ровно столько же пар, сколько uniform."""
    size = len(scores)
    uniform, adaptive = np.zeros(size, dtype=bool), np.zeros(size, dtype=bool)
    n_train = int(data["n_train"])
    valid = validation_mask(data)
    pools = defaultdict(list)
    body_column = STATIC_NAMES.index("body_length")
    for rows in groups:
        eligible = rows[data["static"][rows, body_column] > 200]
        if not len(eligible):
            continue
        order = np.lexsort((data["object_ids"][eligible], -scores[eligible]))
        eligible = eligible[order]
        qid = str(data["query_ids"][rows[0]])
        pool = "test" if rows[0] >= n_train else ("valid" if valid[rows[0]] else "train")
        pools[pool].append((qid, eligible))
    counts = {}
    if priority not in ("uncertainty", "random"):
        raise ValueError("Unknown passage allocation priority")
    rng = np.random.default_rng(42)
    for pool, items in pools.items():
        target = 0
        assigned = {}
        for qid, rows in items:
            uniform[rows[:top_k]] = True
            target += min(top_k, len(rows))
            assigned[qid] = min(max(1, top_k // 2), len(rows))
        remaining = target - sum(assigned.values())
        ordered = (
            sorted(items, key=lambda item: (uncertainty[item[0]], item[0]))
            if priority == "uncertainty"
            else [items[index] for index in rng.permutation(len(items))]
        )
        for qid, rows in ordered:
            addition = min(remaining, min(2 * top_k, len(rows)) - assigned[qid])
            assigned[qid] += addition
            remaining -= addition
        if remaining:
            raise ValueError("Could not allocate the adaptive passage budget")
        for qid, rows in items:
            adaptive[rows[: assigned[qid]]] = True
        name = "adaptive" if priority == "uncertainty" else "random"
        counts[pool] = {"uniform": target, name: sum(assigned.values())}
    return uniform, adaptive, counts


def plan_rereads(data, scores, groups, uncertainty, hours, available_seconds, rate):
    """Выбираем объём по времени до просмотра результатов новых экспериментов."""
    extended = hours >= 3
    sizes = (12, 10, 8, 6, 4, 2) if extended else (4, 2)
    for top_k in sizes:
        uniform, adaptive, allocation = select_rereads(data, scores, groups, uncertainty, top_k)
        union = uniform | adaptive
        random_mask, random_allocation = None, {}
        if extended:
            _, random_mask, random_allocation = select_rereads(
                data, scores, groups, uncertainty, top_k, priority="random"
            )
            union |= random_mask
        calls = int(uniform.sum() + union.sum())
        estimate = calls / rate * 1.25
        if estimate <= available_seconds or top_k == sizes[-1]:
            break
    small_masks, small_allocation = {}, {}
    small_k = 0
    if extended and top_k >= 4:
        small_k = 4 if top_k >= 8 else 2
        small_uniform, small_adaptive, small_allocation = select_rereads(
            data, scores, groups, uncertainty, small_k
        )
        if np.any((small_uniform | small_adaptive) & ~uniform):
            raise ValueError("Small-budget passages must be covered by the large-budget cache")
        small_masks = {"uniform_small": small_uniform, "adaptive_small": small_adaptive}
    info = {
        "top_k": top_k,
        "allocation": allocation,
        "random_allocation": random_allocation,
        "small_top_k": small_k,
        "small_allocation": small_allocation,
        "inference_calls_upper_bound": calls,
        "previous_pairs_per_second": rate,
        "estimated_seconds_with_margin": estimate,
        "gpu_budget_seconds": max(0, available_seconds),
        "random_seed": 42,
    }
    return uniform, adaptive, random_mask, small_masks, info


def extra_passages(body, query_terms, idf, word_limit=200):
    """Второй BM25-блок и блок с новыми словами относительно первого."""
    words = body.split()
    if len(words) <= word_limit:
        return None
    blocks, scores, present = [], [], []
    for start in range(0, len(words), word_limit):
        text = " ".join(words[start : start + word_limit])
        tokens = tokenize(text)
        counts = Counter(tokens)
        norm = 1.2 * (0.25 + 0.75 * len(tokens) / word_limit)
        score = sum(
            idf.get(term, 0.0) * counts[term] * 2.2 / (counts[term] + norm)
            for term in query_terms
            if counts[term]
        )
        blocks.append(text[:6000])
        scores.append(score)
        present.append(set(query_terms) & counts.keys())
    order = sorted(range(len(blocks)), key=lambda index: (-scores[index], index))
    first, second = order[:2]
    missing = set(query_terms) - present[first]
    new_weight = [sum(idf.get(term, 0.0) for term in missing & terms) for terms in present]
    complement = max(order[1:], key=lambda index: (new_weight[index], scores[index], -index))
    total_weight = max(sum(idf.get(term, 0.0) for term in query_terms), 1e-30)
    return (
        blocks[second],
        blocks[complement],
        new_weight[second] / total_weight,
        new_weight[complement] / total_weight,
    )


def save_passage_cache(path, arrays, manifest):
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary, **arrays, manifest=np.asarray(json.dumps(manifest, sort_keys=True))
    )
    temporary.replace(path)


def score_rereads(
    data,
    queries,
    base_scores,
    uniform,
    adaptive,
    model_dir,
    run_dir,
    base_manifest,
    deadline,
    batch_size=8,
    data_dir=None,
    random_mask=None,
    small_masks=None,
):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    current = score_manifest(data, model_dir, 512, 200)
    if neural_signature(current) != neural_signature(base_manifest):
        raise ValueError("BGE weights differ from the original score cache")
    torch = check_gpu()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
        )
        .to("cuda")
        .eval()
    )
    size = len(base_scores)
    arrays = {
        "bm25_score": np.full(size, np.nan, dtype=np.float32),
        "complement_score": np.full(size, np.nan, dtype=np.float32),
        "bm25_new_coverage": np.zeros(size, dtype=np.float32),
        "complement_new_coverage": np.zeros(size, dtype=np.float32),
        "has_second": np.zeros(size, dtype=bool),
        "uniform": uniform,
        "adaptive": adaptive,
    }
    union = uniform | adaptive
    if random_mask is not None:
        arrays["random"] = random_mask
        union |= random_mask
    for name, mask in (small_masks or {}).items():
        if np.any(mask & ~union):
            raise ValueError("Requested small-budget passages are outside the inference cache")
        arrays[name] = mask
    manifest = {
        "version": 1,
        "data": current["data"],
        "neural_signature": neural_signature(current),
        "selection": "top_gap_equal_budget",
        "passage_selection": "missing_idf_then_bm25",
        "random_seed": 42,
    }
    cache_path = run_dir / "passage_scores.npz"
    vocabulary = sorted({term for text in queries.values() for term in tokenize(text)})
    idf = dict(zip(vocabulary, data["idf"].tolist()))
    terms = {qid: sorted(set(tokenize(text))) for qid, text in queries.items()}
    pending = defaultdict(list)
    for row in np.flatnonzero(union):
        pending[str(data["document_ids"][row])].append(int(row))
    batch_queries, batch_texts, batch_targets = [], [], []
    started = perf_counter()
    processed = 0
    inference_seconds = 0.0
    total_requested = int(uniform.sum() + union.sum())

    def flush():
        nonlocal processed, inference_seconds
        if not batch_queries:
            return
        if perf_counter() >= deadline:
            raise TimeoutError("Extra passage inference reached its time budget")
        inputs = tokenizer(
            batch_queries,
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {key: value.to("cuda") for key, value in inputs.items()}
        batch_started = perf_counter()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            values = model(**inputs).logits[:, 0].float().cpu().numpy()
        inference_seconds += perf_counter() - batch_started
        if not np.isfinite(values).all():
            raise ValueError("Non-finite extra passage score")
        for value, targets in zip(values, batch_targets):
            for name, row in targets:
                arrays[name][row] = value
        processed += len(values)
        batch_queries.clear()
        batch_texts.clear()
        batch_targets.clear()
        if processed <= batch_size or processed % (100 * batch_size) == 0:
            save_passage_cache(cache_path, arrays, manifest)
            rate = processed / max(inference_seconds, 1e-6)
            print(
                f"[passages] inference_calls={processed}, upper_bound={total_requested}, "
                f"pairs_per_second={rate:.1f}, elapsed_seconds={perf_counter() - started:.1f}",
                flush=True,
            )

    def enqueue(query, text, targets):
        batch_queries.append(query)
        batch_texts.append(text)
        batch_targets.append(targets)
        if len(batch_queries) >= batch_size:
            flush()

    try:
        with ((data_dir or ROOT / "data") / "vkmarco-docs.tsv").open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if perf_counter() >= deadline:
                    raise TimeoutError("Extra passage inference reached its time budget")
                document_id, _, title, body = line.rstrip("\r\n").split("\t", 3)
                rows = pending.pop(document_id, None)
                if rows is not None:
                    for row in rows:
                        qid = str(data["query_ids"][row])
                        passages = extra_passages(body, terms[qid], idf)
                        if passages is None:
                            if uniform[row]:
                                arrays["bm25_score"][row] = base_scores[row]
                            arrays["complement_score"][row] = base_scores[row]
                            continue
                        second, complement, second_coverage, complement_coverage = passages
                        arrays["has_second"][row] = True
                        arrays["bm25_new_coverage"][row] = second_coverage
                        arrays["complement_new_coverage"][row] = complement_coverage
                        title_prefix = title[:400] + "\n"
                        if uniform[row] and second == complement:
                            enqueue(
                                queries[qid],
                                title_prefix + second,
                                [("bm25_score", row), ("complement_score", row)],
                            )
                        else:
                            if uniform[row]:
                                enqueue(queries[qid], title_prefix + second, [("bm25_score", row)])
                            enqueue(
                                queries[qid], title_prefix + complement, [("complement_score", row)]
                            )
                if not pending:
                    break
                if number % 250_000 == 0:
                    print(
                        f"[scan] documents={number}, remaining_documents={len(pending)}", flush=True
                    )
        flush()
        if pending:
            raise ValueError(f"Missing {len(pending)} documents for passage inference")
    finally:
        save_passage_cache(cache_path, arrays, manifest)
        model = None
        gc.collect()
        torch.cuda.empty_cache()
    if not np.isfinite(arrays["bm25_score"][uniform]).all():
        raise ValueError("Incomplete fixed BM25 passage scores")
    if not np.isfinite(arrays["complement_score"][union]).all():
        raise ValueError("Incomplete complementary passage scores")
    stats = {
        "inference_calls": processed,
        "inference_seconds": inference_seconds,
        "elapsed_seconds": perf_counter() - started,
        "uniform_slots": int(uniform.sum()),
        "adaptive_slots": int(adaptive.sum()),
        "uniform_actual_second": int((uniform & arrays["has_second"]).sum()),
        "adaptive_actual_second": int((adaptive & arrays["has_second"]).sum()),
    }
    for name in ("random", "uniform_small", "adaptive_small"):
        if name in arrays:
            stats[name + "_slots"] = int(arrays[name].sum())
            stats[name + "_actual_second"] = int((arrays[name] & arrays["has_second"]).sum())
    write_json(run_dir / "passage_inference.json", stats)
    return arrays, stats


def passage_features(base_scores, arrays, mode):
    mask_name = {
        "adaptive_complement": "adaptive",
        "random_complement": "random",
        "second_complement_small": "uniform_small",
        "adaptive_complement_small": "adaptive_small",
    }.get(mode, "uniform")
    mask = arrays[mask_name]
    prefix = "bm25" if mode == "second_bm25" else "complement"
    if not np.isfinite(arrays[prefix + "_score"][mask]).all():
        raise ValueError("Cannot train using incomplete passage scores")
    second = np.where(mask, arrays[prefix + "_score"], base_scores)
    available = mask & arrays["has_second"]
    names = [
        "second_score",
        "second_gain",
        "second_delta",
        "second_available",
        "second_new_coverage",
    ]
    result = np.column_stack(
        (
            second,
            np.maximum(second - base_scores, 0),
            second - base_scores,
            available,
            np.where(mask, arrays[prefix + "_new_coverage"], 0),
        )
    )
    return result.astype(np.float32), names


def save_extra(path, data, matrix, names, hypothesis, provenance):
    if matrix.shape != (len(data["labels"]), len(names)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid generated features")
    manifest = {
        "version": 1,
        "data": json.loads(str(data["manifest"].item())),
        "hypothesis": hypothesis,
        "provenance": provenance,
    }
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary,
        features=matrix,
        names=np.asarray(names),
        manifest=np.asarray(json.dumps(manifest, sort_keys=True)),
    )
    temporary.replace(path)


def validation_quality(path, data, seed=42):
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        with ZipFile(path.parent / "validation_predictions.zip") as archive:
            text = archive.read(path.name).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    ids = np.asarray([int(row["ObjectId"]) for row in rows])
    expected = np.flatnonzero(validation_mask(data, seed=seed)) + 1
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError("Validation query split differs from the baseline")
    indices = ids - 1
    queries = [row["QueryId"] for row in rows]
    labels = [int(row["Label"]) for row in rows]
    if queries != data["query_ids"][indices].tolist() or labels != data["labels"][indices].tolist():
        raise ValueError("Validation rows differ from source labels")
    return ndcg_per_query(labels, [float(row["Score"]) for row in rows], queries, ids)


def compare_quality(baseline, candidate, queries):
    ids = sorted(baseline)
    if set(candidate) != set(ids):
        raise ValueError("Cannot compare different validation queries")
    differences = np.asarray([candidate[qid] - baseline[qid] for qid in ids])
    rng = np.random.default_rng(42)
    means = [
        differences[rng.integers(0, len(ids), size=(100, len(ids)))].mean(axis=1) for _ in range(20)
    ]
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975])
    slices = {}
    for name, condition in (
        ("with_numbers", lambda text: bool(re.search(r"\d", text))),
        ("without_numbers", lambda text: not re.search(r"\d", text)),
    ):
        selected = [qid for qid in ids if condition(queries[qid])]
        if selected:
            slices[name] = {
                "queries": len(selected),
                "baseline": float(np.mean([baseline[qid] for qid in selected])),
                "candidate": float(np.mean([candidate[qid] for qid in selected])),
            }
    return {
        "delta": float(differences.mean()),
        "bootstrap_low": float(low),
        "bootstrap_high": float(high),
        "better_queries": int((differences > 1e-12).sum()),
        "worse_queries": int((differences < -1e-12).sum()),
        "slices": slices,
    }


def cross_validate_features(data, variants, run_dir, threads=8, iterations=395):
    """Сравнение новых признаков на тех же пяти частях с готовыми базовыми прогнозами."""
    from catboost import CatBoostRanker
    from train import ranking_pool

    reference = ROOT / "outputs/number_context_20261206_152441_080199"
    with np.load(reference / "number_context.features.npz", allow_pickle=False) as archive:
        if json.loads(str(archive["manifest"].item()))["data"] != json.loads(
            str(data["manifest"].item())
        ):
            raise ValueError("Cross-validation reference uses different input files")
    with np.load(reference / "cv_predictions.npz", allow_pickle=False) as archive:
        if not archive["completed"].all():
            raise ValueError("Baseline cross-validation is incomplete")
        assignments, baseline_scores = archive["assignments"], archive["scores"][:, :2]
    n_train = int(data["n_train"])
    names = list(variants)
    plan = {
        "iterations": iterations,
        "model_seed": 42,
        "folds": 5,
        "reference": str(reference),
        "features": {name: columns for name, (_, columns) in variants.items()},
        "data": json.loads(str(data["manifest"].item())),
    }
    plan_path = run_dir / "cv_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Cross-validation settings changed")
    write_json(plan_path, plan)
    scores = np.full((n_train, len(names)), np.nan, dtype=np.float64)
    completed = np.zeros((5, len(names)), dtype=bool)
    checkpoint = run_dir / "cv_predictions.npz"
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as archive:
            if not np.array_equal(archive["assignments"], assignments):
                raise ValueError("Cross-validation folds changed")
            scores, completed = archive["scores"], archive["completed"]
    for fold in range(5):
        train_rows, valid_rows = (
            np.flatnonzero(assignments != fold),
            np.flatnonzero(assignments == fold),
        )
        if set(data["query_ids"][train_rows]) & set(data["query_ids"][valid_rows]):
            raise ValueError("Query leakage between folds")
        for column, name in enumerate(names):
            if completed[fold, column]:
                continue
            features, feature_names = variants[name]
            pool, _ = ranking_pool(data, features, feature_names, train_rows)
            model = CatBoostRanker(
                iterations=iterations,
                depth=6,
                learning_rate=0.05,
                l2_leaf_reg=8,
                loss_function="YetiRank",
                random_seed=42,
                task_type="CPU",
                thread_count=threads,
                allow_writing_files=False,
            )
            print(f"[cv] fold={fold + 1}/5, variant={name}, trees={iterations}", flush=True)
            model.fit(pool, verbose=100)
            scores[valid_rows, column] = model.predict(features[valid_rows])
            completed[fold, column] = True
            temporary = checkpoint.with_name("cv_predictions.tmp.npz")
            np.savez_compressed(
                temporary, scores=scores, completed=completed, assignments=assignments
            )
            temporary.replace(checkpoint)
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
            del pool, model
    if not np.isfinite(scores).all():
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
    for column, name in enumerate(("baseline_395", "baseline_539")):
        quality[name] = ndcg_per_query(
            data["labels"][:n_train],
            baseline_scores[:, column],
            data["query_ids"][:n_train],
            data["object_ids"][:n_train],
        )
    return quality, assignments


def verify_submission(data, model_file, extra_file, submission):
    scores = predict_ranker(data, model_file, ROOT / "outputs/bge_scores.npz", extra_file)
    with submission.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ObjectId", "Score"]:
            raise ValueError("Invalid submission header")
        rows = list(reader)
    expected = data["object_ids"][int(data["n_train"]) :]
    if [int(row["ObjectId"]) for row in rows] != expected.tolist():
        raise ValueError("Submission ObjectId differ from objects.csv")
    saved = np.asarray([float(row["Score"]) for row in rows])
    if not np.isfinite(saved).all() or not np.array_equal(saved, scores):
        raise ValueError("Submission does not match the saved model")


def save_summary(run_dir, results):
    columns = [
        "variant",
        "hypothesis",
        "ndcg_at_10",
        "delta",
        "bootstrap_low",
        "bootstrap_high",
        "trees",
        "features",
        "fit_seconds",
        "top_k",
        "reread_slots",
        "reread_actual_second",
        "better_queries",
        "worse_queries",
        "model",
        "extra_features",
        "submission",
        "status",
    ]
    with (run_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    write_json(run_dir / "results.json", results)


def append_journal(run_dir, result):
    journal = ROOT / "outputs/experiments.csv"
    with journal.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns, rows = reader.fieldnames, list(reader)
    entry = {
        "step": max(int(row["step"]) for row in rows) + 1,
        "variant": run_dir.name + "/" + result["variant"],
        "operation": "feature_ablation",
        "validation_queries": 2908,
        "ndcg_at_10": f"{result['ndcg_at_10']:.6f}",
        "public_score": "",
        "elapsed_seconds": f"{result['fit_seconds']:.1f}",
        "reason": result["hypothesis"],
        "metrics_file": str(Path(run_dir.name) / (result["variant"] + ".training.json")),
    }
    with journal.open("a", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=columns).writerow(entry)


def fit_variant(
    name,
    matrix,
    names,
    data,
    queries,
    baseline,
    run_dir,
    provenance,
    threads,
    seed=42,
    artifact_prefix=None,
):
    print(f"\n[experiment] {name}: {HYPOTHESES[name]}", flush=True)
    prefix = artifact_prefix or name
    extra_file = run_dir / (prefix + ".features.npz") if matrix is not None else None
    if extra_file is not None:
        save_extra(extra_file, data, matrix, names, HYPOTHESES[name], provenance)
    model_file = run_dir / (prefix + ".cbm")
    submission = run_dir / (prefix + "_submission.csv")
    args = SimpleNamespace(
        data_dir=ROOT / "data",
        cache_file=ROOT / "outputs/text_features.npz",
        neural_scores=ROOT / "outputs/bge_scores.npz",
        extra_features=extra_file,
        model_file=model_file,
        submission_file=submission,
        iterations=1500,
        depth=6,
        learning_rate=0.05,
        early_stopping_rounds=100,
        threads=threads,
        seed=seed,
        valid_fraction=0.2,
    )
    metrics = train(args)
    quality = validation_quality(model_file.with_suffix(".validation.csv"), data, seed)
    comparison = compare_quality(quality if baseline is None else baseline, quality, queries)
    verify_submission(data, model_file, extra_file, submission)
    metrics["hypothesis"] = HYPOTHESES[name]
    metrics["comparison_with_bge_hybrid"] = comparison
    metrics["submission_verified"] = True
    write_json(model_file.with_suffix(".training.json"), metrics)
    result = dict(
        variant=prefix,
        method_variant=name,
        seed=seed,
        hypothesis=HYPOTHESES[name],
        ndcg_at_10=metrics["validation_ndcg_at_10"],
        trees=metrics["best_trees"],
        features=len(metrics["features"]),
        fit_seconds=metrics["elapsed_seconds"],
        model=str(model_file),
        extra_features=str(extra_file) if extra_file is not None else "",
        submission=str(submission),
        status="completed",
        **comparison,
    )
    if "passage_policy" in provenance:
        policy = {
            "random_complement": "random",
            "adaptive_complement": "adaptive",
            "second_complement_small": "uniform_small",
            "adaptive_complement_small": "adaptive_small",
        }.get(name, "uniform")
        inference = provenance["shared_inference"]
        result.update(
            top_k=provenance["top_k"],
            reread_slots=inference[policy + "_slots"],
            reread_actual_second=inference[policy + "_actual_second"],
        )
    append_journal(run_dir, result)
    print(
        f"[result] {name}: nDCG@10={result['ndcg_at_10']:.6f}, "
        f"delta={result['delta']:+.6f}, bootstrap=[{result['bootstrap_low']:+.6f}, "
        f"{result['bootstrap_high']:+.6f}]",
        flush=True,
    )
    return result


class Tee:
    def __init__(self, original, file):
        self.original, self.file = original, file

    def write(self, text):
        self.original.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.original.flush()
        self.file.flush()


def save_best(run_dir, best, details=None):
    best_path = run_dir / "best_submission.csv"
    shutil.copyfile(best["submission"], best_path)
    info = dict(best, **(details or {}), best_submission=str(best_path))
    extra_flag = f' --extra_features "{best["extra_features"]}"' if best["extra_features"] else ""
    command = (
        f'& "{ROOT / ".venv/Scripts/python.exe"}" "{ROOT / "solution.py"}" "{ROOT / "data"}"'
        f' --model_file "{best["model"]}" --neural_scores "{ROOT / "outputs/bge_scores.npz"}"'
        f' --cache_file "{ROOT / "outputs/text_features.npz"}"'
        f'{extra_flag} --submission_file "{run_dir / "reproduced_submission.csv"}"'
    )
    info["reproduce_command"] = command
    write_json(run_dir / "best.json", info)
    (run_dir / "reproduce.ps1").write_text(command + "\n", encoding="utf-8-sig")
    return best_path


def confirmed_gain(candidate, confirmations):
    deltas = [row["delta"] for row in confirmations]
    return bool(
        candidate is not None
        and candidate["bootstrap_low"] > 0
        and len(deltas) >= 2
        and np.mean(deltas) > 0
        and sum(delta > 0 for delta in deltas) >= int(np.ceil(0.75 * len(deltas)))
    )


def run_query_terms(args, run_dir):
    started = perf_counter()
    deadline = started + args.hours * 3600
    data = load_features(ROOT / "data", ROOT / "outputs/text_features.npz")
    queries = read_query_texts(ROOT / "data")
    _, neural_manifest = load_neural_scores(data, ROOT / "outputs/bge_scores.npz")
    baseline_quality = validation_quality(ROOT / "outputs/bge_hybrid.validation.csv", data)
    baseline_metrics = json.loads(
        (ROOT / "outputs/bge_hybrid.training.json").read_text(encoding="utf-8")
    )
    baseline_value = float(np.mean(list(baseline_quality.values())))
    if abs(baseline_value - baseline_metrics["validation_ndcg_at_10"]) > 1e-12:
        raise ValueError("Baseline metric does not match its saved predictions")
    verify_submission(
        data, ROOT / "outputs/bge_hybrid.cbm", None, ROOT / "outputs/bge_hybrid_submission.csv"
    )
    feature_sets, diagnostics = query_term_features(data)
    np.savez_compressed(run_dir / "query_terms.npz", **diagnostics)
    names = ("global_anchor", "local_anchor", "local_coverage")
    confirmation_seeds = (17, 2026, 123, 7)
    provenance = {
        "bge_signature": neural_signature(neural_manifest),
        "feature_rule": "candidate_df_without_labels_v1",
    }
    plan = {
        "focus": "query_terms",
        "hours": args.hours,
        "primary_seed": 42,
        "hypotheses": {name: HYPOTHESES[name] for name in names},
        "local_idf": "log((candidate_count + 1) / (candidate_df + 1))",
        "absent_terms": "Terms absent from every candidate cannot distinguish the candidates",
        "confirmation_seeds": list(confirmation_seeds),
        "selection_rule": (
            "Choose one method on seed 42. Recommend it only when its primary paired "
            "bootstrap lower bound is positive, at least two confirmation pairs complete, "
            "at least 75% of confirmation deltas are positive and their mean is positive. "
            "Always submit the seed-42 model, not an ensemble."
        ),
        "data": json.loads(str(data["manifest"].item())),
        **provenance,
    }
    write_json(run_dir / "plan.json", plan)
    baseline = {
        "variant": "baseline",
        "method_variant": "baseline",
        "seed": 42,
        "hypothesis": HYPOTHESES["baseline"],
        "status": "completed",
        "ndcg_at_10": baseline_value,
        "delta": 0.0,
        "fit_seconds": 0,
        "trees": baseline_metrics["best_trees"],
        "features": 25,
        "model": str(ROOT / "outputs/bge_hybrid.cbm"),
        "extra_features": "",
        "submission": str(ROOT / "outputs/bge_hybrid_submission.csv"),
    }
    results = [baseline]
    confirmations = []
    save_summary(run_dir, results)
    save_best(run_dir, baseline, {"selection_status": "experiments_running"})

    def try_fit(name, matrix, columns, reference, seed=42, prefix=None):
        try:
            result = fit_variant(
                name,
                matrix,
                columns,
                data,
                queries,
                reference,
                run_dir,
                provenance | {"seed": seed},
                args.threads,
                seed=seed,
                artifact_prefix=prefix,
            )
            results.append(result)
            return result
        except Exception as error:
            traceback.print_exc()
            results.append(
                {
                    "variant": prefix or name,
                    "method_variant": name,
                    "seed": seed,
                    "hypothesis": HYPOTHESES[name],
                    "status": "failed",
                    "error": str(error),
                }
            )
            return None
        finally:
            save_summary(run_dir, results)
            gc.collect()

    for name in names:
        elapsed = [row["fit_seconds"] for row in results if row.get("fit_seconds", 0) > 0]
        if deadline - perf_counter() < max(300, max(elapsed, default=180) * 1.4):
            results.append(
                {"variant": name, "hypothesis": HYPOTHESES[name], "status": "skipped_time_budget"}
            )
            continue
        matrix, columns = feature_sets[name]
        try_fit(name, matrix, columns, baseline_quality)
    candidates = [
        row for row in results if row["status"] == "completed" and row["variant"] in names
    ]
    candidate = max(candidates, key=lambda row: row["ndcg_at_10"]) if candidates else None
    if candidate is not None:
        write_json(run_dir / "candidate.json", candidate)
        name = candidate["method_variant"]
        matrix, columns = feature_sets[name]
        for seed in confirmation_seeds:
            elapsed = [row["fit_seconds"] for row in results if row.get("fit_seconds", 0) > 0]
            required = 2.8 * max(elapsed, default=180) + 120
            if deadline - perf_counter() < required:
                print(
                    f"[confirmation_stop] next_seed={seed}, reserved_seconds={required:.0f}",
                    flush=True,
                )
                break
            print(f"\n[confirmation] seed={seed}, candidate={name}", flush=True)
            reference = try_fit(
                "baseline_repeat", None, [], None, seed, prefix=f"seed{seed}_baseline"
            )
            if reference is None:
                continue
            reference_quality = validation_quality(
                Path(reference["model"]).with_suffix(".validation.csv"), data, seed
            )
            repeated = try_fit(
                name, matrix, columns, reference_quality, seed, prefix=f"seed{seed}_{name}"
            )
            if repeated is None:
                continue
            pair = {
                "seed": seed,
                "baseline": reference["ndcg_at_10"],
                "candidate": repeated["ndcg_at_10"],
                "delta": repeated["delta"],
            }
            confirmations.append(pair)
            write_json(run_dir / "confirmations.json", confirmations)
            print(f"[confirmation_result] seed={seed}, delta={pair['delta']:+.6f}", flush=True)
    stable = confirmed_gain(candidate, confirmations)
    best = candidate if stable else baseline
    details = {
        "selection_status": "confirmed_gain" if stable else "baseline_kept",
        "candidate_variant": candidate["variant"] if candidate else None,
        "confirmations": confirmations,
        "elapsed_seconds": perf_counter() - started,
        "selection_rule": plan["selection_rule"],
    }
    best_path = save_best(run_dir, best, details)
    save_summary(run_dir, results)
    print("\n[summary] primary split, seed=42", flush=True)
    for row in sorted([baseline] + candidates, key=lambda item: -item["ndcg_at_10"]):
        print(
            f"{row['variant']:24s} nDCG@10={row['ndcg_at_10']:.6f} delta={row['delta']:+.6f}",
            flush=True,
        )
    for row in confirmations:
        print(
            f"[confirmation] seed={row['seed']}, baseline={row['baseline']:.6f}, "
            f"candidate={row['candidate']:.6f}, delta={row['delta']:+.6f}",
            flush=True,
        )
    print(
        f"[best] variant={best['variant']}, selection={details['selection_status']}, "
        f"submission={best_path}",
        flush=True,
    )
    print(
        f"[finished] directory={run_dir}, elapsed_minutes={(perf_counter() - started) / 60:.1f}",
        flush=True,
    )


def run(args, run_dir):
    started = perf_counter()
    deadline = started + args.hours * 3600
    data = load_features(ROOT / "data", ROOT / "outputs/text_features.npz")
    queries = read_query_texts(ROOT / "data")
    bge, bge_manifest = load_neural_scores(data, ROOT / "outputs/bge_scores.npz")
    baseline = validation_quality(ROOT / "outputs/bge_hybrid.validation.csv", data)
    baseline_metrics = json.loads(
        (ROOT / "outputs/bge_hybrid.training.json").read_text(encoding="utf-8")
    )
    baseline_value = float(np.mean(list(baseline.values())))
    if abs(baseline_value - baseline_metrics["validation_ndcg_at_10"]) > 1e-12:
        raise ValueError("Baseline metric does not match its saved predictions")
    verify_submission(
        data, ROOT / "outputs/bge_hybrid.cbm", None, ROOT / "outputs/bge_hybrid_submission.csv"
    )
    groups = query_groups(data)
    lexical = bm25f_scores(data)
    context, context_names, uncertainty = context_features(data, bge, lexical, groups)
    provenance = {
        "bge_signature": neural_signature(bge_manifest),
        "seed": 42,
        "valid_fraction": 0.2,
    }
    plan = {
        "hypotheses": HYPOTHESES,
        "hours": args.hours,
        "baseline_ndcg": baseline_value,
        "baseline_public": baseline_metrics.get("kaggle_public_score"),
        "data": json.loads(str(data["manifest"].item())),
        **provenance,
    }
    plan["combination_rule"] = (
        "Combine at least two own feature groups only if each beats baseline "
        "with a positive paired bootstrap interval; use at most one passage policy"
    )
    write_json(run_dir / "plan.json", plan)
    results = [
        {
            "variant": "baseline",
            "hypothesis": HYPOTHESES["baseline"],
            "ndcg_at_10": baseline_value,
            "delta": 0.0,
            "status": "completed",
            "model": str(ROOT / "outputs/bge_hybrid.cbm"),
            "extra_features": "",
            "submission": str(ROOT / "outputs/bge_hybrid_submission.csv"),
            "trees": baseline_metrics["best_trees"],
            "features": 25,
            "fit_seconds": 0,
        }
    ]
    save_summary(run_dir, results)
    failed = []

    def fit(name, matrix, names, source):
        remaining = deadline - perf_counter()
        completed = [row["fit_seconds"] for row in results if row.get("fit_seconds", 0) > 0]
        required = max(300, max(completed, default=180) * 1.4)
        if remaining < required:
            results.append(
                {"variant": name, "hypothesis": HYPOTHESES[name], "status": "skipped_time_budget"}
            )
            save_summary(run_dir, results)
            print(f"[skip] {name}: remaining_seconds={remaining:.0f}", flush=True)
            return
        try:
            result = fit_variant(
                name, matrix, names, data, queries, baseline, run_dir, source, args.threads
            )
            results.append(result)
        except Exception as error:
            failed.append(name)
            results.append(
                {
                    "variant": name,
                    "hypothesis": HYPOTHESES[name],
                    "status": "failed",
                    "error": str(error),
                }
            )
            traceback.print_exc()
        save_summary(run_dir, results)
        gc.collect()

    numeric, numeric_names = numeric_features(data, queries)
    fit("exact_terms", numeric, numeric_names, provenance)
    fit("query_context", context, context_names, provenance)
    ru, ru_manifest = load_neural_scores(data, ROOT / "outputs/neural_scores.npz")
    fit(
        "two_encoders",
        ru[:, None],
        ["rubert_score"],
        provenance | {"rubert_signature": neural_signature(ru_manifest)},
    )
    del numeric, context, ru
    gc.collect()

    extended = args.hours >= 3
    passage_fits = 6 if extended else 3
    reserve = max(
        (45 if extended else 25) * 60,
        passage_fits * max((row.get("fit_seconds", 0) for row in results), default=180) * 1.25
        + 300,
    )
    gpu_deadline = deadline - reserve
    available = gpu_deadline - perf_counter()
    rate = float(
        json.loads((ROOT / "outputs/bge.metrics.json").read_text(encoding="utf-8")).get(
            "inference_pairs_per_second", 40
        )
    )
    uniform, adaptive, random_mask, small_masks, passage_plan = plan_rereads(
        data, bge, groups, uncertainty, args.hours, available, rate
    )
    top_k, calls = passage_plan["top_k"], passage_plan["inference_calls_upper_bound"]
    plan["passages"] = passage_plan
    passage_variants = ["second_bm25", "second_complement", "adaptive_complement"]
    if random_mask is not None:
        passage_variants.append("random_complement")
    if small_masks:
        passage_variants.extend(("second_complement_small", "adaptive_complement_small"))
    plan["passage_variants"] = passage_variants
    write_json(run_dir / "plan.json", plan)
    if calls / rate * 1.15 <= available:
        print(
            f"\n[passage_plan] top_k={top_k}, calls_upper_bound={calls}, "
            f"estimated_minutes={calls / rate * 1.25 / 60:.1f}, "
            f"gpu_budget_minutes={available / 60:.1f}",
            flush=True,
        )
        try:
            arrays, passage_stats = score_rereads(
                data,
                queries,
                bge,
                uniform,
                adaptive,
                ROOT / "models/bge-reranker-v2-m3",
                run_dir,
                bge_manifest,
                gpu_deadline,
                args.batch_size,
                random_mask=random_mask,
                small_masks=small_masks,
            )
            for name in passage_variants:
                matrix, names = passage_features(bge, arrays, name)
                is_small = name.endswith("_small")
                allocation = (
                    passage_plan["small_allocation"]
                    if is_small
                    else passage_plan["random_allocation"]
                    if name == "random_complement"
                    else passage_plan["allocation"]
                )
                fit(
                    name,
                    matrix,
                    names,
                    provenance
                    | {
                        "passage_policy": name,
                        "top_k": passage_plan["small_top_k"] if is_small else top_k,
                        "allocation": allocation,
                        "shared_inference": passage_stats,
                    },
                )
        except Exception as error:
            failed.append("extra_passages")
            for name in passage_variants:
                if not any(row["variant"] == name for row in results):
                    results.append(
                        {
                            "variant": name,
                            "hypothesis": HYPOTHESES[name],
                            "status": "failed_extra_inference",
                            "error": str(error),
                        }
                    )
            write_json(
                run_dir / "passage_error.json",
                {"error": str(error), "traceback": traceback.format_exc()},
            )
            traceback.print_exc()
    else:
        for name in passage_variants:
            results.append(
                {"variant": name, "hypothesis": HYPOTHESES[name], "status": "skipped_time_budget"}
            )
        print("[skip] passages: insufficient time for a complete comparable experiment", flush=True)

    successful = {
        row["variant"]: row
        for row in results
        if row["status"] == "completed" and row.get("bootstrap_low", 0) > 0
    }
    components = [
        successful[name] for name in ("exact_terms", "query_context") if name in successful
    ]
    passages = [successful[name] for name in passage_variants if name in successful]
    if passages:
        components.append(max(passages, key=lambda row: row["ndcg_at_10"]))
    if len(components) >= 2:
        matrices, names = [], []
        for component in components:
            with np.load(component["extra_features"], allow_pickle=False) as archive:
                matrices.append(archive["features"])
                names.extend(archive["names"].tolist())
        fit(
            "combined_features",
            np.column_stack(matrices),
            names,
            provenance | {"components": [row["variant"] for row in components]},
        )
    controls = {}
    by_name = {row["variant"]: row for row in results if row["status"] == "completed"}
    for reference, candidate in (
        ("second_bm25", "second_complement"),
        ("second_complement", "adaptive_complement"),
        ("random_complement", "adaptive_complement"),
        ("second_complement_small", "adaptive_complement_small"),
        ("second_complement_small", "second_complement"),
        ("adaptive_complement_small", "adaptive_complement"),
    ):
        if reference in by_name and candidate in by_name:
            reference_quality = validation_quality(
                Path(by_name[reference]["model"]).with_suffix(".validation.csv"), data
            )
            candidate_quality = validation_quality(
                Path(by_name[candidate]["model"]).with_suffix(".validation.csv"), data
            )
            controls[candidate + "_vs_" + reference] = compare_quality(
                reference_quality, candidate_quality, queries
            )
    write_json(run_dir / "controlled_comparisons.json", controls)
    completed = [row for row in results if row["status"] == "completed"]
    best = max(completed, key=lambda row: row["ndcg_at_10"])
    best_path = run_dir / "best_submission.csv"
    shutil.copyfile(best["submission"], best_path)
    best_info = dict(
        best,
        best_submission=str(best_path),
        elapsed_seconds=perf_counter() - started,
        failures=failed,
        positive_bootstrap_interval=best.get("bootstrap_low", 0) > 0,
        selection_rule="highest full validation nDCG; paired bootstrap is descriptive",
    )
    extra_flag = f' --extra_features "{best["extra_features"]}"' if best["extra_features"] else ""
    command = (
        f'& "{ROOT / ".venv/Scripts/python.exe"}" "{ROOT / "solution.py"}" "{ROOT / "data"}"'
        f' --model_file "{best["model"]}" --neural_scores "{ROOT / "outputs/bge_scores.npz"}"'
        f' --cache_file "{ROOT / "outputs/text_features.npz"}"'
        f'{extra_flag} --submission_file "{run_dir / "reproduced_submission.csv"}"'
    )
    best_info["reproduce_command"] = command
    write_json(run_dir / "best.json", best_info)
    (run_dir / "reproduce.ps1").write_text(command + "\n", encoding="utf-8-sig")
    save_summary(run_dir, results)
    print("\n[summary]", flush=True)
    for row in sorted(completed, key=lambda row: -row["ndcg_at_10"]):
        print(
            f"{row['variant']:24s} nDCG@10={row['ndcg_at_10']:.6f} delta={row['delta']:+.6f}",
            flush=True,
        )
    print(f"[best] variant={best['variant']}, submission={best_path}", flush=True)
    print(
        f"[finished] directory={run_dir}, elapsed_minutes={(perf_counter() - started) / 60:.1f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Run ranking hypotheses with a shared time budget")
    parser.add_argument("--focus", choices=("passages", "query_terms"), default="passages")
    parser.add_argument("--hours", type=float)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()
    if args.hours is None:
        args.hours = 1.0 if args.focus == "query_terms" else 4.5
    if args.hours < 0.5 or min(args.threads, args.batch_size) < 1:
        parser.error("Use --hours >= 0.5 and positive thread/batch sizes")
    os.chdir(ROOT)
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    stamp = datetime.now(timezone(timedelta(hours=3))).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = ROOT / "outputs" / ("research_" + stamp)
    run_dir.mkdir(parents=True, exist_ok=False)
    original_out, original_err = sys.stdout, sys.stderr
    keep_awake = None
    if os.name == "nt":
        import ctypes

        keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
        keep_awake(0x80000001)
    with (run_dir / "run.log").open("w", encoding="utf-8") as log:
        sys.stdout, sys.stderr = Tee(original_out, log), Tee(original_err, log)
        try:
            print(
                f"[run] output={run_dir}, focus={args.focus}, budget_hours={args.hours}", flush=True
            )
            if args.focus == "query_terms":
                run_query_terms(args, run_dir)
            else:
                run(args, run_dir)
        except Exception:
            write_json(run_dir / "fatal_error.json", {"traceback": traceback.format_exc()})
            raise
        finally:
            sys.stdout, sys.stderr = original_out, original_err
            if keep_awake is not None:
                keep_awake(0x80000000)


if __name__ == "__main__":
    main()
