"""Чувствительность BGE к удалению опорного слова запроса."""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments import (
    ROOT,
    HYPOTHESES,
    Tee,
    compare_quality,
    cross_validate_features,
    fit_variant,
    query_groups,
    query_term_features,
    save_best,
    save_passage_cache,
    save_summary,
    validation_quality,
    write_json,
)
from neural import check_gpu, pair_batches, read_query_texts, score_manifest
from solution import (
    load_features,
    load_neural_scores,
    neural_signature,
    ranking_features,
    tokenize,
    validation_mask,
)


HYPOTHESES.update(
    {
        "contrast_available": "Контроль: только признак попадания в бюджет проверки слова",
        "contrast_global": "Изменение BGE после удаления редкого в корпусе слова запроса",
        "contrast_local": "Изменение BGE после удаления слова, различающего кандидатов",
    }
)


def erase_query_word(text, word, input_ids, offsets, sequence_ids):
    spans = [
        (match.start(), match.end())
        for match in re.finditer(r"\w+", text)
        if tokenize(match.group()) == [word]
    ]
    if not spans:
        raise ValueError(f"Selected query term was not found: {word}")
    removed = {
        i
        for i, ((start, stop), sequence) in enumerate(zip(offsets, sequence_ids))
        if sequence == 0 and any(start < right and stop > left for left, right in spans)
    }
    if not removed or not any(
        sequence == 0 and i not in removed for i, sequence in enumerate(sequence_ids)
    ):
        return None
    result = [token for i, token in enumerate(input_ids) if i not in removed]
    before_doc = [token for token, sequence in zip(input_ids, sequence_ids) if sequence == 1]
    after_doc = [
        token
        for i, (token, sequence) in enumerate(zip(input_ids, sequence_ids))
        if i not in removed and sequence == 1
    ]
    if before_doc != after_doc:
        raise ValueError("Query deletion changed the document tokens")
    return result


def selection(data, scores, words, top_k):
    chosen = np.zeros(len(scores), dtype=bool)
    for rows in query_groups(data):
        qid = str(data["query_ids"][rows[0]])
        if qid not in words:
            continue
        order = np.lexsort((data["object_ids"][rows], -scores[rows]))
        chosen[rows[order[:top_k]]] = True
    return chosen


def score_rows(
    rows,
    data,
    queries,
    words,
    base_scores,
    arrays,
    manifest,
    cache,
    model,
    tokenizer,
    torch,
    deadline=None,
):
    rows = rows[np.isnan(arrays["global"][rows]) | np.isnan(arrays["local"][rows])]
    started, inference_seconds, calls, batches_done = perf_counter(), 0.0, 0, 0
    records, destinations = [], []

    def flush():
        nonlocal inference_seconds, calls, batches_done
        if not records:
            return
        batch_started = perf_counter()
        inputs = tokenizer.pad(records, padding=True, return_tensors="pt")
        inputs = {name: value.to("cuda") for name, value in inputs.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            values = model(**inputs).logits[:, 0].float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite sensitivity scores")
        for value, targets in zip(values, destinations):
            for kind, row in targets:
                arrays[kind][row] = value
        inference_seconds += perf_counter() - batch_started
        calls += len(records)
        batches_done += 1
        records.clear()
        destinations.clear()
        if batches_done == 1 or batches_done % 100 == 0:
            save_passage_cache(cache, arrays, manifest)
            print(
                f"[sensitivity] calls={calls}, calls_per_second={calls / inference_seconds:.1f}, "
                f"seconds={perf_counter() - started:.1f}",
                flush=True,
            )

    shadow_checked = False
    batches = pair_batches(ROOT / "data", data, rows, queries, 8, 200)
    try:
        with torch.inference_mode():
            for batch_rows, query_texts, document_texts in batches:
                if deadline is not None and perf_counter() > deadline:
                    print("[budget] GPU stage stopped with a resumable checkpoint", flush=True)
                    break
                encoded = tokenizer(
                    query_texts,
                    document_texts,
                    truncation=True,
                    max_length=512,
                    padding=False,
                    return_offsets_mapping=True,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )
                if not shadow_checked:
                    original = tokenizer(
                        query_texts,
                        document_texts,
                        truncation=True,
                        max_length=512,
                        padding=True,
                        return_tensors="pt",
                    )
                    original = {name: value.to("cuda") for name, value in original.items()}
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        current = model(**original).logits[:, 0].float().cpu().numpy()
                    error = float(np.max(np.abs(current - base_scores[batch_rows])))
                    if error > 0.125:
                        raise ValueError(f"Original BGE predictions differ: max_abs_error={error}")
                    print(
                        f"[original_check] pairs={len(batch_rows)}, max_abs_error={error:.6f}",
                        flush=True,
                    )
                    shadow_checked = True
                for index, row in enumerate(batch_rows):
                    qid = str(data["query_ids"][row])
                    alternatives = {}
                    for kind in ("global", "local"):
                        if np.isfinite(arrays[kind][row]):
                            continue
                        ids = erase_query_word(
                            query_texts[index],
                            words[qid][kind],
                            encoded["input_ids"][index],
                            encoded["offset_mapping"][index],
                            encoded.sequence_ids(index),
                        )
                        if ids is None:
                            arrays[kind][row] = base_scores[row]
                            continue
                        key = tuple(ids)
                        alternatives.setdefault(key, []).append((kind, row))
                    for ids, targets in alternatives.items():
                        records.append({"input_ids": list(ids), "attention_mask": [1] * len(ids)})
                        destinations.append(targets)
                        if len(records) == 8:
                            flush()
            flush()
    finally:
        batches.close()
        save_passage_cache(cache, arrays, manifest)
    return {
        "calls": calls,
        "inference_seconds": inference_seconds,
        "rate": calls / inference_seconds if inference_seconds else 30.0,
        "elapsed_seconds": perf_counter() - started,
    }


def run(args):
    run_dir = args.run_dir.resolve()
    data = load_features(ROOT / "data", ROOT / "outputs/text_features.npz")
    queries = read_query_texts(ROOT / "data")
    base_scores, base_manifest = load_neural_scores(data, ROOT / "outputs/bge_scores.npz")
    lexical, diagnostic = query_term_features(data)
    vocabulary = sorted({term for text in queries.values() for term in tokenize(text)})
    words = {}
    for index, qid in enumerate(diagnostic["query_ids"]):
        chosen = {
            kind: int(diagnostic[kind + "_anchor_terms"][index]) for kind in ("global", "local")
        }
        if min(chosen.values()) < 0:
            continue
        terms = {kind: vocabulary[value] for kind, value in chosen.items()}
        if all(
            any(token != term for token in tokenize(queries[str(qid)])) for term in terms.values()
        ):
            words[str(qid)] = terms
    plan = {
        "hypothesis": "Use BGE score sensitivity to one query condition as a learned ranking feature",
        "reference": "https://arxiv.org/abs/1612.08220",
        "batch_size": 8,
        "document_tokens": "Keep the original BGE document tokens exactly; delete query subwords only",
        "selectors": ["global corpus IDF", "local candidate IDF, tie by global IDF"],
        "top_k_options": [4, 2],
        "gpu_minutes": args.gpu_minutes,
        "pilot_queries": 80,
        "selection_rule": "Primary contrast must beat incumbent and both lexical controls. "
        "On shared five-fold confirmation at 395 trees, require positive paired "
        "intervals versus both baseline capacities, availability and both lexical controls; "
        "positive delta on at least 4/5 folds. Prefer global unless local beats it with "
        "a positive paired interval",
        "note": "An exploration-stage robustness check, not an untouched test; BGE stays frozen",
    }
    plan_path = run_dir / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Sensitivity experiment settings changed")
    write_json(plan_path, plan)
    model_dir = ROOT / "models/bge-reranker-v2-m3"
    manifest = score_manifest(data, model_dir, 512, 200)
    if neural_signature(manifest) != neural_signature(base_manifest):
        raise ValueError("The original BGE cache belongs to another model")
    manifest["protocol"] = "query_word_erasure_same_document_v1"
    cache = run_dir / "sensitivity_scores.npz"
    arrays = {
        kind: np.full(len(base_scores), np.nan, dtype=np.float32) for kind in ("global", "local")
    }
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            if json.loads(str(archive["manifest"].item())) != manifest:
                raise ValueError("Sensitivity cache settings changed")
            arrays = {kind: archive[kind] for kind in arrays}
    selection_file = run_dir / "selection.json"
    chosen = (
        json.loads(selection_file.read_text(encoding="utf-8")) if selection_file.exists() else None
    )
    current_mask = selection(data, base_scores, words, chosen["top_k"]) if chosen else None
    if args.cheap_controls_only:
        if chosen is None:
            raise ValueError("Run the GPU pilot before the combined lexical controls")
        control_dir = run_dir / "cheap_controls"
        control_dir.mkdir(exist_ok=True)
        write_json(
            control_dir / "selection_rule.json",
            {
                "rule": "A contrast candidate must also beat BOTH lexical-plus-availability controls "
                "with a positive paired query bootstrap interval",
                "fixed_before_contrast_training": True,
                "top_k": chosen["top_k"],
                "iterations": 395,
            },
        )
        base, base_names = ranking_features(data, ROOT / "outputs/bge_scores.npz")
        controls = {}
        for kind in ("global", "local"):
            values, names = lexical[kind + "_anchor"]
            controls["lexical_" + kind + "_available"] = (
                np.column_stack((base, values, current_mask.astype(np.float32))),
                base_names + names + ["contrast_available"],
            )
        quality, _ = cross_validate_features(data, controls, control_dir, args.threads, 395)
        write_json(
            control_dir / "cv_report.json",
            {
                "mean_ndcg": {
                    name: float(np.mean(list(values.values()))) for name, values in quality.items()
                }
            },
        )
        print(f"[cheap_controls_finished] directory={control_dir}", flush=True)
        return
    needs_scores = chosen is None or any(
        np.isnan(values[current_mask]).any() for values in arrays.values()
    )
    if needs_scores:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch = check_gpu()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = (
            AutoModelForSequenceClassification.from_pretrained(
                str(model_dir), local_files_only=True, use_safetensors=True
            )
            .to("cuda")
            .eval()
        )
        if not selection_file.exists():
            maximum = selection(data, base_scores, words, 4)
            valid = np.flatnonzero(validation_mask(data))
            pilot_qids = np.unique(data["query_ids"][valid])[:80]
            pilot_rows = np.flatnonzero(maximum & np.isin(data["query_ids"], pilot_qids))
            pilot = score_rows(
                pilot_rows,
                data,
                queries,
                words,
                base_scores,
                arrays,
                manifest,
                cache,
                model,
                tokenizer,
                torch,
            )
            rate = max(pilot["rate"], 1.0)
            for top_k in (4, 2):
                mask = selection(data, base_scores, words, top_k)
                upper = sum(
                    1
                    if words[str(data["query_ids"][row])]["global"]
                    == words[str(data["query_ids"][row])]["local"]
                    else 2
                    for row in np.flatnonzero(mask)
                )
                estimate = 1.4 * upper / rate + 300
                if estimate <= args.gpu_minutes * 60:
                    break
            if estimate > args.gpu_minutes * 60:
                raise RuntimeError(f"GPU budget too small: estimated_seconds={estimate:.0f}")
            chosen = {
                "top_k": top_k,
                "calls_upper_bound": upper,
                "estimated_seconds_with_margin": estimate,
                "pilot": pilot,
            }
            write_json(selection_file, chosen)
        chosen = json.loads(selection_file.read_text(encoding="utf-8"))
        mask = selection(data, base_scores, words, chosen["top_k"])
        print("[selection] " + json.dumps(chosen), flush=True)
        stats = score_rows(
            np.flatnonzero(mask),
            data,
            queries,
            words,
            base_scores,
            arrays,
            manifest,
            cache,
            model,
            tokenizer,
            torch,
            deadline=perf_counter() + args.gpu_minutes * 60,
        )
        write_json(run_dir / "inference.json", stats)
        del model, tokenizer
        torch.cuda.empty_cache()
    chosen = json.loads(selection_file.read_text(encoding="utf-8"))
    mask = selection(data, base_scores, words, chosen["top_k"])
    if any(not np.isfinite(values[mask]).all() for values in arrays.values()):
        raise RuntimeError("Sensitivity scores are incomplete; resume the same --run_dir")
    matrices = {"contrast_available": (mask[:, None].astype(np.float32), ["contrast_available"])}
    for kind in ("global", "local"):
        values = np.column_stack((np.where(mask, base_scores - arrays[kind], 0), mask)).astype(
            np.float32
        )
        matrices["contrast_" + kind] = (values, ["word_score_difference", "contrast_available"])
    baseline = validation_quality(ROOT / "outputs/bge_hybrid.validation.csv", data)
    previous = ROOT / "outputs/research_20261206_004653_531841"
    cheap_quality = {
        kind: validation_quality(previous / (kind + "_anchor.validation.csv"), data)
        for kind in ("global", "local")
    }
    cheap_best = max(np.mean(list(quality.values())) for quality in cheap_quality.values())
    results = []
    for name, (matrix, names) in matrices.items():
        results.append(
            fit_variant(name, matrix, names, data, queries, baseline, run_dir, plan, args.threads)
        )
        save_summary(run_dir, results)
    plausible = any(
        result["delta"] > 0 and result["ndcg_at_10"] > cheap_best for result in results[1:]
    )
    accepted = []
    if plausible:
        base, base_names = ranking_features(data, ROOT / "outputs/bge_scores.npz")
        cv = {
            name: (np.column_stack((base, matrix)), base_names + names)
            for name, (matrix, names) in matrices.items()
        }
        for kind in ("global", "local"):
            matrix, names = lexical[kind + "_anchor"]
            cv["lexical_" + kind] = (np.column_stack((base, matrix)), base_names + names)
        quality, assignments = cross_validate_features(data, cv, run_dir, args.threads, 395)
        comparisons, fold_deltas = {}, {}
        for name in ("contrast_global", "contrast_local"):
            controls = [
                "baseline_395",
                "baseline_539",
                "contrast_available",
                "lexical_global",
                "lexical_local",
            ]
            comparisons[name] = {
                control: compare_quality(quality[control], quality[name], queries)
                for control in controls
            }
            fold_deltas[name] = [
                float(
                    np.mean(
                        [
                            quality[name][str(qid)] - quality["baseline_395"][str(qid)]
                            for qid in np.unique(
                                data["query_ids"][: int(data["n_train"])][assignments == fold]
                            )
                        ]
                    )
                )
                for fold in range(5)
            ]
            if (
                all(item["bootstrap_low"] > 0 for item in comparisons[name].values())
                and sum(x > 0 for x in fold_deltas[name]) >= 4
            ):
                accepted.append(name)
        local_vs_global = compare_quality(
            quality["contrast_global"], quality["contrast_local"], queries
        )
        write_json(
            run_dir / "cv_report.json",
            {
                "queries": len(quality["baseline_395"]),
                "accepted": accepted,
                "mean_ndcg": {
                    name: float(np.mean(list(values.values()))) for name, values in quality.items()
                },
                "comparisons": comparisons,
                "fold_deltas": fold_deltas,
                "local_vs_global": local_vs_global,
            },
        )
    original = {
        "variant": "baseline",
        "model": str(ROOT / "outputs/bge_hybrid.cbm"),
        "extra_features": "",
        "submission": str(ROOT / "outputs/bge_hybrid_submission.csv"),
        "ndcg_at_10": float(np.mean(list(baseline.values()))),
    }
    best = original
    if accepted:
        name = "contrast_global" if "contrast_global" in accepted else "contrast_local"
        if "contrast_local" in accepted and local_vs_global["bootstrap_low"] > 0:
            name = "contrast_local"
        best = next(result for result in results if result["variant"] == name)
    save_best(
        run_dir, best, {"selection": "sensitivity_confirmed" if accepted else "baseline_kept"}
    )
    print(f"[finished] directory={run_dir}, accepted={accepted}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check BGE sensitivity to query word deletion")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--gpu_minutes", type=float, default=80)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cheap_controls_only", action="store_true")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = (
            ROOT / "outputs" / datetime.now().strftime("term_sensitivity_%Y%m%d_%H%M%S_%f")
        )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    import ctypes

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
    try:
        log_name = "cheap_controls.log" if args.cheap_controls_only else "run.log"
        with (args.run_dir / log_name).open("a", encoding="utf-8") as log:
            original = sys.stdout
            sys.stdout = Tee(original, log)
            try:
                run(args)
            finally:
                sys.stdout = original
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
