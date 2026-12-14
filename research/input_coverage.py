"""Полнота текста, который действительно поступил в BGE."""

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
    fit_variant,
    save_best,
    save_extra,
    save_summary,
    validation_quality,
    write_json,
)
from neural import pair_batches, read_query_texts, score_manifest
from solution import load_features, load_neural_scores, neural_signature, tokenize


NAMES = ["bge_visible_query_idf", "bge_hidden_query_idf"]
HYPOTHESES.update(
    {
        "input_coverage": "Покрытие запроса в фактическом входе BGE и за его пределами",
        "full_coverage": "Контроль: покрытие запроса полным заголовком и текстом",
    }
)


def visible_text(text, offsets, sequence_ids):
    end = max(
        (stop for (_, stop), sequence in zip(offsets, sequence_ids) if sequence == 1), default=0
    )
    prefix = text[:end]
    if end < len(text) and prefix and re.match(r"\w", text[end]) and re.match(r"\w", prefix[-1]):
        prefix = re.sub(r"\w+$", "", prefix)
    return prefix


def extract(data, queries, full_coverage, run_dir):
    from transformers import AutoTokenizer

    model_dir = ROOT / "models/bge-reranker-v2-m3"
    manifest = score_manifest(data, model_dir, 512, 200)
    _, original_manifest = load_neural_scores(data, ROOT / "outputs/bge_scores.npz")
    if neural_signature(manifest) != neural_signature(original_manifest):
        raise ValueError("Tokenizer/model settings differ from the original BGE run")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if not tokenizer.is_fast or tokenizer.truncation_side != "right":
        raise ValueError("Input coverage requires a fast tokenizer with right truncation")
    words = {qid: set(tokenize(text)) for qid, text in queries.items()}
    vocabulary = sorted({term for terms in words.values() for term in terms})
    if len(vocabulary) != len(data["idf"]):
        raise ValueError("Query vocabulary differs from the text cache")
    idf = dict(zip(vocabulary, data["idf"].tolist()))
    size = len(data["query_ids"])
    features = np.full((size, 2), np.nan, dtype=np.float32)
    truncated = 0
    started = perf_counter()
    batches = pair_batches(ROOT / "data", data, np.arange(size), queries, 64, 200)
    for batch, (rows, query_texts, document_texts) in enumerate(batches, 1):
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
        for index, row in enumerate(rows):
            shown = visible_text(
                document_texts[index], encoded["offset_mapping"][index], encoded.sequence_ids(index)
            )
            truncated += len(shown.rstrip()) < len(document_texts[index].rstrip())
            qid = str(data["query_ids"][row])
            present = words[qid] & set(tokenize(shown))
            coverage = sum(idf[term] for term in sorted(present)) / max(
                float(data["query_idf"][row]), 1e-30
            )
            features[row] = coverage, max(float(full_coverage[row]) - coverage, 0.0)
        if batch % 500 == 0:
            print(
                f"[coverage] pairs={batch * 64}/{size}, seconds={perf_counter() - started:.1f}",
                flush=True,
            )
    if not np.isfinite(features).all():
        raise ValueError("Input coverage is incomplete")
    write_json(
        run_dir / "diagnostics.json",
        {
            "pairs": size,
            "truncated_inputs": int(truncated),
            "with_hidden_terms": int((features[:, 1] > 1e-6).sum()),
            "mean_visible_coverage": float(features[:, 0].mean()),
            "mean_hidden_coverage": float(features[:, 1].mean()),
            "seconds": perf_counter() - started,
        },
    )
    return features


def run(args):
    run_dir = args.run_dir.resolve()
    data = load_features(ROOT / "data", ROOT / "outputs/text_features.npz")
    queries = read_query_texts(ROOT / "data")
    plan = {
        "hypothesis": HYPOTHESES["input_coverage"],
        "features": NAMES,
        "parameters": {"max_length": 512, "passage_words": 200},
        "primary_seed": 42,
        "control": "full_coverage",
        "rationale": "Extra passage inference helped previously; test lexical visibility information alone",
        "selection_rule": "Primary paired bootstrap low > 0 versus baseline and full-coverage control; "
        "then require a separate fixed-parameter cross-validation check",
        "no_neural_inference": True,
    }
    plan_path = run_dir / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Coverage settings changed")
    write_json(plan_path, plan)
    full_coverage = np.bincount(
        data["match_rows"],
        weights=data["idf"][data["match_terms"]],
        minlength=len(data["query_ids"]),
    ) / np.maximum(data["query_idf"], 1e-30)
    feature_file = run_dir / "input_coverage.features.npz"
    if feature_file.exists():
        with np.load(feature_file, allow_pickle=False) as archive:
            if json.loads(str(archive["manifest"].item()))["data"] != json.loads(
                str(data["manifest"].item())
            ):
                raise ValueError("Saved features differ from the current input")
            matrix = archive["features"]
    else:
        matrix = extract(data, queries, full_coverage, run_dir)
        save_extra(feature_file, data, matrix, NAMES, HYPOTHESES["input_coverage"], plan)
    if args.prepare_only:
        print(f"[prepared] directory={run_dir}", flush=True)
        return
    baseline = validation_quality(ROOT / "outputs/bge_hybrid.validation.csv", data)
    results = []
    for name, values, names in (
        ("input_coverage", matrix, NAMES),
        ("full_coverage", full_coverage[:, None].astype(np.float32), ["full_query_idf_coverage"]),
    ):
        results.append(
            fit_variant(name, values, names, data, queries, baseline, run_dir, plan, args.threads)
        )
        save_summary(run_dir, results)
    candidate_quality = validation_quality(run_dir / "input_coverage.validation.csv", data)
    control_quality = validation_quality(run_dir / "full_coverage.validation.csv", data)
    comparison = compare_quality(control_quality, candidate_quality, queries)
    write_json(run_dir / "comparison_with_full_coverage.json", comparison)
    primary_passed = results[0]["bootstrap_low"] > 0 and comparison["bootstrap_low"] > 0
    write_json(
        run_dir / "primary_result.json",
        {
            "primary_passed": bool(primary_passed),
            "candidate": results[0],
            "control": results[1],
            "comparison": comparison,
        },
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
        original,
        {"selection": "pending_confirmation" if primary_passed else "baseline_kept"},
    )
    print(f"[finished] directory={run_dir}, primary_passed={primary_passed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check lexical coverage in BGE input")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prepare_only", action="store_true")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = ROOT / "outputs" / datetime.now().strftime("input_coverage_%Y%m%d_%H%M%S_%f")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "run.log").open("a", encoding="utf-8") as log:
        original = sys.stdout
        sys.stdout = Tee(original, log)
        try:
            run(args)
        finally:
            sys.stdout = original
