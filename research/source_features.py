"""Совпадение запроса с адресом страницы и источником навигационного ответа."""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlsplit

import numpy as np

from experiments import (
    ROOT,
    HYPOTHESES,
    Tee,
    compare_quality,
    cross_validate_features,
    fit_variant,
    save_best,
    save_extra,
    save_summary,
    validation_quality,
    write_json,
)
from neural import read_query_texts
from solution import load_features, ranking_features, tokenize


TRANSLIT = dict(
    zip(
        "абвгдежзийклмнопрстуфхцчшщъыьэюя",
        (
            "a",
            "b",
            "v",
            "g",
            "d",
            "e",
            "zh",
            "z",
            "i",
            "y",
            "k",
            "l",
            "m",
            "n",
            "o",
            "p",
            "r",
            "s",
            "t",
            "u",
            "f",
            "kh",
            "ts",
            "ch",
            "sh",
            "shch",
            "",
            "y",
            "",
            "e",
            "yu",
            "ya",
        ),
    )
)
TLD_WORDS = {"www", "com", "net", "org", "info", "biz", "ru", "su", "рф"}
HYPOTHESES.update(
    {
        "url_raw": "Контроль: совпадение слов запроса с исходным URL",
        "url_coverage": "Сопоставление запроса с декодированным URL и русской транслитерацией",
        "source_intent": "Совпадение домена и пути страницы с навигационным запросом",
    }
)
FEATURE_NAMES = ["url_query_coverage", "navigation_host_coverage", "navigation_path_coverage"]


def canonical(word):
    return "".join(TRANSLIT.get(char, char) for char in word)


def url_words(text):
    tokens = tokenize(text.replace("_", " "))
    parts = {piece for token in tokens for piece in re.findall(r"[^\W\d_]+|\d+", token)}
    return {
        canonical(word) for word in set(tokens) | parts if word not in TLD_WORDS and len(word) >= 3
    }


def split_address(address):
    try:
        parts = urlsplit(address if "://" in address else "//" + address)
        host = parts.hostname or ""
        host = ".".join(
            label.encode("ascii").decode("idna") if label.isascii() else label
            for label in host.split(".")
        )
        return host, unquote(parts.path)
    except (ValueError, UnicodeError):
        return "", unquote(address.split("?", 1)[0])


def query_source(text, idf):
    terms = sorted(set(tokenize(text)))
    navigation = (
        any(term.startswith("официал") or term.startswith("сайт") for term in terms)
        or "вход" in terms
        or ("личный" in terms and "кабинет" in terms)
    )
    denominator = max(sum(idf[term] for term in terms), 1e-30)
    weighted = [
        (term, canonical(term), idf[term] / denominator)
        for term in terms
        if len(term) >= 3 and term not in TLD_WORDS
    ]
    return weighted, navigation


def address_features(address, query, host_words=None, path_words=None):
    weighted, navigation = query
    if host_words is None:
        host, path = split_address(address)
        host_words, path_words = url_words(host), url_words(path)
    union = host_words | path_words
    raw_words = set(tokenize(address.replace("_", " ")))
    raw = sum(weight for term, _, weight in weighted if term in raw_words)
    coverage = sum(weight for _, term, weight in weighted if term in union)
    host_score = sum(weight for _, term, weight in weighted if term in host_words)
    path_score = sum(weight for _, term, weight in weighted if term in path_words)
    return raw, coverage, float(navigation) * host_score, float(navigation) * path_score


def extract_features(data, queries):
    vocabulary = sorted({term for text in queries.values() for term in tokenize(text)})
    if len(vocabulary) != len(data["idf"]):
        raise ValueError("Query vocabulary differs from the text cache")
    idf = dict(zip(vocabulary, data["idf"].tolist()))
    query_info = {qid: query_source(text, idf) for qid, text in queries.items()}
    pending = defaultdict(list)
    for row, did in enumerate(data["document_ids"]):
        pending[str(did)].append(row)
    matrix = np.full((len(data["query_ids"]), 4), np.nan, dtype=np.float32)
    started = perf_counter()
    with (ROOT / "data/vkmarco-docs.tsv").open("rb") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split(b"\t", 3)
            did = fields[0].decode("ascii")
            rows = pending.pop(did, None)
            if rows is not None:
                address = fields[1].decode("utf-8")
                host, path = split_address(address)
                host_words, path_words = url_words(host), url_words(path)
                for row in rows:
                    matrix[row] = address_features(
                        address, query_info[str(data["query_ids"][row])], host_words, path_words
                    )
            if number % 250_000 == 0:
                print(
                    f"[scan] documents={number}, remaining={len(pending)}, "
                    f"seconds={perf_counter() - started:.1f}",
                    flush=True,
                )
            if not pending:
                break
    if pending or not np.isfinite(matrix).all():
        raise ValueError("Source features are incomplete")
    n_train = int(data["n_train"])
    diagnostic = {
        "seconds": perf_counter() - started,
        "navigation_train_queries": len(
            {str(qid) for qid in data["query_ids"][:n_train] if query_info[str(qid)][1]}
        ),
        "nonzero_rows": (matrix > 0).sum(axis=0).tolist(),
    }
    return matrix, diagnostic


def run(args):
    run_dir = args.run_dir.resolve()
    data = load_features(ROOT / "data", ROOT / "outputs/text_features.npz")
    queries = read_query_texts(ROOT / "data")
    plan = {
        "hypotheses": {
            name: HYPOTHESES[name] for name in ("url_raw", "url_coverage", "source_intent")
        },
        "transliteration": TRANSLIT,
        "excluded_url_tokens": sorted(TLD_WORDS),
        "primary_seed": 42,
        "cv_iterations": 395,
        "cv_model_seed": 42,
        "selection_rule": "Run five-fold confirmation if a normalized variant beats baseline and raw URL "
        "on primary validation. Accept normalized coverage only if CV paired intervals "
        "beat both baseline capacities and raw URL. Accept source_intent only if it also "
        "beats normalized coverage; require at least 4/5 positive folds versus baseline_395. "
        "Choose the accepted method with highest mean CV nDCG",
        "note": "Cross-validation is a robustness check after exploration, not an untouched test",
    }
    plan_file = run_dir / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text(encoding="utf-8")) != plan:
        raise ValueError("Source feature settings changed")
    write_json(plan_file, plan)
    cache = run_dir / "source_values.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            if json.loads(str(archive["data_manifest"].item())) != json.loads(
                str(data["manifest"].item())
            ):
                raise ValueError("Source cache uses different data")
            matrix = archive["features"]
    else:
        matrix, diagnostic = extract_features(data, queries)
        np.savez_compressed(cache, features=matrix, data_manifest=data["manifest"])
        write_json(run_dir / "diagnostics.json", diagnostic)
        print("[features] " + json.dumps(diagnostic), flush=True)
    variants = {
        "url_raw": (matrix[:, :1], ["url_raw_query_coverage"]),
        "url_coverage": (matrix[:, 1:2], FEATURE_NAMES[:1]),
        "source_intent": (matrix[:, 1:], FEATURE_NAMES),
    }
    for name, (values, names) in variants.items():
        save_extra(run_dir / (name + ".features.npz"), data, values, names, HYPOTHESES[name], plan)
    if args.prepare_only:
        print(f"[prepared] directory={run_dir}", flush=True)
        return
    baseline = validation_quality(ROOT / "outputs/bge_hybrid.validation.csv", data)
    results = []
    for name, (values, names) in variants.items():
        result = fit_variant(
            name, values, names, data, queries, baseline, run_dir, plan, args.threads
        )
        results.append(result)
        save_summary(run_dir, results)
    raw_primary = results[0]["ndcg_at_10"]
    plausible = any(
        result["delta"] > 0 and result["ndcg_at_10"] > raw_primary for result in results[1:]
    )
    accepted = []
    if plausible:
        base_features, base_names = ranking_features(data, ROOT / "outputs/bge_scores.npz")
        cv_variants = {
            name: (np.column_stack((base_features, values)), base_names + names)
            for name, (values, names) in variants.items()
        }
        quality, assignments = cross_validate_features(
            data, cv_variants, run_dir, args.threads, 395
        )
        comparisons, fold_deltas = {}, {}
        for name in ("url_coverage", "source_intent"):
            controls = ["baseline_395", "baseline_539", "url_raw"]
            if name == "source_intent":
                controls.append("url_coverage")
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
        report = {
            "queries": len(quality["baseline_395"]),
            "mean_ndcg": {
                name: float(np.mean(list(values.values()))) for name, values in quality.items()
            },
            "comparisons": comparisons,
            "fold_deltas": fold_deltas,
            "accepted": accepted,
        }
        write_json(run_dir / "cv_report.json", report)
    original = {
        "variant": "baseline",
        "model": str(ROOT / "outputs/bge_hybrid.cbm"),
        "extra_features": "",
        "submission": str(ROOT / "outputs/bge_hybrid_submission.csv"),
        "ndcg_at_10": float(np.mean(list(baseline.values()))),
    }
    best = original
    if accepted:
        winner = max(accepted, key=lambda name: report["mean_ndcg"][name])
        best = next(result for result in results if result["variant"] == winner)
    save_best(
        run_dir, best, {"selection": "source_features_confirmed" if accepted else "baseline_kept"}
    )
    print(f"[finished] directory={run_dir}, accepted={accepted}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check query agreement with URL sources")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prepare_only", action="store_true")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = (
            ROOT / "outputs" / datetime.now().strftime("source_features_%Y%m%d_%H%M%S_%f")
        )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "run.log").open("a", encoding="utf-8") as log:
        original = sys.stdout
        sys.stdout = Tee(original, log)
        try:
            run(args)
        finally:
            sys.stdout = original
