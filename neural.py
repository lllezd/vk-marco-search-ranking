"""Cross-encoder из лекции 10 с выбором пассажа из лекции 5."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from evaluate import mean_ndcg
from solution import bm25f_scores, load_features, tokenize, validation_mask, write_submission, ROOT


def read_query_texts(data_dir):
    queries = {}
    for filename in ("vkmarco-doctrain-queries.tsv", "vkmarco-doceval-queries.tsv"):
        with (data_dir / filename).open(encoding="utf-8") as stream:
            for line in stream:
                query_id, text = line.rstrip("\r\n").split("\t", 1)
                if query_id in queries:
                    raise ValueError(f"Duplicate QueryId: {query_id}")
                queries[query_id] = text
    return queries


def select_passage(body, query_terms, idf, word_limit=200):
    """Выбрать блок с наибольшим BM25 по словам запроса."""
    words = body.split()
    if len(words) <= word_limit:
        return body[:6000]
    best_text, best_score = "", -1.0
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
        if score > best_score:
            best_text, best_score = text, score
    return best_text[:6000]


def pair_batches(data_dir, data, rows, queries, batch_size, passage_words):
    query_terms = {qid: sorted(set(tokenize(text))) for qid, text in queries.items()}
    vocabulary = sorted({term for terms in query_terms.values() for term in terms})
    if len(vocabulary) != len(data["idf"]):
        raise ValueError("Query vocabulary differs from the text feature cache")
    idf = dict(zip(vocabulary, data["idf"].tolist()))
    pending = defaultdict(list)
    for row in rows:
        pending[str(data["document_ids"][row])].append(int(row))

    row_numbers, query_texts, document_texts = [], [], []
    with (data_dir / "vkmarco-docs.tsv").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t", 3)
            if len(fields) != 4:
                raise ValueError(f"Corpus line {number}: expected four fields")
            document_id, _, title, body = fields
            document_rows = pending.pop(document_id, None)
            if document_rows is not None:
                for row in document_rows:
                    query_id = str(data["query_ids"][row])
                    passage = select_passage(body, query_terms[query_id], idf, passage_words)
                    row_numbers.append(row)
                    query_texts.append(queries[query_id])
                    document_texts.append(title[:400] + "\n" + passage)
                    if len(row_numbers) == batch_size:
                        yield row_numbers, query_texts, document_texts
                        row_numbers, query_texts, document_texts = [], [], []
            if not pending:
                break
            if number % 250_000 == 0:
                print(f"[scan] documents={number}, remaining_documents={len(pending)}", flush=True)
    if row_numbers:
        yield row_numbers, query_texts, document_texts
    if pending:
        raise ValueError(f"Missing {len(pending)} documents in the corpus")


def score_manifest(data, model_dir, max_length, passage_words):
    paths = sorted(
        path
        for path in model_dir.iterdir()
        if path.suffix in (".json", ".txt", ".model", ".safetensors")
    )
    if not any(path.suffix == ".safetensors" for path in paths):
        raise ValueError(f"No safetensors model weights in {model_dir}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
    return {
        "version": 1,
        "data": json.loads(str(data["manifest"].item())),
        "max_length": max_length,
        "passage_words": passage_words,
        "model_sha256": digest.hexdigest(),
        "model_files": {
            path.name: {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in paths
        },
    }


def load_scores(path, manifest, size, rebuild=False):
    if path.exists() and not rebuild:
        with np.load(path, allow_pickle=False) as archive:
            previous = json.loads(str(archive["manifest"].item()))
            legacy = {key: value for key, value in manifest.items() if key != "model_sha256"}
            upgrade = "model_sha256" not in previous and previous == legacy
            semantic_keys = ("version", "data", "model_sha256", "max_length", "passage_words")
            same_content = all(previous.get(key) == manifest.get(key) for key in semantic_keys)
            if not same_content and not upgrade:
                raise ValueError(
                    "Neural cache settings changed; use another --scores_file or --rebuild"
                )
            scores = archive["scores"]
        if scores.shape != (size,):
            raise ValueError("Neural cache has an unexpected number of pairs")
        print(f"[cache] neural_scores={np.isfinite(scores).sum()}/{size}", flush=True)
        if upgrade:
            save_scores(path, scores, manifest)
        return scores
    return np.full(size, np.nan, dtype=np.float32)


def save_scores(path, scores, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary, scores=scores, manifest=np.asarray(json.dumps(manifest, sort_keys=True))
    )
    temporary.replace(path)


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install the CUDA build of PyTorch")
    matrix = torch.ones((16, 16), device="cuda")
    value = (matrix @ matrix).sum().item()
    if value != 4096:
        raise RuntimeError("GPU matrix multiplication check failed")
    print(
        f"[gpu] name={torch.cuda.get_device_name(0)}, torch={torch.__version__}, "
        f"cuda={torch.version.cuda}, check=passed",
        flush=True,
    )
    return torch


def score_pairs(args, data, rows, queries, scores, manifest):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch = check_gpu()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(args.model_dir),
            local_files_only=True,
            use_safetensors=True,
        )
        .to("cuda")
        .eval()
    )
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("max_length exceeds the model context length")
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    inference_seconds, processed = 0.0, 0
    batches = pair_batches(args.data_dir, data, rows, queries, args.batch_size, args.passage_words)
    try:
        with torch.inference_mode():
            for batch_number, (batch_rows, query_texts, document_texts) in enumerate(batches, 1):
                batch_started = perf_counter()
                inputs = tokenizer(
                    query_texts,
                    document_texts,
                    padding=True,
                    truncation=True,
                    max_length=args.max_length,
                    return_tensors="pt",
                )
                inputs = {name: value.to("cuda") for name, value in inputs.items()}
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**inputs).logits
                if logits.ndim != 2 or logits.shape[1] != 1:
                    raise ValueError("Expected a cross-encoder with one output score")
                values = logits[:, 0].float().cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("The model returned non-finite scores")
                scores[batch_rows] = values
                processed += len(batch_rows)
                inference_seconds += perf_counter() - batch_started
                if batch_number == 1 or batch_number % 100 == 0:
                    save_scores(args.scores_file, scores, manifest)
                    print(
                        f"[neural] pairs={processed}/{len(rows)}, "
                        f"inference_pairs_per_second={processed / inference_seconds:.1f}, "
                        f"elapsed_seconds={perf_counter() - started:.1f}",
                        flush=True,
                    )
    finally:
        save_scores(args.scores_file, scores, manifest)
    return {
        "scored_now": processed,
        "inference_seconds": inference_seconds,
        "inference_pairs_per_second": processed / inference_seconds if inference_seconds else None,
        "scoring_seconds": perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def ensure_scores(
    data_dir, data, rows, model_dir, scores_file, batch_size=8, max_length=512, passage_words=200
):
    """Досчитать только нужные строки прежним способом выбора пассажа и инференса."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing BGE weights: {model_dir}. Run download_model.py first")
    args = SimpleNamespace(
        data_dir=data_dir,
        model_dir=model_dir,
        scores_file=scores_file,
        batch_size=batch_size,
        max_length=max_length,
        passage_words=passage_words,
    )
    manifest = score_manifest(data, model_dir, max_length, passage_words)
    scores = load_scores(scores_file, manifest, len(data["labels"]))
    pending = np.asarray(rows)[~np.isfinite(scores[rows])]
    print(f"[neural] requested_pairs={len(rows)}, remaining_pairs={len(pending)}", flush=True)
    stats = (
        score_pairs(args, data, pending, read_query_texts(data_dir), scores, manifest)
        if len(pending)
        else {}
    )
    if not np.isfinite(scores[rows]).all():
        raise ValueError("Requested neural scores are incomplete")
    return scores, stats


def evaluate_scores(data, rows, scores, ranker_validation):
    labels = data["labels"][rows]
    query_ids = data["query_ids"][rows]
    object_ids = data["object_ids"][rows]
    baseline = bm25f_scores(data)[rows]
    metrics = {
        "validation_queries": len(set(query_ids)),
        "validation_pairs": len(rows),
        "BM25F": mean_ndcg(labels, baseline, query_ids, object_ids),
        "CrossEncoder": mean_ndcg(labels, scores[rows], query_ids, object_ids),
    }
    if ranker_validation.exists():
        with ranker_validation.open(encoding="utf-8", newline="") as stream:
            lookup = {int(row["ObjectId"]): float(row["Score"]) for row in csv.DictReader(stream)}
        if any(int(object_id) not in lookup for object_id in object_ids):
            raise ValueError("YetiRank validation file uses a different query split")
        predictions = [lookup[int(object_id)] for object_id in object_ids]
        metrics["YetiRank"] = mean_ndcg(labels, predictions, query_ids, object_ids)
    values = ", ".join(
        f"{name}={metrics[name]:.6f}"
        for name in ("BM25F", "YetiRank", "CrossEncoder")
        if name in metrics
    )
    print(f"[validation] queries={metrics['validation_queries']}, {values}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Score document pairs with a local cross-encoder")
    parser.add_argument("data_dir", type=Path, nargs="?", default=ROOT / "data")
    parser.add_argument("--model_dir", type=Path, default=ROOT / "models/bge-reranker-v2-m3")
    parser.add_argument("--cache_file", type=Path, default=ROOT / "outputs/cache/text_features.npz")
    parser.add_argument("--scores_file", type=Path, default=ROOT / "outputs/cache/bge_scores.npz")
    parser.add_argument(
        "--ranker_validation",
        type=Path,
        default=ROOT / "outputs/retrained/final_ranker.validation.csv",
    )
    parser.add_argument("--submission_file", type=Path)
    parser.add_argument(
        "--pilot_queries",
        type=int,
        default=0,
        help="Number of validation queries for a pilot; 0 scores all pairs",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--passage_words", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid_fraction", type=float, default=0.2)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--check_gpu", action="store_true")
    args = parser.parse_args()
    if args.check_gpu:
        check_gpu()
        return
    if args.pilot_queries < 0 or min(args.batch_size, args.max_length, args.passage_words) < 1:
        parser.error("Expected nonnegative pilot_queries and positive sizes")
    prefix = args.scores_file.stem.removesuffix("_scores")
    if args.submission_file is None:
        args.submission_file = args.scores_file.with_name(prefix + "_submission.csv")

    started = perf_counter()
    data = load_features(args.data_dir, args.cache_file)
    queries = read_query_texts(args.data_dir)
    valid_rows = np.flatnonzero(validation_mask(data, args.valid_fraction, args.seed))
    if args.pilot_queries:
        query_ids = np.unique(data["query_ids"][valid_rows])
        selected = np.random.default_rng(args.seed).permutation(query_ids)[: args.pilot_queries]
        valid_rows = valid_rows[np.isin(data["query_ids"][valid_rows], selected)]
        requested = valid_rows
    else:
        requested = np.arange(len(data["labels"]))

    manifest = score_manifest(data, args.model_dir, args.max_length, args.passage_words)
    scores = load_scores(args.scores_file, manifest, len(data["labels"]), args.rebuild)
    pending = requested[~np.isfinite(scores[requested])]
    print(f"[neural] requested_pairs={len(requested)}, remaining_pairs={len(pending)}", flush=True)
    stats = score_pairs(args, data, pending, queries, scores, manifest) if len(pending) else {}
    metrics = evaluate_scores(data, valid_rows, scores, args.ranker_validation)
    metrics.update(stats)
    metrics.update(
        {
            "model_dir": str(args.model_dir),
            "pilot_queries": args.pilot_queries,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "passage_words": args.passage_words,
            "seed": args.seed,
            "valid_fraction": args.valid_fraction,
            "cached_pairs": int(np.isfinite(scores).sum()),
            "elapsed_seconds": perf_counter() - started,
        }
    )
    metrics_name = (
        f"{prefix}_pilot_{args.pilot_queries}.metrics.json"
        if args.pilot_queries
        else f"{prefix}.metrics.json"
    )
    metrics_file = args.scores_file.parent / metrics_name
    metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    n_train = int(data["n_train"])
    if not args.pilot_queries:
        write_submission(args.submission_file, data, scores[n_train:])
        print(f"[submission] saved={args.submission_file}", flush=True)
    print(
        f"[finished] scores={args.scores_file}, elapsed_seconds={metrics['elapsed_seconds']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
