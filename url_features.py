"""Единственный дополнительный признак финальной модели: покрытие запроса в URL."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlsplit

import numpy as np

from solution import ROOT, load_features, tokenize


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


def weighted_query(text, idf):
    terms = sorted(set(tokenize(text)))
    # Короткие слова исключены из числителя, но остаются в знаменателе.
    denominator = max(sum(idf[term] for term in terms), 1e-30)
    return [
        (canonical(term), idf[term] / denominator)
        for term in terms
        if len(term) >= 3 and term not in TLD_WORDS
    ]


def address_coverage(address, weighted):
    host, path = split_address(address)
    words = url_words(host) | url_words(path)
    return sum(weight for term, weight in weighted if term in words)


def prepare_url_features(data_dir, data, path):
    from neural import read_query_texts

    queries = read_query_texts(data_dir)
    vocabulary = sorted({term for text in queries.values() for term in tokenize(text)})
    if len(vocabulary) != len(data["idf"]):
        raise ValueError("Query vocabulary differs from the text cache")
    idf = dict(zip(vocabulary, data["idf"].tolist()))
    weighted = {qid: weighted_query(text, idf) for qid, text in queries.items()}
    pending = defaultdict(list)
    for row, did in enumerate(data["document_ids"]):
        pending[str(did)].append(row)
    matrix = np.full((len(data["labels"]), 1), np.nan, dtype=np.float32)
    started = perf_counter()
    with (data_dir / "vkmarco-docs.tsv").open("rb") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split(b"\t", 3)
            if len(fields) != 4:
                raise ValueError(f"Corpus line {number}: expected four fields")
            rows = pending.pop(fields[0].decode("ascii"), None)
            if rows is not None:
                host, url_path = split_address(fields[1].decode("utf-8"))
                words = url_words(host) | url_words(url_path)
                for row in rows:
                    matrix[row, 0] = sum(
                        weight
                        for term, weight in weighted[str(data["query_ids"][row])]
                        if term in words
                    )
            if number % 250_000 == 0:
                print(f"[url] documents={number}, remaining={len(pending)}", flush=True)
            if not pending:
                break
    if pending or not np.isfinite(matrix).all():
        raise ValueError("URL features are incomplete")
    manifest = {
        "version": 1,
        "data": json.loads(str(data["manifest"].item())),
        "hypothesis": "IDF-weighted query coverage in normalized host and path",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary,
        features=matrix,
        names=np.asarray(["url_query_coverage"]),
        manifest=np.asarray(json.dumps(manifest, sort_keys=True)),
    )
    temporary.replace(path)
    print(
        f"[url] saved={path}, rows={len(matrix)}, elapsed_seconds={perf_counter() - started:.1f}",
        flush=True,
    )
    return matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare the frozen URL feature from the raw corpus"
    )
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--cache_file", type=Path, default=ROOT / "outputs/cache/text_features.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cache/url_features.npz")
    args = parser.parse_args()
    prepare_url_features(args.data_dir, load_features(args.data_dir, args.cache_file), args.output)
