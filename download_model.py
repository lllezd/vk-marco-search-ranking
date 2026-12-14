"""Скачать ровно те файлы BGE, которые использованы в финальном решении."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def verify_files(model_dir, manifest):
    for name, expected in manifest["files"].items():
        path = model_dir / name
        if not path.is_file() or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Missing or incorrect size: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"SHA256 differs: {path}")
        print(f"[verified] {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download pinned BGE weights and verify SHA256")
    parser.add_argument("--model_dir", type=Path, default=ROOT / "models/bge-reranker-v2-m3")
    parser.add_argument("--verify_only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "artifacts/bge_manifest.json").read_text(encoding="utf-8"))
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=manifest["repo_id"],
            revision=manifest["revision"],
            allow_patterns=list(manifest["files"]),
            local_dir=str(args.model_dir),
        )
    verify_files(args.model_dir, manifest)


if __name__ == "__main__":
    main()
