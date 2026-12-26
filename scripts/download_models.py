"""Download the AI models and check that the files are the right ones.

    python scripts/download_models.py         the embedder, all the app needs (24 MB)
    python scripts/download_models.py --all   also the reranker, for the evaluation (92 MB)

We compare each file's SHA-256 "fingerprint" with a known value. If a download is
broken or someone swapped the file, the fingerprint changes and we stop.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co/{repo}/resolve/main/{file}"
FILES = [
    # (folder, Hugging Face repo, file in the repo, saved as, sha256)
    ("embedder", "Xenova/all-MiniLM-L6-v2", "onnx/model_quantized.onnx", "model.onnx",
     "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"),
    ("embedder", "Xenova/all-MiniLM-L6-v2", "tokenizer.json", "tokenizer.json",
     "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
    ("reranker", "Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model.onnx", "model.onnx",
     "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870"),
    ("reranker", "Xenova/ms-marco-MiniLM-L-6-v2", "tokenizer.json", "tokenizer.json",
     "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
]


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for folder, repo, file, name, expected in FILES:
        if folder == "reranker" and "--all" not in sys.argv:
            continue
        target = Path("models") / folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            print(f"Downloading {repo}/{file} ...")
            urllib.request.urlretrieve(HUB.format(repo=repo, file=file), target)
        if fingerprint(target) != expected:
            target.unlink()
            sys.exit(f"{target} has the wrong fingerprint and was deleted. Run this again.")
        print(f"OK  {target}")


if __name__ == "__main__":
    main()
