"""Run steps 2 and 3 once, ahead of time, and save the result.

Why ahead of time? Turning every chunk into numbers is the slow part. The docs do not
change between questions, so we do it once and the live app only loads the files.
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.chunking import chunk_page  # noqa: E402
from app.models import Embedder  # noqa: E402

DOCS, INDEX = Path("data/docs"), Path("data/index")


def main() -> None:
    start = time.time()
    embedder = Embedder()
    chunks = []
    for path in sorted(DOCS.rglob("*.md")):
        page = path.relative_to(DOCS).as_posix()
        chunks += chunk_page(page, path.read_text(encoding="utf-8"), embedder.count_tokens)
    for i, chunk in enumerate(chunks):
        chunk.id = i
    vectors = embedder.embed([c.search_text for c in chunks])
    INDEX.mkdir(parents=True, exist_ok=True)
    (INDEX / "chunks.jsonl").write_text(
        "\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in chunks), encoding="utf-8")
    np.save(INDEX / "vectors.npy", vectors)
    print(f"{len(chunks)} chunks, vectors {vectors.shape}, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
