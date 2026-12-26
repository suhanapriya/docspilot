"""STEP 4 - Find the chunks that answer a question.

Two searches with opposite strengths:
  vector search  matches meaning  ("stop a client sending huge data" -> "body limits")
  keyword search matches words    ("GZipMiddleware" -> "GZipMiddleware")
We run both and merge the two lists.

A reranker is also here, but only the evaluation uses it. We measured it: it did not
find more correct answers and it was hundreds of times slower. See the README.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from app.chunking import Chunk
from app.models import Embedder, Reranker

INDEX = Path(__file__).resolve().parent.parent / "data" / "index"


def words(text: str) -> list[str]:
    """Lowercase words. CORSMiddleware also gives 'cors' and 'middleware'."""
    result = []
    for word in re.findall(r"[A-Za-z0-9]+", text):
        result.append(word.lower())
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", word)
        if len(parts) > 1:
            result += [p.lower() for p in parts]
    return result


class KeywordSearch:
    """BM25: a word counts more if it is rare, and less if the chunk is long."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.size = len(texts)
        counts = [Counter(words(t)) for t in texts]
        lengths = [sum(c.values()) for c in counts]
        average = sum(lengths) / self.size
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, count in enumerate(counts):
            for word, n in count.items():
                weight = n * (k1 + 1) / (n + k1 * (1 - b + b * lengths[i] / average))
                self.postings[word].append((i, weight))

    def scores(self, question: str) -> np.ndarray:
        result = np.zeros(self.size)
        for word in set(words(question)):
            found = self.postings.get(word, [])
            rarity = math.log(1 + (self.size - len(found) + 0.5) / (len(found) + 0.5))
            for i, weight in found:
                result[i] += rarity * weight
        return result


def merge(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: points for being near the top of each list.

    We merge positions, not scores, because the two scores use different scales.
    """
    points: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            points[chunk_id] += 1 / (k + position)
    return sorted(points, key=points.get, reverse=True)


class SearchEngine:
    def __init__(self):
        lines = (INDEX / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        self.chunks = [Chunk(**json.loads(line)) for line in lines]
        self.vectors = np.load(INDEX / "vectors.npy")
        self.keyword = KeywordSearch([c.search_text for c in self.chunks])
        self.embedder = Embedder()
        self._reranker: Reranker | None = None  # loaded only if the evaluation asks for it

    def similarity(self, question: str) -> np.ndarray:
        # One dot product per chunk. With under 2,000 chunks this is so fast
        # that a vector database would add work and no benefit.
        return self.vectors @ self.embedder.embed([question])[0]

    def by_vector(self, question: str, n: int) -> list[int]:
        return np.argsort(-self.similarity(question))[:n].tolist()

    def by_keyword(self, question: str, n: int) -> list[int]:
        return np.argsort(-self.keyword.scores(question), kind="stable")[:n].tolist()

    def by_both(self, question: str, n: int) -> list[int]:
        return merge([self.by_vector(question, 30), self.by_keyword(question, 30)])[:n]

    def search(self, question: str, n: int = 5) -> tuple[list[Chunk], float]:
        """What the live app uses: the best chunks, and how close the closest one is."""
        similarity = self.similarity(question)
        by_meaning = np.argsort(-similarity)[:30].tolist()
        ids = merge([by_meaning, self.by_keyword(question, 30)])[:n]
        return [self.chunks[i] for i in ids], float(similarity.max())

    def reranked(self, question: str, n: int, candidates: int = 20) -> list[tuple[int, float]]:
        self._reranker = self._reranker or Reranker()
        ids = self.by_both(question, candidates)
        scores = self._reranker.score(question, [self.chunks[i].search_text for i in ids])
        order = np.argsort(-scores)[:n]
        return [(ids[i], float(scores[i])) for i in order]
