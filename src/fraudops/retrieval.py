"""Hybrid policy search: BM25 + dense vectors, rank fusion, re-ranking, clearance filter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union
from sklearn.preprocessing import normalize

# Chosen by `evals.run`: on this small library, dense search alone ranks best.
# Compare again after adding documents or switching to a neural embedder.
DEFAULT_MODE = "dense"
CLEARANCE = {"analyst": 1, "senior_analyst": 2}
STOP = set("a an and are as at be before by can do does for from how i if in is it its may must "
           "not of on or our should that the their them then they this to us we what when which "
           "who will with you your has have".split())


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 4:
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    title: str
    section: str
    text: str
    clearance: str

    @property
    def searchable(self) -> str:
        return f"{self.title}. {self.section}. {self.text}"


def load_chunks(folder: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        _, front, body = path.read_text(encoding="utf-8").split("---", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        sections = re.findall(r"^## (.+)\n([\s\S]+?)(?=^## |\Z)", body, flags=re.M)
        for i, (name, text) in enumerate(sections, 1):
            chunks.append(Chunk(f"{meta['id']}-{i}", meta["id"], meta["title"], name.strip(),
                                " ".join(text.split()), meta["clearance"]))
    return chunks


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> np.ndarray: ...
    def embed(self, text: str) -> np.ndarray: ...


class LsaEmbedder:
    """Small local embedder that needs no download. Weaker than a neural model."""

    def fit(self, texts: list[str]) -> np.ndarray:
        self.vec = make_union(
            TfidfVectorizer(tokenizer=tokens, token_pattern=None, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
        m = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(min(32, len(texts) - 1), random_state=7)
        return normalize(self.svd.fit_transform(m)).astype("float32")

    def embed(self, text: str) -> np.ndarray:
        return normalize(self.svd.transform(self.vec.transform([text]))).astype("float32")


class SentenceTransformerEmbedder:
    """Neural option. Install the `embeddings` extra."""

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def fit(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True).astype("float32")

    def embed(self, text: str) -> np.ndarray:
        return self.model.encode([text], normalize_embeddings=True).astype("float32")


class PolicyIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.embedder = embedder or LsaEmbedder()
        self.token_sets = [set(tokens(c.searchable)) for c in chunks]
        self.heading_sets = [set(tokens(f"{c.title} {c.section}")) for c in chunks]
        self.bm25 = BM25Okapi([tokens(c.searchable) for c in chunks])
        vectors = self.embedder.fit([c.searchable for c in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        df = {}
        for s in self.token_sets:
            for t in s:
                df[t] = df.get(t, 0) + 1
        self.idf = {t: float(np.log(1 + len(chunks) / n)) for t, n in df.items()}

    @classmethod
    def from_folder(cls, folder: Path, embedder: Embedder | None = None) -> PolicyIndex:
        return cls(load_chunks(folder), embedder)

    def _bm25(self, q: str) -> list[int]:
        scores = self.bm25.get_scores(tokens(q))
        return [int(i) for i in np.argsort(-scores) if scores[i] > 0]

    def _dense(self, q: str) -> list[int]:
        _, ids = self.index.search(self.embedder.embed(q), len(self.chunks))
        return [int(i) for i in ids[0]]

    def _rerank(self, q: str, fused: dict[int, float]) -> list[int]:
        """Blend fused rank with weighted query coverage, counting headings twice."""
        want = set(tokens(q))
        total = sum(self.idf.get(t, 0) for t in want) or 1.0
        top = max(fused.values(), default=1.0)

        def score(i: int) -> float:
            body = sum(self.idf.get(t, 0) for t in want & self.token_sets[i])
            head = sum(self.idf.get(t, 0) for t in want & self.heading_sets[i])
            return fused[i] / top + (body + head) / (2 * total)
        return sorted(fused, key=score, reverse=True)

    def search(self, query: str, role: str = "analyst", k: int = 4,
               mode: str = DEFAULT_MODE) -> list[Chunk]:
        """mode: bm25 | dense | hybrid | rerank. The clearance filter runs before ranking."""
        level = CLEARANCE[role]
        allowed = {i for i, c in enumerate(self.chunks) if CLEARANCE[c.clearance] <= level}
        lists = {"bm25": [self._bm25], "dense": [self._dense]}.get(mode, [self._bm25, self._dense])
        fused: dict[int, float] = {}
        for ranker in lists:
            ranked = [i for i in ranker(query) if i in allowed][:20]
            for rank, i in enumerate(ranked):
                fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)
        order = (self._rerank(query, fused) if mode == "rerank"
                 else sorted(fused, key=fused.get, reverse=True))
        return [self.chunks[i] for i in order[:k]]
