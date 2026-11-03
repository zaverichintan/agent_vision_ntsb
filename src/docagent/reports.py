"""Search over the NTSB reports: page passages and figure captions, keyword + embedding.

Chunks: each page's text split into ~120-word passages, and each figure caption as its own
chunk that points at the figure image. Every chunk keeps report id, page and figure number,
so every answer can cite exactly where it came from.

Search is hybrid: BM25 on words and cosine on embeddings, merged by reciprocal rank fusion.
With a million near-identical reports, embeddings alone return many look-alikes; exact
words (part numbers, alloy names, "striations") separate them. The index is a numpy matrix
here; the interface (build / save / load / search) is what a vector database replaces at scale.

Embeddings come from OLLAMA_EMBED_URL (default: this machine), never an external service.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .llm import OllamaClient

EMBED_MODEL = "nomic-embed-text"
WORD_RE = re.compile(r"[a-z0-9][a-z0-9.\-]*")


@dataclass
class Chunk:
    id: str
    report: str
    page: int
    kind: str            # "text" | "caption"
    text: str
    figure: int | None = None
    image_path: str | None = None


def tokens(s: str) -> list[str]:
    return WORD_RE.findall(s.lower())


def chunk_report(doc: dict, words_per_chunk: int = 120, overlap: int = 30) -> list[Chunk]:
    chunks = []
    for p in doc["pages"]:
        words = p["text"].split()
        step = words_per_chunk - overlap
        for k, start in enumerate(range(0, max(len(words) - overlap, 1), step)):
            text = " ".join(words[start:start + words_per_chunk])
            if len(text) > 40:
                cid = f"{doc['doc_id']}:p{p['page']}:t{k}"
                chunks.append(Chunk(cid, doc["doc_id"], p["page"], "text", text))
    for f in doc["figures"]:
        chunks.append(Chunk(f"{doc['doc_id']}:fig{f['figure_no']}", doc["doc_id"], f["page"], "caption",
                            f["caption"], f["figure_no"], f.get("image_path")))
    return chunks


class ReportIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks, self.vectors = chunks, vectors
        self._tf = [Counter(tokens(c.text)) for c in chunks]
        self._len = np.array([sum(tf.values()) for tf in self._tf], dtype=float)
        df = Counter(t for tf in self._tf for t in tf)
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @staticmethod
    def client() -> OllamaClient:
        url = os.environ.get("OLLAMA_EMBED_URL") or "http://127.0.0.1:11434"
        return OllamaClient(url=url, cache_dir=None)

    @classmethod
    def build(cls, parsed_dir: Path = Path("artifacts/parsed")) -> "ReportIndex":
        chunks = [c for d in sorted(parsed_dir.glob("ntsb_*/doc.json"))
                  for c in chunk_report(json.loads(d.read_text()))]
        cl = cls.client()
        vecs = []
        for i in range(0, len(chunks), 32):  # nomic-embed expects a task prefix
            vecs += cl.embed(EMBED_MODEL, ["search_document: " + c.text for c in chunks[i:i + 32]])
        v = np.array(vecs, dtype=np.float32)
        return cls(chunks, v / np.linalg.norm(v, axis=1, keepdims=True))

    def save(self, path: Path = Path("artifacts/index")) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        (path / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))

    @classmethod
    def load(cls, path: Path = Path("artifacts/index")) -> "ReportIndex":
        chunks = [Chunk(**c) for c in json.loads((path / "chunks.json").read_text())]
        return cls(chunks, np.load(path / "vectors.npy"))

    def _bm25(self, query: str, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        q = tokens(query)
        avg = self._len.mean()
        s = np.zeros(len(self.chunks))
        for i, tf in enumerate(self._tf):
            for t in q:
                if t in tf:
                    s[i] += self._idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * self._len[i] / avg))
        return s

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        """mode: hybrid | bm25 | dense."""
        ranks = []
        if mode in ("hybrid", "bm25"):
            ranks.append(np.argsort(-self._bm25(query)))
        if mode in ("hybrid", "dense"):
            qv = np.array(self.client().embed(EMBED_MODEL, ["search_query: " + query])[0], dtype=np.float32)
            ranks.append(np.argsort(-(self.vectors @ (qv / np.linalg.norm(qv)))))
        fused = Counter()
        for order in ranks:  # reciprocal rank fusion: robust, no score calibration needed
            for r, i in enumerate(order[:50]):
                fused[int(i)] += 1 / (60 + r)
        return [(self.chunks[i], round(s, 4)) for i, s in fused.most_common(k)]


class Retriever:
    """A versioned search setting, so the harness can compare search modes like any component."""

    component = "report_retriever"

    def __init__(self, version: str, mode: str, index_dir: Path = Path("artifacts/index")):
        self.version, self.mode, self.index_dir = version, mode, index_dir
        self._index: ReportIndex | None = None

    @property
    def index(self) -> ReportIndex:
        if self._index is None:
            self._index = ReportIndex.load(self.index_dir)
        return self._index

    def describe(self) -> dict:
        return {"version": self.version, "mode": self.mode, "embed_model": EMBED_MODEL,
                "chunks": len(self.index.chunks)}

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        return self.index.search(query, k=k, mode=self.mode)

    def search_balanced(self, query: str, per_report: int = 2) -> list[tuple[Chunk, float]]:
        """Top passages from EACH report. One report holds 109 of 164 chunks; plain top-k then
        shows the answer step only that report's failure mode (diagnosis v0)."""
        ranked = self.index.search(query, k=len(self.index.chunks), mode=self.mode)
        out, seen = [], {}
        for c, s in ranked:
            if seen.get(c.report, 0) < per_report:
                out.append((c, s))
                seen[c.report] = seen.get(c.report, 0) + 1
        return out
