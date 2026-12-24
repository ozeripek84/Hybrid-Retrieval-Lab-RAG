"""The search methods. Each returns document positions, best first; nothing here knows the right answers."""

import hashlib

import bm25s
import numpy as np
import Stemmer
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .data import CACHE

DEPTH = 100
THREADS = 2  # as many as the cloud machine whose price bench.py uses
CHUNK = 2048  # documents embedded between two saves

# Two small embedding models and a re-ranker, all int8 ONNX files that run on a laptop CPU.
# name: (repository, pooling, input limit in tokens, prefix for queries), as the model cards say.
EMBEDDERS = {
    "minilm": ("Xenova/all-MiniLM-L6-v2", PoolingType.MEAN, 256, ""),
    "bge": (
        "Xenova/bge-small-en-v1.5",
        PoolingType.CLS,
        512,
        "Represent this sentence for searching relevant passages: ",
    ),
}
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"

for _name, (_repo, _pooling, _, _) in EMBEDDERS.items():
    TextEmbedding.add_custom_model(
        model=_name,
        pooling=_pooling,
        normalization=True,
        sources=ModelSource(hf=_repo),
        dim=384,
        model_file="onnx/model_quantized.onnx",
    )
TextCrossEncoder.add_custom_model(
    model="reranker", sources=ModelSource(hf=RERANKER), model_file="onnx/model_quantized.onnx"
)


def top(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]
    return best[np.argsort(-scores[best], kind="stable")]


class BM25:
    """Lucene's scoring with the parameters Pyserini uses for its published BEIR results."""

    def __init__(self, docs: list[str]) -> None:
        self.stem = Stemmer.Stemmer("english")
        self.index = bm25s.BM25(k1=0.9, b=0.4, method="lucene")
        self.index.index(self.tokens(docs), show_progress=False)
        self.size = len(docs)

    def tokens(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stem, show_progress=False)

    def search(self, query: str, k: int = DEPTH) -> np.ndarray:
        found, scores = self.index.retrieve(self.tokens([query]), k=min(k, self.size), show_progress=False)
        return found[0][scores[0] > 0]  # a document that shares no word with the query is not a result


class Dense:
    def __init__(self, name: str, docs: list[str]) -> None:
        self.name = name
        _, _, limit, self.prefix = EMBEDDERS[name]
        self.model = TextEmbedding(name, cache_dir=str(CACHE / "models"), threads=THREADS)
        self.model.model.tokenizer.enable_truncation(limit)
        self.vectors = self.embed_documents(docs)

    def embed_documents(self, docs: list[str]) -> np.ndarray:
        digest = hashlib.sha256("\0".join([self.name, *docs]).encode()).hexdigest()[:16]
        path = CACHE / "vectors" / f"{self.name.replace('/', '-')}-{digest}.npy"
        if path.exists():
            return np.load(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        order = np.array(
            sorted(range(len(docs)), key=lambda i: len(docs[i]))
        )  # similar lengths, less padding
        vectors = np.empty((len(docs), self.model.embedding_size), dtype=np.float32)
        parts = []
        for start in range(0, len(docs), CHUNK):  # embedding can take hours, so an interrupted run resumes
            rows, part = order[start : start + CHUNK], path.with_suffix(f".{start}.part.npy")
            if not part.exists():
                np.save(part, np.array(list(self.model.embed([docs[i] for i in rows], batch_size=32))))
            vectors[rows] = np.load(part)
            parts.append(part)
        np.save(path, vectors)
        for part in parts:
            part.unlink()
        return vectors

    def search(self, query: str, k: int = DEPTH) -> np.ndarray:
        vector = next(iter(self.model.embed([self.prefix + query])))
        return top(self.vectors @ vector, k)


def fuse(lexical: np.ndarray, dense: np.ndarray, weight: float = 0.5, k: int = DEPTH) -> np.ndarray:
    """Weighted reciprocal rank fusion. `weight` is the share of the dense list; 0.5 is plain RRF."""
    scores: dict[int, float] = {}
    for ranking, share in ((lexical, 1 - weight), (dense, weight)):
        for rank, doc in enumerate(ranking, 1):
            scores[int(doc)] = scores.get(int(doc), 0.0) + share / (60 + rank)
    return np.array(sorted(scores, key=lambda doc: -scores[doc])[:k], dtype=int)


class Reranker:
    def __init__(self) -> None:
        self.model = TextCrossEncoder("reranker", cache_dir=str(CACHE / "models"), threads=THREADS)

    def scores(self, query: str, docs: list[str]) -> np.ndarray:
        return np.array(list(self.model.rerank(query, docs, batch_size=16)), dtype=np.float32)


def rerank(candidates: np.ndarray, scores: np.ndarray, depth: int) -> np.ndarray:
    """Reorder the first `depth` candidates by the cross-encoder's scores and leave the rest in place."""
    head = np.argsort(-scores[:depth], kind="stable")
    return np.concatenate([candidates[:depth][head], candidates[depth:]])
