"""`lab try <model>`: score one more embedding model on the same test questions, alone and fused with BM25."""

import json
import sys

import numpy as np
from fastembed import TextEmbedding

from .data import load
from .engines import BM25, EMBEDDERS, Dense, fuse
from .metrics import compare
from .quality import RESULTS, score


def main(model: str, prefix: str, names: list[str]) -> None:
    supported = [m["model"] for m in TextEmbedding.list_supported_models() if m["model"] not in EMBEDDERS]
    if model not in supported:
        sys.exit(f"{model!r} is not a fastembed model. Choose one of:\n" + "\n".join(sorted(supported)))
    EMBEDDERS[model] = (model, None, 512, prefix)
    rows = [json.loads(line) for line in (RESULTS / "per_query.jsonl").read_text().splitlines()]
    for name in names:
        data = load(name)
        measured = {r["id"]: r for r in rows if r["dataset"] == name}
        lexical, dense = BM25(data.docs), Dense(model, data.docs)
        dense.vectors /= np.linalg.norm(
            dense.vectors, axis=1, keepdims=True
        )  # not every model does this itself
        alone = [dense.search(q) for q in data.queries.values()]
        fused = [fuse(lexical.search(q), hits) for q, hits in zip(data.queries.values(), alone, strict=True)]
        for label, run, rival in ((model, alone, "bge"), (f"{model} + bm25", fused, "hybrid")):
            scores = score(data, run)
            theirs = np.array([measured[qid][rival] for qid in data.queries])
            c = compare(scores["ndcg_at_10"], theirs)
            print(
                f"{name}: {label}: nDCG@10 {scores['ndcg_at_10'].mean():.4f}, "
                f"recall@100 {scores['recall_at_100'].mean():.4f}, "
                f"against {rival} ({theirs.mean():.4f}) {c['diff']:+.4f} "
                f"[{c['low']:+.4f}, {c['high']:+.4f}], p {c['p']:.4f}"
            )
