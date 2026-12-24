"""Score every method on every dataset, tune the fusion on held-out questions, and test the differences."""

import hashlib
import json

import numpy as np

from .data import CACHE, DATASETS, ROOT, Dataset, load
from .engines import BM25, DEPTH, Dense, Reranker, fuse, rerank
from .metrics import compare, holm, interval, ndcg, recall, reciprocal_rank
from .slices import identifiers, named

RESULTS = ROOT / "evals" / "results"
RERANK_DEPTHS = (10, 20, 50)
WEIGHTS = [round(w * 0.1, 1) for w in range(11)]
METHODS = ("random", "bm25", "minilm", "bge", "hybrid", "hybrid_tuned", "hybrid_rerank")

# nDCG@10 and recall@100 that others published for the same test sets.
PUBLISHED = {
    # Pyserini, BM25 on the flat index: github.com/castorini/pyserini/blob/master/docs/2cr/beir.html
    "bm25": {"scifact": (0.679, 0.925), "nfcorpus": (0.322, 0.246), "fiqa": (0.236, 0.539)},
    # MTEB, full-precision model: github.com/embeddings-benchmark/results
    "minilm": {"scifact": (0.64508, 0.925), "nfcorpus": (0.31594, 0.31151), "fiqa": (0.36867, 0.70606)},
    # Model card, full-precision model: huggingface.co/BAAI/bge-small-en-v1.5
    "bge": {"scifact": (0.71275, 0.94167), "nfcorpus": (0.34305, 0.31135), "fiqa": (0.40343, 0.69552)},
}
# nDCG@10 of BM25's first 100 hits re-ranked by a six-layer MiniLM: BEIR paper, table 2 (BM25+CE).
PUBLISHED_RERANK = {"scifact": 0.688, "nfcorpus": 0.350, "fiqa": 0.347}
# The pairs were fixed before the test questions were scored.
PAIRS = [
    ("bge", "minilm"),
    ("bge", "bm25"),
    ("hybrid", "bm25"),
    ("hybrid", "bge"),
    ("hybrid_tuned", "hybrid"),
    ("hybrid_rerank", "hybrid"),
]


def rerank_scores(
    reranker: Reranker,
    key: str,
    queries: list[str],
    docs: list[str],
    hits: list,
    depth: int = max(RERANK_DEPTHS),
) -> list:
    """Cross-encoder scores of each query's first candidates. Slow, so they are kept on disk."""
    digest = hashlib.sha256(json.dumps([queries, [h[:depth].tolist() for h in hits]]).encode()).hexdigest()[
        :16
    ]
    path = CACHE / "rerank" / f"{key}-{digest}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    with path.open("a") as file:
        for query, candidates in list(zip(queries, hits, strict=True))[len(done) :]:
            scores = reranker.scores(query, [docs[i] for i in candidates[:depth]]).tolist()
            file.write(json.dumps(scores) + "\n")
            file.flush()
            done.append(scores)
    return [np.array(scores) for scores in done]


def score(data: Dataset, rankings: list[np.ndarray]) -> dict[str, np.ndarray]:
    rows = [
        ([data.doc_ids[i] for i in r], data.qrels[q]) for q, r in zip(data.queries, rankings, strict=True)
    ]
    return {
        "ndcg_at_10": np.array([ndcg(*row) for row in rows]),
        "recall_at_100": np.array([recall(*row) for row in rows]),
        "mrr_at_10": np.array([reciprocal_rank(*row) for row in rows]),
    }


def mismatched(data: Dataset, seed: int = 0) -> Dataset:
    """Negative control: every question gets the judgements of another question."""
    ids = list(data.qrels)
    order = np.random.default_rng(seed).permutation(len(ids))
    swapped = {ids[a]: data.qrels[ids[b]] for a, b in zip(order, np.roll(order, 1), strict=True)}
    return Dataset(data.name, data.doc_ids, data.docs, data.queries, swapped)


def tune(name: str, lexical: BM25, dense: dict[str, Dense]) -> dict:
    """nDCG@10 on the tuning split, for both embedding models and for each fusion weight."""
    dev = load(name, DATASETS[name][1])
    words = [lexical.search(q) for q in dev.queries.values()]
    vectors = {m: [engine.search(q) for q in dev.queries.values()] for m, engine in dense.items()}
    curve = {
        w: score(dev, [fuse(a, b, w) for a, b in zip(words, vectors["bge"], strict=True)])[
            "ndcg_at_10"
        ].mean()
        for w in WEIGHTS
    }
    return {
        "questions": len(dev.queries),
        "single": {m: round(float(score(dev, v)["ndcg_at_10"].mean()), 4) for m, v in vectors.items()},
        "fusion": {str(w): round(float(v), 4) for w, v in curve.items()},
        "best_weight": max(curve, key=curve.get),
    }


def evaluate(name: str, reranker: Reranker) -> tuple[dict, dict]:
    data = load(name)
    lexical = BM25(data.docs)
    dense = {m: Dense(m, data.docs) for m in ("minilm", "bge")}
    tuning = tune(name, lexical, dense)
    queries = list(data.queries.values())
    rng = np.random.default_rng(0)
    runs = {
        "random": [rng.choice(len(data.docs), DEPTH, replace=False) for _ in queries],
        "bm25": [lexical.search(q) for q in queries],
        "minilm": [dense["minilm"].search(q) for q in queries],
        "bge": [dense["bge"].search(q) for q in queries],
    }
    pairs = list(zip(runs["bm25"], runs["bge"], strict=True))
    runs["hybrid"] = [fuse(a, b) for a, b in pairs]
    runs["hybrid_tuned"] = [fuse(a, b, tuning["best_weight"]) for a, b in pairs]
    ce = rerank_scores(reranker, name, queries, data.docs, runs["hybrid"])
    by_depth = {d: [rerank(h, s, d) for h, s in zip(runs["hybrid"], ce, strict=True)] for d in RERANK_DEPTHS}
    runs["hybrid_rerank"] = by_depth[max(RERANK_DEPTHS)]
    # The set-up of the published re-ranking results, to check the re-ranker itself.
    ce = rerank_scores(reranker, f"{name}-bm25", queries, data.docs, runs["bm25"], DEPTH)
    bm25_reranked = score(data, [rerank(h, s, DEPTH) for h, s in zip(runs["bm25"], ce, strict=True)])

    scores = {m: score(data, runs[m]) for m in METHODS}
    swapped = mismatched(data)
    codes = named(data)
    out = {
        "documents": len(data.docs),
        "questions": len(queries),
        "tuning": tuning,
        "methods": {
            m: {
                **{metric: round(float(v.mean()), 4) for metric, v in s.items()},
                "ndcg_interval": [round(x, 4) for x in interval(s["ndcg_at_10"])],
                "no_results": sum(len(r) == 0 for r in runs[m]),
                "nothing_relevant_in_100": int((s["recall_at_100"] == 0).sum()),
                "ndcg_with_swapped_judgements": round(float(score(swapped, runs[m])["ndcg_at_10"].mean()), 4),
            }
            for m, s in scores.items()
        },
        "rerank_depth": {
            d: round(float(score(data, r)["ndcg_at_10"].mean()), 4) for d, r in by_depth.items()
        },
        "comparisons": [
            {"a": a, "b": b, **compare(scores[a]["ndcg_at_10"], scores[b]["ndcg_at_10"])} for a, b in PAIRS
        ],
        "bm25_reranked_100": round(float(bm25_reranked["ndcg_at_10"].mean()), 4),
        # Added after the results were seen, so it is not one of the corrected comparisons.
        "tuned_over_bge": compare(scores["hybrid_tuned"]["ndcg_at_10"], scores["bge"]["ndcg_at_10"]),
    }
    per_query = {
        qid: {
            "codes": codes.get(qid, []),
            **{m: round(float(scores[m]["ndcg_at_10"][i]), 4) for m in METHODS},
        }
        for i, qid in enumerate(data.queries)
    }
    return out, per_query


def named_slice(per_query: dict[str, dict]) -> dict:
    """The questions with a rare code in them against all the others, over the three datasets together."""
    rows = [row for dataset in per_query.values() for row in dataset.values()]
    out = {}
    for label, chosen in {
        "with_code": [r for r in rows if r["codes"]],
        "without_code": [r for r in rows if not r["codes"]],
    }.items():
        columns = {m: np.array([r[m] for r in chosen]) for m in METHODS}
        out[label] = {
            "questions": len(chosen),
            "ndcg_at_10": {m: round(float(v.mean()), 4) for m, v in columns.items()},
            "bm25_minus_bge": compare(columns["bm25"], columns["bge"]),
            "bge_missed_bm25_found": int(((columns["bge"] == 0) & (columns["bm25"] > 0)).sum()),
            "bm25_missed_bge_found": int(((columns["bm25"] == 0) & (columns["bge"] > 0)).sum()),
        }
    return out


def identifier_slice(reranker: Reranker, weights: dict[str, float]) -> dict:
    datasets = {name: load(name) for name in DATASETS}
    rows = identifiers(list(datasets.values()))
    for name, data in datasets.items():
        mine = [r for r in rows if r["dataset"] == name]
        lexical = BM25(data.docs)
        runs = {"bm25": [lexical.search(r["query"]) for r in mine]}
        for m in ("minilm", "bge"):
            engine = Dense(m, data.docs)
            runs[m] = [engine.search(r["query"]) for r in mine]
        pairs = list(zip(runs["bm25"], runs["bge"], strict=True))
        runs["hybrid"] = [fuse(a, b) for a, b in pairs]
        runs["hybrid_tuned"] = [fuse(a, b, weights[name]) for a, b in pairs]
        ce = rerank_scores(
            reranker, f"{name}-identifiers", [r["query"] for r in mine], data.docs, runs["hybrid"]
        )
        runs["hybrid_rerank"] = [
            rerank(h, s, max(RERANK_DEPTHS)) for h, s in zip(runs["hybrid"], ce, strict=True)
        ]
        for m, run in runs.items():
            for row, ranking in zip(mine, run, strict=True):
                found = [data.doc_ids[i] for i in ranking[:10]]
                row[m] = next((rank for rank, doc in enumerate(found, 1) if doc in row["relevant"]), None)
    methods = [m for m in METHODS if m in rows[0]]

    def share(chosen: list[dict]) -> dict:
        return {
            "queries": len(chosen),
            "found_in_top_10": {m: sum(r[m] is not None for r in chosen) for m in methods},
            "found_first": {m: sum(r[m] == 1 for r in chosen) for m in methods},
        }

    kinds = dict.fromkeys(r["kind"] for r in rows)
    return {
        "all": share(rows),
        **{k: share([r for r in rows if r["kind"] == k]) for k in kinds},
        "rows": rows,
    }


def main(names: list[str]) -> None:
    reranker = Reranker()
    results, per_query = {}, {}
    for name in names:
        results[name], per_query[name] = evaluate(name, reranker)
        print(name, json.dumps(results[name]["methods"]), flush=True)
    comparisons = [c for r in results.values() for c in r["comparisons"]]
    for c, p in zip(comparisons, holm([c["p"] for c in comparisons]), strict=True):
        c["p_holm"] = p
        c["proven"] = p < 0.05 and (c["low"] > 0 or c["high"] < 0)
        c.update({k: round(c[k], 4) for k in ("diff", "low", "high", "p", "p_holm")})
    out = {
        "rerank_depth": max(RERANK_DEPTHS),
        "published": PUBLISHED,
        "published_rerank": PUBLISHED_RERANK,
        "datasets": results,
        "named_slice": named_slice(per_query),
        "identifier_slice": identifier_slice(
            reranker, {name: r["tuning"]["best_weight"] for name, r in results.items()}
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "quality.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = [
        json.dumps({"dataset": d, "id": q, **row}) for d, rows in per_query.items() for q, row in rows.items()
    ]
    (RESULTS / "per_query.jsonl").write_text("\n".join(lines) + "\n")
