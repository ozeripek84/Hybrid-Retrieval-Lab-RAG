"""What each method costs: latency, memory and CPU time, one question at a time, as in a small service.

Every measurement runs in its own process, so that the memory of one method does not count for another.
"""

import json
import os
import platform
import random
import resource
import subprocess
import sys
import time

import numpy as np

from .data import CACHE, load
from .engines import BM25, THREADS, Dense, Reranker, fuse, rerank
from .quality import RERANK_DEPTHS, RESULTS

METHODS = ("bm25", "minilm", "bge", "hybrid", "hybrid_rerank")
QUESTIONS = {"hybrid_rerank": 100}  # the others get 200
INDEX_SAMPLE = 200
# On-demand price of an AWS c7g.large (2 vCPU, us-east-1), read from the AWS price list on 2026-12-24.
USD_PER_CPU_HOUR = 0.0725 / 2


def model_mb(*names: str) -> float:
    repositories = {
        "minilm": "all-MiniLM-L6-v2",
        "bge": "bge-small-en-v1.5",
        "reranker": "ms-marco-MiniLM-L-6-v2",
    }
    files = [
        next(
            (CACHE / "models").glob(
                f"models--Xenova--{repositories[n]}/snapshots/*/onnx/model_quantized.onnx"
            )
        )
        for n in names
    ]
    return sum(f.stat().st_size for f in files) / 1e6


def measure(name: str, method: str) -> dict:
    data = load(name)
    index_mb, models, build = 0.0, [], {}
    lexical = dense = reranker = None
    if method in ("bm25", "hybrid", "hybrid_rerank"):
        started = time.process_time()
        lexical = BM25(data.docs)
        build["bm25"] = (time.process_time() - started) / len(data.docs) * 1000
        index_mb += sum(lexical.index.scores[k].nbytes for k in ("data", "indices", "indptr")) / 1e6
    if method != "bm25":
        model = "minilm" if method == "minilm" else "bge"
        dense = Dense(model, data.docs)
        index_mb += dense.vectors.nbytes / 1e6
        models.append(model)
    if method in ("minilm", "bge"):
        sample = sorted(random.Random(0).sample(data.docs, min(INDEX_SAMPLE, len(data.docs))), key=len)
        started = time.process_time()
        list(dense.model.embed(sample, batch_size=32))
        build[method] = (time.process_time() - started) / len(sample) * 1000
    if method == "hybrid_rerank":
        reranker = Reranker()
        models.append("reranker")

    def answer(question: str) -> np.ndarray:
        if method == "bm25":
            return lexical.search(question)
        if method in ("minilm", "bge"):
            return dense.search(question)
        found = fuse(lexical.search(question), dense.search(question))
        if reranker:
            depth = max(RERANK_DEPTHS)
            found = rerank(found, reranker.scores(question, [data.docs[i] for i in found[:depth]]), depth)
        return found

    questions = list(data.queries.values())
    questions = random.Random(0).sample(questions, min(QUESTIONS.get(method, 200), len(questions)))
    for question in questions[:5]:  # warm-up
        answer(question)
    wall, cpu = [], []
    for question in questions:
        clock, used = time.perf_counter(), time.process_time()
        answer(question)
        wall.append(time.perf_counter() - clock)
        cpu.append(time.process_time() - used)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "questions": len(questions),
        "p50_ms": round(float(np.percentile(wall, 50)) * 1000, 2),
        "p95_ms": round(float(np.percentile(wall, 95)) * 1000, 2),
        "cpu_ms": round(float(np.mean(cpu)) * 1000, 2),
        "usd_per_1000_questions": round(float(np.mean(cpu)) * 1000 / 3600 * USD_PER_CPU_HOUR, 6),
        "index_mb": round(index_mb, 1),
        "model_mb": round(model_mb(*models), 1),
        "peak_process_mb": round(peak / (1e6 if platform.system() == "Darwin" else 1e3)),
        "index_cpu_s_per_1000_documents": {k: round(v, 2) for k, v in build.items()},
        "load_average": round(os.getloadavg()[0], 1),
    }


def main(names: list[str]) -> None:
    out = {
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
        "threads": THREADS,
        "usd_per_cpu_hour": USD_PER_CPU_HOUR,
        "datasets": {name: {} for name in names},
    }
    # NumPy's matrix library takes every core unless it is told otherwise before it is loaded.
    env = {**os.environ, "OPENBLAS_NUM_THREADS": str(THREADS), "VECLIB_MAXIMUM_THREADS": str(THREADS)}
    for name in names:
        for method in METHODS:
            command = [sys.executable, "-m", "retrieval_lab.bench", name, method]
            result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, env=env).stdout
            out["datasets"][name][method] = json.loads(result.splitlines()[-1])
            print(name, method, result.splitlines()[-1], flush=True)
    (RESULTS / "cost.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    print(json.dumps(measure(*sys.argv[1:])))
