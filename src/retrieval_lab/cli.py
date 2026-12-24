"""lab all | quality | bench | report | check | smoke | try <embedding model>"""

import argparse
import sys

from . import bench, quality, report, swap
from .data import DATASETS, load
from .engines import BM25
from .quality import PUBLISHED, score

TOLERANCE = 0.02


def smoke() -> None:
    """The quick check for CI: BM25 on the smallest sets must still match the published scores."""
    for name in ("scifact", "nfcorpus"):
        data = load(name)
        engine = BM25(data.docs)
        got = score(data, [engine.search(q) for q in data.queries.values()])["ndcg_at_10"].mean()
        expected = PUBLISHED["bm25"][name][0]
        print(f"{name}: BM25 nDCG@10 {got:.4f}, published {expected:.4f}")
        if abs(got - expected) > TOLERANCE:
            sys.exit(f"{name} is more than {TOLERANCE} away from the published score")


def main() -> None:
    parser = argparse.ArgumentParser(prog="lab", description=__doc__)
    parser.add_argument("command", choices=["all", "quality", "bench", "report", "check", "smoke", "try"])
    parser.add_argument("model", nargs="?", default="", help="for try: a model from fastembed's list")
    parser.add_argument("--prefix", default="", help="for try: text the model expects before a question")
    parser.add_argument("--on", nargs="+", choices=list(DATASETS), default=["scifact"], help="for try")
    args = parser.parse_args()
    command = args.command
    names = list(DATASETS)
    if command in ("all", "quality"):
        quality.main(names)
    if command in ("all", "bench"):
        bench.main(names)
    if command in ("all", "report"):
        report.main()
    if command == "check" and not report.is_current():
        sys.exit("The README tables do not match evals/results: run `uv run lab report`")
    if command == "smoke":
        smoke()
    if command == "try":
        swap.main(args.model, args.prefix, args.on)
