"""Draw the charts and write the README tables from evals/results. `check` fails if they are out of date."""

import json
import re

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

from .data import ROOT
from .quality import RESULTS

README = ROOT / "README.md"
DOCS = ROOT / "docs"
DATASETS = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}
NAMES = {
    "random": "Random order (control)",
    "bm25": "BM25",
    "minilm": "Embeddings, all-MiniLM-L6-v2",
    "bge": "Embeddings, bge-small-en-v1.5",
    "hybrid": "BM25 + bge, fused",
    "hybrid_tuned": "BM25 + bge, tuned weight",
    "hybrid_rerank": "BM25 + bge, fused, re-ranked",
}
SHORT = {
    "bm25": "BM25",
    "minilm": "MiniLM",
    "bge": "bge",
    "hybrid": "fused",
    "hybrid_tuned": "tuned fusion",
    "hybrid_rerank": "re-ranked",
}
INK, QUIET, GRID, BLUE, ORANGE, AQUA, GRAY = (
    "#191919",
    "#666666",
    "#e4e4e4",
    "#257de0",
    "#f47230",
    "#00b894",
    "#a3a3a3",
)


def load() -> tuple[dict, dict]:
    return tuple(json.loads((RESULTS / f"{name}.json").read_text()) for name in ("quality", "cost"))


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": QUIET,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": QUIET,
            "ytick.color": QUIET,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "svg.hashsalt": "retrieval-lab",
            "svg.fonttype": "none",
        }
    )


def save(figure, name: str) -> None:
    figure.savefig(DOCS / f"{name}.svg", bbox_inches="tight", facecolor="white", metadata={"Date": None})
    plt.close(figure)


def gain_against_latency(quality: dict, cost: dict) -> None:
    figure, axes = plt.subplots(1, len(quality["datasets"]), figsize=(11, 3.9), squeeze=False)
    for axis, (name, result) in zip(axes[0], quality["datasets"].items(), strict=True):
        for method, measured in cost["datasets"][name].items():
            x, y = measured["p50_ms"], result["methods"][method]["ndcg_at_10"]
            axis.scatter(x, y, s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
            right = method != "hybrid_rerank"
            axis.annotate(
                SHORT[method],
                (x, y),
                xytext=(8 if right else -8, -4 if method != "hybrid" else 5),
                textcoords="offset points",
                ha="left" if right else "right",
            )
        axis.set_xscale("log")
        axis.margins(x=0.25, y=0.2)
        axis.set_title(DATASETS[name], loc="left", fontsize=12, color=INK)
        axis.set_xlabel("Median latency per question (ms, log scale)")
    axes[0][0].set_ylabel("nDCG@10")
    figure.tight_layout(w_pad=2)
    save(figure, "gain-vs-latency")


def differences(quality: dict) -> None:
    figure, axes = plt.subplots(1, len(quality["datasets"]), figsize=(11, 3.4), sharey=True, squeeze=False)
    for axis, (name, result) in zip(axes[0], quality["datasets"].items(), strict=True):
        rows = result["comparisons"][::-1]
        for y, c in enumerate(rows):
            colour = BLUE if c["proven"] else GRAY
            axis.plot([c["low"], c["high"]], [y, y], color=colour, linewidth=2, solid_capstyle="round")
            axis.scatter(c["diff"], y, s=64, color=colour, edgecolor="white", linewidth=2, zorder=3)
        axis.axvline(0, color=QUIET, linewidth=1)
        axis.grid(axis="y", visible=False)
        axis.set_yticks(range(len(rows)), [f"{SHORT[c['a']]} over {SHORT[c['b']]}" for c in rows])
        axis.set_ylim(-0.6, len(rows) - 0.4)
        axis.set_title(DATASETS[name], loc="left", fontsize=12, color=INK)
        axis.set_xlabel("Difference in nDCG@10")
    axes[0][0].tick_params(axis="y", labelcolor=INK)
    handles = [
        plt.Line2D([], [], color=c, marker="o", linewidth=2, label=label)
        for c, label in ((BLUE, "more than noise"), (GRAY, "not proven"))
    ]
    figure.legend(handles=handles, loc="upper right", ncols=2, frameon=False, bbox_to_anchor=(0.99, 1.08))
    figure.tight_layout(w_pad=2)
    save(figure, "differences")


def fusion_weight(quality: dict) -> None:
    figure, axis = plt.subplots(figsize=(7, 3.8))
    for colour, (name, result) in zip((BLUE, ORANGE, AQUA), quality["datasets"].items(), strict=False):
        curve = result["tuning"]["fusion"]
        x, y = [float(w) for w in curve], list(curve.values())
        axis.plot(x, y, color=colour, linewidth=2, solid_capstyle="round")
        best = max(range(len(y)), key=y.__getitem__)
        axis.scatter(x[best], y[best], s=70, color=colour, edgecolor="white", linewidth=2, zorder=3)
        axis.annotate(
            f"{x[best]:.1f}", (x[best], y[best]), xytext=(0, 9), textcoords="offset points", ha="center"
        )
        axis.annotate(DATASETS[name], (1, y[-1]), xytext=(8, 0), textcoords="offset points", va="center")
    axis.set_xlabel("Weight of the embedding list (0 = BM25 only, 1 = embeddings only)")
    axis.set_ylabel("nDCG@10 on the tuning questions")
    axis.margins(y=0.15)
    save(figure, "fusion-weight")


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
            *("| " + " | ".join(r) + " |" for r in rows),
        ]
    )


def quality_table(quality: dict) -> str:
    rows = []
    for method, label in NAMES.items():
        row = [label]
        for name in quality["datasets"]:
            m = quality["datasets"][name]["methods"][method]
            low, high = m["ndcg_interval"]
            row.append(f"{m['ndcg_at_10']:.3f} ({low:.3f}-{high:.3f})")
        rows.append(row)
    return table(["nDCG@10 (95% interval)", *(DATASETS[n] for n in quality["datasets"])], rows)


def other_metrics(quality: dict) -> str:
    names = list(quality["datasets"])
    rows = []
    for method, label in NAMES.items():
        cells = [quality["datasets"][n]["methods"][method] for n in names]
        rows.append(
            [label]
            + [f"{c['recall_at_100']:.3f}" for c in cells]
            + [f"{c['mrr_at_10']:.3f}" for c in cells]
            + [" / ".join(str(c["no_results"]) for c in cells)]
        )
    head = [
        "Method",
        *(f"Recall@100 {DATASETS[n]}" for n in names),
        *(f"MRR@10 {DATASETS[n]}" for n in names),
    ]
    return table([*head, "Questions without any result"], rows)


def cost_table(cost: dict) -> str:
    rows = []
    for name, methods in cost["datasets"].items():
        for method, m in methods.items():
            rows.append(
                [
                    DATASETS[name],
                    NAMES[method],
                    f"{m['p50_ms']:.1f}",
                    f"{m['p95_ms']:.1f}",
                    f"{m['index_mb']:.1f}",
                    f"{m['model_mb']:.0f}",
                    str(m["peak_process_mb"]),
                    f"${m['usd_per_1000_questions']:.5f}",
                ]
            )
    head = [
        "Dataset",
        "Method",
        "p50 ms",
        "p95 ms",
        "Index MB",
        "Model MB",
        "Peak process MB",
        "1,000 questions",
    ]
    return table(head, rows)


def reference_table(quality: dict) -> str:
    rows = []
    for method, values in quality["published"].items():
        for name in quality["datasets"]:
            m = quality["datasets"][name]["methods"][method]
            ndcg, recall = values[name]
            rows.append(
                [
                    NAMES[method],
                    DATASETS[name],
                    f"{m['ndcg_at_10']:.3f}",
                    f"{ndcg:.3f}",
                    f"{m['ndcg_at_10'] - ndcg:+.3f}",
                    f"{m['recall_at_100']:.3f}",
                    f"{recall:.3f}",
                    f"{m['recall_at_100'] - recall:+.3f}",
                ]
            )
    head = ["Method", "Dataset", "nDCG@10", "published", "gap", "Recall@100", "published", "gap"]
    return table(head, rows)


def control_table(quality: dict) -> str:
    rows = []
    for method in ("random", "bm25", "bge", "hybrid_rerank"):
        cells = [quality["datasets"][n]["methods"][method] for n in quality["datasets"]]
        rows.append(
            [NAMES[method]]
            + [f"{c['ndcg_at_10']:.3f} → {c['ndcg_with_swapped_judgements']:.3f}" for c in cells]
        )
    return table(["nDCG@10, right → swapped judgements", *(DATASETS[n] for n in quality["datasets"])], rows)


def names_table(quality: dict) -> str:
    slices = quality["identifier_slice"]
    kinds = [k for k in slices if k not in ("all", "rows")]
    methods = list(slices["all"]["found_in_top_10"])
    rows = [
        [NAMES[m]]
        + [f"{slices[k]['found_in_top_10'][m]}/{slices[k]['queries']}" for k in kinds]
        + [f"{slices['all']['found_in_top_10'][m]}/{slices['all']['queries']}"]
        + [f"{slices['all']['found_first'][m]}/{slices['all']['queries']}"]
        for m in methods
    ]
    return table(["Found in the top 10", *(k.capitalize() for k in kinds), "All", "All, at rank 1"], rows)


def named_table(quality: dict) -> str:
    with_code, without = quality["named_slice"]["with_code"], quality["named_slice"]["without_code"]
    rows = [
        [NAMES[m], f"{with_code['ndcg_at_10'][m]:.3f}", f"{without['ndcg_at_10'][m]:.3f}"]
        for m in NAMES
        if m != "random"
    ]
    head = [
        "nDCG@10, three datasets together",
        f"Rare code in the question ({with_code['questions']})",
        f"All other questions ({without['questions']})",
    ]
    return table(head, rows)


BLOCKS = {
    "quality": lambda q, c: quality_table(q),
    "other": lambda q, c: other_metrics(q),
    "cost": lambda q, c: cost_table(c),
    "reference": lambda q, c: reference_table(q),
    "controls": lambda q, c: control_table(q),
    "identifiers": lambda q, c: names_table(q),
    "named": lambda q, c: named_table(q),
}


def render(text: str) -> str:
    quality, cost = load()
    for name, build in BLOCKS.items():
        block = f"<!-- {name} -->\n{build(quality, cost)}\n<!-- /{name} -->"
        text, count = re.subn(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _, b=block: b, text, flags=re.S)
        if count != 1:
            raise ValueError(f"README needs one <!-- {name} --> block")
    return text


def is_current() -> bool:
    text = README.read_text(encoding="utf-8")
    return render(text) == text


def main() -> None:
    style()
    DOCS.mkdir(exist_ok=True)
    quality, cost = load()
    gain_against_latency(quality, cost)
    differences(quality)
    fusion_weight(quality)
    README.write_text(render(README.read_text(encoding="utf-8")), encoding="utf-8")
