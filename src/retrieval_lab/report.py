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
RUNS = "https://github.com/ozeripek84/Hybrid-Retrieval-Lab-RAG/actions/runs"
SCORES, COSTS = f"{RUNS}/51676880650", f"{RUNS}/51687502869"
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
            beside = method in ("bge", "hybrid")
            offset = (8, -4) if beside else (0, -16) if method == "minilm" else (0, 8)
            axis.annotate(
                SHORT[method],
                (x, y),
                xytext=offset,
                textcoords="offset points",
                ha="left" if beside else "center",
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


def signed(x: float) -> str:
    return f"{x:+.3f}".replace("-0.000", "+0.000")


def pair(quality: dict, name: str, a: str, b: str) -> dict:
    return next(c for c in quality["datasets"][name]["comparisons"] if (c["a"], c["b"]) == (a, b))


def claim(*facts: bool) -> None:
    """The sentences below are written for these results. If new results contradict one, stop."""
    if not all(facts):
        raise ValueError("a sentence in the README is no longer true: rewrite it in report.py")


def gains(quality: dict, a: str, b: str) -> str:
    return ", ".join(f"{pair(quality, n, a, b)['diff']:+.3f} on {DATASETS[n]}" for n in DATASETS)


def findings(quality: dict, cost: dict) -> str:
    data = quality["datasets"]
    fused, tuned = (pair(quality, "fiqa", *p) for p in (("hybrid", "bge"), ("hybrid_tuned", "hybrid")))
    fiqa = data["fiqa"]
    codes = quality["identifier_slice"]["all"]["found_in_top_10"]
    slow, fast = (cost["datasets"]["fiqa"][m]["p50_ms"] for m in ("hybrid_rerank", "hybrid"))
    size = {m: cost["datasets"]["fiqa"][m]["model_mb"] for m in ("bge", "minilm")}
    claim(
        all(pair(quality, n, "hybrid", "bm25")["proven"] for n in DATASETS),
        [n for n in DATASETS if pair(quality, n, "bge", "bm25")["proven"]] == ["fiqa"],
        fused["proven"] and fused["diff"] < 0,
        [n for n in DATASETS if pair(quality, n, "hybrid_tuned", "hybrid")["proven"]] == ["fiqa"],
        not any(pair(quality, n, "hybrid_rerank", "hybrid")["proven"] for n in DATASETS),
        all(pair(quality, n, "bge", "minilm")["proven"] for n in DATASETS),
    )
    return "\n".join(
        [
            "- **Adding embeddings to BM25 is the step that pays.** The fused list beats BM25 on all three sets: "
            f"{gains(quality, 'hybrid', 'bm25')}. Embeddings alone do so beyond noise only on FiQA.",
            f"- **Plain fusion can also hurt.** On FiQA BM25 is far weaker than the embeddings "
            f"({fiqa['methods']['bm25']['ndcg_at_10']:.3f} against {fiqa['methods']['bge']['ndcg_at_10']:.3f}), and "
            f"mixing it in at equal weight costs {-fused['diff']:.3f} compared with the embeddings alone. A weight "
            f"tuned on other questions wins {tuned['diff']:.3f} back. On the other two sets tuning changed nothing "
            "beyond noise.",
            f"- **The re-ranker did not earn its time.** On FiQA it takes {slow:,.0f} ms per question, fusion takes "
            f"{fast:.0f} ms, and there is no proven gain on any set ({gains(quality, 'hybrid_rerank', 'hybrid')}). "
            f"It does work: on top of BM25 alone it lifts FiQA from {fiqa['methods']['bm25']['ndcg_at_10']:.3f} to "
            f"{fiqa['bm25_reranked_100']:.3f}, in line with the published result (see Checks). It repairs a weak "
            "list, and the fused list is not weak.",
            "- **The embedding model matters.** bge beats MiniLM on all three sets: "
            f"{gains(quality, 'bge', 'minilm')}. It is {size['bge'] - size['minilm']:.0f} MB larger.",
            f"- **Embeddings do not find codes.** Given a bare identifier such as `NCT00990587`, bge has a right "
            f"document in its top 10 for {codes['bge']} of {quality['identifier_slice']['all']['queries']}, BM25 "
            f"for {codes['bm25']}.",
        ]
    )


def guide(quality: dict, cost: dict) -> str:
    codes = quality["identifier_slice"]["all"]
    found, total = codes["found_in_top_10"], codes["queries"]
    timing = cost["datasets"]["fiqa"]
    nfcorpus = quality["datasets"]["nfcorpus"]
    slower = min(m["hybrid_rerank"]["p50_ms"] / m["hybrid"]["p50_ms"] for m in cost["datasets"].values())
    rows = [
        [
            "You have no search yet",
            "BM25",
            f"No model and {timing['bm25']['p50_ms']:.1f} ms per question over {quality['datasets']['fiqa']['documents']:,} documents. It is also the "
            f"baseline that every later step has to beat. Its gap: {nfcorpus['methods']['bm25']['no_results']} of the {nfcorpus['questions']} NFCorpus "
            "questions share no word with any document and get nothing",
        ],
        [
            "Users and documents share a vocabulary (SciFact, NFCorpus)",
            "BM25 + embeddings, plain fusion",
            "Embeddings alone are not proven better than BM25 there, the fused list is. No labelled questions needed",
        ],
        [
            "Users ask in their own words (FiQA: forum questions)",
            "Embeddings, or fusion with a tuned weight",
            f"Embeddings gain {pair(quality, 'fiqa', 'bge', 'bm25')['diff']:.3f} over BM25, and plain fusion gives "
            f"{-pair(quality, 'fiqa', 'hybrid', 'bge')['diff']:.3f} of it away",
        ],
        [
            "People paste order numbers, form names, part codes",
            "Send bare codes to BM25 alone",
            f"Found in the top 10: BM25 {found['bm25']}/{total}, plain fusion {found['hybrid']}/{total}, tuned "
            f"fusion {found['hybrid_tuned']}/{total}, embeddings {found['bge']}/{total}",
        ],
        [
            "You consider a re-ranker",
            "Measure it on your own questions first",
            f"At least {slower:.0f} times the latency of fusion for no proven gain here. It helps when the first "
            "list is weak",
        ],
    ]
    return table(["Your case", "Start with", "Why (from the tables below)"], rows)


def tuning_note(quality: dict) -> str:
    data = quality["datasets"]
    weights = [data[n]["tuning"]["best_weight"] for n in DATASETS]
    same = [
        data[n]["methods"]["hybrid_tuned"]["recall_at_100"] == data[n]["methods"]["bge"]["recall_at_100"]
        for n in DATASETS
    ]
    codes = quality["identifier_slice"]["all"]
    # A document that only BM25 found scores at most (1 - w) / 61, the last embedding hit w / 160.
    limit = 160 / 221
    claim(min(weights) > limit, all(same))
    late = [data[n]["tuned_over_bge"] for n in DATASETS]
    listed = ", ".join(f"{c['diff']:+.3f} ({c['low']:+.3f} to {c['high']:+.3f})" for c in late)
    return (
        f"The best weights were {weights[0]}, {weights[1]} and {weights[2]} for the embeddings. That has a side "
        f"effect: above {limit:.2f}, a document that only BM25 found can never enter the first 100, whatever its "
        "rank. So the tuned fusion only re-orders the embedding list. Its recall@100 is that of the embeddings, and "
        f"it finds {codes['found_in_top_10']['hybrid_tuned']} of {codes['queries']} bare codes where plain fusion "
        f"finds {codes['found_in_top_10']['hybrid']}. Compared with the embeddings alone its nDCG@10 differs by "
        f"{listed}. That last comparison was added after the results were seen, so read it as a hint, not a test."
    )


def depth_table(quality: dict) -> str:
    data = quality["datasets"]
    rows = [
        [
            "Fused list, not re-ranked",
            *(f"{data[n]['methods']['hybrid']['ndcg_at_10']:.3f}" for n in DATASETS),
        ]
    ]
    for depth in data["scifact"]["rerank_depth"]:
        rows.append(
            [f"First {depth} re-ranked", *(f"{data[n]['rerank_depth'][depth]:.3f}" for n in DATASETS)]
        )
    return table(["nDCG@10", *DATASETS.values()], rows)


def reference_table(quality: dict) -> str:
    rows = []
    for method, values in quality["published"].items():
        for name in quality["datasets"]:
            m = quality["datasets"][name]["methods"][method]
            ndcg, recall = values[name]
            claim(abs(m["ndcg_at_10"] - ndcg) <= 0.02, abs(m["recall_at_100"] - recall) <= 0.02)
            rows.append(
                [
                    NAMES[method],
                    DATASETS[name],
                    f"{m['ndcg_at_10']:.3f}",
                    f"{ndcg:.3f}",
                    signed(m["ndcg_at_10"] - ndcg),
                    f"{m['recall_at_100']:.3f}",
                    f"{recall:.3f}",
                    signed(m["recall_at_100"] - recall),
                ]
            )
    for name, published in quality["published_rerank"].items():
        ours = quality["datasets"][name]["bm25_reranked_100"]
        claim(abs(ours - published) <= 0.02)
        rows.append(
            ["BM25, first 100 re-ranked", DATASETS[name], f"{ours:.3f}", f"{published:.3f}"]
            + [signed(ours - published), "", "", ""]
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
    gap = with_code["bm25_minus_bge"]
    claim(gap["high"] < 0)
    return (
        f"{table(head, rows)}\n\nThe weakness is limited to bare codes. In real questions that contain a rare code "
        f"or acronym, the words around it are enough: bge still leads BM25 there by {-gap['diff']:.3f} (95% interval "
        f"{-gap['high']:.3f} to {-gap['low']:.3f}). I had expected the opposite."
    )


def sources(quality: dict) -> str:
    licences = {
        "scifact": "[SciFact](https://github.com/allenai/scifact)|[The source itself says](https://github.com/allenai/scifact/blob/master/LICENSE.md): claims and evidence annotations CC BY 4.0, abstracts ODC-By 1.0. The BEIR paper lists CC BY-NC 2.0",
        "nfcorpus": "[NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/)|[Free for academic purposes](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/); other uses under the [terms of NutritionFacts.org](https://nutritionfacts.org/terms-of-service/)",
        "fiqa": "[FiQA-2018](https://sites.google.com/view/fiqa/)|[Available only for non-commercial use](https://sites.google.com/view/fiqa/)",
    }
    rows = []
    for name, entry in licences.items():
        link, licence = entry.split("|")
        data = quality["datasets"][name]
        rows.append(
            [
                link,
                f"{data['documents']:,}",
                str(data["questions"]),
                str(data["tuning"]["questions"]),
                licence,
            ]
        )
    return table(["Set", "Documents", "Test questions", "Tuning questions", "Licence"], rows)


def machine(cost: dict) -> str:
    loads = [m["load_average"] for methods in cost["datasets"].values() for m in methods.values()]
    fiqa = cost["datasets"]["fiqa"]
    claim(
        cost["machine"] == "Linux x86_64, 4 cores",
        max(loads) < 5,
        -1 < fiqa["hybrid"]["p50_ms"] - fiqa["bge"]["p50_ms"] < 0,
    )
    return (
        "**Where the numbers come from.** `measure.yml` made them on virtual machines of GitHub Actions "
        f"({cost['machine']}, no GPU): the [scores]({SCORES}) in one run, the [times and costs]({COSTS}) in another. "
        f"For the times, each method got one question at a time. ONNX Runtime and NumPy may use {cost['threads']} threads each, so the CPU "
        "time of a method can be about three times its latency. Compare the methods with each other: another machine "
        "gives other milliseconds. A millisecond more or less is noise: on FiQA the fused search looks faster than the "
        "embeddings that are a part of it. The price is the CPU time multiplied by "
        f"${cost['usd_per_cpu_hour']:.5f} per core-hour (AWS c7g.large, on demand). It assumes that a rented core is "
        "as fast as a core of that machine, and it leaves out idle hours, which cost more than the questions in a "
        "small service."
    )


BLOCKS = {
    "findings": lambda q, c: findings(q, c),
    "guide": lambda q, c: guide(q, c),
    "tuning": lambda q, c: tuning_note(q),
    "depth": lambda q, c: depth_table(q),
    "machine": lambda q, c: machine(c),
    "sources": lambda q, c: sources(q),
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
