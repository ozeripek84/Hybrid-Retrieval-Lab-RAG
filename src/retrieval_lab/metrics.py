"""Per-query scores, and the statistics that decide whether a difference is more than noise."""

import numpy as np


def ndcg(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    """As trec_eval computes it: the gain is the relevance grade itself."""
    gains = [relevant.get(doc, 0) for doc in ranked[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    discount = 1 / np.log2(np.arange(2, k + 2))
    return float(np.dot(gains, discount[: len(gains)]) / np.dot(ideal, discount[: len(ideal)]))


def recall(ranked: list[str], relevant: dict[str, int], k: int = 100) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    return next((1 / rank for rank, doc in enumerate(ranked[:k], 1) if doc in relevant), 0.0)


def compare(a: np.ndarray, b: np.ndarray, rounds: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Mean of `a - b` over the same queries: 95% bootstrap interval and a paired randomisation test."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(a) - np.asarray(b)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(rounds)])
    # Under the null hypothesis the two methods are interchangeable, so each difference may flip its sign.
    flipped = np.array([abs((diff * rng.choice((-1, 1), n)).mean()) for _ in range(rounds)])
    low, high = np.percentile(means, [2.5, 97.5])
    extreme = int((flipped >= abs(diff.mean()) - 1e-12).sum())
    return {
        "diff": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "p": (extreme + 1) / (rounds + 1),
    }


def interval(values: np.ndarray, rounds: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of a mean."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(rounds)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def holm(p_values: list[float]) -> list[float]:
    """Adjusted p-values: testing many pairs makes one lucky result likely, this corrects for it."""
    order = np.argsort(p_values)
    adjusted, running = [0.0] * len(p_values), 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - position) * p_values[index]))
        adjusted[index] = running
    return adjusted
