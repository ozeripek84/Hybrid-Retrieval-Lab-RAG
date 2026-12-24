import numpy as np
import pytest

from retrieval_lab.metrics import compare, holm, ndcg, recall, reciprocal_rank


def test_ndcg_by_hand():
    # Grades 2 and 1 at ranks 2 and 3. Ideal order: grade 2 first, grade 1 second.
    got = 2 / np.log2(3) + 1 / np.log2(4)
    ideal = 2 / np.log2(2) + 1 / np.log2(3)
    assert ndcg(["x", "a", "b"], {"a": 2, "b": 1}) == pytest.approx(got / ideal)


def test_perfect_and_empty_rankings():
    relevant = {"a": 1, "b": 1}
    assert ndcg(["a", "b", "x"], relevant) == pytest.approx(1)
    assert ndcg([], relevant) == recall([], relevant) == reciprocal_rank([], relevant) == 0


def test_recall_and_reciprocal_rank_stop_at_k():
    ranked = ["x", "a", "y", "b"]
    assert recall(ranked, {"a": 1, "b": 1}, k=2) == 0.5
    assert reciprocal_rank(ranked, {"b": 1}, k=3) == 0
    assert reciprocal_rank(ranked, {"b": 1}) == 0.25


def test_compare_sees_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(1)
    base = rng.random(200)
    better = compare(base + 0.1 + rng.normal(0, 0.05, 200), base)
    noise = compare(base + rng.normal(0, 0.2, 200), base)
    assert better["low"] > 0 and better["p"] < 0.001
    assert noise["low"] < 0 < noise["high"] and noise["p"] > 0.05


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
