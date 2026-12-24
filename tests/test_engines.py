import numpy as np

from retrieval_lab.engines import BM25, fuse, rerank, top

DOCS = ["Form 8606 reports contributions", "A note on index funds", "Funds and more funds"]


def test_bm25_finds_the_exact_code_and_returns_nothing_without_a_shared_word():
    engine = BM25(DOCS)
    assert engine.search("form 8606").tolist() == [0]
    assert engine.search("zebra").tolist() == []


def test_top_orders_by_score():
    assert top(np.array([0.1, 0.9, 0.5]), 2).tolist() == [1, 2]


def test_plain_fusion_rewards_agreement():
    assert fuse(np.array([1, 2, 3]), np.array([3, 1, 4])).tolist()[0] == 1


def test_fusion_weight_ends_are_the_single_lists():
    lexical, dense = np.array([1, 2, 3]), np.array([3, 2, 5])
    assert fuse(lexical, dense, weight=0).tolist()[:3] == [1, 2, 3]
    assert fuse(lexical, dense, weight=1).tolist()[:3] == [3, 2, 5]


def test_rerank_only_touches_the_head():
    candidates = np.array([7, 8, 9, 10])
    assert rerank(candidates, np.array([0.1, 0.9, 5.0]), depth=2).tolist() == [8, 7, 9, 10]
