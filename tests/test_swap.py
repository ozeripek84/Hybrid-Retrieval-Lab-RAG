import json

import numpy as np
import pytest

from retrieval_lab import swap
from retrieval_lab.data import Dataset

DATA = Dataset(
    "scifact",
    ["a", "b"],
    ["red apple", "blue sky"],
    {"1": "apple", "2": "sky"},
    {"1": {"a": 1}, "2": {"b": 1}},
)


class PerfectModel:
    def __init__(self, name, docs):
        self.vectors = np.array([[3.0, 0.0], [0.0, 2.0]])

    def search(self, query):
        return np.array([0, 1] if query == "apple" else [1, 0])


def test_another_model_is_scored_against_the_measured_one(monkeypatch, tmp_path, capsys):
    rows = [{"dataset": "scifact", "id": q, "bge": 0.5, "hybrid": 0.5} for q in ("1", "2")]
    (tmp_path / "per_query.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(swap, "RESULTS", tmp_path)
    monkeypatch.setattr(swap, "EMBEDDERS", {})
    monkeypatch.setattr(swap, "load", lambda name: DATA)
    monkeypatch.setattr(swap, "Dense", PerfectModel)
    swap.main("BAAI/bge-base-en-v1.5", "", ["scifact"])
    alone, fused = capsys.readouterr().out.splitlines()
    assert "nDCG@10 1.0000" in alone and "against bge (0.5000) +0.5000" in alone
    assert "+ bm25" in fused and "against hybrid" in fused


def test_unknown_model_gets_the_list(capsys):
    with pytest.raises(SystemExit, match="BAAI/bge-base-en-v1.5"):
        swap.main("no-such-model", "", ["scifact"])
