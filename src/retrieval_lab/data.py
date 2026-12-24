"""The three benchmark sets, downloaded from the BEIR authors and checked against their published checksums."""

import csv
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.getenv("LAB_CACHE", ROOT / ".cache"))
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"

# name: (md5 from the BEIR README, split used for tuning). The test split is only ever used for reporting.
DATASETS = {
    "scifact": ("5f7d1de60b170fc8027bb7898e2efca1", "train"),
    "nfcorpus": ("a89dba18a62ef92f7d323ec890a0d38d", "dev"),
    "fiqa": ("17918ed23cd04fb15047f73e6c3bd9d9", "dev"),
}


@dataclass
class Dataset:
    name: str
    doc_ids: list[str]
    docs: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def archive(name: str) -> zipfile.ZipFile:
    path = CACHE / "datasets" / f"{name}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(name), timeout=120) as response:
            data = response.read()
        found = hashlib.md5(data).hexdigest()
        if found != DATASETS[name][0]:
            raise ValueError(f"{name}: checksum {found} does not match the published one")
        path.write_bytes(data)
    return zipfile.ZipFile(path)


def load(name: str, split: str = "test") -> Dataset:
    with archive(name) as files:
        corpus = [json.loads(line) for line in files.read(f"{name}/corpus.jsonl").splitlines()]
        texts = {
            row["_id"]: row["text"]
            for row in map(json.loads, files.read(f"{name}/queries.jsonl").splitlines())
        }
        qrels: dict[str, dict[str, int]] = {}
        table = io.StringIO(files.read(f"{name}/qrels/{split}.tsv").decode())
        for row in csv.DictReader(table, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return Dataset(
        name=name,
        doc_ids=[d["_id"] for d in corpus],
        docs=[f"{d['title']} {d['text']}".strip() for d in corpus],
        queries={qid: texts[qid] for qid in qrels},
        qrels=qrels,
    )
