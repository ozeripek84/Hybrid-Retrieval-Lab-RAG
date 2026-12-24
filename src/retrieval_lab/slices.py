"""Two slices about exact names. The rules were fixed before any method was scored on them.

`named`: real test questions with a rare code or acronym in them (`CX3CR1`, `RRSP`), and the human judgements.
`identifiers`: the bare identifier as the query, as someone pastes it into a search box. A document counts as
relevant if it contains that exact string, so by construction a perfect lexical search finds them all.
"""

import random
import re
from collections import Counter

from .data import Dataset

WORD = re.compile(r"[A-Za-z0-9]+(?:[-./][A-Za-z0-9]+)*")
RARE = 0.002  # share of documents
IDENTIFIERS = {
    "trial number": r"\b(?:NCT\d{8}|ISRCTN\d{8})\b",
    "tax form": r"\bForm \d{3,4}(?:-[A-Z]+)?\b",
    "product or patent code": r"\b[A-Z]+\d[A-Z0-9]{3,}\b",
}
PER_KIND = 20


def is_code(word: str) -> bool:
    """Starts with a letter, and holds a digit or two capitals. Leaves out quantities such as `300k`."""
    return word[0].isalpha() and (any(c.isdigit() for c in word) or sum(c.isupper() for c in word) >= 2)


def named(data: Dataset) -> dict[str, list[str]]:
    """Question id -> the rare codes in it."""
    found_in = Counter()
    for doc in data.docs:
        found_in.update({w.lower() for w in WORD.findall(doc)})
    limit = RARE * len(data.docs)
    chosen = {}
    for qid, text in data.queries.items():
        codes = [w for w in WORD.findall(text) if is_code(w) and 1 <= found_in[w.lower()] <= limit]
        if codes:
            chosen[qid] = codes
    return chosen


def identifiers(datasets: list[Dataset], seed: int = 0) -> list[dict]:
    """A seeded sample of identifiers that occur in one to three documents of one collection."""
    pool: dict[str, list[dict]] = {kind: [] for kind in IDENTIFIERS}
    for data in datasets:
        for kind, pattern in IDENTIFIERS.items():
            holders: dict[str, list[str]] = {}
            for doc_id, doc in zip(data.doc_ids, data.docs, strict=True):
                for match in set(re.findall(pattern, doc)):
                    holders.setdefault(match, []).append(doc_id)
            pool[kind] += [
                {"kind": kind, "dataset": data.name, "query": query, "relevant": docs}
                for query, docs in sorted(holders.items())
                if len(docs) <= 3
                and not (kind != "trial number" and re.match(IDENTIFIERS["trial number"], query))
            ]
    rng = random.Random(seed)
    return [row for rows in pool.values() for row in rng.sample(rows, min(PER_KIND, len(rows)))]
