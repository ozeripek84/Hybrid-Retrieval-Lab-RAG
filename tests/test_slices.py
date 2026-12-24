from retrieval_lab.data import Dataset
from retrieval_lab.quality import mismatched
from retrieval_lab.slices import identifiers, is_code, named


def make(docs, queries=None):
    ids = [f"d{i}" for i in range(len(docs))]
    queries = queries or {}
    return Dataset("toy", ids, docs, queries, {q: {ids[0]: 1} for q in queries})


def test_codes_are_told_apart_from_words_and_quantities():
    assert all(map(is_code, ["CX3CR1", "RRSP", "vCJD", "B12"]))
    assert not any(map(is_code, ["Insulin", "300k", "1980", "a"]))


def test_named_needs_a_code_that_is_present_but_rare():
    docs = ["CHEK2 mutations", *["DNA repair"] * 999]
    questions = {"rare": "Is CHEK2 linked to risk?", "common": "What is DNA?", "absent": "What is ADAR1?"}
    assert named(make(docs, questions)) == {"rare": ["CHEK2"]}


def test_identifiers_know_every_document_that_holds_them():
    data = make(["Send Form 8606 soon", "Form 8606 again", "Trial NCT01234567", *["Form 1040"] * 4])
    rows = {r["query"]: r["relevant"] for r in identifiers([data])}
    assert rows == {"Form 8606": ["d0", "d1"], "NCT01234567": ["d2"]}


def test_mismatched_judgements_never_stay_with_their_question():
    data = make(["a"], {})
    data.qrels = {str(i): {f"doc{i}": 1} for i in range(20)}
    swapped = mismatched(data)
    assert all(swapped.qrels[q] != data.qrels[q] for q in data.qrels)
    assert sorted(map(str, swapped.qrels.values())) == sorted(map(str, data.qrels.values()))
