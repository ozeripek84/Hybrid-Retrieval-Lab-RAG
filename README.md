# Hybrid-Retrieval-Lab-RAG

A search pipeline can grow in steps: keyword search, embeddings, both fused, a re-ranker on top. This project
measures what each step gains on three public benchmarks and what it costs in latency, memory and money, and it
calls a difference a win only if it is larger than the noise.

## Purpose

Before a language model can answer from documents, a search has to find the right ones. This project is for whoever has to
decide which steps such a search needs: it adds them one at a time, on the same questions, and says where the extra time
and memory stop paying off.

**Step by step:** [walkthrough.ipynb](walkthrough.ipynb) is a lesson. It builds the word search, the embeddings, the fusion
and the re-ranker in the open, works the scores out by hand, and tests which differences are more than luck. GitHub shows
it with all its outputs; `uv run --group notebook jupyter lab walkthrough.ipynb` opens it on your machine.

```mermaid
flowchart LR
  Q[Question] --> B[BM25]
  Q --> E[Embeddings<br/>MiniLM or bge]
  B --> F[Reciprocal rank fusion<br/>plain or tuned weight]
  E --> F
  F --> R[Cross-encoder<br/>re-ranks the top 50]
  B & E & F & R --> S[Score per question<br/>nDCG, recall, MRR]
  J[Human judgements] --> S
  S --> T[Bootstrap interval,<br/>paired test, Holm]
  B & E & F & R --> C[Latency, memory,<br/>CPU time]
```

## Results

<!-- findings -->
- **Adding embeddings to BM25 is the step that pays.** The fused list beats BM25 on all three sets: +0.046 on SciFact, +0.044 on NFCorpus, +0.122 on FiQA. Embeddings alone do so beyond noise only on FiQA.
- **Plain fusion can also hurt.** On FiQA BM25 is far weaker than the embeddings (0.238 against 0.394), and mixing it in at equal weight costs 0.033 compared with the embeddings alone. A weight tuned on other questions wins 0.045 back. On the other two sets tuning changed nothing beyond noise.
- **The re-ranker did not earn its time.** On FiQA it takes 860 ms per question, fusion takes 6 ms, and there is no proven gain on any set (-0.034 on SciFact, -0.008 on NFCorpus, +0.009 on FiQA). It does work: on top of BM25 alone it lifts FiQA from 0.238 to 0.351, in line with the published result (see Checks). It repairs a weak list, and the fused list is not weak.
- **The embedding model matters.** bge beats MiniLM on all three sets: +0.060 on SciFact, +0.028 on NFCorpus, +0.037 on FiQA. It is 11 MB larger.
- **Embeddings do not find codes.** Given a bare identifier such as `NCT00990587`, bge has a right document in its top 10 for 3 of 60, BM25 for 59.
<!-- /findings -->

nDCG@10 scores the first ten results of a question between 0 and 1. It is higher the more of the relevant documents
are there and the closer they are to the top.

<!-- quality -->
| nDCG@10 (95% interval) | SciFact | NFCorpus | FiQA |
|---|---|---|---|
| Random order (control) | 0.001 (0.000-0.002) | 0.011 (0.006-0.016) | 0.000 (0.000-0.000) |
| BM25 | 0.676 (0.631-0.720) | 0.318 (0.284-0.353) | 0.238 (0.215-0.263) |
| Embeddings, all-MiniLM-L6-v2 | 0.649 (0.603-0.694) | 0.315 (0.281-0.349) | 0.357 (0.330-0.384) |
| Embeddings, bge-small-en-v1.5 | 0.709 (0.665-0.752) | 0.343 (0.308-0.378) | 0.394 (0.366-0.423) |
| BM25 + bge, fused | 0.723 (0.680-0.764) | 0.362 (0.326-0.398) | 0.361 (0.335-0.388) |
| BM25 + bge, tuned weight | 0.725 (0.681-0.766) | 0.359 (0.324-0.395) | 0.406 (0.378-0.435) |
| BM25 + bge, fused, re-ranked | 0.689 (0.644-0.732) | 0.353 (0.319-0.389) | 0.370 (0.343-0.398) |
<!-- /quality -->

![Difference in nDCG@10 for each pair of methods, with 95% intervals](docs/differences.svg)

*Blue: the 95% interval excludes zero and the paired test holds after correction for all 18 comparisons. Grey: could
be noise.*

### Which one to use

<!-- guide -->
| Your case | Start with | Why (from the tables below) |
|---|---|---|
| You have no search yet | BM25 | No model and 0.3 ms per question over 57,638 documents. It is also the baseline that every later step has to beat. Its gap: 15 of the 323 NFCorpus questions share no word with any document and get nothing |
| Users and documents share a vocabulary (SciFact, NFCorpus) | BM25 + embeddings, plain fusion | Embeddings alone are not proven better than BM25 there, the fused list is. No labelled questions needed |
| Users ask in their own words (FiQA: forum questions) | Embeddings, or fusion with a tuned weight | Embeddings gain 0.156 over BM25, and plain fusion gives 0.033 of it away |
| People paste order numbers, form names, part codes | Send bare codes to BM25 alone | Found in the top 10: BM25 59/60, plain fusion 47/60, tuned fusion 7/60, embeddings 3/60 |
| You consider a re-ranker | Measure it on your own questions first | At least 136 times the latency of fusion for no proven gain here. It helps when the first list is weak |
<!-- /guide -->

### What it costs

![nDCG@10 against median latency for each method](docs/gain-vs-latency.svg)

<!-- cost -->
| Dataset | Method | p50 ms | p95 ms | Index MB | Model MB | Peak process MB | 1,000 questions |
|---|---|---|---|---|---|---|---|
| SciFact | BM25 | 0.1 | 0.2 | 4.2 | 0 | 140 | $0.00000 |
| SciFact | Embeddings, all-MiniLM-L6-v2 | 2.1 | 2.9 | 8.0 | 23 | 299 | $0.00006 |
| SciFact | Embeddings, bge-small-en-v1.5 | 3.6 | 4.9 | 8.0 | 34 | 421 | $0.00011 |
| SciFact | BM25 + bge, fused | 4.0 | 5.4 | 12.2 | 34 | 198 | $0.00013 |
| SciFact | BM25 + bge, fused, re-ranked | 1094.1 | 1410.5 | 12.2 | 57 | 397 | $0.02855 |
| NFCorpus | BM25 | 0.1 | 0.2 | 3.2 | 0 | 132 | $0.00000 |
| NFCorpus | Embeddings, all-MiniLM-L6-v2 | 1.3 | 1.7 | 5.6 | 23 | 273 | $0.00004 |
| NFCorpus | Embeddings, bge-small-en-v1.5 | 2.5 | 3.1 | 5.6 | 34 | 373 | $0.00008 |
| NFCorpus | BM25 + bge, fused | 2.8 | 3.4 | 8.8 | 34 | 186 | $0.00009 |
| NFCorpus | BM25 + bge, fused, re-ranked | 1129.0 | 1321.7 | 8.8 | 57 | 368 | $0.02863 |
| FiQA | BM25 | 0.3 | 2.3 | 29.5 | 0 | 361 | $0.00001 |
| FiQA | Embeddings, all-MiniLM-L6-v2 | 3.3 | 3.8 | 88.5 | 23 | 460 | $0.00010 |
| FiQA | Embeddings, bge-small-en-v1.5 | 7.2 | 8.4 | 88.5 | 34 | 564 | $0.00022 |
| FiQA | BM25 + bge, fused | 6.3 | 8.4 | 118.0 | 34 | 584 | $0.00020 |
| FiQA | BM25 + bge, fused, re-ranked | 860.4 | 1026.5 | 118.0 | 57 | 585 | $0.02311 |
<!-- /cost -->

<!-- machine -->
**Where the numbers come from.** `measure.yml` made them on virtual machines of GitHub Actions (Linux x86_64, 4 cores, no GPU): the [scores](https://github.com/ozeripek84/Hybrid-Retrieval-Lab-RAG/actions/runs/51676880650) in one run, the [times and costs](https://github.com/ozeripek84/Hybrid-Retrieval-Lab-RAG/actions/runs/51687502869) in another. For the times, each method got one question at a time. ONNX Runtime and NumPy may use 2 threads each, so the CPU time of a method can be about three times its latency. Compare the methods with each other: another machine gives other milliseconds. A millisecond more or less is noise: on FiQA the fused search looks faster than the embeddings that are a part of it. The price is the CPU time multiplied by $0.03625 per core-hour (AWS c7g.large, on demand). It assumes that a rented core is as fast as a core of that machine, and it leaves out idle hours, which cost more than the questions in a small service.
<!-- /machine -->

### Exact names and codes

60 bare identifiers from the three collections, typed the way someone pastes them into a search box. A document counts
as right if it contains the identifier, so this test favours BM25 by design. It measures how much the others lose.

<!-- identifiers -->
| Found in the top 10 | Trial number | Tax form | Product or patent code | All | All, at rank 1 |
|---|---|---|---|---|---|
| BM25 | 20/20 | 19/20 | 20/20 | 59/60 | 53/60 |
| Embeddings, all-MiniLM-L6-v2 | 0/20 | 4/20 | 0/20 | 4/60 | 1/60 |
| Embeddings, bge-small-en-v1.5 | 0/20 | 3/20 | 0/20 | 3/60 | 3/60 |
| BM25 + bge, fused | 20/20 | 7/20 | 20/20 | 47/60 | 43/60 |
| BM25 + bge, tuned weight | 3/20 | 3/20 | 1/20 | 7/60 | 3/60 |
| BM25 + bge, fused, re-ranked | 13/20 | 14/20 | 17/20 | 44/60 | 35/60 |
<!-- /identifiers -->

<!-- named -->
| nDCG@10, three datasets together | Rare code in the question (180) | All other questions (1091) |
|---|---|---|
| BM25 | 0.584 | 0.325 |
| Embeddings, all-MiniLM-L6-v2 | 0.595 | 0.385 |
| Embeddings, bge-small-en-v1.5 | 0.644 | 0.424 |
| BM25 + bge, fused | 0.647 | 0.413 |
| BM25 + bge, tuned weight | 0.663 | 0.437 |
| BM25 + bge, fused, re-ranked | 0.632 | 0.410 |

The weakness is limited to bare codes. In real questions that contain a rare code or acronym, the words around it are enough: bge still leads BM25 there by 0.059 (95% interval 0.015 to 0.104). I had expected the opposite.
<!-- /named -->

### Fusion weight

![nDCG@10 on the tuning questions for each fusion weight](docs/fusion-weight.svg)

<!-- tuning -->
The best weights were 0.8, 0.8 and 0.9 for the embeddings. That has a side effect: above 0.72, a document that only BM25 found can never enter the first 100, whatever its rank. So the tuned fusion only re-orders the embedding list. Its recall@100 is that of the embeddings, and it finds 7 of 60 bare codes where plain fusion finds 47. Compared with the embeddings alone its nDCG@10 differs by +0.016 (+0.001 to +0.031), +0.016 (+0.006 to +0.027), +0.012 (+0.004 to +0.020). That last comparison was added after the results were seen, so read it as a hint, not a test.
<!-- /tuning -->

### Re-ranking depth

<!-- depth -->
| nDCG@10 | SciFact | NFCorpus | FiQA |
|---|---|---|---|
| Fused list, not re-ranked | 0.723 | 0.362 | 0.361 |
| First 10 re-ranked | 0.705 | 0.362 | 0.368 |
| First 20 re-ranked | 0.690 | 0.358 | 0.374 |
| First 50 re-ranked | 0.689 | 0.353 | 0.370 |
<!-- /depth -->

### Other metrics

<!-- other -->
| Method | Recall@100 SciFact | Recall@100 NFCorpus | Recall@100 FiQA | MRR@10 SciFact | MRR@10 NFCorpus | MRR@10 FiQA | Questions without any result |
|---|---|---|---|---|---|---|---|
| Random order (control) | 0.017 | 0.030 | 0.003 | 0.002 | 0.028 | 0.000 | 0 / 0 / 0 |
| BM25 | 0.913 | 0.246 | 0.538 | 0.641 | 0.522 | 0.299 | 0 / 15 / 0 |
| Embeddings, all-MiniLM-L6-v2 | 0.923 | 0.309 | 0.709 | 0.610 | 0.508 | 0.431 | 0 / 0 / 0 |
| Embeddings, bge-small-en-v1.5 | 0.940 | 0.311 | 0.691 | 0.675 | 0.530 | 0.479 | 0 / 0 / 0 |
| BM25 + bge, fused | 0.967 | 0.317 | 0.682 | 0.686 | 0.574 | 0.432 | 0 / 0 / 0 |
| BM25 + bge, tuned weight | 0.940 | 0.311 | 0.691 | 0.692 | 0.560 | 0.488 | 0 / 0 / 0 |
| BM25 + bge, fused, re-ranked | 0.967 | 0.317 | 0.682 | 0.656 | 0.577 | 0.441 | 0 / 0 / 0 |
<!-- /other -->

### Checks

**Against published scores.** A gap above 0.02 would mean a mistake in the set-up.

<!-- reference -->
| Method | Dataset | nDCG@10 | published | gap | Recall@100 | published | gap |
|---|---|---|---|---|---|---|---|
| BM25 | SciFact | 0.676 | 0.679 | -0.003 | 0.913 | 0.925 | -0.012 |
| BM25 | NFCorpus | 0.318 | 0.322 | -0.004 | 0.246 | 0.246 | +0.000 |
| BM25 | FiQA | 0.238 | 0.236 | +0.003 | 0.538 | 0.539 | -0.001 |
| Embeddings, all-MiniLM-L6-v2 | SciFact | 0.649 | 0.645 | +0.004 | 0.923 | 0.925 | -0.002 |
| Embeddings, all-MiniLM-L6-v2 | NFCorpus | 0.315 | 0.316 | -0.001 | 0.309 | 0.312 | -0.003 |
| Embeddings, all-MiniLM-L6-v2 | FiQA | 0.357 | 0.369 | -0.012 | 0.709 | 0.706 | +0.003 |
| Embeddings, bge-small-en-v1.5 | SciFact | 0.709 | 0.713 | -0.004 | 0.940 | 0.942 | -0.002 |
| Embeddings, bge-small-en-v1.5 | NFCorpus | 0.343 | 0.343 | +0.000 | 0.311 | 0.311 | +0.000 |
| Embeddings, bge-small-en-v1.5 | FiQA | 0.394 | 0.403 | -0.009 | 0.691 | 0.696 | -0.005 |
| BM25, first 100 re-ranked | SciFact | 0.683 | 0.688 | -0.005 |  |  |  |
| BM25, first 100 re-ranked | NFCorpus | 0.352 | 0.350 | +0.002 |  |  |  |
| BM25, first 100 re-ranked | FiQA | 0.351 | 0.347 | +0.004 |  |  |  |
<!-- /reference -->

*Published by [Pyserini](https://github.com/castorini/pyserini/blob/master/docs/2cr/beir.html) (BM25),
[MTEB](https://github.com/embeddings-benchmark/results) (MiniLM), the
[model card](https://huggingface.co/BAAI/bge-small-en-v1.5) (bge) and the [BEIR paper](https://arxiv.org/abs/2104.08663)
(re-ranking, a six-layer MiniLM trained on MS MARCO). The published models are full precision, the ones here are
quantised to 8 bits.*

**Negative control.** A random order must score near zero, and so must every method when each question is judged with
the answers of another question.

<!-- controls -->
| nDCG@10, right → swapped judgements | SciFact | NFCorpus | FiQA |
|---|---|---|---|
| Random order (control) | 0.001 → 0.000 | 0.011 → 0.010 | 0.000 → 0.000 |
| BM25 | 0.676 → 0.000 | 0.318 → 0.009 | 0.238 → 0.000 |
| Embeddings, bge-small-en-v1.5 | 0.709 → 0.000 | 0.343 → 0.014 | 0.394 → 0.000 |
| BM25 + bge, fused, re-ranked | 0.689 → 0.000 | 0.353 → 0.014 | 0.370 → 0.000 |
<!-- /controls -->

## Run it

You need [uv](https://docs.astral.sh/uv/). No key, no GPU, no cost. The datasets and models are about 100 MB.

```bash
uv sync
uv run lab smoke     # under a minute: BM25 against the published scores
uv run lab all       # every number, table and chart in this file, takes hours on a laptop
```

An interrupted run continues where it stopped. `uv run lab check` fails if a number in this file does not match
`evals/results`. The workflow `measure.yml` runs the same commands on GitHub's machines, which is how the numbers
here were made.

## Bring your own model

No language model is needed. To score another embedding model from
[fastembed's list](https://qdrant.github.io/fastembed/examples/Supported_Models/) on the same questions, alone and
fused with BM25, against the ones above:

```bash
uv run lab try snowflake/snowflake-arctic-embed-xs --prefix "Represent this sentence for searching relevant passages: "
```

`--prefix` is the text that the model card asks for before a question. `--on scifact nfcorpus fiqa` runs all three
sets, the default is SciFact.

## Design decisions

**The comparisons were fixed first.** Six pairs of methods on three sets were written into the code before any test
question was scored, and the p-values are corrected for all 18 (Holm). Trying many pairs and reporting the best one
would find a "winner" in noise.

**Tuning never sees the test questions.** The fusion weight is chosen on each set's own training or development
questions.

**Rank fusion, not score fusion.** BM25 scores and cosine similarities have different scales. Reciprocal rank fusion
uses only the positions, so there is nothing to calibrate.

**No vector database.** The largest set is one NumPy matrix, and one matrix product searches it exactly. An
approximate index would add its own error to the comparison.

**Each method is timed in its own process,** so the memory of one does not count for another.

**The repository holds none of the documents or questions.** The result files keep only their ids and single codes such as
`NCT00990587`. The code downloads the sets from the BEIR authors and verifies the published checksums. Together the three
are not for commercial use, and whoever runs the code again follows the terms of each source
(see [Sources and licences](#sources-and-licences)).

## What did not work

- **The re-ranker.** I expected it to win everywhere, as the usual advice says. It is the most expensive step and
  gained nothing that can be told from noise. Because that was a surprise, the published re-ranking set-up was run too
  (see Checks).
- **Tuning the fusion weight as a free improvement.** It pays where BM25 is weak, but it also gives up what BM25 is
  good at: bare codes.
- **Reproducing a vector bit by bit.** With these 8-bit models the same text gets a slightly different vector
  depending on which texts share its batch. The number of threads makes no difference. The code therefore fixes the
  order of the batches. Another type of processor still moves the scores in the third decimal.

## Limits

- Two small embedding models and one small re-ranker, all quantised to 8 bits. Larger models may rank differently.
- The three sets are English, and their judgements are incomplete: a good document that nobody judged counts as wrong.
- The re-ranker was trained on web searches (MS MARCO). One trained on scientific or financial text could do better.
- The tuned fusion was added to the identifier test, and the published re-ranking set-up to the checks, after the
  first results were seen.
- Not measured: large embedding models, GPUs, many users at once, approximate indexes, other languages.

## Sources and licences

<!-- sources -->
| Set | Documents | Test questions | Tuning questions | Licence |
|---|---|---|---|---|
| [SciFact](https://github.com/allenai/scifact) | 5,183 | 300 | 809 | [The source itself says](https://github.com/allenai/scifact/blob/master/LICENSE.md): claims and evidence annotations CC BY 4.0, abstracts ODC-By 1.0. The BEIR paper lists CC BY-NC 2.0 |
| [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) | 3,633 | 323 | 324 | [Free for academic purposes](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/); other uses under the [terms of NutritionFacts.org](https://nutritionfacts.org/terms-of-service/) |
| [FiQA-2018](https://sites.google.com/view/fiqa/) | 57,638 | 648 | 500 | [Available only for non-commercial use](https://sites.google.com/view/fiqa/) |
<!-- /sources -->

The sets come from the [BEIR benchmark](https://github.com/beir-cellar/beir) in full, not sampled. Models, all as 8-bit
ONNX files: [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) (Apache 2.0),
[bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) (original model: MIT) and
[ms-marco-MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2) (original model: Apache 2.0). The code
is under the [MIT licence](LICENSE).

This is an independent portfolio project. It contains no system or data of any employer.
