# Hybrid-Retrieval-Lab-RAG

*Work in progress: the measurement is running, the tables below are still empty.*

A search pipeline can grow in steps: keyword search, embeddings, both fused, a re-ranker on top. This project
measures what each step gains on three public benchmarks and what it costs in latency, memory and money, and it
calls a difference a win only if it is larger than the noise.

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
<!-- /findings -->

nDCG@10 scores the first ten results of a question between 0 and 1. It is higher the more of the relevant documents
are there and the closer they are to the top.

<!-- quality -->
<!-- /quality -->

![Difference in nDCG@10 for each pair of methods, with 95% intervals](docs/differences.svg)

*Blue: the 95% interval excludes zero and the paired test holds after correction for all 18 comparisons. Grey: could
be noise.*

### Which one to use

<!-- guide -->
<!-- /guide -->

### What it costs

![nDCG@10 against median latency for each method](docs/gain-vs-latency.svg)

<!-- cost -->
<!-- /cost -->

<!-- machine -->
<!-- /machine -->

### Exact names and codes

60 bare identifiers from the three collections, typed the way someone pastes them into a search box. A document counts
as right if it contains the identifier, so this test favours BM25 by design. It measures how much the others lose.

<!-- identifiers -->
<!-- /identifiers -->

<!-- named -->
<!-- /named -->

### Fusion weight

![nDCG@10 on the tuning questions for each fusion weight](docs/fusion-weight.svg)

<!-- tuning -->
<!-- /tuning -->

### Re-ranking depth

<!-- depth -->
<!-- /depth -->

### Other metrics

<!-- other -->
<!-- /other -->

### Checks

**Against published scores.** A gap above 0.02 would mean a mistake in the set-up.

<!-- reference -->
<!-- /reference -->

*Published by [Pyserini](https://github.com/castorini/pyserini/blob/master/docs/2cr/beir.html) (BM25),
[MTEB](https://github.com/embeddings-benchmark/results) (MiniLM), the
[model card](https://huggingface.co/BAAI/bge-small-en-v1.5) (bge) and the [BEIR paper](https://arxiv.org/abs/2104.08663)
(re-ranking, a six-layer MiniLM trained on MS MARCO). The published models are full precision, the ones here are
quantised to 8 bits.*

**Negative control.** A random order must score near zero, and so must every method when each question is judged with
the answers of another question.

<!-- controls -->
<!-- /controls -->

## Run it

You need [uv](https://docs.astral.sh/uv/). No key, no GPU, no cost. The datasets and models are about 100 MB.

```bash
uv sync
uv run lab smoke     # under a minute: BM25 against the published scores
uv run lab all       # every number, table and chart in this file, several hours on a laptop
```

An interrupted run continues where it stopped. `uv run lab check` fails if a number in this file does not match
`evals/results`.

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

**The repository holds no dataset text.** Two of the three sets state no licence. The code downloads them from the
BEIR authors and verifies the published checksums.

## What did not work

- **The re-ranker.** I expected it to win everywhere, as the usual advice says. It is the most expensive step and
  gained nothing that can be told from noise. Because that was a surprise, the published re-ranking set-up was run too
  (see Checks).
- **Tuning the fusion weight as a free improvement.** It pays where BM25 is weak, but it also gives up what BM25 is
  good at: bare codes.
- **Reproducing a vector bit by bit.** With these 8-bit models the same text gets a slightly different vector
  depending on which texts share its batch. The number of threads makes no difference. The code therefore fixes the
  order of the batches.

## Limits

- Two small embedding models and one small re-ranker, all quantised to 8 bits. Larger models may rank differently.
- The three sets are English, and their judgements are incomplete: a good document that nobody judged counts as wrong.
- The re-ranker was trained on web searches (MS MARCO). One trained on scientific or financial text could do better.
- The tuned fusion was added to the identifier test, and the published re-ranking set-up to the checks, after the
  first results were seen.
- Not measured: large embedding models, GPUs, many users at once, approximate indexes, other languages.

## Sources and licences

<!-- sources -->
<!-- /sources -->

The sets come from the [BEIR benchmark](https://github.com/beir-cellar/beir) in full, not sampled. Models, all as 8-bit
ONNX files: [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) (Apache 2.0),
[bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) (original model: MIT) and
[ms-marco-MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2) (original model: Apache 2.0). The code
is under the [MIT licence](LICENSE).

This is an independent portfolio project. It contains no system or data of any employer.
