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

<!-- quality -->
<!-- /quality -->

![Difference in nDCG@10 for each pair of methods, with 95% intervals](docs/differences.svg)

![nDCG@10 against median latency for each method](docs/gain-vs-latency.svg)

### Cost

<!-- cost -->
<!-- /cost -->

### Other metrics

<!-- other -->
<!-- /other -->

### Exact names and codes

<!-- identifiers -->
<!-- /identifiers -->

<!-- named -->
<!-- /named -->

### Fusion weight

![nDCG@10 on the tuning questions for each fusion weight](docs/fusion-weight.svg)

### Checks

<!-- reference -->
<!-- /reference -->

<!-- controls -->
<!-- /controls -->
