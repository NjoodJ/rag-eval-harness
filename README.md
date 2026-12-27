<p align="center"><img src="assets/banner.png" width="100%"></p>

# RAG Evaluation Harness 📏

**Measure a RAG pipeline in two parts, retrieval and generation, so a bad score tells you which part to fix.**

![python](https://img.shields.io/badge/python-3.10%2B-6a3fb5) ![tests](https://img.shields.io/badge/tests-12%20passing-9a7fd6) ![retrievers](https://img.shields.io/badge/retrievers-BM25%20·%20TF--IDF%20·%20dense%20·%20hybrid-cdbfee)

---

## Overview

If a RAG answer is wrong, one of two things happened:

1. The right passage was never retrieved, which is a **retrieval** failure. The fix is chunking, embeddings, or hybrid search.
2. The right passage was retrieved and the model ignored or misused it, which is a **generation** failure. The fix is the prompt, grounding rules, or the abstention threshold.

A single end-to-end score mixes the two together. This harness scores them separately and compares configurations side by side: **2 chunking strategies × 4 retrievers**.

```mermaid
flowchart LR
    S[(SQuAD v1.1<br/>500 paragraphs · 200 questions<br/>+ 20 unanswerable)] --> C{chunking}
    C --> CF[fixed 400 chars]
    C --> CS[sentence-aware<br/>400 chars · 1-sentence overlap]
    CF & CS --> R{retriever}
    R --> B[BM25]
    R --> T[TF-IDF 1–2 grams]
    R --> D[dense<br/>MiniLM-L6]
    R --> H[hybrid<br/>BM25 + dense · RRF]
    B & T & D & H --> RM[retrieval metrics<br/>recall@k · precision@k · MRR]
    B & T & D & H --> G[LLM answer<br/>context only · or 'I don't know']
    G --> GM[generation metrics<br/>EM · F1 · groundedness · abstention]

    style C fill:#6a3fb5,color:#fff
    style R fill:#6a3fb5,color:#fff
```

---

## What it measures

### Retrieval

| Metric | Question it answers |
|--------|---------------------|
| `recall@k` | Did a chunk from the correct paragraph make the top k? |
| `precision@k` | How much of the top k came from the correct paragraph? |
| `MRR` | How high did the first correct chunk rank? |

Scored at the **document** level: several chunks of the gold paragraph are all relevant, and penalizing that would measure chunk size, not retrieval.

### Generation

| Metric | Question it answers |
|--------|---------------------|
| `exact_match` · `answer_f1` | Is the answer right? (SQuAD normalization) |
| `groundedness` | What share of the answer's content words appear in the retrieved context? |
| `abstention_rate (unanswerable)` | On questions the corpus cannot answer, how often does it say "I don't know"? |
| `false_abstention (answerable)` | On questions it *can* answer, how often does it refuse anyway? |

Abstention is scored in both directions. A system that never refuses looks fine on F1 and fails users on trust; a system that refuses too often hides a retrieval problem behind caution.

---

## Dataset

[SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) used as a RAG benchmark:

- each **context paragraph** → a document (deduplicated)
- each **question** → a query, with its paragraph as the **gold passage**, so retrieval ground truth needs no manual labelling
- each **annotated answer** → generation ground truth
- 20 **unanswerable** probes ("Who won the football World Cup in 2094?") → abstention ground truth

Queries are kept only if their paragraph is in the corpus, so recall can reach 1.0.

---

## Results

```bash
python evaluate.py
python evaluate.py --generate
```

| Chunking | Retriever | recall@5 | precision@5 | MRR | answer F1 | groundedness | abstention (unanswerable) |
|----------|-----------|----------|-------------|-----|-----------|--------------|---------------------------|
| fixed | BM25 | – | – | – | – | – | – |
| sentence | BM25 | – | – | – | – | – | – |
| sentence | dense | – | – | – | – | – | – |
| sentence | hybrid | – | – | – | – | – | – |

> The table is left empty until it is run: `evaluate.py` writes the full grid to `results/results.md` and a chart to `results/retrieval.png`.

---

## Project Structure

```
rag-eval-harness/
│
├── evaluate.py        CLI: chunkers × retrievers grid, report and chart
├── data.py            SQuAD → corpus, queries, gold labels, unanswerable probes
├── chunking.py        fixed-size and sentence-aware chunking
├── retrievers.py      BM25 · TF-IDF · dense · hybrid (reciprocal rank fusion)
├── metrics.py         retrieval and generation metrics
├── llm.py             OpenAI-compatible client + MOCK_MODE
├── prompts.py         context-only answer prompt
├── config.py
├── requirements.txt
│
└── tests/
    └── test_harness.py
```

---

## Environment Variables

```env
OPENAI_API_KEY=EMPTY
OPENAI_BASE_URL=http://localhost:8000/v1
OPENAI_MODEL=Qwen/Qwen2.5-7B-Instruct
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

MOCK_MODE=false
```

Generation runs against any OpenAI-compatible server (vLLM, Ollama, OpenAI). Without `--generate`, only retrieval is scored, and retrieval is where most RAG systems are actually broken.

---

## Installation & Running

```bash
conda create -n rag-eval python=3.11 -y
conda activate rag-eval

pip install -r requirements.txt
cp .env.example .env

python evaluate.py --retrievers bm25 tfidf
python evaluate.py --chunkers sentence --retrievers dense hybrid --generate
python evaluate.py --n-docs 1000 --n-queries 500 --k 10
```

Retrieval with BM25 and TF-IDF runs on CPU in seconds. The dense model (`all-MiniLM-L6-v2`, ~80 MB) also runs on CPU.

---

## Tests

```bash
pytest
```

12 tests on hand-checked cases: normalization, exact match and F1, abstention markers, groundedness, sentence chunks never cut mid-sentence, every retriever finds the gold paragraph on a toy corpus, and abstention scored in both directions. Evaluation code that is wrong produces confident wrong numbers, so the metrics are tested before anything else.

---

## Extending it

- **Your own retriever:** any class with `build(chunks)` and `search(question, k)` returning `(chunk, score)` pairs plugs into `evaluate.py`.
- **Your own data:** produce `documents` and `queries` dictionaries in the same shape as `data.build_corpus`.
- **LLM-judged groundedness:** the lexical score is cheap and reproducible; swap `metrics.groundedness` for an LLM judge for paraphrased answers.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Sparse retrieval | BM25 (pure Python) · scikit-learn TF-IDF |
| Dense retrieval | sentence-transformers |
| Fusion | Reciprocal rank fusion |
| Generation | Any OpenAI-compatible LLM |
| Data | Hugging Face `datasets` (SQuAD v1.1) |
| CI | GitHub Actions |

---

## License

MIT
