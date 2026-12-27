import argparse
import json
from datetime import datetime
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from chunking import CHUNKERS
from config import N_DOCS, N_QUERIES, N_UNANSWERABLE, RESULTS_DIR, TOP_K
from data import add_unanswerable, load_squad
from llm import run_text_llm
from metrics import generation_scores, retrieval_scores
from prompts import ANSWER_PROMPT
from retrievers import build_retriever


def run_config(documents, queries, chunker: str, retriever: str, k: int, generate: bool) -> Dict[str, Any]:
    chunks = CHUNKERS[chunker](documents)
    index = build_retriever(retriever).build(chunks)
    results = [index.search(query["question"], k) for query in queries]

    row = {"chunker": chunker, "retriever": retriever, "chunks": len(chunks), **retrieval_scores(queries, results, k)}

    if generate:
        records = []
        for query, hits in zip(queries, results):
            context = "\n\n".join(chunk["text"] for chunk, _ in hits)
            records.append({
                "answerable": query["gold_doc_id"] is not None,
                "prediction": run_text_llm(ANSWER_PROMPT, query["question"], context),
                "references": query["gold_answers"],
                "context":    context,
            })
        row.update(generation_scores(records))

    print(f"{chunker:<9} {retriever:<7} chunks {len(chunks):<5} "
          f"recall@{k} {row[f'recall@{k}']:.3f}  mrr {row['mrr']:.3f}")
    return row


def to_markdown(rows: List[Dict[str, Any]], k: int) -> str:
    metrics = [key for key in rows[0] if key not in {"chunker", "retriever", "chunks", "n_queries"}]
    lines = ["| Chunking | Retriever | Chunks | " + " | ".join(metrics) + " |",
             "|---" * (3 + len(metrics)) + "|"]
    for row in rows:
        lines.append(f"| {row['chunker']} | {row['retriever']} | {row['chunks']} | "
                     + " | ".join(f"{row[m]:.3f}" for m in metrics) + " |")
    return "\n".join(lines) + "\n"


def save_chart(rows: List[Dict[str, Any]], k: int, path):
    labels = [f"{r['chunker']}\n{r['retriever']}" for r in rows]
    recall = [r[f"recall@{k}"] for r in rows]
    mrr = [r["mrr"] for r in rows]

    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(rows)), 4))
    ax.bar(x - 0.2, recall, 0.4, label=f"recall@{k}", color="#6a3fb5")
    ax.bar(x + 0.2, mrr, 0.4, label="MRR", color="#b9a3e3")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=N_DOCS)
    ap.add_argument("--n-queries", type=int, default=N_QUERIES)
    ap.add_argument("--n-unanswerable", type=int, default=N_UNANSWERABLE)
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--retrievers", nargs="+", default=["bm25", "tfidf", "dense", "hybrid"])
    ap.add_argument("--chunkers", nargs="+", default=list(CHUNKERS))
    ap.add_argument("--generate", action="store_true")
    args = ap.parse_args()

    print("=" * 60)
    print("  RAG Evaluation Harness")
    print("=" * 60)

    documents, queries = load_squad(args.n_docs, args.n_queries)
    queries = add_unanswerable(queries, args.n_unanswerable)
    print(f"Corpus  : {len(documents)} documents · {len(queries)} queries")
    print(f"Started : {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 60)

    rows = [run_config(documents, queries, chunker, retriever, args.k, args.generate)
            for chunker in args.chunkers for retriever in args.retrievers]

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "results.json").write_text(json.dumps(rows, indent=2))
    (RESULTS_DIR / "results.md").write_text(to_markdown(rows, args.k))
    save_chart(rows, args.k, RESULTS_DIR / "retrieval.png")

    print("=" * 60)
    print(to_markdown(rows, args.k))
    print(f"Saved : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
