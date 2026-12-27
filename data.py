from typing import Any, Dict, List, Tuple

from config import N_DOCS, N_QUERIES, SEED


UNANSWERABLE_PROBES = [
    "What is the current population of Mars?",
    "Who won the football World Cup in 2094?",
    "What is the resale value of a time machine in euros?",
    "Which company manufactures invisible bicycles?",
    "How many moons does the planet Thessaly have?",
    "What was the closing share price of Atlantis Holdings yesterday?",
    "Which emperor introduced the forty-eight hour day?",
    "What is the average lifespan of a glass octopus on Venus?",
]


def build_corpus(rows, n_docs: int = N_DOCS, n_queries: int = N_QUERIES) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    documents: List[Dict[str, Any]] = []
    text_to_id: Dict[str, str] = {}

    for row in rows:
        context = row["context"].strip()
        if context in text_to_id:
            continue
        doc_id = f"doc-{len(documents):05d}"
        text_to_id[context] = doc_id
        documents.append({"doc_id": doc_id, "title": row.get("title", ""), "text": context})
        if len(documents) >= n_docs:
            break

    queries: List[Dict[str, Any]] = []
    seen = set()

    for row in rows:
        context = row["context"].strip()
        question = row["question"].strip()
        if context not in text_to_id or question in seen:
            continue
        seen.add(question)
        queries.append({
            "query_id":     f"q-{len(queries):05d}",
            "question":     question,
            "gold_doc_id":  text_to_id[context],
            "gold_answers": list(dict.fromkeys(row["answers"]["text"])),
        })
        if len(queries) >= n_queries:
            break

    return documents, queries


def load_squad(n_docs: int = N_DOCS, n_queries: int = N_QUERIES, seed: int = SEED):
    from datasets import load_dataset

    rows = load_dataset("squad", split="validation").shuffle(seed=seed)
    return build_corpus(rows, n_docs, n_queries)


def add_unanswerable(queries: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    extended = list(queries)
    for i in range(n):
        extended.append({
            "query_id":     f"unanswerable-{i:03d}",
            "question":     UNANSWERABLE_PROBES[i % len(UNANSWERABLE_PROBES)],
            "gold_doc_id":  None,
            "gold_answers": [],
        })
    return extended
