import re
import string
from collections import Counter
from typing import Any, Dict, List


ABSTAIN_MARKERS = (
    "i don't know",
    "i do not know",
    "cannot be answered",
    "not enough information",
    "not provided in the context",
    "unable to answer",
)

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was", "were", "are",
    "be", "by", "with", "as", "that", "this", "it", "from", "its", "his", "her", "their",
}


def normalize(text: str) -> str:
    text = (text or "").lower()
    text = "".join(char for char in text if char not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, references: List[str]) -> float:
    return float(any(normalize(prediction) == normalize(ref) for ref in references))


def token_f1(prediction: str, references: List[str]) -> float:
    def f1(pred: str, ref: str) -> float:
        p, r = normalize(pred).split(), normalize(ref).split()
        if not p or not r:
            return float(p == r)
        common = sum((Counter(p) & Counter(r)).values())
        if common == 0:
            return 0.0
        precision, recall = common / len(p), common / len(r)
        return 2 * precision * recall / (precision + recall)

    return max((f1(prediction, ref) for ref in references), default=0.0)


def is_abstention(prediction: str) -> bool:
    lowered = (prediction or "").lower()
    return any(marker in lowered for marker in ABSTAIN_MARKERS)


def groundedness(prediction: str, context: str) -> float:
    tokens = [t for t in normalize(prediction).split() if t not in STOPWORDS]
    if not tokens:
        return 1.0
    context_tokens = set(normalize(context).split())
    return sum(t in context_tokens for t in tokens) / len(tokens)


def retrieval_scores(queries: List[Dict[str, Any]], results: List[list], k: int) -> Dict[str, float]:
    recall, precision, rr = [], [], []

    for query, hits in zip(queries, results):
        if query["gold_doc_id"] is None:
            continue
        top = hits[:k]
        positions = [i + 1 for i, (chunk, _) in enumerate(top) if chunk["doc_id"] == query["gold_doc_id"]]
        recall.append(1.0 if positions else 0.0)
        precision.append(len(positions) / len(top) if top else 0.0)
        rr.append(1.0 / positions[0] if positions else 0.0)

    n = len(recall) or 1
    return {
        f"recall@{k}":    round(sum(recall) / n, 4),
        f"precision@{k}": round(sum(precision) / n, 4),
        "mrr":            round(sum(rr) / n, 4),
        "n_queries":      len(recall),
    }


def generation_scores(records: List[Dict[str, Any]]) -> Dict[str, float]:
    em, f1, grounded, correct_abstain, false_abstain = [], [], [], [], []

    for record in records:
        abstained = is_abstention(record["prediction"])
        if record["answerable"]:
            false_abstain.append(float(abstained))
            if not abstained:
                em.append(exact_match(record["prediction"], record["references"]))
                f1.append(token_f1(record["prediction"], record["references"]))
                grounded.append(groundedness(record["prediction"], record["context"]))
        else:
            correct_abstain.append(float(abstained))

    mean = lambda values: round(sum(values) / len(values), 4) if values else 0.0
    return {
        "exact_match":                    mean(em),
        "answer_f1":                      mean(f1),
        "groundedness":                   mean(grounded),
        "abstention_rate (unanswerable)": mean(correct_abstain),
        "false_abstention (answerable)":  mean(false_abstain),
    }
