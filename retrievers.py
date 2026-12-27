import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

from config import EMBEDDING_MODEL, RRF_K


TOKEN_RE = re.compile(r"\w+")
STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was", "were", "are",
    "be", "by", "with", "as", "that", "this", "it", "from", "what", "which", "who", "when", "how", "did", "does",
}


def tokenize(text: str) -> List[str]:
    return [token for token in TOKEN_RE.findall((text or "").lower()) if token not in STOPWORDS]


Hits = List[Tuple[Dict[str, Any], float]]


class BM25Index:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def build(self, chunks: List[Dict[str, Any]]) -> "BM25Index":
        self.chunks = chunks
        self.docs = [Counter(tokenize(chunk["text"])) for chunk in chunks]
        self.lengths = np.array([sum(doc.values()) for doc in self.docs], dtype=float)
        self.avg_length = self.lengths.mean() if len(self.lengths) else 0.0

        df = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

        self.postings = defaultdict(list)
        for index, doc in enumerate(self.docs):
            for term, freq in doc.items():
                self.postings[term].append((index, freq))
        return self

    def search(self, question: str, k: int) -> Hits:
        scores = np.zeros(len(self.chunks))
        for term in set(tokenize(question)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, freq in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.avg_length)
                scores[index] += idf * freq * (self.k1 + 1) / (freq + norm)
        return top_k(self.chunks, scores, k)


class TfidfIndex:
    name = "tfidf"

    def build(self, chunks: List[Dict[str, Any]]) -> "TfidfIndex":
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vectorizer.fit_transform([chunk["text"] for chunk in chunks])
        return self

    def search(self, question: str, k: int) -> Hits:
        scores = (self.matrix @ self.vectorizer.transform([question]).T).toarray().ravel()
        return top_k(self.chunks, scores, k)


class DenseIndex:
    name = "dense"

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def build(self, chunks: List[Dict[str, Any]]) -> "DenseIndex":
        self.chunks = chunks
        self.matrix = self.model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        return self

    def search(self, question: str, k: int) -> Hits:
        vector = self.model.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
        return top_k(self.chunks, self.matrix @ vector, k)


class HybridIndex:
    name = "hybrid"

    def __init__(self, *indexes, depth: int = 50):
        self.indexes = indexes
        self.depth = depth

    def build(self, chunks: List[Dict[str, Any]]) -> "HybridIndex":
        self.chunks = chunks
        for index in self.indexes:
            index.build(chunks)
        return self

    def search(self, question: str, k: int) -> Hits:
        fused = defaultdict(float)
        by_id = {}
        for index in self.indexes:
            for rank, (chunk, _) in enumerate(index.search(question, self.depth), 1):
                fused[chunk["chunk_id"]] += 1.0 / (RRF_K + rank)
                by_id[chunk["chunk_id"]] = chunk
        ranked = sorted(fused.items(), key=lambda item: -item[1])[:k]
        return [(by_id[chunk_id], score) for chunk_id, score in ranked]


def top_k(chunks: List[Dict[str, Any]], scores: np.ndarray, k: int) -> Hits:
    if len(scores) == 0:
        return []
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(chunks[i], float(scores[i])) for i in top]


def build_retriever(name: str):
    if name == "bm25":
        return BM25Index()
    if name == "tfidf":
        return TfidfIndex()
    if name == "dense":
        return DenseIndex()
    if name == "hybrid":
        return HybridIndex(BM25Index(), DenseIndex())
    raise ValueError(f"Unknown retriever: {name}")
