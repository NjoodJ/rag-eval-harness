import re
from typing import Any, Dict, List

from config import CHUNK_SIZE


SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> List[str]:
    return [sentence.strip() for sentence in SENTENCE_BOUNDARY.split(text or "") if sentence.strip()]


def chunk_fixed(documents: List[Dict[str, Any]], size: int = CHUNK_SIZE) -> List[Dict[str, Any]]:
    chunks = []
    for doc in documents:
        for start in range(0, len(doc["text"]), size):
            piece = doc["text"][start:start + size].strip()
            if piece:
                chunks.append({"chunk_id": f"{doc['doc_id']}:f{len(chunks):06d}", "doc_id": doc["doc_id"], "text": piece})
    return chunks


def chunk_sentences(documents: List[Dict[str, Any]], size: int = CHUNK_SIZE, overlap: int = 1) -> List[Dict[str, Any]]:
    chunks = []

    for doc in documents:
        buffer: List[str] = []
        length = 0

        def flush():
            if buffer:
                chunks.append({"chunk_id": f"{doc['doc_id']}:s{len(chunks):06d}", "doc_id": doc["doc_id"],
                               "text": " ".join(buffer)})

        for sentence in split_sentences(doc["text"]):
            if length + len(sentence) > size and buffer:
                flush()
                buffer = buffer[-overlap:] if overlap else []
                length = sum(len(s) for s in buffer)
            buffer.append(sentence)
            length += len(sentence)

        flush()

    return chunks


CHUNKERS = {
    "fixed":    chunk_fixed,
    "sentence": chunk_sentences,
}
