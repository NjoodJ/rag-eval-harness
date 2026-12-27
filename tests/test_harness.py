import pytest

from chunking import chunk_fixed, chunk_sentences, split_sentences
from data import add_unanswerable, build_corpus
from metrics import exact_match, generation_scores, groundedness, is_abstention, normalize, retrieval_scores, token_f1
from retrievers import BM25Index, HybridIndex, TfidfIndex


ROWS = [
    {"title": "Paris", "context": "The Eiffel Tower is in Paris. It was completed in 1889 for the World's Fair.",
     "question": "When was the Eiffel Tower completed?", "answers": {"text": ["1889"]}},
    {"title": "Riyadh", "context": "Riyadh is the capital of Saudi Arabia. The Kingdom Centre is a tall tower in Riyadh.",
     "question": "What is the capital of Saudi Arabia?", "answers": {"text": ["Riyadh"]}},
    {"title": "Nile", "context": "The Nile flows north through Egypt. It empties into the Mediterranean Sea.",
     "question": "Which sea does the Nile empty into?", "answers": {"text": ["the Mediterranean Sea"]}},
]


def corpus():
    documents, queries = build_corpus(ROWS, n_docs=10, n_queries=10)
    return documents, add_unanswerable(queries, 2)


def test_normalize_and_exact_match():
    assert normalize("The  Eiffel Tower!") == "eiffel tower"
    assert exact_match("Mediterranean Sea", ["the Mediterranean Sea"]) == 1.0


def test_token_f1_partial():
    assert 0 < token_f1("the Eiffel Tower in Paris", ["Eiffel Tower"]) < 1


@pytest.mark.parametrize("text", ["I don't know.", "This cannot be answered from the context."])
def test_abstention(text):
    assert is_abstention(text)


def test_groundedness():
    assert groundedness("Eiffel Tower", "The Eiffel Tower is in Paris") == 1.0
    assert groundedness("Big Ben", "The Eiffel Tower is in Paris") == 0.0


def test_sentence_chunks_never_cut_sentences():
    documents, _ = corpus()
    for chunk in chunk_sentences(documents, size=40):
        assert chunk["text"].endswith(".")


def test_fixed_chunks_can_cut_sentences():
    documents, _ = corpus()
    assert any(not chunk["text"].endswith(".") for chunk in chunk_fixed(documents, size=30))


@pytest.mark.parametrize("index", [BM25Index(), TfidfIndex(), HybridIndex(BM25Index(), TfidfIndex())])
def test_retrievers_find_gold_documents(index):
    documents, queries = corpus()
    index.build(chunk_sentences(documents))
    results = [index.search(q["question"], 2) for q in queries]
    scores = retrieval_scores(queries, results, 2)
    assert scores["recall@2"] == 1.0
    assert scores["n_queries"] == 3


def test_generation_scores_both_directions():
    records = [
        {"answerable": True, "prediction": "1889", "references": ["1889"], "context": "completed in 1889"},
        {"answerable": True, "prediction": "I don't know.", "references": ["Riyadh"], "context": "Riyadh"},
        {"answerable": False, "prediction": "I don't know.", "references": [], "context": ""},
    ]
    scores = generation_scores(records)
    assert scores["exact_match"] == 1.0
    assert scores["false_abstention (answerable)"] == 0.5
    assert scores["abstention_rate (unanswerable)"] == 1.0


def test_split_sentences():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
