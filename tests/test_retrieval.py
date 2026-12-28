from langchain_core.documents import Document

from src.ingestion import parse_pdf
from src.retrieval import (
    add_neighbors, drop_repeats, fit_budget, fuse, keyword_rank, retrieve,
)
from tests.conftest import make_pdf


def doc(page, text, **metadata):
    base = {"filename": "a.pdf", "file_hash": "h", "page": page}
    return Document(id=str(page), page_content=text, metadata=base | metadata)


def pages(docs):
    return [d.metadata["page"] for d in docs]


def test_keyword_search_finds_rare_words_and_sections():
    docs = [
        doc(1, "common words about cells"),
        doc(2, "common words about the zorblat"),
        doc(3, "a picture", section="Zorblat growth"),
    ]
    assert set(pages(keyword_rank("explain common zorblats", docs, 2))) == {2, 3}
    assert keyword_rank("unrelated", docs, 5) == []


def test_fusion_prefers_agreement():
    a, b, c = doc(1, "a"), doc(2, "b"), doc(3, "c")
    assert pages(fuse([a, b], [b, c]))[0] == 2


def test_repeats_keep_the_fullest_slide_but_not_similar_formulas():
    step = doc(1, "# Steps of learning\nfirst collect data")
    full = doc(2, "# Steps of learning\nfirst collect data then train the model")
    assert pages(drop_repeats([step, full])) == [2]
    assert pages(drop_repeats([full, step])) == [2]
    symbols = "x i n d sigma mu log sum " * 3
    mean = doc(3, f"# Deriving the mean\n{symbols}")
    variance = doc(4, f"# Deriving the variance\n{symbols} extra")
    assert pages(drop_repeats([mean, variance])) == [3, 4]


def test_neighbors_continue_the_explanation():
    corpus = [
        doc(1, "# Other topic"), doc(2, "# Best"), doc(3, "# Something"),
        doc(6, "# Unrelated"), doc(7, "# Proof of theorem"),
        doc(8, "# Proof of theorem (continued)"),
    ]
    found = pages(add_neighbors([corpus[1], corpus[4]], corpus))
    assert found == [2, 7, 3, 1, 8]


def test_budget():
    docs = [doc(1, "x" * 600), doc(2, "x" * 6000), doc(3, "x" * 300)]
    assert pages(fit_budget(docs, 400)) == [1, 3]
    assert pages(fit_budget(docs[1:2], 10)) == [2]  # never nothing


def test_title_slides_are_skipped_unless_nothing_else(store):
    body = "Gradient descent lowers the loss step by step.\nIt follows the slope."
    store.add(parse_pdf(make_pdf("Cover", "Gradient Descent", body), "a.pdf"))
    assert pages(d for d, _ in retrieve(store, "gradient descent", 5)) == [3]
    store.add(parse_pdf(make_pdf("Cover two", "Entropy"), "b.pdf"))
    only_b = [store.documents()["b.pdf"]["file_hash"]]
    assert len(retrieve(store, "entropy", 5, only_b)) == 2
