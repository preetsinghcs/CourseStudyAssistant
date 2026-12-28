import pytest
from langchain_core.documents import Document

from src.citations import resolve_citations, use_dollar_math
from src.graph import NOT_FOUND, NotIndexedError, ask, build_graph, format_sources
from src.ingestion import parse_pdf
from src.models import ModelRequestError
from tests.conftest import FakeLLM, make_pdf

QUESTION = "what do mitochondria produce"


@pytest.fixture
def indexed(store):
    store.add(parse_pdf(make_pdf("intro", "mitochondria produce energy"), "bio.pdf"))
    return store


def run(store, llm, question=QUESTION, history=None, threshold=0.2, **options):
    graph = build_graph(store, llm, threshold)
    return ask(graph, store, question, history, **options)


def test_grounded_answer_with_citation_and_timings(indexed):
    out = run(indexed, FakeLLM("Energy [S2]."))
    assert out["answered"] and out["answer"] == "Energy [1]."
    [source] = out["sources"]
    assert (source["number"], source["filename"], source["page"]) == (1, "bio.pdf", 2)
    assert len(source["file_hash"]) == 64
    assert out["results"][0][0].metadata["page"] == 2  # best match first
    assert 0 <= out["retrieval_seconds"] <= out["total_seconds"]


@pytest.mark.parametrize("reply", ["NOT_IN_SOURCES", "Made up [S9].", "No citation."])
def test_strict_mode_declines_unsupported_answers(indexed, reply):
    llm = FakeLLM(reply)
    out = run(indexed, llm, strict=True)
    assert llm.kinds == ["strict"]
    assert out["answer"] == NOT_FOUND and not out["answered"] and not out["sources"]


def test_tutor_answer_without_valid_citation_has_no_sources(indexed):
    out = run(indexed, FakeLLM("Made up [S9]."))
    assert out["answer"] == "Made up ." and out["sources"] == [] and out["answered"]


def test_unrelated_question(indexed):
    llm = FakeLLM()
    out = run(indexed, llm, threshold=1.1)
    assert out["answer"] == "A general answer." and out["sources"] == []
    out = run(indexed, llm, threshold=1.1, strict=True)
    assert out["answer"] == NOT_FOUND
    assert llm.kinds == ["chat"]  # strict mode did not ask the model
    assert out["results"]


def test_follow_up_is_rewritten(indexed):
    llm = FakeLLM(rewrite=QUESTION)
    out = run(indexed, llm, "what do they make", [("user", "mitochondria?")])
    assert out["search_query"] == QUESTION
    assert llm.kinds == ["rewrite", "answer"]


def test_question_before_indexing(store):
    with pytest.raises(NotIndexedError):
        run(store, FakeLLM())


def test_no_documents_gives_a_general_answer(store):
    llm = FakeLLM(chat="Hi ![x](http://e.example/?q=1)")
    history = [("user", "hello"), ("assistant", "hey")]
    out = run(store, llm, QUESTION, history, file_hashes=[])
    assert out["answer"] == "Hi" and out["sources"] == [] == out["results"]
    [(kind, messages)] = llm.calls
    assert kind == "chat" and messages[1:] == [*history, ("human", QUESTION)]


def test_model_failure(indexed):
    with pytest.raises(ModelRequestError):
        run(indexed, FakeLLM(error=RuntimeError("down")))


def test_reranking_changes_the_order(store):
    store.add(parse_pdf(make_pdf("alpha one", "alpha two", "alpha three"), "a.pdf"))
    graph = build_graph(store, FakeLLM(ranking="3, 99"), 0.0, top_k=1, rerank=True)
    before = build_graph(store, FakeLLM(), 0.0, top_k=3)
    third = ask(before, store, "alpha")["results"][2][0]
    assert ask(graph, store, "alpha")["results"][0][0].id == third.id


def make_docs(*pages, **metadata):
    base = {"filename": "a.pdf", "file_hash": "h", **metadata}
    return [Document(page_content="", metadata=base | {"page": p}) for p in pages]


def test_citation_labels():
    text, sources = resolve_citations(
        "One [S3, S1]. Two [S2]. Bad [S8]. ![x](http://e.example/?q=1)",
        make_docs(4, 4, 7),
    )
    assert text == "One [1][2]. Two [2]. Bad ."
    assert [(s["number"], s["page"]) for s in sources] == [(1, 7), (2, 4)]


def test_supplement_cannot_be_cited():
    text, sources = resolve_citations(
        "Slide [S1].\n> **Beyond your PDFs:** extra [S2].\n> more [S2]\n\n> quote [S1]",
        make_docs(1, 2),
    )
    assert "extra ." in text and "> more" in text and "quote [1]" in text
    assert [s["page"] for s in sources] == [1]


def test_math_delimiters_and_unreliable_pages():
    assert use_dollar_math(r"a \( x \) \[y\]") == "a $x$ $$y$$"
    assert "do not use them" in format_sources(make_docs(1, quality="poor"))
