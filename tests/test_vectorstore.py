import pytest

from src.ingestion import DocumentError, parse_pdf
from src.models import ModelRequestError
from tests.conftest import make_pdf


def test_add_search_delete(store, embeddings):
    store.add(parse_pdf(make_pdf("mitochondria cell energy"), "bio.pdf"))
    store.add(parse_pdf(make_pdf("supply demand price"), "econ.pdf"))

    results = store.search("cell energy", 5)
    assert results[0][0].metadata["filename"] == "bio.pdf"
    assert results[0][1] > results[1][1]
    assert -1 <= results[1][1] <= results[0][1] <= 1
    # The filename is embedded but not stored in the chunk text.
    assert embeddings.embedded[0].startswith("File: bio.pdf\n")
    assert not results[0][0].page_content.startswith("File:")

    store.delete("bio.pdf")
    assert list(store.documents()) == ["econ.pdf"]


def test_duplicates_rejected(store):
    data = make_pdf("same text")
    store.add(parse_pdf(data, "a.pdf"))
    with pytest.raises(DocumentError, match="already indexed"):
        store.add(parse_pdf(data, "copy.pdf"))
    with pytest.raises(DocumentError, match="different file named"):
        store.add(parse_pdf(make_pdf("other text"), "a.pdf"))


def test_embedding_failure_leaves_nothing(store, embeddings, monkeypatch):
    def fail(texts):
        raise RuntimeError("boom")

    monkeypatch.setattr(embeddings, "embed_documents", fail)
    with pytest.raises(ModelRequestError):
        store.add(parse_pdf(make_pdf("text"), "a.pdf"))
    assert store.documents() == {}


class Rerun(BaseException):
    """Stands in for Streamlit's rerun signal."""


def test_interrupted_indexing_resumes(store, embeddings, monkeypatch):
    monkeypatch.setattr("src.vectorstore.BATCH_SIZE", 1)
    pdf = parse_pdf(make_pdf("first page", "second page"), "a.pdf")

    def interrupt(done, total):
        if done == 1:
            raise Rerun

    with pytest.raises(Rerun):
        store.add(pdf, on_progress=interrupt)
    assert not store.documents()["a.pdf"]["ready"]
    assert store.search("first page", 5) == []

    store.add(pdf)
    assert store.documents()["a.pdf"]["ready"]
    assert len(embeddings.embedded) == 2  # nothing was embedded twice


def test_outdated_document_is_replaced(store, monkeypatch):
    data = make_pdf("same text")
    with monkeypatch.context() as earlier:
        earlier.setattr("src.vectorstore.INDEX_VERSION", 1)
        store.add(parse_pdf(data, "a.pdf"))
    assert store.documents()["a.pdf"]["outdated"]
    store.add(parse_pdf(data, "a.pdf"))
    assert not store.documents()["a.pdf"]["outdated"]
