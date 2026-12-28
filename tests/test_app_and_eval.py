from pathlib import Path

import pytest
import streamlit as st
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

import src.config
import src.models
from eval.evaluate import first_hit_rank, page_recall, summarize
from src.sessions import SessionStore, make_title, new_session
from tests.conftest import FakeEmbeddings, FakeLLM, make_pdf

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def no_dotenv(monkeypatch):
    """Keep tests independent of the developer's own .env."""
    monkeypatch.setattr(src.config, "load_dotenv", lambda *a, **k: None)


def test_app_reports_missing_key(no_dotenv, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert "OPENROUTER_API_KEY is not set" in app.error[0].value
    assert not app.exception


def test_app_allows_chat_without_pdfs(no_dotenv, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(src.config.Settings, "__init__", _with_data_dir(tmp_path))
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.chat_input[0].disabled
    assert not app.exception


def _with_data_dir(path):
    original = src.config.Settings.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **{**kwargs, "data_dir": path})

    return init


def test_retrieval_metrics():
    results = [
        (Document(page_content="", metadata={"filename": "a.pdf", "page": p}), 0.5)
        for p in (1, 2)
    ]
    assert first_hit_rank(results, [{"file": "a.pdf", "page": 2}]) == 2
    assert first_hit_rank(results, [{"file": "b.pdf", "page": 2}]) is None
    assert page_recall(results, [{"file": "a.pdf", "page": n} for n in (2, 9)]) == 0.5
    base = {"retrieval_seconds": 0.1, "top_score": 0.5, "page_recall": 1, "retrieved": 5}
    summary = summarize(
        [
            base | {"answerable": True, "rank": 2, "cited_claims": 4,
                    "supported_claims": 3},
            base | {"answerable": True, "rank": None},
            {"answerable": True, "error": "down"},
        ]
    )
    assert summary["hit_rate"] == 0.5 and summary["mrr"] == 0.25
    assert summary["citation_accuracy"] == 0.75 and summary["questions"] == 2
    assert summary["correctness_1to5"] is None


class Upload:
    def __init__(self, name, data):
        self.name, self.data = name, data

    def getvalue(self):
        return self.data


class StudyApp:
    """The app with a stand-in uploader, which AppTest cannot drive itself."""

    def __init__(self, data_dir, embeddings, llm, files):
        self.embeddings, self.llm, self.files = embeddings, llm, files
        self.sessions = SessionStore(data_dir)
        self.page = self.open()

    def open(self):
        return AppTest.from_file(APP, default_timeout=30).run()

    def upload(self, name, text):
        self.files.append(Upload(name, make_pdf(text)))
        self.page.run()

    def ask(self, question):
        self.page.chat_input[0].set_value(question).run()

    @property
    def using(self):
        values = [c.value.replace("\\", "") for c in self.page.caption]
        return [value for value in values if value.startswith("Using")]


@pytest.fixture
def study(no_dotenv, monkeypatch, tmp_path):
    embeddings, files = FakeEmbeddings(), []
    llm = FakeLLM(rewrite="mitochondria")

    def take_files(*args, **kwargs):
        taken = list(files)
        files.clear()  # the real one is emptied by its new key
        return taken

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(src.config.Settings, "__init__", _with_data_dir(tmp_path))
    monkeypatch.setattr(src.models, "embedding_model", lambda s: embeddings)
    monkeypatch.setattr(src.models, "chat_model", lambda *a: llm)
    monkeypatch.setattr(st, "file_uploader", take_files)
    st.cache_resource.clear()
    yield StudyApp(tmp_path, embeddings, llm, files)
    st.cache_resource.clear()


def test_upload_and_question_create_a_session(study):
    study.upload("bio.pdf", "mitochondria produce energy")
    assert study.using == ["Using: bio.pdf"]
    assert study.sessions.list() == []  # nothing to come back to yet

    study.ask("what do mitochondria produce")
    page = study.page
    assert not page.exception
    [session] = study.sessions.list()
    assert session["title"] == "what do mitochondria produce"
    assert [m["role"] for m in session["messages"]] == ["user", "assistant"]
    assert page.sidebar.button(key=f"open-{session['id']}").label == session["title"]
    assert any(m.value == "Energy [1]." for m in page.markdown)
    assert len(study.embeddings.embedded) == 1

    study.ask("and what else")
    [session] = study.sessions.list()
    assert len(session["messages"]) == 4


def test_question_without_pdfs_then_with(study):
    study.ask("mitochondria")
    general = "General answer, not from your PDFs."
    assert not study.page.exception and not study.page.expander
    assert [c.value for c in study.page.caption].count(general) == 1
    [session] = study.sessions.list()
    assert session["messages"][1]["general"]

    study.upload("bio.pdf", "mitochondria produce energy")
    study.ask("mitochondria")
    [session] = study.sessions.list()
    assert not session["messages"][3]["general"]
    assert session["messages"][3]["sources"][0]["filename"] == "bio.pdf"


def test_no_technical_words_are_shown(study):
    study.upload("bio.pdf", "mitochondria produce energy")
    study.ask("what do mitochondria produce")
    page = study.page
    shown = [e.value for e in [*page.markdown, *page.caption, *page.title]]
    shown += [e.label for e in [*page.button, *page.expander, *page.checkbox]]
    assert not page.expander  # raw passages are only for debugging
    for word in ("index", "chunk", "similarity", "retriev"):
        assert not [text for text in shown if word in text.lower()]


def test_sessions_survive_a_restart_and_can_be_deleted(study):
    study.upload("bio.pdf", "mitochondria produce energy")
    study.ask("what do mitochondria produce")
    [session] = study.sessions.list()

    study.page = page = study.open()
    assert study.using == []  # a new session starts without PDFs
    page.button(key=f"open-{session['id']}").click().run()
    assert any(m.value == "Energy [1]." for m in page.markdown)
    assert study.using == ["Using: bio.pdf"]

    page.button(key=f"delete-{session['id']}").click().run()
    assert study.sessions.list() == []
    assert page.title and not page.exception


def test_sessions_only_search_their_own_pdfs(study):
    study.upload("notes.pdf", "mitochondria produce energy")
    study.ask("mitochondria energy")
    study.page.button(key="new-session").click().run()
    study.upload("notes.pdf", "supply demand mitochondria")  # same name
    assert study.using == ["Using: notes (2).pdf"]
    study.ask("mitochondria energy")

    second, first = study.sessions.list()
    assert {c["filename"] for c in first["messages"][1]["chunks"]} == {"notes.pdf"}
    names = {c["filename"] for c in second["messages"][1]["chunks"]}
    assert names == {"notes (2).pdf"}


def test_earlier_pdf_can_be_reused_and_deleted(study):
    bio = Upload("bio.pdf", make_pdf("mitochondria"))
    study.files.append(bio)
    page = study.page.run()
    page.button(key="new-session").click().run()
    assert study.using == []
    page.checkbox[0].check().run()
    assert study.using == ["Using: bio.pdf"]
    page.checkbox[0].uncheck().run()
    assert study.using == []

    # Uploading it again ticks it without paying for it twice.
    study.files.append(bio)
    page.run()
    assert len(study.embeddings.embedded) == 1
    assert page.checkbox[0].value and study.using == ["Using: bio.pdf"]

    delete = next(b for b in page.button if b.key.startswith("remove-"))
    delete.click().run()
    assert study.using == [] and not page.checkbox


def test_pdf_added_to_a_stored_session_is_kept(study):
    study.upload("bio.pdf", "mitochondria")
    study.ask("mitochondria")
    study.upload("econ.pdf", "supply")
    assert study.using == ["Using: bio.pdf, econ.pdf"]
    assert len(study.sessions.list()[0]["documents"]) == 2


def test_failed_upload_can_be_tried_again(study, monkeypatch):
    calls = []

    def fail(texts):
        calls.append(texts)
        raise RuntimeError("down")

    with monkeypatch.context() as broken:
        broken.setattr(study.embeddings, "embed_documents", fail)
        study.upload("bio.pdf", "mitochondria")
        study.page.run()
    assert len(calls) == 1
    assert "Couldn't add bio.pdf" in study.page.error[0].value
    assert study.using == []

    study.page.button(key="retry-0").click().run()
    assert not study.page.error
    assert study.using == ["Using: bio.pdf"]


def test_failed_answer_is_shown_once(study):
    study.upload("bio.pdf", "mitochondria")
    study.llm.error = RuntimeError("down")
    study.ask("mitochondria")
    study.page.run()
    assert "model request failed" in study.page.error[0].value
    assert len(study.llm.calls) == 1


def test_source_card_opens_the_original_page(study):
    study.upload("bio.pdf", "mitochondria produce energy")
    study.ask("mitochondria")
    button = next(b for b in study.page.button if "Page 1" in b.label)
    button.click().run()
    assert not study.page.exception
    assert any(c.value == "bio.pdf, page 1" for c in study.page.caption)
    assert not study.page.info  # the page was found


def test_only_use_my_pdfs(study):
    study.upload("bio.pdf", "mitochondria")
    study.page.toggle[0].set_value(True).run()
    study.ask("mitochondria")
    study.ask("mitochondria again")
    assert study.llm.kinds == ["strict", "rewrite", "strict"]
    [session] = study.sessions.list()
    assert session["strict"]


def test_debug_section(study, monkeypatch):
    monkeypatch.setenv("DEBUG_SOURCES", "1")
    study.page = study.open()
    study.upload("bio.pdf", "mitochondria produce energy")
    study.ask("mitochondria")
    assert "similarity" in study.page.expander[0].markdown[0].value


def test_answers_saved_by_earlier_versions_still_open(study):
    session = new_session() | {"title": "old"}
    session["messages"] = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a [1]", "general": False,
         "sources": [{"number": 1, "filename": "gone.pdf", "page": 3}], "chunks": []},
    ]
    study.sessions.save(session)
    study.page.run().button(key=f"open-{session['id']}").click().run()
    assert not study.page.exception
    next(b for b in study.page.button if "Page 3" in b.label).click().run()
    assert "can't be shown" in study.page.info[0].value


def test_damaged_session_file_is_skipped(tmp_path):
    sessions = SessionStore(tmp_path)
    (tmp_path / "sessions" / "bad.json").write_text("{")
    good = new_session()
    sessions.add_message(good, {"role": "user", "content": "hi"})
    assert [s["id"] for s in sessions.list()] == [good["id"]]
    assert len(make_title("word " * 50)) <= 41
