import re
import zlib

import pymupdf
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage

from src.prompts import CHAT_PROMPT, RERANK_PROMPT, REWRITE_PROMPT, STRICT_PROMPT
from src.vectorstore import VectorStore


class FakeEmbeddings(Embeddings):
    """Bag-of-words vectors, so similar text really is closer. No network."""

    def __init__(self):
        self.embedded: list[str] = []

    def _vector(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1.0
        vector[0] += 0.001  # never a zero vector
        return vector

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeLLM:
    """Answers by the kind of request, told apart by the system prompt."""

    def __init__(
        self, answer="Energy [S1].", rewrite="rewritten", chat="A general answer.",
        transcript="", ranking="", error=None,
    ):
        self.answer, self.error = answer, error
        self.replies = {
            REWRITE_PROMPT: ("rewrite", rewrite),
            CHAT_PROMPT: ("chat", chat),
            RERANK_PROMPT: ("rerank", ranking),
        }
        self.transcript = transcript
        self.calls = []

    def invoke(self, messages):
        if isinstance(messages[0], HumanMessage):
            kind, text = "transcribe", self.transcript
        else:
            system = messages[0][1]
            kind, text = self.replies.get(system, ("answer", self.answer))
            if system == STRICT_PROMPT:
                kind = "strict"
        self.calls.append((kind, messages))
        if self.error:
            raise self.error
        return AIMessage(content=text)

    @property
    def kinds(self):
        return [kind for kind, _ in self.calls]


def make_pdf(*pages: str, **save_options) -> bytes:
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_textbox((40, 40, 560, 800), text, fontsize=8)
        return pdf.tobytes(**save_options)


@pytest.fixture
def embeddings():
    return FakeEmbeddings()


@pytest.fixture
def store(tmp_path, embeddings):
    return VectorStore(tmp_path, embeddings, "fake/model")


def make_surrogate_pdf(text: str) -> bytes:
    """A one-page PDF whose font map turns "~" into an unpaired surrogate."""
    cmap = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
        "1 begincodespacerange <00> <FF> endcodespacerange "
        "1 beginbfrange <20> <7D> <0020> endbfrange "
        "1 beginbfchar <7E> <D835> endbfchar endcmap end end"
    )
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), text, fontname="helv")
        xref = pdf.get_new_xref()
        pdf.update_object(xref, "<<>>")
        pdf.update_stream(xref, cmap.encode())
        pdf.xref_set_key(page.get_fonts()[0][0], "ToUnicode", f"{xref} 0 R")
        return pdf.tobytes()
