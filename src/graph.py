"""LangGraph workflow.

With documents: rewrite -> retrieve -> generate.
Without documents, or if none fits the question: chat, a general answer.
In strict mode nothing comes from outside the documents: it declines instead.
"""

import re
import time
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from src.citations import resolve_citations, strip_images, use_dollar_math
from src.models import ModelRequestError, describe_error
from src.prompts import (
    CHAT_PROMPT,
    RERANK_PROMPT,
    REWRITE_PROMPT,
    STRICT_PROMPT,
    TUTOR_PROMPT,
)
from src.retrieval import retrieve as retrieve_passages

NOT_FOUND = "I couldn't find an answer to that in your PDFs."
_DECLINED = "NOT_IN_SOURCES"


class NotIndexedError(Exception):
    pass


class State(TypedDict, total=False):
    question: str
    history: list[tuple[str, str]]
    file_hashes: list[str] | None
    strict: bool
    search_query: str
    results: list[tuple[Document, float]]
    retrieval_seconds: float
    answer: str
    sources: list[dict]  # empty if the answer does not come from the documents
    answered: bool


def format_sources(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, start=1):
        head = f"[S{i}] {doc.metadata['filename']}, page {doc.metadata['page']}"
        if doc.metadata.get("quality") == "poor":
            head += " (formulas on this page were read incorrectly: do not use them)"
        parts.append(f"{head}\n{doc.page_content}")
    return "\n\n".join(parts)


def _call(model, messages):
    try:
        return model.invoke(messages)
    except Exception as exc:
        raise ModelRequestError(describe_error(exc)) from exc


def _answer_text(reply) -> str:
    text = use_dollar_math(reply.text).strip()
    if not text:
        raise ModelRequestError("The model returned no usable answer. Try again.")
    return text


def model_reranker(llm):
    """Reorder passages with one short chat model request."""

    def rerank(query: str, docs: list[Document]) -> list[Document]:
        listed = "\n\n".join(
            f"{i}. {doc.page_content[:500]}" for i, doc in enumerate(docs, start=1)
        )
        messages = [
            ("system", RERANK_PROMPT),
            ("human", f"Question: {query}\n\nPassages:\n{listed}"),
        ]
        try:
            reply = llm.invoke(messages).text
        except Exception:
            return docs  # the original order still works
        picked = [int(n) - 1 for n in re.findall(r"\d+", reply)]
        order = dict.fromkeys(i for i in picked if 0 <= i < len(docs))
        return [docs[i] for i in order] or docs

    return rerank


def build_graph(store, llm, min_similarity: float, top_k: int = 6, rerank=False):
    declined = {"answer": NOT_FOUND, "sources": [], "answered": False}
    reranker = model_reranker(llm) if rerank else None

    def route(state: State) -> str:
        # None means every document; an empty list means none.
        return "chat" if state.get("file_hashes") == [] else "rewrite"

    def chat(state: State):
        messages = [
            ("system", CHAT_PROMPT),
            *(state.get("history") or [])[-20:],
            ("human", state["question"]),
        ]
        answer = strip_images(_answer_text(_call(llm, messages)))
        return {
            "answer": answer,
            "sources": [],
            "results": state.get("results", []),
            "answered": True,
        }

    def rewrite(state: State):
        question = state["question"]
        if not state.get("history"):
            return {"search_query": question}
        talk = "\n".join(f"{role}: {text}" for role, text in state["history"][-6:])
        reply = _call(
            llm,
            [
                ("system", REWRITE_PROMPT),
                ("human", f"Conversation:\n{talk}\n\nLatest question: {question}"),
            ],
        )
        return {"search_query": reply.text.strip() or question}

    def retrieve(state: State):
        # Timed span: embedding the query, both searches and any reranking.
        start = time.perf_counter()
        results = retrieve_passages(
            store, state["search_query"], top_k, state.get("file_hashes"), reranker
        )
        return {"results": results, "retrieval_seconds": time.perf_counter() - start}

    def relevant(state: State) -> str:
        best = max((score for _, score in state["results"]), default=-1.0)
        if best >= min_similarity:
            return "generate"
        return "decline" if state.get("strict") else "chat"

    def generate(state: State):
        # In reading order, so that explanations over several slides stay whole.
        docs = sorted(
            (doc for doc, _ in state["results"]),
            key=lambda d: (d.metadata["filename"], d.metadata["page"]),
        )
        strict = state.get("strict")
        reply = _call(
            llm,
            [
                ("system", STRICT_PROMPT if strict else TUTOR_PROMPT),
                (
                    "human",
                    f"Sources:\n{format_sources(docs)}\n\n"
                    f"Question: {state['search_query']}",
                ),
            ],
        )
        text = _answer_text(reply)
        if strict and _DECLINED in text:
            return declined
        answer, sources = resolve_citations(text, docs)
        # Strict answers must point at a retrieved page. A tutor answer that
        # does not is shown as a general answer.
        if strict and not sources:
            return declined
        return {"answer": answer, "sources": sources, "answered": True}

    graph = StateGraph(State)
    graph.add_node("chat", chat)
    graph.add_node("rewrite", rewrite)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("decline", lambda state: declined)
    graph.add_conditional_edges(START, route, ["chat", "rewrite"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_conditional_edges("retrieve", relevant, ["generate", "chat", "decline"])
    for node in ("chat", "generate", "decline"):
        graph.add_edge(node, END)
    return graph.compile()


def ask(
    graph, store, question: str, history=None, file_hashes=None, strict=False
) -> dict:
    """Run one question and add the total response time.

    `file_hashes` limits the search to those documents. None searches all, and an
    empty list answers without documents.
    """
    if file_hashes != [] and not any(
        info["ready"] and (file_hashes is None or info["file_hash"] in file_hashes)
        for info in store.documents().values()
    ):
        raise NotIndexedError("Add a PDF first, then ask your question again.")
    start = time.perf_counter()
    result = graph.invoke(
        {
            "question": question,
            "history": history or [],
            "file_hashes": file_hashes,
            "strict": strict,
        }
    )
    result["total_seconds"] = time.perf_counter() - start
    return result
