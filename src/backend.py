"""Everything the app and the evaluation share, wired up from the settings."""

import hashlib
from collections.abc import Callable

from src import models
from src.config import Settings
from src.graph import ask, build_graph, model_reranker
from src.ingestion import ParsedPDF, parse_pdf
from src.library import Library
from src.retrieval import retrieve
from src.vectorstore import DuplicateDocumentError, VectorStore


class Backend:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = VectorStore(
            settings.data_dir,
            models.embedding_model(settings),
            settings.embedding_model,
        )
        self.library = Library(settings.data_dir)
        self._llm = models.chat_model(settings)
        self._transcribe = models.transcriber(settings)
        self._graph = build_graph(
            self.store, self._llm, settings.min_similarity, settings.top_k,
            settings.rerank,
        )

    def add_pdf(
        self,
        data: bytes,
        filename: str,
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> ParsedPDF | None:
        """Read and store a PDF. Returns None if it was already there.

        `on_progress(stage, done, total)` has the stages "pages" and "search".
        """

        def stage(name):
            if on_progress is None:
                return None
            return lambda done, total: on_progress(name, done, total)

        file_hash = hashlib.sha256(data).hexdigest()
        for info in self.store.documents().values():
            if info["file_hash"] == file_hash and info["ready"]:
                if not info["outdated"]:
                    return None
        pdf = parse_pdf(
            data,
            # Two courses can both have a "Lecture 1.pdf".
            self.store.free_name(filename, file_hash),
            self._transcribe,
            self.library,
            self.settings.max_vision_pages,
            stage("pages"),
        )
        self.library.save(file_hash, data)
        try:
            self.store.add(pdf, on_progress=stage("search"))
        except DuplicateDocumentError:
            return None  # added in another tab meanwhile
        return pdf

    def delete_pdf(self, filename: str) -> None:
        info = self.store.documents().get(filename)
        self.store.delete(filename)
        if info:
            self.library.delete(info["file_hash"])

    def page_image(self, filename: str, page: int) -> bytes | None:
        info = self.store.documents().get(filename)
        return self.library.page_image(info["file_hash"], page) if info else None

    def retrieve(self, question: str):
        reranker = model_reranker(self._llm) if self.settings.rerank else None
        return retrieve(self.store, question, self.settings.top_k, rerank=reranker)

    def ask(
        self, question, history=None, file_hashes=None, strict=False, callbacks=None
    ) -> dict:
        graph = self._graph
        if callbacks:
            graph = graph.with_config(callbacks=callbacks)
        return ask(graph, self.store, question, history, file_hashes, strict)
