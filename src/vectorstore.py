"""ChromaDB storage: add, search, list and delete document chunks."""

import re
import threading
from collections.abc import Callable
from pathlib import Path

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.ingestion import DocumentError, ParsedPDF
from src.models import ModelRequestError, describe_error

# Raise this when ingestion improves, so that adding a PDF again replaces it.
INDEX_VERSION = 2
BATCH_SIZE = 100  # one embedding request, and one progress step


class DuplicateDocumentError(DocumentError):
    """The same content is already indexed, under `name`."""

    def __init__(self, message: str, name: str):
        super().__init__(message)
        self.name = name


class _FilenameEmbeddings(Embeddings):
    """Embed each chunk with its filename and section, but store only its text."""

    def __init__(self, inner: Embeddings, filename: str = ""):
        self.inner = inner
        self.filename = filename
        self.sections: list[str] = []  # one per text of the next request

    def embed_documents(self, texts):
        try:
            return self.inner.embed_documents(
                [
                    f"File: {self.filename}\n"
                    + (f"Section: {section}\n" if section else "")
                    + text
                    for text, section in zip(texts, self.sections, strict=True)
                ]
            )
        except Exception as exc:
            raise ModelRequestError(describe_error(exc)) from exc

    def embed_query(self, text):
        try:
            return self.inner.embed_query(text)
        except Exception as exc:
            raise ModelRequestError(describe_error(exc)) from exc


class VectorStore:
    def __init__(self, data_dir: Path, embeddings: Embeddings, model_name: str):
        # The app shares one store between browser sessions.
        self._lock = threading.RLock()
        self._embeddings = _FilenameEmbeddings(embeddings)
        # One collection per embedding model: their vectors are not comparable.
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", model_name).strip("-")
        self._db = Chroma(
            collection_name=f"course-{slug}"[:63].rstrip("-"),
            embedding_function=self._embeddings,
            persist_directory=str(data_dir / "chroma"),
            client_settings=ChromaSettings(
                anonymized_telemetry=False, is_persistent=True
            ),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )

    def documents(self) -> dict[str, dict]:
        """Stored files: {filename: {"file_hash", "chunks", "ready", "outdated"}}.

        A file is not ready while only some of its chunks are stored. It is
        outdated if an earlier version of the app read it.
        """
        found: dict[str, dict] = {}
        for meta in self._db.get(include=["metadatas"])["metadatas"]:
            entry = found.setdefault(
                meta["filename"],
                {
                    "file_hash": meta["file_hash"],
                    "chunks": 0,
                    # Indexes made by earlier versions have no total.
                    "total": meta.get("total_chunks", 0),
                    "outdated": meta.get("version", 1) < INDEX_VERSION,
                },
            )
            entry["chunks"] += 1
        for entry in found.values():
            entry["ready"] = entry["chunks"] >= entry.pop("total")
        return dict(sorted(found.items()))

    def add(
        self, pdf: ParsedPDF, on_progress: Callable[[int, int], None] | None = None
    ) -> None:
        """Embed and store the chunks that are not stored yet.

        A failed request removes the whole document. An interruption that is not
        an Exception (a Streamlit rerun, Ctrl+C) keeps the finished batches, so
        the next call continues without paying for them again.
        """
        with self._lock:
            for name, info in self.documents().items():
                same_name = name == pdf.filename
                same_content = info["file_hash"] == pdf.file_hash
                if same_content and info["outdated"]:
                    self.delete(name)  # read it again, better
                elif not info["ready"]:
                    if same_name and same_content:
                        continue  # resume below
                    if same_name or same_content:
                        self.delete(name)  # abandoned attempt
                elif same_content:
                    raise DuplicateDocumentError(
                        f"{pdf.filename} is already indexed as {name}.", name
                    )
                elif same_name:
                    raise DocumentError(
                        f"A different file named {name} is already indexed. "
                        "Remove it first."
                    )
            stored = set(self._db.get(where={"filename": pdf.filename})["ids"])
            if stored - {chunk.id for chunk in pdf.chunks}:
                # The unfinished attempt read some pages differently.
                self.delete(pdf.filename)
                stored = set()
            total = len(pdf.chunks)
            todo = [
                Document(
                    id=chunk.id,
                    page_content=chunk.page_content,
                    metadata={
                        **chunk.metadata,
                        "total_chunks": total,
                        "version": INDEX_VERSION,
                    },
                )
                for chunk in pdf.chunks
                if chunk.id not in stored
            ]
            done = total - len(todo)
            self._embeddings.filename = pdf.filename
            try:
                for start in range(0, len(todo), BATCH_SIZE):
                    if on_progress:
                        on_progress(done, total)
                    batch = todo[start : start + BATCH_SIZE]
                    self._embeddings.sections = [
                        doc.metadata.get("section", "") for doc in batch
                    ]
                    self._db.add_documents(batch)
                    done += len(batch)
            except Exception:
                self.delete(pdf.filename)  # never leave a failed document behind
                raise

    def delete(self, filename: str) -> None:
        with self._lock:
            ids = self._db.get(where={"filename": filename})["ids"]
            if ids:
                self._db.delete(ids=ids)

    def free_name(self, filename: str, file_hash: str) -> str:
        """The filename, numbered if a different document already has it."""
        taken = self.documents()
        path, name, number = Path(filename), filename, 2
        while name in taken and taken[name]["file_hash"] != file_hash:
            name = f"{path.stem} ({number}){path.suffix}"
            number += 1
        return name

    def passages(self, file_hashes: list[str] | None = None) -> list[Document]:
        """Every chunk of the ready documents, or of those in `file_hashes`."""
        ready = {i["file_hash"] for i in self.documents().values() if i["ready"]}
        if file_hashes is not None:
            ready &= set(file_hashes)
        if not ready:
            return []
        rows = self._db.get(
            where={"file_hash": {"$in": sorted(ready)}},
            include=["metadatas", "documents"],
        )
        return [
            Document(id=id_, page_content=text, metadata=meta)
            for id_, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"])
        ]

    def search(
        self, query: str, k: int, file_hashes: list[str] | None = None
    ) -> list[tuple[Document, float]]:
        """Top-k chunks of ready documents, by cosine similarity (1.0 is closest).

        `file_hashes` limits the search to those documents; None searches all.
        """
        documents = self.documents().values()
        ready = [
            info["file_hash"]
            for info in documents
            if info["ready"]
            and (file_hashes is None or info["file_hash"] in file_hashes)
        ]
        if not ready:
            return []
        only_ready = None
        if len(ready) < len(documents):
            only_ready = {"file_hash": {"$in": ready}}
        results = self._db.similarity_search_with_score(query, k=k, filter=only_ready)
        return [(doc, 1.0 - distance) for doc, distance in results]
