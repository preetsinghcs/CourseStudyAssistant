"""Original PDFs and page transcripts, kept so pages can be shown and reused."""

import os
import shutil
import threading
import uuid
from pathlib import Path

import pymupdf

# Raise this when the transcription prompt changes, so old results are not reused.
TRANSCRIPT_VERSION = 1
# PyMuPDF must not be used from two threads at once.
PDF_LOCK = threading.RLock()


def render(page: pymupdf.Page, longest_side: int = 1400) -> bytes:
    zoom = longest_side / max(page.rect.width, page.rect.height, 1)
    return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")


class Library:
    def __init__(self, data_dir: Path):
        self._dir = data_dir / "library"

    def _write(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        partial.write_bytes(data)
        os.replace(partial, path)

    def _pdf(self, file_hash: str) -> Path:
        return self._dir / file_hash / "original.pdf"

    def save(self, file_hash: str, data: bytes) -> None:
        if not self._pdf(file_hash).exists():
            self._write(self._pdf(file_hash), data)

    def page_image(self, file_hash: str, page: int) -> bytes | None:
        """The page as a PNG, or None if the original is not stored."""
        try:
            with PDF_LOCK, pymupdf.open(self._pdf(file_hash)) as pdf:
                return render(pdf[page - 1])
        except (RuntimeError, OSError, IndexError):
            return None

    def _transcript(self, file_hash: str, page: int) -> Path:
        return self._dir / file_hash / f"v{TRANSCRIPT_VERSION}-page{page}.md"

    def transcript(self, file_hash: str, page: int) -> str | None:
        try:
            return self._transcript(file_hash, page).read_text("utf-8")
        except OSError:
            return None

    def save_transcript(self, file_hash: str, page: int, text: str) -> None:
        self._write(self._transcript(file_hash, page), text.encode())

    def delete(self, file_hash: str) -> None:
        if file_hash:
            shutil.rmtree(self._dir / file_hash, ignore_errors=True)
