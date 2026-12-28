"""PDF text extraction and page-bounded chunking."""

import hashlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS
from src.library import PDF_LOCK, Library, render
from src.quality import is_low_information, matches_text, repeated_images, why_look

VISION_WORKERS = 8


class DocumentError(Exception):
    pass


@dataclass
class ParsedPDF:
    filename: str
    file_hash: str
    chunks: list[Document]
    page_count: int
    empty_pages: list[int]
    # Pages whose text is unreliable and could not be read from an image either.
    poor_pages: list[int] = field(default_factory=list)


@dataclass
class Page:
    text: str
    quality: str = "text"  # or "vision", or "poor"
    reason: str | None = None  # why plain text is not enough


def _valid_unicode(text: str) -> str:
    """Replace unpaired surrogates, which cannot be encoded as UTF-8.

    A PDF with a faulty font map can produce them, and one is enough to make the
    embedding request fail with UnicodeEncodeError.
    """
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def extract_pages(data: bytes, filename: str) -> list[Page]:
    """Return every page, in order, with the reason plain text falls short."""
    if not data:
        raise DocumentError(f"{filename} is an empty file.")
    try:
        with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise DocumentError(f"{filename} is password-protected.")
            repeated = repeated_images(pdf)
            pages = []
            for page in pdf:
                text = _valid_unicode(page.get_text("text", sort=True)).strip()
                pages.append(Page(text, reason=why_look(page, text, repeated)))
            return pages
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"{filename} could not be read as a PDF.") from exc


def transcribe_pages(
    data: bytes,
    file_hash: str,
    pages: list[Page],
    transcribe: Callable[[bytes], str],
    library: Library | None = None,
    limit: int = 200,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    """Replace the text of pages that need it with a vision model's transcript.

    A page that fails keeps its extracted text. Transcripts are stored as they
    arrive, so nothing is paid for twice after an interruption.
    """
    wanted = [n for n, page in enumerate(pages, start=1) if page.reason]
    # Over the limit, the pages that are unusable as text go first.
    wanted.sort(key=lambda n: pages[n - 1].reason not in ("garbled", "no text"))
    todo = []
    for number in sorted(wanted[:limit]):
        page = pages[number - 1]
        stored = library.transcript(file_hash, number) if library else None
        if stored:
            page.text, page.quality = stored, "vision"
        else:
            todo.append(number)
    if not todo:
        return
    if on_progress:
        on_progress(0, len(todo))

    def read(number: int) -> str:
        with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as pdf:
            png = render(pdf[number - 1])
        return _valid_unicode(transcribe(png))

    pool = ThreadPoolExecutor(VISION_WORKERS)
    try:
        jobs = {pool.submit(read, number): number for number in todo}
        for done, job in enumerate(as_completed(jobs), start=1):
            number, page = jobs[job], pages[jobs[job] - 1]
            if job.exception() is None:
                transcript = job.result()
                if transcript and matches_text(transcript, page.text):
                    page.text, page.quality = transcript, "vision"
                    if library:
                        library.save_transcript(file_hash, number, transcript)
            if on_progress:
                on_progress(done, len(todo))
    finally:
        # Also reached when Streamlit stops the script half way.
        pool.shutdown(wait=False, cancel_futures=True)


def parse_pdf(
    data: bytes,
    filename: str,
    transcribe: Callable[[bytes], str] | None = None,
    library: Library | None = None,
    max_vision_pages: int = 200,
    on_progress: Callable[[int, int], None] | None = None,
) -> ParsedPDF:
    pages = extract_pages(data, filename)
    file_hash = hashlib.sha256(data).hexdigest()
    if transcribe:
        transcribe_pages(
            data, file_hash, pages, transcribe, library, max_vision_pages, on_progress
        )
    for page in pages:
        if page.reason == "garbled" and page.quality == "text":
            page.quality = "poor"
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks, empty_pages = [], []
    section = ""
    # Each page is split on its own, so a chunk always has exactly one page.
    for page_number, page in enumerate(pages, start=1):
        text = page.text
        if not text:
            empty_pages.append(page_number)
            continue
        low_info = is_low_information(text, first_page=page_number == 1)
        if low_info and page_number > 1:
            # Slides after a divider often do not name their topic themselves.
            section = " ".join(text.replace("#", " ").split())
        for index, piece in enumerate(splitter.split_text(text)):
            digest = hashlib.sha256(piece.encode()).hexdigest()[:8]
            chunks.append(
                Document(
                    id=f"{file_hash[:16]}-p{page_number}-c{index}-{digest}",
                    page_content=piece,
                    metadata={
                        "filename": filename,
                        "page": page_number,
                        "file_hash": file_hash,
                        "quality": page.quality,
                        "low_info": low_info,
                        "section": section,
                    },
                )
            )
    if not chunks:
        raise DocumentError(
            f"{filename} has no readable text. It may be a scan or photos. "
            "Try a version where you can select the text."
        )
    poor_pages = [n for n, page in enumerate(pages, start=1) if page.quality == "poor"]
    return ParsedPDF(
        filename, file_hash, chunks, len(pages), empty_pages, poor_pages
    )
