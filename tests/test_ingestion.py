import pymupdf
import pytest

from src.library import Library
from src.quality import is_low_information, why_look
from src.ingestion import DocumentError, parse_pdf
from tests.conftest import make_pdf, make_surrogate_pdf


def test_metadata_and_empty_pages():
    pdf = parse_pdf(make_pdf("Alpha topic", "", "Gamma topic"), "notes.pdf")
    assert [c.metadata["page"] for c in pdf.chunks] == [1, 3]
    assert {c.metadata["filename"] for c in pdf.chunks} == {"notes.pdf"}
    assert pdf.page_count == 3
    assert pdf.empty_pages == [2]


def test_long_pages_split_without_crossing_pages(monkeypatch):
    monkeypatch.setattr("src.ingestion.CHUNK_TOKENS", 400)
    first, second = "apple " * 700, "banana " * 700
    pdf = parse_pdf(make_pdf(first, second), "long.pdf")
    assert len(pdf.chunks) > 2
    for chunk in pdf.chunks:
        word = "apple" if chunk.metadata["page"] == 1 else "banana"
        assert set(chunk.page_content.split()) == {word}
    assert len({c.id for c in pdf.chunks}) == len(pdf.chunks)


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "empty file"),
        (b"not a pdf at all", "could not be read"),
        (make_pdf("", ""), "no readable text"),
        (
            make_pdf("secret", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x"),
            "password-protected",
        ),
    ],
)
def test_bad_documents(data, message):
    with pytest.raises(DocumentError, match=message):
        parse_pdf(data, "bad.pdf")


def test_unpaired_surrogates_are_replaced():
    pdf = parse_pdf(make_surrogate_pdf("heat ~ energy"), "a.pdf")
    text = pdf.chunks[0].page_content
    assert text == "heat \ufffd energy"
    text.encode("utf-8")


class Transcriber:
    def __init__(self, text="# Likelihood of the model given data\n$$\\theta$$", error=None):
        self.text, self.error, self.calls = text, error, 0

    def __call__(self, png):
        assert png.startswith(b"\x89PNG")
        self.calls += 1
        if self.error:
            raise self.error
        return self.text


@pytest.fixture
def looks_garbled(monkeypatch):
    monkeypatch.setattr("src.ingestion.why_look", lambda *a: "garbled")


def test_unreadable_page_is_transcribed_once(looks_garbled, tmp_path):
    library, read, progress = Library(tmp_path), Transcriber(), []
    data = make_pdf("Likelihood of the model given data ! # $")
    pdf = parse_pdf(
        data, "a.pdf", read, library, on_progress=lambda *a: progress.append(a)
    )
    assert "theta" in pdf.chunks[0].page_content and pdf.poor_pages == []
    assert pdf.chunks[0].metadata["quality"] == "vision"
    assert progress == [(0, 1), (1, 1)]
    parse_pdf(data, "a.pdf", read, library)
    assert read.calls == 1  # the stored transcript was used


@pytest.mark.parametrize(
    "read",
    [
        Transcriber(error=RuntimeError("down")),
        Transcriber("A completely different page about cooking pasta"),
        None,
    ],
)
def test_failed_transcription_keeps_text_and_is_reported(looks_garbled, read):
    text = "Likelihood formula describing several gaussian mixture components together"
    pdf = parse_pdf(make_pdf(text), "a.pdf", read)
    assert "gaussian" in pdf.chunks[0].page_content
    assert pdf.poor_pages == [1] and pdf.chunks[0].metadata["quality"] == "poor"


def test_vision_page_limit_puts_unreadable_pages_first(monkeypatch):
    reasons = iter(["picture", "garbled", "picture"])
    monkeypatch.setattr("src.ingestion.why_look", lambda *a: next(reasons))
    pdf = parse_pdf(make_pdf("one", "two", "three"), "a.pdf", Transcriber(), max_vision_pages=1)
    assert [c.metadata["quality"] for c in pdf.chunks] == ["text", "vision", "text"]


def test_plain_pages_are_not_sent_to_the_vision_model():
    read = Transcriber()
    parse_pdf(make_pdf("Photosynthesis turns light into energy - 5% of it."), "a.pdf", read)
    assert read.calls == 0


def test_picture_and_formula_pages_are_recognized():
    with pymupdf.open() as pdf:
        for _ in range(3):
            pdf.new_page().insert_text((72, 72), "A plot")
        noise = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 9, 9), False)
        noise.clear_with(90)
        pdf[0].insert_image((100, 100, 400, 400), pixmap=noise)
        assert why_look(pdf[0], "A plot", set()) == "picture"
        assert why_look(pdf[1], "A plot", set()) is None
        assert why_look(pdf[2], "\u2211 \u2202 \u2207", set()) == "formula"
        assert why_look(pdf[2], "\ufffd\ufffd\ufffd", set()) == "garbled"


@pytest.mark.parametrize(
    "text, low",
    [
        ("Expectation Maximization\n for GMMs", True),
        ("Issue?", True),
        ("Photosynthesis turns light into energy.", False),
        ("Goals\n- learn", False),
        ("# Loss\n$$x$$", False),
        ("# Plot\nFigure: a curve", False),
    ],
)
def test_low_information_pages(text, low):
    assert is_low_information(text) is low


def test_slides_know_their_section():
    pdf = parse_pdf(make_pdf("Cover", "Entropy", "It measures surprise."), "a.pdf")
    assert [c.metadata["section"] for c in pdf.chunks] == ["", "Entropy", "Entropy"]
