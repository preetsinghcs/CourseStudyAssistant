"""Decide which PDF pages plain text extraction cannot be trusted with."""

import re
from collections import Counter

import pymupdf

# Symbols that only appear in formulas. A minus sign alone does not count.
_MATH = re.compile("[\U0001d400-\U0001d7ff\u2200-\u2211\u2213-\u22ff\u2320-\u23b3]")
# Some PDFs label formula glyphs with the wrong characters, so that a theta is
# read as a quotation mark. These are the characters such formulas turn into.
_WRONG = re.compile(r"[!\"#$%&']")
_UNREADABLE = re.compile("[\ufffd\ue000-\uefff]")

IMAGE_SHARE = 0.04  # of the page area
MANY_DRAWINGS = 40


def repeated_images(pdf: pymupdf.Document) -> set[bytes]:
    """Images on many pages: logos and backgrounds, not content."""
    counts = Counter(
        digest
        for page in pdf
        for digest in {i["digest"] for i in page.get_image_info(hashes=True)}
    )
    limit = max(3, 0.4 * len(pdf))
    return {digest for digest, count in counts.items() if count > limit}


def _math_font_text(page: pymupdf.Page) -> str:
    blocks = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]
    text = "".join(
        span["text"]
        for block in blocks
        for line in block.get("lines", [])
        for span in line["spans"]
        if "math" in span["font"].lower()
    )
    return "".join(text.split())


def is_garbled(page: pymupdf.Page, text: str) -> bool:
    if len(_UNREADABLE.findall(text)) >= 3:
        return True
    formula = _math_font_text(page)
    return len(formula) > 2 and len(_WRONG.findall(formula)) / len(formula) > 0.08


def why_look(page: pymupdf.Page, text: str, repeated: set[bytes]) -> str | None:
    """Why the page needs a vision model, or None if its text is enough."""
    if is_garbled(page, text):
        return "garbled"
    images = [
        i for i in page.get_image_info(hashes=True) if i["digest"] not in repeated
    ]
    drawings = page.get_cdrawings()
    if not text:
        return "no text" if images or drawings else None
    # Extraction flattens fractions and exponents even if every symbol is right.
    if len(_MATH.findall(text)) >= 3 or len(_math_font_text(page)) > 4:
        return "formula"
    area = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in images)
    if area / abs(page.rect) > IMAGE_SHARE or len(drawings) > MANY_DRAWINGS:
        return "picture"
    return None


def is_low_information(text: str, first_page: bool = False) -> bool:
    """True for cover, title-only and section-divider pages."""
    if "$" in text or "Figure:" in text or _MATH.search(text):
        return False
    if re.search(r"^\s*([-•*▪]|\d+[.)])\s", text, re.M):  # a list
        return False
    if re.search(r"\w[.!;]\s*$", text, re.M) and not first_page:  # a sentence
        return False
    return len(re.findall(r"\w+", text)) <= (30 if first_page else 12)


def matches_text(transcript: str, text: str) -> bool:
    """Whether a transcript has the ordinary words extraction found on the page."""
    words = set(re.findall(r"[a-z]{4,}", text.lower()))
    if len(words) < 6:
        return True  # too little to compare
    found = set(re.findall(r"[a-z]{4,}", transcript.lower()))
    return len(words & found) / len(words) >= 0.5
