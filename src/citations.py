"""Turn [S1]-style labels in an answer into filename and page citations."""

import re

from langchain_core.documents import Document

_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_IMAGE = re.compile(r"!\[[^\]]*\](\([^)]*\)|\[[^\]]*\])")

SUPPLEMENT = "Beyond your PDFs"


def use_dollar_math(text: str) -> str:
    """Use $ delimiters, which Streamlit understands, for all LaTeX."""
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$${m.group(1)}$$", text, flags=re.S)
    return re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text)


def strip_images(text: str) -> str:
    """Drop images, so text planted in a PDF cannot make the browser load a
    remote address."""
    return _IMAGE.sub("", text).strip()


def resolve_citations(answer: str, docs: list[Document]) -> tuple[str, list[dict]]:
    """Return (answer with [1]-style markers, sources).

    Labels that do not match a retrieved chunk are removed, and so are labels on
    supplementary passages: those are by definition not from the documents.
    Chunks from the same file and page share one number.
    """
    by_label = {f"S{i}": doc for i, doc in enumerate(docs, start=1)}
    hashes = {d.metadata["filename"]: d.metadata["file_hash"] for d in docs}
    numbers: dict[tuple[str, int], int] = {}

    def number_for(label: str) -> int | None:
        doc = by_label.get(label)
        if doc is None:
            return None
        key = (doc.metadata["filename"], doc.metadata["page"])
        return numbers.setdefault(key, len(numbers) + 1)

    def replace(match: re.Match) -> str:
        found = [number_for(label) for label in re.findall(r"S\d+", match.group(1))]
        return "".join(f"[{n}]" for n in dict.fromkeys(found) if n)

    lines, supplement = [], False
    for line in strip_images(answer).splitlines():
        quoted = line.lstrip().startswith(">")
        supplement = quoted and (supplement or SUPPLEMENT in line)
        lines.append(_GROUP.sub("" if supplement else replace, line))
    text = "\n".join(lines).strip()
    sources = [
        {
            "number": n,
            "filename": filename,
            "page": page,
            "file_hash": hashes[filename],
        }
        for (filename, page), n in numbers.items()
    ]
    return text, sources
