"""Choose the passages an answer is written from.

semantic + keyword search -> merge -> rerank (optional) -> drop repeats
-> top k -> add neighboring slides -> fit the token budget
"""

import math
import re
from collections import Counter

from langchain_core.documents import Document

CANDIDATES = 24
RRF_K = 60  # usual constant for reciprocal rank fusion
REPEAT = 0.9  # share of a passage's words that another passage also has
SAME_TITLE = 0.6
CONTEXT_TOKENS = 6000

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how in is it its of on or that "
    "the their this to was we what when which why with you explain describe".split()
)

Scored = list[tuple[Document, float]]


def tokens(text: str) -> list[str]:
    """Words for keyword matching: no LaTeX commands, plurals or stopwords."""
    words = re.findall(r"[a-z0-9]+", re.sub(r"\\[a-zA-Z]+", " ", text.lower()))
    stems = (w[:-1] if len(w) > 3 and w[-1] == "s" and w[-2] != "s" else w for w in words)
    return [w for w in stems if w not in _STOPWORDS]


def keyword_rank(query: str, docs: list[Document], k: int) -> list[Document]:
    """The best k documents by BM25; documents without a query word are left out."""
    counts = [
        Counter(tokens(f"{doc.metadata.get('section', '')}\n{doc.page_content}"))
        for doc in docs
    ]
    if not counts:
        return []
    average = sum(c.total() for c in counts) / len(counts) or 1
    scores = [0.0] * len(docs)
    for word in set(tokens(query)):
        having = sum(word in c for c in counts)
        weight = math.log(1 + (len(docs) - having + 0.5) / (having + 0.5))
        for i, c in enumerate(counts):
            tf = c[word]
            scores[i] += weight * tf * 2.5 / (
                tf + 1.5 * (0.25 + 0.75 * c.total() / average)
            )
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [docs[i] for i in order[:k] if scores[i] > 0]


def fuse(*rankings: list[Document]) -> list[Document]:
    """Reciprocal rank fusion: high in either list is good, in both is better."""
    scores, docs = Counter(), {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.id] += 1 / (RRF_K + rank)
            docs[doc.id] = doc
    return [docs[i] for i, _ in scores.most_common()]


def _title(doc: Document) -> set[str]:
    first = next((ln for ln in doc.page_content.splitlines() if ln.strip()), "")
    return set(tokens(first))


def _repeats(doc: Document, other: Document) -> bool:
    """Whether `other` already says what `doc` says.

    Formulas share most of their symbols, so the title must be covered as well:
    the slides deriving a mean and a variance are not repeats.
    """
    words, others = set(tokens(doc.page_content)), set(tokens(other.page_content))
    if not words:
        return doc.page_content == other.page_content
    return _title(doc) <= others and len(words & others) >= REPEAT * len(words)


def drop_repeats(docs: list[Document]) -> list[Document]:
    """Of passages that say the same, as in step-by-step slides, keep the fullest."""
    kept: list[Document] = []
    for doc in docs:
        for i, other in enumerate(kept):
            if _repeats(doc, other):
                break
            if _repeats(other, doc):
                kept[i] = doc
                break
        else:
            kept.append(doc)
    return kept


def _continues(a: Document, b: Document) -> bool:
    one, two = _title(a), _title(b)
    return bool(one and two) and len(one & two) / len(one | two) >= SAME_TITLE


def add_neighbors(chosen: list[Document], corpus: list[Document]) -> list[Document]:
    """Add slides next to the chosen ones that continue the same explanation.

    A neighbor continues it if it has nearly the same title. Both neighbors of
    the best match are added in any case.
    """
    by_page: dict[tuple, list[Document]] = {}
    for doc in corpus:
        key = (doc.metadata["file_hash"], doc.metadata["page"])
        by_page.setdefault(key, []).append(doc)
    result, seen = list(chosen), {doc.id for doc in chosen}
    for rank, doc in enumerate(chosen):
        for step in (1, -1):
            key = (doc.metadata["file_hash"], doc.metadata["page"] + step)
            for neighbor in by_page.get(key, []):
                if neighbor.id not in seen and (rank == 0 or _continues(doc, neighbor)):
                    seen.add(neighbor.id)
                    result.append(neighbor)
    return result


def fit_budget(docs: list[Document], limit: int = CONTEXT_TOKENS) -> list[Document]:
    kept, used = [], 0
    for doc in docs:
        size = len(doc.page_content) // 3  # LaTeX has about 3 characters a token
        if kept and used + size > limit:
            continue
        kept.append(doc)
        used += size
    return kept


def retrieve(
    store, query: str, top_k: int, file_hashes: list[str] | None = None, rerank=None
) -> Scored:
    """Passages for the query, best first, each with its cosine similarity.

    `rerank(query, docs)` may return the documents in a better order.
    """
    corpus = store.passages(file_hashes)
    if not corpus:
        return []
    informative = [d for d in corpus if not d.metadata.get("low_info")] or corpus
    allowed = {doc.id for doc in informative}
    similar = store.search(query, max(CANDIDATES * 2, 50), file_hashes)
    score = {doc.id: s for doc, s in similar}
    semantic = [doc for doc, _ in similar if doc.id in allowed][:CANDIDATES]
    merged = fuse(semantic, keyword_rank(query, informative, CANDIDATES))
    if rerank:
        merged = rerank(query, merged[:CANDIDATES])
    chosen = drop_repeats(merged[: top_k * 2])[:top_k]
    chosen = drop_repeats(add_neighbors(chosen, informative))
    # A keyword-only match below the similarity results has no score of its own.
    return [(doc, score.get(doc.id, 0.0)) for doc in fit_budget(chosen)]
