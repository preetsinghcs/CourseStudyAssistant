# Course Study Assistant

Ask study questions, and optionally add your course PDFs (slides, study guides,
notes) to get answers from them with document and page citations.

## Setup

Requires Python 3.12 and an [OpenRouter](https://openrouter.ai) account with credits.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Create a key at <https://openrouter.ai/keys>, then open `.env` and set:

```
OPENROUTER_API_KEY=your-key-here
```

## Run

```bash
streamlit run app.py
```

Open <http://localhost:8501>, and ask a question. That starts a study
session, which is saved in the left sidebar. Without PDFs you get a general answer
from the model. To get answers from your course material instead, click
**+ Add PDFs** next to the question box. A session with PDFs answers from
those PDFs and marks anything it adds as "Beyond your PDFs"; turn on
**Only use my PDFs** to leave such additions out. Untick the PDFs to go back to
general answers, or tick a PDF you added before to reuse it in another session.
Click a page under an answer to see the original. A failed file has a **Try again** button. Restart the app after editing `.env`. The first
indexing run downloads a small tokenizer file, so it needs internet access.

PDFs added before this version still work, but add them again to get readable
formulas and page previews.

## How it works

```
PDF page -> text, or a vision model's transcript if the text is not good enough
         -> chunks (never crossing a page) -> embeddings -> ChromaDB
question -> rewrite follow-up -> semantic + keyword search -> drop repeats
         -> add neighboring slides -> answer with checked citations
question without PDFs -> general answer
```

| File | Responsibility |
|---|---|
| `app.py` | Streamlit interface |
| `src/backend.py` | Connects the parts for the app and the evaluation |
| `src/ingestion.py` | Read PDFs and split pages into chunks |
| `src/quality.py` | Find pages with broken text, formulas or pictures, and title slides |
| `src/library.py` | Keep original PDFs and page transcripts |
| `src/retrieval.py` | Choose the passages for a question |
| `src/vectorstore.py` | Store, search and delete chunks |
| `src/sessions.py` | Save and load study sessions |
| `src/graph.py` | LangGraph workflow |
| `src/citations.py` | Map source labels to filenames and pages |
| `src/models.py` | OpenRouter clients and error messages |
| `src/config.py` | Settings |
| `eval/evaluate.py` | Compare answers with and without PDFs |

- **Formulas:** some PDFs, such as PowerPoint exports from a Mac, store the wrong
  characters for formula symbols, so no text extraction can read them. Pages with
  such text, with formulas, or with sizable pictures are read from an image by a
  vision model instead. A transcript that does not match the page's ordinary words
  is rejected.
- **Retrieval:** title and divider slides are skipped, but their text is attached to
  the slides after them.
- **Citations:** labels that match no retrieved page are removed, and so are labels
  inside "Beyond your PDFs". This cannot prove that a cited page supports the
  claim; the evaluation measures that.
- **Only use my PDFs:** declines if nothing relevant is found, if the model finds the
  pages insufficient, or if the answer cites none of them.

## Settings

Optional, in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `TOP_K` | 6 | Passages per question, before neighboring slides |
| `RERANK` | off | Let the chat model reorder results; adds about 1.6 seconds |
| `MIN_SIMILARITY` | 0.2 | Below this, the PDFs are taken not to cover the question |
| `VISION` | on | Read difficult pages from an image |
| `VISION_MODEL` | same as `CHAT_MODEL` | Model for those pages |
| `MAX_VISION_PAGES` | 200 | Limit per PDF |
| `DEBUG_SOURCES` | off | Show the raw retrieved passages under each answer |

## Tests

```bash
python -m pytest                                      # offline, no API key needed
RUN_LIVE_TESTS=1 python -m pytest tests/test_live.py  # uses OpenRouter credits
```

## Evaluation

```bash
cp eval/questions.example.jsonl eval/questions.jsonl   # then edit it
python -m eval.evaluate --pdf-dir /path/to/your/pdfs
python -m eval.evaluate --retry-failed                 # only what failed
python -m eval.evaluate --retrieval-only               # almost free
```

It asks the same questions of three systems: `none` (no PDFs), `tutor` (the default)
and `strict` ("Only use my PDFs"). `file` is the PDF's filename and `page` its
position in the PDF (first page = 1). `key_points` are what a full answer must say.

| Metric | Meaning |
|---|---|
| `correctness_1to5`, `teaching_1to5` | Judge's grades, given without naming the system |
| `completeness` | Share of the key points covered |
| `citation_accuracy` | Share of cited claims that images of the cited pages support |
| `unmarked_claims_per_answer` | Claims from outside the PDFs not marked as such |
| `off_topic_not_cited` | Share of off-topic questions answered without citing the PDFs |
| `hit_rate`, `mrr`, `page_recall` | Whether, how high, and how completely the expected pages were found |
| `median_*_s`, `cost_per_answer_usd` | Speed and OpenRouter's reported chat cost |

The judge is a stronger model than the one answering (`--judge-model`) and costs far
more than the answers: a full run of 20 questions is about one dollar. Read its reasons in
`eval/results.json` before trusting small differences.

## Privacy and limits

- Document text, page images and questions are sent to OpenRouter and its model
  providers. Check that your course allows this for its materials.
- PDFs, extracted text and study sessions are stored unencrypted in `data/`. Deleting a
  PDF under **+ Add PDFs** removes it and its text, but sessions keep the passages
  quoted in their answers until you delete them. Delete `data/` to erase
  everything.
- `.gitignore` excludes `.env`, PDFs, `data/` and your evaluation files. It does
  not cover course material saved in other formats or force-added with `git add -f`.
- There is no login. The app only accepts connections from your computer.
- With `VISION=0`, scanned pages and text inside images are not searchable.
- Changing `EMBEDDING_MODEL` starts a separate, empty index.
- A citation shows which retrieved page the model relied on. Check important
  answers against that page.
