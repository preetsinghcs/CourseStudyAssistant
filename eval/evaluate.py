"""Compare answers with and without course PDFs on the same questions.

    python -m eval.evaluate --pdf-dir path/to/pdfs
    python -m eval.evaluate --retrieval-only

Systems: `none` (no PDFs), `tutor` (the app's default), `strict` (PDFs only).
"""

import argparse
import base64
import json
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import BaseModel, Field

from src import models
from src.backend import Backend
from src.config import ConfigError, load_settings
from src.ingestion import DocumentError
from src.models import ModelRequestError
from src.prompts import GROUNDING_JUDGE_PROMPT, QUALITY_JUDGE_PROMPT

HERE = Path(__file__).resolve().parent
SYSTEMS = ("none", "tutor", "strict")
DEFAULT_JUDGE = "anthropic/claude-sonnet-5.6"


class Quality(BaseModel):
    errors: list[str] = Field(description="Factual or mathematical errors, if any")
    correctness: int = Field(description="1 (wrong) to 5 (no errors)")
    points_covered: list[bool] = Field(description="One per key point, in order")
    teaching: int = Field(description="1 (unhelpful) to 5 (excellent explanation)")


class Grounding(BaseModel):
    unsupported: list[str] = Field(description="Cited claims the pages do not support")
    cited_claims: int = Field(description="How many claims carry a citation")
    supported_claims: int = Field(description="How many of those the pages support")
    unmarked_claims: int = Field(
        description="Substantive claims neither supported by the pages nor marked "
        "as going beyond them"
    )


class Meter(BaseCallbackHandler):
    """Add up what OpenRouter reports for each chat request."""

    def __init__(self):
        self.cost, self.calls, self._lock = 0.0, 0, threading.Lock()

    def on_llm_end(self, response, **kwargs):
        usage = (response.llm_output or {}).get("token_usage") or {}
        with self._lock:
            self.calls += 1
            self.cost += usage.get("cost") or 0.0


def first_hit_rank(results, expected: list[dict]) -> int | None:
    """Rank (from 1) of the first retrieved chunk on an expected page."""
    wanted = {(e["file"], e["page"]) for e in expected}
    for rank, (doc, _) in enumerate(results, start=1):
        if (doc.metadata["filename"], doc.metadata["page"]) in wanted:
            return rank
    return None


def page_recall(results, expected: list[dict]) -> float:
    """Share of the expected pages that were retrieved."""
    wanted = {(e["file"], e["page"]) for e in expected}
    found = {(d.metadata["filename"], d.metadata["page"]) for d, _ in results}
    return len(wanted & found) / len(wanted)


def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"{path} not found. Copy eval/questions.example.jsonl and edit it.")
    cases = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            case["question"], case["answerable"]
            if case["answerable"]:
                [(e["file"], e["page"]) for e in case["expected"]][0]
        except (ValueError, KeyError, IndexError, TypeError):
            sys.exit(f"{path}, line {number}: invalid test case.")
        cases.append(case)
    if not cases:
        sys.exit(f"{path} has no test cases.")
    return cases


def mean(values, digits=3) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), digits) if values else None


def summarize(rows: list[dict]) -> dict:
    """Scores for one system. Metrics that do not apply are None."""
    rows = [r for r in rows if "error" not in r]
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    cited = sum(r.get("cited_claims", 0) for r in rows)
    ranked = [r for r in yes if "rank" in r]
    seconds = [r["total_seconds"] for r in rows if "total_seconds" in r]
    return {
        "correctness_1to5": mean((r.get("correctness") for r in yes), 2),
        "completeness": mean(r.get("completeness") for r in yes),
        "teaching_1to5": mean((r.get("teaching") for r in yes), 2),
        "citation_accuracy": (
            round(sum(r.get("supported_claims", 0) for r in rows) / cited, 3)
            if cited else None
        ),
        "cited_claims": cited,
        "unmarked_claims_per_answer": mean((r.get("unmarked_claims") for r in yes), 2),
        "answers_from_pdfs": mean(r["grounded"] for r in yes if "grounded" in r),
        "off_topic_not_cited": mean(not r["grounded"] for r in no if "grounded" in r),
        "hit_rate": mean(r["rank"] is not None for r in ranked),
        "mrr": mean(1 / r["rank"] if r["rank"] else 0 for r in ranked),
        "page_recall": mean(r["page_recall"] for r in ranked),
        "chunks_retrieved": mean((r.get("retrieved") for r in ranked), 1),
        "median_retrieval_s": (
            round(statistics.median(r["retrieval_seconds"] for r in ranked), 2)
            if ranked else None
        ),
        "median_total_s": round(statistics.median(seconds), 2) if seconds else None,
        "words": mean((r.get("words") for r in yes), 0),
        "cost_per_answer_usd": mean((r.get("cost") for r in rows), 6),
        # For tuning MIN_SIMILARITY:
        "lowest_top_score_answerable": min((r["top_score"] for r in ranked), default=None),
        "highest_top_score_off_topic": max(
            (r["top_score"] for r in no if "top_score" in r), default=None
        ),
        "questions": len(rows),
    }


def retrieval_scores(case: dict, results, seconds: float) -> dict:
    scores = {
        "retrieval_seconds": seconds,
        "retrieved": len(results),
        "top_score": round(max((s for _, s in results), default=0.0), 3),
        "pages": [[d.metadata["filename"], d.metadata["page"]] for d, _ in results],
    }
    if case["answerable"]:
        scores["rank"] = first_hit_rank(results, case["expected"])
        scores["page_recall"] = page_recall(results, case["expected"])
    return scores


def judge_quality(judge, case: dict, answer: str) -> dict:
    """Graded without saying which system wrote the answer."""
    points = case.get("key_points") or []
    listed = "\n".join(f"{i}. {p}" for i, p in enumerate(points, start=1))
    # Citation markers would give the system away.
    plain = re.sub(r"(\[\d+\])+", "", answer)
    verdict = judge.with_structured_output(Quality, method="json_schema", strict=True).invoke(
        [
            ("system", QUALITY_JUDGE_PROMPT),
            (
                "human",
                f"Question: {case['question']}\n\nKey points:\n{listed}\n\n"
                f"Answer:\n{plain}",
            ),
        ]
    )
    covered = verdict.points_covered[: len(points)]
    return {
        "correctness": verdict.correctness,
        "completeness": sum(covered) / len(points) if points else None,
        "teaching": verdict.teaching,
        "mistakes": verdict.errors,
    }


def judge_grounding(judge, backend: Backend, answer: str, sources: list[dict]) -> dict:
    """Check citations against images of the pages, not our extracted text."""
    content = [{"type": "text", "text": f"Answer:\n{answer}\n\nCited pages:"}]
    for source in sources:
        png = backend.page_image(source["filename"], source["page"])
        content += [
            {"type": "text", "text": f"[{source['number']}]"},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(png).decode()
                },
            },
        ]
    verdict = judge.with_structured_output(
        Grounding, method="json_schema", strict=True
    ).invoke([("system", GROUNDING_JUDGE_PROMPT), HumanMessage(content=content)])
    return {
        "cited_claims": verdict.cited_claims,
        "supported_claims": min(verdict.supported_claims, verdict.cited_claims),
        "unmarked_claims": verdict.unmarked_claims,
        "unsupported": verdict.unsupported,
    }


def run_case(case, system, backend, judge) -> dict:
    row = {
        "system": system,
        "question": case["question"],
        "answerable": case["answerable"],
    }
    meter = Meter()
    try:
        out = backend.ask(
            case["question"],
            file_hashes=[] if system == "none" else None,
            strict=system == "strict",
            callbacks=[meter],
        )
        row.update(
            answer=out["answer"],
            answered=out["answered"],
            words=len(out["answer"].split()),
            total_seconds=out["total_seconds"],
            cost=meter.cost,
        )
        if system != "none":
            row["grounded"] = bool(out["sources"])
            row.update(retrieval_scores(case, out["results"], out["retrieval_seconds"]))
        if case["answerable"]:
            row.update(judge_quality(judge, case, out["answer"]))
        if out["sources"]:
            row.update(judge_grounding(judge, backend, out["answer"], out["sources"]))
    except Exception as exc:
        row["error"] = models.describe_error(exc) if not isinstance(
            exc, ModelRequestError
        ) else str(exc)
    return row


def show_table(summaries: dict[str, dict]) -> None:
    names = list(summaries)
    print(f"{'':30}" + "".join(f"{name:>12}" for name in names))
    for metric in summaries[names[0]]:
        values = [summaries[name][metric] for name in names]
        if any(v is not None for v in values):
            cells = "".join(f"{'-' if v is None else v:>12}" for v in values)
            print(f"{metric:30}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument("--pdf-dir", type=Path, help="add these PDFs first")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument(
        "--judge-rpm", type=int, default=18,
        help="judge requests per minute; new OpenRouter accounts are limited to 20",
    )
    parser.add_argument(
        "--retry-failed", action="store_true",
        help="keep the results in --output and only run what failed or is missing",
    )
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    systems = args.systems.split(",")
    if unknown := set(systems) - set(SYSTEMS):
        parser.error(f"unknown systems: {', '.join(sorted(unknown))}")

    cases = load_cases(args.questions)
    try:
        settings = load_settings()
    except ConfigError as exc:
        sys.exit(str(exc))
    backend = Backend(settings)
    if args.pdf_dir:
        for path in sorted(args.pdf_dir.glob("*.[pP][dD][fF]")):
            try:
                start = time.perf_counter()
                backend.add_pdf(path.read_bytes(), path.name)
                print(f"Added {path.name} in {time.perf_counter() - start:.1f}s")
            except (DocumentError, ModelRequestError) as exc:
                print(f"Skipped: {exc}")

    stored = backend.store.documents()
    missing = {e["file"] for c in cases for e in c.get("expected", [])} - set(stored)
    if missing:
        sys.exit(f"Add these files first (--pdf-dir): {', '.join(sorted(missing))}")

    if args.retrieval_only:
        rows = []
        for case in cases:
            start = time.perf_counter()
            results = backend.retrieve(case["question"])
            seconds = time.perf_counter() - start
            rows.append(
                {"system": "retrieval", "question": case["question"],
                 "answerable": case["answerable"]}
                | retrieval_scores(case, results, seconds)
            )
        systems = ["retrieval"]
    else:
        judge = models.chat_model(settings, args.judge_model)
        spent = Meter()
        judge.callbacks = [spent]
        judge.rate_limiter = InMemoryRateLimiter(
            requests_per_second=args.judge_rpm / 60, max_bucket_size=2
        )
        jobs = [(case, system) for system in systems for case in cases]
        kept = []
        if args.retry_failed and args.output.exists():
            old = json.loads(args.output.read_text("utf-8"))["rows"]
            kept = [row for row in old if "error" not in row]
            done = {(row["question"], row["system"]) for row in kept}
            jobs = [j for j in jobs if (j[0]["question"], j[1]) not in done]
        partial = args.output.with_suffix(".partial.jsonl")
        with ThreadPoolExecutor(args.parallel) as pool, partial.open("w") as saved:
            running = [pool.submit(run_case, *job, backend, judge) for job in jobs]
            for job in as_completed(running):
                # Kept if the run is stopped: these answers cost money.
                saved.write(json.dumps(job.result(), ensure_ascii=False) + "\n")
                saved.flush()
            rows = kept + [job.result() for job in running]
        partial.unlink()
        print(f"Judging cost: ${spent.cost:.3f}")

    summaries = {s: summarize([r for r in rows if r["system"] == s]) for s in systems}
    show_table(summaries)
    failed = [r for r in rows if "error" in r]
    for row in failed:
        print(f"ERROR ({row['system']}) {row['question']}: {row['error']}")
    report = {"judge": args.judge_model, "summary": summaries, "rows": rows}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    print(f"Details: {args.output}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
