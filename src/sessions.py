"""Study sessions: a conversation plus the PDFs it uses, one JSON file each."""

import json
import os
import time
import uuid
from pathlib import Path

TITLE_LENGTH = 40


def new_session() -> dict:
    """A blank session. It is only stored once it has a question."""
    return {
        "id": uuid.uuid4().hex,
        "title": "",
        "updated": 0.0,
        "documents": [],  # file hashes
        "messages": [],
    }


def make_title(question: str) -> str:
    text = " ".join(question.split())
    if len(text) <= TITLE_LENGTH:
        return text
    return text[:TITLE_LENGTH].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


class SessionStore:
    def __init__(self, data_dir: Path):
        self._dir = data_dir / "sessions"
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}.json"

    def load(self, session_id: str) -> dict | None:
        try:
            session = json.loads(self._path(session_id).read_text("utf-8"))
        except (OSError, ValueError):
            return None  # deleted, or damaged
        if not isinstance(session, dict) or not new_session().keys() <= session.keys():
            return None
        return session

    def list(self) -> list[dict]:
        """Every readable session, most recently used first."""
        found = [self.load(path.stem) for path in self._dir.glob("*.json")]
        return sorted(
            (session for session in found if session),
            key=lambda session: session["updated"],
            reverse=True,
        )

    def save(self, session: dict) -> None:
        # Write a copy and swap it in, so a crash cannot leave half a file.
        path = self._path(session["id"])
        partial = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        partial.write_text(json.dumps(session, ensure_ascii=False), "utf-8")
        os.replace(partial, path)

    def add_message(self, session: dict, message: dict) -> None:
        session["messages"].append(message)
        session["updated"] = time.time()
        self.save(session)

    def delete(self, session_id: str) -> None:
        self._path(session_id).unlink(missing_ok=True)
