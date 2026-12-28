"""Streamlit interface. All RAG logic lives in src/."""

import hashlib
import re

import streamlit as st

from src.backend import Backend
from src.config import ConfigError, load_settings
from src.graph import NotIndexedError
from src.ingestion import DocumentError
from src.models import ModelRequestError
from src.sessions import SessionStore, make_title, new_session

st.set_page_config(page_title="Course Study Assistant", page_icon="📚")


@st.cache_resource
def load_backend(settings):
    return Backend(settings), SessionStore(settings.data_dir)


def escape(text: str) -> str:
    """Show filenames and questions literally inside Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>~$:-])", r"\\\1", text)


# --- Sessions ---------------------------------------------------------------


def open_session(session_id: str | None) -> None:
    """Switch to a stored session, or to a blank one."""
    st.session_state.session_id = session_id
    if session_id is None:
        st.session_state.draft = new_session()


def current_session(sessions) -> dict:
    """The open session. A new one stays a draft until its first question."""
    state = st.session_state
    if state.session_id:
        session = sessions.load(state.session_id)
        if session:
            return session
        open_session(None)  # deleted in another tab
    return state.draft


def set_document(sessions, session_id: str, file_hash: str, used: bool) -> None:
    """Add a PDF to a session, or take it out."""
    draft = st.session_state.draft
    session = draft if draft["id"] == session_id else sessions.load(session_id)
    if session is None:
        return
    others = [known for known in session["documents"] if known != file_hash]
    session["documents"] = others + [file_hash] if used else others
    if session is not draft:
        sessions.save(session)


def set_strict(sessions, session: dict, strict: bool) -> None:
    session["strict"] = strict
    if session is not st.session_state.draft:
        sessions.save(session)


def delete_session(sessions, session_id: str) -> None:
    sessions.delete(session_id)
    if st.session_state.session_id == session_id:
        open_session(None)


def sidebar(sessions, current_id: str) -> None:
    with st.sidebar:
        st.button(
            "New study session",
            key="new-session",
            icon=":material/edit_square:",
            width="stretch",
            on_click=open_session,
            args=(None,),
        )
        st.subheader("Study sessions")
        saved = sessions.list()
        if not saved:
            st.caption("Your study sessions will appear here.")
        for session in saved:
            session_id = session["id"]
            with st.container(
                horizontal=True, wrap=False, vertical_alignment="center", gap="xsmall"
            ):
                st.button(
                    escape(session["title"]),
                    key=f"open-{session_id}",
                    type="secondary" if session_id == current_id else "tertiary",
                    width="stretch",
                    on_click=open_session,
                    args=(session_id,),
                )
                with st.popover(
                    "",
                    icon=":material/more_vert:",
                    type="tertiary",
                    help="Session options",
                    key=f"options-{session_id}",
                ):
                    st.write("Delete this session? This can't be undone.")
                    st.button(
                        "Delete session",
                        key=f"delete-{session_id}",
                        icon=":material/delete:",
                        on_click=delete_session,
                        args=(sessions, session_id),
                    )


# --- PDFs -------------------------------------------------------------------


def add_file(backend, file) -> dict:
    """Prepare one PDF for questions. Returns its hash, or why it failed."""
    name = escape(file.name)
    bar = st.progress(0.0, text=f"Reading {name}...")

    def progress(stage: str, done: int, total: int) -> None:
        if stage == "pages":
            text = f"Reading formulas and pictures in {name}: {done} of {total} pages"
            bar.progress(0.9 * done / total, text=text)
        else:
            bar.progress(0.9 + 0.1 * done / total, text=f"Almost done with {name}...")

    try:
        data = file.getvalue()
        pdf = backend.add_pdf(data, file.name, progress)
        return {
            "file_hash": hashlib.sha256(data).hexdigest(),
            "empty_pages": pdf.empty_pages if pdf else [],
            "poor_pages": pdf.poor_pages if pdf else [],
        }
    except (DocumentError, ModelRequestError) as exc:
        return {"error": str(exc)}
    except Exception as exc:
        return {"error": f"Something went wrong ({type(exc).__name__})."}
    finally:
        bar.empty()


def process_uploads(backend, sessions) -> None:
    """Work through the waiting PDFs.

    A click elsewhere stops the script, so a file leaves the queue only when it
    is done and the next run carries on.
    """
    queue = st.session_state.queue
    if not queue:
        return
    while queue:
        session_id, file = queue[0]
        result = add_file(backend, file)
        notice = {"session_id": session_id, "file": file}
        if "error" in result:
            st.session_state.notices.append(notice | {"error": result["error"]})
        else:
            set_document(sessions, session_id, result["file_hash"], True)
            for problem in ("empty_pages", "poor_pages"):
                if result[problem]:
                    st.session_state.notices.append(notice | {problem: result[problem]})
        queue.pop(0)
    st.session_state.upload_round += 1  # refresh the ticks in the PDF list
    st.rerun()


def retry(notice: dict) -> None:
    st.session_state.notices.remove(notice)
    st.session_state.queue.append((notice["session_id"], notice["file"]))


def show_notices(session_id: str) -> None:
    for index, notice in enumerate(st.session_state.notices):
        if notice["session_id"] != session_id:
            continue
        name = escape(notice["file"].name)
        with st.container(horizontal=True, wrap=False, vertical_alignment="center"):
            if "error" in notice:
                st.error(f"Couldn't add {name}. {escape(notice['error'])}")
                st.button(
                    "Try again", key=f"retry-{index}", on_click=retry, args=(notice,)
                )
            elif "empty_pages" in notice:
                pages = ", ".join(map(str, notice["empty_pages"]))
                st.warning(
                    f"{name} was added, but nothing could be read on page(s) {pages}, "
                    "so answers won't include them."
                )
            else:
                pages = ", ".join(map(str, notice["poor_pages"]))
                st.warning(
                    f"{name} was added, but the formulas on page(s) {pages} couldn't "
                    "be read, so answers won't rely on them. To try again, delete the "
                    "PDF and add it again."
                )
            st.button(
                "",
                key=f"dismiss-{index}",
                icon=":material/close:",
                help="Dismiss",
                type="tertiary",
                on_click=st.session_state.notices.remove,
                args=(notice,),
            )


def add_pdfs_button(backend, sessions, session: dict, documents: dict) -> None:
    """The "+ Add PDFs" button and the panel it opens."""
    state = st.session_state
    # A new key after each upload closes the panel and empties the uploader.
    suffix = f"{session['id']}-{state.upload_round}"
    with st.popover(
        "Add PDFs",
        icon=":material/add:",
        key=f"add-pdfs-{suffix}",
    ):
        files = st.file_uploader(
            "Upload PDFs to get answers from them",
            type="pdf",
            accept_multiple_files=True,
            key=f"uploader-{suffix}",
        )
        if files:
            state.queue.extend((session["id"], file) for file in files)
            state.upload_round += 1
        if documents:
            st.markdown("**Your PDFs**")
            st.caption("Tick the ones to use in this session, or none for general answers.")
        for name, info in documents.items():
            file_hash = info["file_hash"]
            used = file_hash in session["documents"]
            label = escape(name)
            if not info["ready"]:
                label += " (didn't finish, upload it again)"
            elif info["outdated"]:
                label += " (upload it again for better answers)"
            with st.container(
                horizontal=True,
                wrap=False,
                vertical_alignment="center",
                horizontal_alignment="distribute",
            ):
                st.checkbox(
                    label,
                    value=used and info["ready"],
                    disabled=not info["ready"],
                    key=f"use-{file_hash}-{suffix}",
                    on_change=set_document,
                    args=(sessions, session["id"], file_hash, not used),
                )
                st.button(
                    "",
                    key=f"remove-{file_hash}",
                    icon=":material/delete:",
                    help="Delete this PDF from all sessions",
                    type="tertiary",
                    on_click=backend.delete_pdf,
                    args=(name,),
                )
        st.caption(
            "Text and page images from your PDFs, and your questions, are sent to an "
            "online AI service (OpenRouter)."
        )


# --- Conversation -----------------------------------------------------------


@st.dialog("Original page", width="large")
def preview_page(backend, filename: str, page: int) -> None:
    st.caption(f"{escape(filename)}, page {page}")
    png = backend.page_image(filename, page)
    if png:
        st.image(png, width="stretch")
    else:
        st.info("This page can't be shown. Add the PDF again to see its pages.")


def show_sources(backend, message: dict, key: str) -> None:
    """One card per PDF, with a button for each cited page."""
    by_file: dict[str, list[dict]] = {}
    for source in message["sources"]:
        by_file.setdefault(source["filename"], []).append(source)
    for index, (filename, sources) in enumerate(by_file.items()):
        with st.container(border=True, gap="xsmall"):
            st.markdown(f":material/description: **{escape(filename)}**")
            with st.container(horizontal=True, gap="xsmall"):
                for source in sources:
                    if st.button(
                        f"\\[{source['number']}\\] Page {source['page']}",
                        key=f"page-{key}-{index}-{source['number']}",
                        help="See the original page",
                        size="small",
                    ):
                        preview_page(backend, filename, source["page"])


def show_debug(message: dict) -> None:
    with st.expander("Debug: retrieved passages"):
        if message.get("search_query"):
            st.caption(f"Search query: {escape(message['search_query'])}")
        for rank, chunk in enumerate(message.get("chunks", []), start=1):
            score = chunk.get("score")
            detail = f" · similarity {score:.3f}" if score is not None else ""
            quality = chunk.get("quality", "text")
            st.markdown(
                f"**{rank}. {escape(chunk['filename'])}**, page {chunk['page']}"
                f"{detail} · read as {quality}"
            )
            st.text(chunk["text"])


def show_message(backend, message: dict, key: str) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(escape(message["content"]))
        elif message.get("error"):
            st.error(message["content"])
        else:
            show_answer(backend, message, key)


def smaller_headings(text: str) -> str:
    """Fit an answer's headings to the chat, where a level 1 heading is huge."""
    return re.sub(r"^(#{1,3}) ", r"##\1 ", text, flags=re.M)


def show_answer(backend, message: dict, key: str) -> None:
    st.markdown(smaller_headings(message["content"]))
    if message["sources"]:
        show_sources(backend, message, key)
    elif message.get("general"):
        st.caption("General answer, not from your PDFs.")
    elif message.get("not_covered"):
        st.caption("Your PDFs don't seem to cover this, so this is a general answer.")
    else:
        st.caption('For a general answer, turn off "Only use my PDFs".')
    if backend.settings.debug and message.get("chunks"):
        show_debug(message)


def answer(backend, session: dict) -> dict:
    """Answer the question that ends the session."""
    *earlier, question = session["messages"]
    history = [(m["role"], m["content"]) for m in earlier if not m.get("error")]
    in_use = [
        info["file_hash"]
        for info in backend.store.documents().values()
        if info["ready"] and info["file_hash"] in session["documents"]
    ]
    try:
        result = backend.ask(
            question["content"], history, in_use, session.get("strict", False)
        )
    except (NotIndexedError, ModelRequestError) as exc:
        return {"role": "assistant", "content": str(exc), "error": True}
    except Exception as exc:
        # Must become a reply: an unanswered question is asked again on every run.
        text = f"Something went wrong ({type(exc).__name__}). Please try again."
        return {"role": "assistant", "content": text, "error": True}
    return {
        "role": "assistant",
        "content": result["answer"],
        "general": not in_use,
        "not_covered": bool(in_use) and result["answered"] and not result["sources"],
        "sources": result["sources"],
        "search_query": result.get("search_query", ""),
        "chunks": [
            {
                "filename": doc.metadata["filename"],
                "page": doc.metadata["page"],
                "quality": doc.metadata.get("quality", "text"),
                "score": score,
                "text": doc.page_content,
            }
            for doc, score in result["results"]
        ],
    }


def composer(backend, sessions, session: dict) -> str:
    """The bar at the bottom: add PDFs, see which are in use, ask."""
    documents = backend.store.documents()
    with st.bottom:
        with st.container(horizontal=True, vertical_alignment="center"):
            add_pdfs_button(backend, sessions, session, documents)
            names = [
                name
                for name, info in documents.items()
                if info["ready"] and info["file_hash"] in session["documents"]
            ]
            if names:
                strict = session.get("strict", False)
                st.toggle(
                    "Only use my PDFs",
                    value=strict,
                    key=f"strict-{session['id']}",
                    help="Leave out anything that isn't in your PDFs, instead of "
                    "adding clearly marked general knowledge.",
                    on_change=set_strict,
                    args=(sessions, session, not strict),
                )
                st.caption("Using: " + ", ".join(map(escape, names)))
        question = st.chat_input(
            "Ask a question about your PDFs" if names else "Ask anything",
            key="question",
        )
    return (question or "").strip()


def main() -> None:
    try:
        backend, sessions = load_backend(load_settings())
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Could not start the app ({type(exc).__name__}: {exc}).")
        st.stop()

    state = st.session_state
    if "draft" not in state:
        state.queue, state.notices, state.upload_round = [], [], 0
        open_session(None)
    session = current_session(sessions)
    sidebar(sessions, session["id"])

    if session["messages"]:
        st.subheader(escape(session["title"]))
    else:
        st.title("📚 Course Study Assistant")
        st.write(
            "Ask any study question. To get answers from your own lecture slides "
            "or notes, with page numbers, add them as PDFs."
        )
        st.caption(
            "Your questions, and the contents of any PDFs you add, are sent to an "
            "online AI service (OpenRouter)."
        )
    for index, message in enumerate(session["messages"]):
        show_message(backend, message, f"{session['id']}-{index}")
    show_notices(session["id"])

    question = composer(backend, sessions, session)
    if question:
        session["title"] = session["title"] or make_title(question)
        # Stored before it is answered, so the session shows up right away and
        # an interrupted answer is picked up when the session is opened again.
        sessions.add_message(session, {"role": "user", "content": question})
        state.session_id = session["id"]
        if session is state.draft:
            state.draft = new_session()  # the stored copy is the real one now
        st.rerun()

    process_uploads(backend, sessions)

    if session["messages"] and session["messages"][-1]["role"] == "user":
        with st.chat_message("assistant"), st.spinner("Thinking..."):
            reply = answer(backend, session)
        # Reload: the session may have been deleted in another tab meanwhile.
        latest = sessions.load(session["id"])
        if latest and latest["messages"] == session["messages"]:
            sessions.add_message(latest, reply)
        st.rerun()


main()
