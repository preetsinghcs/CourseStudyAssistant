"""OpenRouter clients and a common error for failed model requests."""

import base64
import re
from collections.abc import Callable

import openai
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.config import OPENROUTER_BASE_URL, Settings
from src.prompts import TRANSCRIBE_PROMPT

MAX_REPLY_TOKENS = 6000


class ModelRequestError(Exception):
    pass


def chat_model(settings: Settings, model: str = "") -> ChatOpenAI:
    return ChatOpenAI(
        model=model or settings.chat_model,
        api_key=settings.api_key,
        base_url=OPENROUTER_BASE_URL,
        # Without a limit OpenRouter sets aside the cost of the longest possible
        # reply, and refuses requests that a small balance could easily pay for.
        max_tokens=MAX_REPLY_TOKENS,
        timeout=90,
        max_retries=4,
    )


def transcriber(settings: Settings) -> Callable[[bytes], str] | None:
    """A function that turns a page image into Markdown, or None if turned off."""
    if not settings.vision:
        return None
    llm = chat_model(settings, settings.vision_model)

    def transcribe(png: bytes) -> str:
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        message = HumanMessage(
            content=[
                {"type": "text", "text": TRANSCRIBE_PROMPT},
                {"type": "image_url", "image_url": {"url": url}},
            ]
        )
        try:
            reply = llm.invoke([message])
        except Exception as exc:
            raise ModelRequestError(describe_error(exc)) from exc
        if reply.response_metadata.get("finish_reason") == "length":
            raise ModelRequestError("The page is too long to transcribe.")
        return re.sub(r"\A```(?:markdown)?\n|\n```\Z", "", reply.text.strip()).strip()

    return transcribe


def embedding_model(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.api_key,
        base_url=OPENROUTER_BASE_URL,
        # Send plain text. The default sends OpenAI token IDs, which other
        # providers cannot read.
        check_embedding_ctx_length=False,
        chunk_size=100,
        timeout=60,
        max_retries=2,
    )


def describe_error(exc: Exception) -> str:
    """Turn a provider exception into a message a student can act on."""
    if isinstance(exc, openai.AuthenticationError):
        return "OpenRouter rejected the API key. Check OPENROUTER_API_KEY in .env."
    if isinstance(exc, openai.APITimeoutError):
        return "The model request timed out. Please try again."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not reach OpenRouter. Check your internet connection."
    if isinstance(exc, openai.APIStatusError):
        hints = {
            402: "Your OpenRouter account is out of credits.",
            404: "Model not found. Check CHAT_MODEL and EMBEDDING_MODEL.",
            429: "Rate limit reached. Wait a moment and try again.",
        }
        hint = hints.get(exc.status_code, "Please try again.")
        return f"OpenRouter returned error {exc.status_code}. {hint}"
    return f"The model request failed ({type(exc).__name__}). Please try again."
