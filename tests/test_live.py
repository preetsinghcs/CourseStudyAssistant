"""End to end against OpenRouter. Costs a fraction of a cent, so it is opt-in:

    RUN_LIVE_TESTS=1 python -m pytest tests/test_live.py
"""

import os

import pymupdf
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.config
from src.ingestion import parse_pdf
from src.library import render
from src.models import transcriber
from tests.conftest import make_surrogate_pdf
from tests.test_app_and_eval import APP, Upload, _with_data_dir

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to spend credits"
)


def test_upload_and_question_with_real_models(monkeypatch, tmp_path):
    files = [Upload("sample.pdf", make_surrogate_pdf("The zorblat organ makes heat ~"))]
    assert "\ufffd" in parse_pdf(files[0].data, "sample.pdf").chunks[0].page_content

    def take_files(*args, **kwargs):
        taken = list(files)
        files.clear()
        return taken

    monkeypatch.setattr(src.config.Settings, "__init__", _with_data_dir(tmp_path))
    monkeypatch.setattr(st, "file_uploader", take_files)
    st.cache_resource.clear()

    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert not app.error, app.error[0].value
    assert any("sample" in c.value for c in app.caption)

    app.chat_input[0].set_value("What does the zorblat organ make?").run()
    assert not app.exception
    assert not app.error, app.error[0].value
    assert any("heat" in m.value and "[1]" in m.value for m in app.markdown)


def test_page_image_is_transcribed_by_the_real_model():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=200)
        page.insert_text((40, 80), "Energy: E = m c^2", fontsize=24)
        text = transcriber(src.config.load_settings())(render(page))
    assert "Energy" in text and "$" in text
