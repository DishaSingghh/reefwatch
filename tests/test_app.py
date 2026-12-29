"""The Streamlit app starts and says when it has no model (skipped where Streamlit isn't
installed; the other pages and the upload flow were checked in a browser)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_without_a_model_says_so(monkeypatch, tmp_path):
    monkeypatch.setenv("REEFWATCH_MODEL_RUN", str(tmp_path / "missing"))
    monkeypatch.delenv("REEFWATCH_HF_REPO", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("could not be loaded" in e.value for e in at.error)
    assert at.button[0].disabled  # nothing to analyse with
