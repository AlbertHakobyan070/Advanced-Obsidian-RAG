"""app.py, the Streamlit interface: what it says about an answer it draws. Offline: a stand-in
streamlit module that records every text the app shows."""
import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generation.generator import Answer


class _Streamlit:
    """Records the text of every call; a widget returns its default, or nothing."""

    def __init__(self, question=None):
        self.shown, self.question = [], question
        self.sidebar, self.session_state = nullcontext(), _State()

    def cache_resource(self, *a, **kw):
        return lambda fn: fn

    def expander(self, label, *a, **kw):
        self.shown.append(str(label))
        return nullcontext()

    def chat_message(self, *a):
        return nullcontext()

    def spinner(self, *a):
        return nullcontext()

    def chat_input(self, *a):
        return self.question

    def selectbox(self, label, options, **kw):
        return options[0]

    def number_input(self, label, value=0, **kw):
        return value

    def checkbox(self, *a, **kw):
        return False

    button = checkbox

    def __getattr__(self, name):
        return lambda *a, **kw: self.shown.extend(str(x) for x in a)


class _State(dict):
    __getattr__, __setattr__ = dict.__getitem__, dict.__setitem__


def _app(monkeypatch, **kw):
    st = _Streamlit(**kw)
    monkeypatch.setitem(sys.modules, "streamlit", st)
    spec = importlib.util.spec_from_file_location("noetrix_app_under_test", ROOT / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    return app, st


def _page(app, st, **fields):
    st.shown.clear()
    app._render_answer(Answer(**{"text": "The three steps are: first,", "confidence": "UNKNOWN",
                                 "citations": [], "sources": [], **fields}), 1.0)
    return "\n".join(st.shown)


def test_the_web_app_says_that_an_answer_is_cut_off(monkeypatch):
    app, st = _app(monkeypatch)
    whole, cut = _page(app, st, stop_reason="end_turn"), _page(app, st, stop_reason="max_tokens")
    assert "The three steps" in whole and "The three steps" in cut
    assert "cut off" in cut and "cut off" not in whole


def test_the_web_app_shows_the_computed_audit_result(monkeypatch):
    # the model wrote PASS over a verdict that says unsupported: audit.overall is FLAG
    app, st = _app(monkeypatch)
    page = _page(app, st, verification={"overall": "PASS", "verdicts": []}, audit={"overall": "FLAG"})
    assert "unsupported citation" in page and "All citations verified" not in page


@pytest.mark.parametrize("mode, claimed", [("off", False), ("deterministic", False),
                                           ("gated", True), ("full", True)])
def test_the_sidebar_claims_a_second_model_pass_only_when_one_is_configured(monkeypatch, mode, claimed):
    app, st = _app(monkeypatch)
    rag = SimpleNamespace(presets={}, rerank_top_k=5, generator=SimpleNamespace(audit_mode=mode))
    app.get_pipeline = lambda: (rag, {})
    app.main()
    assert ("second model pass" in "\n".join(st.shown)) is claimed


def test_the_web_app_keeps_the_sources_of_a_failed_answer(monkeypatch):
    app, st = _app(monkeypatch, question="What is alpha?")

    def query(question, **kw):
        e = RuntimeError("no answer text")
        e.add_note("Sources retrieved for it:\n  [1] Greek letters")
        raise e
    rag = SimpleNamespace(presets={}, rerank_top_k=5, generator=SimpleNamespace(audit_mode="off"), query=query)
    app.get_pipeline = lambda: (rag, {})
    app.main()
    page = "\n".join(st.shown)
    assert "no answer text" in page and "[1] Greek letters" in page
    assert "unreachable" not in page                 # the model did reply
