"""Headless run of the Streamlit UI. The heavy ML packages are stubbed so this runs
in seconds in CI; it exists to catch crashes like a syntax or state-init error."""
import sys
import types

import pytest

pytest.importorskip("streamlit")


@pytest.fixture()
def stubbed(monkeypatch):
    names = ["chromadb", "chromadb.utils", "chromadb.utils.embedding_functions",
             "langchain_community", "langchain_community.document_loaders",
             "langchain_text_splitters"]
    for n in names:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    sys.modules["chromadb.utils"].embedding_functions = sys.modules["chromadb.utils.embedding_functions"]
    sys.modules["langchain_community.document_loaders"].PyPDFLoader = object
    sys.modules["langchain_text_splitters"].RecursiveCharacterTextSplitter = object
    for m in [m for m in sys.modules if m.startswith("utils.rag_engine") or m.startswith("utils.pdf_processor")]:
        monkeypatch.delitem(sys.modules, m, raising=False)


def test_app_loads_and_can_switch_to_own_key(stubbed):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not at.exception
    assert at.sidebar.radio[0].options == ["LLM Gateway (no key needed)", "My own Gemini key"]
    assert len(at.sidebar.text_input) == 0          # gateway mode needs no key
    at.sidebar.radio[0].set_value("My own Gemini key").run()
    assert not at.exception
    assert len(at.sidebar.text_input) == 1          # key box appears
