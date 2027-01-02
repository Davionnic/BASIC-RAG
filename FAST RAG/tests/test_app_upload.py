import ast
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_func(name, namespace):
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    exec(compile(mod, str(APP_PATH), "exec"), namespace)
    return namespace[name]


def _load_save_uploaded_pdf():
    ns = {"Path": Path}
    _load_func("_safe_pdf_name", ns)
    return _load_func("save_uploaded_pdf", ns)


def _load_build_file_key():
    ns = {"Path": Path, "hashlib": hashlib}
    _load_func("_safe_pdf_name", ns)
    return _load_func("build_file_key", ns)


import importlib.util
import sys
import types


class _StopRun(BaseException):
    """Stands in for Streamlit's stop signal, which is a BaseException."""


class _SessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setattr__(self, key, value):
        self[key] = value


class _Ctx:
    def __init__(self, events, role=None):
        self.events = events
        self.role = role

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def markdown(self, text, **kwargs):
        self.events.append(("markdown", self.role, text))

    def empty(self):
        return _Ctx(self.events, "placeholder")


def _run_chat(prompt, session, fail=False, chunks=None):
    """Execute app.py top to bottom with a fake Streamlit and a fake query engine.

    Returns the fake Streamlit module (with the recorded UI events) and the
    questions the query engine was asked.
    """
    events = []
    st = types.ModuleType("streamlit")
    st.events = events
    st.session_state = _SessionState(session)
    for name in ("set_page_config", "title", "header", "caption", "success", "write"):
        setattr(st, name, lambda *a, **kw: None)
    st.file_uploader = lambda *a, **kw: None
    st.button = lambda *a, **kw: False
    st.chat_input = lambda *a, **kw: prompt
    st.sidebar = _Ctx(events)
    st.columns = lambda spec: [_Ctx(events), _Ctx(events)]
    st.chat_message = lambda role: _Ctx(events, role)
    st.empty = lambda: _Ctx(events, "placeholder")
    st.markdown = lambda text, **kw: events.append(("markdown", None, text))

    def stop():
        events.append(("stop",))
        raise _StopRun()

    st.stop = stop
    st.warning = lambda msg: events.append(("warning", msg))
    st.error = lambda msg: events.append(("error", msg))

    asked = []
    engine = mock.Mock()

    def query(question):
        asked.append(question)
        if fail:
            raise RuntimeError("sambanova down")
        if chunks is not None:
            return chunks
        return [types.SimpleNamespace(delta="Hel"), types.SimpleNamespace(delta="lo")]

    engine.query.side_effect = query
    if session.get("file_cache") == "fake":
        st.session_state["file_cache"] = {"key": engine}
        st.session_state["active_file_key"] = "key"

    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *a, **kw: None
    llama_index = types.ModuleType("llama_index")
    llama_core = types.ModuleType("llama_index.core")
    llama_core.SimpleDirectoryReader = mock.MagicMock()
    rag_code = types.ModuleType("rag_code")
    for name in ("EmbedData", "QdrantVDB_QB", "RAG", "Retriever"):
        setattr(rag_code, name, mock.MagicMock())
    modules = {
        "streamlit": st,
        "dotenv": dotenv,
        "llama_index": llama_index,
        "llama_index.core": llama_core,
        "rag_code": rag_code,
    }
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("fast_rag_app_under_test", APP_PATH)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except _StopRun:
            pass
    return st, asked


class FastRagUploadTests(unittest.TestCase):
    def test_save_uploaded_pdf_strips_traversal_and_rejects_empty_names(self):
        save_uploaded_pdf = _load_save_uploaded_pdf()
        with tempfile.TemporaryDirectory() as tmp:
            fake = mock.Mock(name="../../evil.pdf")
            fake.name = "../../evil.pdf"
            fake.getvalue.return_value = b"%PDF-1.4"
            saved = Path(save_uploaded_pdf(fake, tmp))
            self.assertEqual(saved.parent.resolve(), Path(tmp).resolve())
            self.assertEqual(saved.name, "evil.pdf")
            self.assertEqual(saved.read_bytes(), b"%PDF-1.4")

            fake_win = mock.Mock()
            fake_win.name = r"sub\nested\doc.pdf"
            fake_win.getvalue.return_value = b"data"
            saved_win = Path(save_uploaded_pdf(fake_win, tmp))
            self.assertEqual(saved_win.parent.resolve(), Path(tmp).resolve())
            self.assertEqual(saved_win.name, "doc.pdf")

            for bad_name in (None, "", "   ", ".", "..", "/", "\\", 123, "bad\x00.pdf", "dir/notes.pdf/", "dir/notes.pdf/."):
                bad = mock.Mock()
                bad.name = bad_name
                bad.getvalue.return_value = b"x"
                with self.assertRaises(ValueError):
                    save_uploaded_pdf(bad, tmp)

    def test_build_file_key_hashes_content_and_sanitizes_name(self):
        build_file_key = _load_build_file_key()
        k1 = build_file_key("s1", "notes.pdf", b"v1")
        k2 = build_file_key("s1", "notes.pdf", b"v2")
        k3 = build_file_key("s1", r"dir\sub\notes.pdf", b"v1")
        k4 = build_file_key("s1", "  notes.pdf  ", b"v1")
        self.assertNotEqual(k1, k2)
        self.assertEqual(k1, k3)
        self.assertEqual(k1, k4)
        self.assertIn("notes.pdf", k1)
        for bad_name in (None, "", "   ", ".", "..", "/", "\\", 123, "bad\x00.pdf", "dir/notes.pdf/", "dir/notes.pdf/."):
            with self.assertRaises(ValueError):
                build_file_key("s1", bad_name, b"v1")

    def test_chat_handler_strips_blank_and_avoids_orphan_user_messages(self):
        # A whitespace-only prompt stops before the query and stores nothing.
        st, asked = _run_chat("   ", {"id": "s", "messages": [], "file_cache": "fake"})
        self.assertIn(("stop",), st.events)
        self.assertEqual(asked, [])
        self.assertEqual(st.session_state.messages, [])
        self.assertNotIn(("markdown", None, ""), st.events)

        # A padded prompt is shown trimmed during the turn, the trimmed text is
        # what gets queried, and the turn is stored as user then assistant.
        st, asked = _run_chat("  hello  ", {"id": "s", "messages": [], "file_cache": "fake"})
        self.assertIn(("markdown", None, "hello"), st.events)
        self.assertEqual(asked, ["hello"])
        self.assertEqual(
            st.session_state.messages,
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "Hello"},
            ],
        )

        # If the query fails, the user message was shown but is not left
        # stored without an answer.
        st, asked = _run_chat("hello", {"id": "s", "messages": [], "file_cache": "fake"}, fail=True)
        self.assertIn(("markdown", None, "hello"), st.events)
        self.assertTrue([e for e in st.events if e[0] == "error"])
        self.assertEqual(st.session_state.messages, [])

        # Malformed or whitespace-only chunks do not crash or append empty turns.
        bad_chunks = [
            types.SimpleNamespace(),
            types.SimpleNamespace(delta=123),
            types.SimpleNamespace(delta="   "),
        ]
        st, _ = _run_chat("hello", {"id": "s", "messages": [], "file_cache": "fake"}, chunks=bad_chunks)
        self.assertIn(("markdown", None, "hello"), st.events)
        self.assertTrue([e for e in st.events if e[0] == "error"])
        self.assertEqual(st.session_state.messages, [])


if __name__ == "__main__":
    unittest.main()
