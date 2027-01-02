import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


class _FakeDoc:
    def __init__(self, content):
        self.page_content = content
        self.metadata = {}


class _FakeUploadedFile:
    def __init__(self, name, data=b"hello"):
        self.name = name
        self._data = data

    def getvalue(self):
        return self._data


def _load_app_module():
    fake_st = types.ModuleType("streamlit")
    fake_st.set_page_config = lambda **kw: None
    fake_st.title = lambda *a, **kw: None
    fake_st.header = lambda *a, **kw: None
    fake_st.text_input = lambda label, value="": value
    fake_st.file_uploader = lambda *a, **kw: None
    fake_st.button = lambda *a, **kw: False
    fake_st.caption = lambda *a, **kw: None
    class _SessionState(dict):
        def __getattr__(self, key):
            return self[key]

    fake_st.session_state = _SessionState()
    fake_st.chat_input = lambda *a, **kw: None
    fake_st.sidebar = mock.MagicMock()
    fake_st.sidebar.__enter__ = lambda s: s
    fake_st.sidebar.__exit__ = lambda s, *a: False

    created_paths = []

    class _FakeLoader:
        def __init__(self, path, **kw):
            created_paths.append(path)

        def load(self):
            return [_FakeDoc("")]

    fake_loaders = types.ModuleType("langchain_community.document_loaders")
    fake_loaders.PyPDFLoader = _FakeLoader
    fake_loaders.TextLoader = _FakeLoader

    fake_vs = types.ModuleType("langchain_community.vectorstores")
    fake_vs.FAISS = mock.MagicMock()

    fake_ollama = types.ModuleType("langchain_ollama")
    fake_ollama.ChatOllama = mock.MagicMock()
    fake_ollama.OllamaEmbeddings = mock.MagicMock()

    fake_splitters = types.ModuleType("langchain_text_splitters")

    class _FakeSplitter:
        def __init__(self, **kw):
            pass

        def split_documents(self, docs):
            return [d for d in docs if d.page_content.strip()]

    fake_splitters.RecursiveCharacterTextSplitter = _FakeSplitter

    modules = {
        "streamlit": fake_st,
        "langchain_community": types.ModuleType("langchain_community"),
        "langchain_community.document_loaders": fake_loaders,
        "langchain_community.vectorstores": fake_vs,
        "langchain_ollama": fake_ollama,
        "langchain_text_splitters": fake_splitters,
    }
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("doc_chat_app", APP_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod, created_paths, fake_vs.FAISS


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

    def write(self, text):
        self.events.append(("write", self.role, text))


def _run_chat(prompt, session, fail=False, hits=None, chunks=None, rebuild=False):
    """Execute app.py top to bottom with a fake Streamlit and a fake retriever.

    Returns the fake Streamlit module (with the recorded UI events) and the
    questions the retriever was asked.
    """
    events = []
    st = types.ModuleType("streamlit")
    st.events = events
    st.session_state = _SessionState(session)
    for name in ("set_page_config", "title", "header", "caption", "success"):
        setattr(st, name, lambda *a, **kw: None)
    st.text_input = lambda label, value="": value
    st.file_uploader = lambda *a, **kw: [_FakeUploadedFile("new.txt")] if rebuild else None
    st.button = lambda *a, **kw: rebuild
    st.chat_input = lambda *a, **kw: prompt
    st.sidebar = _Ctx(events)
    st.spinner = lambda *a, **kw: _Ctx(events)
    st.chat_message = lambda role: _Ctx(events, role)
    st.expander = lambda title: _Ctx(events, title)
    st.text = lambda text: events.append(("evidence", text))

    def stop():
        events.append(("stop",))
        raise _StopRun()

    st.stop = stop
    st.warning = lambda msg: events.append(("warning", msg))
    st.error = lambda msg: events.append(("error", msg))
    st.write_stream = lambda chunks: "".join(chunks)

    asked = []
    retriever = mock.Mock()

    def invoke(question):
        asked.append(question)
        return hits if hits is not None else [
            types.SimpleNamespace(page_content="fact", metadata={"source": "notes.txt"})
        ]

    retriever.invoke.side_effect = invoke
    if session.get("retriever") == "fake":
        st.session_state["retriever"] = retriever

    chat = mock.MagicMock()
    if fail:
        chat.return_value.stream.side_effect = RuntimeError("ollama down")
    else:
        chat.return_value.stream.return_value = [
            types.SimpleNamespace(content=part)
            for part in (chunks if chunks is not None else ["reply text"])
        ]

    modules = {"streamlit": st}
    for name in (
        "langchain_community",
        "langchain_community.document_loaders",
        "langchain_community.vectorstores",
        "langchain_ollama",
        "langchain_text_splitters",
    ):
        modules[name] = types.ModuleType(name)
    modules["langchain_community.document_loaders"].PyPDFLoader = object
    modules["langchain_community.document_loaders"].TextLoader = object
    modules["langchain_community.vectorstores"].FAISS = mock.MagicMock()
    modules["langchain_ollama"].ChatOllama = chat
    modules["langchain_ollama"].OllamaEmbeddings = mock.MagicMock()
    modules["langchain_text_splitters"].RecursiveCharacterTextSplitter = object
    if rebuild:
        class Loader:
            def __init__(self, path, **kwargs):
                pass

            def load(self):
                return [_FakeDoc("new content")]

        class Splitter:
            def __init__(self, **kwargs):
                pass

            def split_documents(self, documents):
                return documents

        modules["langchain_community.document_loaders"].TextLoader = Loader
        modules["langchain_text_splitters"].RecursiveCharacterTextSplitter = Splitter

    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("doc_chat_app_under_test", APP_PATH)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except _StopRun:
            pass
    return st, asked


class DocumentChatTests(unittest.TestCase):
    def test_load_docs_cleans_up_temp_file_and_handles_no_extension(self):
        mod, created_paths, _ = _load_app_module()
        docs = mod.load_docs([_FakeUploadedFile("README", b"content")])
        self.assertEqual(len(docs), 1)
        self.assertEqual(len(created_paths), 1)
        self.assertFalse(os.path.exists(created_paths[0]))
        self.assertFalse(created_paths[0].endswith(".readme"))

    def test_build_retriever_rejects_empty_chunks(self):
        mod, _, fake_faiss = _load_app_module()
        with self.assertRaisesRegex(ValueError, "No text could be extracted"):
            mod.build_retriever([_FakeUploadedFile("blank.pdf")], "nomic-embed-text")
        fake_faiss.from_documents.assert_not_called()

    def test_load_docs_sanitizes_source_and_rejects_blank_names(self):
        mod, created_paths, _ = _load_app_module()
        docs = mod.load_docs([_FakeUploadedFile(r"sub\dir\notes.md", b"hi")])
        self.assertEqual(docs[0].metadata["source"], "notes.md")
        self.assertFalse(os.path.exists(created_paths[0]))
        for bad in ("", " ", ".", "..", "/", "\\", 123, "bad\x00.txt", "dir/notes.txt/", "dir/notes.txt/."):
            with self.assertRaises(ValueError):
                mod.load_docs([_FakeUploadedFile(bad, b"x")])

    def test_build_retriever_and_answer_reject_blank_models_and_skip_empty_chunks(self):
        mod, _, fake_faiss = _load_app_module()
        for bad_model in ("   ", 123):
            with self.assertRaisesRegex(ValueError, "Embedding model"):
                mod.build_retriever([_FakeUploadedFile("a.txt")], bad_model)
        with self.assertRaisesRegex(ValueError, "No text could be extracted"):
            mod.build_retriever(None, "nomic-embed-text")
        fake_faiss.from_documents.assert_not_called()

        retriever = mock.Mock()
        retriever.invoke.return_value = [_FakeDoc("fact")]
        for bad_chat in ("  ", 123):
            with self.assertRaisesRegex(ValueError, "Chat model"):
                list(mod.answer("q", retriever, bad_chat))
        with self.assertRaisesRegex(ValueError, "Question cannot be blank"):
            list(mod.answer(123, retriever, "llama3.1:8b"))

        chunk_empty = mock.Mock(content="")
        chunk_none = mock.Mock(content=None)
        chunk_text = mock.Mock(content="ok")
        mod.ChatOllama.return_value.stream.return_value = [chunk_empty, chunk_none, chunk_text]
        self.assertEqual(list(mod.answer("q", retriever, " llama3.1:8b ")), ["ok"])
        mod.ChatOllama.assert_called_with(model="llama3.1:8b", temperature=0)

    def test_load_docs_cleans_up_temp_file_on_write_error(self):
        mod, _, _ = _load_app_module()
        created = []
        orig_ntf = mod.tempfile.NamedTemporaryFile

        def tracking_ntf(*args, **kwargs):
            tmp = orig_ntf(*args, **kwargs)
            created.append(tmp.name)
            return tmp

        bad_file = mock.Mock()
        bad_file.name = "broken.txt"
        bad_file.getvalue.side_effect = RuntimeError("read failed")
        with mock.patch.object(mod.tempfile, "NamedTemporaryFile", side_effect=tracking_ntf):
            with self.assertRaisesRegex(RuntimeError, "read failed"):
                mod.load_docs([bad_file])
        self.assertEqual(len(created), 1)
        self.assertFalse(os.path.exists(created[0]))

    def test_answer_rejects_blank_question_and_short_circuits_empty_hits(self):
        mod, _, _ = _load_app_module()
        retriever = mock.Mock()
        for bad in (None, "", "   "):
            with self.assertRaisesRegex(ValueError, "Question cannot be blank"):
                list(mod.answer(bad, retriever, "llama3.1:8b"))
        retriever.invoke.assert_not_called()

        retriever.invoke.return_value = []
        mod.ChatOllama.reset_mock()
        reply = "".join(mod.answer("anything", retriever, "llama3.1:8b"))
        self.assertIn("No relevant passages", reply)
        mod.ChatOllama.assert_not_called()

    def test_answer_guards_malformed_hit_metadata_and_content(self):
        mod, _, _ = _load_app_module()
        retriever = mock.Mock()
        retriever.invoke.return_value = [
            types.SimpleNamespace(metadata=None, page_content="fact A"),
            types.SimpleNamespace(metadata={"source": "  "}, page_content=None),
            types.SimpleNamespace(metadata={"source": " doc.md "}, page_content="fact B"),
        ]
        mod.ChatOllama.return_value.stream.return_value = [mock.Mock(content="ok")]
        self.assertEqual(list(mod.answer("q", retriever, "llama3.1:8b")), ["ok"])
        sent_messages = mod.ChatOllama.return_value.stream.call_args.args[0]
        human_text = sent_messages[1][1]
        self.assertIn("[?]\nfact A", human_text)
        self.assertIn("[?]\n\n", human_text)
        self.assertIn("[doc.md]\nfact B", human_text)

    def test_answer_guards_non_sequence_hits_and_non_string_stream_chunks(self):
        mod, _, _ = _load_app_module()
        retriever = mock.Mock()
        for bad_hits in (42, {"hits": []}, "text"):
            mod.ChatOllama.reset_mock()
            retriever.invoke.return_value = bad_hits
            reply = "".join(mod.answer("q", retriever, "llama3.1:8b"))
            self.assertIn("No relevant passages", reply)
            mod.ChatOllama.assert_not_called()

        retriever.invoke.return_value = [types.SimpleNamespace(metadata={"source": "a.txt"}, page_content="x")]
        mod.ChatOllama.return_value.stream.return_value = [
            types.SimpleNamespace(),
            types.SimpleNamespace(content=123),
            types.SimpleNamespace(content=["part"]),
            types.SimpleNamespace(content=""),
            types.SimpleNamespace(content="ok"),
        ]
        self.assertEqual(list(mod.answer("q", retriever, "llama3.1:8b")), ["ok"])

    def test_retrieved_passages_follow_the_answer_on_subsequent_reruns(self):
        hits = [
            types.SimpleNamespace(page_content="First fact", metadata={"source": "notes.pdf", "page": 1}),
            types.SimpleNamespace(page_content="Second fact", metadata={"source": "chapter.md"}),
            types.SimpleNamespace(page_content=" ", metadata={"source": "blank.txt"}),
        ]
        st, asked = _run_chat("what happened?", {"messages": [], "retriever": "fake"}, hits=hits)
        self.assertEqual(asked, ["what happened?"])
        self.assertEqual(st.session_state.evidence, {1: [
            {"source": "notes.pdf", "page": 2, "text": "First fact"},
            {"source": "chapter.md", "page": None, "text": "Second fact"},
        ]})
        expected = [
            ("evidence", "1. notes.pdf | page 2"),
            ("evidence", "First fact"),
            ("evidence", "2. chapter.md"),
            ("evidence", "Second fact"),
        ]
        self.assertEqual([e for e in st.events if e[0] == "evidence"], expected)
        rerun, asked = _run_chat(None, st.session_state)
        self.assertEqual(asked, [])
        self.assertEqual([e for e in rerun.events if e[0] == "evidence"], expected)

        # A second answer has different evidence, without changing the original.
        next_hit = types.SimpleNamespace(page_content="Third fact", metadata={"source": "new.txt"})
        subsequent, asked = _run_chat(
            "followup?", {**rerun.session_state, "retriever": "fake"}, hits=[next_hit]
        )
        self.assertEqual(asked, ["followup?"])
        self.assertEqual(subsequent.session_state.evidence[1], [
            {"source": "notes.pdf", "page": 2, "text": "First fact"},
            {"source": "chapter.md", "page": None, "text": "Second fact"},
        ])
        self.assertEqual(subsequent.session_state.evidence[3], [
            {"source": "new.txt", "page": None, "text": "Third fact"},
        ])

    def test_failed_empty_and_no_hit_turns_do_not_attach_false_evidence(self):
        for kwargs in ({"fail": True}, {"chunks": [" ", ""]}):
            st, _ = _run_chat("question", {"messages": [], "retriever": "fake"}, **kwargs)
            self.assertEqual(st.session_state.messages, [])
            self.assertEqual(st.session_state.evidence, {})
            self.assertTrue([event for event in st.events if event[0] == "error"])
        st, _ = _run_chat("question", {"messages": [], "retriever": "fake"}, hits=[])
        self.assertIn("No relevant passages", st.session_state.messages[1][1])
        self.assertEqual(st.session_state.evidence[1], [])
        self.assertFalse([event for event in st.events if event[0] == "evidence"])

    def test_new_document_collection_clears_old_evidence_and_chat(self):
        st, _ = _run_chat(
            None, {"messages": [("user", "q"), ("assistant", "a")],
                   "evidence": {1: [{"source": "old.txt", "page": None, "text": "old"}]},
                   "retriever": "fake"}, rebuild=True
        )
        self.assertEqual(st.session_state.messages, [])
        self.assertEqual(st.session_state.evidence, {})
        self.assertFalse([event for event in st.events if event[0] == "error"])

    def test_chat_handler_strips_blank_and_avoids_orphan_user_messages(self):
        # A whitespace-only prompt stops before retrieval and stores nothing.
        st, asked = _run_chat("   ", {"messages": [], "retriever": "fake"})
        self.assertIn(("stop",), st.events)
        self.assertEqual(asked, [])
        self.assertEqual(st.session_state.messages, [])
        self.assertFalse([e for e in st.events if e[0] == "write"])

        # A padded prompt is shown trimmed during the turn, the trimmed text is
        # what gets retrieved, and the turn is stored as user then assistant.
        st, asked = _run_chat("  hello  ", {"messages": [], "retriever": "fake"})
        self.assertIn(("write", "user", "hello"), st.events)
        self.assertEqual(asked, ["hello"])
        self.assertEqual(
            st.session_state.messages,
            [("user", "hello"), ("assistant", "reply text")],
        )

        # If generation fails, the user message was shown but is not left
        # stored without an answer.
        st, asked = _run_chat("hello", {"messages": [], "retriever": "fake"}, fail=True)
        self.assertIn(("write", "user", "hello"), st.events)
        self.assertTrue([e for e in st.events if e[0] == "error"])
        self.assertEqual(st.session_state.messages, [])


if __name__ == "__main__":
    unittest.main()
