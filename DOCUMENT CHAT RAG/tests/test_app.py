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
        for bad in ("", " ", ".", "..", "/", "\\"):
            with self.assertRaises(ValueError):
                mod.load_docs([_FakeUploadedFile(bad, b"x")])

    def test_build_retriever_and_answer_reject_blank_models_and_skip_empty_chunks(self):
        mod, _, fake_faiss = _load_app_module()
        with self.assertRaisesRegex(ValueError, "Embedding model"):
            mod.build_retriever([_FakeUploadedFile("a.txt")], "   ")
        fake_faiss.from_documents.assert_not_called()

        retriever = mock.Mock()
        retriever.invoke.return_value = [_FakeDoc("fact")]
        with self.assertRaisesRegex(ValueError, "Chat model"):
            list(mod.answer("q", retriever, "  "))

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

    def test_chat_handler_strips_blank_and_avoids_orphan_user_messages(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("cleaned = prompt.strip()", src)
        self.assertLess(
            src.index("reply = st.write_stream"),
            src.index('messages.append(("user", cleaned))'),
        )


if __name__ == "__main__":
    unittest.main()
