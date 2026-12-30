import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

APP_PATH = Path(__file__).resolve().parent.parent / "app_local.py"


def _load_github_rag_app():
    fake_st = types.ModuleType("streamlit")
    fake_st.set_page_config = lambda **kw: None
    fake_st.title = lambda *a, **kw: None
    fake_st.header = lambda *a, **kw: None
    fake_st.radio = lambda *a, **kw: "Ollama (local)"
    fake_st.text_input = lambda *a, **kw: ""
    fake_st.divider = lambda: None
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

    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda: None

    fake_gitingest = types.ModuleType("gitingest")
    fake_gitingest.ingest = mock.MagicMock()

    fake_core = types.ModuleType("llama_index.core")
    fake_core.Document = mock.MagicMock()
    fake_core.Settings = types.SimpleNamespace(llm=None, embed_model=None)
    fake_core.VectorStoreIndex = mock.MagicMock()

    fake_np = types.ModuleType("llama_index.core.node_parser")
    fake_np.SentenceSplitter = mock.MagicMock()

    fake_hf = types.ModuleType("llama_index.embeddings.huggingface")
    fake_hf.HuggingFaceEmbedding = mock.MagicMock()

    fake_ollama = types.ModuleType("llama_index.llms.ollama")
    fake_ollama.Ollama = lambda **kw: ("ollama", kw)

    fake_openai = types.ModuleType("llama_index.llms.openai")
    fake_openai.OpenAI = lambda **kw: ("openai", kw)

    modules = {
        "streamlit": fake_st,
        "dotenv": fake_dotenv,
        "gitingest": fake_gitingest,
        "llama_index": types.ModuleType("llama_index"),
        "llama_index.core": fake_core,
        "llama_index.core.node_parser": fake_np,
        "llama_index.embeddings": types.ModuleType("llama_index.embeddings"),
        "llama_index.embeddings.huggingface": fake_hf,
        "llama_index.llms": types.ModuleType("llama_index.llms"),
        "llama_index.llms.ollama": fake_ollama,
        "llama_index.llms.openai": fake_openai,
    }
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("github_rag_app", APP_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod, fake_core.Settings


class GithubRagTests(unittest.TestCase):
    def test_parse_patterns(self):
        mod, _ = _load_github_rag_app()
        self.assertIsNone(mod.parse_patterns(None))
        self.assertIsNone(mod.parse_patterns("  ,  "))
        self.assertEqual(mod.parse_patterns("*.py, src/* "), {"*.py", "src/*"})

    def test_configure_llm_requires_openai_key_and_switches_backend(self):
        mod, settings = _load_github_rag_app()
        with self.assertRaisesRegex(ValueError, "blank"):
            mod.configure_llm("Ollama (local)", "   ")

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "   "}, clear=False):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                mod.configure_llm("OpenAI", "gpt-4o-mini")

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False):
            mod.configure_llm("OpenAI", "gpt-4o-mini")
        self.assertEqual(settings.llm, ("openai", {"model": "gpt-4o-mini"}))

        mod.configure_llm("Ollama (local)", "llama3.1:8b")
        self.assertEqual(settings.llm[0], "ollama")

        with self.assertRaisesRegex(ValueError, "Unsupported backend"):
            mod.configure_llm("Anthropic", "claude")

    def test_configure_models_validates_llm_before_loading_embeddings(self):
        mod, _ = _load_github_rag_app()
        mod.HuggingFaceEmbedding.reset_mock()
        with self.assertRaisesRegex(ValueError, "Unsupported backend"):
            mod.configure_models("Anthropic", "claude")
        mod.HuggingFaceEmbedding.assert_not_called()

    def test_build_index_validates_url_and_guards_none_content(self):
        mod, _ = _load_github_rag_app()
        for bad_url in (
            "",
            "   ",
            "file:///etc/passwd",
            "/local/path",
            "github.com/a/b",
            "https://github.com",
            "https://github.com/only-owner",
            "https://example.com/a/b",
            "https://github.com/owner/.",
            "https://github.com/owner/..",
            "https://github.com/owner/repo/..",
            "https://github.com/owner/repo/./tree",
            "https://user:pass@github.com/owner/repo",
            "https://github.com/   /repo",
            123,
        ):
            with mock.patch.object(mod, "ingest") as mocked:
                with self.assertRaisesRegex(ValueError, "valid http"):
                    mod.build_index(bad_url, "", "")
                mocked.assert_not_called()

        with mock.patch.object(mod, "ingest", return_value=("summary", "tree", None)) as mocked:
            with self.assertRaisesRegex(ValueError, "no content"):
                mod.build_index("  https://github.com/a/b  ", "", "")
        mocked.assert_called_once_with(
            "https://github.com/a/b", include_patterns=None, exclude_patterns=None
        )

    def test_chat_handler_strips_blank_and_avoids_orphan_user_messages(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("cleaned = prompt.strip()", src)
        self.assertLess(src.index("reply = st.write_stream"), src.index('messages.append(("user", cleaned))'))


if __name__ == "__main__":
    unittest.main()
