import contextlib
import importlib.util
import io
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

SIMPLE_DIR = Path(__file__).resolve().parent.parent


def _load_config(env):
    with mock.patch.dict(os.environ, env, clear=True):
        spec = importlib.util.spec_from_file_location("simple_rag_config", SIMPLE_DIR / "config.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def _load_rag():
    cfg = _load_config({})
    fake_core = types.ModuleType("llama_index.core")
    for name in (
        "Settings",
        "SimpleDirectoryReader",
        "StorageContext",
        "VectorStoreIndex",
        "load_index_from_storage",
    ):
        setattr(fake_core, name, mock.MagicMock())
    fake_emb = types.ModuleType("llama_index.embeddings.ollama")
    fake_emb.OllamaEmbedding = mock.MagicMock()
    fake_llm = types.ModuleType("llama_index.llms.ollama")
    fake_llm.Ollama = mock.MagicMock()

    modules = {
        "config": cfg,
        "llama_index": types.ModuleType("llama_index"),
        "llama_index.core": fake_core,
        "llama_index.embeddings": types.ModuleType("llama_index.embeddings"),
        "llama_index.embeddings.ollama": fake_emb,
        "llama_index.llms": types.ModuleType("llama_index.llms"),
        "llama_index.llms.ollama": fake_llm,
    }
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("simple_rag_main", SIMPLE_DIR / "rag.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class SimpleRagTests(unittest.TestCase):
    def test_config_rejects_invalid_top_k_and_timeout(self):
        with self.assertRaises(ValueError):
            _load_config({"RAG_TOP_K": "0"})
        with self.assertRaises(ValueError):
            _load_config({"RAG_TOP_K": "abc"})
        with self.assertRaises(ValueError):
            _load_config({"RAG_REQUEST_TIMEOUT": "nan"})
        with self.assertRaises(ValueError):
            _load_config({"RAG_REQUEST_TIMEOUT": "-5"})

    def test_config_falls_back_on_blank_env_vars(self):
        cfg = _load_config(
            {
                "OLLAMA_BASE_URL": "   ",
                "RAG_LLM_MODEL": " ",
                "RAG_EMBED_MODEL": "",
                "RAG_DATA_DIR": "   ",
                "RAG_STORAGE_DIR": "",
                "RAG_TOP_K": "  ",
                "RAG_REQUEST_TIMEOUT": " ",
            }
        )
        self.assertEqual(cfg.OLLAMA_BASE_URL, "http://localhost:11434")
        self.assertEqual(cfg.LLM_MODEL, "gemma3:4b")
        self.assertEqual(cfg.EMBED_MODEL, "nomic-embed-text")
        self.assertEqual(cfg.DATA_DIR, "data")
        self.assertEqual(cfg.STORAGE_DIR, "storage")
        self.assertEqual(cfg.TOP_K, 3)
        self.assertEqual(cfg.REQUEST_TIMEOUT, 120.0)

    def test_answer_handles_missing_and_non_finite_score(self):
        mod = _load_rag()
        node = mock.Mock()
        node.metadata = {"file_name": "notes.md"}
        node.score = None
        node.get_content.return_value = "Example snippet"

        node_nan = mock.Mock()
        node_nan.metadata = {"file_name": "other.md"}
        node_nan.score = float("nan")
        node_nan.get_content.return_value = "Another snippet"

        response = mock.Mock()
        response.__str__ = lambda self: "Grounded answer"
        response.source_nodes = [node, node_nan]

        engine = mock.Mock()
        engine.query.return_value = response

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.answer(engine, "What is this?")
        self.assertIn("(n/a) notes.md", buf.getvalue())
        self.assertIn("(n/a) other.md", buf.getvalue())

    def test_answer_guards_malformed_source_metadata_content_and_score(self):
        mod = _load_rag()
        bad_node = mock.Mock()
        bad_node.metadata = None
        bad_node.score = True
        bad_node.get_content.return_value = None

        blank_name_node = mock.Mock()
        blank_name_node.metadata = {"file_name": "   "}
        blank_name_node.score = "0.5"
        blank_name_node.get_content.return_value = "snippet ok"

        response = mock.Mock()
        response.__str__ = lambda self: "Answer"
        response.source_nodes = [bad_node, blank_name_node]

        engine = mock.Mock()
        engine.query.return_value = response

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.answer(engine, "Question?")
        out = buf.getvalue()
        self.assertIn("[1] (n/a) unknown:", out)
        self.assertIn("[2] (n/a) unknown: snippet ok...", out)

        response.source_nodes = 42
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            mod.answer(engine, "Question?")
        self.assertIn("A: Answer", buf2.getvalue())

        response.source_nodes = [None]
        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3):
            mod.answer(engine, "Question?")
        self.assertIn("[1] (n/a) unknown:", buf3.getvalue())

    def test_get_index_rebuilds_when_storage_is_incomplete(self):
        import tempfile

        mod = _load_rag()
        with tempfile.TemporaryDirectory() as tmp:
            mod.config.STORAGE_DIR = tmp
            Path(tmp, ".gitkeep").write_text("", encoding="utf-8")
            with mock.patch.object(mod, "build_index", return_value="built") as build_mock:
                with mock.patch.object(mod, "load_index", return_value="loaded") as load_mock:
                    self.assertEqual(mod.get_index(), "built")
            build_mock.assert_called_once()
            load_mock.assert_not_called()

            Path(tmp, "docstore.json").write_text("{}", encoding="utf-8")
            Path(tmp, "index_store.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(mod, "build_index", return_value="built") as build_mock:
                with mock.patch.object(mod, "load_index", return_value="loaded") as load_mock:
                    self.assertEqual(mod.get_index(), "built")
            build_mock.assert_called_once()
            load_mock.assert_not_called()

            Path(tmp, "default__vector_store.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(mod, "build_index", return_value="built") as build_mock:
                with mock.patch.object(mod, "load_index", return_value="loaded") as load_mock:
                    self.assertEqual(mod.get_index(), "loaded")
            load_mock.assert_called_once()
            build_mock.assert_not_called()

    def test_main_rejects_blank_question_before_loading_models(self):
        mod = _load_rag()
        with (
            mock.patch.object(sys, "argv", ["rag.py", "   "]),
            mock.patch.object(mod, "configure_models") as cfg_mock,
            mock.patch.object(mod, "get_index") as idx_mock,
        ):
            with self.assertRaises(SystemExit) as ctx:
                mod.main()
        self.assertIn("Question cannot be blank", str(ctx.exception))
        cfg_mock.assert_not_called()
        idx_mock.assert_not_called()

    def test_build_index_exits_when_loader_returns_no_documents(self):
        import tempfile

        mod = _load_rag()
        with tempfile.TemporaryDirectory() as tmp:
            mod.config.DATA_DIR = tmp
            Path(tmp, "empty.bin").write_text("", encoding="utf-8")
            mod.SimpleDirectoryReader.return_value.load_data.return_value = []
            with self.assertRaises(SystemExit) as ctx:
                mod.build_index()
            self.assertIn("No readable documents", str(ctx.exception))

            blank_doc = mock.Mock(text="   \n\t  ")
            mod.SimpleDirectoryReader.return_value.load_data.return_value = [blank_doc]
            with mock.patch.object(mod, "VectorStoreIndex") as vs_mock:
                with self.assertRaises(SystemExit) as ctx:
                    mod.build_index()
                vs_mock.from_documents.assert_not_called()
            self.assertIn("No readable documents", str(ctx.exception))

    def test_interactive_loop_recovers_from_query_error(self):
        mod = _load_rag()
        ok_resp = mock.Mock()
        ok_resp.__str__ = lambda self: "Second answer"
        ok_resp.source_nodes = []
        engine = mock.Mock()
        engine.query.side_effect = [RuntimeError("ollama timeout"), ok_resp]

        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch("builtins.input", side_effect=["q1", "q2", "exit"]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            mod.interactive_loop(engine)
        self.assertIn("ollama timeout", err.getvalue())
        self.assertIn("Second answer", out.getvalue())


if __name__ == "__main__":
    unittest.main()
