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

    def test_answer_handles_missing_score(self):
        mod = _load_rag()
        node = mock.Mock()
        node.metadata = {"file_name": "notes.md"}
        node.score = None
        node.get_content.return_value = "Example snippet"

        response = mock.Mock()
        response.__str__ = lambda self: "Grounded answer"
        response.source_nodes = [node]

        engine = mock.Mock()
        engine.query.return_value = response

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.answer(engine, "What is this?")
        self.assertIn("(n/a) notes.md", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
