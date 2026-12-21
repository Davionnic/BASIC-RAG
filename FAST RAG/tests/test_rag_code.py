import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

RAG_CODE_PATH = Path(__file__).resolve().parent.parent / "rag_code.py"


def _load_rag_code():
    fake_hf = types.ModuleType("llama_index.embeddings.huggingface")
    fake_hf.HuggingFaceEmbedding = mock.MagicMock()

    fake_sn = types.ModuleType("llama_index.llms.sambanovasystems")
    fake_sn.SambaNovaCloud = mock.MagicMock()

    fake_qdrant = types.ModuleType("qdrant_client")
    fake_qdrant.QdrantClient = mock.MagicMock()
    fake_qdrant.models = mock.MagicMock()

    modules = {
        "llama_index": types.ModuleType("llama_index"),
        "llama_index.embeddings": types.ModuleType("llama_index.embeddings"),
        "llama_index.embeddings.huggingface": fake_hf,
        "llama_index.llms": types.ModuleType("llama_index.llms"),
        "llama_index.llms.sambanovasystems": fake_sn,
        "qdrant_client": fake_qdrant,
    }
    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("fast_rag_code", RAG_CODE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod, fake_qdrant.QdrantClient


class FastRagCodeTests(unittest.TestCase):
    def test_batch_iterate_splits_and_validates(self):
        mod, _ = _load_rag_code()
        self.assertEqual(list(mod.batch_iterate([1, 2, 3, 4, 5], 2)), [[1, 2], [3, 4], [5]])
        with self.assertRaises(ValueError):
            list(mod.batch_iterate([1, 2], 0))

    def test_define_client_uses_http_for_6333_and_reuses_embedded_client(self):
        mod, client_cls = _load_rag_code()
        vdb = mod.QdrantVDB_QB("docs")
        with mock.patch.dict(os.environ, {"QDRANT_URL": "http://localhost:6333"}, clear=False):
            vdb.define_client()
        client_cls.assert_called_with(url="http://localhost:6333", prefer_grpc=False)

        client_cls.reset_mock()
        with mock.patch.dict(os.environ, {"QDRANT_URL": "http://localhost:6334"}, clear=False):
            vdb.define_client()
        client_cls.assert_called_with(url="http://localhost:6334", prefer_grpc=True)

        client_cls.reset_mock()
        with mock.patch.dict(os.environ, {}, clear=True):
            vdb.define_client()
            vdb.define_client()
        self.assertEqual(client_cls.call_count, 1)


if __name__ == "__main__":
    unittest.main()
