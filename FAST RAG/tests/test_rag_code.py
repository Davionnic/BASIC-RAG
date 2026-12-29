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
        with mock.patch.dict(os.environ, {"QDRANT_URL": "http://localhost:6334 "}, clear=False):
            vdb.define_client()
        client_cls.assert_called_with(url="http://localhost:6334", prefer_grpc=True)

        client_cls.reset_mock()
        with mock.patch.dict(os.environ, {"QDRANT_URL": "   "}, clear=False):
            vdb.define_client()
            vdb.define_client()
        self.assertEqual(client_cls.call_count, 1)

        client_cls.reset_mock()
        with mock.patch.dict(os.environ, {}, clear=True):
            vdb.define_client()
            vdb.define_client()
        self.assertEqual(client_cls.call_count, 0)

    def test_embed_resets_previous_embeddings(self):
        mod, _ = _load_rag_code()
        embeddata = mod.EmbedData(batch_size=2)
        embeddata.embed_model.get_text_embedding_batch.side_effect = [
            [[1.0], [2.0]],
            [[3.0]],
        ]
        embeddata.embed(["a", "b"])
        self.assertEqual(embeddata.embeddings, [[1.0], [2.0]])
        embeddata.embed(["c"])
        self.assertEqual(embeddata.contexts, ["c"])
        self.assertEqual(embeddata.embeddings, [[3.0]])

    def test_ingest_rejects_mismatched_lengths(self):
        mod, _ = _load_rag_code()
        vdb = mod.QdrantVDB_QB("docs", vector_dim=1)
        vdb.client = mock.MagicMock()
        embeddata = mock.Mock(contexts=["a", "b"], embeddings=[[0.1]])
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            vdb.ingest_data(embeddata, doc_id="doc-1")
        vdb.client.upload_collection.assert_not_called()

    def test_constructors_and_ingest_validate_params_and_dimensions(self):
        mod, _ = _load_rag_code()
        with self.assertRaisesRegex(ValueError, "batch_size"):
            mod.EmbedData(batch_size=0)
        with self.assertRaisesRegex(ValueError, "collection_name"):
            mod.QdrantVDB_QB("   ")
        with self.assertRaisesRegex(ValueError, "vector_dim"):
            mod.QdrantVDB_QB("docs", vector_dim=0)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            mod.QdrantVDB_QB("docs", batch_size=-1)
        for bad_int in (True, False, 1.5, "2"):
            with self.assertRaisesRegex(ValueError, "batch_size"):
                list(mod.batch_iterate([1, 2], bad_int))
            with self.assertRaisesRegex(ValueError, "vector_dim"):
                mod.QdrantVDB_QB("docs", vector_dim=bad_int)
            with self.assertRaisesRegex(ValueError, "batch_size"):
                mod.QdrantVDB_QB("docs", batch_size=bad_int)
        for bad_str in (123, "   ", None):
            with self.assertRaisesRegex(ValueError, "collection_name"):
                mod.QdrantVDB_QB(bad_str)
        mod.HuggingFaceEmbedding.reset_mock()
        for bad_model in ("   ", 123, None):
            with self.assertRaisesRegex(ValueError, "embed_model_name"):
                mod.EmbedData(embed_model_name=bad_model)
        mod.HuggingFaceEmbedding.assert_not_called()
        mod.SambaNovaCloud.reset_mock()
        for bad_llm in ("   ", 123, None):
            with self.assertRaisesRegex(ValueError, "llm_name"):
                mod.RAG(mock.Mock(), llm_name=bad_llm)
        mod.SambaNovaCloud.assert_not_called()

        vdb = mod.QdrantVDB_QB("docs", vector_dim=2)
        vdb.client = mock.MagicMock()
        vdb.ingest_data(mock.Mock(contexts=[], embeddings=[]))
        vdb.client.upload_collection.assert_not_called()
        vdb.client.update_collection.assert_not_called()

        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            vdb.ingest_data(mock.Mock(contexts=["a"], embeddings=[[0.1, 0.2, 0.3]]))
        vdb.client.upload_collection.assert_not_called()

    def test_generate_context_handles_non_sequence_search_result(self):
        mod, _ = _load_rag_code()
        rag = object.__new__(mod.RAG)
        rag.retriever = mock.Mock()
        for bad in (None, 42, {"hits": []}):
            rag.retriever.search.return_value = bad
            self.assertEqual(rag.generate_context("q"), "")

    def test_ingest_and_search_isolate_doc_id(self):
        mod, _ = _load_rag_code()
        vdb = mod.QdrantVDB_QB("docs", vector_dim=1, batch_size=2)
        vdb.client = mock.MagicMock()

        embeddata = mock.Mock()
        embeddata.contexts = ["chunk a", "chunk b", "chunk c"]
        embeddata.embeddings = [[0.1], [0.2], [0.3]]
        embeddata.embed_model.get_query_embedding.return_value = [0.5]

        vdb.ingest_data(embeddata, doc_id="doc-123")
        self.assertEqual(vdb.client.upload_collection.call_count, 2)
        first_call = vdb.client.upload_collection.call_args_list[0].kwargs
        second_call = vdb.client.upload_collection.call_args_list[1].kwargs
        self.assertEqual(
            first_call["payload"],
            [{"context": "chunk a", "doc_id": "doc-123"}, {"context": "chunk b", "doc_id": "doc-123"}],
        )
        self.assertEqual(len(first_call["ids"]), 2)
        self.assertEqual(len(second_call["ids"]), 1)
        all_ids = first_call["ids"] + second_call["ids"]
        self.assertEqual(len(set(all_ids)), 3)

        # Deterministic IDs on re-ingest
        vdb.client.upload_collection.reset_mock()
        vdb.ingest_data(embeddata, doc_id="doc-123")
        re_ids = (
            vdb.client.upload_collection.call_args_list[0].kwargs["ids"]
            + vdb.client.upload_collection.call_args_list[1].kwargs["ids"]
        )
        self.assertEqual(all_ids, re_ids)

        retriever = mod.Retriever(vector_db=vdb, embeddata=embeddata, doc_id="doc-123")
        retriever.search("hello")
        q_filter = vdb.client.query_points.call_args.kwargs["query_filter"]
        self.assertIsNotNone(q_filter)

    def test_rag_guards_blank_query_and_malformed_payloads(self):
        mod, _ = _load_rag_code()
        retriever = mock.Mock()
        rag = mod.RAG(retriever=retriever)
        for bad in (None, "", "   ", 123):
            with self.assertRaisesRegex(ValueError, "blank"):
                rag.query(bad)
        retriever.search.assert_not_called()

        retriever.search.return_value = [
            mock.Mock(payload="not-a-dict"),
            mock.Mock(payload={"context": 123}),
        ]
        self.assertEqual(rag.generate_context("q"), "")
        retriever.search.return_value = [
            mock.Mock(payload={"context": "chunk 1"}),
            mock.Mock(payload={"context": "chunk 2"}),
        ]
        self.assertEqual(rag.generate_context("q"), "chunk 1\n\n---\n\nchunk 2")


if __name__ == "__main__":
    unittest.main()
