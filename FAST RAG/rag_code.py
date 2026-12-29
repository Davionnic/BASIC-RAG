import os
import uuid

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.sambanovasystems import SambaNovaCloud
from qdrant_client import QdrantClient, models


_EMBEDDED_CLIENT = None


def _require_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_non_blank_str(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} cannot be blank")
    return value.strip()


def batch_iterate(lst, batch_size):
    batch_size = _require_positive_int(batch_size, "batch_size")
    for i in range(0, len(lst), batch_size):
        yield lst[i : i + batch_size]


class EmbedData:
    def __init__(self, embed_model_name="BAAI/bge-large-en-v1.5", batch_size=32):
        embed_model_name = _require_non_blank_str(embed_model_name, "embed_model_name")
        batch_size = _require_positive_int(batch_size, "batch_size")
        self.embed_model_name = embed_model_name
        self.embed_model = HuggingFaceEmbedding(
            model_name=self.embed_model_name,
            trust_remote_code=True,
            cache_folder="./hf_cache",
        )
        self.batch_size = batch_size
        self.embeddings = []

    def embed(self, contexts):
        self.contexts = contexts
        self.embeddings = []
        for batch_context in batch_iterate(contexts, self.batch_size):
            batch_embeddings = self.embed_model.get_text_embedding_batch(batch_context)
            self.embeddings.extend(batch_embeddings)


class QdrantVDB_QB:
    def __init__(self, collection_name, vector_dim=1024, batch_size=512):
        self.collection_name = _require_non_blank_str(collection_name, "collection_name")
        self.vector_dim = _require_positive_int(vector_dim, "vector_dim")
        self.batch_size = _require_positive_int(batch_size, "batch_size")

    def define_client(self):
        global _EMBEDDED_CLIENT
        url = os.getenv("QDRANT_URL", "").strip()
        if url:
            self.client = QdrantClient(url=url, prefer_grpc=url.rstrip("/").endswith(":6334"))
        else:
            # ponytail: reuse the embedded client so re-uploads don't hit Qdrant's folder lock
            if _EMBEDDED_CLIENT is None:
                _EMBEDDED_CLIENT = QdrantClient(path="./qdrant_storage")
            self.client = _EMBEDDED_CLIENT

    def create_collection(self):
        if self.client.collection_exists(collection_name=self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_dim,
                distance=models.Distance.DOT,
                on_disk=True,
            ),
            optimizers_config=models.OptimizersConfigDiff(
                default_segment_number=5,
                indexing_threshold=0,
            ),
            quantization_config=models.BinaryQuantization(
                binary=models.BinaryQuantizationConfig(always_ram=True),
            ),
        )

    def ingest_data(self, embeddata, doc_id=None):
        if len(embeddata.contexts) != len(embeddata.embeddings):
            raise ValueError(
                f"Context/embedding length mismatch: {len(embeddata.contexts)} contexts vs "
                f"{len(embeddata.embeddings)} embeddings"
            )
        if not embeddata.contexts:
            return
        for idx, vec in enumerate(embeddata.embeddings):
            if len(vec) != self.vector_dim:
                raise ValueError(
                    f"Embedding dimension mismatch at index {idx}: "
                    f"expected {self.vector_dim}, got {len(vec)}"
                )
        offset = 0
        for batch_context, batch_embeddings in zip(
            batch_iterate(embeddata.contexts, self.batch_size),
            batch_iterate(embeddata.embeddings, self.batch_size),
        ):
            payload = [
                {"context": context, "doc_id": doc_id}
                if doc_id is not None
                else {"context": context}
                for context in batch_context
            ]
            kwargs = {
                "collection_name": self.collection_name,
                "vectors": batch_embeddings,
                "payload": payload,
            }
            if doc_id is not None:
                kwargs["ids"] = [
                    str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{offset + i}"))
                    for i in range(len(batch_context))
                ]
            self.client.upload_collection(**kwargs)
            offset += len(batch_context)

        self.client.update_collection(
            collection_name=self.collection_name,
            optimizer_config=models.OptimizersConfigDiff(indexing_threshold=20000),
        )


class Retriever:
    def __init__(self, vector_db, embeddata, doc_id=None):
        self.vector_db = vector_db
        self.embeddata = embeddata
        self.doc_id = doc_id

    def search(self, query):
        query_embedding = self.embeddata.embed_model.get_query_embedding(query)
        query_filter = None
        if self.doc_id is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=self.doc_id),
                    )
                ]
            )
        return self.vector_db.client.query_points(
            collection_name=self.vector_db.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            search_params=models.SearchParams(
                quantization=models.QuantizationSearchParams(
                    ignore=False,
                    rescore=True,
                    oversampling=2.0,
                )
            ),
            limit=2,
            timeout=1000,
        ).points


class RAG:
    def __init__(self, retriever, llm_name="Meta-Llama-3.3-70B-Instruct"):
        self.retriever = retriever
        self.llm_name = _require_non_blank_str(llm_name, "llm_name")
        self.llm = SambaNovaCloud(
            model=self.llm_name,
            temperature=0.7,
            context_window=100000,
        )
        self.qa_prompt_tmpl_str = (
            "Context information is below.\n"
            "---------------------\n"
            "{context}\n"
            "---------------------\n"
            "Given the context information above I want you to think step by step to answer "
            "the query in a crisp manner, in case you don't know the answer say 'I don't know!'.\n"
            "Query: {query}\n"
            "Answer: "
        )

    def generate_context(self, query):
        result = self.retriever.search(query)
        if not isinstance(result, (list, tuple)):
            return ""
        contexts = []
        for entry in result[:2]:
            payload = getattr(entry, "payload", None)
            if not isinstance(payload, dict):
                continue
            text = payload.get("context")
            if isinstance(text, str) and text.strip():
                contexts.append(text)
        return "\n\n---\n\n".join(contexts)

    def query(self, query):
        cleaned = (query or "").strip() if isinstance(query, str) else ""
        if not cleaned:
            raise ValueError("Query must not be blank.")
        context = self.generate_context(query=cleaned)
        prompt = self.qa_prompt_tmpl_str.format(context=context, query=cleaned)
        return self.llm.stream_complete(prompt)
