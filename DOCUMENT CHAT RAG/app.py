import os
import tempfile
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SYSTEM_PROMPT = (
    "You answer strictly from the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Cite the source file names you used."
)


def _safe_source_name(name):
    if name is not None and not isinstance(name, str):
        raise ValueError(f"Invalid upload filename: {name!r}")
    normalized = (name or "").replace("\\", "/")
    if "\x00" in normalized or normalized.endswith(("/", "/.")):
        raise ValueError(f"Invalid upload filename: {name!r}")
    safe = Path(normalized).name.strip()
    if safe in {"", ".", ".."}:
        raise ValueError(f"Invalid upload filename: {name!r}")
    return safe


def load_docs(files):
    if not files:
        return []
    docs = []
    for f in files:
        safe_name = _safe_source_name(f.name)
        suffix = os.path.splitext(safe_name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            path = tmp.name
        try:
            with open(path, "wb") as out:
                out.write(f.getvalue())
            loader = PyPDFLoader(path) if suffix == ".pdf" else TextLoader(path, encoding="utf-8")
            for d in loader.load():
                d.metadata["source"] = safe_name
                docs.append(d)
        finally:
            if os.path.exists(path):
                os.unlink(path)
    return docs


def build_retriever(files, embed_model):
    if not isinstance(embed_model, str) or not embed_model.strip():
        raise ValueError("Embedding model name cannot be blank.")
    embed_model = embed_model.strip()
    docs = load_docs(files)
    if not docs:
        raise ValueError("No text could be extracted from the uploaded files.")
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    ).split_documents(docs)
    if not chunks:
        raise ValueError("No text could be extracted from the uploaded files.")
    store = FAISS.from_documents(chunks, OllamaEmbeddings(model=embed_model))
    return store.as_retriever(search_kwargs={"k": 4})


def answer(question, retriever, chat_model, *, on_evidence=None):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be blank.")
    cleaned = question.strip()
    if not isinstance(chat_model, str) or not chat_model.strip():
        raise ValueError("Chat model name cannot be blank.")
    chat_model = chat_model.strip()
    raw_hits = retriever.invoke(cleaned)
    hits = raw_hits if isinstance(raw_hits, (list, tuple)) else []
    if not hits:
        yield "No relevant passages were found in the uploaded documents."
        return
    parts = []
    evidence = []
    for d in hits:
        raw_meta = getattr(d, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_source = meta.get("source")
        source = raw_source.strip() if isinstance(raw_source, str) and raw_source.strip() else "?"
        content = getattr(d, "page_content", None)
        content_text = content if isinstance(content, str) else ""
        parts.append(f"[{source}]\n{content_text}")
        if content_text.strip():
            page = meta.get("page")
            page = page + 1 if type(page) is int and page >= 0 else None
            evidence.append({"source": source, "page": page, "text": content_text})
    if on_evidence is not None:
        on_evidence(evidence)
    context = "\n\n".join(parts)
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {cleaned}"),
    ]
    for chunk in ChatOllama(model=chat_model, temperature=0).stream(messages):
        content = getattr(chunk, "content", None)
        if isinstance(content, str) and content:
            yield content


def show_evidence(passages):
    """Display the actual context supplied to the model, not invented citations."""
    if not passages:
        return
    with st.expander(f"Retrieved passages ({len(passages)})"):
        st.caption("These passages were sent to the model; verify the answer against them.")
        for number, passage in enumerate(passages, start=1):
            label = passage["source"]
            if passage["page"] is not None:
                label += f" | page {passage['page']}"
            # Uploaded filenames and document text are untrusted plain text.
            st.text(f"{number}. {label}")
            st.text(passage["text"])

st.set_page_config(page_title="Chat with your docs", page_icon="📄")
st.title("📄 Chat with your docs — local Llama 3.1")

with st.sidebar:
    st.header("Setup")
    chat_model = st.text_input("Chat model (Ollama)", value="llama3.1:8b")
    embed_model = st.text_input("Embedding model (Ollama)", value="nomic-embed-text")
    files = st.file_uploader(
        "Upload PDF / TXT / MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Process documents", disabled=not files):
        with st.spinner("Indexing..."):
            try:
                st.session_state.retriever = build_retriever(files, embed_model)
                st.session_state.messages = []
                st.session_state.evidence = {}
                st.success(f"Indexed {len(files)} file(s). Ask away.")
            except Exception as e:  # surface Ollama-down / parse errors to the user
                st.error(f"Could not index documents: {e}")
    st.caption("First run: `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text`")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("evidence", {})

for index, (role, text) in enumerate(st.session_state.messages):
    with st.chat_message(role) as message:
        message.write(text)
        if role == "assistant":
            show_evidence(st.session_state.evidence.get(index, []))

if prompt := st.chat_input("Ask a question about your documents"):
    cleaned = prompt.strip()
    if not cleaned:
        st.stop()
    if "retriever" not in st.session_state:
        st.warning("Upload documents and click **Process documents** first.")
        st.stop()
    st.chat_message("user").write(cleaned)
    with st.chat_message("assistant"):
        try:
            passages = []
            reply = st.write_stream(
                answer(cleaned, st.session_state.retriever, chat_model,
                       on_evidence=passages.extend)
            )
            if not isinstance(reply, str) or not reply.strip():
                st.error("Generation returned an empty response. Please try again.")
            else:
                st.session_state.messages.append(("user", cleaned))
                st.session_state.messages.append(("assistant", reply))
                st.session_state.evidence[len(st.session_state.messages) - 1] = passages
                show_evidence(passages)
        except Exception as e:
            st.error(f"Generation failed (is Ollama running?): {e}")
