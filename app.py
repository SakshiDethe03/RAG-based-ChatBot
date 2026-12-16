import os
import tempfile

import streamlit as st

from RAG.document import build_vector_store, create_embeddings
from answer_generator import generate_answer

st.set_page_config(page_title="RAG-based ChatBot", page_icon="📄")
st.title("RAG-based ChatBot")


@st.cache_resource
def get_embeddings():
    """Load and cache the embedding model across Streamlit reruns."""
    return create_embeddings()


def _index_uploaded_pdf(uploaded_file) -> None:
    """Save uploaded PDF to a temp file and index it into the vector store."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        temp_path = tmp_file.name

    try:
        store = build_vector_store(
            file_path=temp_path,
            embeddings=get_embeddings(),
        )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    st.session_state.vector_store = store
    st.session_state.source_label = uploaded_file.name
    st.session_state.messages = []


def _index_url(url: str) -> None:
    """Load and index a document from an http(s) URL."""
    cleaned_url = url.strip()
    if not cleaned_url.startswith(("http://", "https://")):
        raise ValueError("Please enter a valid URL starting with http:// or https://.")

    store = build_vector_store(
        file_path=cleaned_url,
        embeddings=get_embeddings(),
    )
    st.session_state.vector_store = store
    st.session_state.source_label = cleaned_url
    st.session_state.messages = []


if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "source_label" not in st.session_state:
    st.session_state.source_label = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Document Source")
    source_type = st.radio(
        "Choose input type",
        options=["Upload PDF", "Document URL"],
    )

    uploaded_file = None
    doc_url = ""

    if source_type == "Upload PDF":
        uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    else:
        doc_url = st.text_input(
            "Enter document URL",
            placeholder="https://arxiv.org/pdf/2408.09869",
        )

    top_k = st.slider("Context chunks to retrieve (k)", min_value=1, max_value=15, value=8)

    if st.button("Process Document", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading, splitting, and indexing document..."):
                if source_type == "Upload PDF":
                    if uploaded_file is None:
                        st.warning("Please upload a PDF file first.")
                    else:
                        _index_uploaded_pdf(uploaded_file)
                        st.success(f"Indexed: {uploaded_file.name}")
                else:
                    if not doc_url.strip():
                        st.warning("Please enter a document URL first.")
                    else:
                        _index_url(doc_url)
                        st.success("Document indexed successfully.")
        except Exception as exc:
            st.error(f"Failed to process document: {exc}")

if st.session_state.vector_store is None:
    st.info("Upload a PDF or enter a document URL in the sidebar, then click **Process Document**.")
else:
    st.caption(f"Active document: `{st.session_state.source_label}`")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved Context"):
                    for idx, chunk in enumerate(message["sources"], start=1):
                        st.markdown(f"**Chunk {idx}**")
                        st.write(chunk)

    question = st.chat_input("Ask a question about the document...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                try:
                    answer, docs = generate_answer(
                        question,
                        st.session_state.vector_store,
                        k=top_k,
                    )
                    sources = [doc.page_content for doc in docs]
                except Exception as exc:
                    answer = f"Error generating answer: {exc}"
                    sources = []

            st.write(answer)
            if sources:
                with st.expander("Retrieved Context"):
                    for idx, chunk in enumerate(sources, start=1):
                        st.markdown(f"**Chunk {idx}**")
                        st.write(chunk)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
