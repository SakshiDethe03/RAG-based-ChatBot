from collections import Counter
import math
import re

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langchain_docling.loader import DoclingLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

FILE_PATH = r"C:\Users\SAKSHI\Desktop\Govt. Internships\DRDO Internship\CAIR DRDO Internship.pdf"

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "does",
    "for", "from", "how", "in", "into", "is", "it", "of", "on", "or",
    "that", "the", "their", "this", "to", "what", "when", "where", "which",
    "who", "why", "with",
})


def document_loader(
    file_path: str | None = None,
    doc_loader: DoclingLoader | None = None,
) -> list[Document]:
    """Load documents from a local file path or http(s) URL using DoclingLoader."""
    if doc_loader is None:
        source = file_path or FILE_PATH
        doc_loader = DoclingLoader(file_path=source)

    return doc_loader.load()


def extract_section_label(doc: Document) -> str:
    """Return a readable section breadcrumb from Docling metadata, if present."""
    dl_meta = doc.metadata.get("dl_meta")
    if isinstance(dl_meta, dict):
        headings = dl_meta.get("headings")
        if isinstance(headings, list) and headings:
            return " > ".join(str(h) for h in headings if h)
    return ""


def text_splitter(documents: list[Document]) -> list[Document]:
    """Split documents into overlapping token-bounded chunks preserving section headers."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=450,
        chunk_overlap=80,
    )
    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        section = extract_section_label(chunk)
        if section and not chunk.page_content.startswith(f"[Section: {section}]"):
            chunk.page_content = f"[Section: {section}]\n{chunk.page_content}"

    return chunks


def create_embeddings() -> HuggingFaceEmbeddings:
    """Create the normalized HuggingFace sentence-transformer embeddings model."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def vector_storage(
    embeddings: Embeddings,
    chunks: list[Document],
) -> InMemoryVectorStore:
    """Embed and store document chunks in an in-memory vector store."""
    if not chunks:
        raise ValueError("No text chunks were extracted from the provided document.")

    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(documents=chunks)
    return vector_store


def get_retriever(
    vector_store: InMemoryVectorStore,
    k: int = 8,
) -> VectorStoreRetriever:
    """Create a diversity-aware MMR retriever from the vector store."""
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": max(24, k * 3),
            "lambda_mult": 0.65,
        },
    )


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms, skipping common stopwords."""
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS]


def _lexical_search(
    query: str,
    vector_store: InMemoryVectorStore,
    limit: int,
) -> list[Document]:
    """Rank stored chunks by BM25-like term overlap to complement semantic search."""
    query_terms = _tokenize(query)
    if not query_terms or not vector_store.store:
        return []

    records = list(vector_store.store.values())
    doc_tokens = [_tokenize(rec["text"]) for rec in records]
    avg_len = sum(len(toks) for toks in doc_tokens) / max(len(doc_tokens), 1)

    doc_freq: Counter[str] = Counter()
    for toks in doc_tokens:
        doc_freq.update(set(toks))

    num_docs = len(records)
    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, dict]] = []

    for rec, toks in zip(records, doc_tokens):
        if not toks:
            continue
        tf_counts = Counter(toks)
        doc_len = len(toks)
        score = 0.0
        for term in set(query_terms):
            tf = tf_counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freq[term]
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / max(avg_len, 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / denom)

        if score > 0.0:
            scored.append((score, rec))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        Document(
            id=rec["id"],
            page_content=rec["text"],
            metadata=rec["metadata"],
        )
        for _, rec in scored[:limit]
    ]


def _doc_key(doc: Document) -> str:
    """Stable deduplication key for Document instances."""
    return str(doc.id) if doc.id is not None else doc.page_content


def retrieve_documents(
    query: str,
    vector_store: InMemoryVectorStore,
    k: int = 8,
) -> list[Document]:
    """Retrieve top-k chunks using Reciprocal Rank Fusion of MMR and lexical search."""
    candidate_k = min(max(k * 2, 12), max(len(vector_store.store), k))
    retriever = get_retriever(vector_store, k=candidate_k)
    semantic_docs = retriever.invoke(query)
    lexical_docs = _lexical_search(query, vector_store, limit=candidate_k)

    rrf_scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}
    rrf_k = 60

    for rank, doc in enumerate(semantic_docs, start=1):
        key = _doc_key(doc)
        docs_by_key[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(lexical_docs, start=1):
        key = _doc_key(doc)
        docs_by_key[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    ranked_keys = sorted(rrf_scores, key=lambda key: rrf_scores[key], reverse=True)
    return [docs_by_key[key] for key in ranked_keys[:k]]


def format_context(documents: list[Document]) -> str:
    """Format retrieved Document chunks with explicit chunk boundaries."""
    formatted_chunks = [
        f"[Chunk {idx}]\n{doc.page_content}"
        for idx, doc in enumerate(documents, start=1)
    ]
    return "\n\n---\n\n".join(formatted_chunks)


def retrieve_context(
    query: str,
    vector_store: InMemoryVectorStore,
    k: int = 8,
) -> str:
    """Retrieve and format the top-k relevant chunks into a single context string."""
    relevant_docs = retrieve_documents(query, vector_store, k=k)
    return format_context(relevant_docs)


def build_vector_store(
    file_path: str | None = None,
    doc_loader: DoclingLoader | None = None,
    embeddings: Embeddings | None = None,
) -> InMemoryVectorStore:
    """Run the full load -> split -> embed -> store pipeline."""
    documents = document_loader(file_path=file_path, doc_loader=doc_loader)
    chunks = text_splitter(documents)
    emb = embeddings if embeddings is not None else create_embeddings()
    return vector_storage(emb, chunks)


if __name__ == "__main__":
    store = build_vector_store()
    sample_query = "What is this document about?"
    context = retrieve_context(sample_query, store, k=8)
    print(context)
