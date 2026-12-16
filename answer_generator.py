from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore

from RAG.document import format_context, retrieve_documents
from llm import llm
from prompts import RAG_PROMPT, SYSTEM_PROMPT


def _extract_text(content: str | list[str | dict]) -> str:
    """Normalize AIMessage.content into a plain string."""
    if isinstance(content, str):
        return content.strip()
    parts = [
        item if isinstance(item, str) else str(item.get("text", ""))
        for item in content
    ]
    return "\n".join(part for part in parts if part).strip()


def generate_answer(
    question: str,
    vector_store: InMemoryVectorStore,
    k: int = 8,
) -> tuple[str, list[Document]]:
    """Retrieve semantic + lexical context for `question` and generate an LLM answer."""
    relevant_docs = retrieve_documents(question, vector_store, k=k)
    context = format_context(relevant_docs)

    formatted_prompt = RAG_PROMPT.format(
        context=context or "No relevant context found in the document.",
        question=question,
    )

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=formatted_prompt),
    ])

    return _extract_text(response.content), relevant_docs
