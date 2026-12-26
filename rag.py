"""RAG pipeline over the PDFs in ./policies."""

from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

POLICY_DIR = Path(__file__).parent / "policies"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "claude-haiku-5-5"

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about insurance policy documents.\n"
            "Use only the context below. If it does not contain the answer, say you "
            "could not find it in the policy documents.\n"
            "Each excerpt starts with the name of its document. Do not apply the terms "
            "of one plan to another. If the question depends on the plan and none is "
            "named, answer for each relevant plan.\n"
            "Name the documents you used.\n\n"
            "<context>\n{context}\n</context>",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's last message as a standalone search query, using the "
            "conversation to resolve references. Reply with the query only.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


def get_llm() -> ChatAnthropic:
    # Haiku 5.5 rejects non-default temperature/top_p/top_k, so none are set.
    return ChatAnthropic(model=LLM_MODEL, max_tokens=4096, effort="low")



def load_chunks():
    """Load every policy PDF and split it into chunks tagged with the document name."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.pdf")):
        title = path.stem.replace("_", " ").title()
        for chunk in splitter.split_documents(PyPDFLoader(str(path)).load()):
            # The name goes into the embedded text so similar plans stay distinct.
            chunk.page_content = f"[{title}]\n{chunk.page_content}"
            chunk.metadata["source"] = path.name
            chunks.append(chunk)
    if not chunks:
        raise ValueError(f"No readable PDF text found in {POLICY_DIR}")
    return chunks


def build_vector_store() -> InMemoryVectorStore:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    return InMemoryVectorStore.from_documents(load_chunks(), embeddings)


def retrieve(store: InMemoryVectorStore, question: str, history: list, k: int):
    """Return the k chunks most relevant to the question, resolving follow-ups first."""
    query = question
    if history:
        rewrite = REWRITE_PROMPT | get_llm() | StrOutputParser()
        query = rewrite.invoke({"history": history, "question": question}).strip() or question
    return store.similarity_search(query, k=k)


def stream_answer(question: str, history: list, docs: list):
    """Yield the answer text piece by piece."""
    chain = ANSWER_PROMPT | get_llm()
    inputs = {
        "context": "\n\n".join(d.page_content for d in docs),
        "history": history,
        "question": question,
    }
    stop_reason = None
    for chunk in chain.stream(inputs):
        stop_reason = chunk.response_metadata.get("stop_reason") or stop_reason
        if chunk.text:
            yield str(chunk.text)

    if stop_reason == "refusal":
        yield "\n\n_The model declined to answer this request._"
    elif stop_reason == "max_tokens":
        yield "\n\n_The answer was cut off at the length limit._"
