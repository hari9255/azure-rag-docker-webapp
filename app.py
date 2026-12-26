"""Streamlit chat UI for the policy RAG pipeline."""

import os

import anthropic
import streamlit as st

import rag

st.set_page_config(page_title="Policy assistant", page_icon=":material/policy:")


@st.cache_resource(show_spinner="Indexing policy documents...")
def get_store(signature: tuple):
    # `signature` changes when a PDF is added, removed or edited, which rebuilds the index.
    return rag.build_vector_store()


def show_sources(sources: list):
    with st.expander(f"Sources ({len(sources)} excerpts)"):
        for source, page, text in sources:
            st.markdown(f"**{source}**, page {page}")
            st.text(text)


st.title("Policy assistant")
st.caption("Ask about the insurance documents in the policies folder.")

if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("ANTHROPIC_API_KEY is not set. Add it to a `.env` file next to app.py and reload.")
    st.stop()

pdfs = sorted(rag.POLICY_DIR.glob("*.pdf"))
store = get_store(tuple((p.name, p.stat().st_mtime) for p in pdfs))

st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("Documents")
    for pdf in pdfs:
        st.markdown(f"- {pdf.name}")
    top_k = st.slider("Excerpts to retrieve", 2, 10, 6)
    if st.button("Clear chat", icon=":material/delete:"):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

if question := st.chat_input("e.g. Is flood damage covered under Plan A?"):
    history = [(m["role"], m["content"]) for m in st.session_state.messages[-6:]]

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching policies..."):
                docs = rag.retrieve(store, question, history, top_k)
            answer = st.write_stream(rag.stream_answer(question, history, docs))
        except anthropic.AuthenticationError:
            st.error("Anthropic rejected the API key. Check ANTHROPIC_API_KEY in `.env`.")
            st.stop()
        except anthropic.APIError as error:
            st.error(f"The request to Claude failed: {error}")
            st.stop()

        sources = [
            (d.metadata["source"], d.metadata.get("page", 0) + 1, d.page_content) for d in docs
        ]
        show_sources(sources)

    # Saved only after success, so a failed request leaves no half turn in the history.
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources},
    ]
