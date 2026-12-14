import sys
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import time
import uuid
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from agent_graph import build_rag_graph

load_dotenv()
if "GOOGLE_API_KEY" not in os.environ:
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass

st.set_page_config(page_title="Agentic Corrective RAG", page_icon="🧠", layout="wide")
st.title("🧠 Agentic Corrective RAG (LangGraph)")
st.caption("Multi-Document Research Assistant with Self-Grading, Query Rewriting & Stateful Memory")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


def index_multiple_pdfs(uploaded_files):
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    for uf in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            for p in pages:
                p.metadata["source_name"] = uf.name
            chunks = text_splitter.split_documents(pages)
            all_chunks.extend(chunks)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    if not all_chunks:
        return None, 0

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vectorstore = None
    last_err = None
    for attempt in range(3):
        try:
            vectorstore = Chroma.from_documents(
                documents=all_chunks,
                embedding=embeddings,
                collection_name=f"crag_{uuid.uuid4().hex[:8]}"
            )
            break
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))

    if vectorstore is None:
        raise last_err

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    return build_rag_graph(retriever), len(all_chunks)


with st.sidebar:
    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        current_names = sorted([f.name for f in uploaded_files])
        if current_names != st.session_state.indexed_files:
            with st.spinner("Indexing documents & compiling LangGraph..."):
                try:
                    agent, total_chunks = index_multiple_pdfs(uploaded_files)
                    if agent is None:
                        st.error("No extractable text found in the uploaded PDF(s). Please upload text-based PDFs.")
                    else:
                        st.session_state.agent = agent
                        st.session_state.indexed_files = current_names
                        st.session_state.chat_history = []
                        st.session_state.thread_id = str(uuid.uuid4())
                        st.success(f"Indexed {len(current_names)} PDF(s) ({total_chunks} chunks)")
                except Exception as e:
                    st.error(f"Failed to index PDFs due to a temporary API error. Please try again.\n\nDetails: `{type(e).__name__}`")

    st.divider()
    st.markdown(f"**Active Session Thread:** `{st.session_state.thread_id[:8]}`")
    if st.button("New Conversation Thread"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.rerun()

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if "trace" in item and item["trace"]:
            with st.expander("🔍 LangGraph Execution Trace"):
                st.code("  -->  ".join(item["trace"]), language="text")
        if "sources" in item and item["sources"]:
            with st.expander("📚 Verified Context Chunks"):
                for i, doc in enumerate(item["sources"], 1):
                    src = doc.metadata.get("source_name", "PDF")
                    pg = doc.metadata.get("page", 0) + 1
                    st.markdown(f"**{i}. {src} (Page {pg})**\n> {doc.page_content[:350]}...")

if prompt := st.chat_input("Ask across your documents (supports follow-up questions)..."):
    if st.session_state.agent is None:
        st.warning("Upload at least one PDF in the sidebar first.")
    elif not os.environ.get("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is missing. Set it in .env locally or Streamlit Cloud Secrets.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph agent (Retrieve -> Grade -> Generate)..."):
                config = {"configurable": {"thread_id": st.session_state.thread_id}}

                prev_state = st.session_state.agent.get_state(config)
                prev_trace_len = len(prev_state.values.get("trace", [])) if prev_state and prev_state.values else 0

                result = None
                last_error = None
                for attempt in range(3):
                    try:
                        result = st.session_state.agent.invoke(
                            {
                                "messages": [HumanMessage(content=prompt)],
                                "question": prompt
                            },
                            config=config
                        )
                        break
                    except Exception as e:
                        last_error = e
                        time.sleep(2 * (attempt + 1))

                if result is None:
                    st.error(
                        f"Gemini API is temporarily overloaded or unavailable. Please try asking again in a few seconds.\n\n"
                        f"Details: `{type(last_error).__name__}`"
                    )
                    st.stop()

                answer = result["messages"][-1].content
                full_trace = result.get("trace", [])
                turn_trace = full_trace[prev_trace_len:]
                docs = result.get("documents", [])

                st.markdown(answer)
                with st.expander("🔍 LangGraph Execution Trace", expanded=True):
                    st.code("  -->  ".join(turn_trace), language="text")

                if docs:
                    with st.expander("📚 Verified Context Chunks"):
                        for i, doc in enumerate(docs, 1):
                            src = doc.metadata.get("source_name", "PDF")
                            pg = doc.metadata.get("page", 0) + 1
                            st.markdown(f"**{i}. {src} (Page {pg})**\n> {doc.page_content[:350]}...")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "trace": turn_trace,
            "sources": docs
        })
