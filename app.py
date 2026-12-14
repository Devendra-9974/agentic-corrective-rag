import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load GOOGLE_API_KEY from .env
load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="centered")
st.title("📄 Chat with Your PDF")
st.caption("Upload a PDF in the sidebar and ask questions grounded strictly in its content.")

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None

def build_retriever(uploaded_file):
    # Save uploaded PDF to a temporary file so PyPDFLoader can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(pages)

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        # Create an in-memory Chroma vectorstore for the uploaded PDF
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=f"pdf_{hash(uploaded_file.name)}"
        )
        return vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": 3, "score_threshold": 0.45}
        ), len(pages), len(chunks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# Sidebar for PDF upload
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None and st.session_state.current_file != uploaded_file.name:
        with st.spinner("Reading and embedding PDF..."):
            retriever, num_pages, num_chunks = build_retriever(uploaded_file)
            st.session_state.retriever = retriever
            st.session_state.current_file = uploaded_file.name
            st.session_state.messages = []  # Reset chat when a new PDF is uploaded
        st.success(f"Loaded **{uploaded_file.name}** ({num_pages} pages, {num_chunks} chunks)")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Build the RAG chain
prompt = ChatPromptTemplate.from_template(
    "You are a strict PDF assistant. Answer the question using ONLY the facts provided in the Context below.\n"
    "Do NOT use any outside knowledge or make assumptions.\n"
    "If the Context is empty or does not contain the answer, reply ONLY with: "
    "\"I cannot find the answer to that in the provided PDF.\"\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input box at the bottom
if question := st.chat_input("Ask a question about your PDF..."):
    if st.session_state.retriever is None:
        st.warning("Please upload a PDF file in the sidebar first.")
    else:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Retrieve relevant chunks & generate answer
        with st.chat_message("assistant"):
            with st.spinner("Searching PDF..."):
                docs = st.session_state.retriever.invoke(question)
                if not docs:
                    answer = "I cannot find the answer to that in the provided PDF."
                else:
                    rag_chain = (
                        {"context": lambda _: format_docs(docs), "question": RunnablePassthrough()}
                        | prompt
                        | llm
                        | StrOutputParser()
                    )
                    answer = rag_chain.invoke(question)

                st.markdown(answer)

                # Optional: show which page chunks were used
                if docs:
                    with st.expander("View retrieved PDF sources"):
                        for i, doc in enumerate(docs, 1):
                            page_num = doc.metadata.get("page", 0) + 1
                            st.markdown(f"**Source {i} (Page {page_num}):**\n> {doc.page_content[:300]}...")

        st.session_state.messages.append({"role": "assistant", "content": answer})