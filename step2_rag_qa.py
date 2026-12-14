import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
persist_dir = "./chroma_db"

# 1. Load existing vector DB if available, otherwise embed the PDF once
if os.path.exists(persist_dir) and os.listdir(persist_dir):
    print("Loading existing ChromaDB...")
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
else:
    print("Embedding PDF into ChromaDB...")
    loader = PyPDFLoader("sample.pdf")
    pages = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(pages)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 2. Build the RAG chain
prompt = ChatPromptTemplate.from_template(
    "Answer the question based ONLY on the following context:\n\n"
    "{context}\n\n"
    "Question: {question}"
)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 3. Interactive CMD chat loop
print("\nPDF Chatbot Ready! Type 'exit' to quit.\n")
while True:
    question = input("You: ").strip()
    if not question:
        continue
    if question.lower() in ["exit", "quit", "q"]:
        print("Goodbye!")
        break

    answer = rag_chain.invoke(question)
    print(f"\nAI: {answer}\n")