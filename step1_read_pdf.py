from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the PDF
loader = PyPDFLoader("sample.pdf")
pages = loader.load()

print(f"Total pages loaded: {len(pages)}")
print(f"Preview of Page 1:\n{pages[0].page_content[:300]}...\n")

# 2. Split the text into smaller chunks for RAG
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = text_splitter.split_documents(pages)

print(f"Total chunks created: {len(chunks)}")
print(f"Sample Chunk 1:\n{chunks[0].page_content}")