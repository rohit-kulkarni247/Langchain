import os
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader,
)
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()
current_dir = os.path.dirname(os.path.abspath(__file__))
docs_dir = os.path.join(current_dir, "documents")   # now a folder, not a single file
persistent_dir = os.path.join(current_dir, "db", "multi_input_db")

def load_document(file_path: str):
    """Detect file type and load accordingly"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        return TextLoader(file_path=file_path, encoding="utf-8").load()
    elif ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext in [".docx", ".doc"]:
        return UnstructuredWordDocumentLoader(file_path).load()
    elif ext == ".md":
        return UnstructuredMarkdownLoader(file_path).load()
    else:
        print(f"Skipping unsupported file: {file_path}")
        return []

if not os.path.exists(persistent_dir):
    print("Persistent dir does not exist. Initializing vector store..")

    if not os.path.exists(docs_dir):
        raise FileNotFoundError(
            f"The folder {docs_dir} does not exist. Please check the path."
        )

    all_documents = []
    for filename in os.listdir(docs_dir):
        file_path = os.path.join(docs_dir, filename)
        if os.path.isfile(file_path):
            print(f"Loading file: {filename}")
            all_documents.extend(load_document(file_path))

    if not all_documents:
        raise RuntimeError("No supported documents found to process.")

    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents=all_documents)

    print(f"Total number of document chunks: {len(docs)}")
    print(f"Sample chunk: {docs[0].page_content[:200]}...")

    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="thenlper/gte-small")

    db = Chroma.from_documents(
        docs, embedding=embeddings, persist_directory=persistent_dir
    )
    print("Finished creating vector store.")
else:
    print("Vector embeddings already exist.")
