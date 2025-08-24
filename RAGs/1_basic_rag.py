import os
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "documents", "Harry_Potter.txt")
persistent_dir = os.path.join(current_dir, "db", "chroma_db")

if not os.path.exists(persistent_dir):
    print("Persistent dir does not exist. Initializing vector store..")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"The file {file_path} does not exist. Please check the path."
        )
    
    loader = TextLoader(file_path=file_path, encoding="utf-8")
    documents = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size = 1000, chunk_overlap = 50)
    docs = text_splitter.split_documents(documents=documents)

    print(f"Number of document chunks:{len(docs)}")
    print(f"sample chunks: {docs[0].page_content}")

    print(f"Creating embeddings")
    embeddings = HuggingFaceEmbeddings(model_name="thenlper/gte-small")

    db = Chroma.from_documents(
        docs, embedding=embeddings, persist_directory=persistent_dir
    )
    print("finished creating vector store")
else:
    print("vector embeddings already exists.")