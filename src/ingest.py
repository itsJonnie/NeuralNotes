import os
import argparse
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# Constants
VECTOR_DB_PATH = "./vector_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def ingest_pdf(pdf_path: str):
    if not os.path.exists(pdf_path):
        print(f"Error: File {pdf_path} not found.")
        return

    print(f"Loading PDF: {pdf_path}...")
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages.")

    print("Splitting text into chunks...")
    # Chunking strategy: 1000 characters per chunk with a 200 character overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    print(f"Initializing embedding model ({EMBEDDING_MODEL})...")
    # This will download the model locally the first time it runs
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("Storing embeddings in Chroma DB...")
    db = Chroma.from_documents(
        chunks, 
        embeddings, 
        persist_directory=VECTOR_DB_PATH
    )
    db.persist()
    print(f"Successfully ingested {pdf_path} into Chroma DB!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a PDF into NeuralNotes RAG.")
    parser.add_argument("pdf_path", type=str, help="Path to the PDF file to ingest")
    args = parser.parse_args()
    
    ingest_pdf(args.pdf_path)
