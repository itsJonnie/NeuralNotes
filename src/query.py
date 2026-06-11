import os
import argparse
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import requests
from typing import Sequence, Optional
from langchain_core.documents import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors.base import BaseDocumentCompressor

load_dotenv()

VECTOR_DB_PATH = "./vector_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")

class OpenRouterReranker(BaseDocumentCompressor):
    top_k: int = 3
    
    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Optional[any] = None,
    ) -> Sequence[Document]:
        openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        if not openrouter_api_key:
            return documents[:self.top_k]
            
        doc_texts = [doc.page_content for doc in documents]
        
        payload = {
            "model": "nvidia/llama-nemotron-rerank-vl-1b-v2:free",
            "query": query,
            "documents": doc_texts,
            "top_n": self.top_k
        }
        
        headers = {
            "Authorization": f"Bearer {openrouter_api_key}",
            "Content-Type": "application/json"
        }
        
        print(f"Reranking {len(documents)} documents using NVIDIA Nemotron...")
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/rerank",
                headers=headers,
                json=payload
            )
            if response.status_code != 200:
                print(f"Reranking API error: {response.text}")
                return documents[:self.top_k]
                
            results = response.json().get("results", [])
            compressed_docs = []
            for res in results:
                idx = res.get("index")
                relevance_score = res.get("relevance_score")
                doc = documents[idx]
                doc.metadata["relevance_score"] = relevance_score
                compressed_docs.append(doc)
            return compressed_docs
        except Exception as e:
            print(f"Reranking request failed: {e}")
            return documents[:self.top_k]

def query_rag(question: str):
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key or openrouter_api_key == "sk-or-v1-...":
        print("Error: OPENROUTER_API_KEY not found in .env file.")
        return

    print("Loading vector database...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    
    # Retrieve top 10 chunks to send to the reranker
    retriever = db.as_retriever(search_kwargs={"k": 10})
    compressor = OpenRouterReranker(top_k=3)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=retriever
    )

    print("Initializing LLM via OpenRouter...")
    llm = ChatOpenAI(
        openai_api_base="https://openrouter.ai/api/v1",
        openai_api_key=openrouter_api_key,
        model_name=OPENROUTER_MODEL,
        max_tokens=500
    )

    system_prompt = (
        "You are an assistant for question-answering tasks based on academic study materials. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know based on the provided context.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    print("Building RAG chain...")
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(compression_retriever, question_answer_chain)

    print(f"\nQuestion: {question}\n")
    print("Generating answer...\n")
    
    response = rag_chain.invoke({"input": question})
    
    print("Answer:")
    print("-" * 50)
    print(response["answer"])
    print("-" * 50)
    
    print("\nSources used:")
    for doc in response.get("context", []):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        print(f"- {source} (Page {page})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query the NeuralNotes RAG application.")
    parser.add_argument("question", type=str, help="The question to ask")
    args = parser.parse_args()
    
    query_rag(args.question)
