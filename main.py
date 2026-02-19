from app.loader import load_pdf
from app.splitter import split_documents
from app.embeddings import get_embeddings
from app.vector_store import create_vector_store, load_vector_store
from app.llm import get_llm
from app.rag_pipline import generate_answer

import os

PDF_PATH = "data/sample.pdf"

def setup_vector_store():
    documents = load_pdf(PDF_PATH)
    docs = split_documents(documents)
    embeddings = get_embeddings()
    vectorstore = create_vector_store(docs, embeddings)
    return vectorstore

def main():
    if not os.path.exists("faiss_index"):
        print("Creating vector store...")
        vectorstore = setup_vector_store()
    else:
        embeddings = get_embeddings()
        vectorstore = load_vector_store(embeddings)

    llm = get_llm()

    print("\n📄 PDF Chatbot Ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break

        answer = generate_answer(query, vectorstore, llm)
        print("\nBot:", answer, "\n")

if __name__ == "__main__":
    main()
