from app.config import TOP_K

def generate_answer(query, vectorstore, llm):
    results = vectorstore.similarity_search(query, k=TOP_K)

    context = "\n".join([doc.page_content for doc in results])

    prompt = f"""
    Answer ONLY from the context below.
    If the answer is not in the context, say "I don't know."

    Context:
    {context}

    Question:
    {query}
    """

    response = llm.invoke(prompt)
    return response.content
