from langchain_groq import ChatGroq
from app.config import GROQ_API_KEY

def get_llm():
    return ChatGroq(
        temperature=0,
        model="llama-3.3-70b-versatile",
        groq_api_key=GROQ_API_KEY
    )
