"""Public import surface for the shared DocuMind RAG pipeline."""
from app.rag_pipeline import answer_question
from app.engine import retrieve, ask_ollama
__all__ = ['answer_question', 'retrieve', 'ask_ollama']
