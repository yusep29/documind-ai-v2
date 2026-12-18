"""Shared retrieval and grounded-answer pipeline used by API and evaluation."""
from app.engine import retrieve, ask_ollama


def answer_question(question: str, collection: str = 'default', top_k: int = 5,
                    strategy: str = 'dense', rerank: bool = False) -> dict:
    contexts = retrieve(question, collection, top_k, strategy, rerank)
    if not contexts:
        return {'answer': 'Informasi tidak ditemukan dalam dokumen yang tersedia.', 'contexts': []}
    relevant = [c for c in contexts if c.get('distance', 0) <= 0.85 or strategy == 'hybrid']
    if not relevant:
        return {'answer': 'Informasi yang relevan tidak ditemukan dalam dokumen yang tersedia.', 'contexts': contexts}
    return {'answer': ask_ollama(question, relevant), 'contexts': relevant}
