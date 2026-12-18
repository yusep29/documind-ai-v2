import re
import uuid
from pathlib import Path
from typing import Any

import chromadb
import fitz
import pandas as pd
import requests
from docx import Document as DocxDocument
from sentence_transformers import SentenceTransformer

from app.chunking import make_chunks
from app.config import settings
from app.preprocessing import clean_text
from app.retrieval import dense_search, hybrid_search, rerank_results

# Models are loaded once per API process. First startup downloads embedding weights.
embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PATH)


def extract_file(path: Path) -> list[dict[str, Any]]:
    ext, pages = path.suffix.lower(), []
    if ext == ".pdf":
        with fitz.open(path) as pdf:
            for i, page in enumerate(pdf):
                text = clean_text(page.get_text("text"))
                if text:
                    pages.append({"text": text, "page": i + 1})
    elif ext == ".docx":
        doc = DocxDocument(path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = clean_text("\n".join(parts))
        if text:
            pages.append({"text": text, "page": None})
    elif ext == ".txt":
        text = clean_text(path.read_text(encoding="utf-8-sig", errors="replace"))
        if text:
            pages.append({"text": text, "page": None})
    elif ext == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not frame.empty:
            header = "Kolom: " + ", ".join(str(c) for c in frame.columns)
            rows = [f"Baris {idx + 2}: " + " | ".join(f"{col}: {row[col]}" for col in frame.columns)
                    for idx, row in frame.iterrows()]
            pages.append({"text": clean_text(header + "\n" + "\n".join(rows)), "page": None})
    else:
        raise ValueError("Format tidak didukung. Gunakan PDF, DOCX, TXT, atau CSV.")
    return pages


def collection_name(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "-", name.strip().lower()).strip("-_")
    safe = re.sub(r"-+", "-", safe)[:40]
    if len(safe) < 3:
        raise ValueError("Nama collection minimal 3 karakter (huruf/angka).")
    return safe


def get_collection(name: str):
    return chroma_client.get_or_create_collection(name=collection_name(name), metadata={"hnsw:space": "cosine"})


def ingest(path: Path, original_name: str, collection: str, chunking: str = "fixed") -> dict:
    pages = extract_file(path)
    chunks = make_chunks(pages, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP, chunking)
    if not chunks:
        raise ValueError("Tidak ada teks yang dapat diekstrak. Jika PDF berupa scan, diperlukan OCR.")
    col, doc_id = get_collection(collection), str(uuid.uuid4())
    texts = [c["text"] for c in chunks]
    vectors = embedding_model.encode(texts, normalize_embeddings=True).tolist()
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "filename": original_name, "chunk_index": i,
                  "page": c["page"] if c["page"] is not None else 0, "chunking": chunking}
                 for i, c in enumerate(chunks)]
    col.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas)
    return {"document_id": doc_id, "filename": original_name, "chunks": len(chunks), "chunking": chunking}


def list_documents(collection: str) -> list[dict]:
    data, docs = get_collection(collection).get(include=["metadatas"]), {}
    for meta in data.get("metadatas") or []:
        if not meta:
            continue
        did = meta["doc_id"]
        if did not in docs:
            docs[did] = {"document_id": did, "filename": meta["filename"], "chunks": 0,
                         "chunking": meta.get("chunking", "fixed")}
        docs[did]["chunks"] += 1
    return list(docs.values())


def delete_document(collection: str, doc_id: str) -> bool:
    col = get_collection(collection)
    found = col.get(where={"doc_id": doc_id}, include=[])
    if not found.get("ids"):
        return False
    col.delete(ids=found["ids"])
    return True


def retrieve(question: str, collection: str, top_k: int | None = None,
             strategy: str = "dense", rerank: bool = False) -> list[dict]:
    col = get_collection(collection)
    if not col.count():
        return []
    vector = embedding_model.encode([question], normalize_embeddings=True).tolist()[0]
    k = top_k or settings.TOP_K
    if strategy == "dense":
        items = dense_search(col, vector, k)
    elif strategy == "hybrid":
        items = hybrid_search(col, question, vector, k)
    else:
        raise ValueError("Retrieval strategy harus 'dense' atau 'hybrid'.")
    if rerank:
        items = rerank_results(question, items, settings.RERANKER_MODEL)[:k]
    return items


def ask_ollama(question: str, contexts: list[dict]) -> str:
    context_text = "\n\n".join(
        f"[Sumber {i+1}: {c['filename']}" + (f", halaman {c['page']}" if c.get("page") else "") + f"]\n{c['text']}"
        for i, c in enumerate(contexts))
    prompt = f"""Kamu adalah asisten analisis jurnal penelitian yang menjawab dalam Bahasa Indonesia.
Jawab pertanyaan HANYA berdasarkan CONTEXT yang diberikan. Jangan mengarang atau mengisi celah dengan pengetahuan luar.
Jika bukti tidak tersedia, katakan bahwa informasi tidak ditemukan dalam dokumen yang tersedia.
Jika membandingkan penelitian, jelaskan perbedaan metode, dataset, metrik, dan keterbatasan hanya jika tertulis dalam sumber.
Sertakan sitasi [Sumber n] pada klaim yang relevan. Jangan membuat nomor halaman sendiri.

CONTEXT:
{context_text}

PERTANYAAN:
{question}

JAWABAN:"""
    response = requests.post(f"{settings.OLLAMA_HOST.rstrip('/')}/api/chat",
        json={"model": settings.OLLAMA_MODEL, "messages": [{"role": "user", "content": prompt}],
              "stream": False, "options": {"temperature": 0.2}}, timeout=300)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()
