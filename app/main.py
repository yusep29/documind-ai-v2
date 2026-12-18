import uuid
from pathlib import Path

import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings, BASE_DIR
from app.engine import list_documents, delete_document, collection_name, chroma_client
from app.ingest import ingest_document
from app.rag_pipeline import answer_question

app = FastAPI(title="DocuMind AI 2.0", version="2.0.0",
              description="Research journal analysis assistant using Transformer embeddings and RAG")

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    collection: str = "default"
    retrieval: str = "dense"
    rerank: bool = False
    top_k: int = Field(default=settings.TOP_K, ge=1, le=20)

@app.get("/api/health")
def health():
    try:
        r = requests.get(f"{settings.OLLAMA_HOST.rstrip('/')}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m.get("name") for m in r.json().get("models", [])]
        return {"status": "ok", "ollama": "connected", "configured_model": settings.OLLAMA_MODEL,
                "model_available": settings.OLLAMA_MODEL in models, "available_models": models,
                "version": "2.0.0"}
    except Exception as exc:
        return {"status": "degraded", "ollama": "disconnected", "error": str(exc), "version": "2.0.0"}

@app.get("/api/collections")
def collections():
    return {"collections": [c.name for c in chroma_client.list_collections()]}

@app.post("/api/collections")
def create_collection(name: str = Form(...)):
    try:
        safe = collection_name(name)
        chroma_client.get_or_create_collection(name=safe, metadata={"hnsw:space": "cosine"})
        return {"name": safe, "created": True}
    except ValueError as exc:
        raise HTTPException(400, str(exc))

@app.get("/api/documents")
def documents(collection: str = "default"):
    try:
        return {"documents": list_documents(collection)}
    except Exception as exc:
        raise HTTPException(400, str(exc))

@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...), collection: str = Form("default"),
                          chunking: str = Form("fixed")):
    original = Path(file.filename or "upload").name
    ext = Path(original).suffix.lower()
    if ext not in {".pdf", ".docx", ".txt", ".csv"}:
        raise HTTPException(400, "Format file harus PDF, DOCX, TXT, atau CSV.")
    if chunking not in {"fixed", "recursive"}:
        raise HTTPException(400, "Chunking harus fixed atau recursive.")
    safe_collection = collection_name(collection)
    dest_dir = Path(settings.UPLOAD_PATH) / safe_collection
    dest_dir.mkdir(parents=True, exist_ok=True)
    temp_path = dest_dir / f"{uuid.uuid4().hex}{ext}"
    try:
        content = await file.read()
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(413, "Ukuran file maksimal 25 MB.")
        temp_path.write_bytes(content)
        result = ingest_document(temp_path, original, safe_collection, chunking)
        return {"message": "Dokumen berhasil diproses.", **result, "collection": safe_collection}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Gagal memproses dokumen: {exc}")
    finally:
        if temp_path.exists():
            temp_path.unlink()

@app.delete("/api/documents/{doc_id}")
def remove_document(doc_id: str, collection: str = "default"):
    try:
        if not delete_document(collection, doc_id):
            raise HTTPException(404, "Dokumen tidak ditemukan.")
        return {"deleted": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, str(exc))

@app.post("/api/chat")
def chat(body: ChatRequest):
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Pertanyaan tidak boleh kosong.")
    try:
        result = answer_question(question, body.collection, body.top_k, body.retrieval, body.rerank)
        contexts = result["contexts"]
        if not contexts and chroma_client.get_or_create_collection(name=collection_name(body.collection)).count() == 0:
            return {"answer": "Belum ada dokumen dalam collection ini. Silakan upload jurnal terlebih dahulu.", "sources": []}
        sources = [{"filename": c["filename"], "page": c.get("page"), "excerpt": c["text"][:350],
                    "distance": round(c.get("distance", 0), 4),
                    "rerank_score": c.get("rerank_score")} for c in contexts]
        return {"answer": result["answer"], "sources": sources, "retrieval": body.retrieval, "reranked": body.rerank}
    except requests.RequestException as exc:
        raise HTTPException(503, f"Ollama tidak dapat dihubungi: {exc}")
    except Exception as exc:
        raise HTTPException(500, str(exc))

@app.get("/api/evaluation/summary")
def evaluation_summary():
    """Basic inventory endpoint; formal metrics are calculated by evaluation/evaluate.py."""
    names = [c.name for c in chroma_client.list_collections()]
    return {"collections": [{"name": name, "chunks": chroma_client.get_collection(name).count()} for name in names],
            "available_retrieval": ["dense", "hybrid"], "chunking_strategies": ["fixed", "recursive"],
            "reranker_available": True}

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "frontend" / "index.html")

app.mount("/static", StaticFiles(directory=BASE_DIR / "frontend"), name="static")
