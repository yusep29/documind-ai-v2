"""Document extraction and indexing functions for DocuMind AI."""
from pathlib import Path
from typing import Any
import pandas as pd
import fitz
from docx import Document as DocxDocument
from app.chunking import make_chunks
from app.preprocessing import clean_text
from app.config import settings
from app.engine import embedding_model, get_collection
import uuid


def extract_file(path: Path) -> list[dict[str, Any]]:
    ext, pages = path.suffix.lower(), []
    if ext == '.pdf':
        with fitz.open(path) as pdf:
            for i, page in enumerate(pdf):
                text = clean_text(page.get_text('text'))
                if text:
                    pages.append({'text': text, 'page': i + 1})
    elif ext == '.docx':
        doc = DocxDocument(path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(' | '.join(cell.text.strip() for cell in row.cells))
        text = clean_text('\n'.join(parts))
        if text: pages.append({'text': text, 'page': None})
    elif ext == '.txt':
        text = clean_text(path.read_text(encoding='utf-8-sig', errors='replace'))
        if text: pages.append({'text': text, 'page': None})
    elif ext == '.csv':
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not frame.empty:
            header = 'Kolom: ' + ', '.join(str(c) for c in frame.columns)
            rows = [f"Baris {idx + 2}: " + ' | '.join(f'{col}: {row[col]}' for col in frame.columns) for idx, row in frame.iterrows()]
            pages.append({'text': clean_text(header + '\n' + '\n'.join(rows)), 'page': None})
    else:
        raise ValueError('Format tidak didukung. Gunakan PDF, DOCX, TXT, atau CSV.')
    return pages


def ingest_document(path: Path, original_name: str, collection: str, chunking: str = 'fixed') -> dict:
    if chunking not in {'fixed', 'recursive'}:
        raise ValueError("Strategi chunking harus 'fixed' atau 'recursive'.")
    pages = extract_file(path)
    chunks = make_chunks(pages, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP, chunking)
    if not chunks:
        raise ValueError('Tidak ada teks yang dapat diekstrak. Jika PDF berupa scan, diperlukan OCR.')
    col = get_collection(collection)
    doc_id = str(uuid.uuid4())
    texts = [c['text'] for c in chunks]
    vectors = embedding_model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
    ids = [f'{doc_id}_{i}' for i in range(len(chunks))]
    metas = [{'doc_id': doc_id, 'filename': original_name, 'chunk_index': i,
              'page': c['page'] if c['page'] is not None else 0, 'chunking': chunking} for i, c in enumerate(chunks)]
    # Chroma add is batched to avoid oversized requests on large PDFs.
    batch = 256
    for start in range(0, len(ids), batch):
        end = start + batch
        col.add(ids=ids[start:end], documents=texts[start:end], embeddings=vectors[start:end], metadatas=metas[start:end])
    return {'document_id': doc_id, 'filename': original_name, 'chunks': len(chunks), 'chunking': chunking}
