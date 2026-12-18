"""CLI entry point for indexing source documents into a named Chroma collection."""
import argparse
from pathlib import Path
from app.ingest import ingest_document


def main():
    p = argparse.ArgumentParser(description='Index PDF/DOCX/TXT/CSV into DocuMind ChromaDB')
    p.add_argument('file', type=Path)
    p.add_argument('--collection', default='default')
    p.add_argument('--chunking', choices=['fixed', 'recursive'], default='fixed')
    args = p.parse_args()
    if not args.file.is_file():
        p.error(f'File tidak ditemukan: {args.file}')
    print(ingest_document(args.file, args.file.name, args.collection, args.chunking))

if __name__ == '__main__': main()
