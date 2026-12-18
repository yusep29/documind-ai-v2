"""Build isolated fixed/recursive collections from a PDF directory and run retrieval ablations."""
import argparse, subprocess, sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description='Ablation chunking Fixed vs Recursive dan retrieval Dense vs Hybrid')
    p.add_argument('pdf_dir', type=Path, help='Folder berisi PDF jurnal sumber')
    p.add_argument('--cases', default='evaluation/ground_truth.json')
    p.add_argument('--prefix', default='uas')
    p.add_argument('--top-k', type=int, default=5)
    args = p.parse_args()
    pdfs = sorted(args.pdf_dir.glob('*.pdf'))
    if not pdfs: raise SystemExit(f'Tidak ada PDF ditemukan di {args.pdf_dir}')
    for chunking in ('fixed', 'recursive'):
        collection = f'{args.prefix}_{chunking}'
        print(f'\n=== Index {len(pdfs)} PDF: {chunking} -> {collection} ===')
        for pdf in pdfs:
            subprocess.run([sys.executable, 'ingest.py', str(pdf), '--collection', collection, '--chunking', chunking], check=True)
        for retrieval in ('dense', 'hybrid'):
            print(f'\n=== Evaluate {collection} / {retrieval} ===')
            subprocess.run([sys.executable, 'evaluate.py', '--cases', args.cases, '--collection', collection,
                            '--retrieval', retrieval, '--top-k', str(args.top_k)], check=True)
    print('\nEksperimen selesai. Bandingkan CSV di evaluation/results/.')

if __name__ == '__main__': main()
