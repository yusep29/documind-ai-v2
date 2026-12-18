"""Evaluate DocuMind AI against evaluation/ground_truth.json.

Outputs (one timestamped run):
- evaluation_results_*.csv: one row per test case (including skipped/failed cases)
- evaluation_summary_*.json: aggregate metrics and run metadata
- evaluation_details_*.json: full answers, retrieved chunks and evidence per case

Recall@K and Context Precision@K use expected_source_ids at DOCUMENT level.
Faithfulness and Answer Relevance are intentionally left for human scoring (1-5);
this script does not invent automated LLM-judge scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag_pipeline import answer_question

REFUSAL_MARKERS = (
    "tidak ditemukan dalam dokumen",
    "tidak tersedia dalam dokumen",
    "tidak memiliki informasi",
    "tidak dapat menjawab berdasarkan",
    "informasi yang relevan tidak ditemukan",
    "di luar cakupan dokumen",
    "tidak ada informasi",
)
PLACEHOLDER_MARKERS = ("[isi", "[placeholder", "isi pertanyaan", "todo", "tbd")


def norm_source(value: Any) -> str:
    """Normalize source names while preserving the filename (not directory)."""
    return Path(str(value or "")).name.strip().casefold()


def is_placeholder(question: str) -> bool:
    q = (question or "").strip().casefold()
    return not q or any(marker in q for marker in PLACEHOLDER_MARKERS)


def is_refusal(answer: str) -> bool:
    text = (answer or "").casefold()
    return any(marker in text for marker in REFUSAL_MARKERS)


def source_metrics(contexts: list[dict], expected_sources: list[str], k: int) -> tuple[float | None, float | None, list[str], list[str]]:
    """Return source-level Recall@K and Precision@K using unique filenames."""
    retrieved = list(dict.fromkeys(
        str(c.get("filename", "")).strip()
        for c in contexts[:k] if str(c.get("filename", "")).strip()
    ))
    expected = list(dict.fromkeys(str(x).strip() for x in expected_sources if str(x).strip()))
    if not expected:
        return None, None, retrieved, []
    expected_norm = {norm_source(x) for x in expected}
    retrieved_norm = {norm_source(x) for x in retrieved}
    hits = len(expected_norm & retrieved_norm)
    recall = hits / len(expected_norm)
    precision = hits / len(retrieved_norm) if retrieved_norm else 0.0
    return round(recall, 4), round(precision, 4), retrieved, sorted(expected_norm & retrieved_norm)


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases", []) if isinstance(data, dict) else data
    if not isinstance(cases, list) or not cases:
        raise ValueError("File ground truth harus berisi array 'cases' yang tidak kosong.")
    ids = [str(c.get("id", "")).strip() for c in cases]
    duplicates = sorted({x for x in ids if x and ids.count(x) > 1})
    if duplicates:
        raise ValueError("ID pertanyaan duplikat: " + ", ".join(duplicates))
    return cases


def safe_float_mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluasi RAG DocuMind AI menggunakan ground truth.")
    parser.add_argument("--cases", default="evaluation/ground_truth.json", help="Path file ground truth JSON")
    parser.add_argument("--collection", default="default")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval", choices=["dense", "hybrid"], default="dense")
    parser.add_argument("--rerank", action="store_true", help="Aktifkan Cross-Encoder reranking")
    parser.add_argument("--output-dir", default="evaluation/results")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k harus minimal 1")

    cases_path = Path(args.cases)
    if not cases_path.exists():
        print(f"File ground truth tidak ditemukan: {cases_path}", file=sys.stderr)
        return 2

    try:
        cases = load_cases(cases_path)
    except Exception as exc:
        print(f"Gagal membaca ground truth: {exc}", file=sys.stderr)
        return 2

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().astimezone()
    run_start = time.perf_counter()
    stamp = started_at.strftime("%Y%m%d_%H%M%S")
    prefix = f"evaluation_{args.retrieval}_k{args.top_k}_{stamp}"

    print("=" * 66)
    print("DOCUMIND AI - EVALUATION")
    print(f"Collection : {args.collection} | Retrieval: {args.retrieval} | Top-K: {args.top_k} | Rerank: {args.rerank}")
    print(f"Test cases : {len(cases)}")
    print("=" * 66, flush=True)

    rows: list[dict] = []
    details: list[dict] = []
    counts = defaultdict(int)

    for index, case in enumerate(cases, 1):
        case_id = str(case.get("id") or f"CASE{index:02d}")
        case_type = str(case.get("type", "unknown"))
        question = str(case.get("question", "")).strip()
        base = {
            "id": case_id, "type": case_type, "status": "pending", "question": question,
            "reference_answer": str(case.get("reference_answer", "")),
            "generated_answer": "",
            "expected_sources": "; ".join(case.get("expected_source_ids", []) or []),
            "retrieved_sources": "", f"recall_at_{args.top_k}": "",
            f"context_precision_at_{args.top_k}": "", "should_refuse": bool(case.get("should_refuse", False)),
            "system_refused": "", "refusal_correct": "", "faithfulness_1_to_5": "",
            "answer_relevance_1_to_5": "", "retrieved_chunks": 0,
            "retrieval": args.retrieval, "rerank": args.rerank, "duration_seconds": "", "error": "",
            "review_notes": "",
        }
        detail = {
            "id": case_id, "type": case_type, "question": question,
            "reference_answer": case.get("reference_answer", ""),
            "expected_source_ids": case.get("expected_source_ids", []) or [],
            "evidence": case.get("evidence", ""),
            "should_refuse": bool(case.get("should_refuse", False)),
            "generated_answer": None, "retrieved_sources": [], "retrieved_chunks": [],
            "recall_at_k": None, "context_precision_at_k": None,
            "system_refused": None, "refusal_correct": None,
            "status": "pending", "error": None,
        }

        if is_placeholder(question):
            base["status"] = "skipped_placeholder"
            detail["status"] = "skipped_placeholder"
            counts["skipped"] += 1
            print(f"[{index}/{len(cases)}] Lewati {case_id}: pertanyaan kosong/placeholder", flush=True)
            rows.append(base); details.append(detail)
            continue

        case_start = time.perf_counter()
        print(f"[{index}/{len(cases)}] {case_id} ({case_type}) - {question[:100]}", flush=True)
        try:
            result = answer_question(question, args.collection, args.top_k, args.retrieval, args.rerank)
            answer = str(result.get("answer", ""))
            contexts = result.get("contexts", []) or []
            expected = case.get("expected_source_ids", []) or []
            recall, precision, retrieved_names, matched_sources = source_metrics(contexts, expected, args.top_k)
            refused = is_refusal(answer)
            refusal_expected = bool(case.get("should_refuse", False))
            elapsed = round(time.perf_counter() - case_start, 3)

            base.update({
                "status": "completed", "generated_answer": answer,
                "retrieved_sources": "; ".join(retrieved_names),
                f"recall_at_{args.top_k}": "" if recall is None else recall,
                f"context_precision_at_{args.top_k}": "" if precision is None else precision,
                "system_refused": refused, "refusal_correct": refused == refusal_expected,
                "retrieved_chunks": len(contexts), "duration_seconds": elapsed,
            })
            detail.update({
                "status": "completed", "generated_answer": answer,
                "retrieved_sources": retrieved_names, "matched_expected_sources": matched_sources,
                "recall_at_k": recall, "context_precision_at_k": precision,
                "system_refused": refused, "refusal_correct": refused == refusal_expected,
                "duration_seconds": elapsed,
                "retrieved_chunks": [
                    {"rank": rank, "filename": c.get("filename"), "page": c.get("page"),
                     "chunk_index": c.get("chunk_index"), "distance": c.get("distance"),
                     "text": c.get("text", "")}
                    for rank, c in enumerate(contexts, 1)
                ],
            })
            counts["completed"] += 1
            counts["refusal_correct"] += int(refused == refusal_expected)
            print(f"    selesai dalam {elapsed:.1f}s | chunks={len(contexts)} | Recall@{args.top_k}={recall if recall is not None else 'N/A'}", flush=True)
        except Exception as exc:
            elapsed = round(time.perf_counter() - case_start, 3)
            message = f"{type(exc).__name__}: {exc}"
            base.update({"status": "failed", "duration_seconds": elapsed, "error": message})
            detail.update({"status": "failed", "duration_seconds": elapsed, "error": message,
                           "traceback": traceback.format_exc()})
            counts["failed"] += 1
            print(f"    GAGAL setelah {elapsed:.1f}s: {message}", flush=True)

        rows.append(base)
        details.append(detail)

    total_duration = round(time.perf_counter() - run_start, 3)
    completed = [r for r in rows if r["status"] == "completed"]
    recalls = [float(r[f"recall_at_{args.top_k}"]) for r in completed if r[f"recall_at_{args.top_k}"] != ""]
    precisions = [float(r[f"context_precision_at_{args.top_k}"]) for r in completed if r[f"context_precision_at_{args.top_k}"] != ""]
    refusal_cases = [r for r in completed if r["should_refuse"] is not None]
    refusal_accuracy = (sum(bool(r["refusal_correct"]) for r in refusal_cases) / len(refusal_cases)) if refusal_cases else None

    by_type: dict[str, dict] = {}
    for case_type in sorted({r["type"] for r in rows}):
        subset = [r for r in completed if r["type"] == case_type]
        subset_recalls = [float(r[f"recall_at_{args.top_k}"]) for r in subset if r[f"recall_at_{args.top_k}"] != ""]
        subset_precisions = [float(r[f"context_precision_at_{args.top_k}"]) for r in subset if r[f"context_precision_at_{args.top_k}"] != ""]
        by_type[case_type] = {
            "total": sum(1 for r in rows if r["type"] == case_type),
            "completed": len(subset),
            "skipped": sum(1 for r in rows if r["type"] == case_type and r["status"] == "skipped_placeholder"),
            "failed": sum(1 for r in rows if r["type"] == case_type and r["status"] == "failed"),
            f"mean_recall_at_{args.top_k}": safe_float_mean(subset_recalls),
            f"mean_context_precision_at_{args.top_k}": safe_float_mean(subset_precisions),
            "refusal_accuracy": (round(sum(bool(r["refusal_correct"]) for r in subset) / len(subset), 4)
                                 if subset else None),
        }

    summary = {
        "project": "DocuMind AI", "run_id": prefix,
        "started_at": started_at.isoformat(), "duration_seconds": total_duration,
        "configuration": {"collection": args.collection, "retrieval": args.retrieval,
                           "top_k": args.top_k, "rerank": args.rerank,
                           "ground_truth_file": str(cases_path)},
        "counts": {"total": len(cases), "completed": len(completed),
                   "skipped_placeholder": sum(1 for r in rows if r["status"] == "skipped_placeholder"),
                   "failed": sum(1 for r in rows if r["status"] == "failed")},
        "metrics": {
            f"mean_recall_at_{args.top_k}": safe_float_mean(recalls),
            f"mean_context_precision_at_{args.top_k}": safe_float_mean(precisions),
            "refusal_accuracy": round(refusal_accuracy, 4) if refusal_accuracy is not None else None,
            "faithfulness_mean_1_to_5": None,
            "answer_relevance_mean_1_to_5": None,
            "manual_scoring_note": "Faithfulness dan Answer Relevance belum dinilai otomatis. Isi kolom 1-5 pada CSV setelah meninjau jawaban dan bukti sumber.",
        },
        "by_question_type": by_type,
        "metric_definitions": {
            "recall_at_k": "Proporsi expected source PDF yang muncul pada top-K hasil retrieval (tingkat dokumen).",
            "context_precision_at_k": "Proporsi nama PDF unik pada top-K yang termasuk expected_source_ids.",
            "refusal_accuracy": "Proporsi kasus yang keputusan refusal-nya sesuai should_refuse.",
        },
    }

    csv_path = outdir / f"{prefix}.csv"
    summary_path = outdir / f"{prefix}_summary.json"
    details_path = outdir / f"{prefix}_details.json"
    fieldnames = list(rows[0].keys()) if rows else ["id", "type", "status", "question"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    write_json(summary_path, summary)
    write_json(details_path, {"run_id": prefix, "cases": details})

    print("\n" + "=" * 66)
    print("RINGKASAN EVALUASI")
    print(f"Total: {len(cases)} | Selesai: {len(completed)} | Dilewati: {summary['counts']['skipped_placeholder']} | Gagal: {summary['counts']['failed']}")
    print(f"Mean Recall@{args.top_k}: {summary['metrics'][f'mean_recall_at_{args.top_k}']}")
    print(f"Mean Context Precision@{args.top_k}: {summary['metrics'][f'mean_context_precision_at_{args.top_k}']}")
    print(f"Refusal accuracy: {summary['metrics']['refusal_accuracy']}")
    print("Faithfulness & Answer Relevance: belum dinilai (kolom manual di CSV).")
    print(f"Durasi total: {total_duration:.1f} detik")
    print("\nFile hasil:")
    print(f"CSV     : {csv_path.resolve()}")
    print(f"Summary : {summary_path.resolve()}")
    print(f"Details : {details_path.resolve()}")
    print("=" * 66)

    return 0 if summary["counts"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
