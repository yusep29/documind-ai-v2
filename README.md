# DocuMind AI 2.1 — Research Journal Analysis Assistant

DocuMind AI adalah aplikasi chatbot untuk analisis jurnal penelitian berbasis **Retrieval-Augmented Generation (RAG)**. Aplikasi ini membantu pengguna mencari informasi, memahami isi jurnal, dan memperoleh jawaban berdasarkan dokumen penelitian yang telah diindeks.

Backend menggunakan FastAPI, Ollama, Sentence Transformers, ChromaDB, BM25, dan opsi Cross-Encoder reranking. Antarmuka pengguna menggunakan HTML, CSS, dan JavaScript.

## 1. Fitur Utama

- Ekstraksi dokumen PDF, DOCX, TXT, dan CSV.
- Text preprocessing dan chunking dokumen.
- Fixed-size dan Recursive chunking.
- Transformer-based embedding menggunakan Sentence Transformers.
- Dense Retrieval menggunakan ChromaDB.
- Hybrid Retrieval menggunakan BM25 dan Dense Retrieval.
- Reciprocal Rank Fusion (RRF).
- Cross-Encoder reranking.
- Jawaban berbasis RAG dengan konteks dokumen.
- Evaluasi performa chatbot menggunakan ground truth.
- Eksperimen perbandingan strategi chunking dan retrieval.

## 2. Arsitektur Proyek

```text
DocuMind_AI/
├── app.py
├── app/
│   ├── main.py
│   ├── engine.py
│   ├── ingest.py
│   ├── rag_pipeline.py
│   ├── chunking.py
│   └── retrieval.py
├── evaluation/
│   ├── evaluate.py
│   ├── ground_truth.json
│   └── results/
├── frontend/
│   └── index.html
├── storage/
│   ├── chroma/
│   └── uploads/
├── journals/
├── run_experiments.py
├── requirements.txt
├── .env.example
└── README.md
```

**Fungsi komponen utama:**

| File | Fungsi |
|---|---|
| `app.py` | Entry point aplikasi |
| `app/main.py` | REST API dan web application |
| `app/engine.py` | Engine retrieval dan komunikasi dengan Ollama |
| `app/ingest.py` | Ekstraksi dan indexing dokumen |
| `app/rag_pipeline.py` | Pipeline retrieval dan generation yang digunakan chatbot dan evaluator |
| `app/chunking.py` | Strategi Fixed-size dan Recursive chunking |
| `app/retrieval.py` | Dense, Hybrid, dan Cross-Encoder reranking |
| `evaluation/evaluate.py` | Evaluasi otomatis berdasarkan ground truth |
| `run_experiments.py` | Eksperimen perbandingan konfigurasi RAG |

## 3. Persyaratan Sistem

- Python 3.11 atau 3.12.
- Ollama.
- Model LLM `qwen2.5:3b`.
- RAM yang mencukupi untuk menjalankan embedding model dan LLM secara lokal.

Unduh model Ollama:

```bash
ollama pull qwen2.5:3b
```

Buat virtual environment:

```bash
python -m venv .venv
```

Aktifkan virtual environment.

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependency:

```bash
pip install -r requirements.txt
```

Konfigurasi environment:

```bash
copy .env.example .env
```

Sesuaikan konfigurasi pada `.env` jika diperlukan.

Model embedding Sentence Transformers akan diunduh ketika pertama kali digunakan, kecuali sudah tersedia di cache lokal.

## 4. Menjalankan Aplikasi

Pastikan Ollama sudah aktif dan model tersedia.

Jalankan:

```bash
python app.py
```

Buka aplikasi melalui browser:

```text
http://127.0.0.1:8000
```

Dokumentasi API:

```text
http://127.0.0.1:8000/docs
```

Alternatif menjalankan menggunakan Uvicorn:

```bash
python -m uvicorn app.main:app --reload
```

## 5. Dataset dan ChromaDB

Database ChromaDB disimpan pada:

```text
storage/chroma/
```

Dokumen yang sedang diproses atau diunggah disimpan sementara pada:

```text
storage/uploads/
```

Dataset jurnal penelitian disimpan pada folder:

```text
journals/
```

**Catatan penting:**

- Collection `default` digunakan sebagai knowledge base utama aplikasi.
- Database lama tetap dipertahankan ketika aplikasi dijalankan.
- Jangan menghapus atau menimpa direktori ChromaDB ketika aplikasi sedang berjalan.
- Backup database sebelum menjalankan migrasi atau eksperimen besar.
- Eksperimen chunking menggunakan collection terpisah agar tidak mengganggu collection utama.

## 6. Ground Truth dan Dataset Evaluasi

Ground truth digunakan untuk mengukur performa chatbot berdasarkan pertanyaan dan jawaban acuan yang telah ditentukan.

File:

```text
evaluation/ground_truth.json
```

Dataset evaluasi terdiri dari 20 pertanyaan:

| Kategori | Jumlah | Tujuan |
|---|---:|---|
| Single-hop | 10 | Menguji kemampuan menemukan fakta dari satu sumber |
| Multi-hop | 5 | Menguji kemampuan menggabungkan informasi dari beberapa sumber |
| Out-of-domain | 5 | Menguji kemampuan sistem menolak pertanyaan di luar cakupan dokumen |
| **Total** | **20** | |

Setiap kasus memuat:

- `id`: identitas pertanyaan.
- `type`: kategori pengujian.
- `question`: pertanyaan yang diberikan kepada chatbot.
- `reference_answer`: jawaban acuan.
- `expected_source_ids`: nama dokumen yang diharapkan menjadi sumber jawaban.
- `should_refuse`: penanda apakah sistem seharusnya menolak menjawab.
- `evidence`: bukti atau kutipan pendukung jawaban.

Untuk pertanyaan out-of-domain, gunakan:

```json
{
  "expected_source_ids": [],
  "should_refuse": true
}
```

Pastikan jawaban acuan dan sumber pendukung telah diverifikasi terhadap jurnal penelitian.

## 7. Menjalankan Evaluasi

Evaluator utama berada di:

```text
evaluation/evaluate.py
```

Jalankan dari root folder proyek:

```bash
python evaluation/evaluate.py
```

Evaluasi Fixed-Size Chunking:

```bash
python evaluation/evaluate.py --collection default --retrieval dense --top-k 5
```

Evaluasi Recursive Chunking:

```bash
python evaluation/evaluate.py --collection uas_recursive --retrieval dense --top-k 5
```

Konfigurasi Dense Retrieval:

```bash
python evaluation/evaluate.py --retrieval dense --top-k 5
```

Konfigurasi Hybrid Retrieval:

```bash
python evaluation/evaluate.py --retrieval hybrid --top-k 5
```

Mengaktifkan Cross-Encoder reranking:

```bash
python evaluation/evaluate.py --retrieval hybrid --top-k 5 --rerank
```

Memilih collection tertentu:

```bash
python evaluation/evaluate.py --collection default --retrieval dense --top-k 5
```

Parameter yang tersedia:

| Parameter | Fungsi | Default |
|---|---|---|
| `--cases` | Lokasi file ground truth | `evaluation/ground_truth.json` |
| `--collection` | Collection ChromaDB | `default` |
| `--top-k` | Jumlah hasil retrieval | `5` |
| `--retrieval` | Metode retrieval (`dense` atau `hybrid`) | `dense` |
| `--rerank` | Mengaktifkan Cross-Encoder | Nonaktif |
| `--output-dir` | Folder penyimpanan hasil | `evaluation/results` |

### 7.1 Output Evaluasi

Setiap proses evaluasi menghasilkan tiga file dengan timestamp dan konfigurasi run yang sama.

Lokasi:

```text
evaluation/
└── results/
    ├── evaluation_dense_k5_YYYYMMDD_HHMMSS.csv
    ├── evaluation_dense_k5_YYYYMMDD_HHMMSS_summary.json
    └── evaluation_dense_k5_YYYYMMDD_HHMMSS_details.json
```

Fungsi masing-masing file:

| File | Keterangan |
|---|---|
| CSV | Detail hasil evaluasi setiap pertanyaan |
| Summary JSON | Ringkasan metrik, konfigurasi, dan jumlah kasus |
| Details JSON | Jawaban chatbot, retrieved chunks, sumber, dan evidence |

### 7.2 Metrik Evaluasi

**Recall@K**

Mengukur proporsi sumber dokumen yang diharapkan dan berhasil ditemukan pada hasil retrieval teratas.

**Context Precision@K**

Mengukur proporsi dokumen hasil retrieval yang sesuai dengan sumber dokumen yang diharapkan.

**Refusal Accuracy**

Mengukur ketepatan sistem dalam menolak atau menjawab pertanyaan berdasarkan label `should_refuse`.

**Faithfulness**

Mengukur apakah jawaban chatbot didukung oleh konteks dokumen yang ditemukan.

**Answer Relevance**

Mengukur kesesuaian jawaban chatbot terhadap pertanyaan pengguna.

Faithfulness dan Answer Relevance disediakan untuk penilaian manual skala 1–5 pada CSV. Jangan menganggap keduanya telah dihitung otomatis.

## 8. Ablation Study dan Eksperimen

Eksperimen digunakan untuk membandingkan konfigurasi RAG.

Perbandingan yang direncanakan:

| Eksperimen | Konfigurasi |
|---|---|
| Chunking | Fixed-size vs Recursive |
| Retrieval | Dense vs Hybrid |
| Reranking | Reranking OFF vs ON |

Jalankan eksperimen chunking dan retrieval:

```bash
python run_experiments.py ./journals --cases evaluation/ground_truth.json
```

Script menggunakan collection eksperimen terpisah, yaitu:

```text
uas_fixed
uas_recursive
```

Collection `default` tidak digunakan sebagai target penimpaan eksperimen.

Seluruh eksperimen membutuhkan waktu pemrosesan dan penggunaan disk karena dokumen perlu diekstraksi, dipotong menjadi chunks, dan di-embedding kembali.

## 9. Interpretasi Hasil Evaluasi

Beberapa batasan perlu diperhatikan ketika membaca hasil:

1. Recall@K dan Context Precision@K menggunakan pencocokan nama file sumber pada tingkat dokumen, bukan relevansi chunk tingkat paragraf.
2. Faithfulness dan Answer Relevance membutuhkan penilaian manual yang konsisten.
3. Out-of-domain refusal diperiksa berdasarkan pola kalimat penolakan dan tetap membutuhkan validasi manual.
4. Pertanyaan yang gagal diproses tidak boleh dianggap sebagai pertanyaan yang berhasil dievaluasi.
5. Hasil eksperimen harus menyertakan konfigurasi model, metode retrieval, top-K, collection, dan jumlah kasus valid.
6. Jangan menyimpulkan konfigurasi terbaik sebelum seluruh eksperimen selesai dijalankan.

## 10. Format Dokumen yang Didukung

| Format | Dukungan |
|---|---|
| PDF berbasis teks | Ya |
| DOCX | Ya |
| TXT | Ya |
| CSV | Ya |
| PDF hasil scan gambar | Membutuhkan OCR tambahan |

PDF hasil scan yang hanya berisi gambar belum didukung oleh ekstraksi teks standar.

## 11. Catatan Pengembangan

DocuMind AI dikembangkan sebagai proyek penelitian dan implementasi chatbot analisis jurnal menggunakan pendekatan RAG.

Fokus pengembangan meliputi:

- Peningkatan relevansi hasil retrieval.
- Perbandingan strategi chunking.
- Perbandingan metode Dense dan Hybrid Retrieval.
- Evaluasi kualitas jawaban berdasarkan sumber dokumen.
- Pengujian kemampuan sistem dalam menangani pertanyaan di luar cakupan knowledge base.

**Penting:** hasil evaluasi harus berasal dari pengujian aktual. Jangan menggunakan angka ilustrasi sebagai hasil eksperimen penelitian.
