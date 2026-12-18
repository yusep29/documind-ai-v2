# Evaluation workspace

1. Salin dan lengkapi `ground_truth_template.json` setelah koleksi paper final tersedia.
2. Buat 20 kasus: 10 single-hop, 5 multi-hop, 5 out-of-domain.
3. Isi `expected_source_ids` dengan nama file yang memuat bukti jawaban.
4. Jalankan `python evaluation/evaluate.py` untuk membuat CSV pencatatan.
5. Jalankan setiap konfigurasi dengan pertanyaan yang sama. Catat jawaban, retrieved sources, latency, dan penilaian manual.

Jangan mengisi skor dengan perkiraan. Simpan bukti kutipan/chunk untuk setiap penilaian faithfulness dan relevance.
