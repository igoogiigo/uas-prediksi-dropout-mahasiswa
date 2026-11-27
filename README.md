# Deteksi Dini Risiko Drop-out Mahasiswa (CRISP-DM & Machine Learning)

**Proyek Akhir (UAS) — Mata Kuliah Kecerdasan Artifisial Sains Data Dasar**  
**Kelompok 3** • Universitas Pelita Harapan (UPH)  
**Dosen Pengampu:** Ardian Pamungkas, S.Kom., M.Kom.

---

## 🌐 Live Interactive Dashboard
👉 **[Buka Dashboard Interaktif (GitHub Pages)](https://igoogiigo.github.io/uas-prediksi-dropout-mahasiswa/)**

---

## 📦 Daftar File (Paket Lengkap)

| File | Deskripsi |
| :--- | :--- |
| [`index.html`](index.html) / [`Dashboard_Prediksi_Dropout_Mahasiswa.html`](Dashboard_Prediksi_Dropout_Mahasiswa.html) | Dashboard interaktif hasil analisis, Confusion Matrix, Drop-out Risk Coverage, & Simulator Risiko Mahasiswa. |
| [`UAS_Prediksi_Dropout_Mahasiswa.ipynb`](UAS_Prediksi_Dropout_Mahasiswa.ipynb) | Notebook Jupyter lengkap (CRISP-DM, evaluasi Enrolled & Graduate, Recall & Confusion Matrix, Risk Coverage, Early Warning Smt 1, Fairness Audit). |
| [`UAS_Prediksi_Dropout_Mahasiswa_Bahasa_Sederhana.pptx`](UAS_Prediksi_Dropout_Mahasiswa_Bahasa_Sederhana.pptx) | Slide presentasi (19 slide, bahasa lugas + grafik visual revisi). |
| [`UAS_Prediksi_Dropout_Mahasiswa.pptx`](UAS_Prediksi_Dropout_Mahasiswa.pptx) | Slide presentasi versi asli. |
| [`Laporan_Jurnal_UAS_Prediksi_Dropout_Mahasiswa.md`](Laporan_Jurnal_UAS_Prediksi_Dropout_Mahasiswa.md) | Laporan artikel jurnal kelompok (Introduction, Metode, Hasil Pembahasan, Kesimpulan, Daftar Pustaka). |
| [`grafik_evaluasi_enrolled_graduate.png`](grafik_evaluasi_enrolled_graduate.png) | Grafik evaluasi 3 kelas (Dropout, Enrolled, Graduate). |
| [`grafik_dropout_risk_coverage.png`](grafik_dropout_risk_coverage.png) | Grafik rumus & kumulatif Drop-out Risk Coverage (90,14%). |

---

## 📊 Ringkasan Hasil Utama
- **Model Terpilih:** `LogisticRegression(C=0.1)` (Gap Latih-CV hanya **1,89%**, bebas *overfitting*).
- **Akurasi Data Uji:** **88,47%** (melampaui target $\ge 80\%$).
- **Recall Dropout:** **84,86%** (241 dari 284 calon *drop-out* berhasil terdeteksi; hanya 43 *False Negative*).
- **ROC-AUC:** **0,9331**.
- **Drop-out Risk Coverage (Tinggi + Sedang):** **90,14%** (256/284 calon *drop-out* terjaring).
- **Early Warning Semester 1:** Akurasi **86,21%**, Recall **81,69%** (tanpa menunggu nilai Semester 2).
