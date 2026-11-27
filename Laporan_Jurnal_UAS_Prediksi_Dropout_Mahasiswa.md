# PENERAPAN KERANGKA KERJA CRISP-DM DAN ALGORITMA MACHINE LEARNING UNTUK DETEKSI DINI RISIKO PUTUS KULIAH (DROP-OUT) MAHASISWA

**Laporan Proyek Akhir (UAS) — Format Artikel Jurnal Kelompok**  
**Mata Kuliah:** Kecerdasan Artifisial Sains Data Dasar  
**Dosen Pengampu:** Ardian Pamungkas, S.Kom., M.Kom.  
**Disusun Oleh:** Kelompok 3 (Universitas Pelita Harapan)

---

## Abstrak

Tingginya angka mahasiswa putus kuliah (*drop-out*) merupakan permasalahan serius di perguruan tinggi karena berdampak pada kerugian finansial, beban psikologis mahasiswa, serta penurunan mutu akreditasi institusi. Selama ini, deteksi mahasiswa bermasalah masih dilakukan secara reaktif setelah nilai turun drastis atau tunggakan biaya menumpuk. Penelitian ini membangun sistem deteksi dini risiko *drop-out* menggunakan pendekatan *Machine Learning* dengan kerangka kerja CRISP-DM pada 4.424 data mahasiswa (36 fitur demografi, sosio-ekonomi, dan performa akademik). Evaluasi awal pada klasifikasi 3 kelas (**Dropout**, **Enrolled**, **Graduate**) menghasilkan akurasi 78,87% karena kelas *Enrolled* memiliki *recall* rendah (53%), sehingga target diformulasikan menjadi klasifikasi biner (*Dropout* vs *Bukan Dropout*). Dari empat algoritma yang diuji melalui *5-Fold Stratified Cross Validation*, **Logistic Regression ($C=0{,}1$)** terpilih sebagai model terbaik dengan akurasi pengujian **88,47%**, **Recall 84,86%** (241 dari 284 *drop-out* terdeteksi; *False Negative* ditekan hingga 43 orang), *Precision* **80,33%**, dan *ROC-AUC* **0,933**. Pada tahap rencana implementasi, metrik **Drop-out Risk Coverage** membuktikan bahwa intervensi pada kelompok Risiko Tinggi dan Sedang mampu menjangkau **90,14%** (256/284) dari seluruh calon *drop-out*. Selain itu, model peringatan dini yang hanya menggunakan data Semester 1 tetap mampu mencapai akurasi **86,21%** dan *recall* **81,69%**.

**Kata Kunci:** *Deteksi Dini Drop-out, Machine Learning, CRISP-DM, Logistic Regression, Confusion Matrix, Drop-out Risk Coverage.*

---

## 1. Introduction

### 1.1 Latar Belakang
Keberhasilan mahasiswa menyelesaikan studi tepat waktu merupakan tolok ukur utama kualitas perguruan tinggi. Namun, fenomena mahasiswa berhenti kuliah (*drop-out*) masih sering terjadi dan menimbulkan kerugian berlapis. Bagi mahasiswa, putus kuliah berarti hilangnya waktu, biaya, dan kesempatan karier. Bagi universitas, *drop-out* menyebabkan hilangnya pendapatan UKT, menurunnya rasio kelulusan akreditasi, dan melemahnya reputasi institusi.

### 1.2 Keterbatasan Sistem Konvensional
Pengawasan mahasiswa di banyak kampus masih bersifat manual dan reaktif:
1. Dosen Pembimbing Akademik (DPA) baru mengetahui kendala mahasiswa setelah nilai akhir semester keluar.
2. Bagian keuangan baru menindaklanjuti setelah tunggakan pembayaran berlangsung lama.
3. Penanganan sering kali baru berjalan ketika mahasiswa sudah mengajukan surat pengunduran diri.

### 1.3 Rumusan Masalah & Tujuan
Penelitian ini menjawab kebutuhan akan sistem peringatan dini berbasis data (*Educational Data Mining*) dengan tujuan:
1. Mengevaluasi karakteristik klasifikasi 3 status mahasiswa (**Dropout**, **Enrolled**, dan **Graduate**) sebelum menentukan formulasi model terbaik.
2. Membandingkan algoritma *Machine Learning* untuk memperoleh model yang stabil, bebas *overfitting*, serta memiliki nilai **Recall** dan akurasi tinggi (>80%).
3. Mengukur performa model secara transparan melalui **Confusion Matrix** dan **Drop-out Risk Coverage** agar kampus dapat menyusun strategi intervensi yang tepat sasaran.

---

## 2. Metode

Penelitian ini mengikuti 6 tahapan standar industri **CRISP-DM (*Cross-Industry Standard Process for Data Mining*)**:

### 2.1 Sumber Data (*Data Understanding*)
Dataset yang digunakan berasal dari repositori terbuka UCI / Kaggle (*Predict Students' Dropout and Academic Success*, Realinho et al., 2022) yang berisi **4.424 catatan mahasiswa** dan **36 variabel prediktor** tanpa nilai kosong (*missing value = 0*). Fitur terbagi menjadi:
- **Demografi & Sosio-ekonomi:** Usia saat mendaftar, jenis kelamin, pekerjaan/pendidikan orang tua, status beasiswa, status utang, dan kelancaran pembayaran uang kuliah (*Tuition fees up to date*).
- **Akademik Pendaftaran:** Jalur masuk, pilihan jurusan, nilai ujian masuk.
- **Performa Semester 1 & 2:** Jumlah mata kuliah diambil, jumlah mata kuliah yang lulus (*approved*), dan rata-rata nilai (*grade*).

### 2.2 Persiapan Data (*Data Preparation*)
Untuk menjamin tidak ada kebocoran data (*data leakage*), seluruh pra-pemrosesan dibungkus di dalam `Pipeline` Scikit-learn:
- **Pembagian Data:** 80% data latih ($n = 3.539$) dan 20% data uji independen ($n = 885$) menggunakan *Stratified Split* agar proporsi kelas tetap terjaga (32,1% *Dropout*).
- **Transformasi Fitur:** Fitur numerik distandarisasi dengan `StandardScaler`, sedangkan 10 fitur kategorikal nominal diubah menggunakan `OneHotEncoder(handle_unknown='ignore')`.

### 2.3 Pemodelan dan Evaluasi (*Modeling & Evaluation*)
1. **Evaluasi Baseline 3 Kelas:** Menguji klasifikasi asli (**Dropout**, **Enrolled**, **Graduate**) dengan *Random Forest* untuk melihat kemampuan model membedakan mahasiswa yang masih aktif kuliah (*Enrolled*) dan yang lulus (*Graduate*).
2. **Formulasi Target Biner & Perbandingan 4 Algoritma:** Mengubah target menjadi biner (**1 = Dropout**, **0 = Bukan Dropout [Enrolled + Graduate]**), lalu membandingkan *Logistic Regression*, *Random Forest*, *Gradient Boosting*, dan *Decision Tree* menggunakan *Stratified 5-Fold Cross Validation* serta *GridSearchCV*.
3. **Metrik Utama:** Fokus pada **Recall (Sensitivitas)** dan **Confusion Matrix**, karena kesalahan melewatkan mahasiswa berisiko (*False Negative*) jauh lebih berbahaya bagi kampus dibandingkan memberikan konseling tambahan (*False Positive*).
4. **Drop-out Risk Coverage:** Menghitung persentase calon *drop-out* yang berhasil dijaring pada tingkat risiko Tinggi ($P \ge 0{,}60$) dan Sedang ($0{,}30 \le P < 0{,}60$):

$$\text{Drop-out Risk Coverage} = \frac{\text{Dropout}_{\text{Tinggi}} + \text{Dropout}_{\text{Sedang}}}{\text{Total Seluruh Dropout Aktual}} \times 100\%$$

---

## 3. Hasil Pembahasan

### 3.1 Evaluasi Awal 3 Kelas: Dropout, Enrolled, dan Graduate
Sebelum masuk ke model final, dilakukan evaluasi terhadap 3 status asli mahasiswa menggunakan *Random Forest* pada data uji ($n = 885$). Hasilnya menunjukkan akurasi total **78,87%** dengan rincian per kelas sebagai berikut:

| Kelas Target | Jumlah Data Uji (*Support*) | Precision | Recall | F1-Score | Interpretasi Evaluasi |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Graduate** | 439 | 83% | **89%** | 86% | Sangat mudah dikenali model karena nilai & jumlah matkul lulus tinggi. |
| **Enrolled** | 162 | 55% | **53%** | 54% | **Paling sulit dibedakan**; status masih berjalan (*in-progress*) sehingga tumpang tindih dengan Graduate dan Dropout. |
| **Dropout** | 284 | 85% | **77%** | 81% | Cukup baik, namun masih tertahan oleh ambiguitas kelas Enrolled. |

![Evaluasi Baseline 3 Kelas: Dropout, Enrolled, dan Graduate](grafik_evaluasi_enrolled_graduate.png)

Dari grafik di atas terlihat jelas bahwa rendahnya **Recall kelas Enrolled (53%)** menjadi penyebab utama akurasi 3 kelas tertahan di angka 78,87%. Karena tujuan praktis kampus adalah mendeteksi mahasiswa yang akan berhenti kuliah, maka kelas **Enrolled** dan **Graduate** digabung menjadi satu kelompok aman (**Bukan Dropout**), sehingga model fokus penuh membedakan **Dropout vs Bukan Dropout**.

---

### 3.2 Pemilihan Model & Analisis Overfitting
Perbandingan 4 algoritma pada target biner menggunakan *5-Fold Cross Validation* menunjukkan bahwa model berbasis pohon (*Random Forest* dan *Gradient Boosting*) mengalami *overfitting* (menghafal data latih):
- **Random Forest:** Akurasi latih 97,71%, CV 84,32% (**Gap = 13,39%** $\rightarrow$ *overfitting berat*).
- **Gradient Boosting:** Akurasi latih 95,85%, CV 83,81% (**Gap = 12,04%** $\rightarrow$ *overfitting moderat*).
- **Logistic Regression ($C=0{,}1$):** Akurasi latih 88,92%, CV 87,03% (**Gap = 1,89%** $\rightarrow$ **paling stabil dan generalisasi terbaik**).

---

### 3.3 Evaluasi Recall dan Confusion Matrix Model Terbaik
Model terpilih (**Logistic Regression $C=0{,}1$**) diuji pada 885 data uji independen dan menghasilkan **Akurasi 88,47%**, **ROC-AUC 0,9331**, **F1-Score 82,53%**, serta rincian **Confusion Matrix** berikut:

| Aktual \ Prediksi | Prediksi: Bukan Dropout (Aman) | Prediksi: Dropout (Berisiko) | Total Aktual |
| :--- | :---: | :---: | :---: |
| **Aktual: Bukan Dropout** | **542 (TN)** | **59 (FP)** | 601 |
| **Aktual: Dropout** | **43 (FN)** | **241 (TP)** | 284 |

Berdasarkan matriks di atas, perhitungan metrik utama adalah:
- **Recall (Sensitivitas Dropout):**
  $$\text{Recall} = \frac{TP}{TP + FN} = \frac{241}{241 + 43} = \frac{241}{284} = \mathbf{84{,}86\%}$$
  *(Sebanyak 241 dari 284 mahasiswa drop-out berhasil dideteksi lebih awal oleh sistem, hanya 43 orang yang terlewat).*
- **Precision (Ketepatan Prediksi Dropout):**
  $$\text{Precision} = \frac{TP}{TP + FP} = \frac{241}{241 + 59} = \frac{241}{300} = \mathbf{80{,}33\%}$$
- **Spesifisitas (Ketepatan Kelas Aman):** $\frac{542}{601} = \mathbf{90{,}18\%}$.

---

### 3.4 Grafik dan Rumus Drop-out Risk Coverage
Agar hasil prediksi mudah digunakan oleh pihak rektorat dan dosen wali, probabilitas risiko dibagi ke dalam 3 tingkatan:

| Tingkat Risiko | Batas Skor Probabilitas | Jumlah Mahasiswa | Dropout Aktual | % Dropout di Kelompok |
| :--- | :---: | :---: | :---: | :---: |
| **Tinggi** | $P \ge 0{,}60$ | 261 | **226** | **86,59%** |
| **Sedang** | $0{,}30 \le P < 0{,}60$ | 127 | **30** | **23,62%** |
| **Rendah** | $P < 0{,}30$ | 497 | **28** | **5,63%** |
| **Total** | — | **885** | **284** | **32,12%** |

Dengan memfokuskan program pendampingan pada mahasiswa kategori **Tinggi** dan **Sedang** (total 388 mahasiswa atau 43,8% populasi), perhitungan **Drop-out Risk Coverage** adalah:

$$\text{Drop-out Risk Coverage} = \frac{226 + 30}{284} \times 100\% = \frac{256}{284} \times 100\% = \mathbf{90{,}14\%}$$

![Analisis Tingkat Risiko dan Grafik Kumulatif Drop-out Risk Coverage](grafik_dropout_risk_coverage.png)

Grafik di atas memperjelas bahwa jika kampus hanya memiliki kapasitas untuk menangani kelompok **Tinggi saja**, cakupan penyelamatan sudah mencapai **79,58%** (226/284). Apabila kapasitas diperluas ke kelompok **Tinggi + Sedang**, cakupan melonjak menjadi **90,14%** (256/284 mahasiswa *drop-out* berhasil terjaring).

---

### 3.5 Faktor Penentu Utama & Model Peringatan Dini Semester 1
1. **Faktor Paling Berpengaruh (*Permutation Importance*):** Tiga prediktor paling dominan adalah **jumlah mata kuliah lulus semester 2** ($\Delta F_1 = 0{,}2513$), **jumlah mata kuliah lulus semester 1** ($\Delta F_1 = 0{,}0863$), dan **kelancaran pembayaran UKT** ($\Delta F_1 = 0{,}0706$). Mahasiswa yang menunggak UKT memiliki tingkat *drop-out* **86,5%** (hampir 3x lipat rata-rata).
2. **Model Peringatan Dini Semester 1:** Saat seluruh fitur semester 2 dihapus agar sistem bisa bekerja 6 bulan lebih awal, model tetap mencapai **Akurasi 86,21%** dan **Recall 81,69%**.
3. **Audit Kewajaran (*Fairness Audit*):** Model adil lintas gender (Recall Laki-laki 84,1% vs Perempuan 85,6%), namun *recall* pada penerima beasiswa lebih rendah (62,1%) dibanding non-beasiswa (87,5%), sehingga keputusan akhir intervensi wajib tetap melibatkan dosen wali (*Human-in-the-Loop*).

---

## 4. Kesimpulan

1. Evaluasi awal pada klasifikasi 3 kelas (**Dropout**, **Enrolled**, **Graduate**) menunjukkan akurasi 78,87% karena kelas *Enrolled* bersifat ambigu (*recall* 53%), sehingga penyederhanaan menjadi target biner (**Dropout vs Bukan Dropout**) terbukti tepat secara ilmiah maupun bisnis.
2. Model **Logistic Regression ($C=0{,}1$)** menghasilkan kinerja terbaik dan bebas *overfitting* (gap latih-CV 1,89%) dengan **Akurasi 88,47%**, **Recall 84,86%** (241 TP, 43 FN, 59 FP, 542 TN), dan **ROC-AUC 0,933**.
3. Melalui visualisasi **Drop-out Risk Coverage**, prioritas intervensi pada level risiko Tinggi dan Sedang mampu menjangkau **90,14%** (256 dari 284) mahasiswa *drop-out* aktual.
4. Model peringatan dini berbasis data Semester 1 saja telah siap digunakan (Akurasi 86,21%, Recall 81,69%) untuk mendampingi mahasiswa sejak awal perkuliahan.

---

## 5. Daftar Pustaka

1. **Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000).** *CRISP-DM 1.0: Step-by-step data mining guide.* The CRISP-DM Consortium.
2. **Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022).** *Predict students' dropout and academic success.* Data, 7(11), 146. https://doi.org/10.3390/data7110146
3. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
4. **Pamungkas, A. (2026).** *Bahan Ajar Mata Kuliah Kecerdasan Artifisial Sains Data Dasar: Konsep CRISP-DM, Klasifikasi, Evaluasi Model, dan Deteksi Overfitting.* Universitas Pelita Harapan.
5. **Hastie, T., Tibshirani, R., & Friedman, J. (2009).** *The Elements of Statistical Learning: Data Mining, Inference, and Prediction (2nd ed.).* Springer.
6. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5–32.
7. **Romero, C., & Ventura, S. (2020).** *Educational data mining and learning analytics: An updated survey.* WIREs Data Mining and Knowledge Discovery, 10(3), e1355.
8. **Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., & Galstyan, A. (2021).** *A survey on bias and fairness in machine learning.* ACM Computing Surveys (CSUR), 54(6), 1–35.
