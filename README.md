# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

# Prediksi Keberhasilan Studi Mahasiswa — Jaya Jaya Institut

Proyek ini menerapkan proses Data Science untuk menganalisis karakteristik mahasiswa dan mengklasifikasikan status akhir studi menjadi `Dropout`, `Enrolled`, atau `Graduate`. Hasil analisis disajikan melalui dashboard Google Looker Studio dan prototype Machine Learning berbasis Streamlit.

> **Batasan penggunaan data:** Dataset yang digunakan adalah dataset publik UCI, bukan data internal Jaya Jaya Institut. Oleh karena itu, angka dan pola pada proyek ini menggambarkan dataset yang dianalisis dan belum dapat dianggap sebagai kondisi aktual Jaya Jaya Institut. Validasi menggunakan data internal diperlukan sebelum hasilnya digunakan dalam pengambilan keputusan institusi.

## Business Understanding

Jaya Jaya Institut merupakan konteks institusi pendidikan pada studi kasus proyek ini. Salah satu tantangan yang perlu diperhatikan institusi pendidikan adalah keberlanjutan studi mahasiswa. Mahasiswa dapat menyelesaikan pendidikan, masih menjalani pendidikan, atau berhenti sebelum menyelesaikannya.

Informasi mengenai kondisi administratif, latar belakang mahasiswa, dan perkembangan akademik dapat membantu institusi memahami karakteristik yang berkaitan dengan status akhir studi. Analisis data dan model klasifikasi dapat digunakan sebagai alat bantu untuk mengenali pola serta mendukung pemantauan mahasiswa. Hasil prediksi tetap perlu ditinjau oleh pihak institusi dan tidak boleh menjadi satu-satunya dasar keputusan terhadap mahasiswa.

### Permasalahan Bisnis

Permasalahan yang menjadi fokus proyek ini adalah:

1. Bagaimana distribusi status akhir mahasiswa pada dataset yang dianalisis?
2. Karakteristik administratif, demografis, dan akademik apa yang memperlihatkan keterkaitan dengan status `Dropout`?
3. Bagaimana menyajikan hasil eksplorasi data agar mudah dipahami melalui dashboard?
4. Bagaimana membangun prototype Machine Learning yang dapat membantu mengklasifikasikan status akhir mahasiswa berdasarkan informasi yang tersedia?
5. Bagaimana hasil analisis dapat diterjemahkan menjadi rekomendasi pemantauan dan pendampingan mahasiswa?

### Cakupan Proyek

Cakupan pekerjaan dalam proyek ini meliputi:

1. Memahami struktur, karakteristik, dan kualitas dataset mahasiswa.
2. Melakukan pemeriksaan data, termasuk tipe data, nilai kosong, duplikasi, dan distribusi target.
3. Melakukan Exploratory Data Analysis (EDA) terhadap status mahasiswa berdasarkan karakteristik administratif, demografis, sosial ekonomi, program studi, dan performa akademik.
4. Menyiapkan data dan fitur untuk pemodelan. Skenario prediksi menggunakan informasi sampai semester pertama, sehingga fitur akademik semester kedua tidak digunakan sebagai masukan model.
5. Melatih dan mengevaluasi model klasifikasi tiga kelas: `Dropout`, `Enrolled`, dan `Graduate`.
6. Membuat dashboard interaktif menggunakan Google Looker Studio.
7. Membuat prototype prediksi menggunakan Streamlit.
8. Menyusun kesimpulan dan rekomendasi berdasarkan hasil analisis, dengan memperhatikan keterbatasan dataset dan model.

**Teknologi yang digunakan:** Python, Pandas, NumPy, SciPy, Scikit-learn, Joblib, Matplotlib, Seaborn, Plotly, Streamlit, Google Looker Studio, dan Jupyter Notebook/Google Colab.

### Persiapan

#### Sumber Data

Dataset yang digunakan adalah [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) dari UCI Machine Learning Repository.

Ringkasan dataset:

- Jumlah observasi: **4.424 mahasiswa**.
- Jumlah kolom: **37 kolom**.
- Target: `Status`.
- Kategori target: `Dropout`, `Enrolled`, dan `Graduate`.

Distribusi target pada dataset:

| Status | Jumlah | Persentase |
|---|---:|---:|
| Graduate | 2.209 | 49,93% |
| Dropout | 1.421 | 32,12% |
| Enrolled | 794 | 17,95% |
| **Total** | **4.424** | **100,00%** |

Berdasarkan pemeriksaan pada notebook, dataset tidak memiliki nilai kosong dan tidak ditemukan baris duplikat.

#### Setup Environment

Proses analisis dan pemodelan pada Google Colab menggunakan **Python 3.12.16**.

Versi library yang tercatat pada runtime analisis:

| Library | Versi |
|---|---:|
| NumPy | 2.0.2 |
| Pandas | 2.2.2 |
| SciPy | 1.16.3 |
| Scikit-learn | 1.6.1 |
| Joblib | 1.5.3 |
| Matplotlib | 3.10.0 |
| Seaborn | 0.13.2 |
| Plotly | 5.24.1 |

Streamlit digunakan untuk menjalankan prototype aplikasi. Dependensi aplikasi dicantumkan dalam `requirements.txt`.

**Langkah instalasi:**

1. Pastikan Python 3.12 terpasang.
2. Clone repository proyek:

   ```bash
   git clone https://github.com/liwauddin928-arch/student-prediction.git
   cd student-prediction
   ```

3. Buat virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Aktifkan virtual environment.

   Windows Git Bash:

   ```bash
   source .venv/Scripts/activate
   ```

   Windows Command Prompt:

   ```bat
   .venv\Scripts\activate.bat
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

5. Instal dependensi:

   ```bash
   pip install -r requirements.txt
   ```

6. Jalankan aplikasi:

   ```bash
   streamlit run app.py
   ```

## Business Dashboard

Dashboard dibuat menggunakan **Google Looker Studio** dengan nama **Student Performance Monitoring Dashboard**. Dashboard digunakan untuk menyajikan ringkasan status akhir mahasiswa dan membantu eksplorasi perbedaan karakteristik mahasiswa berdasarkan beberapa indikator.

**Tautan dashboard:** [Buka Student Performance Monitoring Dashboard](https://datastudio.google.com/reporting/4535c3de-2fa8-4eee-9874-0e41cd48ce7d)

Dashboard memuat informasi dan visualisasi berikut:

1. **Distribusi status mahasiswa.** Menampilkan jumlah dan persentase mahasiswa berstatus `Dropout`, `Enrolled`, dan `Graduate`. Dari 4.424 observasi, 49,93% berstatus `Graduate`, 32,12% `Dropout`, dan 17,95% `Enrolled`.
2. **Status berdasarkan ketepatan pembayaran biaya kuliah.** Membandingkan distribusi status mahasiswa yang membayar tepat waktu dan yang tidak tepat waktu. Pada kelompok yang belum membayar tepat waktu, proporsi `Dropout` sebesar 86,55%; pada kelompok yang membayar tepat waktu sebesar 24,74%.
3. **Status berdasarkan tunggakan (debtor).** Menunjukkan perbedaan distribusi status antara mahasiswa yang memiliki tunggakan dan yang tidak. Proporsi `Dropout` pada kelompok debtor sebesar 62,03%, sedangkan kelompok non-debtor sebesar 28,28%.
4. **Status berdasarkan kepemilikan beasiswa.** Menampilkan perbandingan status mahasiswa penerima dan bukan penerima beasiswa. Proporsi `Dropout` pada penerima beasiswa sebesar 12,19%, sedangkan pada bukan penerima beasiswa sebesar 38,71%.
5. **Status berdasarkan program studi.** Membantu melihat variasi status mahasiswa antarprogram studi.
6. **Karakteristik pendidikan orang tua dan kelompok usia.** Menyediakan konteks demografis dan latar belakang keluarga untuk eksplorasi lebih lanjut.

Dashboard digunakan untuk melihat pola dan perbandingan pada dataset. Perbedaan proporsi tersebut merupakan temuan deskriptif/asosiasi dan tidak membuktikan bahwa suatu faktor menyebabkan mahasiswa mengalami dropout.

**Lampiran screenshot dashboard:** sertakan file `liwauddin_dicoding-dashboard.png` pada paket submission dan pastikan screenshot tersebut berasal dari dashboard versi terakhir.

## Menjalankan Sistem Machine Learning

Prototype Machine Learning dibuat menggunakan **Streamlit** dan menggunakan model yang disimpan dalam berkas `model_final.joblib`. Sistem mengklasifikasikan status mahasiswa ke dalam tiga kelas, yaitu `Dropout`, `Enrolled`, dan `Graduate`.

### Model dan proses prediksi

Algoritma yang digunakan adalah **Logistic Regression**. Data dibagi menjadi data training sebesar 80% dan data testing sebesar 20% dengan stratifikasi berdasarkan target `Status` dan `random_state=42`.

Parameter model akhir:

| Parameter | Nilai |
|---|---|
| Algoritma | Logistic Regression |
| `C` | 0.1 |
| `max_iter` | 2000 |
| `random_state` | 42 |
| `test_size` | 0.2 |
| Stratifikasi | Target `Status` |

Preprocessing fitur dilakukan menggunakan `ColumnTransformer` dalam pipeline agar transformasi data menjadi bagian dari proses pemodelan.

### Hasil evaluasi model

Evaluasi pada data testing sebanyak 885 observasi menghasilkan:

| Metrik | Hasil |
|---|---:|
| Accuracy | 74,46% |
| Macro Precision | 67,49% |
| Macro Recall | 64,50% |
| Macro F1-Score | 65,01% |

Hasil evaluasi per kelas:

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Dropout | 78,81% | 74,65% | 76,67% | 284 |
| Enrolled | 46,32% | 27,67% | 34,65% | 159 |
| Graduate | 77,35% | 91,18% | 83,70% | 442 |

Model memiliki recall tertinggi pada kelas `Graduate`, yaitu 91,18%. Recall kelas `Dropout` sebesar 74,65%, sedangkan recall kelas `Enrolled` sebesar 27,67%. Dengan demikian, model masih memiliki keterbatasan dalam mengenali kelas `Enrolled`, sehingga hasil prediksi perlu ditinjau secara hati-hati.

### Cara menggunakan prototype

Prototype menyediakan dua alur penggunaan:

1. **Coba Prediksi Cepat:** pengguna memilih profil contoh yang telah disediakan. Nilai fitur dapat diperiksa dan disesuaikan sebelum prediksi dijalankan.
2. **Input Data Sendiri:** pengguna mengisi informasi mahasiswa melalui tahapan input yang dikelompokkan agar proses pengisian lebih terarah.

Setelah data tersedia, pengguna menjalankan proses prediksi untuk memperoleh hasil klasifikasi status mahasiswa.

**Tautan aplikasi:** [Buka Prototype Prediksi Status Mahasiswa](https://student-prediction-7faes6gcvbzlpy7rt7huk4.streamlit.app/)

**Repository kode:** [GitHub — Student-Prediction](https://github.com/liwauddin928-arch/student-prediction)

### Menjalankan prototype secara lokal

Setelah repository diunduh atau di-clone dan virtual environment diaktifkan, jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pastikan berkas `model_final.joblib` tersedia pada lokasi yang dibaca oleh `app.py`. Aplikasi akan berjalan melalui alamat lokal yang ditampilkan oleh Streamlit pada terminal.

## Conclusion

Berdasarkan analisis terhadap 4.424 observasi pada dataset publik UCI, terdapat beberapa karakteristik yang memperlihatkan keterkaitan dengan status akhir mahasiswa, khususnya `Dropout`.

**Pertama, ketepatan pembayaran biaya kuliah.** Pada kelompok mahasiswa yang belum membayar biaya kuliah tepat waktu, sebanyak **457 dari 528 mahasiswa (86,55%)** berstatus `Dropout`. Sementara itu, pada kelompok yang membayar tepat waktu, terdapat **964 dari 3.896 mahasiswa (24,74%)** berstatus `Dropout`. Dengan demikian, proporsi dropout pada kelompok yang belum membayar tepat waktu lebih tinggi dibandingkan kelompok yang membayar tepat waktu.

**Kedua, status tunggakan (debtor).** Pada kelompok mahasiswa yang memiliki tunggakan, sebanyak **312 dari 503 mahasiswa (62,03%)** berstatus `Dropout`. Pada kelompok yang tidak memiliki tunggakan, proporsi `Dropout` sebesar **28,28%**. Hasil ini memperlihatkan perbedaan proporsi dropout antara kedua kelompok.

**Ketiga, kepemilikan beasiswa.** Pada kelompok penerima beasiswa, sebanyak **134 dari 1.099 mahasiswa (12,19%)** berstatus `Dropout`, sedangkan **835 mahasiswa (75,98%)** berstatus `Graduate`. Pada kelompok bukan penerima beasiswa, proporsi `Dropout` sebesar **38,71%** (1.287 dari 3.325 mahasiswa), sedangkan proporsi `Graduate` sebesar **41,32%** (1.374 dari 3.325 mahasiswa). Pada dataset ini, penerima beasiswa memiliki proporsi dropout lebih rendah dan proporsi graduate lebih tinggi dibandingkan bukan penerima beasiswa. Temuan ini tidak membuktikan bahwa beasiswa secara langsung menyebabkan mahasiswa menyelesaikan studi.

**Keempat, performa akademik semester pertama.** Median jumlah mata kuliah yang disetujui (*approved units*) pada kelompok `Dropout` adalah **2**, sedangkan pada kelompok `Enrolled` adalah **5** dan `Graduate` adalah **6**. Median nilai semester pertama masing-masing kelompok adalah **10,93**, **12**, dan **13**. Median tingkat persetujuan mata kuliah secara individual masing-masing adalah **40%**, **80%**, dan **100%**. Hal ini menunjukkan bahwa kelompok dropout memiliki capaian akademik semester pertama yang lebih rendah dibandingkan kelompok graduate pada indikator tersebut.

Dari sisi pemodelan, Logistic Regression menghasilkan **accuracy 74,46%** dan **macro F1-score 65,01%** pada data testing. Recall kelas `Dropout` sebesar **74,65%**, sedangkan recall kelas `Enrolled` sebesar **27,67%**. Hasil ini menunjukkan bahwa model dapat membantu klasifikasi awal, tetapi kemampuannya belum merata pada semua kelas.

Secara keseluruhan, ketepatan pembayaran, status tunggakan, kepemilikan beasiswa, dan performa akademik semester pertama memperlihatkan perbedaan proporsi status mahasiswa dalam dataset. Hasil ini merupakan hubungan deskriptif/asosiasi, bukan bukti sebab-akibat. Karena dataset berasal dari sumber publik dan bukan data internal Jaya Jaya Institut, pola serta performa model perlu divalidasi kembali menggunakan data institusi sebelum digunakan dalam operasional.

### Rekomendasi Action Items

Berdasarkan hasil analisis, beberapa tindakan yang dapat dipertimbangkan oleh institusi adalah:

1. **Memperkuat pemantauan pembayaran biaya kuliah.** Institusi dapat mengidentifikasi mahasiswa yang belum membayar tepat waktu, menyampaikan pengingat, dan menyediakan jalur konsultasi administrasi atau pembiayaan.
2. **Menyediakan tindak lanjut bagi mahasiswa dengan tunggakan.** Status tunggakan dapat menjadi salah satu sinyal untuk menawarkan konsultasi dan informasi bantuan yang sesuai. Status tersebut tidak boleh digunakan untuk memberi stigma atau mengambil keputusan otomatis terhadap mahasiswa.
3. **Memantau capaian akademik sejak semester pertama.** Jumlah mata kuliah yang disetujui dan nilai semester pertama dapat ditinjau untuk mengenali mahasiswa yang mungkin membutuhkan pendampingan akademik lebih awal.
4. **Mengevaluasi akses terhadap beasiswa.** Institusi dapat meninjau penyebaran informasi, akses, dan kebutuhan bantuan mahasiswa. Perbedaan status antara penerima dan bukan penerima beasiswa pada dataset perlu ditindaklanjuti dengan evaluasi menggunakan data internal; hasil analisis ini sendiri tidak membuktikan dampak kausal beasiswa.
5. **Meninjau perbedaan antarprogram studi.** Program studi dengan pola dropout yang berbeda dapat dianalisis lebih lanjut dengan mempertimbangkan jumlah mahasiswa dan karakteristik masing-masing program.
6. **Menggunakan model sebagai alat bantu, bukan penentu keputusan.** Hasil prediksi perlu ditinjau oleh petugas akademik dan dikonfirmasi dengan informasi terbaru. Perhatian khusus diperlukan pada kelas `Enrolled` karena recall model masih rendah.
7. **Melakukan validasi dengan data internal.** Sebelum diterapkan, model dan indikator dashboard perlu diuji menggunakan data Jaya Jaya Institut untuk memastikan kesesuaian definisi fitur, periode pengamatan, dan karakteristik mahasiswa.

---

**Author:** Liwa Uddin  
**GitHub:** [liwauddin928-arch](https://github.com/liwauddin928-arch)
