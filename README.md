# 🎓 Prediksi Keberhasilan Studi Mahasiswa — Jaya Jaya Institut

Proyek akhir Data Science untuk menganalisis pola keberhasilan studi mahasiswa dan mengembangkan solusi berbasis Machine Learning sebagai alat bantu pemantauan akademik. Proyek ini mencakup proses eksplorasi data, pengolahan data, pemodelan klasifikasi, visualisasi melalui Google Looker Studio, serta pengembangan prototype aplikasi menggunakan Streamlit.

Model menggunakan algoritma **Logistic Regression** untuk mengklasifikasikan status akhir mahasiswa ke dalam tiga kategori, yaitu `Dropout`, `Enrolled`, dan `Graduate`.

> **Catatan penting:** Dataset yang digunakan merupakan dataset publik dari institusi pendidikan tinggi lain, bukan data internal Jaya Jaya Institut. Oleh karena itu, hasil analisis dan prediksi dalam proyek ini belum dapat dianggap sebagai gambaran kondisi aktual Jaya Jaya Institut.

## 📌 1. Business Understanding

### Latar Belakang

Keberhasilan studi mahasiswa merupakan salah satu aspek penting dalam penyelenggaraan pendidikan tinggi. Berbagai karakteristik mahasiswa, seperti latar belakang pendidikan, kondisi ekonomi, administrasi pembayaran, dan performa akademik, dapat menunjukkan pola yang berkaitan dengan keberlanjutan studi.

Melalui pemanfaatan data historis dan Machine Learning, proyek ini dikembangkan untuk mengeksplorasi pola status akhir mahasiswa serta menyajikan informasi yang dapat mendukung pemantauan akademik secara lebih terarah.

### Permasalahan

1. Bagaimana distribusi status akhir mahasiswa dalam dataset?
2. Karakteristik apa saja yang memperlihatkan hubungan dengan status akhir mahasiswa?
3. Bagaimana mengembangkan model klasifikasi untuk memperkirakan status akhir mahasiswa berdasarkan informasi yang tersedia hingga semester pertama?
4. Bagaimana menyajikan hasil analisis dan prediksi agar mudah dipahami melalui dashboard dan aplikasi interaktif?

### Tujuan

- Melakukan eksplorasi dan analisis terhadap data mahasiswa.
- Mengidentifikasi pola yang berkaitan dengan status akhir mahasiswa.
- Mengembangkan model klasifikasi menggunakan Logistic Regression.
- Mengevaluasi performa model berdasarkan beberapa metrik klasifikasi.
- Menyediakan dashboard dan prototype prediksi sebagai alat bantu analisis.

## 📊 2. Data Understanding

### Sumber Dataset

Dataset yang digunakan adalah **Predict Students' Dropout and Academic Success** dari UCI Machine Learning Repository.

Sumber: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89)

Dataset memiliki karakteristik sebagai berikut:

| Keterangan | Jumlah |
|---|---:|
| Total observasi | 4.424 |
| Total kolom | 37 |
| Fitur | 36 |
| Target | 1 |
| Missing values | 0 |
| Data duplikat | 0 |

Dataset mencakup beberapa kelompok informasi:

- Informasi pendaftaran dan program studi.
- Data demografis mahasiswa.
- Pendidikan dan pekerjaan orang tua.
- Kondisi ekonomi dan administrasi pembayaran.
- Status penerimaan beasiswa.
- Performa akademik semester pertama dan kedua.
- Indikator ekonomi makro.

### Distribusi Target

Variabel target yang digunakan adalah `Status`, dengan tiga kategori:

| Status | Jumlah | Persentase |
|---|---:|---:|
| Graduate | 2.209 | 49,93% |
| Dropout | 1.421 | 32,12% |
| Enrolled | 794 | 17,95% |
| **Total** | **4.424** | **100%** |

## ⚙️ 3. Data Preparation

Skenario prediksi ditetapkan pada akhir semester pertama. Oleh karena itu, fitur akademik semester kedua tidak digunakan dalam proses pemodelan untuk menghindari penggunaan informasi yang belum tersedia pada waktu prediksi.

Dari proses tersebut, diperoleh **30 fitur input** yang digunakan untuk membangun model.

Tahapan preprocessing meliputi:

1. Memisahkan fitur dan variabel target.
2. Mengelompokkan fitur numerik, kategorikal, dan biner.
3. Melakukan standardisasi fitur numerik menggunakan `StandardScaler`.
4. Melakukan encoding fitur kategorikal menggunakan `OneHotEncoder`.
5. Menggabungkan preprocessing dan algoritma klasifikasi menggunakan `Pipeline` dan `ColumnTransformer`.
6. Membagi dataset menjadi data training dan testing dengan rasio 80:20 menggunakan stratifikasi target.

Pembagian data menghasilkan:

- Data training: 3.539 observasi.
- Data testing: 885 observasi.

Data training selanjutnya dibagi menjadi data pelatihan internal dan validasi untuk proses perbandingan serta tuning model.

## 🔎 4. Exploratory Data Analysis (EDA)

EDA dilakukan untuk memahami karakteristik dataset dan mengidentifikasi pola yang berkaitan dengan status akhir mahasiswa.

Beberapa aspek yang dianalisis meliputi distribusi status mahasiswa, program studi, karakteristik demografis, kondisi administrasi pembayaran, beasiswa, serta performa akademik semester pertama.

### Temuan Utama

**Kondisi administrasi pembayaran**

Proporsi Dropout pada kelompok mahasiswa yang belum membayar biaya kuliah tepat waktu adalah 86,55%, sedangkan pada kelompok yang membayar tepat waktu sebesar 24,74%.

Pada kelompok yang memiliki tunggakan, proporsi Dropout mencapai 62,03%, dibandingkan 28,28% pada kelompok tanpa tunggakan.

**Status beasiswa**

Proporsi Dropout pada mahasiswa bukan penerima beasiswa sebesar 38,71%, sedangkan pada penerima beasiswa sebesar 12,19%.

Sebaliknya, proporsi Graduate pada penerima beasiswa mencapai 75,98%, lebih tinggi dibandingkan kelompok bukan penerima beasiswa sebesar 41,32%.

**Performa akademik semester pertama**

Median jumlah mata kuliah yang disetujui:

- Dropout: 2 mata kuliah.
- Enrolled: 5 mata kuliah.
- Graduate: 6 mata kuliah.

Median nilai rata-rata semester pertama:

- Dropout: 10,93.
- Enrolled: 12,00.
- Graduate: 13,00.

Temuan tersebut menunjukkan adanya perbedaan karakteristik administratif dan akademik di antara kelompok status akhir mahasiswa.

Seluruh hasil EDA merupakan deskripsi dan asosiasi dalam dataset, bukan bukti hubungan sebab-akibat.

## 🤖 5. Modeling

Algoritma yang dievaluasi dalam proses pemodelan meliputi:

- Logistic Regression.
- Decision Tree.
- Random Forest.
- Beberapa variasi model dengan penyesuaian `class_weight`.

Perbandingan model dilakukan menggunakan metrik accuracy, macro precision, macro recall, macro F1-score, dan recall per kelas.

Berdasarkan hasil evaluasi dan proses tuning, model final yang digunakan adalah **Logistic Regression** dengan konfigurasi:

```python
LogisticRegression(
    C=0.1,
    max_iter=2000,
    random_state=42
)
```

Model final dilatih menggunakan seluruh data training. Pipeline preprocessing dan model kemudian disimpan dalam format Joblib dengan nama:

`model_final.joblib`

Artefak model tersebut digunakan kembali pada aplikasi Streamlit sehingga proses prediksi menggunakan preprocessing dan urutan fitur yang sama dengan proses pelatihan.

## 📈 6. Model Evaluation

Evaluasi model dilakukan pada data testing sebanyak 885 observasi.

### Hasil Evaluasi Keseluruhan

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 74,46% |
| Macro Precision | 67,49% |
| Macro Recall | 64,50% |
| Macro F1-Score | 65,01% |

### Classification Report

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Dropout | 78,81% | 74,65% | 76,67% | 284 |
| Enrolled | 46,32% | 27,67% | 34,65% | 159 |
| Graduate | 77,35% | 91,18% | 83,70% | 442 |

Model memperoleh recall tertinggi pada kelas Graduate sebesar 91,18%, sedangkan recall terendah terdapat pada kelas Enrolled sebesar 27,67%.

Hasil ini menunjukkan bahwa model masih memiliki keterbatasan dalam mengenali mahasiswa yang termasuk kelas Enrolled. Oleh karena itu, hasil prediksi perlu ditafsirkan secara hati-hati.

### Keterbatasan Evaluasi

- Data testing pada versi notebook terdahulu pernah dilihat saat proses perbandingan baseline sehingga belum sepenuhnya dapat dianggap sebagai holdout yang benar-benar belum pernah diperiksa.
- Dataset berasal dari institusi lain sehingga performa model belum tentu sama apabila diterapkan pada data Jaya Jaya Institut.
- Recall kelas Enrolled masih rendah.
- Prediksi model tidak membuktikan hubungan sebab-akibat dan tidak boleh menjadi satu-satunya dasar pengambilan keputusan akademik.

## 📊 7. Dashboard

Dashboard dikembangkan menggunakan **Google Looker Studio** untuk menyajikan hasil eksplorasi data dan membantu memahami distribusi status akhir mahasiswa.

Dashboard memiliki beberapa visualisasi utama:

1. **Student Status Distribution** — distribusi mahasiswa berdasarkan status akhir.
2. **Dropout Share by Study Program** — perbandingan proporsi Dropout antarprogram studi.
3. **Student Status by Tuition Fees** — komposisi status berdasarkan ketepatan pembayaran biaya kuliah.
4. **Student Status by Debtor** — perbandingan status berdasarkan ada atau tidaknya tunggakan.
5. **Student Status by Scholarship** — perbandingan status mahasiswa penerima dan bukan penerima beasiswa.
6. **Father's Education Profile** — distribusi tingkat pendidikan ayah mahasiswa.
7. **Mother's Education Profile** — distribusi tingkat pendidikan ibu mahasiswa.
8. **Student Status by Age Group** — komposisi status berdasarkan kelompok usia.

Dataset pendukung dashboard:

- `data_dashboard.csv`
- `data_dashboard_dictionary.csv`

Dataset dashboard berisi 4.424 baris dan 58 kolom.

**Tautan Dashboard:** [Buka Dashboard Jaya Jaya Institut](https://datastudio.google.com/reporting/4535c3de-2fa8-4eee-9874-0e41cd48ce7d)

Dashboard digunakan sebagai media eksplorasi dan pemantauan pola pada dataset, bukan sebagai representasi langsung kondisi aktual Jaya Jaya Institut.

## 🖥️ 8. Machine Learning Prototype dan Deployment

Prototype aplikasi dikembangkan menggunakan **Streamlit** dengan memanfaatkan artefak `model_final.joblib`.

Aplikasi menyediakan dua metode penggunaan:

**1. Coba Prediksi Cepat**

Pengguna dapat memilih profil contoh yang tersedia untuk menjalankan prediksi secara langsung. Profil juga dapat diperiksa dan disesuaikan sebelum proses prediksi.

**2. Input Data Sendiri**

Pengguna dapat memasukkan data mahasiswa melalui formulir bertahap yang dikelompokkan berdasarkan karakteristik data. Fitur ini dilengkapi navigasi pengisian dan validasi input agar proses memasukkan data lebih terstruktur.

Hasil prediksi diklasifikasikan menjadi tiga kategori:

- Dropout
- Enrolled
- Graduate

### Tautan Aplikasi

**Streamlit Community Cloud:** [Buka Aplikasi Prediksi Mahasiswa](https://student-prediction-7faes6gcvbzlpy7rt7huk4.streamlit.app/)

**GitHub Repository:** [student-prediction](https://github.com/liwauddin928-arch/student-prediction)

### Setup Environment

Versi Python yang digunakan:

| Environment | Versi Python |
|---|---|
| Google Colab | 3.12.16 |
| Windows lokal | 3.12.10 |

Untuk memeriksa versi Python:

```bash
python --version
```

Untuk Google Colab atau Jupyter Notebook:

```python
import platform
print(platform.python_version())
```

### Menjalankan Aplikasi Secara Lokal

1. Clone repository:

```bash
git clone https://github.com/liwauddin928-arch/student-prediction.git
cd student-prediction
```

2. Buat virtual environment:

```bash
python -m venv .venv
```

3. Aktifkan virtual environment.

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

4. Instal dependencies:

```bash
pip install -r requirements.txt
```

5. Jalankan aplikasi:

```bash
streamlit run app.py
```

Pastikan file `model_final.joblib` berada di direktori yang sesuai dengan pemanggilan model pada `app.py`.

## 📝 9. Conclusion

Berdasarkan analisis terhadap 4.424 observasi, terdapat 1.421 mahasiswa (32,12%) berstatus Dropout, 794 mahasiswa (17,95%) berstatus Enrolled, dan 2.209 mahasiswa (49,93%) berstatus Graduate.

Hasil analisis menunjukkan beberapa pola penting:

1. Proporsi Dropout pada kelompok yang belum membayar biaya kuliah tepat waktu sebesar 86,55%, dibandingkan 24,74% pada kelompok yang membayar tepat waktu. Selisihnya mencapai 61,81 poin persentase.
2. Proporsi Dropout pada kelompok yang memiliki tunggakan sebesar 62,03%, sedangkan kelompok tanpa tunggakan sebesar 28,28%. Selisihnya sebesar 33,74 poin persentase.
3. Proporsi Dropout pada mahasiswa bukan penerima beasiswa sebesar 38,71%, sedangkan pada penerima beasiswa sebesar 12,19%. Selisihnya mencapai 26,51 poin persentase.
4. Performa akademik semester pertama menunjukkan perbedaan antara kelompok status akhir. Median jumlah mata kuliah yang disetujui adalah 2 pada Dropout, 5 pada Enrolled, dan 6 pada Graduate. Median nilai semester pertama masing-masing adalah 10,93; 12,00; dan 13,00.

Hasil tersebut menunjukkan adanya asosiasi antara kondisi administratif, status beasiswa, dan performa akademik semester pertama dengan status akhir mahasiswa pada dataset.

Model Logistic Regression final memperoleh accuracy sebesar 74,46% dan macro F1-score sebesar 65,01%. Model memiliki performa pengenalan yang lebih baik pada kelas Graduate dan Dropout dibandingkan kelas Enrolled.

Dengan demikian, dashboard dan prototype Machine Learning dapat digunakan sebagai alat bantu eksplorasi dan pemantauan awal. Namun, penerapan lebih lanjut memerlukan validasi menggunakan data internal institusi serta evaluasi model yang lebih mendalam.

## 🎯 10. Action Items

Berdasarkan hasil analisis, beberapa rekomendasi yang dapat dipertimbangkan adalah:

1. **Pemantauan akademik sejak semester pertama.** Memantau perkembangan nilai, jumlah mata kuliah yang disetujui, dan approval rate mahasiswa.
2. **Pendampingan administrasi dan pembiayaan.** Menyediakan informasi pembayaran, konsultasi administrasi, dan akses informasi bantuan pendidikan.
3. **Evaluasi program studi.** Meninjau perbedaan pola status akhir antarprogram studi dengan mempertimbangkan jumlah observasi dan interval kepercayaan.
4. **Evaluasi akses beasiswa.** Meninjau penyampaian informasi dan pendampingan penerima beasiswa.
5. **Pemanfaatan prediksi secara bertanggung jawab.** Menjadikan hasil prediksi sebagai informasi pendukung yang tetap memerlukan peninjauan manusia.
6. **Validasi menggunakan data internal.** Menguji model menggunakan data Jaya Jaya Institut sebelum mempertimbangkan penerapan operasional.

Rekomendasi tersebut merupakan usulan berdasarkan pola pada dataset publik dan perlu disesuaikan dengan kondisi institusi sebenarnya.

## 📁 11. Project Structure

```text
student-prediction/
│
├── config/
│   └── app_config.json
│
├── data/
│   └── data.csv
│
├── notebooks/
│   └── Notebooks.ipynb
│
├── app.py
├── model_final.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

Notebook juga menghasilkan file pendukung dashboard berupa `data_dashboard.csv` dan `data_dashboard_dictionary.csv`. Pastikan file tersebut disertakan dalam paket submission sesuai kebutuhan proyek.

## 🛠️ 12. Tech Stack

| Kategori | Teknologi |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Dashboard | Google Looker Studio |
| Web Application | Streamlit |
| Development Environment | Google Colab, Jupyter Notebook |

Dependencies untuk menjalankan proyek dicantumkan dalam file `requirements.txt`.

## 📚 13. References

1. UCI Machine Learning Repository. [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success).
2. Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). [Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89).
3. [Scikit-learn Documentation](https://scikit-learn.org/stable/).
4. [Streamlit Documentation](https://docs.streamlit.io/).
5. [Google Looker Studio](https://lookerstudio.google.com/).

---

**Author:** Liwa Uddin  
**GitHub:** [@liwauddin928-arch](https://github.com/liwauddin928-arch)

*This project is developed as a Data Science and Machine Learning portfolio project.*