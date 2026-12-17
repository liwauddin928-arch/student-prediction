# 🎓 Prediksi Keberhasilan Studi Mahasiswa

Aplikasi Machine Learning berbasis **Streamlit** untuk memperkirakan status akhir studi mahasiswa berdasarkan informasi pendaftaran, latar belakang mahasiswa, kondisi ekonomi, dan hasil akademik semester pertama.

Proyek ini menggunakan algoritma **Logistic Regression** untuk melakukan klasifikasi ke dalam tiga kategori: `Dropout`, `Enrolled`, dan `Graduate`.

## 📌 Project Overview

Keberhasilan studi mahasiswa dipengaruhi oleh berbagai faktor, baik akademik maupun non-akademik. Proyek ini dikembangkan untuk mengeksplorasi pemanfaatan Machine Learning dalam mengidentifikasi kemungkinan status akhir studi berdasarkan pola yang terdapat pada data historis mahasiswa.

Aplikasi melakukan prediksi menggunakan data hingga semester pertama. Hasil prediksi diharapkan dapat menjadi bahan eksplorasi dan pendukung analisis, bukan sebagai penentu keputusan akademik.

## 🎯 Project Objectives

- Mengembangkan model klasifikasi untuk memprediksi status akhir studi mahasiswa.
- Mengidentifikasi pola dari informasi pendaftaran dan kondisi akademik mahasiswa.
- Menyajikan hasil analisis dan prediksi melalui aplikasi interaktif.
- Mengeksplorasi penerapan Machine Learning dalam konteks pendidikan.

## 📊 Dataset

Dataset yang digunakan adalah **Predict Students' Dropout and Academic Success** dari UCI Machine Learning Repository.

Sumber dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

Dataset mencakup informasi mengenai:

- Data pribadi dan latar belakang mahasiswa.
- Informasi pendaftaran dan program studi.
- Pendidikan dan pekerjaan orang tua.
- Kondisi pembayaran biaya pendidikan dan beasiswa.
- Hasil akademik semester pertama.
- Indikator ekonomi makro.

**Target variable:**

| Kelas | Keterangan |
|---|---|
| Dropout | Mahasiswa berhenti atau tidak melanjutkan studi |
| Enrolled | Mahasiswa masih terdaftar |
| Graduate | Mahasiswa menyelesaikan studi |

## ⚙️ Methodology

Algoritma yang digunakan dalam aplikasi adalah **Logistic Regression** untuk menyelesaikan permasalahan klasifikasi multikelas.

Model menerima 30 fitur sebagai variabel input dan menghasilkan prediksi salah satu dari tiga kategori status mahasiswa.

Tahapan utama proyek:

1. Memahami dan mempersiapkan dataset.
2. Melakukan pengolahan data dan penyiapan fitur.
3. Mengembangkan model klasifikasi.
4. Mengevaluasi performa model.
5. Menyimpan model dalam format Joblib.
6. Mengintegrasikan model ke aplikasi Streamlit.

## 📈 Model Evaluation

Berdasarkan hasil evaluasi yang ditampilkan pada aplikasi:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 74.58% |
| Macro Precision | 68.22% |
| Macro Recall | 65.69% |
| Macro F1-Score | 66.34% |

Evaluasi juga ditampilkan melalui classification report dan confusion matrix untuk melihat performa model pada masing-masing kelas.

## 🖥️ Application Features

Aplikasi dikembangkan menggunakan Streamlit dan memiliki empat halaman utama:

**1. Ringkasan (Overview)**

Menampilkan gambaran umum proyek, distribusi status mahasiswa, dan tahapan penggunaan aplikasi.

**2. Penilaian Mahasiswa (Student Assessment)**

Menyediakan formulir interaktif untuk memasukkan informasi mahasiswa dan memperoleh estimasi status akhir studi.

**3. Evaluasi Model (Model Insights)**

Menampilkan metrik evaluasi, classification report, dan confusion matrix.

**4. Tentang Proyek (About Project)**

Menyajikan informasi mengenai proyek dan konteks pengembangannya.

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Model Serialization:** Joblib
- **Data Visualization:** Plotly
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook

## 📁 Project Structure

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

## 🚀 Installation and Usage

### 1. Clone Repository

```bash
git clone https://github.com/liwauddin928-arch/student-prediction.git
```

### 2. Navigate to Project Directory

```bash
cd student-prediction
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

Aktifkan virtual environment:

Windows:

```bash
.venv\Scripts\activate
```

MacOS / Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Application

```bash
streamlit run app.py
```

Aplikasi akan berjalan secara lokal melalui browser.

## ⚠️ Limitations

- Prediksi bergantung pada pola yang dipelajari dari dataset historis.
- Hasil model tidak menjamin status akhir studi mahasiswa.
- Performa model dapat berbeda pada populasi mahasiswa dan institusi pendidikan lainnya.
- Aplikasi ditujukan untuk eksplorasi dan pendukung analisis, bukan pengambilan keputusan akademik secara otomatis.

## 👨‍💻 Author

**Liwa Uddin**

Mathematics Student | Data Science Enthusiast

GitHub: [@liwauddin928-arch](https://github.com/liwauddin928-arch)

---

*This project is developed as a Data Science and Machine Learning portfolio project.*