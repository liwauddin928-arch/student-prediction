from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ==========================================================
# 1. KONFIGURASI APLIKASI
# ==========================================================

st.set_page_config(
    page_title="Prediksi Keberhasilan Studi Mahasiswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_final.joblib"
CONFIG_PATH = BASE_DIR / "config" / "app_config.json"
DATA_PATH = BASE_DIR / "data" / "data.csv"

FEATURE_COLUMNS = [
    "Marital_status",
    "Application_mode",
    "Application_order",
    "Course",
    "Daytime_evening_attendance",
    "Previous_qualification",
    "Previous_qualification_grade",
    "Nacionality",
    "Mothers_qualification",
    "Fathers_qualification",
    "Mothers_occupation",
    "Fathers_occupation",
    "Admission_grade",
    "Displaced",
    "Educational_special_needs",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Gender",
    "Scholarship_holder",
    "Age_at_enrollment",
    "International",
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
    "Unemployment_rate",
    "Inflation_rate",
    "GDP"
]

TARGET_CLASSES = [
    "Dropout",
    "Enrolled",
    "Graduate"
]

# Menggunakan label asli dataset.
STATUS_LABELS = {
    "Dropout": "Dropout",
    "Enrolled": "Enrolled",
    "Graduate": "Graduate"
}

CATEGORY_COLUMNS = [
    "Marital_status",
    "Application_mode",
    "Course",
    "Previous_qualification",
    "Nacionality",
    "Mothers_qualification",
    "Fathers_qualification",
    "Mothers_occupation",
    "Fathers_occupation"
]

BINARY_COLUMNS = [
    "Daytime_evening_attendance",
    "Displaced",
    "Educational_special_needs",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Gender",
    "Scholarship_holder",
    "International"
]

COUNT_COLUMNS = [
    "Application_order",
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_without_evaluations"
]

BINARY_LABELS = {
    "Daytime_evening_attendance": {
        0: "Sore / Malam",
        1: "Pagi / Siang"
    },
    "Displaced": {
        0: "Tidak",
        1: "Ya"
    },
    "Educational_special_needs": {
        0: "Tidak",
        1: "Ya"
    },
    "Debtor": {
        0: "Tidak",
        1: "Ya"
    },
    "Tuition_fees_up_to_date": {
        0: "Belum",
        1: "Sudah"
    },
    "Gender": {
        0: "Perempuan",
        1: "Laki-laki"
    },
    "Scholarship_holder": {
        0: "Tidak",
        1: "Ya"
    },
    "International": {
        0: "Tidak",
        1: "Ya"
    }
}

# Petunjuk singkat ditampilkan pada setiap input agar pengguna memahami
# arti fitur sebelum memasukkan nilai. Kode kategori tetap mengikuti dataset.
FIELD_HELP = {
    "Marital_status": "Status perkawinan mahasiswa sesuai kategori pada dataset.",
    "Application_mode": "Kode jalur atau metode pendaftaran mahasiswa.",
    "Application_order": "Urutan pilihan program studi pada proses pendaftaran; pilih nilai yang tercatat.",
    "Course": "Program studi yang dipilih mahasiswa.",
    "Daytime_evening_attendance": "Jadwal perkuliahan: pagi/siang atau sore/malam.",
    "Previous_qualification": "Jenis pendidikan atau kualifikasi yang diselesaikan sebelum masuk perguruan tinggi.",
    "Previous_qualification_grade": "Nilai pada kualifikasi pendidikan sebelumnya, dalam rentang data yang tersedia.",
    "Nacionality": "Kode kewarganegaraan sebagaimana tercatat pada dataset.",
    "Mothers_qualification": "Tingkat pendidikan ibu menurut kategori dataset.",
    "Fathers_qualification": "Tingkat pendidikan ayah menurut kategori dataset.",
    "Mothers_occupation": "Kategori pekerjaan ibu menurut dataset.",
    "Fathers_occupation": "Kategori pekerjaan ayah menurut dataset.",
    "Admission_grade": "Nilai penerimaan mahasiswa sesuai skala pada dataset.",
    "Displaced": "Indikator displaced sesuai definisi asli dataset; bukan otomatis berarti mahasiswa pindahan.",
    "Educational_special_needs": "Menunjukkan apakah mahasiswa tercatat memiliki kebutuhan pendidikan khusus.",
    "Debtor": "Status tunggakan/debtor sebagaimana tercatat pada data.",
    "Tuition_fees_up_to_date": "Menunjukkan apakah pembayaran biaya pendidikan tercatat tepat waktu.",
    "Gender": "Jenis kelamin sesuai pengkodean pada dataset.",
    "Scholarship_holder": "Menunjukkan status penerima beasiswa pada dataset.",
    "Age_at_enrollment": "Usia mahasiswa ketika pertama kali mendaftar.",
    "International": "Menunjukkan apakah mahasiswa tercatat sebagai mahasiswa internasional.",
    "Curricular_units_1st_sem_credited": "Jumlah satuan mata kuliah semester pertama yang diakui/kreditkan.",
    "Curricular_units_1st_sem_enrolled": "Jumlah satuan mata kuliah yang diambil pada semester pertama.",
    "Curricular_units_1st_sem_evaluations": "Jumlah evaluasi yang tercatat pada semester pertama.",
    "Curricular_units_1st_sem_approved": "Jumlah satuan mata kuliah semester pertama yang berhasil disetujui/lulus.",
    "Curricular_units_1st_sem_grade": "Nilai rata-rata semester pertama pada skala dataset.",
    "Curricular_units_1st_sem_without_evaluations": "Jumlah satuan mata kuliah semester pertama tanpa evaluasi.",
    "Unemployment_rate": "Tingkat pengangguran pada kombinasi indikator ekonomi yang tersedia di dataset.",
    "Inflation_rate": "Tingkat inflasi pada kombinasi indikator ekonomi yang tersedia di dataset.",
    "GDP": "Indikator GDP sesuai nilai yang tercatat pada dataset."
}

CLASS_COLORS = {
    "Dropout": "#B66A57",
    "Enrolled": "#D6A84F",
    "Graduate": "#368477"
}


# ==========================================================
# 2. TAMPILAN APLIKASI / CSS
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --bg-app: #F4F6F5;
    --bg-card: #FFFFFF;
    --bg-sidebar: #142C3C;
    --ink-primary: #142C3C;
    --ink-body: #172E3B;
    --ink-muted: #5A6973;
    --line-soft: #E1E7E5;
    --brand: #368477;
    --brand-dark: #28695F;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background-color: var(--bg-app);
    color: var(--ink-body);
}

[data-testid="stHeader"] {
    background: transparent;
}

.main .block-container {
    max-width: 1440px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3,
[data-testid="stHeading"] h1,
[data-testid="stHeading"] h2,
[data-testid="stHeading"] h3 {
    color: var(--ink-primary) !important;
    font-family: 'Manrope', sans-serif !important;
    letter-spacing: -0.03em;
}

.stApp p,
.stApp span,
.stApp label,
.stApp li {
    color: var(--ink-body);
}

/* SIDEBAR */

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background-color: var(--bg-sidebar) !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #F4F6F5 !important;
}

section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label,
section[data-testid="stSidebar"] [data-testid="stRadio"] label *,
section[data-testid="stSidebar"] [data-testid="stRadio"] p,
section[data-testid="stSidebar"] [data-testid="stRadio"] span {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] {
    border-color: #F4F6F5 !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] {
    border-color: #368477 !important;
}

/* LABEL INPUT */

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stSelectbox label,
.stNumberInput label {
    color: var(--ink-primary) !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* DROPDOWN */

[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-color: #CBD5D1 !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="select"] input {
    color: var(--ink-primary) !important;
    opacity: 1 !important;
}

[data-baseweb="select"] input::placeholder {
    color: #687780 !important;
    opacity: 1 !important;
}

[data-baseweb="select"] svg {
    fill: var(--ink-primary) !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] li,
[data-baseweb="menu"] li span {
    color: var(--ink-primary) !important;
}

/* INPUT ANGKA */

[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: var(--ink-primary) !important;
    border-color: #CBD5D1 !important;
    opacity: 1 !important;
}

[data-testid="stNumberInput"] input::placeholder {
    color: #687780 !important;
    opacity: 1 !important;
}

[data-testid="stNumberInput"] button {
    color: var(--ink-primary) !important;
    background-color: #FFFFFF !important;
}

/* KARTU METRIK */

[data-testid="stMetric"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--line-soft) !important;
    border-radius: 12px !important;
    padding: 16px 18px !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: var(--ink-muted) !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: var(--ink-primary) !important;
    font-family: 'Manrope', sans-serif !important;
    font-variant-numeric: tabular-nums;
}

/* FORM */

[data-testid="stForm"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--line-soft) !important;
    border-radius: 12px !important;
    padding: 22px !important;
}

/* TOMBOL */

[data-testid="stFormSubmitButton"] > button,
div.stFormSubmitButton > button,
button[kind="primary"] {
    background-color: var(--brand) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    min-height: 46px !important;
    font-weight: 700 !important;
    transition: background-color 0.15s ease;
}

[data-testid="stFormSubmitButton"] > button:hover,
div.stFormSubmitButton > button:hover,
button[kind="primary"]:hover {
    background-color: var(--brand-dark) !important;
    color: #FFFFFF !important;
}

.eyebrow {
    color: var(--brand-dark);
    font-family: 'Manrope', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.note {
    color: var(--ink-muted);
    font-size: 0.875rem;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. MEMUAT MODEL, KONFIGURASI, DAN DATASET
# ==========================================================

@st.cache_resource
def load_artifact():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise TypeError(
            "Artifact model harus berbentuk dictionary."
        )

    required_keys = {
        "model",
        "feature_columns",
        "target_classes"
    }

    if not required_keys.issubset(artifact.keys()):
        raise ValueError(
            "Struktur artifact model tidak sesuai."
        )

    if list(artifact["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError(
            "Urutan fitur dalam artifact tidak sesuai."
        )

    if list(artifact["target_classes"]) != TARGET_CLASSES:
        raise ValueError(
            "Urutan kelas target dalam artifact tidak sesuai."
        )

    loaded_model = artifact["model"]

    if not hasattr(loaded_model, "predict"):
        raise ValueError(
            "Model tidak memiliki fungsi predict()."
        )

    if not hasattr(loaded_model, "predict_proba"):
        raise ValueError(
            "Model tidak mendukung predict_proba()."
        )

    if list(loaded_model.classes_) != TARGET_CLASSES:
        raise ValueError(
            "Urutan kelas model tidak sesuai dengan target."
        )

    return artifact


@st.cache_data
def load_config():

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Konfigurasi tidak ditemukan: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    raw_mappings = config.get("category_mappings")

    if not isinstance(raw_mappings, dict):
        raise ValueError(
            "Key category_mappings tidak ditemukan."
        )

    mappings = {}

    for column in CATEGORY_COLUMNS:

        if column not in raw_mappings:
            raise ValueError(
                f"Mapping kategori {column} tidak ditemukan."
            )

        mappings[column] = {
            int(code): str(label)
            for code, label in raw_mappings[column].items()
        }

    return mappings


@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}"
        )

    dataset = pd.read_csv(DATA_PATH, sep=";")

    required_columns = FEATURE_COLUMNS + ["Status"]

    missing_columns = [
        column for column in required_columns
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom dataset tidak lengkap: {missing_columns}"
        )

    if dataset.empty:
        raise ValueError("Dataset kosong.")

    if dataset[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError(
            "Dataset memiliki nilai kosong pada fitur prediksi."
        )

    unexpected_classes = (
        set(dataset["Status"].dropna().unique())
        - set(TARGET_CLASSES)
    )

    if unexpected_classes:
        raise ValueError(
            f"Kelas target tidak dikenal: {unexpected_classes}"
        )

    if dataset["Status"].isnull().any():
        raise ValueError(
            "Dataset memiliki nilai kosong pada target Status."
        )

    return dataset


# Periksa file proyek

missing_files = [
    path.name
    for path in [MODEL_PATH, CONFIG_PATH, DATA_PATH]
    if not path.exists()
]

if missing_files:

    st.error("Beberapa file proyek belum ditemukan.")

    for filename in missing_files:
        st.write(f"- {filename}")

    st.stop()


# Muat komponen proyek

try:

    artifact = load_artifact()
    model = artifact["model"]
    mappings = load_config()
    data = load_dataset()

except Exception as error:

    st.error(
        f"Gagal memuat komponen proyek: {error}"
    )

    st.stop()


# ==========================================================
# 4. VALIDASI MAPPING KATEGORI
# ==========================================================

for column in CATEGORY_COLUMNS:

    available_codes = set(
        pd.to_numeric(
            data[column],
            errors="coerce"
        ).dropna().astype(int).unique()
    )

    configured_codes = set(mappings[column].keys())

    missing_mapping = available_codes - configured_codes

    if missing_mapping:

        st.error(
            f"Mapping kategori {column} belum lengkap. "
            f"Kode yang belum memiliki label: "
            f"{sorted(missing_mapping)}"
        )

        st.stop()


# ==========================================================
# 5. FUNGSI INPUT
# ==========================================================

def category_input(column, label):

    options = mappings[column]

    available_codes = sorted(
        pd.to_numeric(
            data[column],
            errors="coerce"
        ).dropna().astype(int).unique()
    )

    return st.selectbox(
        label,
        options=available_codes,
        index=None,
        placeholder="Pilih salah satu",
        format_func=lambda code: (
            f"{options[code]} (Kode {code})"
        ),
        help=FIELD_HELP.get(column),
        key=f"category_{column}"
    )


def binary_input(column, label):

    values = sorted(
        pd.to_numeric(
            data[column],
            errors="coerce"
        ).dropna().astype(int).unique()
    )

    labels = BINARY_LABELS.get(column, {})

    return st.selectbox(
        label,
        options=values,
        index=None,
        placeholder="Pilih salah satu",
        format_func=lambda value: (
            labels.get(value, f"Kode {value}")
        ),
        help=FIELD_HELP.get(column),
        key=f"binary_{column}"
    )


def count_input(column, label):

    values = sorted(
        pd.to_numeric(
            data[column],
            errors="coerce"
        ).dropna().astype(int).unique()
    )

    return st.selectbox(
        label,
        options=values,
        index=None,
        placeholder="Pilih jumlah",
        help=FIELD_HELP.get(column),
        key=f"count_{column}"
    )


def numeric_input(
    column,
    label,
    step=0.1,
    min_override=None,
    max_override=None
):

    values = pd.to_numeric(
        data[column],
        errors="coerce"
    ).dropna()

    if values.empty:
        raise ValueError(
            f"Tidak ditemukan nilai numerik untuk {column}."
        )

    minimum = (
        float(values.min())
        if min_override is None
        else float(min_override)
    )

    maximum = (
        float(values.max())
        if max_override is None
        else float(max_override)
    )

    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError(
            f"Rentang nilai {column} tidak valid."
        )

    if minimum > maximum:
        raise ValueError(
            f"Minimum lebih besar dari maksimum pada {column}."
        )

    if isinstance(step, int) and not isinstance(step, bool):

        minimum = int(np.ceil(minimum))
        maximum = int(np.floor(maximum))
        step = int(step)

        return st.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=None,
            step=step,
            placeholder="Masukkan nilai",
            help=FIELD_HELP.get(column),
            key=f"numeric_{column}"
        )

    return st.number_input(
        label,
        min_value=float(minimum),
        max_value=float(maximum),
        value=None,
        step=float(step),
        format="%.2f",
        placeholder="Masukkan nilai",
        help=FIELD_HELP.get(column),
        key=f"numeric_{column}"
    )


def macro_input():

    macro_columns = [
        "Unemployment_rate",
        "Inflation_rate",
        "GDP"
    ]

    macro_data = (
        data[macro_columns]
        .drop_duplicates()
        .sort_values(macro_columns)
        .reset_index(drop=True)
    )

    options = [
        tuple(float(value) for value in row)
        for row in macro_data.to_numpy()
    ]

    def format_macro(index):

        unemployment, inflation, gdp = options[index]

        return (
            f"Pengangguran {unemployment:g}% | "
            f"Inflasi {inflation:g}% | "
            f"Pertumbuhan PDB {gdp:g}"
        )

    selected_index = st.selectbox(
        "Kombinasi Indikator Ekonomi",
        options=list(range(len(options))),
        index=None,
        placeholder="Pilih kombinasi indikator ekonomi",
        format_func=format_macro,
        help=(
            "Pilih satu kombinasi pengangguran, inflasi, dan GDP "
            "yang benar-benar tercatat bersama pada dataset."
        ),
        key="macro_combination"
    )

    if selected_index is None:
        return None

    return options[selected_index]


def apply_example_profile(row):
    """Isi widget dengan satu baris fitur dari dataset publik."""

    integer_numeric_columns = {"Age_at_enrollment"}
    decimal_columns = {
        "Previous_qualification_grade",
        "Admission_grade",
        "Curricular_units_1st_sem_grade",
        "Unemployment_rate",
        "Inflation_rate",
        "GDP"
    }

    for column in FEATURE_COLUMNS:
        if column in CATEGORY_COLUMNS:
            widget_key = f"category_{column}"
            st.session_state[widget_key] = int(row[column])
        elif column in BINARY_COLUMNS:
            widget_key = f"binary_{column}"
            st.session_state[widget_key] = int(row[column])
        elif column in COUNT_COLUMNS:
            widget_key = f"count_{column}"
            st.session_state[widget_key] = int(row[column])
        elif column in integer_numeric_columns:
            widget_key = f"numeric_{column}"
            st.session_state[widget_key] = int(row[column])
        elif column in decimal_columns:
            widget_key = f"numeric_{column}"
            st.session_state[widget_key] = float(row[column])
        else:
            raise KeyError(
                f"Belum ada aturan pengisian contoh untuk fitur {column}."
            )

    macro_columns = [
        "Unemployment_rate",
        "Inflation_rate",
        "GDP"
    ]
    macro_data = (
        data[macro_columns]
        .drop_duplicates()
        .sort_values(macro_columns)
        .reset_index(drop=True)
    )
    macro_options = [
        tuple(float(value) for value in values)
        for values in macro_data.to_numpy()
    ]
    selected_macro = tuple(float(row[column]) for column in macro_columns)

    if selected_macro not in macro_options:
        raise ValueError(
            "Kombinasi indikator ekonomi pada profil contoh tidak ditemukan."
        )

    st.session_state["macro_combination"] = macro_options.index(selected_macro)


# ==========================================================
# 6. SIDEBAR / NAVIGASI
# ==========================================================

PAGE_OPTIONS = {
    "Ringkasan": "Overview",
    "Penilaian Mahasiswa": "Student Assessment",
    "Evaluasi Model": "Model Insights",
    "Tentang Proyek": "About Project"
}

with st.sidebar:

    st.markdown("# STUDENT")
    st.markdown("# SUCCESS")

    st.caption("PREDIKSI HASIL AKADEMIK")

    st.divider()

    selected_page = st.radio(
        "NAVIGASI",
        list(PAGE_OPTIONS.keys())
    )

    page = PAGE_OPTIONS[selected_page]

    st.divider()

    st.caption("TITIK PREDIKSI")
    st.markdown("**Setelah Semester Pertama**")

    st.caption("30 Fitur · 3 Kelas")


# ==========================================================
# 7. HALAMAN RINGKASAN
# ==========================================================

if page == "Overview":

    st.markdown(
        '<div class="eyebrow">RUANG KERJA ANALISIS AKADEMIK</div>',
        unsafe_allow_html=True
    )

    st.title("Prediksi Keberhasilan Studi Mahasiswa")

    st.write(
        "Aplikasi ini digunakan untuk memperkirakan status akhir "
        "mahasiswa berdasarkan informasi pendaftaran dan "
        "hasil akademik semester pertama."
    )

    st.caption(
        "Aplikasi ini merupakan alat bantu analisis, "
        "bukan penentu status akademik mahasiswa."
    )

    st.divider()

    counts = (
        data["Status"]
        .value_counts()
        .reindex(TARGET_CLASSES, fill_value=0)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Jumlah Data Mahasiswa",
        f"{len(data):,}".replace(",", ".")
    )

    c2.metric("Jumlah Fitur", "30")
    c3.metric("Jumlah Kelas Status", "3")
    c4.metric("Algoritma", "Logistic Regression")

    st.divider()

    st.subheader("Distribusi Status Mahasiswa dalam Dataset")

    left, right = st.columns([1.4, 1])

    with left:

        chart_data = (
            counts.rename_axis("Status")
            .reset_index(name="Jumlah")
        )

        fig = px.bar(
            chart_data,
            x="Status",
            y="Jumlah",
            color="Status",
            text="Jumlah",
            custom_data=[
                chart_data["Jumlah"] / len(data) * 100
            ],
            color_discrete_map=CLASS_COLORS,
            category_orders={
                "Status": TARGET_CLASSES
            }
        )

        fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Jumlah: %{y:,}<br>"
                "Persentase: %{customdata[0]:.2f}%"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            showlegend=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis_title="Status",
            yaxis_title="Jumlah mahasiswa"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        st.markdown("#### Rincian Distribusi")

        for status in TARGET_CLASSES:

            total = int(counts[status])
            percentage = total / len(data)

            st.write(
                f"**{status}** — "
                f"{total:,} mahasiswa "
                f"({percentage * 100:.1f}%)"
                .replace(",", ".")
            )

            st.progress(float(percentage))

    st.divider()

    st.subheader("Tahapan Penggunaan Aplikasi")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("**01 — Masukkan Data**")

        st.write(
            "Masukkan informasi pendaftaran, latar belakang, "
            "kondisi mahasiswa, dan hasil akademik semester pertama."
        )

    with c2:

        st.markdown("**02 — Proses Prediksi**")

        st.write(
            "Model memproses 30 fitur untuk menghasilkan "
            "estimasi tiga kelas status mahasiswa."
        )

    with c3:

        st.markdown("**03 — Tinjau Hasil**")

        st.write(
            "Periksa hasil klasifikasi dan skor probabilitas "
            "yang dihasilkan oleh model."
        )

    st.info(
        "Fitur semester kedua tidak digunakan karena "
        "titik prediksi ditetapkan setelah semester pertama."
    )


# ==========================================================
# 8. HALAMAN PENILAIAN MAHASISWA
# ==========================================================

elif page == "Student Assessment":

    st.markdown(
        '<div class="eyebrow">PENILAIAN INDIVIDU</div>',
        unsafe_allow_html=True
    )

    st.title("Penilaian Mahasiswa")

    st.write(
        "Lengkapi informasi mahasiswa untuk memperoleh "
        "estimasi status akhir studi."
    )

    st.caption(
        "Isi seluruh informasi berdasarkan data yang tersedia. "
        "Gunakan profil contoh untuk mengisi formulir secara otomatis, "
        "lalu sesuaikan nilainya jika diperlukan."
    )

    st.markdown("### Mulai dengan Profil Contoh")
    st.info(
        "Profil contoh diambil dari baris dataset publik yang digunakan "
        "dalam proyek ini. Profil tersebut hanya untuk demonstrasi, "
        "bukan data aktual mahasiswa Jaya Jaya Institut dan bukan "
        "rekomendasi keputusan akademik."
    )

    example_profiles = (
        data[FEATURE_COLUMNS]
        .sample(n=min(3, len(data)), random_state=42)
        .reset_index(drop=True)
    )
    example_options = list(range(len(example_profiles)))
    selected_example = st.selectbox(
        "Pilih profil contoh",
        options=example_options,
        format_func=lambda index: f"Profil contoh {index + 1}",
        key="example_profile_selector",
        help=(
            "Setiap profil merupakan satu baris fitur dari dataset publik. "
            "Status aktual tidak ditampilkan pada formulir contoh."
        )
    )

    if st.button(
        "Isi Formulir dengan Profil Contoh",
        key="load_example_profile",
        type="secondary",
        width="stretch"
    ):
        try:
            apply_example_profile(example_profiles.iloc[selected_example])
            st.success(
                "Profil contoh berhasil dimuat. Kamu dapat meninjau "
                "dan mengubah setiap nilai sebelum menjalankan prediksi."
            )
        except Exception as error:
            st.error(f"Profil contoh gagal dimuat: {error}")

    st.divider()

    with st.form("assessment_form"):

        input_values = {}

        # --------------------------------------------------
        # A. INFORMASI PRIBADI
        # --------------------------------------------------

        st.subheader("01 — Informasi Pribadi")

        c1, c2 = st.columns(2)

        with c1:

            input_values["Marital_status"] = category_input(
                "Marital_status",
                "Status Perkawinan"
            )

            input_values["Gender"] = binary_input(
                "Gender",
                "Jenis Kelamin"
            )

        with c2:

            input_values["Age_at_enrollment"] = numeric_input(
                "Age_at_enrollment",
                "Usia Saat Mendaftar",
                step=1
            )

            input_values["Nacionality"] = category_input(
                "Nacionality",
                "Kewarganegaraan"
            )

        st.divider()

        # --------------------------------------------------
        # B. INFORMASI PENDAFTARAN
        # --------------------------------------------------

        st.subheader("02 — Informasi Pendaftaran")

        c1, c2 = st.columns(2)

        with c1:

            input_values["Application_mode"] = category_input(
                "Application_mode",
                "Jalur Pendaftaran"
            )

            input_values["Application_order"] = count_input(
                "Application_order",
                "Urutan Pilihan Program Studi"
            )

            input_values["Course"] = category_input(
                "Course",
                "Program Studi"
            )

            input_values[
                "Daytime_evening_attendance"
            ] = binary_input(
                "Daytime_evening_attendance",
                "Waktu Perkuliahan"
            )

        with c2:

            input_values[
                "Previous_qualification"
            ] = category_input(
                "Previous_qualification",
                "Pendidikan Sebelumnya"
            )

            input_values[
                "Previous_qualification_grade"
            ] = numeric_input(
                "Previous_qualification_grade",
                "Nilai Pendidikan Sebelumnya",
                step=0.1,
                min_override=0,
                max_override=200
            )

            input_values["Admission_grade"] = numeric_input(
                "Admission_grade",
                "Nilai Penerimaan",
                step=0.1,
                min_override=0,
                max_override=200
            )

        st.divider()

        # --------------------------------------------------
        # C. LATAR BELAKANG KELUARGA
        # --------------------------------------------------

        st.subheader("03 — Latar Belakang Keluarga")

        c1, c2 = st.columns(2)

        with c1:

            input_values[
                "Mothers_qualification"
            ] = category_input(
                "Mothers_qualification",
                "Pendidikan Ibu"
            )

            input_values[
                "Mothers_occupation"
            ] = category_input(
                "Mothers_occupation",
                "Pekerjaan Ibu"
            )

        with c2:

            input_values[
                "Fathers_qualification"
            ] = category_input(
                "Fathers_qualification",
                "Pendidikan Ayah"
            )

            input_values[
                "Fathers_occupation"
            ] = category_input(
                "Fathers_occupation",
                "Pekerjaan Ayah"
            )

        st.divider()

        # --------------------------------------------------
        # D. KONDISI MAHASISWA
        # --------------------------------------------------

        st.subheader("04 — Kondisi Mahasiswa")

        c1, c2, c3 = st.columns(3)

        with c1:

            input_values["Displaced"] = binary_input(
                "Displaced",
                "Status Displaced"
            )

        with c2:

            input_values[
                "Educational_special_needs"
            ] = binary_input(
                "Educational_special_needs",
                "Kebutuhan Pendidikan Khusus"
            )

        with c3:

            input_values["International"] = binary_input(
                "International",
                "Mahasiswa Internasional"
            )

        st.caption(
            "Status Displaced mengikuti variabel asli dataset "
            "dan tidak secara otomatis berarti mahasiswa pindahan."
        )

        st.divider()

        # --------------------------------------------------
        # E. KINERJA AKADEMIK SEMESTER PERTAMA
        # --------------------------------------------------

        st.subheader("05 — Kinerja Akademik Semester Pertama")

        c1, c2 = st.columns(2)

        with c1:

            input_values[
                "Curricular_units_1st_sem_credited"
            ] = count_input(
                "Curricular_units_1st_sem_credited",
                "Jumlah Mata Kuliah yang Diakui"
            )

            input_values[
                "Curricular_units_1st_sem_enrolled"
            ] = count_input(
                "Curricular_units_1st_sem_enrolled",
                "Jumlah Mata Kuliah yang Diambil"
            )

            input_values[
                "Curricular_units_1st_sem_evaluations"
            ] = count_input(
                "Curricular_units_1st_sem_evaluations",
                "Jumlah Evaluasi"
            )

        with c2:

            input_values[
                "Curricular_units_1st_sem_approved"
            ] = count_input(
                "Curricular_units_1st_sem_approved",
                "Jumlah Mata Kuliah yang Lulus"
            )

            input_values[
                "Curricular_units_1st_sem_grade"
            ] = numeric_input(
                "Curricular_units_1st_sem_grade",
                "Nilai Semester Pertama",
                step=0.01,
                min_override=0,
                max_override=20
            )

            input_values[
                "Curricular_units_1st_sem_without_evaluations"
            ] = count_input(
                "Curricular_units_1st_sem_without_evaluations",
                "Jumlah Mata Kuliah Tanpa Evaluasi"
            )

        st.divider()

        # --------------------------------------------------
        # F. KONDISI KEUANGAN
        # --------------------------------------------------

        st.subheader("06 — Kondisi Keuangan")

        c1, c2 = st.columns(2)

        with c1:

            input_values["Debtor"] = binary_input(
                "Debtor",
                "Memiliki Tunggakan"
            )

        with c2:

            input_values[
                "Tuition_fees_up_to_date"
            ] = binary_input(
                "Tuition_fees_up_to_date",
                "Pembayaran Biaya Pendidikan"
            )

        input_values["Scholarship_holder"] = binary_input(
            "Scholarship_holder",
            "Penerima Beasiswa"
        )

        st.divider()

        # --------------------------------------------------
        # G. INDIKATOR EKONOMI
        # --------------------------------------------------

        st.subheader("07 — Indikator Ekonomi Makro")

        st.caption(
            "Pilihan dibatasi pada kombinasi indikator ekonomi "
            "yang benar-benar terdapat dalam dataset."
        )

        selected_macro = macro_input()

        if selected_macro is not None:

            input_values["Unemployment_rate"] = selected_macro[0]
            input_values["Inflation_rate"] = selected_macro[1]
            input_values["GDP"] = selected_macro[2]

        else:

            input_values["Unemployment_rate"] = None
            input_values["Inflation_rate"] = None
            input_values["GDP"] = None

        st.divider()

        submitted = st.form_submit_button(
            "Jalankan Prediksi",
            type="primary",
            width="stretch"
        )

    # ------------------------------------------------------
    # PROSES PREDIKSI
    # ------------------------------------------------------

    if submitted:

        missing_inputs = [
            column
            for column in FEATURE_COLUMNS
            if input_values.get(column) is None
        ]

        if missing_inputs:

            st.error(
                "Prediksi belum dapat dilakukan. "
                "Lengkapi seluruh informasi terlebih dahulu."
            )

            missing_labels = {
                "Marital_status": "Status Perkawinan",
                "Application_mode": "Jalur Pendaftaran",
                "Application_order": "Urutan Pilihan Program Studi",
                "Course": "Program Studi",
                "Daytime_evening_attendance": "Waktu Perkuliahan",
                "Previous_qualification": "Pendidikan Sebelumnya",
                "Previous_qualification_grade": "Nilai Pendidikan Sebelumnya",
                "Nacionality": "Kewarganegaraan",
                "Mothers_qualification": "Pendidikan Ibu",
                "Fathers_qualification": "Pendidikan Ayah",
                "Mothers_occupation": "Pekerjaan Ibu",
                "Fathers_occupation": "Pekerjaan Ayah",
                "Admission_grade": "Nilai Penerimaan",
                "Displaced": "Status Displaced",
                "Educational_special_needs": "Kebutuhan Pendidikan Khusus",
                "Debtor": "Memiliki Tunggakan",
                "Tuition_fees_up_to_date": "Pembayaran Biaya Pendidikan",
                "Gender": "Jenis Kelamin",
                "Scholarship_holder": "Penerima Beasiswa",
                "Age_at_enrollment": "Usia Saat Mendaftar",
                "International": "Mahasiswa Internasional",
                "Curricular_units_1st_sem_credited": "Jumlah Mata Kuliah yang Diakui",
                "Curricular_units_1st_sem_enrolled": "Jumlah Mata Kuliah yang Diambil",
                "Curricular_units_1st_sem_evaluations": "Jumlah Evaluasi",
                "Curricular_units_1st_sem_approved": "Jumlah Mata Kuliah yang Lulus",
                "Curricular_units_1st_sem_grade": "Nilai Semester Pertama",
                "Curricular_units_1st_sem_without_evaluations": "Jumlah Mata Kuliah Tanpa Evaluasi",
                "Unemployment_rate": "Tingkat Pengangguran",
                "Inflation_rate": "Tingkat Inflasi",
                "GDP": "Pertumbuhan PDB"
            }

            for column in missing_inputs:

                st.write(
                    f"- {missing_labels.get(column, column)}"
                )

        else:

            enrolled_units = int(
                input_values["Curricular_units_1st_sem_enrolled"]
            )
            approved_units = int(
                input_values["Curricular_units_1st_sem_approved"]
            )
            evaluations_units = int(
                input_values["Curricular_units_1st_sem_evaluations"]
            )
            units_without_evaluation = int(
                input_values["Curricular_units_1st_sem_without_evaluations"]
            )

            validation_errors = []
            if approved_units > enrolled_units:
                validation_errors.append(
                    "Jumlah mata kuliah yang lulus tidak boleh melebihi "
                    "jumlah mata kuliah yang diambil."
                )
            if approved_units > evaluations_units:
                validation_errors.append(
                    "Jumlah mata kuliah yang lulus tidak boleh melebihi "
                    "jumlah evaluasi yang tercatat."
                )
            if units_without_evaluation > enrolled_units:
                validation_errors.append(
                    "Jumlah mata kuliah tanpa evaluasi tidak boleh melebihi "
                    "jumlah mata kuliah yang diambil."
                )

            if validation_errors:
                st.error("Periksa kembali konsistensi data akademik:")
                for message in validation_errors:
                    st.write(f"- {message}")
            else:
                try:

                    # Susun data sesuai urutan fitur model.

                    input_df = pd.DataFrame(
                        [
                            [
                                input_values[column]
                                for column in FEATURE_COLUMNS
                            ]
                        ],
                        columns=FEATURE_COLUMNS
                    )

                    # Konversi kategori menjadi integer.

                    for column in CATEGORY_COLUMNS:

                        input_df[column] = (
                            input_df[column].astype(int)
                        )

                    # Konversi fitur biner menjadi integer.

                    for column in BINARY_COLUMNS:

                        input_df[column] = (
                            input_df[column].astype(int)
                        )

                    # Konversi fitur jumlah menjadi integer.

                    for column in COUNT_COLUMNS:

                        input_df[column] = (
                            input_df[column].astype(int)
                        )

                    # Konversi fitur numerik menjadi float.

                    decimal_columns = [
                        "Previous_qualification_grade",
                        "Admission_grade",
                        "Curricular_units_1st_sem_grade",
                        "Unemployment_rate",
                        "Inflation_rate",
                        "GDP"
                    ]

                    for column in decimal_columns:

                        input_df[column] = (
                            input_df[column].astype(float)
                        )

                    if list(input_df.columns) != FEATURE_COLUMNS:

                        raise ValueError(
                            "Urutan fitur input tidak sesuai."
                        )

                    # --------------------------------------------------
                    # PREDIKSI MODEL
                    # --------------------------------------------------

                    prediction = model.predict(input_df)[0]

                    probabilities = model.predict_proba(input_df)[0]

                    model_classes = list(model.classes_)

                    # Validasi hasil prediksi dan probabilitas.

                    if prediction not in model_classes:

                        raise ValueError(
                            "Kelas hasil prediksi tidak ditemukan "
                            "dalam kelas model."
                        )

                    if len(probabilities) != len(model_classes):

                        raise ValueError(
                            "Jumlah probabilitas tidak sesuai "
                            "dengan jumlah kelas model."
                        )

                    if not np.all(np.isfinite(probabilities)):

                        raise ValueError(
                            "Probabilitas model mengandung nilai "
                            "yang tidak valid."
                        )

                    if np.any(probabilities < 0) or np.any(probabilities > 1):

                        raise ValueError(
                            "Nilai probabilitas berada di luar rentang 0–1."
                        )

                    if not np.isclose(
                        np.sum(probabilities),
                        1.0,
                        atol=1e-5
                    ):

                        raise ValueError(
                            "Total probabilitas tidak mendekati 1."
                        )

                    # Probabilitas kelas yang diprediksi model.

                    prediction_probability = float(
                        probabilities[model_classes.index(prediction)]
                    )

                    # Tabel probabilitas seluruh kelas.

                    probability_df = pd.DataFrame({
                        "Status": model_classes,
                        "Probability": probabilities
                    })

                    probability_df = probability_df.sort_values(
                        by="Probability",
                        ascending=False
                    ).reset_index(drop=True)

                    # --------------------------------------------------
                    # HASIL PREDIKSI
                    # --------------------------------------------------

                    st.divider()

                    st.markdown(
                        '<div class="eyebrow">HASIL PREDIKSI</div>',
                        unsafe_allow_html=True
                    )

                    st.subheader("Estimasi Status Mahasiswa")

                    # Kartu hasil prediksi.

                    with st.container(border=True):

                        st.caption("STATUS HASIL PREDIKSI")

                        st.title(str(prediction))

                        st.metric(
                            label="Probabilitas Kelas Prediksi",
                            value=f"{prediction_probability:.2%}"
                        )

                        st.caption(
                            "Status tersebut merupakan kelas yang "
                            "dipilih oleh model berdasarkan data masukan."
                        )

                    # --------------------------------------------------
                    # TABEL PROBABILITAS
                    # --------------------------------------------------

                    st.subheader("Probabilitas Setiap Kelas")

                    probability_display = probability_df.copy()

                    probability_display["Probabilitas"] = (
                        probability_display["Probability"]
                        .map(lambda value: f"{value:.2%}")
                    )

                    probability_display = probability_display[
                        ["Status", "Probabilitas"]
                    ]

                    st.dataframe(
                        probability_display,
                        use_container_width=True,
                        hide_index=True
                    )

                    # --------------------------------------------------
                    # GRAFIK PROBABILITAS
                    # --------------------------------------------------

                    st.subheader("Distribusi Probabilitas Prediksi")

                    probability_chart = px.bar(
                        probability_df,
                        x="Status",
                        y="Probability",
                        color="Status",
                        text="Probability",
                        color_discrete_map=CLASS_COLORS,
                        category_orders={
                            "Status": TARGET_CLASSES
                        }
                    )

                    probability_chart.update_traces(
                        texttemplate="%{text:.2%}",
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate=(
                            "<b>%{x}</b><br>"
                            "Probabilitas: %{y:.2%}"
                            "<extra></extra>"
                        )
                    )

                    probability_chart.update_layout(
                        showlegend=False,
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                        xaxis_title="Status",
                        yaxis_title="Probabilitas",
                        yaxis_tickformat=".0%",
                        yaxis_range=[
                            0,
                            min(
                                1.15,
                                max(
                                    0.1,
                                    float(
                                        probability_df["Probability"].max()
                                    ) * 1.2
                                )
                            )
                        ]
                    )

                    st.plotly_chart(
                        probability_chart,
                        width="stretch"
                    )

                    # --------------------------------------------------
                    # INTERPRETASI HASIL
                    # --------------------------------------------------

                    st.subheader("Interpretasi Hasil")

                    st.info(
                        f"Model memprediksi status mahasiswa sebagai "
                        f"**{prediction}** dengan probabilitas "
                        f"**{prediction_probability:.2%}**."
                    )

                    st.warning(
                        "Hasil prediksi merupakan estimasi berdasarkan "
                        "pola yang dipelajari model, bukan kepastian "
                        "status akhir mahasiswa. Probabilitas yang "
                        "ditampilkan juga tidak otomatis menunjukkan "
                        "probabilitas yang telah terkalibrasi."
                    )

                    # --------------------------------------------------
                    # RINCIAN DATA MASUKAN
                    # --------------------------------------------------

                    with st.expander("Lihat Rincian Data Masukan"):

                        display_df = input_df.T.reset_index()

                        display_df.columns = [
                            "Fitur",
                            "Nilai Masukan"
                        ]

                        st.dataframe(
                            display_df,
                            hide_index=True,
                            width="stretch"
                        )

                except Exception as error:

                    st.error(
                        f"Prediksi gagal dilakukan: {error}"
                    )


# ==========================================================
# 9. HALAMAN EVALUASI MODEL
# ==========================================================

elif page == "Model Insights":

    st.markdown(
        '<div class="eyebrow">KINERJA MODEL</div>',
        unsafe_allow_html=True
    )

    st.title("Evaluasi Model")

    st.write(
        "Halaman ini menyajikan ringkasan hasil evaluasi "
        "model Logistic Regression dari eksperimen pengembangan."
    )

    st.caption(
        "Metrik berikut berasal dari evaluasi model final pada notebook "
        "menggunakan 885 observasi data testing."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Akurasi", "74,46%")
    c2.metric("Presisi Makro", "67,49%")
    c3.metric("Recall Makro", "64,50%")
    c4.metric("F1-Score Makro", "65,01%")

    st.divider()

    st.subheader("Laporan Klasifikasi")

    report = pd.DataFrame({
        "Kelas": [
            "Dropout",
            "Enrolled",
            "Graduate"
        ],
        "Presisi": [
            0.7881,
            0.4632,
            0.7735
        ],
        "Recall": [
            0.7465,
            0.2767,
            0.9118
        ],
        "F1-Score": [
            0.7667,
            0.3465,
            0.8370
        ],
        "Jumlah Data": [
            284,
            159,
            442
        ]
    })

    st.dataframe(
        report.style.format({
            "Presisi": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}"
        }),
        hide_index=True,
        width="stretch"
    )

    st.divider()

    st.subheader("Matriks Kebingungan (Confusion Matrix)")

    matrix = np.array([
        [212, 30, 42],
        [39, 44, 76],
        [18, 21, 403]
    ])

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=TARGET_CLASSES,
            y=TARGET_CLASSES,
            text=matrix,
            texttemplate="%{text}",
            colorscale=[
                [0, "#F4F6F5"],
                [1, "#368477"]
            ],
            hovertemplate=(
                "Aktual: %{y}<br>"
                "Prediksi: %{x}<br>"
                "Jumlah: %{z}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        xaxis_title="Hasil Prediksi",
        yaxis_title="Status Aktual",
        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    st.subheader("Interpretasi Hasil Model")

    st.markdown("""
    **1. Dropout**

    Dari 284 observasi aktual Dropout, 212 berhasil dikenali sebagai
    Dropout (recall 74,65%). Sebanyak 30 observasi diprediksi sebagai
    Enrolled dan 42 sebagai Graduate.

    **2. Enrolled**

    Dari 159 observasi aktual Enrolled, hanya 44 yang dikenali dengan
    benar (recall 27,67%). Sebanyak 39 diprediksi sebagai Dropout dan
    76 sebagai Graduate. Kelas ini merupakan kelemahan utama model.

    **3. Graduate**

    Dari 442 observasi aktual Graduate, 403 berhasil dikenali dengan
    benar (recall 91,18%). Sebanyak 18 diprediksi sebagai Dropout dan
    21 sebagai Enrolled.
    """)

    st.warning("""
    **Keterbatasan Evaluasi**

    Data pengujian pernah digunakan dalam eksperimen sebelumnya.
    Oleh karena itu, metrik ini perlu diperlakukan sebagai hasil
    evaluasi internal, bukan estimasi final yang sepenuhnya independen.

    Pengujian menggunakan data eksternal yang benar-benar baru
    diperlukan untuk menilai kemampuan generalisasi model.
    """)


# ==========================================================
# 10. HALAMAN TENTANG PROYEK
# ==========================================================

elif page == "About Project":

    st.markdown(
        '<div class="eyebrow">DOKUMENTASI PROYEK</div>',
        unsafe_allow_html=True
    )

    st.title("Tentang Proyek")

    st.write(
        "Prediksi Keberhasilan Studi Mahasiswa merupakan aplikasi "
        "analitik untuk memperkirakan status akhir studi mahasiswa "
        "menggunakan informasi pendaftaran dan akademik semester pertama."
    )

    st.divider()

    st.subheader("Latar Belakang Proyek")

    st.write("""
    Keberhasilan mahasiswa dalam menyelesaikan pendidikan
    tinggi dapat berkaitan dengan berbagai karakteristik,
    seperti informasi pendaftaran, latar belakang pendidikan,
    kondisi mahasiswa, dan kinerja akademik.

    Proyek ini menggunakan pendekatan Data Science untuk
    menganalisis data mahasiswa dan membangun model klasifikasi
    status mahasiswa.
    """)

    st.subheader("Tujuan Proyek")

    st.markdown("""
    1. Mengeksplorasi karakteristik data mahasiswa.
    2. Membangun model klasifikasi status mahasiswa.
    3. Mengevaluasi kinerja model menggunakan metrik klasifikasi.
    4. Menyediakan antarmuka untuk mencoba prediksi.
    """)

    st.divider()

    st.subheader("Informasi Dataset")

    dataset_info = pd.DataFrame({
        "Aspek": [
            "Nama Dataset",
            "Sumber",
            "Jumlah Observasi",
            "Jumlah Kolom",
            "Fitur Model",
            "Target Prediksi",
            "Kelas Target"
        ],
        "Keterangan": [
            "Predict Students' Dropout and Academic Success",
            "UCI Machine Learning Repository",
            f"{len(data):,}".replace(",", "."),
            data.shape[1],
            len(FEATURE_COLUMNS),
            "Status",
            "Dropout, Enrolled, Graduate"
        ]
    })

    st.dataframe(
        dataset_info,
        hide_index=True,
        width="stretch"
    )

    st.divider()

    st.subheader("Pengembangan Model")

    st.markdown("""
    - Algoritma: Logistic Regression.
    - Pra-pemrosesan: ColumnTransformer.
    - Jenis keluaran: Klasifikasi tiga kelas.
    - Titik prediksi: Setelah semester pertama.
    """)

    st.write("""
    Model dijalankan melalui Pipeline scikit-learn.
    Proses pra-pemrosesan dilakukan oleh pipeline yang
    telah disimpan bersama model. Oleh karena itu,
    aplikasi memberikan data masukan dengan fitur asli
    dan urutan yang sesuai dengan model.
    """)

    with st.expander("Lihat 30 Fitur Model"):

        for number, feature in enumerate(
            FEATURE_COLUMNS,
            start=1
        ):

            st.write(
                f"{number}. `{feature}`"
            )

    with st.expander("Lihat Fitur Semester Kedua yang Tidak Digunakan"):

        semester_2_features = [
            "Curricular_units_2nd_sem_credited",
            "Curricular_units_2nd_sem_enrolled",
            "Curricular_units_2nd_sem_evaluations",
            "Curricular_units_2nd_sem_approved",
            "Curricular_units_2nd_sem_grade",
            "Curricular_units_2nd_sem_without_evaluations"
        ]

        for feature in semester_2_features:

            st.write(
                f"- `{feature}`"
            )

    st.divider()

    st.subheader("Keterbatasan Proyek")

    st.markdown("""
    1. Dataset berasal dari konteks pendidikan tinggi di Portugal.
    2. Karakteristik dataset belum tentu mewakili kondisi
       perguruan tinggi di Indonesia.
    3. Hasil prediksi merupakan estimasi berdasarkan pola data,
       bukan kepastian atau hubungan sebab-akibat.
    4. Model masih memiliki keterbatasan dalam mengenali
       kelas Enrolled.
    5. Validasi eksternal diperlukan sebelum model digunakan
       dalam pengambilan keputusan nyata.
    """)

    st.info(
        "Aplikasi ini dikembangkan untuk tujuan pembelajaran, "
        "eksplorasi data, dan portofolio Data Science."
    )

    st.caption(
        "Prediksi Keberhasilan Studi Mahasiswa | Proyek Data Science"
    )