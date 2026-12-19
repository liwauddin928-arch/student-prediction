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



def style_plotly_figure(fig, height=380):
    """Terapkan tema grafik dengan kontras teks yang jelas dan konsisten."""
    axis_style = {
        "color": "#334155",
        "tickfont": {"family": "DM Sans, Arial, sans-serif", "size": 12, "color": "#334155"},
        "title_font": {"family": "DM Sans, Arial, sans-serif", "size": 13, "color": "#142C3C"},
        "gridcolor": "#E7ECEF",
        "zerolinecolor": "#CBD5E1",
        "linecolor": "#CBD5E1",
        "automargin": True
    }
    fig.update_layout(
        template="plotly_white",
        font={"family": "DM Sans, Arial, sans-serif", "size": 13, "color": "#172E3B"},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin={"l": 58, "r": 28, "t": 34, "b": 58},
        legend={
            "font": {"family": "DM Sans, Arial, sans-serif", "size": 12, "color": "#334155"},
            "bgcolor": "rgba(255,255,255,0.92)"
        },
        hoverlabel={
            "bgcolor": "#142C3C",
            "bordercolor": "#142C3C",
            "font": {"family": "DM Sans, Arial, sans-serif", "size": 12, "color": "#FFFFFF"}
        },
        xaxis=axis_style,
        yaxis=axis_style
    )
    return fig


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
    --brand: #347D72;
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


/* KONTRAS DAN KETERBACAAN GRAFIK */
[data-testid="stPlotlyChart"] {
    background: #FFFFFF !important;
    border: 1px solid #E1E7E5 !important;
    border-radius: 12px !important;
    padding: 8px 10px 4px 10px !important;
}

/* PANEL FORM YANG DAPAT DIBUKA-TUTUP */
[data-testid="stExpander"] details {
    background: #FFFFFF !important;
    border: 1px solid #D8E1E8 !important;
    border-radius: 12px !important;
    margin-bottom: 10px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {
    color: #142C3C !important;
    font-weight: 700 !important;
}

[data-testid="stExpander"] summary:hover {
    color: #28695F !important;
}

/* KETERANGAN DAN TEKS UTAMA */
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {
    color: #334155 !important;
}

/* TOMBOL SEKUNDER */
.stButton > button {
    color: #142C3C !important;
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    min-height: 42px !important;
}

.stButton > button:hover {
    color: #1F5F56 !important;
    border-color: #368477 !important;
    background: #F5FAF8 !important;
}

/* JARAK ANTARWIDGET */
[data-testid="stForm"] [data-testid="stVerticalBlock"] {
    gap: 0.8rem;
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
    """Input hitungan sebagai bilangan bulat dalam rentang data yang tersedia."""
    values = pd.to_numeric(data[column], errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"Tidak ditemukan nilai untuk {column}.")

    minimum = int(np.floor(values.min()))
    maximum = int(np.ceil(values.max()))

    return st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=None,
        step=1,
        placeholder="Masukkan jumlah",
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


def clear_assessment_result():
    """Hapus hasil lama ketika pengguna mengganti mode penggunaan."""
    st.session_state["assessment_result"] = None


MANUAL_STEP_FIELDS = [
    ["Marital_status", "Gender", "Age_at_enrollment", "Nacionality"],
    ["Application_mode", "Application_order", "Course", "Daytime_evening_attendance",
     "Previous_qualification", "Previous_qualification_grade", "Admission_grade"],
    ["Mothers_qualification", "Mothers_occupation", "Fathers_qualification", "Fathers_occupation"],
    ["Displaced", "Educational_special_needs", "International"],
    ["Curricular_units_1st_sem_credited", "Curricular_units_1st_sem_enrolled",
     "Curricular_units_1st_sem_evaluations", "Curricular_units_1st_sem_approved",
     "Curricular_units_1st_sem_grade", "Curricular_units_1st_sem_without_evaluations"],
    ["Debtor", "Scholarship_holder", "Tuition_fees_up_to_date"],
    ["Unemployment_rate", "Inflation_rate", "GDP"]
]


def widget_key_for_feature(column):
    if column in CATEGORY_COLUMNS:
        return f"category_{column}"
    if column in BINARY_COLUMNS:
        return f"binary_{column}"
    if column in COUNT_COLUMNS:
        return f"count_{column}"
    return f"numeric_{column}"


def restore_manual_step_inputs(step):
    """Pulihkan input langkah yang pernah diisi setelah widget langkah lain disembunyikan.

    Streamlit dapat membersihkan state widget ketika widget tidak dirender pada suatu rerun.
    Salinan nilai pada manual_values menjadi sumber pemulihan saat pengguna menekan Kembali.
    Nilai yang sudah dikirim pada form aktif tidak ditimpa karena hanya key yang hilang yang
    dipulihkan.
    """
    saved_values = st.session_state.get("manual_values", {})
    for column in MANUAL_STEP_FIELDS[step]:
        widget_key = widget_key_for_feature(column)
        if column in saved_values and widget_key not in st.session_state:
            st.session_state[widget_key] = saved_values[column]

    if step == 6:
        macro_columns = ["Unemployment_rate", "Inflation_rate", "GDP"]
        if all(column in saved_values for column in macro_columns):
            macro_data = (
                data[macro_columns]
                .drop_duplicates()
                .sort_values(macro_columns)
                .reset_index(drop=True)
            )
            options = [tuple(float(value) for value in row) for row in macro_data.to_numpy()]
            saved_macro = tuple(float(saved_values[column]) for column in macro_columns)
            if saved_macro in options and "macro_combination" not in st.session_state:
                st.session_state["macro_combination"] = options.index(saved_macro)


def clear_manual_inputs():
    """Reset seluruh widget input manual dan progres wizard."""
    for column in FEATURE_COLUMNS:
        widget_key = widget_key_for_feature(column)
        st.session_state[widget_key] = None

    st.session_state["macro_combination"] = None
    st.session_state["manual_values"] = {}
    st.session_state["manual_step"] = 0
    st.session_state["assessment_result"] = None


def load_selected_profile_for_manual_edit():
    """Pindahkan profil contoh terpilih ke mode input manual untuk diedit."""
    examples = (
        data[FEATURE_COLUMNS]
        .sample(n=min(3, len(data)), random_state=42)
        .reset_index(drop=True)
    )
    selected_index = int(st.session_state.get("example_profile_selector", 0))
    selected_index = max(0, min(selected_index, len(examples) - 1))
    selected_profile = examples.iloc[selected_index]
    apply_example_profile(selected_profile)
    # Simpan semua 30 nilai di state aplikasi agar nilai pada langkah yang
    # belum tampil tidak hilang saat Streamlit membersihkan state widget tersembunyi.
    st.session_state["manual_values"] = {
        column: selected_profile[column].item()
        if hasattr(selected_profile[column], "item")
        else selected_profile[column]
        for column in FEATURE_COLUMNS
    }
    st.session_state["manual_step"] = 0
    st.session_state["assessment_result"] = None
    st.session_state["assessment_mode"] = "Input data sendiri"


def validate_input_values(input_values):
    """Validasi kelengkapan dan konsistensi fitur sebelum prediksi."""
    missing = [column for column in FEATURE_COLUMNS if input_values.get(column) is None]
    if missing:
        return [f"Informasi belum diisi: {', '.join(missing)}"]

    errors = []
    enrolled = int(input_values["Curricular_units_1st_sem_enrolled"])
    approved = int(input_values["Curricular_units_1st_sem_approved"])
    evaluations = int(input_values["Curricular_units_1st_sem_evaluations"])
    without_evaluation = int(input_values["Curricular_units_1st_sem_without_evaluations"])

    if approved > enrolled:
        errors.append("Jumlah mata kuliah yang lulus tidak boleh melebihi jumlah mata kuliah yang diambil.")
    if approved > evaluations:
        errors.append("Jumlah mata kuliah yang lulus tidak boleh melebihi jumlah evaluasi yang tercatat.")
    if without_evaluation > enrolled:
        errors.append("Jumlah mata kuliah tanpa evaluasi tidak boleh melebihi jumlah mata kuliah yang diambil.")

    return errors


def make_prediction(input_values):
    """Validasi, susun 30 fitur, dan jalankan pipeline model final."""
    errors = validate_input_values(input_values)
    if errors:
        raise ValueError("\n".join(errors))

    input_df = pd.DataFrame(
        [[input_values[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    for column in CATEGORY_COLUMNS + BINARY_COLUMNS + COUNT_COLUMNS + ["Age_at_enrollment"]:
        input_df[column] = pd.to_numeric(input_df[column], errors="raise").astype(int)

    decimal_columns = [
        "Previous_qualification_grade",
        "Admission_grade",
        "Curricular_units_1st_sem_grade",
        "Unemployment_rate",
        "Inflation_rate",
        "GDP"
    ]
    for column in decimal_columns:
        input_df[column] = pd.to_numeric(input_df[column], errors="raise").astype(float)

    if list(input_df.columns) != FEATURE_COLUMNS:
        raise ValueError("Urutan fitur input tidak sesuai dengan model.")

    prediction = model.predict(input_df)[0]
    probabilities = np.asarray(model.predict_proba(input_df)[0], dtype=float)
    model_classes = list(model.classes_)

    if prediction not in model_classes:
        raise ValueError("Kelas hasil prediksi tidak ditemukan dalam kelas model.")
    if len(probabilities) != len(model_classes):
        raise ValueError("Jumlah probabilitas tidak sesuai dengan jumlah kelas model.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilitas model mengandung nilai yang tidak valid.")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilitas berada di luar rentang 0–1.")
    if not np.isclose(probabilities.sum(), 1.0, atol=1e-5):
        raise ValueError("Total probabilitas tidak mendekati 1.")

    return {
        "prediction": str(prediction),
        "probabilities": {str(label): float(value) for label, value in zip(model_classes, probabilities)},
        "input_values": {column: input_df.iloc[0][column].item() if hasattr(input_df.iloc[0][column], "item") else input_df.iloc[0][column] for column in FEATURE_COLUMNS}
    }


def render_prediction_result(result, source_label):
    """Tampilkan hasil prediksi yang sama untuk mode cepat dan mode manual."""
    prediction = result["prediction"]
    probability_map = result["probabilities"]
    prediction_probability = probability_map[prediction]

    st.divider()
    st.markdown('<div class="eyebrow">HASIL PREDIKSI</div>', unsafe_allow_html=True)
    st.subheader("Estimasi Status Mahasiswa")
    st.caption(f"Sumber input: {source_label}")

    with st.container(border=True):
        result_col, probability_col = st.columns([1, 1])
        with result_col:
            st.caption("STATUS HASIL PREDIKSI")
            st.title(prediction)
        with probability_col:
            st.metric("Probabilitas kelas prediksi", f"{prediction_probability:.2%}")

    probability_df = pd.DataFrame({
        "Status": list(probability_map.keys()),
        "Probabilitas": list(probability_map.values())
    }).sort_values("Probabilitas", ascending=False)

    st.subheader("Probabilitas Setiap Kelas")
    probability_chart = px.bar(
        probability_df,
        x="Status",
        y="Probabilitas",
        color="Status",
        text="Probabilitas",
        color_discrete_map=CLASS_COLORS,
        category_orders={"Status": TARGET_CLASSES}
    )
    probability_chart.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside",
        textfont={"family": "DM Sans, Arial, sans-serif", "size": 13, "color": "#142C3C"},
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Probabilitas: %{y:.2%}<extra></extra>"
    )
    probability_chart.update_layout(
        showlegend=False,
        xaxis_title="Status",
        yaxis_title="Probabilitas",
        yaxis_tickformat=".0%",
        yaxis_range=[0, min(1.15, max(0.1, float(probability_df["Probabilitas"].max()) * 1.2))]
    )
    style_plotly_figure(probability_chart, height=340)
    st.plotly_chart(
        probability_chart,
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "responsive": True}
    )

    st.info(
        f"Model memilih kelas **{prediction}** dengan probabilitas "
        f"**{prediction_probability:.2%}** berdasarkan 30 fitur yang diberikan."
    )
    st.warning(
        "Hasil ini merupakan estimasi model, bukan kepastian status akhir mahasiswa. "
        "Probabilitas yang ditampilkan tidak otomatis terkalibrasi dan tidak boleh "
        "menjadi satu-satunya dasar keputusan akademik."
    )

    with st.expander("Lihat rincian 30 fitur yang digunakan"):
        detail = pd.DataFrame({
            "Fitur": FEATURE_COLUMNS,
            "Nilai masukan": [result["input_values"][column] for column in FEATURE_COLUMNS]
        })
        st.dataframe(detail, hide_index=True, width="stretch")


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
        "Aplikasi ini membantu pengguna mencoba prediksi melalui profil contoh "
        "atau memasukkan data mahasiswa secara bertahap berdasarkan "
        "informasi pendaftaran dan akademik semester pertama."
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
            textfont={"family": "DM Sans, Arial, sans-serif", "size": 12, "color": "#142C3C"},
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Jumlah: %{y:,}<br>"
                "Persentase: %{customdata[0]:.2f}%"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Status",
            yaxis_title="Jumlah mahasiswa"
        )
        style_plotly_figure(fig, height=360)

        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config={"displayModeBar": False, "responsive": True}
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

    st.markdown('<div class="eyebrow">PENILAIAN INDIVIDU</div>', unsafe_allow_html=True)
    st.title("Penilaian Mahasiswa")
    st.write(
        "Pilih cara yang paling sesuai: coba prediksi menggunakan profil contoh, "
        "atau masukkan data secara bertahap."
    )
    st.caption(
        "Model menggunakan 30 fitur yang tersedia hingga akhir semester pertama. "
        "Hasilnya merupakan estimasi, bukan keputusan akademik."
    )

    if "assessment_mode" not in st.session_state:
        st.session_state["assessment_mode"] = "Coba prediksi cepat"
    if "manual_step" not in st.session_state:
        st.session_state["manual_step"] = 0
    if "manual_values" not in st.session_state:
        st.session_state["manual_values"] = {}
    if "assessment_result" not in st.session_state:
        st.session_state["assessment_result"] = None

    st.markdown("### Bagaimana Anda ingin memulai?")
    assessment_mode = st.radio(
        "Pilih mode penggunaan",
        options=["Coba prediksi cepat", "Input data sendiri"],
        horizontal=True,
        key="assessment_mode",
        on_change=clear_assessment_result,
        label_visibility="collapsed"
    )

    example_profiles = (
        data[FEATURE_COLUMNS]
        .sample(n=min(3, len(data)), random_state=42)
        .reset_index(drop=True)
    )

    if assessment_mode == "Coba prediksi cepat":
        st.markdown("#### Coba Prediksi Cepat")
        st.write(
            "Pilih satu profil demonstrasi dari dataset publik. Anda dapat langsung "
            "menjalankan prediksi atau membuka detailnya untuk disunting."
        )
        st.info(
            "Profil ini berasal dari dataset publik yang digunakan dalam proyek, "
            "bukan data aktual mahasiswa Jaya Jaya Institut. Status aktual profil "
            "tidak ditampilkan dan profil contoh bukan rekomendasi keputusan akademik."
        )

        selected_example = st.selectbox(
            "Profil demonstrasi",
            options=list(range(len(example_profiles))),
            index=0,
            format_func=lambda index: f"Profil contoh {index + 1}",
            key="example_profile_selector",
            help="Pilih salah satu baris fitur dari dataset publik untuk mencoba alur prediksi."
        )
        selected_profile = example_profiles.iloc[int(selected_example)]

        course_code = int(selected_profile["Course"])
        course_name = mappings["Course"].get(course_code, f"Kode {course_code}")
        gender_name = BINARY_LABELS["Gender"].get(int(selected_profile["Gender"]), "Tidak diketahui")
        tuition_name = BINARY_LABELS["Tuition_fees_up_to_date"].get(int(selected_profile["Tuition_fees_up_to_date"]), "Tidak diketahui")
        scholarship_name = BINARY_LABELS["Scholarship_holder"].get(int(selected_profile["Scholarship_holder"]), "Tidak diketahui")

        with st.container(border=True):
            st.markdown("**Ringkasan profil terpilih**")
            summary_cols = st.columns(3)
            summary_cols[0].metric("Usia saat mendaftar", f"{int(selected_profile['Age_at_enrollment'])} tahun")
            summary_cols[1].metric("Mata kuliah diambil", int(selected_profile["Curricular_units_1st_sem_enrolled"]))
            summary_cols[2].metric("Mata kuliah disetujui", int(selected_profile["Curricular_units_1st_sem_approved"]))
            st.write(
                f"**Program studi:** {course_name}  ·  **Jenis kelamin:** {gender_name}  "
                f"·  **Pembayaran tepat waktu:** {tuition_name}  "
                f"·  **Penerima beasiswa:** {scholarship_name}"
            )
            st.caption(
                "Ringkasan hanya menampilkan sebagian karakteristik. Seluruh 30 fitur "
                "tetap digunakan ketika model melakukan prediksi."
            )

        with st.expander("Lihat seluruh 30 fitur profil contoh"):
            profile_detail = pd.DataFrame({
                "Fitur": FEATURE_COLUMNS,
                "Nilai": [selected_profile[column] for column in FEATURE_COLUMNS]
            })
            st.dataframe(profile_detail, hide_index=True, width="stretch")

        action_predict, action_edit = st.columns([1.4, 1])
        with action_predict:
            predict_example_clicked = st.button(
                "Prediksi dengan Profil Ini",
                type="primary",
                width="stretch",
                key="predict_selected_example"
            )
        with action_edit:
            st.button(
                "Edit Profil Ini",
                width="stretch",
                key="edit_selected_example",
                on_click=load_selected_profile_for_manual_edit
            )

        if predict_example_clicked:
            try:
                st.session_state["assessment_result"] = {
                    "mode": "Coba prediksi cepat",
                    "source": f"Profil contoh {int(selected_example) + 1}",
                    **make_prediction(selected_profile.to_dict())
                }
            except Exception as error:
                st.error(f"Prediksi tidak dapat diproses: {error}")

        result = st.session_state.get("assessment_result")
        if result and result.get("mode") == "Coba prediksi cepat":
            render_prediction_result(result, result.get("source", "Profil contoh"))

    else:
        st.markdown("#### Input Data Sendiri")
        st.write(
            "Isi satu kelompok informasi pada setiap langkah. Data yang sudah diisi "
            "akan dipertahankan saat Anda berpindah langkah."
        )
        st.caption(
            "Siapkan data pendaftaran dan catatan akademik semester pertama. "
            "Jika suatu informasi tidak tersedia, periksa catatan institusi terlebih dahulu; "
            "jangan mengisi nilai perkiraan."
        )

        st.button(
            "Mulai ulang formulir",
            key="reset_manual_form",
            on_click=clear_manual_inputs,
            help="Menghapus seluruh nilai input manual dan memulai dari langkah pertama."
        )

        step_titles = [
            "Informasi pribadi",
            "Informasi pendaftaran",
            "Latar belakang keluarga",
            "Kondisi mahasiswa",
            "Kinerja akademik semester pertama",
            "Kondisi keuangan",
            "Indikator ekonomi makro"
        ]
        step_counts = [len(fields) for fields in MANUAL_STEP_FIELDS]
        manual_step = int(st.session_state.get("manual_step", 0))
        manual_step = max(0, min(manual_step, 7))
        st.session_state["manual_step"] = manual_step

        if manual_step < 7:
            restore_manual_step_inputs(manual_step)
            progress = (manual_step + 1) / 8
            st.progress(progress, text=f"Langkah {manual_step + 1} dari 7 · {step_titles[manual_step]}")
            st.markdown(f"### {manual_step + 1:02d} — {step_titles[manual_step]}")
            st.caption(f"{step_counts[manual_step]} informasi pada bagian ini. Lengkapi berdasarkan data yang tersedia.")

            step_values = {}
            with st.form(f"manual_step_form_{manual_step}"):

                if manual_step == 0:
                    c1, c2 = st.columns(2)
                    with c1:
                        step_values["Marital_status"] = category_input("Marital_status", "Status perkawinan")
                        step_values["Gender"] = binary_input("Gender", "Jenis kelamin")
                    with c2:
                        step_values["Age_at_enrollment"] = numeric_input("Age_at_enrollment", "Usia saat mendaftar", step=1)
                        step_values["Nacionality"] = category_input("Nacionality", "Kewarganegaraan")

                elif manual_step == 1:
                    c1, c2 = st.columns(2)
                    with c1:
                        step_values["Application_mode"] = category_input("Application_mode", "Jalur pendaftaran")
                        step_values["Application_order"] = count_input("Application_order", "Urutan pilihan program studi")
                        step_values["Course"] = category_input("Course", "Program studi")
                        step_values["Daytime_evening_attendance"] = binary_input("Daytime_evening_attendance", "Waktu perkuliahan")
                    with c2:
                        step_values["Previous_qualification"] = category_input("Previous_qualification", "Pendidikan sebelumnya")
                        step_values["Previous_qualification_grade"] = numeric_input("Previous_qualification_grade", "Nilai pendidikan sebelumnya", step=0.1, min_override=0, max_override=200)
                        step_values["Admission_grade"] = numeric_input("Admission_grade", "Nilai penerimaan", step=0.1, min_override=0, max_override=200)

                elif manual_step == 2:
                    c1, c2 = st.columns(2)
                    with c1:
                        step_values["Mothers_qualification"] = category_input("Mothers_qualification", "Pendidikan ibu")
                        step_values["Mothers_occupation"] = category_input("Mothers_occupation", "Pekerjaan ibu")
                    with c2:
                        step_values["Fathers_qualification"] = category_input("Fathers_qualification", "Pendidikan ayah")
                        step_values["Fathers_occupation"] = category_input("Fathers_occupation", "Pekerjaan ayah")

                elif manual_step == 3:
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        step_values["Displaced"] = binary_input("Displaced", "Status displaced")
                    with c2:
                        step_values["Educational_special_needs"] = binary_input("Educational_special_needs", "Kebutuhan pendidikan khusus")
                    with c3:
                        step_values["International"] = binary_input("International", "Mahasiswa internasional")
                    st.caption(
                        "Status displaced mengikuti definisi asli dataset dan tidak otomatis berarti mahasiswa pindahan."
                    )

                elif manual_step == 4:
                    c1, c2 = st.columns(2)
                    with c1:
                        step_values["Curricular_units_1st_sem_credited"] = count_input("Curricular_units_1st_sem_credited", "Jumlah mata kuliah yang diakui")
                        step_values["Curricular_units_1st_sem_enrolled"] = count_input("Curricular_units_1st_sem_enrolled", "Jumlah mata kuliah yang diambil")
                        step_values["Curricular_units_1st_sem_evaluations"] = count_input("Curricular_units_1st_sem_evaluations", "Jumlah evaluasi")
                    with c2:
                        step_values["Curricular_units_1st_sem_approved"] = count_input("Curricular_units_1st_sem_approved", "Jumlah mata kuliah yang lulus")
                        step_values["Curricular_units_1st_sem_grade"] = numeric_input("Curricular_units_1st_sem_grade", "Nilai semester pertama", step=0.01, min_override=0, max_override=20)
                        step_values["Curricular_units_1st_sem_without_evaluations"] = count_input("Curricular_units_1st_sem_without_evaluations", "Jumlah mata kuliah tanpa evaluasi")

                elif manual_step == 5:
                    c1, c2 = st.columns(2)
                    with c1:
                        step_values["Debtor"] = binary_input("Debtor", "Memiliki tunggakan")
                        step_values["Scholarship_holder"] = binary_input("Scholarship_holder", "Penerima beasiswa")
                    with c2:
                        step_values["Tuition_fees_up_to_date"] = binary_input("Tuition_fees_up_to_date", "Pembayaran biaya pendidikan tepat waktu")
                    st.caption("Pilih kondisi sesuai catatan administrasi mahasiswa.")

                elif manual_step == 6:
                    st.write(
                        "Pilih satu kombinasi indikator ekonomi yang benar-benar tersedia "
                        "bersama pada dataset. Jangan menggabungkan nilai secara terpisah."
                    )
                    selected_macro = macro_input()
                    if selected_macro is not None:
                        step_values["Unemployment_rate"] = selected_macro[0]
                        step_values["Inflation_rate"] = selected_macro[1]
                        step_values["GDP"] = selected_macro[2]
                    else:
                        step_values["Unemployment_rate"] = None
                        step_values["Inflation_rate"] = None
                        step_values["GDP"] = None

                nav_back, nav_next = st.columns([1, 2])
                with nav_back:
                    back_clicked = st.form_submit_button(
                        "← Kembali",
                        disabled=(manual_step == 0),
                        width="stretch"
                    )
                with nav_next:
                    next_clicked = st.form_submit_button(
                        "Selanjutnya →" if manual_step < 6 else "Tinjau data →",
                        type="primary",
                        width="stretch"
                    )

            if back_clicked:
                st.session_state["manual_values"].update(step_values)
                st.session_state["manual_step"] = max(0, manual_step - 1)
                st.rerun()

            if next_clicked:
                missing_step_fields = [key for key, value in step_values.items() if value is None]
                if missing_step_fields:
                    st.error(
                        f"Masih ada {len(missing_step_fields)} informasi yang belum diisi pada bagian ini. "
                        "Lengkapi sebelum melanjutkan."
                    )
                else:
                    merged_values = dict(st.session_state["manual_values"])
                    merged_values.update(step_values)
                    if manual_step == 4:
                        academic_errors = validate_input_values({
                            **{key: 0 for key in FEATURE_COLUMNS if key not in merged_values},
                            **merged_values
                        })
                        # Hanya validasi relasi akademik untuk langkah akademik; fitur lain belum diisi.
                        if len(academic_errors) > 0:
                            non_academic_missing = [msg for msg in academic_errors if not msg.startswith("Informasi belum diisi:")]
                            if non_academic_missing:
                                st.error(" ".join(non_academic_missing))
                                st.stop()
                    st.session_state["manual_values"].update(step_values)
                    st.session_state["manual_step"] = manual_step + 1
                    st.rerun()

        else:
            st.progress(1.0, text="Pemeriksaan akhir sebelum prediksi")
            st.markdown("### Tinjau data sebelum prediksi")
            manual_values = st.session_state.get("manual_values", {})
            missing_all = [column for column in FEATURE_COLUMNS if manual_values.get(column) is None]

            if missing_all:
                st.error(
                    f"Masih ada {len(missing_all)} fitur yang belum lengkap. "
                    "Kembali ke langkah yang sesuai untuk melengkapinya."
                )
            else:
                review_df = pd.DataFrame({
                    "Fitur": FEATURE_COLUMNS,
                    "Nilai": [manual_values[column] for column in FEATURE_COLUMNS]
                })
                st.dataframe(review_df, hide_index=True, width="stretch", height=420)
                review_back, review_predict = st.columns([1, 2])
                with review_back:
                    if st.button("← Kembali ke indikator ekonomi", width="stretch"):
                        st.session_state["manual_step"] = 6
                        st.rerun()
                with review_predict:
                    if st.button("Konfirmasi & jalankan prediksi", type="primary", width="stretch"):
                        try:
                            st.session_state["assessment_result"] = {
                                "mode": "Input data sendiri",
                                "source": "Input manual",
                                **make_prediction(manual_values)
                            }
                            st.session_state["manual_step"] = 0
                        except Exception as error:
                            st.error(f"Data belum dapat diprediksi: {error}")

        result = st.session_state.get("assessment_result")
        if result and result.get("mode") == "Input data sendiri":
            render_prediction_result(result, result.get("source", "Input manual"))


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
            zmin=0,
            zmax=int(matrix.max()),
            colorscale=[
                [0, "#F1F5F4"],
                [0.45, "#A9C9C2"],
                [1, "#28695F"]
            ],
            colorbar={
                "title": {"text": "Jumlah", "font": {"color": "#142C3C"}},
                "tickfont": {"color": "#334155"}
            },
            hovertemplate=(
                "Aktual: %{y}<br>"
                "Prediksi: %{x}<br>"
                "Jumlah: %{z}"
                "<extra></extra>"
            )
        )
    )

    # Anotasi dibuat terpisah agar warna angka selalu kontras terhadap sel.
    contrast_threshold = matrix.max() * 0.45
    for row_index, actual_class in enumerate(TARGET_CLASSES):
        for column_index, predicted_class in enumerate(TARGET_CLASSES):
            value = int(matrix[row_index, column_index])
            label_color = "#FFFFFF" if value >= contrast_threshold else "#142C3C"
            fig.add_annotation(
                x=predicted_class,
                y=actual_class,
                text=f"<b>{value}</b>",
                showarrow=False,
                font={
                    "family": "DM Sans, Arial, sans-serif",
                    "size": 15,
                    "color": label_color
                }
            )

    fig.update_layout(
        xaxis_title="Hasil Prediksi",
        yaxis_title="Status Aktual"
    )
    style_plotly_figure(fig, height=420)

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "responsive": True}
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
