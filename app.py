import base64
import math
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

from preprocessing import preprocessing_teks

# Butuh Streamlit >= 1.39  ->  pip install -U streamlit
# Jalankan: streamlit run app_lengkap.py


st.set_page_config(
    page_title="Review Analyzer",
    page_icon=str(Path(__file__).resolve().parent / "assets" / "logo.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
MODEL_DIR = BASE_DIR / "models"

# Warna diambil dari desain
MERAH = "#ef3b3b"
KUNING = "#f2c94c"
HIJAU = "#219653"
BIRU = "#2f80ed"
HIJAU_BTN = "#45b72a"
WARNA = {"positif": BIRU, "negatif": KUNING, "netral": HIJAU}
SENTIMEN = ["positif", "negatif", "netral"]

for _k in ("hasil_manual", "hasil_csv", "pesan", "scroll_ke_analisis"):
    if _k not in st.session_state:
        st.session_state[_k] = None
if "ver_upload" not in st.session_state:
    st.session_state.ver_upload = 0

# =========================================================
# CSS BAGIAN ATAS (Header, Hero, Distribusi)
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { display: none; }
html { scroll-behavior: smooth; }

.stApp, .stApp p, .stApp button, .stApp div[data-testid="stMarkdownContainer"] {
    font-family: 'Poppins', sans-serif !important;
}
.stApp { background: #fdfcfa; color: #414141; }

/* lebar konten 1266px (89px -> 1354px pada layar 1440px) */
.block-container {
    max-width: 1266px !important;
    padding: 0 0 120px 0 !important;
}

/* semua jarak diatur manual */
.stApp [data-testid="stVerticalBlock"],
.stApp [data-testid="stHorizontalBlock"] { gap: 0 !important; }
.stApp [data-testid="stMarkdownContainer"] p { margin: 0; }

/* hilangkan margin negatif bawaan Streamlit pada teks yang diberi class fx */
[data-testid="stElementContainer"]:has(.fx),
[data-testid="stMarkdown"]:has(.fx),
[data-testid="stMarkdownContainer"]:has(.fx) { margin-bottom: 0 !important; }

.hijau { color: #45b72a; }

/* ---------- HEADER ---------- */
.hdr {
    position: relative;
    width: 100vw;
    margin-left: calc(50% - 50vw);
    height: 72px;
    background: #ffffff;
    box-shadow: 0 2px 4px rgba(0,0,0,0.28);
    margin-bottom: 77px;
}
.hdr-logos {
    position: absolute;
    left: calc(50vw - 603px);
    top: 0;
    height: 72px;
    display: flex;
    align-items: center;
    gap: 27px;
}
.hdr-logos img { height: 48px; display: block; }
.hdr-logos img.logo-kedua { height: 43px; }
.hdr-logos .logo-fallback {
    width: 48px; height: 48px; background: #e6e6e6; color: #999; font-size: 10px;
    display: flex; align-items: center; justify-content: center;
}
.hdr-title {
    font-size: 24px; font-weight: 600; color: #414141;
    white-space: nowrap; margin-left: 7px;
}
.hdr-cta {
    position: absolute;
    right: calc(50vw - 581px);
    top: 20px;
    height: 32px;
    padding: 0 13px;
    box-sizing: border-box;
    display: flex; align-items: center; gap: 7px;
    background: #45b72a;
    color: #ffffff !important;
    border-radius: 8px;
    font-size: 13px; font-weight: 500;
    text-decoration: none !important;
}
.hdr-cta:hover { background: #3ca323; }

/* ---------- BARIS ATAS ---------- */
.st-key-top_row { padding: 0 78px 0 28px; }

/* ---------- KARTU HERO ---------- */
.st-key-hero_card {
    box-sizing: border-box;
    border: 1px solid #7a7a7a;
    border-radius: 28px;
    background: #ffffff;
    padding: 42px 27px 56px 43px;
    min-height: 497px;
}
.hero-dots { display: flex; gap: 20px; margin-bottom: 22px; }
.hero-dots span { width: 27px; height: 27px; border-radius: 50%; display: block; }
.hero-title {
    font-size: 40px; font-weight: 600; line-height: 60px; color: #414141;
}
.hero-desc {
    font-size: 12px; line-height: 18px; color: #2b2b2b; margin-top: 25px;
}
.st-key-hero_button button {
    width: 144px; height: 31px; min-height: 0 !important;
    padding: 0 !important; border: none !important; border-radius: 6px !important;
    background: #45b72a !important; color: #ffffff !important;
    font-size: 13px !important; font-weight: 400 !important;
}
.st-key-hero_button button p { font-size: 13px !important; color: #ffffff !important; }
.st-key-hero_button button:hover { background: #3ca323 !important; }
.st-key-hero_button { margin-left: 7px; }

.stats { display: flex; gap: 44px; margin-top: 43px; }
.stat { text-align: center; }
.stat-num { font-size: 32px; font-weight: 600; line-height: 42px; color: #45b72a; }
.stat-lbl { font-size: 12px; line-height: 18px; color: #2b2b2b; margin-top: 4px; }

.st-key-hero_img { margin-top: 11px; }
.st-key-hero_card [data-testid="stImage"] { width: 330px; }
.st-key-hero_card [data-testid="stImage"] img {
    width: 330px !important; height: 387px; object-fit: cover;
    border-radius: 27px; display: block;
}
.hero-img-fallback {
    width: 330px; height: 387px; border-radius: 27px; background: #dfeaf2;
    display: flex; align-items: center; justify-content: center;
    color: #888; font-size: 12px; text-align: center;
}

/* ---------- DISTRIBUSI ---------- */
.st-key-chart_col { margin-top: -21px; }
.dist-label {
    font-size: 12px; font-weight: 600; line-height: 18px;
    color: #3f3f3f; margin: 9px 0 3px 5px;
}
.pill {
    position: relative; box-sizing: border-box; height: 19px;
    border: 1px solid #666; border-radius: 20px; background: #fff;
    overflow: hidden;
}
.pill-fill { height: 100%; border-radius: 20px; }
.pill-text {
    position: absolute; right: 12px; top: 0; line-height: 17px;
    font-size: 11px; font-weight: 600; color: #222;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# CSS BAGIAN BAWAH (Analisis Ulasan, Hasil)
# =========================================================

st.markdown("""
<style>
.stApp textarea, .stApp label, .stApp div[data-baseweb="select"] {
    font-family: 'Poppins', sans-serif !important;
}

/* ---------- JUDUL SECTION ---------- */
.sec-head { text-align: center; margin-top: 54px; }
.sec-pill {
    display: inline-flex; align-items: center; justify-content: center;
    height: 32px; padding: 0 24px; box-sizing: border-box;
    background: #d5f5cd; color: #2f7d1f;
    border-radius: 8px; font-size: 13px; font-weight: 500;
}
.sec-title {
    font-size: 40px; font-weight: 600; line-height: 60px;
    color: #414141; margin-top: 9px;
}
.sec-desc { font-size: 12px; line-height: 18px; color: #2b2b2b; margin: 5px 0 13px; }

.small-label { font-size: 13px; color: #333; line-height: 18px; }

/* ---------- KARTU INPUT ---------- */
.st-key-input_card {
    box-sizing: border-box; background: #fff; border-radius: 28px;
    box-shadow: 0 3px 6px rgba(0,0,0,0.25);
    padding: 20px 23px 58px 71px; min-height: 382px;
}

/* ---------- KOTAK ULASAN ---------- */
.st-key-input_box {
    position: relative; box-sizing: border-box; height: 161px;
    background: #fff; border: 1px solid #444; border-radius: 4px;
}
.st-key-input_box [data-baseweb="textarea"],
.st-key-input_box [data-baseweb="base-input"] {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
.st-key-input_box textarea {
    background: transparent !important; color: #333 !important; font-size: 13px;
    height: 159px !important; min-height: 159px; padding: 14px 12px; resize: none;
}
.st-key-input_box textarea::placeholder { color: #aaa !important; opacity: 1; }

/* ---------- TOMBOL UPLOAD CSV (di tengah kotak) ---------- */
[class*="st-key-file_csv"] {
    position: absolute !important; left: calc(50% + 20px); top: 43px;
    transform: translateX(-50%); width: 181px; z-index: 5;
}
[class*="st-key-file_csv"] label { display: none; }
[class*="st-key-file_csv"] [data-testid="stFileUploaderDropzone"] {
    position: relative; background: #f6f6f6; border: none; border-radius: 14px;
    height: 78px; padding: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 8px;
}
[class*="st-key-file_csv"] [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[class*="st-key-file_csv"] [data-testid="stFileUploaderDropzone"] button {
    position: absolute; inset: 0; width: 100%; height: 100%;
    opacity: 0; z-index: 2; cursor: pointer;
}
[class*="st-key-file_csv"] [data-testid="stFileUploaderDropzone"]::before {
    content: ""; width: 24px; height: 20px;
    background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='24' height='20' viewBox='0 0 24 20' fill='none' stroke='%23777' stroke-width='2'><path d='M12 14V3M7 8l5-5 5 5M3 12v6h18v-6'/></svg>") no-repeat center;
}
[class*="st-key-file_csv"] [data-testid="stFileUploaderDropzone"]::after {
    content: "upload file csv"; font-size: 11px; color: #aaa;
}
[class*="st-key-file_csv"] [data-testid="stFileUploaderFile"] {
    font-size: 11px; background: #fff; border-radius: 8px; margin-top: 6px;
}

/* ---------- TOMBOL ANALISIS ---------- */
.st-key-analisis_button button {
    background: #ef3b3b !important; color: #fff !important; border: none !important;
    border-radius: 4px !important; width: 103px; height: 31px;
    min-height: 0 !important; padding: 0 !important;
}
.st-key-analisis_button button p { font-size: 11px !important; color: #fff !important; }
.st-key-analisis_button button:hover { background: #d62f2f !important; }

/* ---------- TOMBOL RESET (hijau) ---------- */
.st-key-reset_button button {
    background: #45b72a !important; color: #fff !important; border: none !important;
    border-radius: 4px !important; width: 47px; height: 31px;
    min-height: 0 !important; padding: 0 !important;
}
.st-key-reset_button button p { font-size: 11px !important; color: #fff !important; }
.st-key-reset_button button:hover { background: #3ca323 !important; }

/* ---------- KARTU HASIL ---------- */
.st-key-result_card {
    box-sizing: border-box; background: #fff; border-radius: 28px;
    box-shadow: 0 3px 6px rgba(0,0,0,0.25);
    padding: 22px 60px 40px 60px; min-height: 382px;
}
.result-heading {
    font-size: 30px; font-weight: 500; line-height: 45px;
    text-align: center; color: #414141; margin-bottom: 27px;
}
.result-sentiment {
    font-size: 24px; font-weight: 600; line-height: 36px;
    text-align: center; color: #414141; margin-bottom: 21px;
}
.confidence-heading {
    font-size: 24px; line-height: 36px; text-align: center; color: #414141; margin-top: 57px;
}
.confidence-number {
    font-size: 40px; font-weight: 500; line-height: 60px;
    text-align: center; color: #000; margin-top: 16px;
}
.result-placeholder { color: #999; font-size: 13px; text-align: center; padding-top: 90px; }

/* ===== PAKSA TERANG (menimpa dark mode Streamlit) ===== */
html, .stApp { color-scheme: light !important; }

/* Kotak ketik ulasan: semua lapisan transparan, kotak luar yang putih */
[data-testid="stTextArea"],
[data-testid="stTextArea"] * {
    background: transparent !important;
    box-shadow: none !important;
    border-color: transparent !important;
    color: #333 !important;
}
[data-testid="stTextArea"] textarea::placeholder { color: #aaa !important; opacity: 1; }
.st-key-input_box { background: #fff !important; border: 1px solid #444 !important; }

/* ===== DROPDOWN BAHASA ===== */
.st-key-pilihan_bahasa {
    position: relative; box-sizing: border-box; width: 185px; height: 26px; margin-top: 6px;
    border: 1px solid #444; overflow: hidden; border-radius: 4px; background: #fff !important;
    display: flex; align-items: center; padding-left: 12px !important;
}
.st-key-pilihan_bahasa *, [data-testid="stSelectbox"] * {
    background-color: #fff !important;
    color: #333 !important;
    border-color: transparent !important;
    box-shadow: none !important;
    min-height: 0 !important;
    padding-top: 0 !important; padding-bottom: 0 !important;
    margin-top: 0 !important; margin-bottom: 0 !important;
    font-size: 13px !important; line-height: 24px !important;
    height: auto !important;
    max-height: 24px !important;
    align-items: center !important;
}
.st-key-pilihan_bahasa [data-testid="stWidgetLabel"] { display: none !important; }
.st-key-pilihan_bahasa svg, [data-testid="stSelectbox"] svg { display: none !important; }
.st-key-pilihan_bahasa::after {
    content: ""; position: absolute; right: 36px; top: 9px; pointer-events: none;
    border-left: 5px solid transparent; border-right: 5px solid transparent;
    border-top: 7px solid #000;
}
.st-key-pilihan_bahasa > *, .st-key-pilihan_bahasa [data-testid="stSelectbox"] { width: 100% !important; }
.st-key-pilihan_bahasa input { padding: 0 !important; }

/* Daftar pilihan saat dropdown dibuka */
div[data-baseweb="popover"], div[data-baseweb="popover"] *,
ul[role="listbox"], ul[role="listbox"] *,
[role="option"], [role="option"] *,
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] * {
    background-color: #fff !important; color: #333 !important;
}
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li:hover *,
[role="option"]:hover, [role="option"]:hover *,
[role="option"][aria-selected="true"], [role="option"][aria-selected="true"] * {
    background-color: #eee !important;
}

/* ===== RINGKASAN HASIL CSV ===== */
.sum-dot { width: 14px; height: 14px; border-radius: 50%; display: inline-block; }
.sum-total { font-size: 12px; color: #777; text-align: center; margin: 10px 0 18px; }
[data-testid="stDownloadButton"] button {
    background: #fff !important; color: #333 !important;
    border: 1px solid #444 !important; border-radius: 8px !important;
}
[data-testid="stDownloadButton"] button p { color: #333 !important; font-size: 12px !important; }

/* legenda pie di kartu hasil */
.leg-row { display: flex; justify-content: center; gap: 18px; margin-top: 18px; font-size: 12px; color: #414141; }
.leg-item { display: flex; align-items: center; gap: 6px; }
.leg-item .sum-dot { width: 10px; height: 10px; }

/* ===== POPUP (toast) informasi: muncul di tengah atas ===== */
[data-testid="stToastContainer"] {
    top: 24px !important; bottom: auto !important;
    left: 50% !important; right: auto !important;
    transform: translateX(-50%); align-items: center;
}
[data-testid="stToast"], [data-testid="stToast"] * {
    background-color: #fff !important; color: #333 !important;
    font-family: 'Poppins', sans-serif !important; font-size: 13px;
}
[data-testid="stToast"] {
    border: 1px solid #ddd !important; border-radius: 10px !important;
    box-shadow: 0 4px 14px rgba(0,0,0,0.15) !important;
}

/* ===== INFORMASI PROSES (spinner, progress) dikecilkan ===== */
.status-kecil { font-size: 11px; color: #777; margin: 4px 0 0 2px; }
[data-testid="stSpinner"], [data-testid="stSpinner"] * {
    font-size: 11px !important; color: #777 !important;
}
[data-testid="stSpinner"] svg, [data-testid="stSpinner"] i { width: 14px !important; height: 14px !important; }
[data-testid="stProgress"] [role="progressbar"],
[data-testid="stProgress"] [role="progressbar"] > div {
    height: 5px !important; min-height: 0 !important;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL, TERJEMAHAN, PREDIKSI (BACKEND - TIDAK DIUBAH)
# =========================================================

@st.cache_resource
def load_model():
    model_path = MODEL_DIR / "model_sentimen.pkl"
    tfidf_path = MODEL_DIR / "tfidf_vectorizer.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")
    if not tfidf_path.exists():
        raise FileNotFoundError(f"File TF-IDF tidak ditemukan: {tfidf_path}")
    return joblib.load(model_path), joblib.load(tfidf_path)


try:
    model, tfidf = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


def terjemahkan_ke_inggris(teks):
    teks = str(teks).strip()
    if not teks:
        raise ValueError("Ulasan tidak boleh kosong.")
    try:
        response = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": teks, "langpair": "id|en"}, timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        if int(data.get("responseStatus", 0)) != 200:
            raise Exception(data.get("responseDetails", "Layanan terjemahan gagal."))
        hasil = data.get("responseData", {}).get("translatedText", "")
        if not hasil:
            raise Exception("Hasil terjemahan kosong.")
        return hasil
    except Exception as e:
        raise Exception(f"Gagal menerjemahkan ulasan: {e}")


def prediksi_sentimen(teks, bahasa="id"):
    teks = str(teks).strip()
    if not teks:
        raise ValueError("Ulasan tidak boleh kosong.")
    teks_inggris = terjemahkan_ke_inggris(teks) if bahasa == "id" else teks
    teks_bersih = preprocessing_teks(teks_inggris)
    if not teks_bersih.strip():
        raise ValueError("Teks kosong setelah preprocessing.")
    fitur = tfidf.transform([teks_bersih])
    prediksi = model.predict(fitur)[0]
    confidence = max(model.predict_proba(fitur)[0]) * 100
    return str(prediksi).lower(), float(confidence), teks_inggris


def info_kecil(slot, teks):
    slot.markdown(f'<div class="status-kecil">{teks}</div>', unsafe_allow_html=True)


def analisis_csv_cepat(df):
    """Mode English: tanpa terjemahan, prediksi sekaligus (batch) -> jauh lebih cepat."""
    n = len(df)
    bersih, err = [], []
    progress = st.progress(0)
    status = st.empty()

    for i, t in enumerate(df["Review"]):
        b, e = "", ""
        if pd.isna(t) or not str(t).strip():
            e = "Ulasan kosong."
        else:
            try:
                b = preprocessing_teks(str(t).strip())
                if not b.strip():
                    b, e = "", "Teks kosong setelah preprocessing."
            except Exception as ex:
                b, e = "", str(ex)
        bersih.append(b)
        err.append(e)
        if i % 200 == 0 or i == n - 1:
            progress.progress((i + 1) / n)
            info_kecil(status, f"Membersihkan teks {i + 1} dari {n}")

    ada = [i for i, b in enumerate(bersih) if b]
    sentimen = ["gagal"] * n
    conf = [None] * n

    if ada:
        info_kecil(status, "Memprediksi sentimen...")
        fitur = tfidf.transform([bersih[i] for i in ada])
        pred = model.predict(fitur)
        prob = model.predict_proba(fitur).max(axis=1) * 100
        for k, i in enumerate(ada):
            sentimen[i] = str(pred[k]).lower()
            conf[i] = round(float(prob[k]), 2)

    hasil = df.copy()
    hasil["Translated_Review"] = ["" if pd.isna(t) else str(t).strip() for t in df["Review"]]
    hasil["Predicted_Sentiment"] = sentimen
    hasil["Confidence"] = conf
    hasil["Error"] = err
    progress.empty()
    status.empty()
    return hasil


def analisis_csv(df, bahasa):
    if "Review" not in df.columns:
        raise ValueError("CSV harus memiliki kolom bernama Review.")
    if df.empty:
        raise ValueError("File CSV tidak memiliki data.")

    if bahasa == "en":
        return analisis_csv_cepat(df)

    if len(df) > 200:
        st.warning(
            "Mode Indonesia menerjemahkan ulasan satu per satu lewat internet, "
            "jadi ratusan atau ribuan ulasan akan sangat lama. "
            "Kalau isi CSV sudah berbahasa Inggris, pilih English supaya jauh lebih cepat."
        )

    sentimen_l, conf_l, terj_l, err_l = [], [], [], []
    cache = {}
    progress = st.progress(0)
    status = st.empty()
    total = len(df)

    for i, ulasan in enumerate(df["Review"]):
        try:
            if pd.isna(ulasan) or not str(ulasan).strip():
                raise ValueError("Ulasan kosong.")
            teks = str(ulasan).strip()

            if bahasa == "id" and teks in cache:
                teks_inggris = cache[teks]
                fitur = tfidf.transform([preprocessing_teks(teks_inggris)])
                sentimen = str(model.predict(fitur)[0]).lower()
                confidence = max(model.predict_proba(fitur)[0]) * 100
            else:
                sentimen, confidence, teks_inggris = prediksi_sentimen(teks, bahasa)
                if bahasa == "id":
                    cache[teks] = teks_inggris

            sentimen_l.append(sentimen)
            conf_l.append(round(confidence, 2))
            terj_l.append(teks_inggris)
            err_l.append("")
        except Exception as e:
            sentimen_l.append("gagal")
            conf_l.append(None)
            terj_l.append("")
            err_l.append(str(e))

        progress.progress((i + 1) / total)
        info_kecil(status, f"Memproses ulasan {i + 1} dari {total}")

    hasil = df.copy()
    hasil["Translated_Review"] = terj_l
    hasil["Predicted_Sentiment"] = sentimen_l
    hasil["Confidence"] = conf_l
    hasil["Error"] = err_l
    progress.empty()
    status.empty()
    return hasil


# =========================================================
# HELPER
# =========================================================

def img_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def pie_svg(values, colors, labels, size=284):
    """Pie chart SVG: irisan mulai dari jam 12 searah jarum jam."""
    r = size / 2
    total = float(sum(values))
    sudut = 0.0
    bagian = []

    def titik(a, rad):
        t = math.radians(a)
        return r + rad * math.sin(t), r - rad * math.cos(t)

    for v, warna, label in zip(values, colors, labels):
        if v <= 0:
            continue
        a1, a2 = sudut, sudut + v / total * 360
        if a2 - a1 >= 359.99:
            bagian.append(f'<circle cx="{r}" cy="{r}" r="{r}" fill="{warna}"/>')
        else:
            x1, y1 = titik(a1, r)
            x2, y2 = titik(a2, r)
            besar = 1 if a2 - a1 > 180 else 0
            bagian.append(
                f'<path d="M{r},{r} L{x1:.2f},{y1:.2f} '
                f'A{r},{r} 0 {besar} 1 {x2:.2f},{y2:.2f} Z" fill="{warna}"/>'
            )
        tx, ty = titik((a1 + a2) / 2, r * 0.58)
        if "|" in label:
            utama, kecil = label.split("|", 1)
            bagian.append(
                f'<text x="{tx:.2f}" y="{ty - 9:.2f}" fill="#fff" font-size="14" '
                f'font-weight="600" text-anchor="middle" dominant-baseline="central" '
                f'font-family="Poppins, sans-serif">{utama}</text>'
                f'<text x="{tx:.2f}" y="{ty + 9:.2f}" fill="#fff" font-size="11" '
                f'font-weight="500" text-anchor="middle" dominant-baseline="central" '
                f'font-family="Poppins, sans-serif">{kecil}</text>'
            )
        else:
            bagian.append(
                f'<text x="{tx:.2f}" y="{ty:.2f}" fill="#fff" font-size="12" '
                f'font-weight="600" text-anchor="middle" dominant-baseline="central" '
                f'font-family="Poppins, sans-serif">{label}</text>'
            )
        sudut = a2

    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'style="display:block;margin:0 auto;" xmlns="http://www.w3.org/2000/svg">'
        + "".join(bagian) + "</svg>"
    )


DATA_DIR = BASE_DIR / "data"
KANDIDAT_DATASET = ["tripadvisor_dengan_sentimen.csv"]   # khusus diagram atas


def cari_dataset():
    for nama in KANDIDAT_DATASET:
        f = DATA_DIR / nama
        if f.exists():
            return f
    return None


DATASET_DEFAULT = cari_dataset()

PETA_LABEL = {
    "positif": "positif", "positive": "positif", "pos": "positif",
    "negatif": "negatif", "negative": "negatif", "neg": "negatif",
    "netral": "netral", "neutral": "netral", "neu": "netral",
}


def _prediksi_batch(daftar_teks):
    """Prediksi sentimen banyak teks (bahasa Inggris) sekaligus, tanpa tampilan UI."""
    bersih = []
    for t in daftar_teks:
        try:
            b = preprocessing_teks(str(t).strip()) if pd.notna(t) and str(t).strip() else ""
        except Exception:
            b = ""
        bersih.append(b)
    ada = [i for i, b in enumerate(bersih) if b.strip()]
    if not ada:
        return []
    pred = model.predict(tfidf.transform([bersih[i] for i in ada]))
    return [str(x).lower() for x in pred]


def _cari_kolom_label(df):
    """Cari kolom yang isinya label sentimen (positif/negatif/netral atau Inggrisnya)."""
    terbaik, skor = None, 0.0
    for c in df.columns:
        nilai = df[c].dropna().astype(str).str.lower().str.strip()
        if nilai.empty:
            continue
        share = nilai.isin(PETA_LABEL.keys()).mean()
        if share > skor:
            terbaik, skor = c, share
    return terbaik if skor >= 0.5 else None


@st.cache_data(show_spinner="Menghitung distribusi sentimen dataset...")
def hitung_distribusi(path_str, mtime):
    """Kalau ada kolom label sentimen -> hitung labelnya.
    Kalau tidak ada, tapi ada kolom Review -> prediksi pakai model (mode English)."""
    df = pd.read_csv(path_str, encoding="utf-8-sig")
    if df.shape[1] == 1:   # pemisah bukan koma (mis. titik koma)
        df = pd.read_csv(path_str, sep=None, engine="python", encoding="utf-8-sig")
    kol = _cari_kolom_label(df)
    if kol is not None:
        label = df[kol].dropna().astype(str).str.lower().str.strip().map(PETA_LABEL)
    else:
        cari = {c.lower().strip(): c for c in df.columns}
        if "review" not in cari:
            raise ValueError("tidak ada kolom label sentimen maupun kolom Review")
        label = pd.Series(_prediksi_batch(df[cari["review"]].tolist()), dtype="object")
    return label.value_counts().reindex(SENTIMEN, fill_value=0)


def reset_semua():
    """Kosongkan ulasan, file CSV, dan semua hasil analisis."""
    st.session_state.hasil_manual = None
    st.session_state.hasil_csv = None
    st.session_state.pesan = None
    st.session_state.input_ulasan = ""
    st.session_state.ver_upload += 1   # kunci uploader baru -> file terhapus


def fmt_angka(x):
    return f"{int(x):,}".replace(",", ".")


def pill_html(lebar, warna, teks=""):
    lebar = max(0, min(100, float(lebar)))
    label = f'<span class="pill-text">{teks}</span>' if teks else ""
    return (
        f'<div class="pill"><div class="pill-fill" style="width:{lebar}%;background:{warna};"></div>'
        f'{label}</div>'
    )


def bar_html(label, lebar, teks, warna):
    return f'<div class="dist-label">{label}</div>' + pill_html(lebar, warna, teks)


# =========================================================
# HEADER
# =========================================================

logo = ASSET_DIR / "logo_unnssc.png"
if logo.exists():
    logo_html = f'<img src="data:image/png;base64,{img_base64(logo)}" alt="UINSSC">'
else:
    logo_html = '<div class="logo-fallback">LOGO</div>'

# logo kedua (di samping logo kampus): assets/logo.png
logo2 = ASSET_DIR / "logo.png"
if logo2.exists():
    logo_html += (
        f'<img class="logo-kedua" src="data:image/png;base64,{img_base64(logo2)}" alt="Logo">'
    )

PANAH_SVG = (
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#fff" '
    'stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M5 12h14M13 6l6 6-6 6"/></svg>'
)

st.markdown(
    f'''
    <div class="hdr">
        <div class="hdr-logos">
            {logo_html}
            <span class="hdr-title">Review Analyzer</span>
        </div>
        <a class="hdr-cta" href="#analisis">Coba Sekarang {PANAH_SVG}</a>
    </div>
    ''',
    unsafe_allow_html=True
)


# =========================================================
# BARIS ATAS: KARTU HERO (780px) + JARAK (55px) + DISTRIBUSI (325px)
# =========================================================

with st.container(key="top_row"):
    col_hero, _spasi, col_chart = st.columns([780, 55, 325])

    # ---------------- HERO ----------------
    with col_hero:
        with st.container(key="hero_card"):
            col_teks, col_gambar = st.columns([378, 330])

            with col_teks:
                st.markdown(
                    '<div class="hero-dots fx">'
                    f'<span style="background:{MERAH};"></span>'
                    f'<span style="background:{KUNING};"></span>'
                    f'<span style="background:{HIJAU};"></span>'
                    '</div>'
                    '<div class="hero-title fx">Smart <span class="hijau">Tourism</span><br>'
                    '<span class="hijau">Review</span> Analyzer</div>'
                    '<div class="hero-desc fx">Analisis sentimen ulasan hotel dan pariwisata<br>'
                    'menggunakan Artificial Intelligence</div>',
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="fx" style="height:29px;"></div>', unsafe_allow_html=True)
                if st.button("Mulai Analisa", key="hero_button"):
                    st.session_state.scroll_ke_analisis = True  # scroll dijalankan di akhir halaman
                st.markdown(
                    '<div class="stats fx">'
                    '<div class="stat"><div class="stat-num">95%</div><div class="stat-lbl">Akurasi Model</div></div>'
                    '<div class="stat"><div class="stat-num">&lt;3s</div><div class="stat-lbl">waktu Prediksi</div></div>'
                    '<div class="stat"><div class="stat-num">3+</div><div class="stat-lbl">Kategori Ulasan</div></div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

            with col_gambar:
                with st.container(key="hero_img"):
                    hero = ASSET_DIR / "hero_dashboard.jpg"
                    if hero.exists():
                        st.image(str(hero))
                    else:
                        st.markdown(
                            '<div class="hero-img-fallback">Taruh gambar di<br>assets/hero_dashboard.jpg</div>',
                            unsafe_allow_html=True,
                        )

    # ---------------- DISTRIBUSI SENTIMEN ----------------
    with col_chart:
        with st.container(key="chart_col"):
            # Tampilan contoh (sebelum ada data dataset)
            # urutan irisan di desain: kuning (Negatif), biru (Positif), hijau (Netral)
            pie_vals = [1, 3, 2]                      # 60deg, 180deg, 120deg
            pie_labels = ["45%", "80%", "75%"]
            bars = [
                ("Positif", 80, "80%", BIRU),
                ("Negatif", 45, "45%", KUNING),
                ("Netral", 75, "75%", HIJAU),
            ]

            # Diagram atas KHUSUS data tripadvisor_dengan_sentimen.csv (folder data/).
            # Tidak berubah walaupun ada CSV lain yang sedang dianalisis di bawah.
            n, sumber = None, ""
            if DATASET_DEFAULT is not None:
                try:
                    n = hitung_distribusi(str(DATASET_DEFAULT), DATASET_DEFAULT.stat().st_mtime)
                except Exception as e:
                    sumber = f"Gagal membaca {DATASET_DEFAULT.name}: {e}"

            if n is not None and int(n.sum()) > 0:
                total_valid = int(n.sum())
                p = {k: n.get(k, 0) / total_valid * 100 for k in SENTIMEN}
                urut = ["negatif", "positif", "netral"]
                jml = {k: int(n.get(k, 0)) for k in SENTIMEN}
                pie_vals = [p[k] for k in urut]
                pie_labels = [f"{p[k]:.1f}%" for k in urut]
                bars = [
                    (k.capitalize(), p[k], f"{p[k]:.1f}%", WARNA[k])
                    for k in SENTIMEN
                ]

            st.markdown(
                pie_svg(values=pie_vals, colors=[KUNING, BIRU, HIJAU], labels=pie_labels),
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="fx" style="margin-top:22px;">' + "".join(bar_html(*b) for b in bars) + "</div>",
                unsafe_allow_html=True,
            )
            if sumber:
                st.markdown(
                    f'<div class="status-kecil" style="margin-top:12px;text-align:center;">{sumber}</div>',
                    unsafe_allow_html=True,
                )


# =========================================================
# JUDUL SECTION ANALISIS
# =========================================================

with st.container(key="analisis_anchor"):
    st.markdown(
        '<div id="analisis" class="sec-head fx">'
        '<span class="sec-pill">Coba Sekarang</span>'
        '<div class="sec-title">Analisis Kategori<br><span class="hijau">Ulasan Anda</span></div>'
        '<div class="sec-desc">Masukkan ulasan produk kemudian pilih bahasa dan lihat hasil analisis kategori<br>'
        'secara real-time</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# ANALISIS ULASAN
# =========================================================

col_input, _spasi2, col_hasil = st.columns([809, 9, 447])

with col_input:
    with st.container(key="input_card"):
        st.markdown('<div class="small-label fx">Bahasa</div>', unsafe_allow_html=True)

        sel_col, _ = st.columns([185, 530])
        with sel_col:
            bahasa = st.selectbox(
                "Bahasa", ["Indonesia", "English"],
                key="pilihan_bahasa", label_visibility="collapsed",
            )
        kode_bahasa = "id" if bahasa == "Indonesia" else "en"

        st.markdown(
            '<div class="small-label fx" style="margin-top:17px;margin-bottom:9px;">'
            'Masukkan ulasan hotel atau tempat wisata</div>',
            unsafe_allow_html=True,
        )

        with st.container(key="input_box"):
            ulasan = st.text_area(
                "Ulasan", placeholder="contoh : Hotelnya bersih bangettt....",
                height=160, key="input_ulasan", label_visibility="collapsed",
            )
            file_csv = st.file_uploader(
                "Upload file CSV", type=["csv"], key=f"file_csv_{st.session_state.ver_upload}",
                help="Pastikan file memiliki kolom Review.",
                label_visibility="collapsed",
            )

        st.markdown("<div class='fx' style='height:18px;'></div>", unsafe_allow_html=True)
        kolom_btn, _jarak, kolom_reset, kolom_pesan = st.columns([103, 8, 47, 557])
        with kolom_btn:
            tombol = st.button("Analisis Ulasan", key="analisis_button")
        with kolom_reset:
            st.button("Reset", key="reset_button", on_click=reset_semua)
        slot_pesan = kolom_pesan.empty()

        if tombol:
            st.session_state.hasil_manual = None
            st.session_state.hasil_csv = None
            st.session_state.pesan = None

            if file_csv is not None:
                try:
                    df = pd.read_csv(file_csv)
                    with st.spinner("Sedang menganalisis seluruh ulasan CSV..."):
                        st.session_state.hasil_csv = analisis_csv(df, kode_bahasa)
                    st.session_state.pesan = ("success", "Dataset berhasil dianalisis!")
                except Exception as e:
                    st.session_state.pesan = ("error", f"Gagal memproses CSV: {e}")

            elif ulasan.strip():
                try:
                    with st.spinner("Menerjemahkan dan menganalisis ulasan..."):
                        s, c, t = prediksi_sentimen(ulasan, kode_bahasa)
                    st.session_state.hasil_manual = {"sentimen": s, "confidence": c, "terjemahan": t}
                    st.session_state.pesan = ("success", "Analisis berhasil!")
                except Exception as e:
                    st.session_state.pesan = ("error", f"Gagal menganalisis ulasan: {e}")
            else:
                st.session_state.pesan = ("warning", "Masukkan ulasan atau upload file CSV terlebih dahulu.")

            st.rerun()  # supaya pie chart di atas ikut diperbarui

        if st.session_state.pesan:
            jenis, isi = st.session_state.pesan
            if jenis == "success":
                st.toast(isi, icon="✅")          # popup informasi di atas
                st.session_state.pesan = None     # supaya tidak muncul lagi saat halaman refresh
            else:
                getattr(st, jenis)(isi)


# ---------------- KARTU HASIL ----------------
with col_hasil:
    with st.container(key="result_card"):
        st.markdown('<div class="result-heading fx">Hasil Analisis</div>', unsafe_allow_html=True)

        manual = st.session_state.hasil_manual
        csv_hasil = st.session_state.hasil_csv

        if manual is not None:
            s, c = manual["sentimen"], manual["confidence"]
            st.markdown(f'<div class="result-sentiment fx">{s.capitalize()}</div>', unsafe_allow_html=True)
            st.markdown(pill_html(c, WARNA.get(s, BIRU)), unsafe_allow_html=True)
            st.markdown(
                '<div class="confidence-heading fx">Tingkat Keyakinan</div>'
                f'<div class="confidence-number fx">{c:.2f}%</div>',
                unsafe_allow_html=True,
            )
            if bahasa == "Indonesia":
                with st.expander("Lihat hasil terjemahan"):
                    st.write(manual["terjemahan"])

        elif csv_hasil is not None:
            total = len(csv_hasil)
            jumlah = csv_hasil["Predicted_Sentiment"].value_counts()
            jml = {k: int(jumlah.get(k, 0)) for k in SENTIMEN}
            tot = sum(jml.values())
            gagal = total - tot
            urut = ["negatif", "positif", "netral"]

            if tot > 0:
                st.markdown(
                    pie_svg(
                        [jml[k] for k in urut],
                        [WARNA[k] for k in urut],
                        [f"{jml[k] / tot * 100:.1f}%|{fmt_angka(jml[k])}" for k in urut],
                        size=240,
                    ),
                    unsafe_allow_html=True,
                )
                legenda = "".join(
                    f'<span class="leg-item"><span class="sum-dot" style="background:{WARNA[k]};"></span>'
                    f'{k.capitalize()}</span>'
                    for k in SENTIMEN
                )
                ket = f"Total {fmt_angka(total)} ulasan" + (
                    f" &middot; {fmt_angka(gagal)} gagal" if gagal else ""
                )
                st.markdown(
                    f'<div class="leg-row">{legenda}</div><div class="sum-total">{ket}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning("Belum ada ulasan yang berhasil dianalisis.")
            st.download_button(
                "Download Hasil Analisis CSV",
                data=csv_hasil.to_csv(index=False).encode("utf-8-sig"),
                file_name="hasil_analisis_sentimen.csv",
                mime="text/csv",
            )
        else:
            st.markdown(
                '<div class="result-placeholder">Hasil prediksi akan tampil di sini '
                'setelah kamu melakukan analisis.</div>',
                unsafe_allow_html=True,
            )


# ---------------- DETAIL CSV ----------------
if st.session_state.hasil_csv is not None:
    st.markdown("<div style='height:30px;'></div>", unsafe_allow_html=True)
    st.subheader("Detail Hasil Analisis")
    st.dataframe(st.session_state.hasil_csv, use_container_width=True, hide_index=True)


# =========================================================
# AUTO-SCROLL: dijalankan sekali setelah tombol "Mulai Analisa" diklik
# =========================================================

if st.session_state.scroll_ke_analisis:
    st.session_state.scroll_ke_analisis = None
    components.html(
        """
        <script>
        setTimeout(function () {
            const el = window.parent.document.querySelector('.st-key-analisis_anchor');
            if (el) { el.scrollIntoView({behavior: 'smooth', block: 'start'}); }
        }, 150);
        </script>
        """,
        height=0,
    )