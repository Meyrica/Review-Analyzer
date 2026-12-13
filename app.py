import base64
import math
import re
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

from preprocessing import preprocessing_teks

# Butuh Streamlit >= 1.39  ->  pip install -U streamlit
# Jalankan: streamlit run app.py
#
# Struktur folder:
#   app.py            -> backend (logika, model, prediksi, alur halaman)
#   page.html         -> frontend (CSS + template HTML)
#   preprocessing.py
#   assets/  models/  data/


st.set_page_config(
    page_title="Review Analyzer",
    page_icon=str(Path(__file__).resolve().parent / "assets" / "logo.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
PAGE_FILE = BASE_DIR / "page.html"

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
# PEMUAT FRONTEND (page.html)
# =========================================================
# page.html adalah file HTML biasa (ada <head> berisi CSS dan <body>).
# Potongan HTML yang dipakai app.py ada di <template id="nama">...</template>.
# Penanda {{variabel}} di dalam potongan diganti lewat tpl().

RAW_SECTION = ("scroll_js",)   # potongan ini dipakai apa adanya (tidak dirapikan)


def _muat_page():
    if not PAGE_FILE.exists():
        st.error(f"File frontend tidak ditemukan: {PAGE_FILE}")
        st.stop()
    raw = PAGE_FILE.read_text(encoding="utf-8")
    hasil = {}
    css = re.search(r"<style>.*?</style>", raw, flags=re.S)
    if css is None:
        st.error("page.html tidak punya blok <style> di <head>.")
        st.stop()
    hasil["css"] = css.group(0)
    for nama, isi in re.findall(r'<template id="(\w+)">(.*?)</template>', raw, flags=re.S):
        isi = isi.strip()
        if nama not in RAW_SECTION:
            # rapikan jadi satu baris supaya tidak dianggap blok kode oleh markdown
            isi = " ".join(b.strip() for b in isi.splitlines() if b.strip())
        hasil[nama] = isi
    return hasil


HALAMAN = _muat_page()


def tpl(nama, **nilai):
    """Ambil template dari page.html lalu ganti {{variabel}} dengan nilainya."""
    if nama not in HALAMAN:
        raise KeyError(f"Section '{nama}' tidak ada di page.html")
    html = HALAMAN[nama]
    for k, v in nilai.items():
        html = html.replace("{{" + k + "}}", str(v))
    return html


def tampil(nama, **nilai):
    """Render template ke halaman."""
    st.markdown(tpl(nama, **nilai), unsafe_allow_html=True)


# pasang seluruh CSS dari page.html
st.markdown(tpl("css"), unsafe_allow_html=True)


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
    slot.markdown(tpl("status_kecil", teks=teks), unsafe_allow_html=True)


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


def pill_html(lebar, kunci, teks=""):
    """kunci = 'positif' / 'negatif' / 'netral' (warnanya diatur class di page.html)."""
    lebar = max(0, min(100, float(lebar)))
    label = tpl("pill_text", teks=teks) if teks else ""
    return tpl("pill", style_lebar=f'style="width:{lebar}%;"', kunci=kunci, label=label)


def bar_html(label, lebar, teks, kunci):
    return tpl("bar", label=label, pill=pill_html(lebar, kunci, teks))


# =========================================================
# HEADER
# =========================================================

logo = ASSET_DIR / "logo_unnssc.png"
if logo.exists():
    logo_html = tpl("logo_utama", b64=img_base64(logo))
else:
    logo_html = tpl("logo_fallback")

# logo kedua (di samping logo kampus): assets/logo.png
logo2 = ASSET_DIR / "logo.png"
if logo2.exists():
    logo_html += tpl("logo_kedua", b64=img_base64(logo2))

tampil("header", logo_html=logo_html, panah_svg=tpl("panah_svg"))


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
                tampil("hero_teks")
                tampil("spacer", px=29)
                if st.button("Mulai Analisa", key="hero_button"):
                    st.session_state.scroll_ke_analisis = True  # scroll dijalankan di akhir halaman
                tampil("hero_stats")

            with col_gambar:
                with st.container(key="hero_img"):
                    hero = ASSET_DIR / "hero_dashboard.jpg"
                    if hero.exists():
                        st.image(str(hero))
                    else:
                        tampil("hero_fallback")

    # ---------------- DISTRIBUSI SENTIMEN ----------------
    with col_chart:
        with st.container(key="chart_col"):
            # Tampilan contoh (sebelum ada data dataset)
            # urutan irisan di desain: kuning (Negatif), biru (Positif), hijau (Netral)
            pie_vals = [1, 3, 2]                      # 60deg, 180deg, 120deg
            pie_labels = ["45%", "80%", "75%"]
            bars = [
                ("Positif", 80, "80%", "positif"),
                ("Negatif", 45, "45%", "negatif"),
                ("Netral", 75, "75%", "netral"),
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
                    (k.capitalize(), p[k], f"{p[k]:.1f}%", k)
                    for k in SENTIMEN
                ]

            st.markdown(
                pie_svg(values=pie_vals, colors=[KUNING, BIRU, HIJAU], labels=pie_labels),
                unsafe_allow_html=True,
            )
            tampil("bars_wrap", bars="".join(bar_html(*b) for b in bars))
            if sumber:
                tampil("chart_note", sumber=sumber)


# =========================================================
# JUDUL SECTION ANALISIS
# =========================================================

tampil("tentang")   # section "Tentang Sistem" (sebelum Analisis Kategori)

with st.container(key="analisis_anchor"):
    tampil("sec_head")


# =========================================================
# ANALISIS ULASAN
# =========================================================

col_input, _spasi2, col_hasil = st.columns([809, 9, 447])

with col_input:
    with st.container(key="input_card"):
        tampil("label_bahasa")

        sel_col, _ = st.columns([185, 530])
        with sel_col:
            bahasa = st.selectbox(
                "Bahasa", ["Indonesia", "English"],
                key="pilihan_bahasa", label_visibility="collapsed",
            )
        kode_bahasa = "id" if bahasa == "Indonesia" else "en"

        tampil("label_ulasan")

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

        tampil("spacer", px=18)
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
        tampil("result_heading")

        manual = st.session_state.hasil_manual
        csv_hasil = st.session_state.hasil_csv

        if manual is not None:
            s, c = manual["sentimen"], manual["confidence"]
            tampil("result_sentiment", sentimen=s.capitalize())
            st.markdown(pill_html(c, s if s in WARNA else "positif"), unsafe_allow_html=True)
            tampil("confidence", angka=f"{c:.2f}")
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
                    tpl("leg_item", kunci=k, nama=k.capitalize())
                    for k in SENTIMEN
                )
                ket = f"Total {fmt_angka(total)} ulasan" + (
                    f" &middot; {fmt_angka(gagal)} gagal" if gagal else ""
                )
                tampil("legenda", legenda=legenda, ket=ket)
            else:
                st.warning("Belum ada ulasan yang berhasil dianalisis.")
            st.download_button(
                "Download Hasil Analisis CSV",
                data=csv_hasil.to_csv(index=False).encode("utf-8-sig"),
                file_name="hasil_analisis_sentimen.csv",
                mime="text/csv",
            )
        else:
            tampil("result_placeholder")


# ---------------- DETAIL CSV ----------------
if st.session_state.hasil_csv is not None:
    tampil("spacer", px=30)
    st.subheader("Detail Hasil Analisis")
    st.dataframe(st.session_state.hasil_csv, use_container_width=True, hide_index=True)


# =========================================================
# AUTO-SCROLL: dijalankan sekali setelah tombol "Mulai Analisa" diklik
# =========================================================

if st.session_state.scroll_ke_analisis:
    st.session_state.scroll_ke_analisis = None
    components.html(tpl("scroll_js"), height=0)