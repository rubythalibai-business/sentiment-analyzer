"""
app.py - Sentiment Analyzer + Insight Generator (Sesi 15 - Mini Project).

Prediksi sentimen review (positif/negatif/netral) memakai TF-IDF +
Logistic Regression (Sesi 10), dengan Gemini API (Sesi 13) merangkum
pola dari kumpulan review - dipanggil untuk RANGKUMAN BATCH, bukan
per review satu-satu, supaya hemat API call.

Jalankan dengan:
    streamlit run app.py
"""
import random
import sqlite3

import joblib
import pandas as pd
import streamlit as st
from google import genai

st.title("Sentiment Analyzer + Insight Generator")
st.write("Prediksi sentimen review (positif/negatif/netral) memakai TF-IDF + Logistic Regression (Sesi 10), dengan Gemini API merangkum pola dari beberapa review sekaligus.")

# Ganti dengan API key Gemini kamu sendiri (lihat Panduan_Gemini_API_Key_dan_Test.docx
# di folder Sesi13 kalau belum punya).
api_key = "GANTI_DENGAN_API_KEY_ANDA"

# Model berupa Pipeline lengkap (TF-IDF + Logistic Regression jadi satu),
# jadi cukup panggil .predict() langsung dengan teks mentah.
model = joblib.load("sentiment_model.pkl")

client = genai.Client(api_key=api_key)

DB_PATH = "riwayat_sentimen.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS review (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            teks_review TEXT,
            sentimen TEXT
        )
        """
    )
    conn.commit()
    conn.close()


init_db()

REVIEW_ACAK = {
    "positif": [
        "Produk ini benar-benar melebihi ekspektasi saya, kualitas bahannya premium, pengemasan rapi, dan pengiriman jauh lebih cepat dari perkiraan. Saya sudah pakai selama dua minggu dan tidak ada masalah sama sekali, bahkan lebih awet dari produk sejenis yang pernah saya beli sebelumnya. Pelayanan customer service juga sangat ramah saat saya bertanya soal cara perawatan. Pasti akan repeat order dan merekomendasikan ke teman-teman saya.",
        "Sangat puas dengan pembelian kali ini, dari proses checkout sampai barang sampai di rumah semuanya lancar tanpa kendala. Fungsinya sesuai deskripsi, bahkan menurut saya kualitasnya di atas harga yang saya bayar. Tim support responsif ketika saya tanya soal garansi. Ini salah satu pengalaman belanja online terbaik yang pernah saya alami tahun ini.",
    ],
    "negatif": [
        "Sangat kecewa dengan produk yang saya terima, kondisinya jauh berbeda dari foto di katalog dan kualitasnya terasa murahan padahal harganya tidak murah. Barang baru dipakai tiga hari sudah rusak dan ketika saya hubungi customer service responnya lambat serta kurang membantu. Proses pengembalian dana juga berbelit-belit dan sampai sekarang belum ada kejelasan. Saya tidak akan membeli lagi dari toko ini.",
        "Pengalaman belanja paling buruk yang pernah saya alami, barang datang terlambat dua minggu dari estimasi dan kemasannya sudah rusak parah saat diterima. Produknya sendiri banyak cacat produksi dan tidak berfungsi dengan baik sesuai deskripsi. Sudah komplain berkali-kali tapi tidak ada tindak lanjut yang jelas dari penjual. Sangat mengecewakan dan membuang-buang waktu serta uang.",
    ],
    "netral": [
        "Produk ini secara umum biasa saja, tidak ada yang istimewa tapi juga tidak mengecewakan. Fungsinya sesuai dengan deskripsi meskipun kualitas bahannya standar seperti kebanyakan produk sejenis di kisaran harga yang sama. Pengiriman cukup tepat waktu dan kemasan aman selama perjalanan. Mungkin akan mempertimbangkan untuk beli lagi kalau ada promo, tapi tidak dalam waktu dekat.",
        "Barang sampai sesuai dengan waktu yang dijanjikan dan spesifikasinya sama seperti yang tertulis di halaman produk. Tidak ada kelebihan khusus yang membuat saya terkesan, namun juga tidak ditemukan kekurangan yang berarti selama pemakaian. Harga sebanding dengan kualitas yang ditawarkan, cukup untuk kebutuhan sehari-hari saja. Secara keseluruhan pengalaman belanja tergolong standar dan wajar.",
    ],
}

if "teks_review_acak" not in st.session_state:
    st.session_state["teks_review_acak"] = ""

st.write("### Input Review")
if st.button("Isi Review Acak (Test Cepat)"):
    kategori = random.choice(list(REVIEW_ACAK.keys()))
    st.session_state["teks_review_acak"] = random.choice(REVIEW_ACAK[kategori])

with st.form("form_review"):
    teks_review = st.text_area(
        "Tulis review produk/layanan",
        value=st.session_state["teks_review_acak"],
        placeholder="Contoh: Produk ini sangat bagus, saya puas!",
    )
    submit = st.form_submit_button("Analisis Sentimen")

if submit and teks_review:
    sentimen = model.predict([teks_review])[0]

    st.write("### Sentimen:", sentimen)

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO review (teks_review, sentimen) VALUES (?, ?)",
        (teks_review, sentimen),
    )
    conn.commit()
    conn.close()

st.write("### Distribusi Sentimen (dari SQLite)")
conn = sqlite3.connect(DB_PATH)
riwayat_df = pd.read_sql_query("SELECT * FROM review ORDER BY id DESC", conn)
conn.close()

if not riwayat_df.empty:
    st.bar_chart(riwayat_df["sentimen"].value_counts())
    st.dataframe(riwayat_df)
else:
    st.info("Belum ada review yang dianalisis.")

# Gemini API dipanggil untuk merangkum POLA dari SEMUA review yang
# terkumpul (bukan per review satu-satu) - hanya saat tombol diklik,
# dan WAJIB dibungkus try/except.
if st.button("Buat Insight dari Semua Review") and not riwayat_df.empty:
    st.write("### Insight dari Gemini")
    try:
        semua_review = "\n".join(riwayat_df["teks_review"].tolist())
        prompt = (
            f"Berikut kumpulan review pelanggan:\n\n{semua_review}\n\n"
            f"Rangkum dalam 3-4 kalimat: pola umum apa yang muncul, "
            f"apa keluhan utama (jika ada), dan apa yang paling disukai (jika ada)."
        )
        response = client.models.generate_content(model="gemini-3.5-flash", contents=prompt)
        st.write(response.text)
    except Exception as e:
        st.warning(f"Insight LLM tidak tersedia saat ini ({e}). Distribusi sentimen di atas tetap valid.")
