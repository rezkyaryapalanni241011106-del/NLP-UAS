# -*- coding: utf-8 -*-
"""
app_penerjemah.py -- aplikasi inferensi (Streamlit) mesin penerjemah ID -> EN
berbasis probabilistic parsing (HMM + PCFG/Probabilistic CYK + transfer).

Jalankan:   streamlit run app_penerjemah.py
Model dimuat dari  model/model_penerjemah.pkl  (dibuat oleh notebook).

Antarmuka (proposal 3.7):
  1. kotak masukan kalimat Indonesia + tombol Terjemahkan
  2. hasil terjemahan bahasa Inggris
  3. tabel token beserta label kelas katanya
  4. pohon sintaksis terpilih beserta nilai peluangnya
  5. pesan peringatan (kata tidak dikenal / kalimat gagal dianalisis)
"""
import os
import pickle
import sys

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from mt_core import chrf, corpus_bleu, prf, word_prf
from mt_enid import perluas_kamus

MODEL_PATH = os.path.join(HERE, "model", "model_penerjemah.pkl")
CONTOH = ["Saya membeli buku merah.", "Kemarin kami menonton film.", "Budi sedang makan roti.",
          "Mereka tidak akan datang.", "Kemarin rumah itu dibangun oleh ayah saya.",
          "Anak-anak itu belajar setiap hari.", "Dia adalah seorang guru."]

TAG_INFO = {
    "NNO": "nomina", "NNP": "nama diri", "PRN": "pronomina", "PRK": "klitika", "ADJ": "adjektiva",
    "ADV": "adverbia", "VBT": "verba transitif", "VBI": "verba intransitif", "VBP": "verba pasif",
    "VBL": "verba kopula", "NUM": "numeralia", "KUA": "kuantor", "ART": "artikel/penunjuk",
    "PPO": "preposisi", "CCN": "konjungsi koordinatif", "CSN": "konjungsi subordinatif",
    "TAME": "penanda kala/aspek/modal", "NEG": "negasi", "PRR": "pronomina relatif", "PAR": "partikel",
    "PUN": "tanda baca", "SYM": "simbol", "INT": "interjeksi", "PRI": "pronomina interogatif",
}


@st.cache_resource(show_spinner="Memuat model ...")
def muat_model(path=MODEL_PATH):
    with open(path, "rb") as f:
        return perluas_kamus(pickle.load(f))


@st.cache_resource(show_spinner="Memuat model Inggris -> Indonesia ...")
def muat_enid():
    with open(os.path.join(HERE, "model", "model_enid.pkl"), "rb") as f:
        return pickle.load(f).muat_besar()


def tampilkan(res, kunci="english"):
    """Render hasil satu kalimat (dipakai sesudah tombol ditekan)."""
    for w in res.get("warnings", []):
        st.warning(w)
    if not res.get("ok"):
        return
    st.subheader("Hasil terjemahan")
    st.success(res[kunci])
    st.caption("Waktu proses: %.0f ms%s" % (res["ms"], " | kala terdeteksi: %s" % res["tense"] if res.get("tense") else ""))
    if res.get("fallback"):
        st.info("Pohon sintaksis tidak ditemukan; terjemahan memakai urutan kata asli (cadangan).")
    st.subheader("Token dan label kelas kata")
    st.table([{"No": i + 1, "Token": w, "Label": t, "Keterangan": TAG_INFO.get(t, "")}
              for i, (w, t) in enumerate(zip(res["tokens"], res["tags"]))])
    st.subheader("Pohon sintaksis terpilih")
    if res.get("tree") is not None:
        st.code(res["tree"].pformat(margin=70), language="text")
        st.write("Peluang pohon: `%.3e`" % res["tree_prob"])
    else:
        st.write("Tidak ada pohon untuk kalimat ini.")


ARAH = ["Indonesia → Inggris", "Inggris → Indonesia"]
CONTOH_EN = ["I bought a red book.", "She is eating bread.", "The house was built by my father."]


def ambil_model(arah):
    return (muat_model(), "english") if arah == ARAH[0] else (muat_enid(), "indonesian")


def ganti_arah():
    """Seperti Google Terjemahan: hasil arah lama menjadi masukan arah baru."""
    s = st.session_state
    lama = ARAH[1] if s.arah == ARAH[0] else ARAH[0]
    if s.get("masukan", "").strip():
        model, kunci = ambil_model(lama)
        res = model.translate(s.masukan)
        if res.get("ok"):
            s.masukan = res[kunci]
    s.acuan, s.contoh = "", ""


def tukar():
    st.session_state.arah = ARAH[1] if st.session_state.arah == ARAH[0] else ARAH[0]
    ganti_arah()


def pakai_contoh():
    if st.session_state.contoh:
        st.session_state.masukan = st.session_state.contoh


def main():
    st.set_page_config(page_title="Penerjemah ID ↔ EN (Probabilistic Parsing)", page_icon="🌐", layout="centered")
    st.title("Penerjemah Indonesia ↔ Inggris")
    st.caption("Probabilistic parsing: HMM-Viterbi, PCFG + Probabilistic CYK, transfer struktur, IBM Model 1, bigram")
    if not os.path.exists(MODEL_PATH) or not os.path.exists(os.path.join(HERE, "model", "model_enid.pkl")):
        st.error("Model belum lengkap. Jalankan notebook, lalu: python latih_enid.py")
        st.stop()

    arah = st.radio("Arah terjemahan", ARAH, horizontal=True, key="arah", on_change=ganti_arah)
    st.button("⇄ Tukar bahasa", on_click=tukar, key="tukar")
    ke_en = arah == ARAH[0]
    st.selectbox("Contoh kalimat (opsional)", [""] + (CONTOH if ke_en else CONTOH_EN),
                 key="contoh", on_change=pakai_contoh)
    teks = st.text_area("Kalimat bahasa %s (maksimal 15 kata)" % ("Indonesia" if ke_en else "Inggris"),
                        key="masukan", height=90)
    acuan = st.text_input("Terjemahan acuan (opsional, untuk menghitung akurasi)", key="acuan")
    st.button("Terjemahkan", type="primary", key="tombol")
    if not teks.strip():
        st.info("Ketik satu kalimat, lalu tekan Terjemahkan.")
        return
    model, kunci = ambil_model(arah)
    res = model.translate(teks)
    tampilkan(res, kunci)
    if res.get("ok") and acuan.strip():
        m, h, r = word_prf(acuan, res[kunci])
        c1, c2, c3 = st.columns(3)
        c1.metric("F1 kata", "%.1f%%" % (100 * prf(m, h - m, r - m)[2]))
        c2.metric("BLEU", "%.1f" % corpus_bleu([acuan], [res[kunci]]))
        c3.metric("chrF", "%.1f" % chrf([acuan], [res[kunci]]))


if __name__ == "__main__":
    main()
