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
        return pickle.load(f)


def tampilkan(res):
    """Render hasil satu kalimat (dipakai sesudah tombol ditekan)."""
    for w in res.get("warnings", []):
        st.warning(w)
    if not res.get("ok"):
        return
    st.subheader("Hasil terjemahan")
    st.success(res["english"])
    st.caption("Waktu proses: %.0f ms%s" % (res["ms"], " | kala terdeteksi: %s" % res["tense"] if res.get("tense") else ""))
    if res.get("jalur") == "gabungan":
        st.caption("Jalur: gabungan parsing + tabel frasa. Hasil parsing saja: %s" % res["english_aturan"])
    elif res.get("jalur") == "parsing":
        st.caption("Jalur: parsing (pola kalimat inti)")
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


def main():
    st.set_page_config(page_title="Penerjemah ID-EN (Probabilistic Parsing)", page_icon="🌐", layout="centered")
    st.title("Penerjemah Indonesia → Inggris")
    st.caption("Probabilistic parsing: HMM-Viterbi, PCFG + Probabilistic CYK, transfer struktur, IBM Model 1, bigram, tabel frasa")

    if not os.path.exists(MODEL_PATH):
        st.error("Model belum ada: %s. Jalankan notebook sampai bagian 'Simpan model'." % MODEL_PATH)
        st.stop()
    model = muat_model()

    pilih = st.selectbox("Contoh kalimat (opsional)", [""] + CONTOH, key="contoh")
    teks = st.text_area("Kalimat bahasa Indonesia (maksimal 15 kata)", value=pilih, height=90, key="masukan")
    if st.button("Terjemahkan", type="primary", key="tombol"):
        if not teks.strip():
            st.warning("Masukan kosong. Ketik satu kalimat bahasa Indonesia.")
        else:
            tampilkan(model.translate(teks))


if __name__ == "__main__":
    main()
