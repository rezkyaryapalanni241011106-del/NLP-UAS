# -*- coding: utf-8 -*-
"""
app_penerjemah.py -- aplikasi inferensi (Streamlit) mesin penerjemah Indonesia <-> Inggris
berbasis probabilistic parsing (HMM + PCFG/Probabilistic CYK + transfer).

Jalankan:   streamlit run app_penerjemah.py
Model:      model/model_penerjemah.pkl (ID -> EN, dibuat oleh notebook)
            model/model_enid.pkl       (EN -> ID, dibuat oleh skrip/latih_enid.py)

Antarmuka (proposal 3.7):
  1. pilihan arah, kotak masukan kalimat, dan tombol Terjemahkan
  2. hasil terjemahan (dan skor bila terjemahan acuan diisi)
  3. tabel token beserta label kelas katanya
  4. pohon sintaksis terpilih beserta nilai peluangnya
  5. pesan peringatan (kata tidak dikenal / kalimat gagal dianalisis)
"""
import os
import pickle
import sys

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.join(HERE, "src") not in sys.path:
    sys.path.insert(0, os.path.join(HERE, "src"))

from mt_core import chrf, corpus_bleu, prf, word_prf

ARAH = ["Indonesia → Inggris", "Inggris → Indonesia"]
MODEL = {ARAH[0]: os.path.join(HERE, "model", "model_penerjemah.pkl"),
         ARAH[1]: os.path.join(HERE, "model", "model_enid.pkl")}
CARA_BUAT = {ARAH[0]: "Unduh modelnya (lihat README) atau jalankan notebook sampai bagian 'Simpan model'.",
             ARAH[1]: "Jalankan: python skrip/latih_enid.py"}
KUNCI = {ARAH[0]: "english", ARAH[1]: "indonesian"}
CONTOH = ["Saya membeli buku merah.", "Kemarin kami menonton film.", "Budi sedang makan roti.",
          "Mereka tidak akan datang.", "Kemarin rumah itu dibangun oleh ayah saya.",
          "Anak-anak itu belajar setiap hari.", "Dia adalah seorang guru."]
CONTOH_EN = ["I bought a red book.", "She is eating bread.", "The house was built by my father."]

TAG_INFO = {                                    # label ICON (masukan Indonesia)
    "NNO": "nomina", "NNP": "nama diri", "PRN": "pronomina", "PRK": "klitika", "ADJ": "adjektiva",
    "ADV": "adverbia", "VBT": "verba transitif", "VBI": "verba intransitif", "VBP": "verba pasif",
    "VBL": "verba kopula", "NUM": "numeralia", "KUA": "kuantor", "ART": "artikel/penunjuk",
    "PPO": "preposisi", "CCN": "konjungsi koordinatif", "CSN": "konjungsi subordinatif",
    "TAME": "penanda kala/aspek/modal", "NEG": "negasi", "PRR": "pronomina relatif", "PAR": "partikel",
    "PUN": "tanda baca", "SYM": "simbol", "INT": "interjeksi", "PRI": "pronomina interogatif",
}


TAG_INFO_EN = {                                 # label Penn Treebank (masukan Inggris)
    "NN": "nomina tunggal", "NNS": "nomina jamak", "NNP": "nama diri", "NNPS": "nama diri jamak",
    "PRP": "pronomina", "PRP$": "pronomina milik", "JJ": "adjektiva", "JJR": "adjektiva komparatif",
    "JJS": "adjektiva superlatif", "RB": "adverbia", "RBR": "adverbia komparatif", "RBS": "adverbia superlatif",
    "RP": "partikel", "VB": "verba dasar", "VBD": "verba lampau", "VBG": "verba -ing", "VBN": "verba partisip lampau",
    "VBP": "verba kini", "VBZ": "verba kini (orang ketiga)", "MD": "modal", "DT": "artikel/penunjuk",
    "PDT": "pradeterminer", "IN": "preposisi/konjungsi", "TO": "to", "CC": "konjungsi koordinatif", "CD": "numeralia",
    "WP": "kata tanya", "WP$": "kata tanya milik", "WRB": "kata tanya adverbia", "WDT": "kata tanya penentu",
    "EX": "there (keberadaan)", "POS": "penanda milik", "UH": "interjeksi", "FW": "kata asing",
}


@st.cache_resource(show_spinner="Memuat model ...")
def muat_model(arah):
    with open(MODEL[arah], "rb") as f:
        model = pickle.load(f)
    return model.muat_besar() if arah == ARAH[1] else model


def tampilkan(res, arah):
    """Render hasil satu kalimat (dipakai sesudah tombol ditekan)."""
    for w in res.get("warnings", []):
        st.warning(w)
    if not res.get("ok"):
        return
    st.subheader("Hasil terjemahan")
    st.success(res[KUNCI[arah]])
    st.caption("Waktu proses: %.0f ms%s" % (res["ms"], " | kala terdeteksi: %s" % res["tense"] if res.get("tense") else ""))
    if res.get("jalur") == "gabungan":
        st.caption("Jalur: gabungan parsing + tabel frasa. Hasil parsing saja: %s" % res["english_aturan"])
    elif res.get("jalur") == "parsing":
        st.caption("Jalur: parsing (pola kalimat inti)")
    if res.get("fallback"):
        st.info("Pohon sintaksis tidak ditemukan; terjemahan memakai urutan kata asli (cadangan).")
    info = TAG_INFO if arah == ARAH[0] else TAG_INFO_EN
    st.subheader("Token dan label kelas kata")
    st.table([{"No": i + 1, "Token": w, "Label": t, "Keterangan": info.get(t, "")}
              for i, (w, t) in enumerate(zip(res["tokens"], res["tags"]))])
    st.subheader("Pohon sintaksis terpilih")
    if res.get("tree") is not None:
        st.code(res["tree"].pformat(margin=70), language="text")
        st.write("Peluang pohon: `%.3e`" % res["tree_prob"])
    else:
        st.write("Tidak ada pohon untuk kalimat ini.")


def tampilkan_skor(acuan, hasil):
    m, h, r = word_prf(acuan, hasil)
    c1, c2, c3 = st.columns(3)
    c1.metric("F1 kata", "%.1f%%" % (100 * prf(m, h - m, r - m)[2]))
    c2.metric("BLEU", "%.1f" % corpus_bleu([acuan], [hasil]))
    c3.metric("chrF", "%.1f" % chrf([acuan], [hasil]))


# -- aksi tombol: hasil disimpan di session_state agar tidak hilang saat kolom acuan diisi ------------
def terjemahkan():
    s = st.session_state
    teks = s.masukan
    s.hasil = (s.arah, teks, muat_model(s.arah).translate(teks) if teks.strip() else None)


def ganti_arah():
    """Seperti Google Terjemahan: hasil arah lama menjadi masukan arah baru, lalu diterjemahkan balik."""
    s = st.session_state
    lama = s.pop("hasil", None)
    s.acuan, s.contoh = "", ""
    if lama and lama[1] == s.masukan and lama[2] and lama[2].get("ok") and os.path.exists(MODEL[s.arah]):
        s.masukan = lama[2][KUNCI[lama[0]]]
        terjemahkan()


def tukar():
    st.session_state.arah = ARAH[1] if st.session_state.arah == ARAH[0] else ARAH[0]
    ganti_arah()


def pakai_contoh():
    if st.session_state.contoh:
        st.session_state.masukan = st.session_state.contoh


def main():
    st.set_page_config(page_title="Penerjemah ID ↔ EN (Probabilistic Parsing)", page_icon="🌐", layout="centered")
    st.title("Penerjemah Indonesia ↔ Inggris")
    arah = st.radio("Arah terjemahan", ARAH, horizontal=True, key="arah", on_change=ganti_arah)
    st.button("⇄ Tukar bahasa", on_click=tukar, key="tukar")
    ke_en = arah == ARAH[0]
    st.caption("Probabilistic parsing: HMM-Viterbi, PCFG + Probabilistic CYK, transfer struktur, IBM Model 1, bigram"
               + (", tabel frasa" if ke_en else ""))
    if not os.path.exists(MODEL[arah]):
        st.error("Model arah ini belum ada: %s. %s" % (os.path.relpath(MODEL[arah], HERE), CARA_BUAT[arah]))
        st.stop()

    st.selectbox("Contoh kalimat (opsional)", [""] + (CONTOH if ke_en else CONTOH_EN), key="contoh", on_change=pakai_contoh)
    teks = st.text_area("Kalimat bahasa %s (maksimal 15 kata)" % ("Indonesia" if ke_en else "Inggris"), key="masukan", height=90)
    acuan = st.text_input("Terjemahan acuan (opsional, untuk menghitung skor)", key="acuan")
    st.button("Terjemahkan", type="primary", key="tombol", on_click=terjemahkan)

    hasil = st.session_state.get("hasil")
    if not hasil or hasil[:2] != (arah, teks):      # belum ditekan, atau teksnya sudah berubah
        return
    res = hasil[2]
    if res is None:
        st.warning("Masukan kosong. Ketik satu kalimat bahasa %s." % ("Indonesia" if ke_en else "Inggris"))
        return
    tampilkan(res, arah)
    if res.get("ok") and acuan.strip():
        tampilkan_skor(acuan, res[KUNCI[arah]])


if __name__ == "__main__":
    main()
