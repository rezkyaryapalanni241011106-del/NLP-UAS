"""Data uji utama sesuai proposal (3.3, 3.8, 3.9): 200 pasang Tatoeba dan lembar verifikasinya.

Diambil acak (seed tetap) dari data/uji_tatoeba_baru_1000.tsv, yang tidak pernah dilatih maupun dipakai menyetel.
Penyaringnya hanya batasan masalah proposal (1.4), tanpa melihat hasil model:
  * paling banyak 15 kata,
  * satu kalimat yang berakhir titik (bukan pertanyaan atau seruan),
  * tanpa ejaan tidak baku (daftar BAKU di data/kamus_tambahan.tsv),
  * kalimat Indonesianya tidak ganda.
Kalimat perintah dan kalimat majemuk tidak bisa disaring otomatis, jadi masih bisa ada.

  data/uji_proposal_200.tsv      hanya dibuat bila belum ada, supaya set ujinya tidak berubah
  data/pembagian_verifikasi.csv  20 kalimat per anggota; tidak ditimpa bila sudah ada isinya

  python skrip/siapkan_uji_proposal.py
"""
import csv
import os
import random
import re
import sys

KOLOM = ["anggota", "id_uji", "indonesia", "acuan_inggris", "acuan_benar(ya/tidak)", "catatan_koreksi"]


def baca_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def kata(s):
    return re.findall(r"\w+(?:[-'’]\w+)*", s.lower())


def memenuhi(s, tidak_baku):
    s, w = s.strip(), kata(s)
    return 0 < len(w) <= 15 and s.endswith(".") and not re.search(r"[.!?…]", s[:-1]) and not tidak_baku & set(w)


def pilih(data, n, seed):
    with open(os.path.join(data, "kamus_tambahan.tsv"), encoding="utf-8") as f:
        kolom = [l.rstrip("\n").split("\t") for l in f if not l.startswith("#")]
    tidak_baku = {k[0].strip().lower() for k in kolom if len(k) > 2 and k[2].strip() == "BAKU"}
    calon, ada = [], set()
    for r in baca_tsv(os.path.join(data, "uji_tatoeba_baru_1000.tsv")):
        k = " ".join(kata(r["indonesia"]))
        if k not in ada and memenuhi(r["indonesia"], tidak_baku):
            ada.add(k)
            calon.append(r)
    print("calon kalimat uji: %d, diambil %d" % (len(calon), n))
    return random.Random(seed).sample(calon, n)


def tulis_verifikasi(path, uji, anggota=10):
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            lama = list(csv.DictReader(f))
        if any((r.get(k) or "").strip() for r in lama for k in KOLOM[4:]):
            print(path, "sudah berisi verifikasi, tidak ditimpa")
            return
    per = len(uji) // anggota
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(KOLOM)
        for i, r in enumerate(uji):
            w.writerow(["Anggota %d" % (i // per + 1), r["id"], r["indonesia"], r["acuan_inggris"], "", ""])


def siapkan(data="data", n=200, seed=2026):
    path = os.path.join(data, "uji_proposal_200.tsv")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("id\tindonesia\tacuan_inggris\tid_asal\n")
            for i, r in enumerate(pilih(data, n, seed), 1):
                f.write("P%03d\t%s\t%s\t%s\n" % (i, r["indonesia"], r["acuan_inggris"], r["id"]))
    uji = baca_tsv(path)
    tulis_verifikasi(os.path.join(data, "pembagian_verifikasi.csv"), uji)
    return uji


if __name__ == "__main__":
    print(len(siapkan(sys.argv[1] if len(sys.argv) > 1 else "data")), "kalimat uji")
