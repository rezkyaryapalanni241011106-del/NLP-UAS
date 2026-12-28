# -*- coding: utf-8 -*-
"""
evaluasi_parser.py -- PARSEVAL parser terpasang pada seluruh test.txt ICON (proposal 3.8).

Melaporkan 1.000 kalimat, dengan <= 15 kata dan > 15 kata terpisah, memakai label asli dan
label hasil tagger. Metriknya sama dengan notebook bagian 8. Hanya membaca model dan data.

Jalankan:   python skrip/evaluasi_parser.py [jumlah_proses]
"""
import multiprocessing as mp
import os
import pickle
import sys
import time

from nltk import Tree

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(AKAR, "src"))
from mt_core import parseval, prf  # noqa: E402

PARSER = TAGGER = None


def muat(antrean_model):
    global PARSER, TAGGER
    TAGGER, PARSER = pickle.loads(antrean_model)


def nilai(baris):
    """Satu kalimat -> [(kelompok, label, tp, fp, fn, ada pohon, sama persis, detik)]."""
    t = Tree.fromstring(baris)
    pos = t.pos()
    n = sum(1 for _, p in pos if p != "PUN")          # panjang tanpa tanda baca, seperti notebook
    hasil = []
    for label, tags in (("asli", [p for _, p in pos]), ("tagger", TAGGER.tag([w for w, _ in pos]))):
        s = time.perf_counter()
        pohon, _ = PARSER.parse(tags)
        dt = time.perf_counter() - s
        tp, fp, fn = parseval(t, pohon)
        hasil.append((n, label, tp, fp, fn, pohon is not None, pohon is not None and fp == 0 and fn == 0, dt))
    return hasil


def main():
    proses = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) // 2)
    with open(os.path.join(AKAR, "model", "model_penerjemah.pkl"), "rb") as f:
        m = pickle.load(f)
    isi = pickle.dumps((m.base.tagger, m.base.parser))
    del m
    with open(os.path.join(AKAR, "data", "icon", "test.txt"), encoding="utf-8") as f:
        baris = [l for l in f if l.strip()]
    t0 = time.time()
    with mp.get_context("spawn").Pool(proses, muat, (isi,)) as pool:
        semua = [h for hs in pool.imap_unordered(nilai, baris) for h in hs]
    print("%d kalimat, %d proses, %.0f detik" % (len(baris), proses, time.time() - t0))
    print("kata terbanyak dalam satu kalimat:", max(h[0] for h in semua))
    print("| Kalimat | Label | n | TP | FP | FN | P | R | F1 | Dapat pohon | Sama persis | rata2 ms | maks ms |")
    print("|---|---|" + "---:|" * 11)
    for nama, syarat in (("<= 15 kata", lambda n: n <= 15), ("> 15 kata", lambda n: n > 15), ("semua", lambda n: True)):
        for label in ("asli", "tagger"):
            r = [h for h in semua if h[1] == label and syarat(h[0])]
            tp, fp, fn, ok, ex = (sum(h[i] for h in r) for i in range(2, 7))
            p, q, f1 = prf(tp, fp, fn)
            ms = [1000 * h[7] for h in r]
            print("| %s | %s | %d | %d | %d | %d | %.3f | %.3f | %.3f | %d (%.1f%%) | %d (%.1f%%) | %.0f | %.0f |" % (
                nama, label, len(r), tp, fp, fn, p, q, f1, ok, 100 * ok / len(r), ex, 100 * ex / len(r),
                sum(ms) / len(ms), max(ms)))


if __name__ == "__main__":
    main()
