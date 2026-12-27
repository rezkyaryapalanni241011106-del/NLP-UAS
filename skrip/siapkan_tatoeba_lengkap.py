# -*- coding: utf-8 -*-
"""
siapkan_tatoeba_lengkap.py -- data Tatoeba lengkap (ekspor langsung tatoeba.org, CC BY 2.0 FR).

Berkas yang dihasilkan (sudah disertakan di folder data; ekspor Tatoeba berubah tiap minggu sehingga
menjalankan ulang skrip ini di lain waktu menghasilkan data yang sedikit berbeda):
  data/asli/tatoeba_latih.tsv        pasangan latih (OPUS + ekspor langsung), tanpa kalimat dev/uji
  data/dev2_tatoeba_500.tsv          dev kedua
  data/uji_tatoeba_baru_1000.tsv     uji baru: tidak pernah ada di data versi sebelumnya
  data/asli/tatoeba_en_lm.txt.gz     500.000 kalimat Inggris (token) untuk model bahasa, tanpa acuan dev/uji
  data/asli/kapital_en.json          bentuk huruf kapital (tom -> Tom)
"""
import bz2
import gzip
import itertools
import json
import os
import random
import sys
import urllib.request
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mt_core import basic_tokenize, is_punct, normalize_text
from mt_frasa import build_casing, tok_en
import siapkan_tatoeba

URL = "https://downloads.tatoeba.org/exports/per_language/"
BERKAS = {"links": "ind/ind-eng_links.tsv.bz2", "ind": "ind/ind_sentences.tsv.bz2", "eng": "eng/eng_sentences.tsv.bz2"}


def kata(s):
    return [w for w in basic_tokenize(s) if not is_punct(w)]


def kunci(s):
    return " ".join(kata(s)).lower()


def baca_tsv(p, kepala=False):
    with open(p, encoding="utf-8") as f:
        return [l.rstrip("\n").split("\t") for l in f][1 if kepala else 0:]


def siapkan(outdir="data", unduhan=None):
    d = lambda *p: os.path.join(outdir, *p)
    unduhan = unduhan or d("asli", "unduhan")
    os.makedirs(unduhan, exist_ok=True)
    path = {k: os.path.join(unduhan, k + ".bz2") for k in BERKAS}
    for k, u in BERKAS.items():
        if not os.path.exists(path[k]):
            urllib.request.urlretrieve(URL + u, path[k])
    opus = d("asli", "tatoeba_latih_opus.tsv")
    if not os.path.exists(opus):
        siapkan_tatoeba.siapkan(outdir)
        os.replace(d("asli", "tatoeba_latih.tsv"), opus)
    links = [tuple(l.split()) for l in bz2.open(path["links"], "rt")]

    def muat(p, ids):
        rows = (l.rstrip("\n").split("\t") for l in bz2.open(p, "rt", encoding="utf-8"))
        return {r[0]: normalize_text(r[2]).replace("\t", " ") for r in rows if r[0] in ids}

    ind, eng = muat(path["ind"], {a for a, _ in links}), muat(path["eng"], {b for _, b in links})
    by = defaultdict(list)

    def tambah(x, y):
        a, b = len(kata(x)), len(kata(y))
        if a and b and max(a, b) <= 15 and max(a, b) / min(a, b) <= 2.5 and y not in by[x]:
            by[x].append(y)

    lama = [r[1:] for n in ("uji", "dev") for r in baca_tsv(d("%s_tatoeba_500.tsv" % n), True)]
    for x, y in lama + baca_tsv(opus):
        tambah(x, y)
    seen, seen_en = {kunci(x) for x in by}, {kunci(y) for v in by.values() for y in v}
    for a, b in links:
        if a in ind and b in eng:
            tambah(ind[a], eng[b])
    by = {x: v for x, v in by.items() if v}
    par = {}

    def find(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for x, ys in by.items():
        for y in ys:
            par[find("i" + kunci(x))] = find("e" + kunci(y))
    grup = defaultdict(list)
    for x in by:
        grup[find("i" + kunci(x))].append(x)
    tahan = {find("i" + kunci(x)) for x, _ in lama}
    baru = sorted(g for g, xs in grup.items() if g not in tahan and all(kunci(x) not in seen for x in xs)
                  and all(kunci(y) not in seen_en for x in xs for y in by[x]))
    random.Random(4242).shuffle(baru)
    uji, dev = baru[:1000], baru[1000:1500]
    tahan |= set(uji) | set(dev)
    acuan = {y for _, y in lama}
    for nama, gs, awalan in (("uji_tatoeba_baru_1000.tsv", uji, "TB"), ("dev2_tatoeba_500.tsv", dev, "TE")):
        with open(d(nama), "w", encoding="utf-8") as f:
            f.write("id\tindonesia\tacuan_inggris\n")
            for i, g in enumerate(gs, 1):
                x = grup[g][0]
                acuan.add(by[x][0])
                f.write("%s%04d\t%s\t%s\n" % (awalan, i, x, by[x][0]))
    with open(d("asli", "tatoeba_latih.tsv"), "w", encoding="utf-8") as f:
        for g in sorted(grup):
            if g not in tahan:
                for x in grup[g]:
                    for y in by[x]:
                        f.write("%s\t%s\n" % (x, y))
    # kalimat Inggris untuk model bahasa
    k = lambda t: " ".join(w for w in t if w[0].isalnum())
    larang, en = {k(tok_en(y)) for y in acuan}, []
    baris = lambda: (l.rstrip("\n").split("\t")[2] for l in bz2.open(path["eng"], "rt", encoding="utf-8"))
    for s in baris():
        t = tok_en(s)
        if 1 < len(t) <= 20 and k(t) not in larang:
            en.append(t)
    random.Random(7).shuffle(en)
    with gzip.open(d("asli", "tatoeba_en_lm.txt.gz"), "wt", encoding="utf-8") as f:
        f.writelines(" ".join(t) + "\n" for t in en[:500000])
    with open(d("asli", "kapital_en.json"), "w", encoding="utf-8") as f:
        json.dump(build_casing(itertools.islice(baris(), 0, None, 8)), f, ensure_ascii=False)


if __name__ == "__main__":
    siapkan(*sys.argv[1:])
