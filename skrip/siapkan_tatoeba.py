# -*- coding: utf-8 -*-
"""
siapkan_tatoeba.py -- unduh Tatoeba en-id (OPUS v2023-04-12, CC BY 2.0 FR) dan bagi menjadi latih/dev/uji.

Keluaran: data/asli/tatoeba_latih.tsv, data/dev_tatoeba_500.tsv, data/uji_tatoeba_500.tsv
Kalimat yang sama (sisi Indonesia ATAU Inggris) selalu jatuh ke bagian yang sama, sehingga tidak ada
kalimat uji yang bocor ke data latih. Data uji hanya untuk pengukuran akhir; penyetelan memakai data dev.
"""
import io
import os
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mt_core import basic_tokenize, is_punct, normalize_text

URL = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/en-id.txt.zip"


def kata(s):
    return [w for w in basic_tokenize(s) if not is_punct(w)]


def siapkan(outdir="data", seed=2026, n_uji=500, n_dev=500, maks_kata=15, zip_path=None):
    raw = open(zip_path, "rb").read() if zip_path else urllib.request.urlopen(URL, timeout=120).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    ids = z.read("Tatoeba.en-id.id").decode("utf-8").split("\n")
    ens = z.read("Tatoeba.en-id.en").decode("utf-8").split("\n")
    assert len(ids) == len(ens)
    by = defaultdict(list)
    for x, y in zip(ids, ens):
        x, y = normalize_text(x).replace("\t", " "), normalize_text(y).replace("\t", " ")
        a, b = len(kata(x)), len(kata(y))
        if not a or not b or max(a, b) > maks_kata or max(a, b) / min(a, b) > 2.5:
            continue
        if y not in by[x]:
            by[x].append(y)
    # kelompokkan kalimat yang berbagi sisi Indonesia atau Inggris (union-find)
    key, par = lambda s: " ".join(kata(s)).lower(), {}

    def find(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for x, ys in by.items():
        for y in ys:
            par[find("i" + key(x))] = find("e" + key(y))
    groups = defaultdict(list)
    for x in by:
        groups[find("i" + key(x))].append(x)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    uji, dev, latih = [], [], []
    for g in order:
        if len(uji) < n_uji: uji.append(groups[g][0])
        elif len(dev) < n_dev: dev.append(groups[g][0])
        else: latih += groups[g]
    os.makedirs(os.path.join(outdir, "asli"), exist_ok=True)
    for nama, isi, awalan in (("uji_tatoeba_500.tsv", uji, "TT"), ("dev_tatoeba_500.tsv", dev, "TD")):
        with open(os.path.join(outdir, nama), "w", encoding="utf-8") as f:
            f.write("id\tindonesia\tacuan_inggris\n")
            for i, x in enumerate(isi, 1):
                f.write("%s%03d\t%s\t%s\n" % (awalan, i, x, by[x][0]))
    with open(os.path.join(outdir, "asli", "tatoeba_latih.tsv"), "w", encoding="utf-8") as f:
        for x in latih:
            for y in by[x]:
                f.write("%s\t%s\n" % (x, y))
    return len(latih), len(dev), len(uji)


if __name__ == "__main__":
    print(siapkan(sys.argv[1] if len(sys.argv) > 1 else "data"))
