# -*- coding: utf-8 -*-
"""
setel_bobot.py -- penyetelan bobot log-linear tabel frasa (MERT dengan pencarian acak) pada 1.600 kalimat DEV
(1.000 Tatoeba, 300 berita, 300 wiki). Sasaran: 2/3 BLEU Tatoeba + 1/3 BLEU ragam formal.
Bobot "hilang" dan "tambah" dibatasi paling tinggi BATAS supaya kata isi tidak mudah dibuang atau ditambah.

  python skrip/setel_bobot.py [putaran]      -> menulis data/bobot_frasa.json
Data uji tidak pernah dibaca oleh skrip ini.
"""
import json
import math
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mt_core import _ngrams
from mt_frasa import DEFAULT_W, FEATURES, Decoder, tok_en


def statistik(h, r):
    o = [len(h), len(r)]
    for n in range(1, 5):
        a, b = _ngrams(h, n), _ngrams(r, n)
        o += [sum((a & b).values()), max(len(h) - n + 1, 0)]
    return o


def bleu(s):
    if min(s[2], s[4], s[6], s[8]) == 0:
        return 0.0
    return 100 * min(1, math.exp(1 - s[1] / s[0])) * math.exp(sum(math.log(s[2 + 2 * i] / s[3 + 2 * i]) for i in range(4)) / 4)


BATAS, N_TATOEBA = -1.0, 1000


def sasaran(S):
    return (2 * bleu(S[:N_TATOEBA].sum(0)) + bleu(S[N_TATOEBA:].sum(0))) / 3


def setel(pt, lm, X, Y, putaran=4, detik=9):
    rnd, w, best = np.random.RandomState(5), dict(DEFAULT_W, hilang=BATAS, tambah=BATAS), (-1, None)
    pool = [{} for _ in X]
    for it in range(putaran + 1):
        dec = Decoder(pt, lm, w, beam=30)
        nb = [[(h, F, statistik(h, y)) for _, h, F in dec.decode(x, 60)] for x, y in zip(X, Y)]
        cur = sasaran(np.array([c[0][2] for c in nb]))
        print("  putaran %d: BLEU dev %.2f" % (it, cur), flush=True)
        if cur > best[0]:
            best = (cur, dict(w))
        if it == putaran:
            break
        for P, c in zip(pool, nb):
            for h, F, s in c:
                P[tuple(h)] = (F, s)
        M = max(map(len, pool))
        FT, ST, mask = np.zeros((len(X), M, len(FEATURES))), np.zeros((len(X), M, 10)), np.full((len(X), M), -1e9)
        for i, P in enumerate(pool):
            for j, (F, s) in enumerate(P.values()):
                FT[i, j], ST[i, j], mask[i, j] = F, s, 0
        I = np.arange(len(X))
        nilai = lambda v: sasaran(ST[I, (FT @ v + mask).argmax(1)])
        v0 = np.array([w[k] for k in FEATURES])
        top, skala, t = (nilai(v0), v0), .5, time.time()
        while time.time() - t < detik:
            v = top[1].copy()
            k = rnd.choice(len(v), rnd.randint(1, 4), replace=False)
            v[k] += rnd.randn(len(k)) * skala * np.maximum(.3, abs(v[k]))
            v /= max(v[4], .05)
            if v[7] > 0 or v[8] > 0 or max(v[10], v[11]) > BATAS:
                continue
            b = nilai(v) - .02 * np.abs(v - v0).sum()          # regularisasi ringan
            if b > top[0]:
                top = (b, v)
            skala = max(.08, skala * .9995)
        w = {k: float(x) for k, x in zip(FEATURES, top[1])}
    return best[1]


if __name__ == "__main__":
    putaran = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    m = pickle.load(open("model/model_penerjemah.pkl", "rb"))
    rows = [l.rstrip("\n").split("\t")[1:] for n in ("dev_tatoeba_500", "dev2_tatoeba_500", "dev_berita_300", "dev_wiki_300")
            for l in list(open("data/%s.tsv" % n, encoding="utf-8"))[1:]]
    Y = [tok_en(y) for _, y in rows]
    hasil = {}
    for nama, dec, X in (("A", m.dec_a, [m.source_tokens(x) for x, _ in rows]),
                         ("B", m.dec_b, [tok_en(m.base.translate(x)["english"]) for x, _ in rows])):
        print("sistem", nama)
        hasil[nama] = setel(dec.pt, m.lm, X, Y, putaran)
    json.dump(hasil, open("data/bobot_frasa.json", "w"), indent=1)
