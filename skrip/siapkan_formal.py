# -*- coding: utf-8 -*-
"""
siapkan_formal.py -- data ragam berita dan ensiklopedia di luar Tatoeba.

Sumber (OPUS; sitasi: J. Tiedemann, 2012, LREC):
  GlobalVoices v2018q4 (berita)          wikimedia v20230407 (Wikipedia, CC BY-SA 4.0)
  ALT 2019-12-06 (NICT, berita Wikinews, CC BY 4.0) -> HANYA untuk data uji, tidak pernah dilatih

Hasil:
  data/asli/formal_latih.tsv.gz    indonesia, inggris, dipakai_B (1 = ikut melatih tabel frasa B)
  data/asli/formal_en_lm.txt.gz    kalimat Inggris (token) untuk model bahasa
  data/dev_berita_300.tsv, data/dev_wiki_300.tsv                          untuk penyetelan
  data/uji_berita_305.tsv, data/uji_wiki_500.tsv, data/uji_alt_400.tsv    data uji terkunci

Dev/uji berita dan wiki diambil dari blok akhir berkas, sehingga satu artikel tidak terbagi ke latih dan uji.
Penyaring keselarasan memakai kamus dan tabel frasa model yang ada (argumen kedua); model berbeda memberi hasil sedikit berbeda.

  python skrip/siapkan_formal.py [folder_unduhan] [model.pkl]
"""
import glob
import gzip
import os
import pickle
import random
import re
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mt_core import basic_tokenize, is_punct, normalize_text
from mt_frasa import tok_en

OPUS = "https://object.pouta.csc.fi/OPUS-"
SUMBER = {"dl_gv": OPUS + "GlobalVoices/v2018q4/moses/en-id.txt.zip", "dl_wm": OPUS + "wikimedia/v20230407/moses/en-id.txt.zip",
          "dl_alt": "https://www2.nict.go.jp/astrec-att/member/mutiyama/ALT/ALT-Parallel-Corpus-20191206.zip"}
BURUK = re.compile(r"diakses|diarsipkan|archived|\(dalam bahasa|\(in [A-Z]\w+\)|retrieved|isbn|doi|pmid|https?:|www\.|↑|[{}<>=|\\_^~*#@≤≥]"
                   r"|\bhlm\b|\bpp?\.|\bvol\.", re.I)
AKHIR = re.compile(r'[.!?]"?$')


def kata(s):
    return [w.lower() for w in basic_tokenize(s) if not is_punct(w)]


def kunci(s):
    return " ".join(kata(s))


def kunci_en(t):
    return " ".join(w for w in t if w[0].isalnum())


def cakupan(x, ys, tabel, kamus):
    """Bagian kata Indonesia yang punya padanan di kalimat Inggris."""
    a, ok, y = kata(x), 0, set(ys)
    akar = {w[:5] for w in y}
    for w in a:
        c = {t for e, _ in tabel.get((w,), ())[:8] for t in e} | {t for e, _ in kamus.get(w, ())[:6] for t in e.split()}
        ok += w in y or bool(c & y) or any(t[:5] in akar for t in c if len(t) > 4) or (w[:5] in akar and len(w) > 4)
    return ok / max(1, len(a))


def saring(folder, nama, tabel, kamus):
    A, B = (open(os.path.join(folder, nama + ext), encoding="utf-8").read().split("\n") for ext in (".id", ".en"))
    seen, out = set(), []
    for i, (a, b) in enumerate(zip(A, B)):
        a, b = normalize_text(a).replace("\t", " "), normalize_text(b).replace("\t", " ")
        if BURUK.search(a) or BURUK.search(b):
            continue
        x, y = kata(a), kata(b)
        k = (" ".join(x), " ".join(y))
        if not (3 <= len(x) <= 25 and 3 <= len(y) <= 25) or max(len(x), len(y)) / min(len(x), len(y)) > 2 or k[0] == k[1] or k in seen:
            continue
        if sum(c.isalpha() or c == " " for c in a) / len(a) < .85 or sorted(re.findall(r"\d+", a)) != sorted(re.findall(r"\d+", b)):
            continue
        c = cakupan(a, tok_en(b), tabel, kamus)
        if c >= .3:
            seen.add(k)
            out.append((i, a, b, c, max(len(x), len(y))))
    return out, len(A)


def tulis(path, awalan, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("id\tindonesia\tacuan_inggris\n")
        f.writelines("%s%03d\t%s\t%s\n" % (awalan, i, a, b) for i, (a, b) in enumerate(rows, 1))


def baca(path):
    return [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8")]


def siapkan(unduhan="data/asli/unduhan_formal", model="model/model_penerjemah.pkl", d="data"):
    for sub, url in SUMBER.items():
        p = os.path.join(unduhan, sub)
        if not glob.glob(p + "/**/*.id", recursive=True) and not glob.glob(p + "/**/data_id.txt", recursive=True):
            os.makedirs(p, exist_ok=True)
            urllib.request.urlretrieve(url, p + "/arsip.zip")
            zipfile.ZipFile(p + "/arsip.zip").extractall(p)
    m = pickle.load(open(model, "rb"))
    tabel, kamus = m.dec_a.pt.table, m.dic.entries
    random.seed(77)
    latih = {}
    for sub, berkas, nm, bagian, uji in (("dl_gv", "GlobalVoices.en-id", "berita", .15, "uji_berita_305"),
                                         ("dl_wm", "wikimedia.en-id", "wiki", .05, "uji_wiki_500")):
        R, N = saring(os.path.join(unduhan, sub), berkas, tabel, kamus)
        cut, mid = N * (1 - bagian), N * (1 - bagian / 2)
        ok = lambda r: r[4] <= 15 and AKHIR.search(r[1]) and AKHIR.search(r[2]) and r[1][0].isupper()
        dv, ts = [r for r in R if cut <= r[0] < mid and ok(r)], [r for r in R if r[0] >= mid and ok(r)]
        dv, ts = random.sample(dv, min(300, len(dv))), random.sample(ts, min(500, len(ts)))
        tulis("%s/dev_%s_300.tsv" % (d, nm), "D" + nm[0].upper(), [r[1:3] for r in dv])
        tulis("%s/%s.tsv" % (d, uji), "U" + nm[0].upper(), [r[1:3] for r in ts])
        ki, ke = {kunci(r[1]) for r in dv + ts}, {kunci(r[2]) for r in dv + ts}
        latih[nm] = [r for r in R if r[0] < cut and kunci(r[1]) not in ki and kunci(r[2]) not in ke]
    HI, HE, acuan = set(), set(), set()
    for f in glob.glob(d + "/uji_*.tsv") + glob.glob(d + "/dev*_*.tsv"):
        if "uji_alt" not in f:
            for q in baca(f)[1:]:
                HI.add(kunci(q[1])); HE.add(kunci(q[2])); acuan.add(kunci_en(tok_en(q[2])))
    latih = {k: [r for r in v if kunci(r[1]) not in HI and kunci(r[2]) not in HE] for k, v in latih.items()}
    # ALT: kalimat pendek saja, seluruhnya untuk uji
    alt = {}
    for l in ("id", "en"):
        p = glob.glob(os.path.join(unduhan, "dl_alt", "**", "data_%s.txt" % l), recursive=True)[0]
        alt[l] = dict(x.rstrip("\n").split("\t", 1) for x in open(p, encoding="utf-8") if "\t" in x)
    n, rapi = lambda s: len(re.findall(r"\w+", s)), lambda s: re.sub(r"\s+", " ", s).strip()
    Q = sorted({(rapi(a), rapi(alt["en"][i])) for i, a in alt["id"].items() if i in alt["en"] and 4 <= n(a) <= 15
                and 4 <= n(alt["en"][i]) <= 15 and AKHIR.search(a.strip()) and AKHIR.search(alt["en"][i].strip())})
    random.seed(9)
    tulis(d + "/uji_alt_400.tsv", "AL", random.sample(Q, min(400, len(Q))))
    # pasangan latih
    berita = [r for r in latih["berita"] if r[3] >= .5]
    wiki = [r for r in latih["wiki"] if r[3] >= .6 and r[4] <= 18]
    random.Random(5).shuffle(wiki)
    wiki = wiki[:60000]
    b = {r[1] for r in berita if r[4] <= 15} | {r[1] for r in [w for w in wiki if w[4] <= 12][:8000]}
    b |= {q[0] for f in ("asli/tatoeba_latih", "korpus_paralel_latih") for q in baca("%s/%s.tsv" % (d, f))}
    b |= {q[1] for f in glob.glob(d + "/dev*_*.tsv") for q in baca(f)[1:]}                 # sudah diterjemahkan juga
    with gzip.open(d + "/asli/formal_latih.tsv.gz", "wt", encoding="utf-8") as f:
        f.writelines("%s\t%s\t%d\t%s\n" % (r[1], r[2], r[1] in b, nm) for nm, v in (("berita", berita), ("wiki", wiki)) for r in v)
    with gzip.open(d + "/asli/formal_en_lm.txt.gz", "wt", encoding="utf-8") as f:
        for r in berita + latih["wiki"]:
            t = tok_en(r[2])
            if kunci_en(t) not in acuan:
                f.write(" ".join(t) + "\n")
    print("latih: berita %d, wiki %d" % (len(berita), len(wiki)))


if __name__ == "__main__":
    siapkan(*sys.argv[1:])
