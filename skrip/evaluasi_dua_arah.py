"""Mengukur akurasi kedua arah pada berkas uji. Jalankan: python skrip/evaluasi_dua_arah.py"""
import csv, os, pickle, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mt_core import corpus_bleu, chrf, word_prf, prf
from mt_enid import ROOT, perluas_kamus

def skor(refs, hyps):
    tp = h = r = 0
    for a, b in zip(refs, hyps):
        m, x, y = word_prf(a, b); tp += m; h += x; r += y
    exact = sum(a.lower().strip() == b.lower().strip() for a, b in zip(refs, hyps)) / len(refs)
    return "kalimat persis %.1f%% | F1 kata %.1f%% | BLEU %.1f | chrF %.1f" % (
        100 * exact, 100 * prf(tp, h - tp, r - tp)[2], corpus_bleu(refs, hyps), chrf(refs, hyps))

iden = pickle.load(open(ROOT + "/model/model_penerjemah.pkl", "rb"))
enid = pickle.load(open(ROOT + "/model/model_enid.pkl", "rb")).muat_besar()
for nama, m in (("asli", None), ("kamus diperluas", 1)):
    if m:
        perluas_kamus(iden)
    for f in ("uji_terjemahan_200", "uji_buta_300", "uji_natural_45"):
        rows = list(csv.DictReader(open(ROOT + "/data/%s.tsv" % f, encoding="utf-8"), delimiter="\t", quoting=3))
        print("ID->EN", nama, f, skor([x["acuan_inggris"] for x in rows],
                                       [iden.translate(x["indonesia"])["english"] for x in rows]))
        if m:
            out = [enid.translate(x["acuan_inggris"])["indonesian"] for x in rows]
            print("EN->ID", f, skor([x["indonesia"] for x in rows], out))
