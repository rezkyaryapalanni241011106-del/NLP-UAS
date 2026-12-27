# -*- coding: utf-8 -*-
"""
mt_eval.py -- pembantu evaluasi dan pengujian.

  * clean_ptb          : membersihkan pohon Penn Treebank (buang -NONE-, label fungsi)
  * evaluate_translation: precision/recall/F1 kata, BLEU, chrF, waktu, klasifikasi kesalahan
  * classify_error     : salah label / salah struktur / salah pilihan kata / kata tidak dikenal
  * run_scenarios      : uji fungsi (black box) aplikasi dari berkas skenario JSON
"""
import json
import re
import time
from collections import Counter

from nltk import Tree

from mt_core import chrf, corpus_bleu, is_punct, word_prf, prf


# ----------------------------------------------------------------------------
# Penn Treebank
# ----------------------------------------------------------------------------
def clean_ptb(tree):
    """Buang simpul kosong (-NONE-), label fungsi (NP-SBJ -> NP), dan indeks koreferensi."""
    def lab(l):
        if l.startswith("-") and l.endswith("-"):      # -LRB-, -RRB-
            return l
        return re.split(r"[-=]", l)[0] or l

    def rec(node):
        if not isinstance(node, Tree):
            return node
        if node.label() == "-NONE-":
            return None
        kids = [rec(c) for c in node]
        kids = [k for k in kids if k is not None]
        if not kids:
            return None
        return Tree(lab(node.label()), kids)

    return rec(tree)


def ptb_split(trees, seed=42):
    """Pembagian 80/10/10 (acak tetap)."""
    import random
    idx = list(range(len(trees)))
    random.Random(seed).shuffle(idx)
    n = len(idx)
    a, b = int(0.8 * n), int(0.9 * n)
    pick = lambda ii: [trees[i] for i in ii]
    return pick(idx[:a]), pick(idx[a:b]), pick(idx[b:])


# ----------------------------------------------------------------------------
# Evaluasi terjemahan
# ----------------------------------------------------------------------------
def _norm(s):
    return re.sub(r"\s+", " ", s.lower().strip())


def classify_error(ref, hyp, gold_tags, res):
    """Satu label kesalahan per kalimat salah (urutan prioritas sesuai proposal 3.8)."""
    if _norm(ref) == _norm(hyp):
        return "benar"
    if res.get("unknown"):
        return "kata tidak dikenal"
    if gold_tags is not None and list(res.get("tags", [])) != list(gold_tags):
        return "salah label"
    rw = [w for w in re.findall(r"[\w']+", ref.lower())]
    hw = [w for w in re.findall(r"[\w']+", hyp.lower())]
    if sorted(rw) == sorted(hw):
        return "salah struktur"
    return "salah pilihan kata"


def evaluate_translation(translator, rows, with_baseline=True):
    """rows: list dict(indonesia, acuan_inggris, [tag_acuan]). Mengembalikan dict ringkasan + detail."""
    refs, hyps, bases, details, times = [], [], [], [], []
    tp = hp = rp = 0
    btp = bhp = brp = 0
    cats = Counter()
    for r in rows:
        t0 = time.perf_counter()
        res = translator.translate(r["indonesia"])
        times.append(time.perf_counter() - t0)
        hyp = res["english"]
        base = translator.word_by_word(r["indonesia"]) if with_baseline else ""
        ref = r["acuan_inggris"]
        refs.append(ref); hyps.append(hyp); bases.append(base)
        m, h, rr = word_prf(ref, hyp); tp += m; hp += h; rp += rr
        m, h, rr = word_prf(ref, base); btp += m; bhp += h; brp += rr
        gold = r["tag_acuan"].split() if r.get("tag_acuan") else None
        cat = classify_error(ref, hyp, gold, res)
        cats[cat] += 1
        details.append({"id": r.get("id", ""), "indonesia": r["indonesia"], "acuan": ref, "sistem": hyp,
                        "baseline": base, "kategori": cat, "tags": " ".join(res["tags"]),
                        "ms": 1000 * times[-1]})
    p, rc, f = prf(tp, hp - tp, rp - tp)
    bp, brc, bf = prf(btp, bhp - btp, brp - btp)
    times_sorted = sorted(times)
    out = {
        "n": len(rows),
        "sistem": {"precision": p, "recall": rc, "f1": f, "bleu": corpus_bleu(refs, hyps), "chrf": chrf(refs, hyps),
                   "exact": sum(_norm(a) == _norm(b) for a, b in zip(refs, hyps)) / max(1, len(rows))},
        "baseline": {"precision": bp, "recall": brc, "f1": bf, "bleu": corpus_bleu(refs, bases),
                     "chrf": chrf(refs, bases),
                     "exact": sum(_norm(a) == _norm(b) for a, b in zip(refs, bases)) / max(1, len(rows))},
        "kesalahan": cats,
        "waktu_ms": {"rata2": 1000 * sum(times) / max(1, len(times)),
                     "p95": 1000 * times_sorted[int(0.95 * (len(times) - 1))] if times else 0,
                     "maks": 1000 * max(times) if times else 0},
        "detail": details,
    }
    return out


# ----------------------------------------------------------------------------
# Uji fungsi aplikasi (black box)
# ----------------------------------------------------------------------------
def _strip_articles(s):
    return " ".join(w for w in _norm(s).replace(".", "").split() if w not in ("a", "an", "the"))


def check_scenario(sc, out):
    """out: dict hasil Translator.translate. Mengembalikan (lulus: bool, keterangan: str)."""
    kind, exp = sc["cek"], sc.get("harapan")
    eng = out.get("english", "")
    warn = " | ".join(out.get("warnings", []))
    if kind == "exact":
        return _norm(eng) == _norm(exp), eng
    if kind == "contains_ci":
        return _norm(exp) in _norm(eng), eng
    if kind == "startswith":
        return eng.startswith(exp), eng
    if kind == "startswith_ci":
        return _norm(eng).startswith(_norm(exp)), eng
    if kind == "ignore_article":
        return _strip_articles(eng) == _strip_articles(exp), eng
    if kind == "error_empty":
        return (not out.get("ok", True)) and bool(warn), warn or "(tanpa pesan)"
    if kind.startswith("warning:"):
        key = kind.split(":", 1)[1].lower()
        return key in warn.lower(), warn or "(tanpa peringatan)"
    if kind == "no_crash":
        return True, eng
    return False, "jenis cek tidak dikenal"


def run_scenarios(path, translate_fn):
    """translate_fn(kalimat) -> dict hasil. Mengembalikan list baris hasil."""
    with open(path, encoding="utf-8") as f:
        scenarios = json.load(f)
    rows = []
    for sc in scenarios:
        t0 = time.perf_counter()
        try:
            out = translate_fn(sc["masukan"])
            ok, note = check_scenario(sc, out)
            err = ""
        except Exception as e:                              # aplikasi tidak boleh jatuh
            ok, note, err = False, "", "%s: %s" % (type(e).__name__, e)
        rows.append({"id": sc["id"], "kategori": sc["kategori"], "masukan": sc["masukan"],
                     "harapan": sc.get("harapan") or sc["cek"], "keluaran": note or err,
                     "lulus": ok, "ms": 1000 * (time.perf_counter() - t0)})
    return rows
