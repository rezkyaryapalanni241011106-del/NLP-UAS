"""Latih model Inggris -> Indonesia (beberapa detik). Perlu model/model_penerjemah.pkl.

  python skrip/latih_enid.py
"""
import os
import pickle
import sys

import nltk

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mt_core import PCFG, HMMTagger, ProbCYK, basic_tokenize
from mt_enid import ROOT, PenerjemahENID
from mt_eval import clean_ptb, ptb_split
from mt_transfer import BigramLM


def muat_treebank():
    """Sampel Penn Treebank dari data/nltk_data; diunduh bila belum ada atau tidak bisa dibaca."""
    folder = os.path.join(ROOT, "data", "nltk_data")
    if folder not in nltk.data.path:
        nltk.data.path.insert(0, folder)
    from nltk.corpus import treebank
    try:
        return treebank.parsed_sents()
    except Exception:
        nltk.download("treebank", download_dir=folder)
        return treebank.parsed_sents()


def latih():
    with open(os.path.join(ROOT, "model", "model_penerjemah.pkl"), "rb") as f:
        iden = pickle.load(f)
    train, _, _ = ptb_split([t for t in (clean_ptb(s) for s in muat_treebank()) if t])
    with open(os.path.join(ROOT, "data", "korpus_paralel_latih.tsv"), encoding="utf-8") as f:
        pairs = [l.rstrip("\n").split("\t")[:2] for l in f if "\t" in l]
    tagger = HMMTagger(k_trans=0.01).fit([t.pos() for t in train])
    lm = BigramLM().fit([basic_tokenize(i) for i, _ in pairs])
    m = PenerjemahENID(tagger, ProbCYK(PCFG().fit(train)), lm).latih_leksikon(iden.dic, pairs)
    with open(os.path.join(ROOT, "model", "model_enid.pkl"), "wb") as f:
        pickle.dump(m, f)
    return m


if __name__ == "__main__":
    latih()
    print("tersimpan: model/model_enid.pkl")
