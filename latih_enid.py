"""Latih model Inggris -> Indonesia. Jalankan: python latih_enid.py"""
import csv, os, pickle
import nltk
from mt_core import HMMTagger, PCFG, basic_tokenize
from mt_transfer import BigramLM
from mt_eval import clean_ptb, ptb_split
from mt_enid import PenerjemahENID, HERE

nltk.data.path.insert(0, os.path.join(HERE, "data", "nltk_data"))
from nltk.corpus import treebank

with open("model/model_penerjemah.pkl", "rb") as f:
    iden = pickle.load(f)
train, _, _ = ptb_split([t for t in (clean_ptb(s) for s in treebank.parsed_sents()) if t])
pairs = [l.rstrip("\n").split("\t")[:2] for l in open("data/korpus_paralel_latih.tsv", encoding="utf-8") if "\t" in l]
tagger = HMMTagger(k_trans=0.01).fit([t.pos() for t in train])
lm = BigramLM().fit([[w for w in basic_tokenize(i)] for i, _ in pairs])
m = PenerjemahENID(tagger, PCFG().fit(train), lm)
from mt_core import ProbCYK
m.parser = ProbCYK(m.parser)
m.latih_leksikon(iden.dic, pairs)
pickle.dump(m, open("model/model_enid.pkl", "wb"))
print("tersimpan: model/model_enid.pkl")
