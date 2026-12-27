"""Membuat data/kamus_besar.tsv (Indonesia<TAB>Inggris<TAB>kelas) dari WordNet Bahasa (OMW 1.4).
Unduh  https://github.com/omwn/omw-data/releases/download/v1.4/omw-1.4.tar.xz , ekstrak, lalu:
    python skrip/buat_kamus_besar.py omw-1.4/omw-id/omw-id.xml
"""
import sys, re, xml.etree.ElementTree as ET
import nltk
from nltk.corpus import wordnet as wn
nltk.download("wordnet", quiet=True)

POS = {"n": "N", "v": "V", "a": "ADJ", "s": "ADJ", "r": "ADV"}
rows = {}
for entry in ET.parse(sys.argv[1]).getroot().iter("LexicalEntry"):
    ind = entry.find("Lemma").get("writtenForm").replace("_", " ").lower()
    if not re.fullmatch(r"[a-z][a-z \-]*", ind):
        continue
    for sense in entry.findall("Sense"):
        off, p = sense.get("synset").split("-")[-2:]
        try:
            syn = wn.synset_from_pos_and_offset(p, int(off))
        except Exception:
            continue
        for l in syn.lemmas():
            en = l.name().lower()
            if re.fullmatch(r"[a-z\-]+", en):
                k = (ind, en, POS[p])
                rows[k] = max(rows.get(k, 0), l.count() + 1)
with open("data/kamus_besar.tsv", "w", encoding="utf-8") as f:
    f.write("# Turunan WordNet Bahasa (OMW 1.4, lisensi MIT) + Princeton WordNet 3.0\n")
    for (i, e, p), c in sorted(rows.items(), key=lambda x: (x[0][0], -x[1])):
        f.write("%s\t%s\t%s\t%d\n" % (i, e, p, c))
print(len(rows), "pasangan,", len({k[0] for k in rows}), "kata Indonesia,", len({k[1] for k in rows}), "kata Inggris")
