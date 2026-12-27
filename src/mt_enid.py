"""Penerjemah Inggris -> Indonesia: HMM-Viterbi + PCFG/CYK (Penn Treebank) + transfer + IBM Model 1 + bigram."""
import math, os, re, time
from collections import defaultdict
from mt_core import basic_tokenize, is_punct, normalize_text
from mt_transfer import IBMModel1, IRREGULAR_VERBS, make_lemmatizer, StemmerWrapper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # folder proyek
CONTRACT = [(r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"),
            (r"n't\b", " not"), (r"'m\b", " am"), (r"'re\b", " are"), (r"'ll\b", " will"), (r"'ve\b", " have")]
PRON = {"i": "saya", "me": "saya", "my": "saya", "you": "kamu", "your": "kamu", "he": "dia", "him": "dia",
        "his": "dia", "she": "dia", "her": "dia", "we": "kami", "us": "kami", "our": "kami", "they": "mereka",
        "them": "mereka", "their": "mereka", "it": "itu", "its": "nya"}
POSSESSIVE = {"my", "your", "his", "her", "our", "their", "its"}
BE = {"am", "is", "are", "was", "were", "be", "been", "being"}
MODAL = {"will": "akan", "would": "akan", "shall": "akan", "can": "bisa", "could": "bisa", "must": "harus",
         "should": "sebaiknya", "may": "mungkin", "might": "mungkin"}
# kata -> (padanan, tag Penn Treebank)
FIXED = {"yesterday": ("kemarin", "RB"), "tomorrow": ("besok", "RB"), "today": ("hari ini", "RB"),
         "formerly": ("dulu", "RB"), "now": ("sekarang", "RB"), "tonight": ("malam ini", "RB"),
         "very": ("sangat", "RB"), "rarely": ("jarang", "RB"), "often": ("sering", "RB"),
         "always": ("selalu", "RB"), "never": ("tidak pernah", "RB"), "also": ("juga", "RB"),
         "every": ("setiap", "DT"), "all": ("semua", "DT"), "many": ("banyak", "JJ"), "some": ("beberapa", "DT"),
         "in": ("di", "IN"), "at": ("di", "IN"), "on": ("di", "IN"), "from": ("dari", "IN"),
         "with": ("dengan", "IN"), "for": ("untuk", "IN"), "by": ("oleh", "IN"), "to": ("ke", "TO"),
         "and": ("dan", "CC"), "or": ("atau", "CC"), "but": ("tetapi", "CC"), "because": ("karena", "IN"),
         "if": ("jika", "IN"), "when": ("ketika", "WRB"), "that": ("itu", "DT"), "this": ("ini", "DT"),
         "those": ("itu", "DT"), "these": ("ini", "DT"), "not": ("tidak", "RB"), "the": ("", "DT"),
         "a": ("", "DT"), "an": ("", "DT"), "what": ("apa", "WP"), "who": ("siapa", "WP"), "where": ("di mana", "WRB")}
PTB_POS = {"NN": "N", "NNS": "N", "VB": "V", "VBD": "V", "VBZ": "V", "VBP": "V", "VBG": "V", "VBN": "V",
           "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ", "RB": "ADV", "IN": "PREP", "CD": "NUM"}
PAST = {p: b for b, (p, pp) in IRREGULAR_VERBS.items()}
PART = {pp: b for b, (p, pp) in IRREGULAR_VERBS.items()}


def baca_kamus_besar(path=os.path.join(ROOT, "data", "kamus_besar.tsv")):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [(i, e, p, int(c)) for i, e, p, c in (l.rstrip("\n").split("\t") for l in f if l[0] != "#")]


def perluas_kamus(model):
    """Arah ID->EN: tambahkan kata yang BELUM ada di kamus inti (kamus inti tidak diubah)."""
    lama, baru = set(model.dic.entries), defaultdict(list)
    for i, e, p, c in baca_kamus_besar():
        if i not in lama and " " not in i:
            baru[i].append((c, e, p))
    for i, v in baru.items():
        v.sort(key=lambda x: -x[0])
        model.dic.entries[i] = [(e, p) for _, e, p in v[:4]]
    model._cand_cache = {}
    return model


class PenerjemahENID:
    MAX_WORDS = 15

    def __init__(self, tagger, parser, lm):
        self.tagger, self.parser, self.lm = tagger, parser, lm
        self.stemmer = StemmerWrapper()

    def latih_leksikon(self, dic, pairs, iterations=8):
        """Balik kamus inti ID->EN dan latih IBM Model 1 arah EN->ID."""
        inti = defaultdict(list)
        for ind, ents in dic.entries.items():
            for en, p in ents:
                inti[en].append((ind, p))
        self.inti = dict(inti)
        self.lem = make_lemmatizer(set(inti))
        self.ibm = IBMModel1().fit(
            [([self.lem(w.lower()) for w in basic_tokenize(en) if not is_punct(w)],
              [w.lower() for w in basic_tokenize(ind) if not is_punct(w)]) for ind, en in pairs], iterations)
        return self

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("lem", "lem_besar", "besar")}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lem = make_lemmatizer(set(self.inti))

    def muat_besar(self):
        besar = defaultdict(list)
        for i, e, p, c in baca_kamus_besar():
            besar[e].append((c, i, p))
        self.besar = {e: [(i, p) for _, i, p in sorted(v, key=lambda x: -x[0])] for e, v in besar.items()}
        self.lem_besar = make_lemmatizer(set(self.besar) | set(self.inti))
        return self

    def _lema(self, w):
        if w in PAST or w in PART:
            return PAST.get(w) or PART.get(w)
        l = self.lem(w)
        return l if l in self.inti else self.lem_besar(w)

    def kandidat(self, w, tag):
        """[(kata_id, log_peluang)], sumber"""
        lema, pos = self._lema(w), PTB_POS.get(tag)
        for sumber, d in (("kamus inti", self.inti), ("WordNet", self.besar)):
            ents = d.get(lema) or d.get(w)
            if ents:
                sel = [i for i, p in ents if p == pos] or [i for i, _ in ents]
                sel = list(dict.fromkeys(sel))[:4]
                skor = [(0.3 if sumber == "kamus inti" else 1.0) / (k + 1) ** (1 if sumber == "kamus inti" else 2)
                        + (0.7 * self.ibm.prob(c, lema) if sumber == "kamus inti" else 0) for k, c in enumerate(sel)]
                z = sum(skor)
                return [(c, math.log(s / z)) for c, s in zip(sel, skor)], sumber
        top = self.ibm.best(lema, 1)
        if top and top[0][1] > 0.4:
            return [(top[0][0], math.log(top[0][1]))], "IBM Model 1"
        return [(w, 0.0)], None

    def tag(self, words):
        allowed = {}
        for i, w in enumerate(words):
            low = w.lower()
            if is_punct(w):
                continue
            if low in PRON:
                t = {"PRP$"} if low in POSSESSIVE and low != "her" else {"PRP$", "PRP"} if low == "her" else {"PRP"}
            elif low in FIXED:
                t = {FIXED[low][1]}
            elif low in BE:
                t = {"VBD"} if low in ("was", "were") else {"VBZ", "VBP", "VB", "VBN", "VBG"}
            elif low in MODAL:
                t = {"MD"}
            else:
                pos = {p for _, p in self.inti.get(self._lema(low), [])}
                if w[0].isupper() and not pos and low not in self.besar:
                    t = {"NNP"}
                else:
                    t = {tg for tg, p in PTB_POS.items() if p in pos and p != "PREP"}
                    if "V" in pos:
                        if low.endswith("ing"):
                            t = {"VBG"}
                        elif low != self._lema(low) and not low.endswith("s"):
                            t = {"VBD", "VBN"}
                    if "N" in pos and low != self._lema(low) and low.endswith("s"):
                        t = {"NNS"} | ({"VBZ"} if "V" in pos else set())
            t = t & set(self.tagger.tags)
            if t:
                allowed[i] = t
        return self.tagger.tag(words, allowed)

    def _pasif(self, verb):
        """membeli -> dibeli, menulis -> ditulis (memakai stem Sastrawi)."""
        if not verb.startswith(("me", "di")):
            return "di" + verb
        if verb.startswith("di"):
            return verb
        s = self.stemmer.stem(verb)
        if s != verb and s in verb:
            return "di" + verb[verb.index(s):]
        if len(s) > 2 and s != verb and s[1:] in verb:      # luluh: menulis -> tulis
            return "di" + s[0] + verb[verb.index(s[1:]):]
        return "di" + re.sub(r"^me(ng|m|n)?", "", verb)

    def _frasa_nomina(self, words, tags, tree):
        """Rentang frasa nomina dasar dari pohon CYK; cadangan: deret label nomina."""
        np_tags = {"DT", "PRP$", "PRP", "CD", "JJ", "JJR", "JJS", "NN", "NNS", "NNP", "NNPS", "RB"}
        inti = {"NN", "NNS", "NNP", "NNPS", "PRP"}
        rentang = []
        if tree is not None:
            pos = tree.treepositions("leaves")
            for sp in tree.treepositions():
                node = tree[sp]
                if hasattr(node, "label") and node.label() == "NP" and not any(
                        s.label() == "NP" for s in node.subtrees() if s is not node):
                    idx = [k for k, p in enumerate(pos) if p[:len(sp)] == sp]
                    if all(tags[k] in np_tags for k in idx):
                        rentang.append((idx[0], idx[-1] + 1))
        else:
            i = 0
            while i < len(tags):
                j = i
                while j < len(tags) and tags[j] in np_tags - {"RB", "PRP"}:
                    j += 1
                if j > i and any(t in inti for t in tags[i:j]):
                    rentang.append((i, j))
                i = max(j, i + 1)
        return dict(rentang)

    def translate(self, sentence):
        t0 = time.time()
        res = {"input": sentence, "indonesian": "", "tokens": [], "tags": [], "tree": None, "tree_prob": 0.0,
               "unknown": [], "warnings": [], "ok": False, "ms": 0.0, "coverage": 0.0}
        text = normalize_text(sentence or "")
        for a, b in CONTRACT:
            text = re.sub(a, b, text, flags=re.I)
        words = basic_tokenize(text)
        isi = [w for w in words if not is_punct(w)]
        if not isi:
            res["warnings"].append("Masukan kosong atau tidak berisi kata.")
            return res
        if len(isi) > self.MAX_WORDS:
            res["warnings"].append("Kalimat melebihi %d kata; kualitas dapat menurun." % self.MAX_WORDS)
        if not is_punct(words[-1]):
            words.append(".")
        tags = self.tag(words)
        tree, prob = self.parser.parse(tags)
        if tree is None:
            res["warnings"].append("Pohon sintaksis tidak ditemukan; frasa ditentukan dari label kata.")
        low = [w.lower() for w in words]
        nps = self._frasa_nomina(words, tags, tree)
        unknown, content = [], [0]

        def leks(k):
            w, t = low[k], tags[k]
            if w in PRON:
                return [(PRON[w], 0.0)]
            if w in FIXED:
                return [(FIXED[w][0], 0.0)]
            if t.startswith("NNP") or is_punct(w) or w.isdigit():
                return [(words[k], 0.0)]
            content[0] += 1
            c, sumber = self.kandidat(w, t)
            if sumber is None:
                unknown.append(words[k])
                return [(words[k], 0.0)]
            return c

        def frasa(i, j):
            depan, nomina, sifat, punya, tunjuk = [], [], [], [], []
            angka = any(tags[k] == "CD" or low[k] in ("many", "some", "all", "every") for k in range(i, j))
            k = i
            while k < j:
                w, t = low[k], tags[k]
                if w in POSSESSIVE:
                    punya.append(leks(k))
                elif w in ("that", "this", "those", "these"):
                    tunjuk.append(leks(k))
                elif t in ("CD", "DT") or w == "many":
                    depan.append(leks(k))
                elif w == "very" and k + 1 < j:
                    sifat += [leks(k), leks(k + 1)]
                    k += 1
                elif t.startswith("JJ"):
                    sifat.append(leks(k))
                elif t == "RB":
                    depan.append(leks(k))
                else:
                    c = leks(k)
                    if t == "NNS" and not angka:
                        c = [(x if "-" in x or " " in x else x + "-" + x, p) for x, p in c]
                    nomina.append((t.startswith("NNP"), c))
                k += 1
            if nomina and not all(n for n, _ in nomina):     # kata majemuk: school bus -> bus sekolah
                nomina = nomina[::-1]
            return depan + [c for _, c in nomina] + sifat + punya + tunjuk

        slots, k, n = [], 0, len(words)
        while k < n:
            w, t = low[k], tags[k]
            if k in nps:
                slots += frasa(k, nps[k])
                k = nps[k]
                continue
            nxt = k + 1
            while nxt < n and tags[nxt] == "RB":
                nxt += 1
            tn = tags[nxt] if nxt < n else ""
            if w in ("do", "does", "did") and "not" in low[k + 1:nxt]:
                pass
            elif w == "there" and k + 1 < n and low[k + 1] in BE:
                slots.append([("ada", 0.0)])
                k += 1
            elif w == "to" and tn == "VB":          # want to buy -> ingin membeli
                pass
            elif w in MODAL and "not" in low[k + 1:nxt]:    # will not -> tidak akan
                slots += [[("tidak", 0.0)], [(MODAL[w], 0.0)]]
                low[low.index("not", k + 1)] = ""
            elif w in MODAL:
                slots.append([(MODAL[w], 0.0)])
            elif w in ("have", "has", "had") and tn == "VBN":
                slots.append([("sudah", 0.0)])
            elif w in BE:
                if tn == "VBG":
                    slots.append([("sedang", 0.0)])
                elif tn and tn != "VBN" and not tn.startswith("JJ") and tn not in ("IN", "."):
                    if "not" in low[k + 1:nxt]:
                        slots.append([("bukan", 0.0)])
                        low[low.index("not", k + 1)] = ""
                    else:
                        slots.append([("adalah", 0.0)])
            elif w == "":
                pass
            elif t == "VBN" and any(x in BE for x in low[max(0, k - 3):k]):
                slots.append([(self._pasif(x), p) for x, p in leks(k)])
            else:
                slots.append(leks(k))
            k += 1
        slots = [s for s in slots if s[0][0]]
        # pilih kandidat terbaik dengan model bahasa bigram (Viterbi)
        beam = {self.lm.BOS: (0.0, [])}
        for s in slots:
            new = {}
            for x, p in s:
                first, last = x.lower().split()[0], x.lower().split()[-1]
                sc, path = max(((v[0] + p + self.lm.logp(prev, first), v[1]) for prev, v in beam.items()),
                               key=lambda z: z[0])
                if last not in new or sc > new[last][0]:
                    new[last] = (sc, path + [x])
            beam = new
        out = max(beam.values(), key=lambda z: z[0])[1]
        teks = re.sub(r"\s+([.,!?;:])", r"\1", " ".join(out))
        res.update(indonesian=teks[:1].upper() + teks[1:], tokens=words, tags=tags, tree=tree, tree_prob=prob,
                   unknown=unknown, ok=True, ms=(time.time() - t0) * 1000,
                   coverage=1.0 - len(unknown) / len(isi))
        if unknown:
            res["warnings"].append("Kata tidak dikenal (dibiarkan): " + ", ".join(unknown))
        return res
