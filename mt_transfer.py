# -*- coding: utf-8 -*-
"""
mt_transfer.py -- tahap transfer dan pembangkitan kalimat ID -> EN.

Isi modul:
  1. Morfologi bahasa Inggris (jamak, kala kata kerja, a/an)
  2. Kamus dwibahasa (pembersihan gkamus, pencarian, stemming Sastrawi)
  3. IBM Model 1 (EM)             -> peluang terjemahan kata t(e|f)
  4. Bigram language model        -> pemilihan kandidat kalimat
  5. Transfer struktur (aturan penyusunan ulang pohon ICON -> struktur Inggris)
  6. Pembangkitan kalimat (lattice + Viterbi dengan skor bigram)
  7. Translator                   -> pipeline lengkap + baseline kata per kata
"""
import math
import re
import time
from collections import Counter, defaultdict

from nltk import Tree

from mt_core import (HMMTagger, TrigramTagger, PCFG, ProbCYK, _is_preterminal, basic_tokenize,
                     is_punct, normalize_text)

# ============================================================================
# 1. MORFOLOGI BAHASA INGGRIS
# ============================================================================
IRREGULAR_VERBS = {
    "buy": ("bought", "bought"), "eat": ("ate", "eaten"), "drink": ("drank", "drunk"),
    "read": ("read", "read"), "write": ("wrote", "written"), "see": ("saw", "seen"),
    "hear": ("heard", "heard"), "sing": ("sang", "sung"), "run": ("ran", "run"),
    "swim": ("swam", "swum"), "sleep": ("slept", "slept"), "sit": ("sat", "sat"),
    "stand": ("stood", "stood"), "come": ("came", "come"), "go": ("went", "gone"),
    "bring": ("brought", "brought"), "take": ("took", "taken"), "give": ("gave", "given"),
    "sell": ("sold", "sold"), "wear": ("wore", "worn"), "draw": ("drew", "drawn"),
    "send": ("sent", "sent"), "find": ("found", "found"), "teach": ("taught", "taught"),
    "have": ("had", "had"), "drive": ("drove", "driven"), "cut": ("cut", "cut"),
    "meet": ("met", "met"), "speak": ("spoke", "spoken"), "build": ("built", "built"),
    "make": ("made", "made"), "know": ("knew", "known"), "think": ("thought", "thought"),
    "get": ("got", "gotten"), "put": ("put", "put"), "leave": ("left", "left"),
    "keep": ("kept", "kept"), "say": ("said", "said"), "tell": ("told", "told"),
    "pay": ("paid", "paid"), "lose": ("lost", "lost"), "win": ("won", "won"),
    "begin": ("began", "begun"), "break": ("broke", "broken"), "choose": ("chose", "chosen"),
    "forget": ("forgot", "forgotten"), "fall": ("fell", "fallen"), "feel": ("felt", "felt"),
    "hold": ("held", "held"), "lead": ("led", "led"), "wake": ("woke", "woken"),
    "ride": ("rode", "ridden"), "fly": ("flew", "flown"), "grow": ("grew", "grown"),
    "throw": ("threw", "thrown"), "catch": ("caught", "caught"), "fight": ("fought", "fought"),
    "hit": ("hit", "hit"), "let": ("let", "let"), "set": ("set", "set"),
    "spend": ("spent", "spent"), "understand": ("understood", "understood"),
    "hide": ("hid", "hidden"), "dig": ("dug", "dug"), "feed": ("fed", "fed"),
    "do": ("did", "done"), "be": ("was", "been"), "become": ("became", "become"),
    "show": ("showed", "shown"), "pick": ("picked", "picked"),
    "steal": ("stole", "stolen"), "bite": ("bit", "bitten"), "blow": ("blew", "blown"),
    "hurt": ("hurt", "hurt"), "cost": ("cost", "cost"), "lend": ("lent", "lent"),
    "shoot": ("shot", "shot"), "learn": ("learned", "learned"), "forgive": ("forgave", "forgiven"),
    "forbid": ("forbade", "forbidden"), "overcome": ("overcame", "overcome"), "lie": ("lied", "lied"),
    "mean": ("meant", "meant"), "rise": ("rose", "risen"), "hang": ("hung", "hung"),
}
IRREGULAR_PLURALS = {
    "child": "children", "man": "men", "woman": "women", "person": "people",
    "foot": "feet", "tooth": "teeth", "mouse": "mice", "fish": "fish", "sheep": "sheep",
    "fisherman": "fishermen", "policeman": "policemen", "leaf": "leaves", "knife": "knives",
    "wife": "wives", "life": "lives", "shelf": "shelves", "glasses": "glasses",
    "pants": "pants", "shoes": "shoes",
}
UNCOUNTABLE = {"rice", "water", "milk", "coffee", "tea", "bread", "money", "food", "weather",
               "rain", "sugar", "salt", "oil", "meat", "homework", "music", "traffic",
               "information", "news", "advice", "luggage", "furniture", "fish food",
               "pants", "glasses", "shoes", "scissors", "clothes", "stairs", "noodles", "vegetables",
               "help", "health", "work", "love", "life", "trash", "snow", "gold", "ice", "juice", "beer", "wine",
               "electricity", "energy", "patience", "time", "breakfast", "lunch", "dinner", "tennis", "soccer",
               "football", "basketball", "medicine", "peace", "freedom", "happiness", "truth", "politics",
               "cheese", "butter", "chocolate", "soup", "fried rice", "god", "heaven", "hair", "space", "land",
               "nature", "blood", "fire", "wind", "light", "today", "mathematics", "history", "science", "traffic jam",
               "English", "French", "Japanese", "Indonesian", "German", "Spanish", "Monday", "Tuesday",
               "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April",
               "May", "June", "July", "August", "September", "October", "November", "December", "summer",
               "winter", "spring", "autumn", "Japan", "France", "America", "Germany", "England", "China",
               "Canada", "Spain", "Europe", "God", "TV", "television", "the United States", "the Netherlands"}
NO_ARTICLE = {w for w in UNCOUNTABLE if w[0].isupper()} | {"something", "someone", "the united states"}
UNCOUNTABLE -= {"TV", "television"}
VOWELS = set("aeiou")


def _syllables(w):
    return len(re.findall(r"[aeiouy]+", w))


def _cvc(w):
    return (len(w) >= 3 and w[-1] not in VOWELS and w[-1] not in "wxy"
            and w[-2] in VOWELS and w[-3] not in VOWELS and _syllables(w) == 1)


def _first_word_apply(phrase, fn):
    parts = phrase.split(" ", 1)
    head = fn(parts[0])
    return head if len(parts) == 1 else head + " " + parts[1]


def verb_past(v):
    def f(w):
        if w in IRREGULAR_VERBS:
            return IRREGULAR_VERBS[w][0]
        if w.endswith("e"):
            return w + "d"
        if len(w) > 1 and w.endswith("y") and w[-2] not in VOWELS:
            return w[:-1] + "ied"
        if _cvc(w):
            return w + w[-1] + "ed"
        return w + "ed"
    return _first_word_apply(v, f)


def verb_pp(v):
    def f(w):
        if w in IRREGULAR_VERBS:
            return IRREGULAR_VERBS[w][1]
        return verb_past(w)
    return _first_word_apply(v, f)


def verb_ing(v):
    def f(w):
        if w.endswith("ie"):
            return w[:-2] + "ying"
        if w.endswith("e") and not w.endswith(("ee", "ye", "oe")):
            return w[:-1] + "ing"
        if _cvc(w):
            return w + w[-1] + "ing"
        return w + "ing"
    return _first_word_apply(v, f)


def verb_3sg(v):
    def f(w):
        if w == "have":
            return "has"
        if w == "be":
            return "is"
        if w.endswith(("s", "x", "z", "ch", "sh")) or w in ("go", "do"):
            return w + "es"
        if len(w) > 1 and w.endswith("y") and w[-2] not in VOWELS:
            return w[:-1] + "ies"
        return w + "s"
    return _first_word_apply(v, f)


def pluralize(n):
    parts = n.rsplit(" ", 1)
    w = parts[-1]
    if w in IRREGULAR_PLURALS:
        p = IRREGULAR_PLURALS[w]
    elif w.endswith(("s", "x", "z", "ch", "sh")):
        p = w + "es"
    elif len(w) > 1 and w.endswith("y") and w[-2] not in VOWELS:
        p = w[:-1] + "ies"
    elif w in ("potato", "tomato", "hero"):
        p = w + "es"
    else:
        p = w + "s"
    return p if len(parts) == 1 else parts[0] + " " + p


def is_uncountable(n):
    return n.split(" ")[-1] in UNCOUNTABLE or n in UNCOUNTABLE


_ADJ_IRREG = {"good": ("better", "best"), "bad": ("worse", "worst"), "far": ("farther", "farthest"),
              "many": ("more", "most"), "much": ("more", "most"), "little": ("less", "least")}


def comparative(adj, superlative=False):
    """big -> bigger / biggest; beautiful -> more beautiful / most beautiful."""
    if adj in _ADJ_IRREG:
        return _ADJ_IRREG[adj][int(superlative)]
    end = "est" if superlative else "er"
    if " " in adj or _syllables(adj) > 2 or (_syllables(adj) == 2 and not adj.endswith(("y", "le", "ow", "et"))
                                            and not adj.endswith("e")):
        return ("most " if superlative else "more ") + adj
    if adj.endswith("e"):
        return adj + end[1:]
    if adj.endswith("y") and adj[-2] not in VOWELS:
        return adj[:-1] + "i" + end
    return adj + adj[-1] + end if _cvc(adj) else adj + end


_VOWEL_SOUND_EXC_A = ("uni", "use", "usu", "eu", "one", "once", "uri", "ute")
_VOWEL_SOUND_EXC_AN = ("hour", "honest", "heir", "honor", "honour")


def starts_vowel_sound(word):
    w = word.lower()
    if not w or not w[0].isalpha():
        return False
    if w.startswith(_VOWEL_SOUND_EXC_AN):
        return True
    if w.startswith(_VOWEL_SOUND_EXC_A):
        return False
    return w[0] in VOWELS


def make_lemmatizer(known_lemmas):
    """Lematisasi ringan sisi Inggris untuk pelatihan IBM Model 1 (berbasis daftar lema)."""
    inv = {}
    for base, (p, pp) in IRREGULAR_VERBS.items():
        inv[p] = base
        inv[pp] = base
    for sg, pl in IRREGULAR_PLURALS.items():
        inv[pl] = sg
    known = set(known_lemmas)

    def lem(w):
        if w in known:
            return w
        if w in inv and inv[w] in known:
            return inv[w]
        cands = []
        if w.endswith("ies"): cands.append(w[:-3] + "y")
        if w.endswith("es"): cands.append(w[:-2])
        if w.endswith("s"): cands.append(w[:-1])
        if w.endswith("ied"): cands.append(w[:-3] + "y")
        if w.endswith("ed"): cands += [w[:-2], w[:-1], w[:-3]]
        if w.endswith("ing"): cands += [w[:-3], w[:-3] + "e", w[:-4]]
        for c in cands:
            if c in known:
                return c
        return w
    return lem


# ============================================================================
# 2. KAMUS DWIBAHASA
# ============================================================================
# kelas kata ICON -> kelas kata kamus
POS_BY_TAG = {
    "NNO": {"N"}, "NNP": {"NAME", "N"}, "PRN": {"PRON"}, "ADJ": {"ADJ"}, "ADV": {"ADV"},
    "VBT": {"V"}, "VBI": {"V"}, "VBP": {"V"}, "VBL": {"V", "AUX"}, "NUM": {"NUM", "DET"},
    "KUA": {"DET", "NUM", "ADJ"}, "ART": {"DET", "PRON"}, "PPO": {"PREP"}, "CCN": {"CONJ"},
    "CSN": {"CONJ", "PREP"}, "TAME": {"AUX", "ADV"}, "NEG": {"NEG", "ADV"}, "PRR": {"REL", "PRON", "CONJ"},
    "PRK": {"PRON"}, "PAR": {"X"}, "INT": {"X"}, "SYM": {"X"}, "PRI": {"PRON", "CONJ", "ADV"},
}
# kelas kata kamus -> tag ICON yang diizinkan untuk kata tak dikenal oleh tagger
TAGS_BY_POS = {
    "N": {"NNO"}, "NAME": {"NNP"}, "V": {"VBT", "VBI", "VBP"}, "ADJ": {"ADJ"},
    "ADV": {"ADV"}, "PREP": {"PPO"}, "PRON": {"PRN"}, "NUM": {"NUM"}, "DET": {"ART", "KUA"},
    "CONJ": {"CCN", "CSN"}, "AUX": {"TAME"}, "NEG": {"NEG"}, "REL": {"PRR"},
}
# kelas kata kamus -> tag yang masih boleh dipilih tagger untuk kata yang SUDAH dikenal (irisan dengan
# tag yang pernah muncul di treebank); mis. "suka" (V) tidak lagi ditandai ADV
DICT_TAGS = {
    "N": {"NNO"}, "NAME": {"NNP"}, "V": {"VBT", "VBI", "VBP", "VBL"}, "ADJ": {"ADJ"}, "ADV": {"ADV"},
    "PREP": {"PPO", "CSN"}, "PRON": {"PRN", "PRK"}, "NUM": {"NUM"}, "DET": {"ART", "KUA", "PRN", "NUM"},
    "CONJ": {"CCN", "CSN", "PRR", "PPO"}, "AUX": {"TAME", "ADV"}, "NEG": {"NEG"}, "REL": {"PRR"},
}
MWE_TAG = {"N": "NNO", "ADV": "ADV", "PREP": "PPO", "CONJ": "CSN", "ADJ": "ADJ", "NAME": "NNP",
           "PRON": "PRN", "REL": "PRR", "DET": "KUA", "V": {"VBT", "VBI"}, "AUX": "TAME"}


def clean_gkamus_entry(text):
    """Membersihkan satu entri mentah gkamus: nomor makna, keterangan dalam kurung,
    rujukan silang 'see ...'. Mengembalikan list (kandidat, kelas_kata)."""
    t = str(text)
    if re.match(r"^\s*(\d+\.\s*)?see\b", t, flags=re.I):
        return []
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = re.sub(r"\bsee\b.*$", " ", t, flags=re.I)
    t = re.sub(r"(?:(?<=\s)|^)\d+[.)]\s*", ";", t)
    out, seen = [], set()
    for part in re.split(r"[;,/\n]", t):
        c = re.sub(r"\s+", " ", part).strip().strip(".").lower()
        if not c or len(c) > 40:
            continue
        pos = "?"
        if c.startswith("to ") and len(c) > 3:
            c, pos = c[3:], "V"
        if c not in seen:
            seen.add(c)
            out.append((c, pos))
    return out


class StemmerWrapper:
    """Pembungkus stemmer Sastrawi (dibuat malas, tidak ikut di-pickle)."""

    def __init__(self):
        self._st = None
        self._cache = {}

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self._st = None
        self._cache = {}

    def stem(self, w):
        if w in self._cache:
            return self._cache[w]
        if self._st is None:
            try:
                from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
                self._st = StemmerFactory().create_stemmer()
                kamus = self._st.delegatedStemmer.dictionary          # daftar kata -> tabel hash (hasil sama, lebih cepat)
                kamus.words = dict.fromkeys(kamus.words)
            except Exception:
                self._st = False
        s = self._st.stem(w) if self._st else w
        self._cache[w] = s
        return s


class Dictionary:
    """Kamus ID->EN: entries[kata] = [(kandidat, kelas), ...] (urutan = prioritas)."""

    def __init__(self):
        self.entries = defaultdict(list)
        self.mwe = {}          # tuple kata -> kelas
        self.n_rows = 0
        self.roots = {}        # akar -> kata kerja berimbuhan (beli -> membeli)

    def build_roots(self, stemmer):
        """Indeks akar kata kerja agar 'beli', 'dibeli', 'belikan' menemukan entri 'membeli'."""
        self.roots, self.root_forms = {}, {}
        for w, ents in self.entries.items():
            if w.isalpha() and any(p == "V" for _, p in ents):
                r = stemmer.stem(w)
                if r != w:
                    self.roots.setdefault(r, w)
                    self.root_forms.setdefault((r, self._suffix(w)), w)
        return self

    @staticmethod
    def _suffix(w):
        return "kan" if w.endswith("kan") else ("i" if w.endswith("i") else "")

    def _verb_entry(self, w, st):
        """Entri verba berakar sama; utamakan akhiran yang sama (diadakan -> mengadakan)."""
        key = self.root_forms.get((st, self._suffix(w))) or self.roots.get(st)
        return self.entries[key] if key else None

    def add_tsv(self, path):
        """Tambahkan entri dari berkas TSV lain (format sama dengan from_tsv)."""
        extra = Dictionary.from_tsv(path)
        for w, ents in extra.entries.items():
            for c, pos in ents:
                if (c, pos) not in self.entries[w]:
                    self.entries[w].append((c, pos))
        self.mwe.update(extra.mwe)
        self.n_rows += extra.n_rows
        return self

    def add(self, word, cands, pos="?"):
        word = word.lower().strip()
        if not word or not cands:
            return
        for c in cands:
            if (c, pos) not in self.entries[word]:
                self.entries[word].append((c, pos))
        if " " in word:
            self.mwe[tuple(word.split())] = pos
        self.n_rows += 1

    @classmethod
    def from_tsv(cls, path):
        """Format: kata<TAB>terjemahan1|terjemahan2<TAB>KELAS"""
        d = cls()
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) < 2:
                    continue
                pos = cols[2].strip() if len(cols) > 2 and cols[2].strip() else "?"
                d.add(cols[0], [c.strip() for c in cols[1].split("|") if c.strip()], pos)
        return d

    def add_raw_gkamus(self, pairs):
        """pairs: iterable (kata_id, definisi_mentah) -> dibersihkan lalu ditambahkan."""
        n = 0
        for w, raw in pairs:
            cl = clean_gkamus_entry(raw)
            for c, pos in cl:
                self.add(str(w), [c], pos)
            n += bool(cl)
        return n

    def __contains__(self, w):
        return w.lower() in self.entries

    def __len__(self):
        return len(self.entries)

    def lookup(self, word, tag=None, stemmer=None):
        """Mengembalikan (list kandidat, cara) dengan cara in {exact, stem, none}."""
        w = word.lower()
        allowed = POS_BY_TAG.get(tag) if tag else None
        keys = [(w, "exact")]
        if "-" in w:
            keys.append((w.replace("-", " "), "exact"))
        for key, how in keys:
            ents = self.entries.get(key)
            if ents:
                if allowed == {"V"} and not any(p in ("V", "?") for _, p in ents) and w in self.roots:
                    return self._filter(self.entries[self.roots[w]], allowed), "stem"
                return self._filter(ents, allowed), how
        if stemmer is not None and w.isalpha():
            st = stemmer.stem(w)
            if st in self.roots and (st not in self.entries or allowed == {"V"}):
                return self._filter(self._verb_entry(w, st), allowed), "stem"
            if st != w and st in self.entries:
                return self._filter(self.entries[st], allowed), "stem"
        return [], "none"

    @staticmethod
    def _filter(ents, allowed):
        if allowed:
            sel = [c for c, p in ents if p in allowed or p == "?"]
            if sel:
                return list(dict.fromkeys(sel))
        return list(dict.fromkeys(c for c, p in ents))

    def has(self, word, stemmer=None):
        """True bila kata, akarnya, atau bentuk berimbuhannya ada di kamus."""
        w = word.lower()
        if w in self.entries or w in self.roots:
            return True
        if stemmer is None or not w.isalpha():
            return False
        st = stemmer.stem(w)
        return st in self.entries or st in self.roots

    def pos_of(self, word):
        return {p for _, p in self.entries.get(word.lower(), []) if p != "?"}

    def merge_mwe(self, tokens):
        """Gabungkan ungkapan multikata (mis. 'rumah sakit') -> (token baru, {indeks: tag})."""
        if not self.mwe:
            return list(tokens), {}
        maxlen = max(len(k) for k in self.mwe)
        low = [t.lower() for t in tokens]
        out, forced, i = [], {}, 0
        while i < len(tokens):
            hit = None
            for n in range(min(maxlen, len(tokens) - i), 1, -1):
                key = tuple(low[i:i + n])
                if key in self.mwe:
                    hit = (n, key)
                    break
            if hit:
                n, key = hit
                phrase = " ".join(tokens[i:i + n])
                tag = set()
                for p in self.pos_of(" ".join(key)):
                    v = MWE_TAG.get(p, set())
                    tag |= {v} if isinstance(v, str) else v
                if tag:
                    forced[len(out)] = tag
                out.append(phrase)
                i += n
            else:
                out.append(tokens[i])
                i += 1
        return out, forced


# ============================================================================
# 3. IBM MODEL 1
# ============================================================================
class IBMModel1:
    """Peluang terjemahan kata t(e|f) dengan EM (Brown dkk., 1993)."""

    NULL = "<null>"

    def fit(self, pairs, iterations=10):
        e_vocab = {e for _, es in pairs for e in es}
        init = 1.0 / max(1, len(e_vocab))
        t = defaultdict(lambda: defaultdict(lambda: init))
        self.history = []
        for it in range(iterations):
            count = defaultdict(lambda: defaultdict(float))
            total = defaultdict(float)
            loglik = 0.0
            for fs, es in pairs:
                fx = [self.NULL] + fs
                for e in es:
                    z = sum(t[f][e] for f in fx)
                    loglik += math.log(z / len(fx))
                    for f in fx:
                        c = t[f][e] / z
                        count[f][e] += c
                        total[f] += c
            t = defaultdict(lambda: defaultdict(lambda: init),
                            {f: defaultdict(lambda: init, {e: c / total[f] for e, c in es.items()})
                             for f, es in count.items()})
            self.history.append(loglik)
        self.t = {f: dict(es) for f, es in t.items()}
        return self

    def prob(self, e, f):
        return self.t.get(f, {}).get(e, 0.0)

    def knows(self, f):
        return f in self.t

    def best(self, f, n=3):
        es = self.t.get(f, {})
        return sorted(es.items(), key=lambda kv: -kv[1])[:n]


# ============================================================================
# 4. BIGRAM LANGUAGE MODEL
# ============================================================================
class BigramLM:
    """P(w_i | w_{i-1}) = (C(w_{i-1} w_i) + 1) / (C(w_{i-1}) + V)   (Laplace)."""

    BOS, EOS = "<s>", "</s>"
    interp = None              # (bobot bigram, bobot unigram) -> interpolasi; None -> Laplace

    def __init__(self, interp=None):
        self.interp = interp

    def fit(self, sentences):
        self.uni, self.bi = Counter(), Counter()
        for s in sentences:
            toks = [self.BOS] + [w.lower() for w in s] + [self.EOS]
            self.uni.update(toks[:-1])
            self.bi.update(zip(toks[:-1], toks[1:]))
        self.V = len(set(self.uni) | {w for _, w in self.bi}) + 1
        self._cache = {}
        return self

    def logp(self, prev, w):
        key = (prev, w)
        v = self._cache.get(key)
        if v is None:
            if self.interp:
                l2, l1 = self.interp
                n = self.__dict__.get("N") or self.__dict__.setdefault("N", sum(self.uni.values()))
                cu = self.uni.get(prev, 0)
                l2 = l2 if cu else 0.0
                p = l2 * (self.bi.get(key, 0) / cu if cu else 0.0) + l1 * self.uni.get(w, 0) / n
                v = math.log(p + (1 - l2 - l1) / self.V)
            else:
                v = math.log((self.bi.get(key, 0) + 1) / (self.uni.get(prev, 0) + self.V))
            self._cache[key] = v
        return v

    def sentence_logp(self, tokens):
        toks = [self.BOS] + [w.lower() for w in tokens] + [self.EOS]
        return sum(self.logp(a, b) for a, b in zip(toks[:-1], toks[1:]))

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_cache"] = {}
        return d


# ============================================================================
# 5. TRANSFER STRUKTUR
# ============================================================================
class Tok(str):
    """Daun pohon: kata asli + penanda (indeks, reduplikasi)."""

    def __new__(cls, s, idx=0, redup=False):
        o = super().__new__(cls, s)
        o.idx, o.redup = idx, redup
        return o


class Slot:
    """Satu posisi pada lattice kalimat Inggris: alternatif (teks, skor leksikal)."""
    __slots__ = ("alts", "kind")

    def __init__(self, alts, kind="F"):
        self.alts = alts
        self.kind = kind

    def __repr__(self):
        return "Slot(%s)" % "|".join(t or "∅" for t, _ in self.alts)


def fixed(text, kind="F"):
    return Slot([(text, 0.0)], kind)


PRONOUN = {  # kata -> (nominatif, akusatif, posesif, orang, jamak)
    "saya": (["I"], ["me"], ["my"], 1, False), "aku": (["I"], ["me"], ["my"], 1, False),
    "ku": (["I"], ["me"], ["my"], 1, False),
    "kamu": (["you"], ["you"], ["your"], 2, False), "engkau": (["you"], ["you"], ["your"], 2, False),
    "kau": (["you"], ["you"], ["your"], 2, False), "mu": (["you"], ["you"], ["your"], 2, False),
    "anda": (["you"], ["you"], ["your"], 2, False),
    "dia": (["he", "she"], ["him", "her"], ["his", "her"], 3, False),
    "ia": (["he", "she"], ["him", "her"], ["his", "her"], 3, False),
    "beliau": (["he", "she"], ["him", "her"], ["his", "her"], 3, False),
    "nya": (["he", "she", "it"], ["him", "her", "it"], ["his", "her", "its"], 3, False),
    "kami": (["we"], ["us"], ["our"], 1, True), "kita": (["we"], ["us"], ["our"], 1, True),
    "mereka": (["they"], ["them"], ["their"], 3, True),
    "itu": (["that"], ["that"], ["that"], 3, False), "ini": (["this"], ["this"], ["this"], 3, False),
    "sini": (["here"], ["here"], ["here"], 3, False), "sana": (["there"], ["there"], ["there"], 3, False),
    "situ": (["there"], ["there"], ["there"], 3, False),
    "seseorang": (["someone"], ["someone"], ["someone's"], 3, False),
    "sesuatu": (["something"], ["something"], ["something's"], 3, False),
    "kalian": (["you"], ["you"], ["your"], 2, True),
    "siapa": (["who"], ["who"], ["whose"], 3, False), "apa": (["what"], ["what"], ["what"], 3, False),
}
CLITIC_WORDS = {"nya", "ku", "mu"}
DEMONSTRATIVE = {"itu": ("that", "those"), "ini": ("this", "these"), "tersebut": ("that", "those"),
                 "itulah": ("that", "those"), "inilah": ("this", "these")}
TITLES = {"presiden", "bapak", "ibu", "dokter", "profesor", "menteri", "kapten", "haji", "gubernur",
          "bupati", "raja", "ratu", "pak", "bu", "kak", "mas", "mbak", "ustaz", "dr"}
NUMBER_WORDS = {"nol": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7,
                "delapan": 8, "sembilan": 9, "sepuluh": 10, "sebelas": 11, "dua belas": 12,
                "seratus": 100, "seribu": 1000}
NUMBER_EN = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
             8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 100: "one hundred",
             1000: "one thousand"}
BIG_NUMBERS = {"ratus": "hundred", "ribu": "thousand", "juta": "million", "miliar": "billion",
               "triliun": "trillion", "puluh": "ten", "belas": "teen"}
SINGULAR_DET = {"sebuah": "a", "seorang": "a", "seekor": "a", "suatu": "a", "sebuah": "a",
                "sang": "the", "si": "the"}
QUANT = {  # kata -> (teks Inggris, jamak?)
    "banyak": ("many", True), "beberapa": ("some", True), "semua": ("all", True),
    "seluruh": ("all", True), "sejumlah": ("several", True), "berbagai": ("various", True),
    "aneka": ("various", True), "sebagian": ("some", True), "kebanyakan": ("most", True),
    "para": ("the", True), "setiap": ("every", False), "tiap": ("every", False),
    "segala": ("all", True), "sedikit": ("a few", True), "banyak sekali": ("so many", True),
    "salah satu": ("one of the", True), "salah seorang": ("one of the", True),
    "sepotong": ("a piece of", False), "secangkir": ("a cup of", False), "segelas": ("a glass of", False),
    "sebotol": ("a bottle of", False), "sepasang": ("a pair of", True), "semacam": ("a kind of", False),
}
QUANT_MASS = {"many": "much", "a few": "a little", "so many": "so much", "several": "some"}
AUXILIARIES = {"should", "am", "is", "are", "was", "were", "do", "does", "did", "will", "can", "could", "may", "might",
               "must", "cannot"}
DITRANSITIVE = {"memberi", "memberikan", "beri", "berikan", "mengirim", "kirim", "mengirimkan", "memberitahu"}
# verba dengan dua objek (penerima + benda): urutannya sama dengan bahasa Inggris (buy my sister a book)
DUA_OBJEK = DITRANSITIVE | {"membelikan", "belikan", "membuatkan", "buatkan", "mengambilkan", "ambilkan", "membawakan", "bawakan",
                            "meminjamkan", "pinjamkan", "meminjami", "pinjami", "menunjukkan", "tunjukkan", "mengajari", "ajari",
                            "mengajarkan", "mengirimi", "kirimi", "menawari", "menawarkan", "membacakan", "bacakan", "memasakkan",
                            "masakkan", "beri", "kasih", "memberi"}
INSAN = set("""ibu ayah bapak mama papa adik kakak kakek nenek paman bibi tante om anak istri suami teman sahabat pacar guru murid siswa
mahasiswa dosen dokter pasien perawat tetangga tamu orang bayi sepupu keponakan cucu saudara pelayan polisi petani pembeli pelanggan
karyawan pegawai bos atasan rekan keluarga putra putri kekasih kucing anjing""".split())
DIRECTION = {"keluar": "out", "kembali": "back", "masuk": "in", "pulang": "home", "menjadi": "into", "pergi": "away"}
BARE_COMPLEMENT = {"membantu", "bantu", "membiarkan", "biarkan", "membuat", "melihat", "mendengar", "lihat"}
VERB_TAGS = ("VBT", "VBI", "VBP", "VBL")
# --- pola kalimat tanya, perintah, dan sapaan -------------------------------------------------
WH_WORDS = {("di", "mana"): "where", ("ke", "mana"): "where", ("dari", "mana"): "where", ("dimana",): "where",
            ("kemana",): "where", ("kapan",): "when", ("kenapa",): "why", ("mengapa",): "why",
            ("bagaimana",): "how", ("berapa", "lama"): "how long", ("jam", "berapa"): "what time",
            ("pukul", "berapa"): "what time", ("berapa", "banyak"): "how much", ("berapa",): "how much",
            ("siapa",): "who", ("siapakah",): "who", ("apa",): "what", ("apakah",): "what",
            ("yang", "mana"): "which one", ("kapankah",): "when", ("dimanakah",): "where",
            ("di", "manakah"): "where", ("bagaimanakah",): "how", ("berapakah",): "how much"}
KAH_MODALS = {"bisa", "dapat", "boleh", "mau", "harus", "ingin", "sudah", "akan", "pernah", "perlu", "mampu"}
POLITE = {"tolong": "please", "mohon": "please", "silakan": "please", "silahkan": "please", "harap": "please"}
LETS = {"mari", "ayo", "marilah", "ayolah"}
PHRASES = {   # kalimat utuh / pembuka sebelum koma
    "terima kasih": "thank you", "terima kasih banyak": "thank you very much", "selamat pagi": "good morning",
    "selamat siang": "good afternoon", "selamat sore": "good afternoon", "selamat malam": "good evening",
    "selamat tidur": "good night", "selamat tinggal": "goodbye", "selamat jalan": "goodbye",
    "selamat datang": "welcome", "selamat": "congratulations", "sampai jumpa": "see you",
    "sampai jumpa besok": "see you tomorrow", "sampai nanti": "see you later", "apa kabar": "how are you",
    "bagaimana kabarmu": "how are you", "bagaimana kabar anda": "how are you", "maaf": "sorry",
    "permisi": "excuse me", "halo": "hello", "hai": "hi", "ya": "yes", "iya": "yes", "tidak": "no",
    "selamat ulang tahun": "happy birthday", "sama-sama": "you are welcome", "hati-hati": "be careful",
    "jam berapa sekarang": "what time is it now", "jam berapa ini": "what time is it", "benarkah": "really",
    "tentu saja": "of course", "tidak apa-apa": "it is all right", "selamat makan": "enjoy your meal",
    "berapa umurmu": "how old are you", "berapa usiamu": "how old are you", "tidak masalah": "no problem",
    "untuk apa": "what for", "tidak ada masalah": "no problem", "tidak mungkin": "impossible",
    "berapa umur kamu": "how old are you", "berapa umur anda": "how old are you", "oke": "okay",
}
TENSE_PAST_WORDS = {"sudah", "telah", "pernah"}
TENSE_FUT_WORDS = {"akan", "bakal"}
TENSE_PROG_WORDS = {"sedang", "tengah"}
PAST_ADV = {"kemarin", "tadi", "semalam", "dulu", "dahulu"}
FUT_ADV = {"besok", "nanti", "lusa", "kelak"}
MODAL_WORDS = {"bisa": "can", "dapat": "can", "mampu": "can", "harus": "must", "mesti": "must",
               "wajib": "must", "boleh": "may", "ingin": "want", "mau": "want", "hendak": "want",
               "perlu": "need", "seharusnya": "should", "harusnya": "should", "sebaiknya": "should"}
COPULA_WORDS = {"adalah", "merupakan", "ialah"}
TIME_NOUNS = {"hari": "day", "minggu": "week", "bulan": "month", "tahun": "year", "pagi": "morning",
              "malam": "night", "sore": "afternoon"}
AT_PLACES = {"sekolah", "kantor", "pasar", "toko", "pantai", "bandara", "stasiun", "terminal", "kampus",
             "universitas", "halte", "pelabuhan"}
CLAUSE_LABELS = {"S", "SINV", "CP", "RPN", "SBAR", "SBARQ", "SQ", "FRAG"}


def parse_number(words):
    """['tiga', 'puluh', 'lima'] -> 35; None bila bukan bilangan."""
    total = cur = 0
    for w in words:
        if w in NUMBER_WORDS:
            v = NUMBER_WORDS[w]
            cur, total = (cur, total) if False else ((0, total + v) if v == 1000 else (cur + v, total))
        elif w == "belas": cur += 10
        elif w == "puluh": cur = cur - cur % 10 + (cur % 10) * 10
        elif w == "ratus": cur = (cur or 1) * 100
        elif w in ("ribu", "juta", "miliar"):
            total, cur = total + (cur or 1) * {"ribu": 10 ** 3, "juta": 10 ** 6, "miliar": 10 ** 9}[w], 0
        else:
            return None
    return total + cur


def number_en(n):
    """35 -> thirty-five."""
    ones = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
            "sixteen seventeen eighteen nineteen").split()
    tens = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
    if n < 20: return ones[n]
    if n < 100: return tens[n // 10] + ("-" + ones[n % 10] if n % 10 else "")
    for size, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return number_en(n // size) + " " + name + (" " + number_en(n % size) if n % size else "")


def num_value(w):
    w = w.lower()
    if " " in w:
        return parse_number(w.split())
    if w in NUMBER_WORDS:
        return NUMBER_WORDS[w]
    t = w.replace(".", "").replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def be_form(tense, subj):
    plural = subj.get("plural") or subj.get("person") == 2
    if tense == "past":
        return "were" if plural else "was"
    if subj.get("person") == 1 and not subj.get("plural"):
        return "am"
    return "are" if plural else "is"


def do_form(tense, subj):
    if tense == "past":
        return "did"
    return "do" if (subj.get("plural") or subj.get("person") in (1, 2)) else "does"


class Clause:
    """Keadaan satu klausa selama transfer."""

    def __init__(self, scan, node_label):
        self.scan = scan
        self.label = node_label
        self.subj = None
        self.plan = None
        self.chain_done = False
        self.seen_verb = False
        self.copula_checked = False
        self.end_adverbs = []

    def get_plan(self):
        if self.plan is None:
            self.plan = make_plan(self.scan, self.subj or {"person": 3, "plural": False})
        return self.plan


MODAL_CHAIN = {"can": ("can", ["be", "able", "to"]), "must": ("must", ["have", "to"]),
               "may": ("may", ["be", "allowed", "to"]), "want": ("want", ["want", "to"]),
               "need": ("need", ["need", "to"]), "should": ("should", ["should"])}


def make_plan(sc, subj):
    """Rencana verba, termasuk kalimat tanya (bantu 'do' bila belum ada kata kerja bantu)."""
    if sc["modal"] == "should":
        be = ["be"] if sc["copula"] or sc["passive"] else []
        return ["should"] + (["not"] if sc["neg"] else []) + be, \
            "none" if sc["copula"] else ("pp" if sc["passive"] else "base")
    chain, form = _base_plan(sc, subj)
    if sc.get("modal_main") and chain and chain[-1] == "to":      # 'mau kopi' -> want coffee
        chain, form = chain[:-1], "none"
    if sc.get("question"):
        if chain and chain[0] == "cannot":
            chain = ["can", "not"] + chain[1:]
        if not chain:
            chain, form = [do_form(sc["tense"], subj)], "base"
        elif chain[0] not in AUXILIARIES:
            base = {"wants": "want", "wanted": "want", "needs": "need", "needed": "need", "had": "have"}
            chain = [do_form(sc["tense"], subj), base.get(chain[0], chain[0])] + chain[1:]
    return chain, form


def _base_plan(sc, subj):
    """Rantai auxiliary + bentuk kata kerja utama untuk kalimat berita."""
    tense, neg, prog, modal = sc["tense"], sc["neg"], sc["prog"], sc["modal"]
    cop, passive = sc["copula"], sc["passive"]
    pl3 = not (subj.get("plural") or subj.get("person") in (1, 2))
    n = ["not"] if neg else []
    chain, form = [], "base"
    if modal and (cop or passive):
        # modal + 'be': harus diperbaiki -> must be repaired
        m, want = MODAL_CHAIN[modal]
        if tense == "future": chain = ["will"] + n + want + ["be"]
        elif modal in ("want", "need"): chain = ([do_form(tense, subj), "not", modal, "to", "be"] if neg else
                                                 [verb_past(modal) if tense == "past" else
                                                  (verb_3sg(modal) if pl3 else modal), "to", "be"])
        else: chain = (["cannot"] if neg and m == "can" and tense != "past" else
                       [{"can": "could", "may": "might"}.get(m, m) if tense == "past" else m] + n) + ["be"]
        form = "none" if cop else "pp"
    elif modal and not cop and not passive:
        want = {"want": "want", "need": "need"}.get(modal)
        if tense == "future":
            ext = {"can": ["be", "able", "to"], "must": ["have", "to"], "may": ["be", "allowed", "to"],
                   "want": ["want", "to"], "need": ["need", "to"]}[modal]
            chain = ["will"] + n + ext
        elif tense == "past":
            if modal == "can": chain = ["could"] + n
            elif modal == "may": chain = ["might"] + n
            elif modal == "must": chain = ["did", "not", "have", "to"] if neg else ["had", "to"]
            else: chain = ["did", "not", want, "to"] if neg else [verb_past(want), "to"]
        else:
            if modal == "can": chain = ["cannot"] if neg else ["can"]
            elif modal == "may": chain = ["may"] + n
            elif modal == "must": chain = [do_form("present", subj), "not", "have", "to"] if neg else ["must"]
            else: chain = [do_form("present", subj), "not", want, "to"] if neg else \
                [verb_3sg(want) if pl3 else want, "to"]
        form = "base"
    elif tense == "future":
        chain = ["will"] + n
        if cop or passive:
            chain.append("be")
        form = "none" if cop else ("pp" if passive else "base")
    elif prog and not cop and not passive:
        chain = [be_form(tense, subj)] + n
        form = "ing"
    elif cop:
        chain = [be_form(tense, subj)] + n
        form = "none"
    elif passive:
        chain = [be_form(tense, subj)] + n
        form = "pp"
    else:
        if neg:
            chain = [do_form(tense, subj), "not"]
            form = "base"
        else:
            chain = []
            form = "past" if tense == "past" else ("3sg" if pl3 else "base")
    return chain, form


def scan_leaves(node, stop_labels=CLAUSE_LABELS, is_root=True):
    """Daun-daun milik klausa ini (tidak masuk klausa bersarang), urut dari kiri."""
    if _is_preterminal(node):
        yield node
        return
    if not is_root and node.label() in stop_labels:
        return
    for ch in node:
        if isinstance(ch, Tree):
            yield from scan_leaves(ch, stop_labels, False)


def scan_tense(leaves):
    """Penanda kala dalam urutan daun -> dict analisis klausa."""
    sc = {"tense": None, "prog": False, "neg": False, "modal": None, "passive": False,
          "copula": False, "has_verb": False, "yet": False, "time_tense": None, "first_verb": None,
          "exist": False}
    for lf in leaves:
        tag, w = lf.label(), str(lf[0]).lower()
        if tag == "TAME":
            if w in TENSE_PROG_WORDS: sc["prog"] = True
            elif w in TENSE_FUT_WORDS: sc["tense"] = sc["tense"] or "future"
            elif w in TENSE_PAST_WORDS: sc["tense"] = sc["tense"] or "past"
            elif w == "belum":
                sc["neg"], sc["yet"] = True, True
                sc["tense"] = sc["tense"] or "past"
            elif w in MODAL_WORDS and not sc["modal"]:
                sc["modal"] = MODAL_WORDS[w]
        elif tag == "NEG":
            sc["neg"] = True
            if w.startswith("bukan"):
                sc["copula"] = True
        elif tag == "ADV":
            if w in PAST_ADV and not sc["time_tense"]: sc["time_tense"] = "past"
            elif w in FUT_ADV and not sc["time_tense"]: sc["time_tense"] = "future"
        elif tag in ("VBT", "VBI", "VBP", "VBL") and not sc["has_verb"]:
            sc["has_verb"] = True
            sc["first_verb"] = (lf[0], tag)
            if w == "ada":
                sc["exist"] = sc["copula"] = True
            elif tag == "VBL" or w in COPULA_WORDS:
                sc["copula"] = True
            elif w.startswith("di") and tag in ("VBP", "VBT") and len(w) > 4:
                sc["passive"] = True
    sc["tense"] = sc["tense"] or sc["time_tense"]
    return sc


def attach_owner(tree):
    """Pindahkan pronomina pemilik yang terlepas ke dalam frasa nominanya.

    [VP menggambar [NP rumah baru]] [NP mereka]  ->  [VP menggambar [NP rumah baru mereka]]
    Tidak berlaku bila pronomina itu subjek klausa berikutnya atau penerima (memberi ... saya).
    """
    t = tree.copy(deep=True)
    pos = t.pos()
    tags, low = [x for _, x in pos], [str(w).lower() for w, _ in pos]
    verb_like = VERB_TAGS + ("TAME", "NEG")
    for i in range(1, len(pos)):
        if tags[i] != "PRN" or low[i] in ("itu", "ini", "apa", "siapa") or low[i] not in PRONOUN:
            continue
        if not (tags[i - 1] == "NNO" or (tags[i - 1] == "ADJ" and i > 1 and tags[i - 2] == "NNO")):
            continue
        nxt = tags[i + 1:i + 3] + ["", ""]
        if nxt[0] in verb_like or (nxt[0] == "ADV" and nxt[1] in verb_like + ("ADJ",)):
            continue
        if any(w in DITRANSITIVE for w in low[max(0, i - 4):i]):
            continue
        p, q = t.leaf_treeposition(i), t.leaf_treeposition(i - 1)
        if p[:-2] == q[:-2]:                                  # sudah satu frasa
            if t[p[:-2]].label() == "PP":
                t[p[:-1]].set_label("PRK")
            continue
        leaf = Tree("PRK", [t[p]])
        home = q[:-2]
        if t[home].label() not in ("NP", "PP"):               # adjektiva di dalam ADJP
            home = home[:-1]
            at = q[len(home)] + 1
        else:
            at = q[-2] + 1
        node = p[:-1]                                         # hapus dari tempat lama beserta induk kosong
        while len(node) > 1 and len(t[node[:-1]]) == 1:
            node = node[:-1]
        del t[node]
        t[home].insert(at, leaf)
    return t


def split_recipient(tree):
    """membelikan [adik sepeda baru] -> membelikan [adik] [sepeda baru]: penerima dipisah dari bendanya."""
    t = tree
    low = [str(w).lower() for w in t.leaves()]
    tags = [p for _, p in t.pos()]
    n = len(low)
    for i in range(n - 2):
        if low[i] not in DUA_OBJEK or tags[i] not in VERB_TAGS:
            continue
        j = i + 1
        if low[j] in INSAN or (tags[j] == "NNO" and low[j].split("-")[0] in INSAN):
            j += 1
            if j < n and tags[j] in ("PRN", "PRK"):
                j += 1
        elif tags[j] == "PRN":
            j += 1
        elif tags[j] == "NNP":
            while j < n and tags[j] == "NNP":
                j += 1
        else:
            continue
        if j < n and tags[j] == "ART":
            j += 1
        if j >= n or tags[j] not in ("NNO", "NUM", "KUA", "NNP"):
            continue
        a, b = t.leaf_treeposition(i + 1), t.leaf_treeposition(j)
        k = next(q for q in range(len(a)) if a[q] != b[q])            # simpul terendah yang memuat keduanya
        home = a[:k]
        if t[home].label() not in ("NP",) + tuple(CLAUSE_LABELS) or t.leaf_treeposition(i)[:k] == home:
            continue
        span = [t[t.leaf_treeposition(q)[:-1]] for q in range(i + 1, j)]
        for q in range(j - 1, i, -1):                                 # hapus penerima dari frasa lama
            node = t.leaf_treeposition(q)[:-1]
            while len(node) > k + 1 and len(t[node[:-1]]) == 1:
                node = node[:-1]
            del t[node]
        rest = t[home]
        if len(rest) == 1 and isinstance(rest[0], Tree) and rest[0].label() == "NP":
            rest = rest[0]
        elif rest.label() != "NP":                                    # terurai sebagai klausa: [kami [rumah barunya]]
            rest = Tree("NP", list(rest))
        parent, at = t[home[:-1]], home[-1]
        parent[at] = rest
        parent.insert(at, Tree("NP", span))
        break
    return t


class Transferer:
    """Aturan transfer pohon ICON -> lattice kalimat Inggris."""

    def __init__(self, translator):
        self.T = translator

    # -- antarmuka -----------------------------------------------------------
    def run(self, tree, global_scan, mode=None, wh=None, wh_copula=False):
        """mode: None | 'question' | 'imperative'; wh: kata tanya Inggris yang ditaruh di depan."""
        self.unknown = []
        self.infinitive = False
        self.words = [str(w).lower() for w in tree.leaves()]
        self.tags = [t for _, t in tree.pos()]
        self.pending = mode
        self.wh_copula = wh_copula
        self.wh_text = wh if wh_copula else None
        self.global_tense = global_scan["tense"] or "present"
        root = Clause(self._enrich(dict(global_scan, tense=self.global_tense)), tree.label())
        slots = self.node(tree, root, None)
        slots = self._put_end_adverbs(slots, root.end_adverbs)
        slots = self._compare(slots)
        if mode == "question":                       # inversi: kata kerja bantu ke depan subjek
            k = next((i for i, s in enumerate(slots) if s.kind == "AUX"), None)
            if k is not None:
                slots.insert(0, slots.pop(k))
        if wh and not wh_copula:
            slots.insert(0, fixed(wh))
        return slots

    def _enrich(self, sc):
        """Lengkapi analisis klausa: verba 'be ...' (terlambat -> be late) dan 'mau' + nomina."""
        if sc["first_verb"] and not sc["copula"] and not sc["passive"]:
            cands, found = self.T.candidates(*sc["first_verb"])
            if found and max(cands, key=lambda c: c[1])[0].startswith("be "):
                sc["copula"] = True
                sc["be_rest"] = max(cands, key=lambda c: c[1])[0][3:]
        if sc["modal"] in ("want", "need") and not sc["has_verb"]:
            sc["modal_main"] = sc["has_verb"] = True
        return sc

    def _compare(self, slots):
        """lebih/paling + adjektiva -> bentuk perbandingan (bigger, the biggest)."""
        out = []
        for s in slots:
            if out and out[-1].kind == "CMP" and s.alts and all(t in self.T.adjectives for t, _ in s.alts):
                sup = out.pop().alts[0][0] == "most"
                s = Slot([(("the " if sup else "") + comparative(t, sup), sc) for t, sc in s.alts], "X")
            out.append(s)
        return out

    def prk_role(self, tok):
        """Klitika sesudah verba/preposisi adalah objek (melihatnya -> see him), selain itu pemilik."""
        i = getattr(tok, "idx", 0)
        return "obj" if i > 0 and self.tags[i - 1] in VERB_TAGS + ("PPO", "CSN") else "poss"

    @staticmethod
    def _put_end_adverbs(slots, advs):
        tail = []
        while slots and slots[-1].kind == "P":
            tail.insert(0, slots.pop())
        return slots + [fixed(w) for w in advs] + tail

    def clause_scan(self, node):
        sc = scan_tense(scan_leaves(node))
        sc["tense"] = sc["tense"] or self.global_tense
        return self._enrich(sc)

    # -- penyebaran per jenis simpul ------------------------------------------
    def node(self, node, cl, role):
        if _is_preterminal(node):
            return self.leaf(node, cl, role)
        lab = node.label()
        if lab in CLAUSE_LABELS:
            return self.clause(node, cl)
        if lab == "NP":
            return self.np(node, cl, role or self._role(cl))
        if lab == "PP":
            return self.pp(node, cl)
        if lab == "ADJP":
            return self.adjp(node, cl)
        if lab == "VP":
            return self.seq(node, cl)
        return self.seq(node, cl)

    def _role(self, cl):
        return "subj" if (not cl.seen_verb and cl.subj is None) else "obj"

    def seq(self, node, cl):
        out = []
        for ch in node:
            if getattr(cl, "agent_pending", False):
                is_np = (isinstance(ch, Tree) and ch.label() == "NP") or \
                        (_is_preterminal(ch) and ch.label() in ("NNP", "NNO", "PRN"))
                if is_np:
                    out.append(fixed("by"))
                cl.agent_pending = False
            out += self.node(ch, cl, "obj" if (isinstance(ch, Tree) and ch.label() == "NP") else None)
            out += self._maybe_copula(cl, ch)
        return out

    def clause(self, node, parent):
        if node is None:
            return []
        sc = self.clause_scan(node)
        # klausa anak mewarisi kala induk bila tidak punya penanda sendiri
        cl = Clause(sc, node.label())
        out = []
        for ch in node:
            out += self.node(ch, cl, None)
            out += self._maybe_copula(cl, ch)
        return self._put_end_adverbs(out, cl.end_adverbs)

    def _maybe_copula(self, cl, child):
        """Sisipkan 'be' sesudah subjek bila klausa tidak punya kata kerja."""
        sc = cl.scan
        if cl.chain_done or cl.copula_checked or cl.subj is None:
            return []
        if sc["has_verb"] and not sc["copula"]:
            return []
        if sc["has_verb"] is False:
            sc["copula"] = True
        if not sc["copula"]:
            return []
        cl.copula_checked = True
        return self.emit_chain(cl)

    # -- rantai auxiliary -------------------------------------------------------
    def emit_chain(self, cl):
        if cl.chain_done:
            return []
        cl.chain_done = True
        sc = cl.scan
        if self.pending and cl.label not in ("RPN", "CP", "SBAR"):
            mode, self.pending = self.pending, None
            if mode == "imperative" and cl.subj is None:
                cl.plan = (["do", "not"] if sc["neg"] else [], "base")
                return [fixed(w) for w in cl.plan[0]]
            sc["question"] = mode == "question"
        if sc["exist"] and cl.subj is None and cl.label not in ("RPN", "CP", "SBAR"):   # ada X -> there is X
            cl.plan = ([], "none")
            if sc["tense"] == "future":
                out = [fixed("there"), fixed("will", "AUX"), fixed("be")]
            elif sc["tense"] == "past":
                out = [fixed("there"), Slot([("was", -0.1), ("were", -0.4)], "AUX")]
            else:
                nxt = next((x for x in self.words[self.words.index("ada") + 1:]), "") if "ada" in self.words else ""
                many = QUANT.get(nxt, ("", False))[1] or (num_value(nxt) or 1) > 1
                out = [fixed("there"), fixed("are", "AUX") if many else Slot([("is", -0.1), ("are", -0.4)], "AUX")]
            cl.exist_neg = sc["neg"]
            return out + ([fixed("no")] if sc["neg"] else [])
        chain, _ = cl.get_plan()
        return [fixed(w, "AUX" if i == 0 and w in AUXILIARIES else "F") for i, w in enumerate(chain)]

    # -- daun ------------------------------------------------------------------
    def leaf(self, node, cl, role):
        tag, tok = node.label(), node[0]
        w = str(tok).lower()
        if tag == "PUN":
            return [fixed(str(tok), "P")]
        if tag == "PAR":
            return []
        if tag == "NEG":
            out = self.emit_chain(cl)
            return out
        if tag == "TAME":
            return self.tame(node, cl)
        if tag in ("VBT", "VBI", "VBP", "VBL"):
            return self.verb(node, cl)
        if tag == "NNO" or (tag == "PRN" and role is None):
            return self.np(Tree("NP", [node]), cl, role or self._role(cl))
        if tag == "NNP":
            return [self.name_slot(tok)]
        if tag == "PRN":
            return [self.pron_slot(tok, role or "obj")]
        if tag in ("PRK",) or (tag == "ART" and w in CLITIC_WORDS):
            return [self.pron_slot(tok, self.prk_role(tok))]
        if tag == "NUM":
            return [self.num_slot(tok)]
        if tag == "ART":
            return self.art_leaf(tok)
        if tag == "KUA":
            q = QUANT.get(w)
            return [fixed(q[0])] if q else [self.lex_slot(tok, tag)]
        i = getattr(tok, "idx", 0)
        if w == "untuk" and next((x for x in self.tags[i + 1:] if x not in ("ADV", "NEG", "TAME")), None) in VERB_TAGS:
            self.infinitive = True
            return [fixed("to")]
        if w == "dari" and "lebih" in self.words[max(0, i - 4):i]:
            return [fixed("than")]
        if w == "kalau" and i and self.tags[i - 1] in VERB_TAGS:
            return [fixed("that")]
        if tag == "ADV" and w in ("lebih", "paling"):
            return [fixed("more" if w == "lebih" else "most", "CMP")]
        if tag == "PRR" and w != "yang" and self.T.candidates(tok, tag)[1]:
            return [self.lex_slot(tok, tag)]
        if tag == "PRR":
            return [Slot([("that", -0.2), ("which", -1.0), ("who", -1.2)], "F")]
        return [self.lex_slot(tok, tag)]

    def tame(self, node, cl):
        tok = node[0]
        w = str(tok).lower()
        sc = cl.scan
        if w in TENSE_PROG_WORDS or w in TENSE_FUT_WORDS or w in MODAL_WORDS or w == "belum":
            out = self.emit_chain(cl)
            if w == "belum":
                cl.end_adverbs.append("yet")
            return out
        if w in TENSE_PAST_WORDS:
            return []
        return [self.lex_slot(tok, "TAME")]

    # -- kata kerja ------------------------------------------------------------
    def verb(self, node, cl):
        tag, tok = node.label(), node[0]
        w = str(tok).lower()
        sc = cl.scan
        out = []
        first_verb = not cl.seen_verb
        cl.seen_verb = True
        prev, cl.last_verb = getattr(cl, "last_verb", None), w
        cl.prev_verb = prev
        if self.infinitive:                          # untuk + verba -> to + bentuk dasar
            self.infinitive, cl.chain_done = False, True
            if w.startswith("di") and tag in ("VBP", "VBT") and len(w) > 4:
                return [fixed("be"), self.verb_slot(tok, tag, "pp", passive=True)]
            return [self.verb_slot(tok, tag, "base", passive=False)]
        if not cl.chain_done and first_verb:
            out += self.emit_chain(cl)
        elif not first_verb:
            return self.second_verb(tok, tag, cl)
        chain, form = cl.get_plan()
        if first_verb and sc.get("be_rest"):
            return out + [fixed(sc["be_rest"])]
        if sc["copula"] and (tag == "VBL" or w in COPULA_WORDS or w == "ada"):
            return out
        if form == "none":
            return out
        out.append(self.verb_slot(tok, tag, form, passive=sc["passive"]))
        if sc["passive"]:
            cl.agent_pending = True          # NP langsung setelah verba pasif = agen -> 'by'
        return out

    def second_verb(self, tok, tag, cl):
        """Verba kedua dalam klausa: sejajar (dan/koma), arah (keluar), atau pelengkap (to + verba)."""
        w, i = str(tok).lower(), getattr(tok, "idx", 0)
        before = self.tags[i - 1] if i else None
        form = cl.get_plan()[1]
        if before in ("CCN", "PUN") and form in ("base", "3sg", "past", "ing"):
            return [self.verb_slot(tok, tag, form, passive=False)]
        if w in DIRECTION and before in VERB_TAGS + ("PRK", "NNO", "PRN", "NNP"):
            return [fixed(DIRECTION[w])]
        if w.startswith("di") and tag in ("VBP", "VBT") and len(w) > 4:
            return [self.verb_slot(tok, tag, "pp", passive=True)]
        prev = cl.prev_verb or ""
        if prev in ("pergi", "berhenti", "suka", "menyukai", "terus", "mulai", "menikmati"):
            return [self.verb_slot(tok, tag, "ing", passive=False)]
        if prev in BARE_COMPLEMENT:
            return [self.verb_slot(tok, tag, "base", passive=False)]
        return [fixed("to"), self.verb_slot(tok, tag, "base", passive=False)]

    def verb_slot(self, tok, tag, form, passive):
        cands, found = self.T.candidates(tok, tag)
        if not found:
            self.unknown.append(str(tok))
            return Slot([(str(tok), -6.0)], "V")
        alts = []
        for lemma, sc in cands:
            if lemma.startswith("be ") and len(lemma) > 3:   # mis. 'be located'
                alts.append((lemma if form == "base" else lemma[3:], sc))
                continue
            surf = {"base": lemma, "3sg": verb_3sg(lemma), "past": verb_past(lemma),
                    "pp": verb_pp(lemma), "ing": verb_ing(lemma)}.get(form, lemma)
            alts.append((surf, sc))
        return Slot(alts, "V")

    # -- leksikal umum -----------------------------------------------------------
    def lex_slot(self, tok, tag, form=None):
        cands, found = self.T.candidates(tok, tag)
        if not found:
            self.unknown.append(str(tok))
            return Slot([(str(tok), -6.0)], "X")
        return Slot(list(cands), "X")

    def noun_slot(self, tok, plural):
        cands, found = self.T.candidates(tok, "NNO")
        if not found:
            self.unknown.append(str(tok))
            return Slot([(str(tok), -6.0)], "N")
        alts = []
        for lemma, sc in cands:
            surf = pluralize(lemma) if (plural and not is_uncountable(lemma)) else lemma
            alts.append((surf, sc))
        return Slot(alts, "N")

    def name_slot(self, tok):
        w = str(tok)
        cands, found = self.T.candidates(tok, "NNP")
        if found:
            return Slot([(w if c == w.lower() else (c.capitalize() if c.islower() and w[:1].isupper()
                          and not self.T.dic.has(w) else c), s) for c, s in cands], "NAME")
        if w[:1].islower():
            w = w[:1].upper() + w[1:]
        return Slot([(w, 0.0)], "NAME")

    def pron_slot(self, tok, role):
        w = str(tok).lower()
        if w not in PRONOUN:
            return self.lex_slot(tok, "PRN")
        if self.wh_text and getattr(tok, "idx", -1) == 0:
            return fixed(self.wh_text)
        nom, acc, poss, person, plural = PRONOUN[w]
        forms = {"subj": nom, "obj": acc, "poss": poss}.get(role, acc)
        return Slot([(f, -0.1 * i) for i, f in enumerate(forms)], "PRON")

    def num_slot(self, tok):
        w = str(tok).lower()
        if w in SINGULAR_DET:
            return fixed(SINGULAR_DET[w])
        v = num_value(w)
        if " " in w and v is not None:
            return fixed(number_en(v))
        if v is not None and isinstance(v, float) and v == int(v) and int(v) in NUMBER_EN and not any(c.isdigit() for c in w):
            return fixed(NUMBER_EN[int(v)])
        if w in BIG_NUMBERS:
            return fixed(BIG_NUMBERS[w])
        if any(c.isdigit() for c in w):
            return fixed(str(tok))
        return self.lex_slot(tok, "NUM")

    def art_leaf(self, tok):
        w = str(tok).lower()
        if w in DEMONSTRATIVE:
            return [fixed(DEMONSTRATIVE[w][0])]
        if w in SINGULAR_DET:
            return [fixed(SINGULAR_DET[w])]
        if w == "para":
            return [fixed("the")]
        return [self.lex_slot(tok, "ART")]

    # -- frasa nomina ----------------------------------------------------------
    def _flatten_np(self, node):
        """Ratakan FN bersarang bila sisanya hanya pewatas: [FN buku merah] itu; [FN keluarga] yang miskin."""
        kids = list(node)
        if not (len(kids) > 1 and isinstance(kids[0], Tree) and kids[0].label() == "NP"):
            return node
        if any(_is_preterminal(c) and c.label() == "CCN" for c in kids + list(kids[0])):
            return node
        if not any(_is_preterminal(c) and c.label() in ("NNO", "NNP") for c in kids[0]):
            return node
        mod = lambda c: ((_is_preterminal(c) and c.label() in ("ART", "PRK", "ADJ", "PRN"))
                         or self._adj_relative(c) or (c.label() == "NP" and [x for _, x in c.pos()] == ["PRN"]))
        return Tree("NP", list(kids[0]) + kids[1:]) if all(mod(c) for c in kids[1:]) else node

    @staticmethod
    def _adj_relative(c):
        """Klausa relatif yang hanya berisi 'yang' + adjektiva (yang sangat besar)."""
        if _is_preterminal(c) or c.label() not in CLAUSE_LABELS:
            return False
        pos = c.pos()
        return (len(pos) > 1 and pos[0][1] == "PRR" and pos[-1][1] == "ADJ"
                and all(t in ("ADJ", "ADV") and str(w).lower() not in ("lebih", "paling") for w, t in pos[1:]))

    def np(self, node, cl, role):
        node = self._flatten_np(node)
        kids = list(node)
        cc = [i for i, c in enumerate(kids)
              if _is_preterminal(c) and c.label() == "CCN" and str(c[0]).lower() in ("dan", "atau", "serta")]
        if cc and 0 < cc[0] < len(kids) - 1:
            groups, cur, words = [], [], []
            for c in kids:
                if _is_preterminal(c) and c.label() == "CCN" and str(c[0]).lower() in ("dan", "atau", "serta"):
                    groups.append(cur); words.append(str(c[0]).lower()); cur = []
                else:
                    cur.append(c)
            groups.append(cur)
            if all(groups):
                out = []
                for gi, g in enumerate(groups):
                    sub = g[0] if (len(g) == 1 and isinstance(g[0], Tree) and g[0].label() == "NP") else Tree("NP", g)
                    out += self.np(sub, cl, role)
                    if gi < len(words):
                        out.append(fixed("or" if words[gi] == "atau" else "and"))
                if role == "subj":
                    cl.subj = {"person": 3, "plural": True}
                return out
        # ungkapan waktu 'setiap hari' -> keterangan di akhir klausa ('every day')
        kids = list(node)
        for i in range(len(kids) - 1):
            a, b = kids[i], kids[i + 1]
            if (_is_preterminal(a) and a.label() == "KUA" and str(a[0]).lower() in ("setiap", "tiap")
                    and _is_preterminal(b) and str(b[0]).lower() in TIME_NOUNS):
                cl.end_adverbs.append("every " + TIME_NOUNS[str(b[0]).lower()])
                rest = kids[:i] + kids[i + 2:]
                return self.np(Tree("NP", rest), cl, role) if rest else []
        # QP yang menelan adverbia waktu: angkat ADV keluar, sisanya tetap bagian FN
        hoisted, flat_kids = [], []
        for c in kids:
            if isinstance(c, Tree) and c.label() == "QP":
                for lf in c:
                    if _is_preterminal(lf) and lf.label() == "ADV":
                        hoisted += self.leaf(lf, cl, None)
                    else:
                        flat_kids.append(lf)
            else:
                flat_kids.append(c)
        if hoisted:
            return hoisted + self.np(Tree("NP", flat_kids), cl, role)
        parts = []
        coordinated = False
        for ch in node:
            if _is_preterminal(ch):
                tag, tok = ch.label(), ch[0]
                w = str(tok).lower()
                if tag == "NNO": parts.append(("N", tok))
                elif tag == "NNP": parts.append(("NAME", tok))
                elif tag == "PRN":
                    if any(c in ("N", "NAME") for c, _ in parts) and w not in ("itu", "ini"):
                        parts.append(("POSS", self.pron_slot(tok, "poss")))
                    else:
                        parts.append(("PRON", tok))
                        if role == "subj" and cl.subj is None and w in PRONOUN:
                            cl.subj = {"person": PRONOUN[w][3], "plural": PRONOUN[w][4]}
                elif tag == "ADJ": parts.append(("ADJ", self.lex_slot(tok, "ADJ")))
                elif tag == "ART":
                    if w in DEMONSTRATIVE: parts.append(("DEM", w))
                    elif w in CLITIC_WORDS: parts.append(("POSS", self.pron_slot(tok, "poss")))
                    elif w == "para": parts.append(("QUANT", ("the", True)))
                    elif w in SINGULAR_DET: parts.append(("DETA", SINGULAR_DET[w]))
                    else: parts.append(("OTHER", self.art_leaf(tok)))
                elif tag == "PRK": parts.append(("POSS", self.pron_slot(tok, self.prk_role(tok))))
                elif tag == "KUA":
                    q = QUANT.get(w)
                    parts.append(("QUANT", q) if q else ("OTHER", [self.lex_slot(tok, tag)]))
                elif tag == "NUM":
                    if w in SINGULAR_DET: parts.append(("DETA", SINGULAR_DET[w]))
                    else: parts.append(("NUM", tok))
                elif tag == "CCN":
                    coordinated = coordinated or w == "dan"
                    parts.append(("OTHER", self.leaf(ch, cl, role)))
                else:
                    parts.append(("OTHER", self.leaf(ch, cl, role)))
            else:
                lab = ch.label()
                if lab == "NP":
                    leaves = list(ch.pos())
                    if len(leaves) == 1 and leaves[0][1] == "PRN" and any(p[0] in ("N", "NAME") for p in parts):
                        parts.append(("POSS", self.pron_slot(leaves[0][0], "poss")))
                    else:
                        sub = self.np(ch, cl, role)
                        parts.append(("NPX", sub))
                elif lab == "ADJP":
                    parts.append(("ADJ", self.adjp(ch, cl)))
                elif self._adj_relative(ch) and any(p[0] == "N" for p in parts):
                    parts.append(("ADJ", [self.lex_slot(w, t) for w, t in ch.pos()[1:]]))
                else:
                    parts.append(("POST", self.node(ch, cl, None)))
        return self._assemble_np(parts, cl, role, coordinated)

    def _assemble_np(self, parts, cl, role, coordinated):
        cats = [c for c, _ in parts]
        nouns = [(i, p) for i, (c, p) in enumerate(parts) if c in ("N", "NAME")]
        # Tidak ada nomina: biarkan urutan (mis. NP berisi PRN atau NP bersarang)
        if not nouns:
            out = []
            for c, p in parts:
                if c == "PRON":
                    sl = self.pron_slot(p, role)
                    out.append(sl)
                    if role == "subj" and cl.subj is None:
                        w = str(p).lower()
                        if w in PRONOUN:
                            cl.subj = {"person": PRONOUN[w][3], "plural": PRONOUN[w][4]}
                elif c in ("NPX", "POST", "OTHER"):
                    out += p
                elif c == "ADJ":
                    out.append(p) if isinstance(p, Slot) else out.extend(p)
                elif c == "DEM":
                    out.append(fixed(DEMONSTRATIVE[p][0]))
                elif c == "NUM":
                    out.append(self.num_slot(p))
                elif c == "QUANT":
                    out.append(fixed(p[0]))
                elif c == "DETA":
                    out.append(fixed(p))
                elif c == "POSS":
                    out.append(p)
            if role == "subj" and cl.subj is None:
                cl.subj = {"person": 3, "plural": coordinated}
            return out
        # --- NP dengan nomina ---
        dem = next((p for c, p in parts if c == "DEM"), None)
        poss = next((p for c, p in parts if c == "POSS"), None)
        quant = next((p for c, p in parts if c == "QUANT"), None)
        num = next((p for c, p in parts if c == "NUM"), None)
        deta = next((p for c, p in parts if c == "DETA"), None)
        first_noun_tok = nouns[0][1]
        redup = getattr(first_noun_tok, "redup", False)
        plural = redup or (quant is not None and quant[1])
        if num is not None:
            v = num_value(str(num))
            plural = plural or (v is None or v != 1) or str(num).lower() in BIG_NUMBERS
        # kelompok nomina (urutan Indonesia: inti dulu)
        noun_items = [(c, p) for c, p in parts if c in ("N", "NAME")]
        is_name = all(c == "NAME" for c, _ in noun_items)
        head_slots = self._noun_group(noun_items, plural)
        if quant is not None and quant[0] in QUANT_MASS and head_slots \
                and all(is_uncountable(t) for t, _ in head_slots[-1].alts):
            quant = (QUANT_MASS[quant[0]], quant[1])
        pre = []
        if deta is not None and dem is None:
            pre.append(fixed(deta))
        if dem is not None:
            pre.append(fixed(DEMONSTRATIVE[dem][1 if plural else 0]))
        if poss is not None:
            pre.append(poss)
        if quant is not None:
            pre.append(fixed(quant[0]))
        if num is not None:
            pre.append(self.num_slot(num))
        # kata sifat: urutan dibalik
        adjs = [p for c, p in parts if c == "ADJ"]
        adj_slots = []
        for a in reversed(adjs):
            adj_slots += [a] if isinstance(a, Slot) else a
        # artikel bila tidak ada penentu
        art = []
        has_det = any(x is not None for x in (dem, poss, quant, num, deta))
        if getattr(cl, "exist_neg", False):              # 'there is no X': tanpa artikel
            has_det, cl.exist_neg = True, False
        if head_slots and all(t in NO_ARTICLE for t, _ in head_slots[-1].alts):
            has_det = True
        if not has_det and not is_name:
            head_lemmas = [t for t, _ in head_slots[-1].alts] if head_slots else []
            unc = bool(head_lemmas) and all(is_uncountable(t) for t in head_lemmas)
            if plural or unc:
                art = [Slot([("", -0.3), ("the", -1.3)], "ART")]
            elif self.wh_copula:                         # 'di mana stasiun' -> where is the station
                art = [Slot([("the", -0.2), ("a", -2.5)], "ART")]
            elif role == "subj":
                art = [Slot([("the", -0.5), ("a", -0.9)], "ART")]
            elif role == "pp":
                art = [Slot([("the", -0.4), ("a", -1.0)], "ART")]
            else:
                art = [Slot([("a", -0.6), ("the", -0.8)], "ART")]
        # bagian setelah inti (PP, klausa relatif, NP bersarang)
        post, pre_np = [], []
        seen_head = False
        for c, p in parts:
            if c in ("N", "NAME"):
                seen_head = True
            elif c in ("POST", "NPX"):
                (post if seen_head else pre_np).extend(p)
            elif c == "OTHER":
                (post if seen_head else pre_np).extend(p)
        if role == "subj" and cl.subj is None:
                        cl.subj = {"person": 3, "plural": bool(plural or coordinated)}
        return pre_np + pre + art + adj_slots + head_slots + post

    def _noun_group(self, items, plural):
        """Susun kelompok nomina: majemuk dibalik (buku sejarah -> history book)."""
        if len(items) == 1:
            c, tok = items[0]
            return [self.noun_slot(tok, plural)] if c == "N" else [self.name_slot(tok)]
        names = [(c, t) for c, t in items if c == "NAME"]
        commons = [(c, t) for c, t in items if c == "N"]
        if not commons:                                      # nama panjang: urutan tetap
            return [self.name_slot(t) for _, t in items]
        if names:
            first = items[0]
            if first[0] == "N" and str(first[1]).lower() in TITLES:
                return [self.noun_slot(first[1], False)] + [self.name_slot(t) for c, t in items[1:]]
            # N + NAMA -> NAMA + N  (Universitas Hasanuddin -> Hasanuddin University)
            return [self.name_slot(t) for _, t in names] + [self.noun_slot(t, plural) for _, t in commons[:1]]
        slots = [self.noun_slot(t, False) for _, t in commons[1:]][::-1]
        slots.append(self.noun_slot(commons[0][1], plural))
        return slots

    # -- frasa depan, frasa adjektiva --------------------------------------------
    def pp(self, node, cl):
        out = []
        cl.agent_pending = False
        head = next((str(w).lower() for w, t in node.pos() if t == "NNO"), None)
        nominal = {"NNO", "NNP", "ADJ", "ART", "NUM", "KUA", "PRK"}
        kids, run = [], []
        for ch in node:                      # PP datar: bungkus rentetan nominal menjadi FN
            if _is_preterminal(ch) and ch.label() in nominal:
                run.append(ch)
                continue
            if run:
                kids.append(Tree("NP", run) if any(r.label() in ("NNO", "NNP") for r in run) else run)
                run = []
            kids.append(ch)
        if run:
            kids.append(Tree("NP", run) if any(r.label() in ("NNO", "NNP") for r in run) else run)
        flat = []
        for k in kids:
            flat += k if type(k) is list else [k]
        for ch in flat:
            if _is_preterminal(ch):
                if ch.label() == "PPO" and str(ch[0]).lower() == "di":
                    out.append(fixed("at" if head in AT_PLACES else "in"))
                elif ch.label() == "PPO":
                    out += self.leaf(ch, cl, None)
                else:
                    out += self.leaf(ch, cl, "obj")
            else:
                out += self.node(ch, cl, "pp" if ch.label() == "NP" else None)
        return out

    def adjp(self, node, cl):
        items = []
        for ch in node:
            if _is_preterminal(ch):
                items.append((ch.label(), str(ch[0]).lower(), self.leaf(ch, cl, None)))
            else:
                items.append((ch.label(), "", self.node(ch, cl, None)))
        out, tail_very = [], False
        for tag, w, sl in items:
            if tag == "ADV" and w in ("sekali", "banget") and out:
                tail_very = True
            else:
                out += sl
        if tail_very:
            idx = max((i for i, s in enumerate(out) if s.kind == "X"), default=0)
            out.insert(idx, fixed("very"))
        return out


# ============================================================================
# 6. PEMBANGKITAN KALIMAT (LATTICE + VITERBI DENGAN SKOR BIGRAM)
# ============================================================================
def _fix_prev(prev, nxt):
    if prev == "a" and starts_vowel_sound(nxt):
        return "an"
    if prev == "an" and nxt and not starts_vowel_sound(nxt):
        return "a"
    return prev


def generate(slots, lm, w_lm=1.0, w_lex=1.0):
    """Pilih kandidat kalimat dengan skor gabungan bigram + skor leksikal (Viterbi)."""
    states = {lm.BOS: (0.0, [])}
    for slot in slots:
        new = {}
        for prev, (sc, path) in states.items():
            for text, lex in slot.alts:
                toks = text.split()
                s = sc + w_lex * lex
                p = prev
                for tk in toks:
                    s += w_lm * lm.logp(_fix_prev(p, tk), tk.lower())
                    p = tk.lower()
                key = p if toks else prev
                if key not in new or s > new[key][0]:
                    new[key] = (s, path + [text])
        states = new
    best, best_path = -1e18, []
    for last, (sc, path) in states.items():
        s = sc + w_lm * lm.logp(last, lm.EOS)
        if s > best:
            best, best_path = s, path
    return best_path, best


def realize(words):
    """Gabungkan token menjadi kalimat: a/an, spasi tanda baca, kapitalisasi."""
    toks = [w for w in " ".join(words).split() if w]
    for i in range(len(toks) - 1):
        toks[i] = _fix_prev(toks[i], toks[i + 1])
    out = ""
    for i, t in enumerate(toks):
        if t.lower() == "i":
            t = "I"
        if t in {",", ".", "?", "!", ";", ":", ")"} or (out and out.endswith(("(", '"')) and False):
            out += t
        else:
            out += (" " if out else "") + t
    out = re.sub(r"\bi\b", "I", out)
    if out:
        out = out[0].upper() + out[1:]
    return out


CLITICS_SPLIT = ("nya", "ku", "mu")
RARE_COUNT = 2          # kata dengan frekuensi <= 2 pada treebank dianggap jarang
# Daftar kata fungsi/penanda waktu yang labelnya dikunci (kata ini ditandai ambigu di treebank berita)
CLOSED_CLASS = {"bukan": "NEG", "dulu": "ADV", "dahulu": "ADV", "kemarin": "ADV", "besok": "ADV", "lusa": "ADV", "tadi": "ADV", "nanti": "ADV",
                "sekarang": "ADV", "semalam": "ADV", "kamu": "PRN", "engkau": "PRN", "aku": "PRN",
                "anda": "PRN", "saya": "PRN", "kami": "PRN", "kita": "PRN", "mereka": "PRN"}

# ============================================================================
# 7. TRANSLATOR
# ============================================================================
class Translator:
    """Pipeline lengkap: preprocessing -> POS tagging -> parsing -> transfer -> pembangkitan."""

    MAX_WORDS = 15

    def __init__(self, tagger, parser, dictionary, ibm, lm, ibm_alpha=0.7, w_lm=1.0):
        self.tagger, self.parser, self.dic, self.ibm, self.lm = tagger, parser, dictionary, ibm, lm
        self.stemmer = StemmerWrapper()
        self.dic.build_roots(self.stemmer)
        self.adjectives = {c for ents in self.dic.entries.values() for c, p in ents if p == "ADJ"}
        self.ibm_alpha, self.w_lm = ibm_alpha, w_lm
        self._cand_cache = {}

    # -- pencarian kandidat terjemahan (kamus + IBM Model 1) -------------------
    def candidates(self, tok, tag):
        w = str(tok).lower()
        key = (w, tag)
        if key in self._cand_cache:
            return self._cand_cache[key]
        lemmas, how = self.dic.lookup(w, tag, self.stemmer)
        res = ([], False)
        if lemmas:
            prior = [1.0 / (i + 1) for i in range(len(lemmas))]
            z = sum(prior)
            prior = [p / z for p in prior]
            f = w if self.ibm.knows(w) else self.stemmer.stem(w)
            if self.ibm.knows(f):
                t = [self.ibm.prob(l.split(" ")[0], f) for l in lemmas]
                zt = sum(t)
                if zt > 0:
                    t = [x / zt for x in t]
                    prior = [self.ibm_alpha * a + (1 - self.ibm_alpha) * b for a, b in zip(t, prior)]
            res = ([(l, math.log(p)) for l, p in zip(lemmas, prior)], True)
        else:
            f = w
            if self.ibm.knows(f):
                top = self.ibm.best(f, 1)
                if top and top[0][1] > 0.4 and top[0][0] != self.ibm.NULL:
                    res = ([(top[0][0], math.log(top[0][1]))], True)
        self._cand_cache[key] = res
        return res

    # -- preprocessing ----------------------------------------------------------
    def preprocess(self, sentence):
        """Normalisasi, tokenisasi, reduplikasi, ungkapan multikata, dan pemisahan klitika.
        Mengembalikan (kata, penanda_reduplikasi, tag_terbatas{indeks: tag})."""
        raw = normalize_text(sentence)
        letters = [c for c in raw if c.isalpha()]
        if letters and all(c.isupper() for c in letters):
            raw = raw.lower()
        toks = basic_tokenize(raw)
        items = []                                   # (teks, reduplikasi, tag terpaksa)
        for t in toks:
            low = t.lower()
            if "-" in t and low not in self.dic:
                a, _, b = low.partition("-")
                if a == b and a:
                    items.append((t.split("-")[0], True, None))
                    continue
            items.append((t, False, None))
        # ungkapan multikata dari kamus
        merged, mforced = self.dic.merge_mwe([x[0] for x in items])
        if len(merged) != len(items):
            new_items, i = [], 0
            low = [x[0].lower() for x in items]
            for k, m in enumerate(merged):
                n = len(m.split(" "))
                if n > 1 and tuple(low[i:i + n]) in self.dic.mwe:
                    new_items.append((m, False, mforced.get(k)))
                    i += n
                else:
                    new_items.append(items[i]); i += 1
            items = new_items
        # bilangan majemuk: tiga puluh lima -> satu token NUM
        nums, k = [], 0
        unit = lambda x: x[0].lower() in NUMBER_WORDS or x[0].lower() in ("belas", "puluh", "ratus", "ribu", "juta", "miliar")
        while k < len(items):
            e = k
            while e < len(items) and unit(items[e]):
                e += 1
            if e - k > 1 and any(x[0].lower() not in NUMBER_WORDS for x in items[k:e]):
                nums.append((" ".join(x[0] for x in items[k:e]), False, "NUM"))
                k = e
            else:
                nums.append(items[k])
                k += 1
        items = nums
        # partikel -kah/-lah dan proklitika ku-/kau-: bisakah -> bisa; kulakukan -> ku lakukan
        pre = []
        for t, r, f in items:
            low = t.lower()
            if f is None and t.isalpha() and len(t) > 5 and low not in self.dic:
                if low.endswith(("kah", "lah")) and self._known(low[:-3]):
                    t, low = t[:-3], low[:-3]
                cut = 2 if low.startswith("ku") else (3 if low.startswith("kau") else 0)
                if cut and len(low) > cut + 2 and self.dic.pos_of(low[cut:]) <= {"V"} \
                        and (low[cut:] in self.dic.roots or self.stemmer.stem(low[cut:]) in self.dic.roots):
                    at = len(pre) - 1 if pre and pre[-1][0].lower() in MODAL_WORDS else len(pre)
                    pre.insert(at, ("aku" if cut == 2 else "kau", False, "PRN"))
                    t, f = t[cut:], {"VBT", "VBI"}
            pre.append((t, r, f))
        items = pre
        # pemisahan klitika: bukunya -> buku nya
        out = []
        for t, r, f in items:
            low = t.lower()
            if f is None and t.isalpha() and len(t) > 4 and not self._known(low):
                for c in CLITICS_SPLIT:
                    if low.endswith(c) and len(low) - len(c) > 2 and \
                            (self._known(low[:-len(c)]) or self.dic.has(low[:-len(c)], self.stemmer)):
                        out.append((t[:-len(c)], r, None))
                        out.append((c, False, "PRK"))
                        break
                else:
                    out.append((t, r, f))
            else:
                out.append((t, r, f))
        words = [x[0] for x in out]
        redup = [x[1] for x in out]
        forced = {i: x[2] for i, x in enumerate(out) if x[2]}
        return words, redup, forced

    def _known(self, low):
        return low in self.dic or self.tagger.is_known(low)

    # -- kalimat tanya, perintah, ajakan --------------------------------------------
    def analyze_form(self, words, redup, forced):
        """Kenali bentuk kalimat sebelum penguraian.

        Mengembalikan dict: words/redup/forced (kalimat berita yang akan diurai), mode ('question' |
        'imperative' | None), wh (kata tanya Inggris), wh_copula ('apa itu' -> what is that), prefix.
        """
        items = [(w, r, forced.get(i)) for i, (w, r) in enumerate(zip(words, redup))]
        end = [items.pop()] if items and is_punct(items[-1][0]) else []
        low = [w.lower() for w, _, _ in items]
        info = {"mode": None, "wh": None, "wh_copula": False, "prefix": ""}

        def done():
            its = items + end
            info["words"], info["redup"] = [x[0] for x in its], [x[1] for x in its]
            info["forced"] = {i: x[2] for i, x in enumerate(its) if x[2]}
            return info

        if len(items) > 1 and low[0] in ("itu", "ini"):
            items[0] = (items[0][0], items[0][1], "PRN")
        if len(items) < 2:
            if items and self._starts_with_verb(low[0]):
                info["mode"] = "imperative"
            return done()
        asks = bool(end) and "?" in end[0][0]
        for i, w in enumerate(low):
            if MODAL_WORDS.get(w) == "should":
                items[i] = (items[i][0], items[i][1], "TAME")
        if MODAL_WORDS.get(low[0]) == "should" and (low[1] in PRONOUN or items[1][0][:1].isupper()):
            items[0], items[1] = items[1], items[0]
            low[0], low[1] = low[1], low[0]
        if asks:
            return self._question(items, low, info, done)
        # ajakan dan permintaan
        if low[0] in LETS:
            k = 2 if low[1] == "kita" else 1
            if len(items) > k:
                items[:] = items[k:]
                info.update(mode="imperative", prefix="let's")
            return done()
        if low[0] in POLITE and len(items) > 1:
            items[:] = items[1:]
            low = low[1:]
            info["prefix"] = "please"
            if low[0] != "jangan":
                info["mode"] = "imperative"
                return done()
        if low[0] == "jangan" and len(items) > 1:
            never = low[1] == "pernah" and len(items) > 2
            items[:] = items[2 if never else 1:]
            info.update(mode="imperative", prefix=(info["prefix"] + (" never" if never else " do not")).strip())
            return done()
        if self._starts_with_verb(low[0]):
            info["mode"] = "imperative"
        return done()

    def _starts_with_verb(self, w):
        """Kata kerja dasar/-kan/-i di awal kalimat (tanpa subjek) = kalimat perintah."""
        if w == "ada" or w.startswith(("di", "ter")) and w not in self.dic.roots:
            return False
        pos = self.dic.pos_of(w)
        if pos:
            return pos == {"V"}
        return w in self.dic.roots or self.stemmer.stem(w) in self.dic.roots and not w.endswith("an") \
            or w.endswith("kan") and self.stemmer.stem(w) in self.dic.roots

    def _question(self, items, low, info, done):
        info["mode"] = "question"
        if low[0] in ("siapa yang", "apa yang"):           # MWE dipisah lagi pada kalimat tanya
            items[0:1] = [(items[0][0].split()[0], False, None), ("yang", False, None)]
            low[0:1] = low[0].split()
        person = lambda i: i < len(items) and (low[i] in PRONOUN and low[i] not in ("itu", "ini", "apa", "siapa")
                                               or items[i][0][:1].isupper() and i > 0
                                               and not self.dic.pos_of(low[i]) - {"NAME"})
        # bisa(kah) kamu ... -> kamu bisa ...
        if low[0] in KAH_MODALS and person(1):
            items[0], items[1] = items[1], items[0]
            return done()
        if low[0] in KAH_MODALS and self._starts_with_verb(low[1]):
            items.insert(0, ("saya" if low[0] == "boleh" else "kamu", False, "PRN"))
            return done()
        if low[0] == "apakah" or (low[0] == "apa" and low[1] != "yang" and person(1)):
            if len(items) == 2 and low[1] in ("itu", "ini"):
                info.update(mode=None, wh="what", wh_copula=True)
                items[:] = [("apa", False, "PRN"), ("adalah", False, None), (items[1][0], False, "PRN")]
                return done()
            items[:] = items[1:]
            return done()
        # buku apa (yang) ... -> what book ...
        if low[1] in ("apa", "apa yang") and "N" in self.dic.pos_of(low[0]) and len(items) > 2:
            noun = max(self.candidates(low[0], "NNO")[0], key=lambda c: c[1])[0]
            rest = items[3 if low[2] == "yang" else 2:]
            if rest and any(x in VERB_TAGS for x in self.tag([x[0] for x in rest], {})):
                items[:] = rest
                info["wh"] = "what " + noun
                return done()
        # cari kata tanya di awal atau di akhir kalimat
        hit = None
        for n in (2, 1):
            for start in (0, len(items) - n):
                key = tuple(low[start:start + n])
                joined = tuple(" ".join(key).split())
                if start >= 0 and hit is None and joined in WH_WORDS:
                    hit = (start, n, WH_WORDS[joined])
        if hit is None:                                   # MWE 'di mana' sudah menjadi satu token
            return done()
        start, n, wh = hit
        rest = items[:start] + items[start + n:]
        if start == 0 and wh not in ("who", "what") and len(rest) > 1 and rest[0][0].lower() == "yang":
            rest = rest[1:]
        rlow = [x[0].lower() for x in rest]
        if not rest:
            return done()
        if wh == "how much" and start == 0:
            if rlow[0] in ("harga", "biaya") and len(rest) > 1:
                rest, rlow = rest[1:], rlow[1:]
                info["copula_only"] = True
            elif rlow[0] in ("umur", "usia") and len(rest) > 1:
                rest, rlow, wh = rest[1:], rlow[1:], "how old"
                info["copula_only"] = True
            else:
                cands, found = self.candidates(rlow[0], "NNO")
                if found and "N" in self.dic.pos_of(rlow[0]):
                    noun = max(cands, key=lambda c: c[1])[0]
                    wh = "how much " + noun if is_uncountable(noun) and noun != "time" else "how many " + pluralize(noun)
                    rest = rest[2 if len(rest) > 2 and rlow[1] == "yang" else 1:]
                    rlow = [x[0].lower() for x in rest]
                    if not rest:
                        info.update(mode=None, prefix=wh)
                        items[:] = items[:1]
                        return done()
        if wh in ("who", "what") and rlow[0] == "yang":
            rest, rlow = rest[1:], rlow[1:]
            if not rest:
                return done()
            subj_next = (rlow[0] in PRONOUN or self.dic.pos_of(rlow[0]) & {"N", "NAME"}
                         or rest[0][0][:1].isupper() and not self.dic.has(rlow[0], self.stemmer))
            if not subj_next:                             # siapa yang datang -> who comes
                items[:] = [("siapa" if wh == "who" else "apa", False, "PRN")] + rest
                info["mode"] = None
                return done()
        ws = [x[0] for x in rest]
        fc = {i: x[2] for i, x in enumerate(rest) if x[2]}
        tags = self.tag(ws, fc)
        verbal = any(t in VERB_TAGS + ("TAME",) for t in tags)
        if wh in ("why", "how", "when") and "ADJ" in tags or \
                len(rest) > 1 and rlow[0] in PRONOUN and rlow[0] not in ("itu", "ini"):
            verbal = True
        if wh == "who" and start == 0 and tags[0] in VERB_TAGS + ("TAME",):
            items[:] = [("siapa", False, "PRN")] + rest
            info["mode"] = None
            return done()
        if verbal and not info.pop("copula_only", False):
            items[:] = rest
            info["wh"] = wh
            return done()
        if wh == "who" and rlow[0] == "nama":
            wh = "what"
        only_dem = len(rest) == 1 and rlow[0] in ("itu", "ini") or len(rest) == 1 and rlow[0] in PRONOUN
        info.update(mode=None, wh=wh, wh_copula=True)
        items[:] = [("apa", False, "PRN"), ("adalah", False, None)] + ([(rest[0][0], False, "PRN")] if only_dem else rest)
        return done()

    # -- tagging dengan bantuan kamus untuk kata tak dikenal ----------------------
    def tag(self, words, forced):
        allowed = dict(forced)
        for i, w in enumerate(words):
            if i in allowed or is_punct(w):
                continue
            if w.lower() in CLOSED_CLASS:
                allowed[i] = CLOSED_CLASS[w.lower()]
                continue
            rare = self.tagger.word_count.get(w.lower(), 0) <= RARE_COUNT
            if self.tagger.is_known(w) and not rare:
                # kata dikenal: buang tag treebank yang bertentangan dengan kamus
                want = set()
                for p in self.dic.pos_of(w):
                    want |= DICT_TAGS.get(p, set())
                if w[:1].isupper() and i > 0:
                    want.add("NNP") if want else None
                pos = self.dic.pos_of(w)
                seen = want & self.tagger.word_tags.get(w.lower(), set())
                want = seen or (want if pos and pos <= {"ADJ", "V"} else set())
                if want:
                    allowed[i] = want
            else:
                pos = self.dic.pos_of(w)
                if not pos:
                    st = self.stemmer.stem(w.lower())
                    if st in self.dic.roots or w.lower() in self.dic.roots:
                        pos = {"V"} if not w.lower().endswith("an") or w.lower().endswith("kan") else {"N"}
                    else:
                        pos = self.dic.pos_of(st) if st != w.lower() else set()
                        if pos and w.lower().endswith("kan"):
                            pos = {"V"}
                tags = set()
                for p in pos:
                    tags |= TAGS_BY_POS.get(p, set())
                derived = len(w) > 6 and w.lower().startswith(("pe", "ke", "me", "ber", "ter", "di")) or w.lower().endswith("an")
                if w[:1].isupper() and not tags and (i > 0 or not (self.tagger.is_known(w) or derived)):
                    tags = {"NNP"}
                if tags:
                    allowed[i] = tags
        return self.tagger.tag(words, allowed)

    # -- penerjemahan kata per kata (baseline) ----------------------------------
    def word_by_word(self, sentence):
        raw = normalize_text(sentence)
        out = []
        for t in basic_tokenize(raw):
            if is_punct(t):
                out.append(t)
                continue
            lemmas, how = self.dic.lookup(t.lower(), None, self.stemmer)
            if lemmas:
                out.append(lemmas[0])
            else:
                v = num_value(t)
                out.append(t if v is not None else t)
        return realize(out)

    # -- pipeline utama ---------------------------------------------------------
    def translate(self, sentence):
        t0 = time.time()
        res = {"input": sentence, "english": "", "tokens": [], "tags": [], "tree": None,
               "tree_prob": 0.0, "tense": None, "fallback": False, "unknown": [], "warnings": [],
               "ok": False, "ms": 0.0}
        if sentence is None or not str(sentence).strip():
            res["warnings"].append("Masukan kosong.")
            return res
        phrase = self._phrase(sentence)
        if phrase:
            res.update(phrase, ms=(time.time() - t0) * 1000)
            return res
        parts = self._split_sentence(sentence)
        if parts:
            return self._join(res, parts, t0)
        words, redup, forced = self.preprocess(sentence)
        content = [w for w in words if not is_punct(w)]
        if not content:
            res["warnings"].append("Masukan tidak berisi kata.")
            return res
        if len(content) > self.MAX_WORDS:
            res["warnings"].append("Kalimat melebihi batas %d kata (%d kata); kualitas hasil dapat menurun."
                                   % (self.MAX_WORDS, len(content)))
        if not is_punct(words[-1]):          # treebank ICON selalu berakhir dengan tanda baca
            words = words + ["."]
            redup = redup + [False]
            res["warnings"].append("Tanda baca akhir tidak ada; titik ditambahkan otomatis.")
        info = self.analyze_form(words, redup, forced)
        words, redup, forced = info["words"], info["redup"], info["forced"]
        tags = self.tag(words, forced)
        res["tokens"], res["tags"], res["form"] = words, tags, info["mode"] or ("question" if info["wh"] else None)
        for w, t in zip(words, tags):
            if not is_punct(w) and not self.tagger.is_known(w) and w.lower() not in self.dic \
                    and not self.dic.has(w, self.stemmer) and t != "NNP" and t != "NUM":
                res["unknown"].append(w)
        tree, prob = self.parser.parse(tags)
        if tree is None:
            res["fallback"] = True
            res["warnings"].append("Pohon sintaksis tidak ditemukan; hasil memakai urutan kata asli.")
            res["english"] = self._fallback(words, tags, redup)
            res["ms"] = (time.time() - t0) * 1000
            res["ok"] = True
            return res
        leaves = list(tree.treepositions("leaves"))
        t2 = tree.copy(deep=True)
        for i, (pos, w) in enumerate(zip(leaves, words)):
            t2[pos] = Tok(w, i, redup[i])
        res["tree"], res["tree_prob"] = t2, prob
        gscan = scan_tense(scan_leaves(t2))
        res["tense"] = gscan["tense"] or "present"
        tr = Transferer(self)
        t2 = attach_owner(t2)
        sebelum = t2.copy(deep=True)
        t2 = split_recipient(t2)
        # hanya bila penerimanya nomina (adik, teman saya); kata ganti dan nama sudah ditangani baik oleh tabel frasa
        res["dua_objek"] = t2 != sebelum and any(a.lower() in DUA_OBJEK and b.lower().split("-")[0] in INSAN
                                                 for a, b in zip(words, words[1:]))
        slots = tr.run(t2, gscan, info["mode"], info["wh"], info["wh_copula"])
        if info["prefix"]:
            slots.insert(0, fixed(info["prefix"]))
        path, score = generate(slots, self.lm, w_lm=self.w_lm)
        res["english"] = realize(path)
        res["slots"] = slots
        res["unknown"] = sorted(set(res["unknown"]) | set(tr.unknown), key=str.lower)
        if res["unknown"]:
            res["warnings"].append("Kata tidak dikenal (dibiarkan apa adanya): " + ", ".join(res["unknown"]))
        res["ok"] = True
        res["ms"] = (time.time() - t0) * 1000
        return res

    def _phrase(self, sentence):
        """Sapaan dan ungkapan tetap (seluruh kalimat)."""
        toks = basic_tokenize(normalize_text(sentence))
        body = [w for w in toks if not is_punct(w)]
        en = PHRASES.get(" ".join(body).lower())
        if not en or any(is_punct(w) for w in toks[:len(body)]):
            return None
        end = [w for w in toks[len(body):]][:1] or ["."]
        return {"english": realize([en] + end), "tokens": body + end, "tags": self.tag(body + end, {}), "ok": True}

    def _split_sentence(self, sentence):
        """Pisahkan beberapa kalimat ('A. B.') dan pembuka ('Maaf, ...'). None bila kalimat tunggal."""
        text = normalize_text(sentence)
        bits = [b for b in re.split(r"(?<=[.!?])\s+(?=[A-Z\"])", text) if any(c.isalpha() for c in b)]
        if len(bits) > 1 and all(len(b.split()[-1]) > 3 for b in bits[:-1]):
            return bits
        m = re.match(r"^([^,]+),\s*(\w.*)$", text)
        if m and m.group(1).lower() in PHRASES:
            return [m.group(1) + ",", m.group(2)]
        m = re.match(r"^(maaf)\s+(\w.*\s.*)$", text, flags=re.I)
        return [m.group(1) + ",", m.group(2)] if m else None

    def _join(self, res, parts, t0):
        out = []
        for p in parts:
            r = self.translate(p)
            eng = r["english"]
            if out and out[-1].endswith(",") and eng and eng.split()[0] != "I" and \
                    not any(t == "NNP" for t in r["tags"][:1]):
                eng = eng[0].lower() + eng[1:]
            out.append(eng)
            res["tokens"], res["tags"] = res["tokens"] + r["tokens"], res["tags"] + r["tags"]
            res["unknown"] += r["unknown"]
            res["warnings"] += [w for w in r["warnings"] if w not in res["warnings"]]
            res["fallback"] = res["fallback"] or r["fallback"]
            if r["tree"] is not None and res["tree"] is None:
                res["tree"], res["tree_prob"], res["tense"] = r["tree"], r["tree_prob"], r["tense"]
        res.update(english=" ".join(out), ok=True, ms=(time.time() - t0) * 1000)
        return res

    def _fallback(self, words, tags, redup):
        out = []
        for w, t, r in zip(words, tags, redup):
            if is_punct(w):
                out.append(w)
                continue
            cands, found = self.candidates(w, t)
            out.append(cands[0][0] if found else w)
        return realize(out)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_cand_cache"] = {}
        return d
