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

from mt_core import (HMMTagger, PCFG, ProbCYK, _is_preterminal, basic_tokenize,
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
               "pants", "glasses", "shoes", "scissors"}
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
    "CSN": {"CONJ", "PREP"}, "TAME": {"AUX", "ADV"}, "NEG": {"NEG", "ADV"}, "PRR": {"PRON", "CONJ"},
    "PRK": {"PRON"}, "PAR": {"X"}, "INT": {"X"}, "SYM": {"X"},
}
# kelas kata kamus -> tag ICON yang diizinkan untuk kata tak dikenal oleh tagger
TAGS_BY_POS = {
    "N": {"NNO"}, "NAME": {"NNP"}, "V": {"VBT", "VBI", "VBP"}, "ADJ": {"ADJ"},
    "ADV": {"ADV"}, "PREP": {"PPO"}, "PRON": {"PRN"}, "NUM": {"NUM"}, "DET": {"ART", "KUA"},
    "CONJ": {"CCN", "CSN"}, "AUX": {"TAME"}, "NEG": {"NEG"},
}
MWE_TAG = {"N": "NNO", "ADV": "ADV", "PREP": "PPO", "CONJ": "CCN", "ADJ": "ADJ", "NAME": "NNP"}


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
                return self._filter(ents, allowed), how
        if stemmer is not None and w.isalpha():
            st = stemmer.stem(w)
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
                tag = MWE_TAG.get(self.mwe[key])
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
    "segala": ("all", True), "sedikit": ("a few", True),
}
TENSE_PAST_WORDS = {"sudah", "telah", "pernah"}
TENSE_FUT_WORDS = {"akan", "bakal"}
TENSE_PROG_WORDS = {"sedang", "tengah"}
PAST_ADV = {"kemarin", "tadi", "semalam", "dulu", "dahulu"}
FUT_ADV = {"besok", "nanti", "lusa", "kelak"}
MODAL_WORDS = {"bisa": "can", "dapat": "can", "mampu": "can", "harus": "must", "mesti": "must",
               "wajib": "must", "boleh": "may", "ingin": "want", "mau": "want", "hendak": "want",
               "perlu": "need"}
COPULA_WORDS = {"adalah", "merupakan", "ialah"}
TIME_NOUNS = {"hari": "day", "minggu": "week", "bulan": "month", "tahun": "year", "pagi": "morning",
              "malam": "night", "sore": "afternoon"}
AT_PLACES = {"sekolah", "kantor", "pasar", "toko", "pantai", "bandara", "stasiun", "terminal", "kampus",
             "universitas", "halte", "pelabuhan"}
CLAUSE_LABELS = {"S", "SINV", "CP", "RPN", "SBAR", "SBARQ", "SQ", "FRAG"}


def num_value(w):
    w = w.lower()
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


def make_plan(sc, subj):
    """Rencana verba: (rantai auxiliary, bentuk kata kerja utama)."""
    tense, neg, prog, modal = sc["tense"], sc["neg"], sc["prog"], sc["modal"]
    cop, passive = sc["copula"], sc["passive"]
    pl3 = not (subj.get("plural") or subj.get("person") in (1, 2))
    n = ["not"] if neg else []
    chain, form = [], "base"
    if modal and not cop and not passive:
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
            elif modal == "must": chain = ["must"] + n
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
          "copula": False, "has_verb": False, "yet": False, "time_tense": None}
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
            if tag == "VBL" or w in COPULA_WORDS:
                sc["copula"] = True
            elif w.startswith("di") and tag in ("VBP", "VBT") and len(w) > 4:
                sc["passive"] = True
    sc["tense"] = sc["tense"] or sc["time_tense"]
    return sc


class Transferer:
    """Aturan transfer pohon ICON -> lattice kalimat Inggris."""

    def __init__(self, translator):
        self.T = translator

    # -- antarmuka -----------------------------------------------------------
    def run(self, tree, global_scan):
        self.unknown = []
        self.global_tense = global_scan["tense"] or "present"
        root = Clause(dict(global_scan, tense=self.global_tense), tree.label())
        slots = self.node(tree, root, None)
        return self._put_end_adverbs(slots, root.end_adverbs)

    @staticmethod
    def _put_end_adverbs(slots, advs):
        tail = []
        while slots and slots[-1].kind == "P":
            tail.insert(0, slots.pop())
        return slots + [fixed(w) for w in advs] + tail

    def clause_scan(self, node):
        sc = scan_tense(scan_leaves(node))
        sc["tense"] = sc["tense"] or self.global_tense
        return sc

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
        chain, _ = cl.get_plan()
        out = [fixed(w) for w in chain]
        return out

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
        if tag == "NNO":
            return [self.noun_slot(tok, False)]
        if tag == "NNP":
            return [self.name_slot(tok)]
        if tag == "PRN":
            return [self.pron_slot(tok, role or "obj")]
        if tag in ("PRK",) or (tag == "ART" and w in CLITIC_WORDS):
            return [self.pron_slot(tok, "poss")]
        if tag == "NUM":
            return [self.num_slot(tok)]
        if tag == "ART":
            return self.art_leaf(tok)
        if tag == "KUA":
            q = QUANT.get(w)
            return [fixed(q[0])] if q else [self.lex_slot(tok, tag)]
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
        if not cl.chain_done and first_verb:
            out += self.emit_chain(cl)
        elif not first_verb:
            # kata kerja kedua dalam klausa yang sama: bentuk dasar
            return [self.verb_slot(tok, tag, "base", passive=False)]
        chain, form = cl.get_plan()
        if sc["copula"] and (tag == "VBL" or w in COPULA_WORDS):
            return out
        if form == "none":
            return out
        out.append(self.verb_slot(tok, tag, form, passive=sc["passive"]))
        if sc["passive"]:
            cl.agent_pending = True          # NP langsung setelah verba pasif = agen -> 'by'
        return out

    def verb_slot(self, tok, tag, form, passive):
        cands, found = self.T.candidates(tok, tag)
        if not found:
            self.unknown.append(str(tok))
            return Slot([(str(tok), -6.0)], "V")
        alts = []
        for lemma, sc in cands:
            if lemma.startswith("be ") and len(lemma) > 3:   # mis. 'be located'
                rest = lemma[3:]
                alts.append((rest if form in ("pp", "base", "past", "3sg", "ing") else rest, sc))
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
            return Slot(list(cands), "NAME")
        if w[:1].islower():
            w = w[:1].upper() + w[1:]
        return Slot([(w, 0.0)], "NAME")

    def pron_slot(self, tok, role):
        w = str(tok).lower()
        if w not in PRONOUN:
            return self.lex_slot(tok, "PRN")
        nom, acc, poss, person, plural = PRONOUN[w]
        forms = {"subj": nom, "obj": acc, "poss": poss}.get(role, acc)
        return Slot([(f, -0.1 * i) for i, f in enumerate(forms)], "PRON")

    def num_slot(self, tok):
        w = str(tok).lower()
        if w in SINGULAR_DET:
            return fixed(SINGULAR_DET[w])
        v = num_value(w)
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
    def np(self, node, cl, role):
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
                elif tag == "ADJ": parts.append(("ADJ", self.lex_slot(tok, "ADJ")))
                elif tag == "ART":
                    if w in DEMONSTRATIVE: parts.append(("DEM", w))
                    elif w in CLITIC_WORDS: parts.append(("POSS", self.pron_slot(tok, "poss")))
                    elif w == "para": parts.append(("QUANT", ("the", True)))
                    elif w in SINGULAR_DET: parts.append(("DETA", SINGULAR_DET[w]))
                    else: parts.append(("OTHER", self.art_leaf(tok)))
                elif tag == "PRK": parts.append(("POSS", self.pron_slot(tok, "poss")))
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
        pre = []
        if deta is not None:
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
        if not has_det and not is_name:
            head_lemmas = [t for t, _ in head_slots[-1].alts] if head_slots else []
            unc = bool(head_lemmas) and all(is_uncountable(t) for t in head_lemmas)
            if plural or unc:
                art = [Slot([("", -0.3), ("the", -1.3)], "ART")]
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
                    out.append(self.lex_slot(ch[0], "PPO"))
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
        # pemisahan klitika: bukunya -> buku nya
        out = []
        for t, r, f in items:
            low = t.lower()
            if f is None and t.isalpha() and len(t) > 4 and not self._known(low):
                for c in CLITICS_SPLIT:
                    if low.endswith(c) and self._known(low[:-len(c)]):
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
            if not self.tagger.is_known(w) or rare:
                pos = self.dic.pos_of(w)
                if not pos:
                    st = self.stemmer.stem(w.lower())
                    pos = self.dic.pos_of(st) if st != w.lower() else set()
                tags = set()
                for p in pos:
                    tags |= TAGS_BY_POS.get(p, set())
                if w[:1].isupper() and i > 0 and not tags:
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
        tags = self.tag(words, forced)
        res["tokens"], res["tags"] = words, tags
        for w, t in zip(words, tags):
            if not is_punct(w) and not self.tagger.is_known(w) and w.lower() not in self.dic \
                    and self.stemmer.stem(w.lower()) not in self.dic and t != "NNP" and t != "NUM":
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
        slots = tr.run(t2, gscan)
        path, score = generate(slots, self.lm, w_lm=self.w_lm)
        res["english"] = realize(path)
        res["slots"] = slots
        res["unknown"] = sorted(set(res["unknown"]) | set(tr.unknown), key=str.lower)
        if res["unknown"]:
            res["warnings"].append("Kata tidak dikenal (dibiarkan apa adanya): " + ", ".join(res["unknown"]))
        res["ok"] = True
        res["ms"] = (time.time() - t0) * 1000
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
