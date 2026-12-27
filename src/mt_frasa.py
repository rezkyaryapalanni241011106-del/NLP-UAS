# -*- coding: utf-8 -*-
"""
mt_frasa.py -- komponen statistik berbasis frasa (tanpa deep learning).

  1. Aligner     : IBM Model 1 + prior diagonal (Dyer dkk., 2013), dua arah, digabung grow-diag-final-and
  2. PhraseTable : ekstraksi frasa + peluang dua arah + bobot leksikal (Koehn dkk., 2003)
  3. TrigramLM   : bigram/trigram Kneser-Ney terinterpolasi
  4. Decoder     : pencarian beam dengan penyusunan ulang terbatas, model log-linear
"""
import heapq
import math
import re
from collections import Counter, defaultdict

_TOK = re.compile(r"\d+(?:[.,:]\d+)*|[^\W\d_]+(?:['-][^\W\d_]+)*|[^\w\s]", re.UNICODE)
FEATURES = ("p_ef", "p_fe", "lex_ef", "lex_fe", "lm", "kata", "frasa", "jarak", "oov", "sama", "hilang", "tambah")


# kata fungsi: boleh tidak punya padanan langsung (tidak dihitung sebagai "kata isi hilang")
STOP_ID = set("""yang di ke dari itu ini adalah ialah merupakan sudah telah akan sedang para sebuah seorang seekor suatu pun lah kah
nya untuk pada oleh dengan bahwa si sang dan atau apa apakah lagi saja juga maka agar supaya sebagai dalam tersebut ada bisa dapat
saya aku kamu anda kau dia ia kami kita mereka beliau ku mu kalian hal secara antara akan masih sih kok dong deh ya se tolong mohon
ayo mari jadi kalau jika bila ketika saat waktu terhadap tentang atas bagi per orang buah ekor lebih paling sangat sekali""".split())
STOP_EN = set("""a an the of to in on at for by with from as and or that which who whom whose this these those it its is are was were be
been being am do does did done have has had having will would shall should can could may might must not n't no 's i you he she we they
me him her us them my your his our their mine yours there here so if when while then than what where how why up out off over into
about some any one ones very just too also more most much many let let's please don't doesn't didn't won't can't isn't aren't wasn't
weren't i'm i'll i've i'd you're you'll you've he's she's it's that's we're we'll they're there's cannot couldn't wouldn't get got
such own way thing go went""".split())


def _isi(w, stop):
    return len(w) > 1 and w[0].isalpha() and w not in stop


def tok_en(s):
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return [w.lower() for w in _TOK.findall(s)]


class Aligner:
    """t(e|f) dengan prior posisi diagonal; fs/es: list token."""

    def __init__(self, tension=4.0, p0=0.08, same=0.0):
        self.tension, self.p0, self.same = tension, p0, same

    def fit(self, pairs, iterations=5):
        self.t = defaultdict(dict)
        for fs, es in pairs:
            for f in set(fs) | {None}:
                d = self.t[f]
                for e in es:
                    d[e] = 1.0
        for f, d in self.t.items():
            n = len(d)
            for e in d:
                d[e] = (1.0 / n) * (50 if self.same and e == f else 1)
        for _ in range(iterations):
            cnt = defaultdict(lambda: defaultdict(float))
            for fs, es in pairs:
                m, n = len(fs), len(es)
                for j, e in enumerate(es):
                    pr = self._prior(j, n, m)
                    sc = [self.t[f][e] * pr[i] for i, f in enumerate(fs)]
                    s0 = self.t[None][e] * self.p0
                    z = sum(sc) + s0
                    cnt[None][e] += s0 / z
                    for i, f in enumerate(fs):
                        cnt[f][e] += sc[i] / z
            self.t = defaultdict(dict)
            for f, d in cnt.items():
                z = sum(d.values()) + 0.01 * len(d)
                self.t[f] = {e: (c + 0.01) / z for e, c in d.items()}
        return self

    def _prior(self, j, n, m):
        w = [math.exp(-self.tension * abs((i + .5) / m - (j + .5) / n)) for i in range(m)]
        z = sum(w)
        return [(1 - self.p0) * x / z for x in w]

    def align(self, fs, es):
        out = set()
        m, n = len(fs), len(es)
        for j, e in enumerate(es):
            pr = self._prior(j, n, m)
            best, arg = self.t[None].get(e, 1e-9) * self.p0, None
            for i, f in enumerate(fs):
                v = self.t.get(f, {}).get(e, 1e-9) * pr[i]
                if v > best:
                    best, arg = v, i
            if arg is not None:
                out.add((arg, j))
        return out


def symmetrize(a, b, m, n):
    """grow-diag-final-and."""
    cur, union = set(a & b), a | b
    fi, ej = {i for i, _ in cur}, {j for _, j in cur}
    grown = True
    while grown:
        grown = False
        for i, j in sorted(cur):
            for di, dj in ((-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                p = (i + di, j + dj)
                if p in union and p not in cur and (p[0] not in fi or p[1] not in ej):
                    cur.add(p); fi.add(p[0]); ej.add(p[1]); grown = True
    for i, j in sorted(union - cur):
        if i not in fi and j not in ej:
            cur.add((i, j)); fi.add(i); ej.add(j)
    return cur


def extract(fs, es, al, maxlen=5):
    m, n = len(fs), len(es)
    ej = {j for _, j in al}
    for i1 in range(m):
        for i2 in range(i1, min(m, i1 + maxlen)):
            js = [j for i, j in al if i1 <= i <= i2]
            if not js:
                continue
            j1, j2 = min(js), max(js)
            if j2 - j1 >= maxlen + 1 or any(j1 <= j <= j2 and not i1 <= i <= i2 for i, j in al):
                continue
            a = j1
            while True:
                b = j2
                while True:
                    if b - a <= maxlen:
                        yield (i1, i2 + 1, a, b + 1)
                    b += 1
                    if b >= n or b in ej or b - a > maxlen:
                        break
                a -= 1
                if a < 0 or a in ej:
                    break


class PhraseTable:
    def fit(self, pairs, maxlen=5, top=15, iterations=5, same=False, extra=(), weights=None, stop=STOP_ID, min_count=0.0):
        """pairs: [(token sumber, token sasaran)]; extra: entri kamus [(frasa sumber, frasa sasaran)];
        weights: bobot tiap pasangan (data luar ranah < 1); min_count: frasa > 1 kata di bawah nilai ini dibuang."""
        fe = Aligner(same=same).fit(pairs, iterations)
        ef = Aligner(same=same).fit([(e, f) for f, e in pairs], iterations)
        cnt, cf, ce, lw = Counter(), Counter(), Counter(), Counter()
        lf, le = Counter(), Counter()
        for no, (fs, es) in enumerate(pairs):
            wt = weights[no] if weights else 1.0
            al = symmetrize(fe.align(fs, es), {(i, j) for j, i in ef.align(es, fs)}, len(fs), len(es))
            for i, j in al:
                lw[(fs[i], es[j])] += wt; lf[fs[i]] += wt; le[es[j]] += wt
            for i1, i2, j1, j2 in extract(fs, es, al, maxlen):
                k = (tuple(fs[i1:i2]), tuple(es[j1:j2]))
                cnt[k] += wt; cf[k[0]] += wt; ce[k[1]] += wt
        for k in extra:
            cnt[k] += 0.6; cf[k[0]] += 0.6; ce[k[1]] += 0.6
            if len(k[0]) == len(k[1]) == 1:
                w = (k[0][0], k[1][0]); lw[w] += 0.6; lf[w[0]] += 0.6; le[w[1]] += 0.6

        def lex(a, b, num, den):
            s = 0.0
            for y in b:
                s += math.log(max(max(num(x, y) / den[x] if den[x] else 0.0 for x in a), 1e-4))
            return s

        memo = {}

        def terkait(x, y):
            """Kata x (sumber) dan y (sasaran) cukup sering dijajarkan."""
            v = memo.get((x, y))
            if v is None:
                c = lw[(x, y)] if (x, y) in lw else 0.0
                a, b = c / max(lf[x], 1e-9), c / max(le[y], 1e-9)
                # kata isi yang "diwakili" kata fungsi (hujan -> it) hanya sah bila itu padanan utamanya
                v = x == y or (a >= .3 if y in STOP_EN else b >= .3 if x in stop else a >= .04 or b >= .04)
                memo[(x, y)] = v
            return v

        def tanpa(f, e):
            """(jumlah kata isi sumber tanpa padanan, jumlah kata isi sasaran tanpa sumber)."""
            return (sum(_isi(x, stop) and not any(terkait(x, y) for y in e) for x in f),
                    sum(_isi(y, STOP_EN) and not any(terkait(x, y) for x in f) for y in e))

        tab = defaultdict(list)
        for (f, e), c in cnt.items():
            if len(f) > 1 and c < min_count:
                continue
            tab[f].append((e, (math.log(max(c - 0.35, 0.1) / cf[f]), math.log(max(c - 0.35, 0.1) / ce[e]),
                               lex(f, e, lambda x, y: lw[(x, y)], lf), lex(e, f, lambda x, y: lw[(y, x)], le)) + tanpa(f, e)))
        self.table = {}
        for f, es in tab.items():
            if len(f) > 1 and cf[f] < 1.5 and len(f) > 3:      # frasa panjang yang hanya sekali: simpan 1
                es = sorted(es, key=lambda x: -x[1][0] - .3 * x[1][2])[:2]
            self.table[f] = [(e, tuple(round(v, 3) for v in s)) for e, s in
                             sorted(es, key=lambda x: -(x[1][0] + .5 * x[1][1] + .3 * x[1][2] + .3 * x[1][3]))[:top]]
        self.maxlen = maxlen
        return self


class TrigramLM:
    """Kneser-Ney terinterpolasi (diskon tetap), orde 3."""

    def fit(self, sents, d=0.75, prune=1):
        tri, bi, uni = Counter(), Counter(), Counter()
        for s in sents:
            q = ["<s>", "<s>"] + s + ["</s>"]
            for i in range(2, len(q)):
                tri[(q[i - 2], q[i - 1], q[i])] += 1
        c2, n2 = Counter(), Counter()
        for (a, b, c), v in tri.items():
            c2[(a, b)] += v; n2[(a, b)] += 1; bi[(b, c)] += 1
        c1, n1 = Counter(), Counter()
        for (b, c), v in bi.items():
            c1[b] += v; n1[b] += 1; uni[c] += 1
        self.d, N = d, sum(uni.values())
        self.V, self.N, self.nu = len(uni) + 1, N, len(uni)
        self.uni, self.n1, self.n2 = dict(uni), dict(n1), dict(n2)
        self.c1, self.c2 = dict(c1), dict(c2)
        self.bi = dict(bi)
        self.tri = {k: v for k, v in tri.items() if v > prune}
        keep = {k[:2] for k in self.tri}
        self.c2 = {k: v for k, v in self.c2.items() if k in keep}
        # massa trigram yang dipangkas dikembalikan ke bigram
        kept, kn = Counter(), Counter()
        for (a, b, c), v in self.tri.items():
            kept[(a, b)] += v - d
        self.back2 = {k: max(1e-6, 1 - kept[k] / self.c2[k]) for k in self.c2}
        del self.n2
        self._c = {}
        return self

    def logp(self, a, b, w):
        k = (a, b, w)
        v = self._c.get(k)
        if v is None:
            p1 = max(self.uni.get(w, 0) - self.d, 0) / self.N + self.d * self.nu / self.N / self.V
            cb = self.c1.get(b, 0)
            p2 = (max(self.bi.get((b, w), 0) - self.d, 0) + self.d * self.n1.get(b, 0) * p1) / cb if cb else p1
            ca = self.c2.get((a, b))
            p = (max(self.tri.get(k, 0) - self.d, 0) / ca + self.back2[(a, b)] * p2) if ca else p2
            v = math.log(p)
            if len(self._c) > 500000:
                self._c.clear()
            self._c[k] = v
        return v

    def score(self, toks):
        q = ["<s>", "<s>"] + list(toks) + ["</s>"]
        return sum(self.logp(q[i - 2], q[i - 1], q[i]) for i in range(2, len(q)))

    def __getstate__(self):
        d = dict(self.__dict__); d["_c"] = {}
        return d


DEFAULT_W = dict(p_ef=.6, p_fe=.4, lex_ef=.3, lex_fe=.3, lm=1.0, kata=.6, frasa=-.2, jarak=-.3, oov=-5., sama=0., hilang=0., tambah=0.)


class Decoder:
    def __init__(self, pt, lm, weights=None, beam=40, dlimit=4):
        self.pt, self.lm, self.w = pt, lm, dict(DEFAULT_W, **(weights or {}))
        self.beam, self.dlimit = beam, dlimit

    def options(self, src):
        n, opts = len(src), defaultdict(list)
        w = self.w
        for i in range(n):
            for j in range(i + 1, min(n, i + self.pt.maxlen) + 1):
                f = tuple(src[i:j])
                for e, s in self.pt.table.get(f, ()):
                    opts[i].append((j, e, s[:4] + (0, 1 if e == f else 0) + tuple(s[4:6] or (0, 0))))
            if (src[i],) not in self.pt.table:
                opts[i].append((i + 1, (src[i],), (0., 0., 0., 0., 1, 1, 0, 0)))
        out, best = {}, {}
        for i, L in opts.items():
            R = []
            for j, e, s in L:
                loc = (w["p_ef"] * s[0] + w["p_fe"] * s[1] + w["lex_ef"] * s[2] + w["lex_fe"] * s[3] + w["oov"] * s[4]
                       + w["sama"] * s[5] * (j - i) + w["kata"] * len(e) + w["frasa"]
                       + w["hilang"] * s[6] + w["tambah"] * s[7])
                a, b, l = None, None, 0.0
                for t in e:                                  # taksiran LM di dalam frasa
                    l += self.lm.logp(a, b, t) if b is not None else self.lm.logp(None, None, t)
                    a, b = b, t
                est = loc + w["lm"] * l
                R.append((est, j, e, s, loc))
                if est > best.get((i, j), -1e18): best[(i, j)] = est
            R.sort(key=lambda x: -x[0])
            out[i] = R[:45]
        fut = [[-1e9] * (n + 1) for _ in range(n + 1)]
        for L in range(1, n + 1):
            for i in range(n - L + 1):
                j = i + L
                v = best.get((i, j), -1e9)
                for k in range(i + 1, j):
                    v = max(v, fut[i][k] + fut[k][j])
                fut[i][j] = v
        return out, fut

    def decode(self, src, nbest=1):
        """Mengembalikan [(skor, token, vektor fitur)] terbaik."""
        n = len(src)
        opts, fut = self.options(src)
        lm, wl, wd = self.lm, self.w["lm"], self.w["jarak"]
        # keadaan: (tercakup, akhir frasa terakhir, dua kata terakhir)
        stacks = [dict() for _ in range(n + 1)]
        stacks[0][(0, 0, "<s>", "<s>")] = [0.0, 0.0, None, None, (0., 0)]
        full = (1 << n) - 1

        def future(cov):
            s, i = 0.0, 0
            while i < n:
                if cov >> i & 1: i += 1; continue
                j = i
                while j < n and not cov >> j & 1: j += 1
                s += fut[i][j]; i = j
            return s

        fc = {}
        for c in range(n):
            st = stacks[c]
            if not st: continue
            top = heapq.nlargest(self.beam, st.items(), key=lambda kv: kv[1][0])
            for (cov, last, a, b), h in top:
                first = 0
                while cov >> first & 1: first += 1
                for i in range(first, min(n, first + self.dlimit + 1)):
                    if cov >> i & 1: continue
                    dist = abs(i - last)
                    for est, j, e, s, loc in opts[i]:
                        m = ((1 << (j - i)) - 1) << i
                        if cov & m: continue
                        x, y, l = a, b, 0.0
                        for t in e:
                            l += lm.logp(x, y, t); x, y = y, t
                        nc = cov | m
                        if nc == full: l += lm.logp(x, y, "</s>")
                        g = h[1] + loc + wl * l + wd * dist
                        if nc not in fc: fc[nc] = future(nc)
                        f = g + fc[nc]
                        k = (nc, j, x, y)
                        S = stacks[c + j - i]
                        old = S.get(k)
                        if old is None:
                            S[k] = [f, g, h, (e, s, l, dist), []]
                        elif f > old[0]:
                            alt = [old[1], old[2], old[3]]
                            S[k] = [f, g, h, (e, s, l, dist), (old[4] + [alt])[-6:] if nbest > 1 else []]
                        elif nbest > 1 and len(old[4]) < 6:
                            old[4].append([g, h, (e, s, l, dist)])
        if not stacks[n]: return [(-1e9, list(src), [0.0] * len(FEATURES))]
        res, seen = [], set()
        heap, tie = [], 0
        for h in heapq.nlargest(max(1, nbest), stacks[n].values(), key=lambda h: h[1]):
            tie += 1; heapq.heappush(heap, (-h[1], tie, h, ()))
        guard = 0
        while heap and len(res) < nbest and guard < nbest * 40:
            guard += 1
            neg, _, h, tail = heapq.heappop(heap)
            if h[3] is None:
                toks, F = [], [0.0] * len(FEATURES)
                for e, s, l, dist in tail:
                    toks += e
                    for q in range(4): F[q] += s[q]
                    F[4] += l; F[5] += len(e); F[6] += 1; F[7] += dist; F[8] += s[4]; F[9] += s[5]; F[10] += s[6]; F[11] += s[7]
                if tuple(toks) not in seen:
                    seen.add(tuple(toks)); res.append((-neg, toks, F))
                continue
            tie += 1; heapq.heappush(heap, (neg, tie, h[2], (h[3],) + tail))
            if nbest > 1:
                for g, hh, ed in h[4]:
                    tie += 1; heapq.heappush(heap, (neg + (h[1] - g), tie, hh, (ed,) + tail))
        return res


# ----------------------------------------------------------------------------
# Penggabungan: Minimum Bayes Risk (Kumar & Byrne, 2004)
# ----------------------------------------------------------------------------
def _grams(t):
    return [Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1)) for n in range(1, 5)]


def _gain(h, gh, r, gr):
    """BLEU kalimat (add-1) dari h terhadap r."""
    s = 0.0
    for n in range(4):
        c = sum(min(v, gr[n].get(k, 0)) for k, v in gh[n].items())
        t = max(len(h) - n, 0)
        if n == 0:
            if not c: return 0.0
            s += math.log(c / t)
        else:
            s += math.log((c + 1) / (t + 1))
    return math.exp(s / 4 + min(0.0, 1 - len(r) / max(1, len(h))))


def mbr(lists, prior, scale):
    """lists: [[(skor, token), ...] per sistem]; pilih hipotesis yang paling mirip dengan semua hipotesis lain."""
    post = defaultdict(float)
    for hyps, pr in zip(lists, prior):
        if not hyps: continue
        top = max(s for s, _ in hyps)
        ex = [math.exp(scale * (s - top)) for s, _ in hyps]
        for (_, t), e in zip(hyps, ex):
            post[tuple(t)] += pr * e / sum(ex)
    H = [(h, _grams(h), p) for h, p in post.items()]
    evid = sorted(H, key=lambda x: -x[2])[:30]
    return list(max(H, key=lambda x: sum(p * _gain(x[0], x[1], r, gr) for r, gr, p in evid))[0])


# ----------------------------------------------------------------------------
# Translator gabungan: parsing + transfer (inti) lalu koreksi statistik
# ----------------------------------------------------------------------------
_EXPAND = [(r"\bcan't\b", "cannot"), (r"\bwon't\b", "will not"), (r"\bshan't\b", "shall not"), (r"n't\b", " not"),
           (r"\bi'm\b", "i am"), (r"\b(\w+)'re\b", r"\1 are"), (r"\b(\w+)'ll\b", r"\1 will"), (r"\b(\w+)'ve\b", r"\1 have"),
           (r"\blet's\b", "let us")]


def same_vocab(*lms):
    """Samakan ukuran kosakata supaya kata yang belum pernah dilihat mendapat peluang setara di semua model."""
    v = max(l.V for l in lms)
    for l in lms:
        l.V, l._c = v, {}
    return lms


def ptb_words(trees):
    """Daftar verba dasar, nomina tunggal, dan nomina jamak dari Penn Treebank."""
    c = defaultdict(Counter)
    for t in trees:
        for w, p in t.pos():
            if w.isalpha() and w.islower():
                c[w][p] += 1
    ambil = lambda tag, r: sorted(w for w, d in c.items() if d[tag] >= 1 and d[tag] / sum(d.values()) >= r)
    return {"verba": ambil("VB", .1), "nomina": ambil("NN", .3), "jamak": ambil("NNS", .5)}


def build_casing(sentences):
    """Bentuk huruf paling sering di luar awal kalimat: tom -> Tom, english -> English."""
    cnt = defaultdict(Counter)
    for s in sentences:
        ws = _TOK.findall(s.replace("\u2019", "'"))
        for i, w in enumerate(ws):
            if i and ws[i - 1] not in ('"', ".", "!", "?", ":"):
                cnt[w.lower()][w] += 1
    out = {}
    for low, c in cnt.items():
        best = c.most_common(1)[0][0]
        if best != low:
            out[low] = best
    return out


def detok(tokens):
    out, quote = "", False
    for t in tokens:
        if t == '"':
            out += t if quote else ((" " if out else "") + t)
            quote = not quote
        elif t in {",", ".", "?", "!", ";", ":", ")", "%"}:
            out += t
        elif not out or out[-1] in "($" or (out[-1] == '"' and quote):
            out += t
        else:
            out += " " + t
    return out


_BANTU = {"do", "does", "did", "don't", "doesn't", "didn't", "will", "won't", "can", "can't", "cannot", "must", "should", "could",
          "would", "might", "may", "shall", "shouldn't", "couldn't", "wouldn't", "mustn't"}
_BE = {"is", "are", "am", "was", "were", "be", "been", "being"}
_SUBJ3, _SUBJX = {"he", "she", "it"}, {"i", "we", "you", "they"}
_DET = {"my", "your", "his", "her", "our", "their", "the", "this", "that", "a", "an"}
_AWAL = {",", "because", "when", "if", "but", "although", "while", "so", "and", "that", "\"", ";", ":"}
_SISIP = {"not", "also", "still", "always", "often", "never", "really", "just", "usually", "already", "sometimes", "only"}


class VerbRepair:
    """Memperbaiki kesesuaian subjek-verba dan bentuk verba sesudah kata bantu.
    Aturan mengusulkan perubahan; perubahan dipakai hanya bila model bahasa menilainya lebih mungkin."""

    def __init__(self, dictionary, lm, names, words=None):
        """words: {"verba": [...], "nomina": [...], "jamak": [...]} dari Penn Treebank, melengkapi kamus."""
        words = words or {}
        from mt_transfer import pluralize, verb_3sg, verb_ing, verb_past, verb_pp
        self.lm, self.names = lm, {w for w, c in names.items() if c[:1].isupper() and w.isalpha()
                                           and not w.endswith(("ish", "ian", "ean", "ese", "can"))}
        ents = [(c, p) for es in dictionary.entries.values() for c, p in es if " " not in c and c.isalpha()]
        self.verbs = {c for c, p in ents if p[:1] == "V"} | set(words.get("verba", ()))
        self.verbs -= {"be", "will", "can", "must", "may", "might", "should", "would", "could", "do", "have", "left", "felt", "found"}
        self.nouns = ({c for c, p in ents if p == "N"} | set(words.get("nomina", ()))) - _BANTU
        self.adjs = {c for c, p in ents if p == "ADJ"} - self.verbs
        self.sg3 = {v: verb_3sg(v) for v in self.verbs if verb_past(v) != v}     # put, read, cut: bisa lampau
        self.base, self.ing = {}, {}
        for v in self.verbs:
            for f in (verb_3sg(v), verb_past(v), verb_pp(v)):
                if f not in self.verbs:
                    self.base.setdefault(f, v)
            self.ing.setdefault(verb_ing(v), v)
        self.base3 = {f: v for v, f in self.sg3.items()}
        self.plural = ({pluralize(n) for n in self.nouns} | set(words.get("jamak", ()))) - self.nouns

    def _subject(self, t, i):
        """Subjek yang dimulai di i -> (indeks sesudahnya, 'sg' | 'pl' | 'i') atau None."""
        if i >= len(t):
            return None
        w = t[i]
        if w in _SUBJ3:
            return i + 1, "sg"
        if w in _SUBJX:
            return i + 1, "i" if w == "i" else "pl"
        if w in ("these", "those"):
            return (i + 2, "pl") if i + 1 < len(t) and t[i + 1] in self.plural else None
        if w in _DET:
            j = i + 1
            while j < len(t) and t[j] in self.adjs:
                j += 1
            if j < len(t) and t[j] in self.plural:
                return j + 1, "pl"
            if j < len(t) and t[j] in self.nouns:
                return j + 1, "sg"
            return None
        if w in self.names and w not in self.verbs and w not in self.nouns:
            return i + 1, "sg"
        return None

    def _usul(self, t):
        """Menghasilkan (kelonggaran, usulan): usulan boleh lebih rendah sebesar kelonggaran menurut model bahasa."""
        be = {"sg": "is", "pl": "are", "i": "am"}
        for i, w in enumerate(t):
            if w in _BANTU and not (i >= 2 and t[i - 2] == "what" and t[i - 1] in _SUBJ3 | _SUBJX):   # do/does/can ... + bentuk dasar
                j = i + 1
                while j < len(t) and t[j] in _SISIP:
                    j += 1
                s = self._subject(t, j) if i == 0 or t[i - 1] in ("why", "what", "when", "where", "how", "who", ",") else None
                num = s[1] if s else None
                if s:
                    j = s[0]
                    while j < len(t) and t[j] in _SISIP:
                        j += 1
                if j < len(t):
                    v = t[j]
                    if v in self.base and v not in self.nouns and v not in self.plural and v not in self.adjs:
                        yield 7.0, t[:j] + [self.base[v]] + t[j + 1:]
                    elif v in self.ing and v not in self.nouns and w in ("do", "does", "did", "don't", "doesn't", "didn't"):
                        if num is None and i:
                            prev = self._subject(t, i - 1) or (i, "sg")
                            num = prev[1]
                        b = be.get(num or "sg") if not w.startswith("did") else ("was" if num != "pl" else "were")
                        yield 2.0, t[:i] + [b] + (["not"] if w.endswith("n't") else []) + t[i + 1:]
            if i and t[i - 1] not in _AWAL:                         # subjek + verba / + (adverbia) adjektiva
                continue
            s = self._subject(t, i)
            if not s or (i >= 2 and any(x in _BANTU | {"let", "make", "to"} for x in t[max(0, i - 3):i])):
                continue
            j, num = s
            while j < len(t) and t[j] in _SISIP - {"not"}:
                j += 1
            if j >= len(t):
                continue
            v = t[j]
            pron = w in _SUBJ3 or w in _SUBJX
            if not pron and (w.endswith("s") and w in self.names or (i and t[i - 1] in ("and", ",", ":", ";"))):
                continue                                            # Koreans ..., Mary and Alice ..., aposisi
            sisa = t[j + 1:]
            for k, x in enumerate(sisa):
                if not x[0].isalpha() or x in ("that", "which", "who", "because", "when", "if", "but", "and"):
                    sisa = sisa[:k]
                    break
            lain = any(x in _BANTU or x in _BE or x in ("has", "have", "had") for x in sisa)
            yakin = 0.0 if lain else 7.0 if pron else 10.0 if i == 0 and w in _DET else 6.0          # ada verba lain: "my school book is red"
            if num == "sg" and v in self.verbs and v not in self.base and v in self.sg3 and v not in _BE:
                yield yakin, t[:j] + [self.sg3[v]] + t[j + 1:]
            elif num != "sg" and v in self.base3 and v not in self.verbs and v not in self.plural:
                yield yakin, t[:j] + [self.base3[v]] + t[j + 1:]
            elif v in ("is", "are", "am") and v != be[num]:
                yield yakin, t[:j] + [be[num]] + t[j + 1:]
            elif v == "have" and num == "sg":
                yield yakin, t[:j] + ["has"] + t[j + 1:]
            elif v == "has" and num != "sg":
                yield yakin, t[:j] + ["have"] + t[j + 1:]
            elif v in ("don't", "do") and num == "sg":
                yield yakin, t[:j] + ["doesn't" if v == "don't" else "does"] + t[j + 1:]
            elif v in ("doesn't", "does") and num != "sg":
                yield yakin, t[:j] + ["don't" if v == "doesn't" else "do"] + t[j + 1:]
            elif v in self.adjs and v not in self.nouns and (j + 1 == len(t) or t[j + 1] in (".", ",", "!", "?", "of", "about", "with", "than")):
                yield 2.0 if i == 0 else 0.0, t[:s[0]] + [be[num]] + t[s[0]:]

    def __call__(self, tokens):
        t = list(tokens)
        for _ in range(3):
            now = self.lm.score(t)
            best = max(((self.lm.score(c) + tol, c) for tol, c in self._usul(t)), default=None, key=lambda x: x[0])
            if best is None or best[0] <= now:
                break
            t = best[1]
        return t


class HybridTranslator:
    """Keluaran akhir dipilih dengan MBR dari tiga sumber:
      (R) parsing + transfer (Translator), (B) R yang dikoreksi tabel frasa (statistical post-editing),
      (A) terjemahan frasa langsung dari token Indonesia hasil praproses yang sama."""

    PRIOR, SCALE, NBEST, MAXLEN = (1.0, 0.7, 0.15), 0.45, 25, 28
    MARGIN = -0.5
    REPAIR = True
    DUA = 4.0                        # bobot hasil parsing bila aturan dua objek dipakai

    def __init__(self, base, pt_a, pt_b, lm, w_a, w_b, casing, gate=None, contractions=True, words=None):
        self.gate = gate                          # (LM Indonesia pola inti, LM Indonesia kalimat bebas)
        self.base, self.lm, self.casing, self.contractions = base, lm, casing, contractions
        self.dec_a, self.dec_b = Decoder(pt_a, lm, w_a, beam=30), Decoder(pt_b, lm, w_b, beam=30)
        self.repair = VerbRepair(base.dic, lm, casing, words)

    def __getattr__(self, name):                  # tagger, parser, dic, word_by_word, ... milik Translator
        if name.startswith("__") or name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def source_tokens(self, sentence):
        return [x.lower() for w in self.base.preprocess(sentence)[0] for x in w.split()]

    def is_core(self, src):
        """Rasio peluang dua model bahasa Indonesia (Moore & Lewis, 2010); di atas MARGIN berarti pola inti."""
        if self.gate is None:
            return False
        return (self.gate[0].score(src) - self.gate[1].score(src)) / (len(src) + 1) > self.MARGIN

    def _lexical_backoff(self, toks):
        """Kata yang tidak ada di tabel frasa dicari di kamus (dengan stemming)."""
        tab = self.dec_a.pt.table
        for t in set(toks):
            if (t,) not in tab and t.isalpha():
                c, ok = self.base.candidates(t, None)
                if ok:
                    tab[(t,)] = [(tuple(tok_en(e)), (s, -1.0, s, -1.0)) for e, s in c[:4] if e]

    def translate(self, sentence):
        import time
        t0 = time.time()
        res = self.base.translate(sentence)
        res["english_aturan"] = res["english"]
        if not res.get("ok"):
            return res
        rule, src = tok_en(res["english"]), self.source_tokens(sentence)
        if not rule or not src or max(len(src), len(rule)) > self.MAXLEN:
            return res
        if src[-1].isalnum():
            src = src + ["."]
        if not res["unknown"] and self.is_core(src):                     # pola tata bahasa inti: jalur parsing lebih andal
            res["jalur"] = "parsing"
            return res
        res["jalur"] = "gabungan"
        self._lexical_backoff(src)
        a = [(s, h) for s, h, _ in self.dec_a.decode(src, self.NBEST)]
        b = [(s, h) for s, h, _ in self.dec_b.decode(rule, self.NBEST)]
        prior = self.PRIOR
        if res.get("dua_objek"):                  # membelikan [adik] [sepeda baru]: struktur dari parsing lebih andal
            prior = prior[:2] + (self.DUA,)
        best = mbr([a, b, [(0.0, rule)]], prior, self.SCALE)
        if self.REPAIR:
            best = self.repair(best)
        names = {w.lower(): w for w in _TOK.findall(str(sentence))[1:] if w[:1].isupper() and not str(sentence).isupper()}
        cased = [names.get(w) or self.casing.get(w, w) if w != "i" else "I" for w in best]
        text = detok([re.sub(r"^i'", "I'", w) for w in cased])
        if not self.contractions:
            text = self.expand(text)
        res["english"] = text[:1].upper() + text[1:]
        left = set(best)
        res["unknown"] = [w for w in res["unknown"] if w.lower() in left]
        res["warnings"] = [w for w in res["warnings"] if not w.startswith("Kata tidak dikenal")]
        if res["unknown"]:
            res["warnings"].append("Kata tidak dikenal (dibiarkan apa adanya): " + ", ".join(res["unknown"]))
        res["ms"] = (time.time() - t0) * 1000
        return res

    @staticmethod
    def expand(text):
        for p, r in _EXPAND:
            text = re.sub(p, r, text, flags=re.I)
        return re.sub(r"\bi\b", "I", text)


# ----------------------------------------------------------------------------
# Menerjemahkan data latih dengan sistem parsing (masukan pelatihan tabel frasa B)
# ----------------------------------------------------------------------------
_TR = None


def _translate_one(s):
    return s, _TR.translate(s)["english"], [x.lower() for w in _TR.preprocess(s)[0] for x in w.split()]


def _tokens_one(s):
    return s, [x.lower() for w in _TR.preprocess(s)[0] for x in w.split()]


def tokens_all(translator, sentences, workers=4):
    """{kalimat: token sumber hasil praproses} tanpa menerjemahkan."""
    return dict(_run_all(translator, _tokens_one, sentences, workers))


def _run_all(translator, fn, sentences, workers):
    import multiprocessing as mp
    global _TR
    _TR, todo = translator, sorted(set(sentences))
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as p:
            rows = p.map(fn, todo, chunksize=100)
    else:
        rows = [fn(s) for s in todo]
    _TR = None
    return rows


def translate_all(translator, sentences, workers=4):
    """{kalimat: (hasil sistem parsing, token sumber)}; paralel bila sistem operasi mendukung fork."""
    return {a: (b, c) for a, b, c in _run_all(translator, _translate_one, sentences, workers)}
