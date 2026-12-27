# -*- coding: utf-8 -*-
"""
mt_core.py -- inti mesin penerjemah ID->EN berbasis probabilistic parsing.

Modul ini dipakai bersama oleh notebook dan aplikasi inferensi (Streamlit),
sehingga model hasil pelatihan (pickle) dapat dimuat ulang di mana saja.

Isi modul (urutan mengikuti Bab III proposal):
  1. Preprocessing        : normalisasi, tokenisasi, pemisahan klitika
  2. HMMTagger            : POS tagging HMM + Viterbi (+ model kata tak dikenal)
  3. PCFG & ProbCYK       : ekstraksi aturan, CNF, MLE, Probabilistic CYK
  4. Evaluasi             : accuracy/precision/recall/F1, PARSEVAL, BLEU, chrF
"""
import math
import re
import time
from collections import Counter, defaultdict

from nltk import Tree

# ----------------------------------------------------------------------------
# 1. PREPROCESSING
# ----------------------------------------------------------------------------
PUNCT_CHARS = set('.,;:!?"\'()[]{}-–—…/')
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:-[^\W\d_]+)*|[^\w\s]", re.UNICODE)
CLITICS = ("nya", "ku", "mu")


def normalize_text(text):
    """Normalisasi spasi dan tanda baca (langkah 'preprocessing')."""
    text = str(text).replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text).strip()
    return text


def basic_tokenize(text):
    """Tokenisasi dasar: kata (boleh bertanda hubung), angka, dan tanda baca."""
    return _TOKEN_RE.findall(normalize_text(text))


def is_punct(tok):
    return len(tok) > 0 and all(not c.isalnum() for c in tok)


# ----------------------------------------------------------------------------
# 2. HMM POS TAGGER
# ----------------------------------------------------------------------------
_PREFIXES = [("meng", "me"), ("meny", "me"), ("mem", "me"), ("men", "me"), ("me", "me"),
             ("peng", "pe"), ("peny", "pe"), ("pem", "pe"), ("pen", "pe"), ("pe", "pe"),
             ("ber", "ber"), ("be", "ber"), ("ter", "ter"), ("te", "ter"),
             ("di", "di"), ("ke", "ke"), ("se", "se"), ("per", "per")]
_SUFFIXES = [("kan", "kan"), ("nya", "nya"), ("lah", "lah"), ("kah", "kah"),
             ("an", "an"), ("i", "i"), ("ku", "ku"), ("mu", "mu")]


def word_signature(word, position):
    """Tanda pengenal kata (untuk kata tak dikenal): kapital, angka, imbuhan."""
    if any(c.isdigit() for c in word):
        return "digit"
    if is_punct(word):
        return "punct"
    low = word.lower()
    cap = word[0].isupper() and position > 0
    if word.isupper() and len(word) > 1:
        cap = True
    pre = next((cls for p, cls in _PREFIXES if low.startswith(p) and len(low) > len(p) + 2), "-")
    suf = next((cls for s, cls in _SUFFIXES if low.endswith(s) and len(low) > len(s) + 2), "-")
    return "%s|%s|%s" % ("C" if cap else "l", pre, suf)


class HMMTagger:
    """HMM bigram + Viterbi. Peluang transisi P(t_i|t_{i-1}), emisi P(w_i|t_i)."""

    START, END = "<s>", "</s>"

    def __init__(self, k_trans=0.01, k_emit=1e-8):
        self.k_trans = k_trans
        self.k_emit = k_emit

    # -- pelatihan ----------------------------------------------------------
    def fit(self, tagged_sentences):
        """tagged_sentences: list of [(word, tag), ...]."""
        trans, emit, tagc, wordc = Counter(), Counter(), Counter(), Counter()
        for sent in tagged_sentences:
            prev = self.START
            for w, t in sent:
                trans[(prev, t)] += 1
                emit[(w.lower(), t)] += 1
                tagc[t] += 1
                wordc[w.lower()] += 1
                prev = t
            trans[(prev, self.END)] += 1
        self.tags = sorted(tagc)
        self.tag_count = tagc
        self.word_count = wordc
        self.vocab = set(wordc)
        self.word_tags = defaultdict(set)
        for (w, t) in emit:
            self.word_tags[w].add(t)
        # peluang transisi (add-k)
        self.log_trans = {}
        from_states = [self.START] + self.tags
        to_states = self.tags + [self.END]
        for a in from_states:
            total = sum(trans[(a, b)] for b in to_states) + self.k_trans * len(to_states)
            for b in to_states:
                self.log_trans[(a, b)] = math.log((trans[(a, b)] + self.k_trans) / total)
        # peluang emisi kata dikenal
        self.log_emit = {}
        for (w, t), c in emit.items():
            self.log_emit[(w, t)] = math.log(c / tagc[t])
        # model kata tak dikenal dari kata yang hanya muncul sekali (hapax)
        sig_count, sig_total = Counter(), Counter()
        sigs = set()
        for sent in tagged_sentences:
            for i, (w, t) in enumerate(sent):
                if wordc[w.lower()] == 1:
                    s = word_signature(w, i)
                    sig_count[(s, t)] += 1
                    sig_total[t] += 1
                    sigs.add(s)
        self.n_sigs = len(sigs) + 1
        self.log_unk = {}
        for t in self.tags:
            for s in sigs:
                self.log_unk[(s, t)] = math.log((sig_count[(s, t)] + 0.1) / (sig_total[t] + 0.1 * self.n_sigs))
            self.log_unk[("?", t)] = math.log(0.1 / (sig_total[t] + 0.1 * self.n_sigs))
        return self

    # -- emisi --------------------------------------------------------------
    def emission(self, word, position, tag):
        low = word.lower()
        if low in self.vocab:
            return self.log_emit.get((low, tag), math.log(self.k_emit))
        s = word_signature(word, position)
        return self.log_unk.get((s, tag), self.log_unk[("?", tag)])

    def is_known(self, word):
        return word.lower() in self.vocab

    # -- Viterbi ------------------------------------------------------------
    def tag(self, tokens, forced=None):
        """Mengembalikan list tag terbaik.
        forced: {indeks: tag | himpunan tag} untuk token yang tagnya dibatasi."""
        if not tokens:
            return []
        forced = {i: ({v} if isinstance(v, str) else set(v)) for i, v in (forced or {}).items()}
        T = self.tags
        V = [{}]
        back = [{}]
        for t in T:
            if 0 in forced and t not in forced[0]:
                continue
            V[0][t] = self.log_trans[(self.START, t)] + self.emission(tokens[0], 0, t)
            back[0][t] = None
        for i in range(1, len(tokens)):
            V.append({})
            back.append({})
            for t in T:
                if i in forced and t not in forced[i]:
                    continue
                e = self.emission(tokens[i], i, t)
                best, arg = -1e18, None
                for p, sc in V[i - 1].items():
                    v = sc + self.log_trans[(p, t)]
                    if v > best:
                        best, arg = v, p
                V[i][t] = best + e
                back[i][t] = arg
        last = max(V[-1], key=lambda t: V[-1][t] + self.log_trans[(t, self.END)])
        out = [last]
        for i in range(len(tokens) - 1, 0, -1):
            last = back[i][last]
            out.append(last)
        return out[::-1]


class TrigramTagger(HMMTagger):
    """HMM trigram (perbaikan dari HMMTagger).

    Tambahan terhadap HMM bigram:
      * transisi P(t_i | t_{i-2}, t_{i-1}) dengan interpolasi terhapus (Brants, 2000);
      * ciri bentuk huruf P(bentuk | tag): kapital / huruf kecil / singkatan / bukan huruf;
      * kata tak dikenal ditebak dari akhiran (1-5 huruf) dan awalan (2-4 huruf).
    """

    RARE, BETA, BEAM = 5, 10.0, 12.0

    @staticmethod
    def _shape(word, position):
        if not word[0].isalpha():
            return "o" + ("0" if position == 0 else "")
        s = "U" if len(word) > 1 and word.isupper() else ("C" if word[0].isupper() else "l")
        return s + ("0" if position == 0 else "")

    def fit(self, tagged_sentences):
        super().fit(tagged_sentences)
        # bentuk huruf; kata pertama dihitung terpisah karena selalu berhuruf kapital
        sc, st, shapes = Counter(), Counter(), set()
        for sent in tagged_sentences:
            for i, (w, t) in enumerate(sent):
                h = self._shape(w, i)
                sc[(h, t)] += 1; st[(i == 0, t)] += 1; shapes.add(h)
        self.log_shape = {(h, t): math.log((sc[(h, t)] + 0.1) / (st[(h.endswith("0"), t)] + 0.5))
                          for h in shapes for t in self.tags}
        # distribusi tag menurut akhiran/awalan, dari kata jarang
        self.affix, self.rare_tag = defaultdict(Counter), Counter()
        for sent in tagged_sentences:
            for w, t in sent:
                lw = w.lower()
                if self.word_count[lw] <= self.RARE and lw.isalpha():
                    self.rare_tag[t] += 1
                    for k in range(1, min(5, len(lw)) + 1): self.affix["S" + lw[-k:]][t] += 1
                    for k in range(2, 5): self.affix["P" + lw[:k]][t] += 1
        # transisi trigram + interpolasi terhapus
        uni, bi, tri, c1, c2 = Counter(), Counter(), Counter(), Counter(), Counter()
        for sent in tagged_sentences:
            q = [self.START, self.START] + [t for _, t in sent] + [self.END]
            for a, b, c in zip(q, q[1:], q[2:]):
                uni[c] += 1; bi[(b, c)] += 1; tri[(a, b, c)] += 1; c1[b] += 1; c2[(a, b)] += 1
        n, lam = sum(uni.values()), [0.0, 0.0, 0.0]
        for (a, b, c), f in tri.items():
            v = [(f - 1) / (c2[(a, b)] - 1) if c2[(a, b)] > 1 else 0.0,
                 (bi[(b, c)] - 1) / (c1[b] - 1) if c1[b] > 1 else 0.0, (uni[c] - 1) / (n - 1)]
            lam[v.index(max(v))] += f
        self.lam = [x / sum(lam) for x in lam]
        states = [self.START] + self.tags
        self.log_tri = {}
        for a in states:
            for b in states:
                for c in self.tags + [self.END]:
                    p = (self.lam[0] * (tri[(a, b, c)] / c2[(a, b)] if c2[(a, b)] else 0.0)
                         + self.lam[1] * (bi[(b, c)] / c1[b] if c1[b] else 0.0) + self.lam[2] * uni[c] / n)
                    self.log_tri[(a, b, c)] = math.log(p + 1e-9)
        self._cache = {}
        return self

    def _affix_scores(self, lw):
        if lw in self._cache:
            return self._cache[lw]
        n = sum(self.rare_tag.values())
        p = {t: self.rare_tag[t] / n for t in self.tags}
        for keys in (["S" + lw[-k:] for k in range(1, min(5, len(lw)) + 1)],
                     ["P" + lw[:k] for k in range(2, 5) if len(lw) > k]):
            for key in keys:
                cnt = self.affix.get(key)
                if not cnt:
                    break
                m = sum(cnt.values())
                p = {t: (cnt[t] + self.BETA * p[t]) / (m + self.BETA) for t in self.tags}
        res = {t: math.log(p[t] + 1e-9) - math.log((self.rare_tag[t] + 1) / n) for t in self.tags}
        self._cache[lw] = res
        return res

    def emission(self, word, position, tag):
        low = word.lower()
        shape = self.log_shape.get((self._shape(word, position), tag), -3.0)
        if low in self.vocab:
            return self.log_emit.get((low, tag), math.log(self.k_emit)) + shape
        if low.isalpha():
            return self._affix_scores(low)[tag] + shape
        return super().emission(word, position, tag)

    def tag(self, tokens, forced=None):
        if not tokens:
            return []
        forced = {i: ({v} if isinstance(v, str) else set(v)) for i, v in (forced or {}).items()}
        V, back = {(self.START, self.START): 0.0}, []
        for i, w in enumerate(tokens):
            cand = [t for t in self.tags if i not in forced or t in forced[i]] or self.tags
            em = {t: self.emission(w, i, t) for t in cand}
            top = max(em.values())
            cand = [t for t in cand if em[t] > top - self.BEAM]
            new, bp = {}, {}
            for (a, b), v in V.items():
                for t in cand:
                    x = v + self.log_tri[(a, b, t)] + em[t]
                    if x > new.get((b, t), -1e18):
                        new[(b, t)], bp[(b, t)] = x, a
            V = new
            back.append(bp)
        k = max(V, key=lambda s: V[s] + self.log_tri[(s[0], s[1], self.END)])
        out = [k[1]]
        for i in range(len(tokens) - 1, 0, -1):
            k = (back[i][k], k[0])
            out.append(k[1])
        return out[::-1]

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_cache"] = {}
        return d


# ----------------------------------------------------------------------------
# 3. PCFG, CNF, PROBABILISTIC CYK
# ----------------------------------------------------------------------------
def _is_preterminal(node):
    return isinstance(node, Tree) and len(node) == 1 and not isinstance(node[0], Tree)


def annotate_parent(tree, parent=None):
    """Parent annotation untuk simpul non-preterminal: NP -> NP^S."""
    if not isinstance(tree, Tree):
        return tree
    if _is_preterminal(tree):
        return Tree(tree.label(), list(tree))
    lab = tree.label() if parent is None else "%s^%s" % (tree.label(), parent)
    return Tree(lab, [annotate_parent(c, tree.label()) for c in tree])


def strip_annotation(label):
    return label.split("^")[0]


class PCFG:
    """PCFG berbentuk CNF dengan aturan unar terpisah.

    Terminal pada penguraian adalah label kelas kata (hasil tagger); simpul
    preterminal ICON menjadi simbol dasar sehingga peluang leksikal = 1.
    """

    def __init__(self, parent_annotation=False):
        self.parent_annotation = parent_annotation

    # -- ekstraksi + CNF + MLE ---------------------------------------------
    @staticmethod
    def _aux_name(rest):
        return "<" + "-".join(rest) + ">"

    def fit(self, trees):
        rule_count, lhs_count, root_count = Counter(), Counter(), Counter()
        for t in trees:
            if self.parent_annotation:
                t = annotate_parent(t)
            root_count[t.label()] += 1
            for sub in t.subtrees():
                if _is_preterminal(sub):
                    continue
                rhs = tuple(c.label() for c in sub)
                rule_count[(sub.label(), rhs)] += 1
                lhs_count[sub.label()] += 1
        self.root_prob = {r: c / sum(root_count.values()) for r, c in root_count.items()}
        self.raw_rule_prob = {k: c / lhs_count[k[0]] for k, c in rule_count.items()}
        self.n_raw_rules = len(self.raw_rule_prob)
        # CNF: binarisasi kanan; simpul bantu <...> bernilai peluang 1
        self.binary = defaultdict(dict)      # binary[B][C] = [(A, p), ...]
        self.unary = defaultdict(list)       # unary[B] = [(A, p), ...]
        self.cnf_rules = {}

        def add_binary(lhs, b, c, p):
            if (lhs, (b, c)) in self.cnf_rules:
                return
            self.cnf_rules[(lhs, (b, c))] = p
            self.binary[b].setdefault(c, []).append((lhs, p))

        for (A, rhs), p in self.raw_rule_prob.items():
            if len(rhs) == 1:
                self.unary[rhs[0]].append((A, p))
                self.cnf_rules[(A, rhs)] = p
            elif len(rhs) == 2:
                add_binary(A, rhs[0], rhs[1], p)
            else:
                cur_lhs, cur_p = A, p
                for i in range(len(rhs) - 2):
                    aux = self._aux_name(rhs[i + 1:])
                    add_binary(cur_lhs, rhs[i], aux, cur_p)
                    cur_lhs, cur_p = aux, 1.0
                add_binary(cur_lhs, rhs[-2], rhs[-1], cur_p)
        self.n_cnf_rules = len(self.cnf_rules)
        return self

    def stats(self):
        return {"aturan_asli": self.n_raw_rules, "aturan_CNF": self.n_cnf_rules,
                "aturan_unar": sum(len(v) for v in self.unary.values()),
                "simbol_awal": len(self.root_prob)}

    # -- pembatasan peluang (verifikasi jumlah = 1) --------------------------
    def check_normalization(self):
        s = defaultdict(float)
        for (A, rhs), p in self.raw_rule_prob.items():
            s[A] += p
        return max(abs(v - 1) for v in s.values())


class ProbCYK:
    """Probabilistic CYK: tabel pi(i,j,A) dengan backpointer."""

    def __init__(self, pcfg, max_cell=60):
        self.g = pcfg
        self.max_cell = max_cell

    def _apply_unary(self, cell):
        queue = list(cell.keys())
        while queue:
            B = queue.pop()
            pB = cell[B][0]
            for A, q in self.g.unary.get(B, ()):
                v = pB * q
                if A not in cell or v > cell[A][0] + 1e-15:
                    cell[A] = (v, ("un", B))
                    queue.append(A)

    def parse(self, tags):
        """Mengembalikan (Tree, peluang) atau (None, 0.0) bila tidak ada pohon."""
        n = len(tags)
        if n == 0:
            return None, 0.0
        g = self.g
        table = [[None] * n for _ in range(n)]
        for i, t in enumerate(tags):
            cell = {t: (1.0, ("leaf", i))}
            self._apply_unary(cell)
            table[i][i] = cell
        for span in range(2, n + 1):
            for i in range(0, n - span + 1):
                j = i + span - 1
                cell = {}
                for k in range(i, j):
                    left, right = table[i][k], table[k + 1][j]
                    if not left or not right:
                        continue
                    for B, (pb, _) in left.items():
                        row = g.binary.get(B)
                        if not row:
                            continue
                        for C, (pc, _) in right.items():
                            rules = row.get(C)
                            if not rules:
                                continue
                            base = pb * pc
                            for A, p in rules:
                                v = p * base
                                cur = cell.get(A)
                                if cur is None or v > cur[0]:
                                    cell[A] = (v, ("bin", k, B, C))
                if cell:
                    self._apply_unary(cell)
                    if len(cell) > self.max_cell:
                        keep = sorted(cell.items(), key=lambda kv: -kv[1][0])[: self.max_cell]
                        cell = dict(keep)
                table[i][j] = cell
        top = table[0][n - 1]
        best, best_sym = 0.0, None
        for sym, (p, _) in top.items():
            rp = g.root_prob.get(sym)
            if rp and p * rp > best:
                best, best_sym = p * rp, sym
        if best_sym is None:
            return None, 0.0
        tree = self._build(table, tags, 0, n - 1, best_sym)
        return self._debinarize(tree), best

    def _build(self, table, tags, i, j, sym):
        p, bp = table[i][j][sym]
        kind = bp[0]
        if kind == "leaf":
            return Tree(sym, [tags[i]])
        if kind == "un":
            return Tree(sym, [self._build(table, tags, i, j, bp[1])])
        _, k, B, C = bp
        return Tree(sym, [self._build(table, tags, i, k, B), self._build(table, tags, k + 1, j, C)])

    def _debinarize(self, tree):
        """Lebur simpul bantu <...> dan buang anotasi induk."""
        def flat(node):
            if not isinstance(node, Tree):
                return [node]
            if _is_preterminal(node) or (len(node) == 1 and not isinstance(node[0], Tree)):
                return [Tree(strip_annotation(node.label()), list(node))]
            kids = []
            for c in node:
                if isinstance(c, Tree) and c.label().startswith("<"):
                    kids.extend(flat_children(c))
                else:
                    kids.extend(flat(c))
            return [Tree(strip_annotation(node.label()), kids)]

        def flat_children(aux):
            kids = []
            for c in aux:
                if isinstance(c, Tree) and c.label().startswith("<"):
                    kids.extend(flat_children(c))
                else:
                    kids.extend(flat(c))
            return kids

        return flat(tree)[0]


def attach_words(tree, words):
    """Ganti simpul daun berisi label (hasil CYK atas tag) dengan kata asli."""
    t = tree.copy(deep=True)
    leaves = list(t.treepositions("leaves"))
    for pos, w in zip(leaves, words):
        t[pos] = w
    return t


# ----------------------------------------------------------------------------
# 4. METRIK EVALUASI
# ----------------------------------------------------------------------------
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def tagging_report(gold_seqs, pred_seqs):
    """Accuracy serta precision/recall/F1 per label dan rata-rata (makro & berbobot)."""
    tp, fp, fn = Counter(), Counter(), Counter()
    correct = total = 0
    for g, p in zip(gold_seqs, pred_seqs):
        for a, b in zip(g, p):
            total += 1
            if a == b:
                correct += 1
                tp[a] += 1
            else:
                fn[a] += 1
                fp[b] += 1
    rows = []
    for t in sorted(set(tp) | set(fn) | set(fp)):
        p, r, f = prf(tp[t], fp[t], fn[t])
        rows.append({"label": t, "precision": p, "recall": r, "f1": f, "support": tp[t] + fn[t]})
    acc = correct / total if total else 0.0
    return acc, rows


def spans_of(tree):
    """Himpunan (label, i, j) konstituen non-preterminal."""
    out = []

    def rec(node, start):
        if not isinstance(node, Tree):
            return start + 1
        if _is_preterminal(node):
            return start + 1
        end = start
        for c in node:
            end = rec(c, end)
        out.append((node.label(), start, end))
        return end

    rec(tree, 0)
    return Counter(out)


def parseval(gold_tree, pred_tree):
    """Mengembalikan (tp, fp, fn) konstituen berlabel. pred_tree=None -> semua FN."""
    g = spans_of(gold_tree)
    if pred_tree is None:
        return 0, 0, sum(g.values())
    p = spans_of(pred_tree)
    tp = sum((g & p).values())
    return tp, sum(p.values()) - tp, sum(g.values()) - tp


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def corpus_bleu(references, hypotheses, max_n=4, smooth=True):
    """BLEU korpus (satu acuan per kalimat), BP = min(1, exp(1 - r/c)).
    smooth=True memakai add-1 untuk n>1 agar tidak nol pada korpus kecil."""
    clipped = [0] * max_n
    total = [0] * max_n
    r_len = c_len = 0
    for ref, hyp in zip(references, hypotheses):
        ref, hyp = ref.lower().split(), hyp.lower().split()
        r_len += len(ref)
        c_len += len(hyp)
        for n in range(1, max_n + 1):
            h, r = _ngrams(hyp, n), _ngrams(ref, n)
            clipped[n - 1] += sum(min(c, r[g]) for g, c in h.items())
            total[n - 1] += sum(h.values())
    if c_len == 0:
        return 0.0
    logs = 0.0
    for n in range(max_n):
        c, t = clipped[n], total[n]
        if smooth and n > 0:
            c, t = c + 1, t + 1
        if c == 0 or t == 0:
            return 0.0
        logs += math.log(c / t) / max_n
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / c_len)
    return 100 * bp * math.exp(logs)


def sentence_bleu(reference, hypothesis):
    return corpus_bleu([reference], [hypothesis])


def chrf(references, hypotheses, n_max=6, beta=2.0):
    """chrF korpus: F-beta rata-rata n-gram karakter (spasi diabaikan)."""
    P = [0.0] * n_max; R = [0.0] * n_max; cnt = [0] * n_max
    for ref, hyp in zip(references, hypotheses):
        ref, hyp = ref.lower().replace(" ", ""), hyp.lower().replace(" ", "")
        for n in range(1, n_max + 1):
            h, r = _ngrams(list(hyp), n), _ngrams(list(ref), n)
            if not h or not r:
                continue
            m = sum((h & r).values())
            P[n - 1] += m / sum(h.values())
            R[n - 1] += m / sum(r.values())
            cnt[n - 1] += 1
    ps = [P[i] / cnt[i] for i in range(n_max) if cnt[i]]
    rs = [R[i] / cnt[i] for i in range(n_max) if cnt[i]]
    if not ps:
        return 0.0
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def word_prf(reference, hypothesis):
    """Precision/recall/F1 tingkat kata (multiset, tanpa urutan)."""
    ref, hyp = Counter(reference.lower().split()), Counter(hypothesis.lower().split())
    match = sum((ref & hyp).values())
    return match, sum(hyp.values()), sum(ref.values())
