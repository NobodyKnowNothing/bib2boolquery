#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bib2boolsearch.py - deterministic BibTeX/BibLaTeX -> Boolean search query.

Reference Python implementation of the bib2boolsearch pipeline.  It produces
the same report, query strings, augmented BibTeX and Zotero script as the
Rust/WebAssembly implementation behind the static website: same inputs + same
models + same parameters => same output, on any machine.

Pipeline (see README.md for the rationale and references):

 1. Parse BibTeX/BibLaTeX (@string macros, '#' concatenation, LaTeX -> Unicode).
 2. Extract candidate terms grounded in the seed papers: multi-word phrases
    (stopword-delimited n-grams of hyphen-atomic units, nested-fragment
    filtering) and author/Zotero tags.  Morphological variants are merged with
    the S-stemmer; acronym <-> long-form pairs with Schwartz-Hearst.
 3. Embed every term with one or more static (Model2Vec-format) embedding
    models - all fields (scholar, shipped in models/scholar), scientific,
    biomedical and general-purpose.  Short terms and tags are
    enriched with the embedded context of the sentences / abstracts they
    occur in.
 4. Build one nearest-neighbour ranking per signal (each model + paradigmatic
    co-occurrence), gate each at a percentile, fuse them with Reciprocal Rank
    Fusion (RRF) and symmetrise.
 5. Cluster the fused distances with HDBSCAN (exact port, deterministic).
 6. Select orthogonal concept blocks that jointly cover the seed papers,
    attach near-synonyms, repair blocks against the seeds, prune subsumed
    phrases.
 7. Render (A OR B) AND (C OR D) for several databases, verify it against
    every seed paper, and derive grounded canonical Zotero tags.

Determinism: every reduction is either an exact integer sum (quantised unit
vectors) or a correctly rounded float sum (math.fsum); there are no
transcendental functions; every sort has a total order.  Only numpy is needed.

Usage:
    python bib2boolsearch.py seeds.bib -o report.json --bib-out tagged.bib
    python bib2boolsearch.py seeds.bib --format pubmed --models science,general
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import unicodedata
import urllib.request

import numpy as np

VERSION = "1.0.0"
QSCALE = 1 << 20          # fixed-point scale of quantised unit vectors
QSCALE2 = float(1 << 40)  # QSCALE squared: dot product -> cosine
DIST_EPS = 0.001          # keeps HDBSCAN distances strictly positive

# --------------------------------------------------------------------------
# Models (pinned revisions + SHA-256 of every file that is read)
# --------------------------------------------------------------------------

MODEL_REGISTRY = [
    {
        "name": "science",
        "repo": "minishlab/potion-science-8M",
        "revision": "b186d1c45c8205d552a00f7a0979896ca2dc9e87",
        "role": "scientific",
        "license": "MIT",
        "files": {
            "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
            "model.safetensors": "b74373190f7d7fcc76eba1caffc186c36e13bf40cd4094b7003c019942e28651",
        },
    },
    {
        "name": "biomed",
        "repo": "NeuML/pubmedbert-base-embeddings-8M",
        "revision": "b6a0de4964b05d69fea61532cd6ae1241a3ee9fd",
        "role": "biomedical",
        "license": "Apache-2.0",
        "files": {
            "tokenizer.json": "9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748",
            "model.safetensors": "d66b5853da8265a3a9f5c153634fe60c41d56fc3aa18f88d2fcb56071f8e3c66",
        },
    },
    {
        "name": "general",
        "repo": "minishlab/potion-base-8M",
        "revision": "bf8b056651a2c21b8d2565580b8569da283cab23",
        "role": "general",
        "license": "MIT",
        "files": {
            "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
            "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
        },
    },
    {
        # trained for this project on OpenAlex abstracts from every field (see models/scholar/)
        "name": "scholar",
        "repo": "NobodyKnowNothing/bib2boolsearch",
        "revision": "scholar-1",
        "path": "models/scholar",
        "url": "https://raw.githubusercontent.com/NobodyKnowNothing/bib2boolsearch/main/models/scholar/{file}",
        "role": "all fields",
        "license": "MIT",
        "base_vocab": 30522,
        "files": {
            "tokenizer.json": "50582db160b345d1e228764da54c2f2d317fcff7a9407ef821bf44aafd24a6fe",
            "model.safetensors": "12594e8efee504c7102af6c52dc1584e92a44e7a71f0d35ab28740a42d9824df",
        },
    },
]
MODEL_FILES = ["tokenizer.json", "model.safetensors"]
# used when --models is not given (the website preselects the same set); see the
# README's "Embedding models" for the benchmarks behind this choice
DEFAULT_MODELS = ["science", "general", "scholar"]

DEFAULT_PARAMS = {
    "min_df": 2,                 # min seed papers a phrase must occur in (tags exempt)
    "max_ngram": 4,              # max units (hyphen compounds count as one) per phrase
    "max_candidates": 250,       # cap on candidate terms (by doc frequency)
    "fragment_ratio": 0.25,      # min share of free (non-nested) occurrences of a phrase
    "context_weight": 0.2,       # weight of the context embedding for normal terms
    "short_context_weight": 0.5, # ... for short terms (one unit, <= 5 chars, tag-only)
    "max_contexts": 20,          # context sentences / abstracts per term
    "cooc_window": 2,            # +/- tokens for paradigmatic co-occurrence contexts
    "gate_quantile": 0.9,        # per-signal percentile gate on pair similarity
    "neighbors": 10,             # top-K neighbours per term and signal
    "rrf_k": 10,                 # RRF constant
    "min_cluster_size": 2,       # HDBSCAN
    "min_samples": 2,            # HDBSCAN (includes the point itself)
    "cluster_selection": "eom",  # HDBSCAN: "eom" or "leaf"
    "anchor_threshold": 0.4,     # fused similarity to the block anchor required for membership
    "attach_threshold": 0.5,     # fused similarity to attach noise terms to a cluster
    "repair_threshold": 0.5,     # fused similarity for seed-repair additions
    "max_blocks": 3,             # max AND-ed concept blocks
    "min_block_coverage": 0.3,   # min share of seeds a block must match on its own
    "target_recall": 0.8,        # min share of seeds the AND of blocks must match
    "max_block_similarity": 0.6, # max mean centroid cosine between two blocks
    "tag_prefix": "",            # prefix for canonical Zotero tags
}
INT_PARAMS = {"min_df", "max_ngram", "max_candidates", "max_contexts", "cooc_window",
              "neighbors", "min_cluster_size", "min_samples", "max_blocks"}
FLOAT_PARAMS = {"fragment_ratio", "context_weight", "short_context_weight", "gate_quantile", "rrf_k",
                "anchor_threshold", "attach_threshold", "repair_threshold", "min_block_coverage",
                "target_recall", "max_block_similarity"}
STR_PARAMS = {"cluster_selection", "tag_prefix"}
DIALECTS = ["generic", "pubmed", "scopus", "wos"]

# --------------------------------------------------------------------------
# Word lists
# --------------------------------------------------------------------------

STOPWORDS = frozenset("""
a about above according across after afterwards again against all almost alone along already also
although always am among amongst an and another any anyhow anyone anything anyway anywhere are
around as at be became because become becomes becoming been before beforehand behind being below
beside besides between beyond both but by can cannot could did do does doing done down due during
each either else elsewhere enough especially etc even ever every everyone everything everywhere
except few fewer for from further furthermore had has have having he hence her here hereby herein
hers herself him himself his how however i ie eg if in indeed into is it its itself just least
less let like likely many may me meanwhile might mine more moreover most mostly much must my myself
namely neither never nevertheless next no nobody none nor not nothing now nowhere of off often on
once only onto or other others otherwise our ours ourselves out over own per perhaps please quite
rather really regarding respectively same several she should since so some somehow someone
something sometimes somewhat somewhere still such than that the their theirs them themselves then
thence there thereafter thereby therefore therein these they this those though through throughout
thus to together too toward towards under unless until up upon us very via was we well were what
whatever when whenever where whereas whereby wherein whether which while who whoever whole whom
whose why will with within without would yet you your yours yourself yourselves
one two three four five six seven eight nine ten
achieve achieved achieves achieving allow allowed allowing allows apply applied applies applying
assess assessed assessing based compare compared comparing conduct conducted consider considered
considering demonstrate demonstrated demonstrates describe described describes develop developed
developing enable enabled enables ensure ensures evaluate evaluated evaluates evaluating examine
examined examines explore explored explores exploring found focus focused focuses focusing given
gives help helps identify identified identifies improve improved improves improving include
included includes including indicate indicated indicates introduce introduced introduces
investigate investigated investigates investigating involve involved involves involving lead
leads led make makes making made obtain obtained obtains offer offers offered perform performed
performs performing present presented presents propose proposed proposes proposing provide
provided provides providing reveal revealed reveals require required requires see seen show
showed shown shows suggest suggested suggests take taken takes use used uses using yield yields
yielded aim aims aimed observed reported related report reports remain remains remained
novel new recent recently current currently existing various different significant significantly
important main mainly particular particularly specific specifically typical typically usually
generally largely highly widely commonly frequently previously finally additionally approximately
overall able across among whilst upon around thereof
solve solves solving simulate simulates predict predicts accelerate accelerates automate
automates extend extends enhance enhances reduce reduces address addresses capture captures
combine combines employ employs employing incorporate incorporates incorporating integrate
integrates integrating leverage leverages leveraging utilize utilizes utilizing utilise utilises
exploit exploits adopt adopts highlight highlights outperform outperforms outperformed estimate
estimates assume assumes admit admits find finds achieve support supports discuss discusses
discussed analyze analyzes analysed analyzed analyse investigates tested tests remain known
""".split())

# evaluative / generic modifiers: never start a phrase, never a single-word term
MODIFIERS = frozenset("""
promising traditional conventional effective efficient accurate robust comprehensive detailed
substantial extensive practical future previous prior earlier typical best better good great
higher highest lower lowest larger largest smaller smallest key main major common simple
challenging crucial essential important relevant available multiple additional appropriate
general diverse wide broad strong superior enhanced advanced modern unlike notable remarkable
considerable excellent reliable feasible useful valuable successful optimal suitable competitive
consistent comparable similar certain possible necessary sufficient limited increasing growing
emerging increasingly various numerous fundamental critical significant powerful effectively
efficiently accurately novel innovative unique specific particular overall entire total
""".split())

# hyphen suffixes that turn a term into a modifier ("LLM-based"): split them off
COMPOUND_SUFFIXES = frozenset("""
based driven assisted related like oriented aware guided enabled powered derived induced
mediated dependent specific focused centered centred led supported free friendly intensive
consuming
""".split())

GENERIC = frozenset("""
study studies approach approaches method methods methodology methodologies result results
analysis analyses paper papers article articles data dataset datasets model models modeling
modelling system systems performance effect effects work works framework frameworks task tasks
problem problems set sets number numbers level levels type types case cases process processes
information research time times way ways impact impacts role roles evidence review reviews
literature accuracy application applications technique techniques tool tools field
fields area areas aim objective objectives conclusion conclusions background finding findings
outcome outcomes value values rate rates factor factors group groups change changes increase
increases decrease decreases development design experiment experiments experimental test tests
testing evaluation evaluations comparison comparisons potential importance need needs first
second third et al use usage purpose purposes context contexts aspect aspects issue issues
challenge challenges insight insights understanding knowledge benefit benefits advantage
advantages limitation limitations order terms term part parts form forms kind kinds sample
samples measure measures measurement measurements condition conditions property properties
characteristic characteristics feature features parameter parameters variable variables
humans human animals animal male female adult aged middle
high low large small greater greatest stronger strongest wider widest broader broadest
longer longest shorter shortest poor poorer poorest rich richer richest worse worst bad
weak weaker weakest extremely right left full real true clear direct early late last past
pasts old young long short
""".split())

ADVERB_SUFFIXES = ("ally", "ively", "ently", "antly", "ously", "edly", "ingly", "fully", "ately",
                   "ctly", "rly")

MONTHS = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April", "may": "May",
    "jun": "June", "jul": "July", "aug": "August", "sep": "September", "oct": "October",
    "nov": "November", "dec": "December",
}
TAG_FIELDS = ["keywords", "keyword", "mendeley-tags", "tags", "author_keywords", "author-keywords"]

# --------------------------------------------------------------------------
# Unicode helpers (identical definitions in the Rust implementation)
# --------------------------------------------------------------------------

WHITESPACE = frozenset(map(chr, [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680,
                                 *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]))
JOINERS = frozenset("-‐‑–−'’ʼ")
SENT_END = frozenset(".!?;")


def gcat(c):
    return unicodedata.category(c)


def is_word_char(c):
    k = unicodedata.category(c)
    return k[0] == "L" or k[0] == "N" or k == "Mn" or k == "Mc"


def lower_str(s):
    """Character-wise lowercase (no context-sensitive final-sigma rule)."""
    return "".join(c.lower() for c in s)


def lower1(c):
    lc = c.lower()
    return lc if len(lc) == 1 else c


def is_upper_char(c):
    return c.isupper()


def is_ascii_letter(c):
    return ("a" <= c <= "z") or ("A" <= c <= "Z")


def is_ascii_digits(s):
    return len(s) > 0 and all("0" <= c <= "9" for c in s)


def fold(s):
    """Matching form of a token: NFKD, drop nonspacing marks, lowercase, keep L*/N*."""
    out = []
    for c in unicodedata.normalize("NFKD", s):
        if unicodedata.category(c) == "Mn":
            continue
        for lc in c.lower():
            if unicodedata.category(lc)[0] in "LN":
                out.append(lc)
    return "".join(out)


def collapse_ws(s):
    out = []
    pending = False
    for c in s:
        if c in WHITESPACE:
            pending = True
        else:
            if pending and out:
                out.append(" ")
            pending = False
            out.append(c)
    return "".join(out)


def strip_ws(s):
    a, b = 0, len(s)
    while a < b and s[a] in WHITESPACE:
        a += 1
    while b > a and s[b - 1] in WHITESPACE:
        b -= 1
    return s[a:b]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def r6(x):
    return round(float(x), 6)


# --------------------------------------------------------------------------
# LaTeX -> Unicode text
# --------------------------------------------------------------------------

ACCENT_PUNCT = {"'": "́", "`": "̀", "^": "̂", '"': "̈", "~": "̃",
                "=": "̄", ".": "̇"}
ACCENT_WORD = {"c": "̧", "v": "̌", "u": "̆", "H": "̋", "k": "̨",
               "r": "̊", "d": "̣", "b": "̱", "t": "͡"}
ESCAPES = {"%": "%", "&": "&", "$": "$", "#": "#", "_": "_", "{": "{", "}": "}", " ": " ",
           ",": " ", ";": " ", ":": " ", "!": "", "-": "", "/": "", "\\": " ", "@": ""}
DROP_ARG = frozenset(["cite", "citep", "citet", "citeauthor", "citeyear", "ref", "eqref", "label",
                      "footnote", "thanks", "url", "href", "hspace", "vspace", "includegraphics"])
SYMBOLS = {
    "ss": "ß", "o": "ø", "O": "Ø", "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ", "aa": "å", "AA": "Å",
    "l": "ł", "L": "Ł", "i": "ı", "j": "ȷ", "dh": "ð", "DH": "Ð", "th": "þ", "TH": "Þ", "ng": "ŋ",
    "NG": "Ŋ",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "varpi": "ϖ", "rho": "ρ",
    "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ",
    "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ",
    "Psi": "Ψ", "Omega": "Ω",
    "textendash": "–", "textemdash": "—", "textquoteright": "’", "textquoteleft": "‘",
    "textquotedblleft": "“", "textquotedblright": "”", "textregistered": "®",
    "texttrademark": "™", "copyright": "©", "textcopyright": "©", "textdegree": "°",
    "degree": "°", "pm": "±", "mp": "∓", "times": "×", "cdot": "·", "sim": "~", "approx": "≈",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠", "infty": "∞",
    "rightarrow": "→", "to": "→", "leftarrow": "←", "textasciitilde": "~", "textbackslash": " ",
    "textless": "<", "textgreater": ">", "textbar": "|", "textunderscore": "_", "dots": "…",
    "ldots": "…", "textellipsis": "…", "S": "§", "P": "¶", "dag": "†", "ddag": "‡", "euro": "€",
    "pounds": "£", "textmu": "µ", "micro": "µ", "ell": "ℓ", "partial": "∂", "nabla": "∇",
    "LaTeX": "LaTeX", "TeX": "TeX", "BibTeX": "BibTeX", "%": "%",
}


def _read_group(s, k):
    """s[k] == '{': return (content, index after the matching '}')."""
    depth = 0
    n = len(s)
    j = k
    while j < n:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[k + 1:j], j + 1
        j += 1
    return s[k + 1:], n


def _read_arg(s, k):
    n = len(s)
    while k < n and s[k] in " \t\n\r":
        k += 1
    if k >= n:
        return "", k
    if s[k] == "{":
        return _read_group(s, k)
    if s[k] == "\\" and k + 1 < n:
        j = k + 1
        if is_ascii_letter(s[j]):
            while j < n and is_ascii_letter(s[j]):
                j += 1
            return s[k:j], j
        return s[k:k + 2], k + 2
    return s[k], k + 1


def _apply_accent(base, mark):
    if not base:
        return ""
    first = base[0]
    if first == "ı":
        first = "i"
    elif first == "ȷ":
        first = "j"
    return first + mark + base[1:]


def _latex(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            if i + 1 >= n:
                i += 1
                continue
            d = s[i + 1]
            if is_ascii_letter(d):
                j = i + 1
                while j < n and is_ascii_letter(s[j]):
                    j += 1
                name = s[i + 1:j]
                k = j
                while k < n and s[k] in " \t\n\r":
                    k += 1
                skipped_space = k > j
                if name in ACCENT_WORD:
                    arg, k2 = _read_arg(s, k)
                    out.append(_apply_accent(_latex(arg), ACCENT_WORD[name]))
                    i = k2
                    continue
                if name in SYMBOLS:
                    out.append(SYMBOLS[name])
                    if s.startswith("{}", k):
                        k += 2
                    elif skipped_space:
                        out.append(" ")
                    i = k
                    continue
                if name in DROP_ARG:
                    if k < n and s[k] == "{":
                        _, k = _read_group(s, k)
                        if name == "href" and k < n and s[k] == "{":
                            content, k = _read_group(s, k)
                            out.append(_latex(content))
                    i = k
                    continue
                if skipped_space and (k >= n or s[k] != "{"):
                    out.append(" ")
                i = k
                continue
            if d in ACCENT_PUNCT:
                arg, k2 = _read_arg(s, i + 2)
                out.append(_apply_accent(_latex(arg), ACCENT_PUNCT[d]))
                i = k2
                continue
            if d in ESCAPES:
                out.append(ESCAPES[d])
                i += 2
                continue
            i += 2
            continue
        if c == "{" or c == "}" or c == "$" or c == "^" or c == "_":
            i += 1
            continue
        if c == "~":
            out.append(" ")
            i += 1
            continue
        if s.startswith("---", i):
            out.append("—")
            i += 3
            continue
        if s.startswith("--", i):
            out.append("–")
            i += 2
            continue
        if s.startswith("``", i) or s.startswith("''", i):
            out.append('"')
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def latex_to_text(s):
    return unicodedata.normalize("NFC", collapse_ws(_latex(s)))


# --------------------------------------------------------------------------
# BibTeX / BibLaTeX parser
# --------------------------------------------------------------------------

class BibParseError(Exception):
    pass


def _is_name_char(c):
    return not (c in WHITESPACE or c in '=,{}()"#%')


def _skip_ws(text, p):
    n = len(text)
    while p < n and text[p] in WHITESPACE:
        p += 1
    return p


def _read_braced(text, p):
    depth = 0
    n = len(text)
    j = p
    while j < n:
        c = text[j]
        if c == "\\" and j + 1 < n:
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[p + 1:j], j + 1
        j += 1
    raise BibParseError("unbalanced braces")


def _read_quoted(text, p):
    depth = 0
    n = len(text)
    j = p + 1
    while j < n:
        c = text[j]
        if c == "\\" and j + 1 < n:
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == '"' and depth == 0:
            return text[p + 1:j], j + 1
        j += 1
    raise BibParseError("unterminated quoted value")


def _read_value(text, p, macros, warnings, key):
    parts = []
    n = len(text)
    p = _skip_ws(text, p)
    start = p
    end = p
    while True:
        p = _skip_ws(text, p)
        if p >= n:
            raise BibParseError("missing value")
        c = text[p]
        if c == "{":
            content, p = _read_braced(text, p)
        elif c == '"':
            content, p = _read_quoted(text, p)
        elif "0" <= c <= "9":
            q = p
            while q < n and "0" <= text[q] <= "9":
                q += 1
            content, p = text[p:q], q
        elif _is_name_char(c):
            q = p
            while q < n and _is_name_char(text[q]):
                q += 1
            name = text[p:q]
            low = lower_str(name)
            if low in macros:
                content = macros[low]
            else:
                warnings.append(f"{key}: undefined macro '{name}'")
                content = name
            p = q
        else:
            raise BibParseError(f"unexpected character {c!r} in value")
        parts.append(content)
        end = p
        p = _skip_ws(text, p)
        if p < n and text[p] == "#":
            p += 1
            continue
        break
    return "".join(parts), start, end, p


def _skip_entry(text, p):
    """Error recovery: index of the next '@' that starts a line (or end of text)."""
    n = len(text)
    j = p
    while True:
        j = text.find("@", j)
        if j < 0:
            return n
        k = j - 1
        while k >= 0 and text[k] in " \t":
            k -= 1
        if k < 0 or text[k] in "\n\r":
            return j
        j += 1


def parse_bibtex(text, warnings):
    """Return a list of entries: dict(type, key, fields{name: value}, spans, start, close)."""
    macros = dict(MONTHS)
    entries = []
    n = len(text)
    i = 0
    while True:
        at = text.find("@", i)
        if at < 0:
            break
        j = _skip_ws(text, at + 1)
        k = j
        while k < n and (is_ascii_letter(text[k]) or "0" <= text[k] <= "9" or text[k] in "_-"):
            k += 1
        etype = lower_str(text[j:k])
        m = _skip_ws(text, k)
        if not etype or m >= n or text[m] not in "{(":
            i = at + 1
            continue
        close_c = "}" if text[m] == "{" else ")"
        if etype in ("comment", "preamble"):
            try:
                if text[m] == "{":
                    _, i = _read_braced(text, m)
                else:
                    q = text.find(")", m)
                    i = n if q < 0 else q + 1
            except BibParseError:
                i = _skip_entry(text, m + 1)
            continue
        if etype == "string":
            try:
                p = _skip_ws(text, m + 1)
                q = p
                while q < n and _is_name_char(text[q]):
                    q += 1
                name = text[p:q]
                p = _skip_ws(text, q)
                if not name or p >= n or text[p] != "=":
                    raise BibParseError("malformed @string")
                value, _, _, p = _read_value(text, p + 1, macros, warnings, "@string")
                macros[lower_str(name)] = value
                p = _skip_ws(text, p)
                if p < n and text[p] == close_c:
                    p += 1
                i = p
            except BibParseError as e:
                warnings.append(f"@string at offset {at}: {e}")
                i = _skip_entry(text, m + 1)
            continue
        # regular entry
        p = _skip_ws(text, m + 1)
        q = p
        while q < n and text[q] != "," and text[q] not in WHITESPACE and text[q] != close_c and text[q] != "}":
            q += 1
        key = text[p:q]
        p = _skip_ws(text, q)
        if p < n and text[p] == ",":
            p += 1
        fields = {}
        spans = {}
        try:
            while True:
                p = _skip_ws(text, p)
                if p >= n:
                    raise BibParseError("unterminated entry")
                c = text[p]
                if c == close_c:
                    break
                if c == ",":
                    p += 1
                    continue
                q = p
                while q < n and _is_name_char(text[q]):
                    q += 1
                name = lower_str(text[p:q])
                if not name:
                    raise BibParseError(f"unexpected character {c!r}")
                p = _skip_ws(text, q)
                if p >= n or text[p] != "=":
                    raise BibParseError(f"missing '=' after field '{name}'")
                value, vs, ve, p = _read_value(text, p + 1, macros, warnings, key or f"@{etype}")
                if name in fields:
                    warnings.append(f"{key}: duplicate field '{name}' ignored")
                else:
                    fields[name] = value
                    spans[name] = (vs, ve)
            entries.append({"type": etype, "key": key, "fields": fields, "spans": spans,
                            "start": at, "close": p})
            i = p + 1
        except BibParseError as e:
            warnings.append(f"{key or '@' + etype} (offset {at}): {e}; entry skipped")
            i = _skip_entry(text, m + 1)
    return entries


# --------------------------------------------------------------------------
# Analysis tokenizer
# --------------------------------------------------------------------------

K_SENT, K_SPACE, K_JOIN, K_BREAK = 0, 1, 2, 3


class Tok:
    __slots__ = ("norm", "start", "end", "kind")

    def __init__(self, norm, start, end, kind):
        self.norm = norm
        self.start = start
        self.end = end
        self.kind = kind


def _gap_kind(gap):
    if all(c in WHITESPACE for c in gap):
        return K_SPACE
    if len(gap) == 1 and gap in JOINERS:
        return K_JOIN
    seen = False
    for c in gap:
        if c in SENT_END:
            seen = True
        elif seen and c in WHITESPACE:
            return K_SENT
    return K_BREAK


def analyze(text):
    toks = []
    n = len(text)
    i = 0
    prev_end = -1
    while i < n:
        if not is_word_char(text[i]):
            i += 1
            continue
        j = i + 1
        while j < n and is_word_char(text[j]):
            j += 1
        norm = fold(text[i:j])
        if norm:
            kind = K_SENT if prev_end < 0 else _gap_kind(text[prev_end:i])
            toks.append(Tok(norm, i, j, kind))
            prev_end = j
        i = j
    return toks


def s_stem(w):
    """Harman's S-stemmer (only the first applicable rule)."""
    n = len(w)
    if n > 4 and w.endswith("ies") and not (w.endswith("eies") or w.endswith("aies")):
        return w[:-3] + "y"
    if n > 3 and w.endswith("es") and not (w.endswith("aes") or w.endswith("ees") or w.endswith("oes")):
        return w[:-1]
    if n > 3 and w.endswith("s") and not (w.endswith("us") or w.endswith("ss")):
        return w[:-1]
    return w


def case_token(surface):
    for c in surface[1:]:
        if is_upper_char(c):
            return surface
    return lower_str(surface)


def display_of(text, toks, a, b):
    """Display string for tokens a..b-1: case rule per token, joiners kept, other gaps -> ' '."""
    parts = []
    for t in range(a, b):
        if t > a:
            parts.append(text[toks[t - 1].end:toks[t].start] if toks[t].kind == K_JOIN else " ")
        parts.append(case_token(text[toks[t].start:toks[t].end]))
    return "".join(parts)


def stem_key(norms):
    return " ".join(s_stem(t) for t in norms)


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------

URL_PREFIXES = ("https://", "http://", "www.")
URL_TRAIL = frozenset(".,;:!?)]}'\"")


def mask_urls(text):
    """Blank out URLs (same length, so offsets stay valid): "code at
    https://github.com/x." must not yield the terms "github" or "com"."""
    n = len(text)
    out = list(text)
    i = 0
    while i < n:
        if (i == 0 or not is_word_char(text[i - 1])) and any(
                lower_str(text[i:i + len(p)]) == p for p in URL_PREFIXES):
            j = i
            while j < n and text[j] not in WHITESPACE:
                j += 1
            while j > i and text[j - 1] in URL_TRAIL:
                j -= 1
            for k in range(i, j):
                out[k] = " "
            i = max(j, i + 1)
            continue
        i += 1
    return "".join(out)


class Segment:
    __slots__ = ("text", "toks", "sent", "field")

    def __init__(self, text, field):
        text = mask_urls(text)
        self.text = text
        self.field = field
        self.toks = analyze(text)
        self.sent = []
        s = -1
        for t in self.toks:
            if t.kind == K_SENT:
                s += 1
            self.sent.append(s)


class Doc:
    def __init__(self, idx, entry, src):
        f = entry["fields"]
        self.idx = idx
        self.src = src
        self.entry = entry
        self.key = entry["key"]
        self.title = latex_to_text(f.get("title", ""))
        self.abstract = latex_to_text(f.get("abstract", ""))
        doi = strip_ws(latex_to_text(f.get("doi", "")))
        low = lower_str(doi)
        for pre in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
            if low.startswith(pre):
                doi = doi[len(pre):]
                break
        self.doi = strip_ws(doi)
        self.tags = []
        seen = set()
        for name in TAG_FIELDS:
            if name in f:
                raw = latex_to_text(f[name])
                for part in raw.replace(";", ",").split(","):
                    tag = strip_ws(part)
                    if tag and lower_str(tag) not in seen:
                        seen.add(lower_str(tag))
                        self.tags.append(tag)
        # segments: 0 = title, 1 = abstract, 2.. = one per tag
        self.segs = [Segment(self.title, "title"), Segment(self.abstract, "abstract")]
        for tag in self.tags:
            self.segs.append(Segment(tag, "keywords"))
        self.index = {}
        for si, seg in enumerate(self.segs):
            for ti, t in enumerate(seg.toks):
                self.index.setdefault(t.norm, []).append((si, ti))

    def find(self, norms):
        """All (segment, token) positions where the token sequence occurs."""
        hits = []
        first = self.index.get(norms[0])
        if not first:
            return hits
        L = len(norms)
        for si, ti in first:
            toks = self.segs[si].toks
            if ti + L <= len(toks):
                ok = True
                for o in range(1, L):
                    if toks[ti + o].norm != norms[o]:
                        ok = False
                        break
                if ok:
                    hits.append((si, ti))
        return hits

    def context_text(self):
        if self.title and self.abstract:
            return self.title + ". " + self.abstract
        return self.title or self.abstract


def build_index(docs):
    """Corpus inverted index: token -> [(doc, segment, position)] in corpus order."""
    idx = {}
    for d in docs:
        for si, seg in enumerate(d.segs):
            for ti, t in enumerate(seg.toks):
                idx.setdefault(t.norm, []).append((d.idx, si, ti))
    return idx


def find_all(docs, idx, norms):
    out = []
    L = len(norms)
    for d, si, ti in idx.get(norms[0], ()):
        toks = docs[d].segs[si].toks
        if ti + L <= len(toks):
            ok = True
            for o in range(1, L):
                if toks[ti + o].norm != norms[o]:
                    ok = False
                    break
            if ok:
                out.append((d, si, ti))
    return out


# --------------------------------------------------------------------------
# Candidate extraction
# --------------------------------------------------------------------------

def _units(toks):
    """Group hyphen/apostrophe-joined tokens into atomic units (suffix modifiers split off)."""
    units = []
    for i, t in enumerate(toks):
        if t.kind == K_JOIN and units and t.norm not in COMPOUND_SUFFIXES:
            units[-1][1] = i + 1
        else:
            units.append([i, i + 1])
    return units


class UnitInfo:
    __slots__ = ("stop", "generic", "numeric", "chars", "of", "modifier")

    def __init__(self, norms):
        nstop = sum(1 for t in norms if t in STOPWORDS)
        single = len(norms) == 1
        self.stop = (single and (norms[0] in STOPWORDS or norms[0] in COMPOUND_SUFFIXES)) or nstop >= 2
        self.modifier = single and norms[0] in MODIFIERS
        self.generic = all(t in STOPWORDS or t in GENERIC or t in MODIFIERS for t in norms)
        self.numeric = all(is_ascii_digits(t) for t in norms)
        self.chars = sum(len(t) for t in norms)
        self.of = len(norms) == 1 and norms[0] == "of"


def _valid_phrase(infos, last_norm, last_compound=False):
    L = len(infos)
    first, last = infos[0], infos[-1]
    if first.stop or last.stop or first.numeric or last.numeric:
        return False
    if first.chars < 2 or last.chars < 2 or first.modifier:
        return False
    if not last_compound and len(last_norm) >= 5 and last_norm.endswith("ed") and not last_norm.endswith("eed"):
        return False
    if L == 1:
        if any(last_norm.endswith(sfx) for sfx in ADVERB_SUFFIXES):
            return False
        return not first.generic and first.chars >= 3
    n_of = 0
    for u in infos[1:-1]:
        if u.of:
            n_of += 1
        elif u.stop:
            return False
    if n_of > 1 or (n_of == 1 and (L < 3 or first.generic)):
        return False
    if all(u.generic for u in infos):
        return False
    return True


class Node:
    def __init__(self, key):
        self.key = key
        self.variants = {}     # norm tuple -> {display: count}
        self.ext_docs = set()  # docs where extracted from title/abstract
        self.tag_docs = set()  # docs where it is an author/Zotero tag
        self.aliases = []      # acronym short forms merged into this node
        self.alias_norms = set()
        self.ntok = len(key.split(" "))

    def add(self, norms, display, doc):
        d = self.variants.setdefault(norms, {})
        d[display] = d.get(display, 0) + 1

    def variant_list(self):
        """[(norms, display, count)] ordered by count desc, display asc."""
        out = []
        for norms, disp in self.variants.items():
            total = sum(disp.values())
            best = sorted(disp.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            out.append((norms, best, total))
        out.sort(key=lambda v: (-v[2], v[1], v[0]))
        return out

    def display(self):
        for norms, disp, cnt in self.variant_list():
            if norms not in self.alias_norms:
                return disp
        return self.variant_list()[0][1]

    @property
    def is_tag(self):
        return len(self.tag_docs) > 0


def extract_candidates(docs, params, warnings):
    max_ngram = params["max_ngram"]
    min_df = params["min_df"]
    nodes = {}
    seg_occ = []  # per (doc, seg): list of (tok_a, tok_b, key)

    def node(key):
        if key not in nodes:
            nodes[key] = Node(key)
        return nodes[key]

    for d in docs:
        for si in (0, 1):
            seg = d.segs[si]
            toks = seg.toks
            units = _units(toks)
            infos = [UnitInfo([toks[t].norm for t in range(a, b)]) for a, b in units]
            occ = []
            for us in range(len(units)):
                for ue in range(us + 1, min(us + max_ngram, len(units)) + 1):
                    if ue - 1 > us and toks[units[ue - 1][0]].kind in (K_BREAK, K_SENT):
                        break
                    ta, tb = units[us][0], units[ue - 1][1]
                    if not _valid_phrase(infos[us:ue], toks[tb - 1].norm, units[ue - 1][1] - units[ue - 1][0] > 1):
                        continue
                    norms = tuple(toks[t].norm for t in range(ta, tb))
                    key = stem_key(norms)
                    nd = node(key)
                    nd.add(norms, display_of(seg.text, toks, ta, tb), d.idx)
                    nd.ext_docs.add(d.idx)
                    occ.append((ta, tb, key))
            seg_occ.append((d.idx, occ))
        for ti in range(2, len(d.segs)):
            seg = d.segs[ti]
            toks = seg.toks
            if not toks or len(toks) > 8:
                continue
            if all(t.norm in STOPWORDS or t.norm in GENERIC for t in toks):
                continue
            norms = tuple(t.norm for t in toks)
            key = stem_key(norms)
            nd = node(key)
            nd.add(norms, display_of(seg.text, toks, 0, len(toks)), d.idx)
            nd.tag_docs.add(d.idx)

    # nested-fragment filter (C-value style): a phrase must occur on its own
    # (not inside a longer eligible phrase) in >= min_df papers
    eligible = {k for k, nd in nodes.items() if len(nd.ext_docs) >= min_df}
    free_docs = {k: set() for k in eligible}
    for doc_idx, occ in seg_occ:
        occ_e = [o for o in occ if o[2] in eligible]
        flags = nested_flags([(a, b) for a, b, _ in occ_e])
        for (a, b, key), nested in zip(occ_e, flags):
            if not nested:
                free_docs[key].add(doc_idx)
    keep = {}
    for k, nd in nodes.items():
        if nd.is_tag or (k in eligible and len(free_docs[k]) >= min_df):
            keep[k] = nd
    return keep


# --------------------------------------------------------------------------
# Acronyms (Schwartz & Hearst, 2003)
# --------------------------------------------------------------------------

def _valid_short_form(sf):
    if len(sf) < 2 or len(sf) > 10:
        return False
    if any(c in WHITESPACE for c in sf):
        return False
    if not is_word_char(sf[0]):
        return False
    upper = sum(1 for c in sf if is_upper_char(c))
    letters = sum(1 for c in sf if gcat(c)[0] == "L")
    return upper >= 2 and letters >= 1


def best_long_form(sf, lf):
    s = len(sf) - 1
    l = len(lf) - 1
    while s >= 0:
        c = lower1(sf[s])
        if not is_word_char(c):
            s -= 1
            continue
        while (l >= 0 and lower1(lf[l]) != c) or (s == 0 and l > 0 and is_word_char(lf[l - 1])):
            l -= 1
        if l < 0:
            return None
        l -= 1
        s -= 1
    l = lf.rfind(" ", 0, l + 1) + 1
    return lf[l:]


def find_acronyms(docs):
    """Return {(sf_key, lf_key): number of docs defining it}."""
    pairs = {}
    for d in docs:
        found = set()
        for si in (0, 1):
            seg = d.segs[si]
            text = seg.text
            toks = seg.toks
            p = text.find("(")
            while p >= 0:
                q = text.find(")", p + 1)
                if q < 0:
                    break
                inner = text[p + 1:q]
                nxt = text.find("(", p + 1)
                if "(" not in inner:
                    sf = strip_ws(inner.split(";")[0].split(",")[0])
                    if _valid_short_form(sf):
                        sf_core = sf[:-1] if (sf.endswith("s") and len(sf) > 2) else sf
                        before = [ti for ti, t in enumerate(toks) if t.end <= p]
                        if before:
                            last = before[-1]
                            s0 = last
                            while s0 > 0 and toks[s0].kind != K_SENT:
                                s0 -= 1
                            max_words = min(len(sf_core) + 5, 2 * len(sf_core))
                            first = max(s0, last - max_words + 1)
                            window = text[toks[first].start:toks[last].end]
                            lf = best_long_form(sf_core, window)
                            if lf:
                                lf_toks = analyze(lf)
                                sf_toks = analyze(sf)
                                if len(lf_toks) >= 2 and len(lf) > len(sf) and sf_toks:
                                    sf_key = stem_key([t.norm for t in sf_toks])
                                    lf_key = stem_key([t.norm for t in lf_toks])
                                    if sf_key != lf_key:
                                        found.add((sf_key, lf_key))
                p = nxt
        for pr in found:
            pairs[pr] = pairs.get(pr, 0) + 1
    return pairs


def merge_acronyms(nodes, pairs):
    parent = {}

    def find(k):
        while k in parent:
            k = parent[k]
        return k

    merged = []
    for (sf, lf), cnt in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
        if sf not in nodes or lf not in nodes:
            continue
        if sf in parent:
            continue
        rs, rl = find(sf), find(lf)
        if rs == rl or rs != sf:
            continue
        parent[sf] = rl
        merged.append((sf, rl))
    for sf, _ in merged:
        target = nodes[find(sf)]
        src = nodes.pop(sf)
        for norms, disp in src.variants.items():
            if norms not in target.variants:
                target.alias_norms.add(norms)
            d = target.variants.setdefault(norms, {})
            for k, v in disp.items():
                d[k] = d.get(k, 0) + v
        target.ext_docs |= src.ext_docs
        target.tag_docs |= src.tag_docs
        target.aliases.append(src.display())
        target.aliases.extend(src.aliases)
    return [(sf, find(sf)) for sf, _ in merged]


# --------------------------------------------------------------------------
# Exact float summation (math.fsum is correctly rounded)
# --------------------------------------------------------------------------

def fsum(values):
    return math.fsum(values)


# --------------------------------------------------------------------------
# Static embedding models (Model2Vec: WordPiece + mean of token vectors)
# --------------------------------------------------------------------------

def _is_cjk(c):
    o = ord(c)
    return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2A6DF
            or 0x2A700 <= o <= 0x2B73F or 0x2B740 <= o <= 0x2B81F or 0x2B820 <= o <= 0x2CEAF
            or 0xF900 <= o <= 0xFAFF or 0x2F800 <= o <= 0x2FA1F)


def _is_bert_punct(c):
    o = ord(c)
    if 33 <= o <= 47 or 58 <= o <= 64 or 91 <= o <= 96 or 123 <= o <= 126:
        return True
    return gcat(c)[0] == "P"


def quantize_unit(acc):
    """Normalise a float64 vector (correctly rounded) and quantise to int64 fixed point."""
    ss = fsum((acc * acc).tolist())
    if ss == 0.0:
        return np.zeros(len(acc), dtype=np.int64)
    v = acc / math.sqrt(ss)
    return np.rint(v * float(QSCALE)).astype(np.int64)


class StaticModel:
    def __init__(self, spec, tokenizer_bytes, safetensors_bytes):
        self.spec = spec
        self.name = spec["name"]
        tok = json.loads(tokenizer_bytes.decode("utf-8"))
        model = tok.get("model") or {}
        if model.get("type") != "WordPiece":
            raise ValueError(f"{self.name}: only WordPiece tokenizers are supported")
        normalizer = tok.get("normalizer") or {}
        if normalizer.get("type") != "BertNormalizer":
            raise ValueError(f"{self.name}: only BertNormalizer is supported")
        pre = tok.get("pre_tokenizer") or {}
        if pre.get("type") != "BertPreTokenizer":
            raise ValueError(f"{self.name}: only BertPreTokenizer is supported")
        self.vocab = model["vocab"]
        # entries with an id below base_vocab form the general-English vocabulary
        self.base_vocab = int(spec.get("base_vocab") or len(self.vocab))
        self.unk = self.vocab.get(model.get("unk_token", "[UNK]"))
        self.prefix = model.get("continuing_subword_prefix", "##")
        self.max_chars = int(model.get("max_input_chars_per_word", 100))
        self.clean_text = bool(normalizer.get("clean_text", True))
        self.chinese = bool(normalizer.get("handle_chinese_chars", True))
        self.lowercase = bool(normalizer.get("lowercase", True))
        sa = normalizer.get("strip_accents")
        self.strip_accents = self.lowercase if sa is None else bool(sa)
        (hlen,) = struct.unpack("<Q", safetensors_bytes[:8])
        header = json.loads(safetensors_bytes[8:8 + hlen].decode("utf-8"))
        tensors = [(k, v) for k, v in header.items() if k != "__metadata__"]
        name = "embeddings" if "embeddings" in header else None
        if name is None:
            two_d = sorted(k for k, v in tensors if len(v["shape"]) == 2)
            if len(two_d) != 1:
                raise ValueError(f"{self.name}: cannot find the embedding matrix")
            name = two_d[0]
        info = header[name]
        rows, dim = info["shape"]
        a, b = info["data_offsets"]
        raw = safetensors_bytes[8 + hlen + a:8 + hlen + b]
        if info["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype="<f4")
        elif info["dtype"] == "F16":
            arr = np.frombuffer(raw, dtype="<f2")
        else:
            raise ValueError(f"{self.name}: unsupported dtype {info['dtype']}")
        self.E = arr.reshape(rows, dim).astype(np.float64)
        self.dim = dim
        self.rows = rows
        self.cache = {}

    def normalize(self, text):
        out = []
        for c in text:
            if self.clean_text:
                o = ord(c)
                if o == 0 or o == 0xFFFD or (c not in "\t\n\r" and gcat(c)[0] == "C"):
                    continue
                if c in WHITESPACE:
                    c = " "
            if self.chinese and _is_cjk(c):
                out.append(" " + c + " ")
            else:
                out.append(c)
        s = "".join(out)
        if self.strip_accents:
            s = "".join(c for c in unicodedata.normalize("NFD", s) if gcat(c) != "Mn")
        if self.lowercase:
            s = lower_str(s)
        return s

    def token_ids(self, text):
        words = []
        cur = []
        for c in self.normalize(text):
            if c in WHITESPACE:
                if cur:
                    words.append("".join(cur))
                    cur = []
            elif _is_bert_punct(c):
                if cur:
                    words.append("".join(cur))
                    cur = []
                words.append(c)
            else:
                cur.append(c)
        if cur:
            words.append("".join(cur))
        ids = []
        for w in words:
            if len(w) > self.max_chars:
                continue  # [UNK]: dropped like Model2Vec does
            pieces = []
            start = 0
            bad = False
            while start < len(w):
                end = len(w)
                found = None
                while start < end:
                    sub = w[start:end]
                    if start > 0:
                        sub = self.prefix + sub
                    if sub in self.vocab:
                        found = self.vocab[sub]
                        break
                    end -= 1
                if found is None:
                    bad = True
                    break
                pieces.append(found)
                start = end
            if not bad:
                ids.extend(i for i in pieces if i != self.unk and 0 <= i < self.rows)
            if len(ids) >= 512:
                break
        return ids[:512]

    def embed(self, text):
        """Quantised unit vector (int64) of a text: normalised sum of token vectors."""
        v = self.cache.get(text)
        if v is not None:
            return v
        acc = np.zeros(self.dim, dtype=np.float64)
        for i in self.token_ids(text):
            acc += self.E[i]
        v = quantize_unit(acc)
        self.cache[text] = v
        return v


# --------------------------------------------------------------------------
# HDBSCAN (exact port of the reference algorithm, deterministic tie-breaking)
# --------------------------------------------------------------------------

def _bfs_hierarchy(hier, root, n):
    result = []
    todo = [root]
    while todo:
        result.extend(todo)
        nxt = []
        for x in todo:
            if x >= n:
                row = hier[x - n]
                nxt.append(row[0])
                nxt.append(row[1])
        todo = nxt
    return result


def hdbscan(D, min_cluster_size, min_samples, method="eom"):
    """Return (labels, cluster_info).  D: list of lists, symmetric, zero diagonal."""
    n = len(D)
    if n == 0:
        return [], []
    if n == 1:
        return [-1], []
    k = max(1, min(min_samples, n))
    core = []
    for i in range(n):
        row = sorted(D[i][j] if j != i else 0.0 for j in range(n))
        core.append(row[k - 1])
    # Prim's MST on mutual reachability, starting at node 0
    in_tree = [False] * n
    dist = [math.inf] * n
    src = [0] * n
    edges = []
    cur = 0
    in_tree[0] = True
    for _ in range(n - 1):
        best = -1
        best_d = math.inf
        for j in range(n):
            if in_tree[j]:
                continue
            mr = max(core[cur], core[j], D[cur][j])
            if mr < dist[j]:
                dist[j] = mr
                src[j] = cur
            if dist[j] < best_d:
                best_d = dist[j]
                best = j
        edges.append((src[best], best, best_d))
        in_tree[best] = True
        cur = best
    order = sorted(range(len(edges)), key=lambda e: (edges[e][2], e))
    # single linkage via union-find
    parent = list(range(2 * n - 1))
    size = [1] * n + [0] * (n - 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    hier = []
    for idx, e in enumerate(order):
        a, b, d = edges[e]
        ra, rb = find(a), find(b)
        new = n + idx
        hier.append((ra, rb, d, size[ra] + size[rb]))
        parent[ra] = new
        parent[rb] = new
        size[new] = size[ra] + size[rb]
    # condense
    root = 2 * n - 2
    relabel = {root: n}
    next_label = n + 1
    ignore = set()
    tree = []  # (parent, child, lambda, child_size)
    for node in _bfs_hierarchy(hier, root, n):
        if node in ignore or node < n:
            continue
        left, right, d, _ = hier[node - n]
        lam = 1.0 / d if d > 0.0 else math.inf
        lc = hier[left - n][3] if left >= n else 1
        rc = hier[right - n][3] if right >= n else 1
        if lc >= min_cluster_size and rc >= min_cluster_size:
            relabel[left] = next_label
            next_label += 1
            tree.append((relabel[node], relabel[left], lam, lc))
            relabel[right] = next_label
            next_label += 1
            tree.append((relabel[node], relabel[right], lam, rc))
        elif lc < min_cluster_size and rc < min_cluster_size:
            for side in (left, right):
                for sub in _bfs_hierarchy(hier, side, n):
                    if sub < n:
                        tree.append((relabel[node], sub, lam, 1))
                    ignore.add(sub)
        elif lc < min_cluster_size:
            relabel[right] = relabel[node]
            for sub in _bfs_hierarchy(hier, left, n):
                if sub < n:
                    tree.append((relabel[node], sub, lam, 1))
                ignore.add(sub)
        else:
            relabel[left] = relabel[node]
            for sub in _bfs_hierarchy(hier, right, n):
                if sub < n:
                    tree.append((relabel[node], sub, lam, 1))
                ignore.add(sub)
    # stability
    births = {n: 0.0}
    for p, c, lam, cs in tree:
        births[c] = lam
    clusters = sorted({p for p, _, _, _ in tree} | {c for _, c, _, cs in tree if cs > 1})
    stability = {c: 0.0 for c in clusters}
    for p, c, lam, cs in tree:
        stability[p] += (lam - births[p]) * cs
    # selection (root excluded: allow_single_cluster = False)
    children = {c: [] for c in clusters}
    for p, c, lam, cs in tree:
        if cs > 1:
            children[p].append(c)
    nodes_desc = sorted(clusters, reverse=True)
    nodes_desc = [c for c in nodes_desc if c != n]
    selected = {c: True for c in nodes_desc}
    if method == "leaf":
        for c in nodes_desc:
            selected[c] = len(children[c]) == 0
    else:
        for c in nodes_desc:
            sub = 0.0
            for ch in children[c]:
                sub += stability[ch]
            if sub > stability[c]:
                selected[c] = False
                stability[c] = sub
            else:
                todo = list(children[c])
                while todo:
                    x = todo.pop()
                    selected[x] = False
                    todo.extend(children[x])
    chosen = sorted(c for c in nodes_desc if selected[c])
    label_of = {c: i for i, c in enumerate(chosen)}
    up = {}
    for p, c, lam, cs in tree:
        up[c] = p
    labels = []
    for i in range(n):
        x = up.get(i)
        lab = -1
        while x is not None:
            if x in label_of:
                lab = label_of[x]
                break
            x = up.get(x)
        labels.append(lab)
    info = [{"id": label_of[c], "stability": stability[c]} for c in chosen]
    return labels, info


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def _center(vecs, dim):
    """Subtract the mean of the non-zero vectors, re-normalise and re-quantise."""
    live = [v for v in vecs if v.any()]
    if len(live) < 3:
        return vecs
    total = np.zeros(dim, dtype=np.int64)
    for v in live:
        total = total + v
    mean = total.astype(np.float64) / float(len(live))
    return [quantize_unit(v.astype(np.float64) - mean) if v.any() else v for v in vecs]


def _neighbor_lists(S, quantile, K):
    n = len(S)
    vals = sorted(S[i][j] for i in range(n) for j in range(i + 1, n))
    gate = vals[int(math.floor(quantile * (len(vals) - 1)))] if vals else 0.0
    lists = []
    for i in range(n):
        cand = [(-S[i][j], j) for j in range(n) if j != i and S[i][j] > 0.0 and S[i][j] >= gate]
        cand.sort()
        lists.append([j for _, j in cand[:K]])
    return lists, gate


def _cosine_sparse(a, b, na, nb):
    if na == 0.0 or nb == 0.0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    prods = [a[f] * b[f] for f in sorted(a) if f in b]
    if not prods:
        return 0.0
    return fsum(prods) / (na * nb)


def _quote(term):
    if all(is_word_char(c) for c in term):
        return term
    return '"' + term.replace('"', "") + '"'


def render_query(blocks, dialect):
    groups = []
    for terms in blocks:
        q = [_quote(t) for t in terms]
        if dialect == "pubmed":
            q = [x + "[tiab]" for x in q]
        inner = " OR ".join(q)
        if dialect == "scopus":
            groups.append("TITLE-ABS-KEY(" + inner + ")")
        elif dialect == "wos":
            groups.append("TS=(" + inner + ")")
        else:
            groups.append("(" + inner + ")")
    return " AND ".join(groups)


def _contains_seq(big, small):
    L, l = len(big), len(small)
    if l >= L:
        return False
    for i in range(L - l + 1):
        if big[i:i + l] == small:
            return True
    return False


def nested_flags(spans):
    """spans: [(a, b)] token ranges.  flag[i] is True iff another span strictly
    contains span i (a2 <= a, b2 >= b, longer).  O(k log k)."""
    order = sorted(range(len(spans)), key=lambda i: (spans[i][0], -spans[i][1], i))
    flags = [False] * len(spans)
    max_end_before = -1   # max end over spans starting strictly before the current start
    idx = 0
    k = len(order)
    while idx < k:
        a = spans[order[idx]][0]
        j = idx
        group_max = spans[order[idx]][1]  # first of the group has the largest end
        while j < k and spans[order[j]][0] == a:
            i = order[j]
            b = spans[i][1]
            if max_end_before >= b or group_max > b:
                flags[i] = True
            j += 1
        if group_max > max_end_before:
            max_end_before = group_max
        idx = j
    return flags


def _is_rare_word(word, models):
    """True if some loaded model does not have the word as a single entry of its
    general-English vocabulary (the first `base_vocab` entries; a model with a
    domain vocabulary, such as `scholar`, appends its domain words after them)."""
    if is_ascii_digits(word):
        return False
    for m in models:
        i = m.vocab.get(m.normalize(word))
        if i is None or i >= m.base_vocab:
            return True
    return False


def _word_rank(word, models):
    """Frequency-rank proxy of a word in the loaded models' general-English
    vocabularies (lower WordPiece ID = more common; absent from base_vocab -> 30000)."""
    if not models:
        return 30000
    best = 30000
    for m in models:
        base_the = m.vocab.get("the", 0)
        i = m.vocab.get(m.normalize(word))
        if i is not None and i < m.base_vocab:
            r = i - base_the if i > base_the else 0
            if r < best:
                best = r
    return best


def _word_prev(word, models):
    return 200.0 / float(_word_rank(word, models) + 200)


def _term_prev(norms, display, models):
    """Estimated corpus prevalence proxy for a term (lower = more specific)."""
    if len(norms) == 1:
        if sum(1 for ch in display if is_upper_char(ch)) >= 2:
            return 200.0 / 30200.0
        return _word_prev(norms[0], models)
    ws = [t for t in norms if t not in STOPWORDS]
    if not ws:
        ws = list(norms)
    ps = sorted(_word_prev(w, models) for w in ws)
    p = ps[0]
    for pj in ps[1:]:
        p = p * (0.25 * math.sqrt(pj))
    return p


def _log2_approx(x):
    """Deterministic, transcendental-free base-2 logarithm for x >= 1.0."""
    if x <= 1.0:
        return 0.0
    q = int(math.floor(x * 1024.0))
    if q < 1:
        q = 1
    e = q.bit_length() - 1
    pow2 = 1 << e
    return float(e - 10) + float(q - pow2) / float(pow2)


def _free_hits(keys, node_hits):
    """Per node: (#free title/abstract hits, #title/abstract hits, docs with a free hit or tag).

    A hit is *free* unless it lies inside a strictly longer hit of another node."""
    spans = {}
    for k in keys:
        for d, si, ti, L in node_hits[k]:
            if si <= 1:
                spans.setdefault((d, si), []).append((ti, ti + L, k))
    free = {k: 0 for k in keys}
    tot = {k: 0 for k in keys}
    fdocs = {k: set() for k in keys}
    for (d, si) in sorted(spans):
        lst = spans[(d, si)]
        flags = nested_flags([(a, b) for a, b, _ in lst])
        for (a, b, k), nested in zip(lst, flags):
            tot[k] += 1
            if not nested:
                free[k] += 1
                fdocs[k].add(d)
    for k in keys:
        for d, si, ti, L in node_hits[k]:
            if si >= 2:
                fdocs[k].add(d)
    return free, tot, fdocs


HEARST_AFTER = [("such", "as"), ("including",), ("e", "g"), ("eg",)]
HEARST_LIST_SKIP = frozenset(["and", "or", "as", "well", "other"])


def find_hyponyms(docs, hits):
    """Hearst (1992) patterns over candidate hits: 'X such as Y1, Y2 and Y3',
    'X including Y', 'X (e.g., Y)', 'Y and other X'.  Returns sorted
    [(hypernym node, hyponym node, doc)] without duplicates."""
    by_seg = {}
    for i, hs in enumerate(hits):
        for d, si, ti, L in hs:
            if si <= 1:
                by_seg.setdefault((d, si), []).append((ti, ti + L, i))
    links = set()
    for (d, si) in sorted(by_seg):
        seg = docs[d].segs[si]
        toks = seg.toks
        lst = by_seg[(d, si)]
        start_at = {}
        end_at = {}
        for a, b, i in lst:
            if a not in start_at or (b - a) > (start_at[a][1] - start_at[a][0]):
                start_at[a] = (a, b, i)
            if b not in end_at or (b - a) > (end_at[b][1] - end_at[b][0]):
                end_at[b] = (a, b, i)
        for b in sorted(end_at):
            x = end_at[b][2]
            for pat in HEARST_AFTER:
                L = len(pat)
                if b + L > len(toks) or any(toks[b + o].norm != pat[o] for o in range(L)):
                    continue
                if seg.sent[b + L - 1] != seg.sent[b - 1]:
                    continue
                p = b + L
                while p < len(toks) and seg.sent[p] == seg.sent[b - 1]:
                    if toks[p].norm in HEARST_LIST_SKIP:
                        p += 1
                        continue
                    if p not in start_at:
                        break
                    y = start_at[p][2]
                    if y != x:
                        links.add((x, y, d))
                    p = start_at[p][1]
                break
        # "Y1, Y2 and other X"
        for a in sorted(start_at):
            if a >= 2 and toks[a - 2].norm in ("and", "or") and toks[a - 1].norm == "other" \
                    and seg.sent[a - 2] == seg.sent[a]:
                x = start_at[a][2]
                p = a - 2
                while p > 0 and seg.sent[p - 1] == seg.sent[a]:
                    if p not in end_at:
                        break
                    y = end_at[p][2]
                    if y != x:
                        links.add((x, y, d))
                    p = end_at[p][0]
                    while p > 0 and toks[p - 1].norm in ("and", "or") and seg.sent[p - 1] == seg.sent[a]:
                        p -= 1
    return sorted(links)


def validate_params(P):
    """Same checks (and messages) as the Rust implementation."""
    for k, v in P.items():
        if k in INT_PARAMS:
            lo = 2 if k == "min_cluster_size" else (0 if k in ("max_contexts", "cooc_window") else 1)
            if v < lo:
                raise ValueError(f"{k} must be >= {lo}")
        elif k in FLOAT_PARAMS and not math.isfinite(v):
            raise ValueError(f"{k} must be finite")
    if not 0.0 <= P["gate_quantile"] <= 1.0:
        raise ValueError("gate_quantile must be in [0, 1]")
    if P["rrf_k"] <= 0.0:
        raise ValueError("rrf_k must be > 0")
    if P["cluster_selection"] not in ("eom", "leaf"):
        raise ValueError("cluster_selection must be 'eom' or 'leaf'")


def _build_corpus(inputs, warnings):
    """Parse every input, build the documents and drop entries without title and
    abstract and duplicates (same DOI, else same title tokens)."""
    input_info = []
    all_entries = []
    for src, (name, text) in enumerate(inputs):
        entries = parse_bibtex(text, warnings)
        input_info.append({"name": name, "sha256": sha256_hex(text.encode("utf-8")),
                           "entries": len(entries)})
        for e in entries:
            all_entries.append((src, e))
    docs = []
    seen = {}
    duplicates = []
    skipped = []
    dup_of = {}
    for src, e in all_entries:
        d = Doc(len(docs), e, src)
        if not d.title and not d.abstract:
            skipped.append(e["key"])
            continue
        ident = "doi:" + lower_str(d.doi) if d.doi else "title:" + " ".join(t.norm for t in d.segs[0].toks)
        if ident in seen:
            duplicates.append({"key": e["key"], "duplicate_of": docs[seen[ident]].key})
            dup_of[id(e)] = seen[ident]
            continue
        seen[ident] = len(docs)
        docs.append(d)
    return input_info, all_entries, docs, skipped, duplicates, dup_of


def verify_terms(inputs, blocks):
    """Verify given OR-blocks (e.g. a query edited by hand) against the seed
    papers, exactly like the pipeline verifies its own query.  A term matches a
    paper when its analysed token sequence occurs in the title, the abstract or
    a keyword.  Returns {"query", "query_sha256", "verification"}."""
    _, _, docs, _, _, _ = _build_corpus(inputs, [])
    blocks = [[t for t in b if analyze(t)] for b in blocks]
    blocks = [b for b in blocks if b]
    norms = [[[x.norm for x in analyze(t)] for t in b] for b in blocks]
    query = {dl: render_query(blocks, dl) for dl in DIALECTS}
    ver_docs = []
    matched = 0
    for d in docs:
        evid = []
        ok = len(blocks) > 0
        for bi, terms in enumerate(blocks):
            hit = {"block": bi, "term": None, "field": None}
            found = False
            for t, nm in zip(terms, norms[bi]):
                h = d.find(nm)
                if h:
                    hit = {"block": bi, "term": t, "field": d.segs[h[0][0]].field}
                    found = True
                    break
            if not found:
                ok = False
            evid.append(hit)
        matched += 1 if ok else 0
        ver_docs.append({"key": d.key, "title": d.title, "matched": ok, "blocks": evid})
    N = len(docs)
    return {
        "query": query,
        "query_sha256": sha256_hex(query["generic"].encode("utf-8")),
        "verification": {"total": N, "matched": matched, "seed_recall": r6(matched / N) if N else 0.0,
                         "documents": ver_docs},
    }


def run_pipeline(inputs, models, params=None):
    """inputs: [(name, text)], models: [StaticModel] -> (report dict, augmented_bib, zotero_js)."""
    P = dict(DEFAULT_PARAMS)
    if params:
        for k, v in params.items():
            if k not in P:
                raise ValueError(f"unknown parameter '{k}'")
            P[k] = v
    for k in INT_PARAMS:
        P[k] = int(P[k])
    for k in FLOAT_PARAMS:
        P[k] = float(P[k])
    validate_params(P)
    warnings = []

    # ---- 1. parse --------------------------------------------------------
    input_info, all_entries, docs, skipped, duplicates, dup_of = _build_corpus(inputs, warnings)
    N = len(docs)

    # ---- 2. candidates ----------------------------------------------------
    min_df = P["min_df"] if N >= 4 else 1
    P_eff = dict(P)
    P_eff["min_df"] = min_df
    nodes = extract_candidates(docs, P_eff, warnings)
    acr = find_acronyms(docs)
    merged = merge_acronyms(nodes, acr)
    # document hits (exact token-sequence matching over title/abstract/keywords)
    cindex = build_index(docs)
    node_hits = {}
    for key, nd in nodes.items():
        hits = []
        for norms in sorted(nd.variants):
            for d_idx, si, ti in find_all(docs, cindex, norms):
                hits.append((d_idx, si, ti, len(norms)))
        hits.sort()
        node_hits[key] = hits
    # match-level nesting: drop phrases that mostly occur inside a longer candidate
    # (generic heads / modifiers such as "physics" in "physics-informed ...")
    # Terms containing a word that is rare in general English (not a whole-word
    # entry of every loaded model vocabulary, e.g. "navier-stokes") are exempt.
    free_cnt, tot_cnt, _ = _free_hits(sorted(nodes), node_hits)
    for k in sorted(nodes):
        if not nodes[k].is_tag and tot_cnt[k] > 0 and free_cnt[k] < P["fragment_ratio"] * tot_cnt[k]:
            if models and any(_is_rare_word(t, models) for t in nodes[k].variant_list()[0][0]):
                continue
            del nodes[k]
    ranked = sorted(nodes, key=lambda k: (-len({h[0] for h in node_hits[k]}), -int(nodes[k].is_tag),
                                          -nodes[k].ntok, k))
    keys = sorted(ranked[:P["max_candidates"]])
    nodes = [nodes[k] for k in keys]
    hits = [node_hits[k] for k in keys]
    n = len(nodes)
    vlists = [nd.variant_list() for nd in nodes]
    displays = [nd.display() for nd in nodes]
    node_docs = [sorted({h[0] for h in hs}) for hs in hits]
    df = [len(x) for x in node_docs]
    _, _, free_docs_k = _free_hits(keys, dict(zip(keys, hits)))
    free_docs = [free_docs_k[k] for k in keys]
    hyponyms = find_hyponyms(docs, hits)

    # ---- 3. contexts + embeddings -----------------------------------------
    contexts = []
    for i in range(n):
        ctx = []
        text_docs = set()
        for d_idx, si, ti, L in hits[i]:
            if si <= 1:
                text_docs.add(d_idx)
                ctx.append((d_idx, si, docs[d_idx].segs[si].sent[ti]))
        for d_idx, si, ti, L in hits[i]:
            if si >= 2 and d_idx not in text_docs:
                ctx.append((d_idx, -1, -1))
        ctx = sorted(set(ctx))[:P["max_contexts"]]
        contexts.append(ctx)

    def context_string(c):
        d_idx, si, sent = c
        d = docs[d_idx]
        if si < 0:
            return d.context_text()
        seg = d.segs[si]
        idxs = [t for t, s in enumerate(seg.sent) if s == sent]
        return seg.text[seg.toks[idxs[0]].start:seg.toks[idxs[-1]].end]

    ctx_texts = [[context_string(c) for c in ctx] for ctx in contexts]
    short = []
    for i in range(n):
        has_text = any(h[1] <= 1 for h in hits[i])
        tiny = nodes[i].ntok == 1 or len(displays[i]) <= 5
        acronym = sum(1 for ch in displays[i] if is_upper_char(ch)) >= 2
        short.append(not has_text or (tiny and (nodes[i].is_tag or acronym)))
    # "specific" terms: multi-word, tags, acronyms, or containing a rare word.
    # A plain common word ("solutions", "predicting") is never specific.
    specific = []
    for i in range(n):
        acronym = sum(1 for ch in displays[i] if is_upper_char(ch)) >= 2
        rare = bool(models) and any(_is_rare_word(t, models) for t in nodes[i].variant_list()[0][0])
        specific.append(nodes[i].ntok > 1 or nodes[i].is_tag or acronym or rare)

    vectors = []  # per model: int64 matrix n x dim
    for m in models:
        terms = []
        ctxs = []
        for i in range(n):
            tv = np.zeros(m.dim, dtype=np.int64)
            for disp in sorted({v[1] for v in vlists[i]} | set(nodes[i].aliases)):
                tv = tv + m.embed(disp)
            terms.append(quantize_unit(tv.astype(np.float64)))
            cv = np.zeros(m.dim, dtype=np.int64)
            for t in ctx_texts[i]:
                cv = cv + m.embed(t)
            ctxs.append(quantize_unit(cv.astype(np.float64)))
        # mean-centering ("all-but-the-top"): remove the direction shared by every
        # term / context of this seed set so that only term-specific signal remains
        terms = _center(terms, m.dim)
        ctxs = _center(ctxs, m.dim)
        rows = []
        for i in range(n):
            w = P["short_context_weight"] if short[i] else P["context_weight"]
            if not ctxs[i].any() or w == 0.0:
                rows.append(terms[i])
                continue
            a = terms[i].astype(np.float64) / float(QSCALE)
            b = ctxs[i].astype(np.float64) / float(QSCALE)
            rows.append(quantize_unit((1.0 - w) * a + w * b))
        vectors.append(np.array(rows, dtype=np.int64).reshape(n, m.dim))

    # ---- 4. signals + RRF ---------------------------------------------------
    signal_names = [m.name for m in models] + ["cooc"]
    sims = []
    for Q in vectors:
        G = Q @ Q.T
        sims.append([[float(G[i, j]) / QSCALE2 for j in range(n)] for i in range(n)])
    # paradigmatic co-occurrence: +/- window content tokens around each occurrence
    W = P["cooc_window"]
    feats = []
    for i in range(n):
        f = {}
        for d_idx, si, ti, L in hits[i]:
            if si > 1:
                continue
            seg = docs[d_idx].segs[si]
            sent = seg.sent[ti]
            for o in range(1, W + 1):
                p = ti - o
                if p < 0 or seg.sent[p] != sent:
                    break
                t = seg.toks[p].norm
                if t not in STOPWORDS:
                    k = "L:" + s_stem(t)
                    f[k] = f.get(k, 0) + 1
            for o in range(W):
                p = ti + L + o
                if p >= len(seg.toks) or seg.sent[p] != sent:
                    break
                t = seg.toks[p].norm
                if t not in STOPWORDS:
                    k = "R:" + s_stem(t)
                    f[k] = f.get(k, 0) + 1
        feats.append(f)
    fcount = {}
    for f in feats:
        for k in f:
            fcount[k] = fcount.get(k, 0) + 1
    wfeats = [{k: c / math.sqrt(fcount[k]) for k, c in f.items()} for f in feats]
    norms_c = [math.sqrt(fsum([v * v for _, v in sorted(f.items())])) for f in wfeats]
    S_c = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s = _cosine_sparse(wfeats[i], wfeats[j], norms_c[i], norms_c[j])
            S_c[i][j] = s
            S_c[j][i] = s
    sims.append(S_c)

    K = P["neighbors"]
    k_rrf = P["rrf_k"]
    lists_all = []
    gates = []
    for S in sims:
        lists, gate = _neighbor_lists(S, P["gate_quantile"], K)
        lists_all.append(lists)
        gates.append(gate)
    R = [[0.0] * n for _ in range(n)]
    for s, lists in enumerate(lists_all):
        for i in range(n):
            for r, j in enumerate(lists[i]):
                R[i][j] += 1.0 / (k_rrf + (r + 1))
    rmax = 0.0
    for _ in sims:
        rmax += 1.0 / (k_rrf + 1.0)
    denom = 2.0 * rmax
    F = [[0.0] * n for _ in range(n)]
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                F[i][j] = (R[i][j] + R[j][i]) / denom
                D[i][j] = (1.0 - F[i][j]) + DIST_EPS


    # ---- 5. HDBSCAN -------------------------------------------------------
    labels, cinfo = hdbscan(D, P["min_cluster_size"], P["min_samples"], P["cluster_selection"])
    ncl = len(cinfo)
    core_members = [[i for i in range(n) if labels[i] == c] for c in range(ncl)]
    members = [list(m) for m in core_members]
    # attach noise terms that are strong mutual neighbours of a cluster member
    attached = {}
    for t in range(n):
        if labels[t] != -1 or ncl == 0:
            continue
        best_c, best_v = -1, 0.0
        for c in range(ncl):
            v = max(F[t][i] for i in core_members[c])
            if v > best_v:
                best_c, best_v = c, v
        if best_c >= 0 and best_v >= P["attach_threshold"]:
            attached[t] = best_c
            members[best_c].append(t)
    for c in range(ncl):
        members[c].sort()
    # anchor gating: a block keeps its anchor (the member found on its own in the
    # most seeds) and the members that are direct fused neighbours of the anchor;
    # this stops single-linkage chaining ("quantum" -> "quantum PINN" -> "PINN")
    anchors = []
    gated = []
    for c in range(ncl):
        a = sorted(members[c], key=lambda i: (-len(free_docs[i]), -df[i], i))[0]
        anchors.append(a)
        gated.append([i for i in members[c] if i == a or F[i][a] >= P["anchor_threshold"]])
    group_of = [-1] * n
    for c in range(ncl):
        for i in gated[c]:
            group_of[i] = c

    # hyponyms attested in >= min_df seeds ("LLMs such as GPT-4") pull in the
    # hyponym's gated cluster (its co-hyponyms) or the hyponym itself
    link_docs = {}
    for x, y, d in hyponyms:
        link_docs.setdefault((x, y), []).append(d)

    def collect_hypos(hyper_set, own_c, own_gated):
        out = {}
        own_set = set(own_gated)
        for (x, y) in sorted(link_docs):
            ds = sorted(set(link_docs[(x, y)]))
            if len(ds) < min_df or x not in hyper_set:
                continue
            cy = group_of[y]
            if cy == own_c:
                continue
            for t in (gated[cy] if cy >= 0 else [y]):
                if t not in out and t not in own_set and group_of[t] != own_c:
                    out[t] = (x, y, ds[0])
        return out

    node_p = [_term_prev(vlists[i][0][0], displays[i], models) for i in range(n)]
    node_norms = [[v[0] for v in vlists[i]] for i in range(n)]

    def minimal_terms(node_list):
        vs = sorted({v[0] for i in node_list for v in vlists[i]})
        return [x for x in vs if not any(_contains_seq(x, y) for y in vs)]

    def block_prev(node_list):
        min_vs = minimal_terms(node_list)
        norm_disp = {}
        for i in node_list:
            for nm, dp, _ in vlists[i]:
                if nm not in norm_disp:
                    norm_disp[nm] = dp
        s = fsum([_term_prev(nm, norm_disp[nm], models) for nm in min_vs])
        return 1.0 if s > 1.0 else s

    # seed-repair expansion of a candidate block, guarding against plain common
    # words diluting a specific core or subsuming a longer base phrase
    def expand_block(base_nl, a_c, gated_c):
        inb = set(base_nl)
        covered = set()
        for i in base_nl:
            covered.update(node_docs[i])
        base_norms = [v[0] for i in base_nl for v in vlists[i]]
        base_p = block_prev(base_nl)
        maxf = [0.0] * n
        for t in range(n):
            for i in gated_c:
                if F[t][i] > maxf[t]:
                    maxf[t] = F[t][i]
        added = []
        while len(covered) < N:
            best, best_key = None, None
            for t in range(n):
                if t in inb or maxf[t] < P["repair_threshold"]:
                    continue
                if not specific[t] and F[t][a_c] < P["repair_threshold"]:
                    continue
                if (not specific[t]) or F[t][a_c] == 0.0:
                    if any(_contains_seq(bn, tn) for bn in base_norms for tn in node_norms[t]):
                        continue
                if not specific[t] and node_p[t] > max(0.03, 1.5 * base_p):
                    continue
                gain = 0
                for d_ in node_docs[t]:
                    if d_ not in covered:
                        gain += 1
                if gain == 0:
                    continue
                key = (gain, maxf[t], df[t], -t)
                if best_key is None or key > best_key:
                    best, best_key = t, key
            if best is None:
                break
            inb.add(best)
            added.append(best)
            covered.update(node_docs[best])
        return sorted(inb), added

    def cover(node_list):
        s = set()
        for i in node_list:
            s.update(node_docs[i])
        return s

    def cover_free(node_list):
        s = set()
        for i in node_list:
            s.update(free_docs[i])
        return s

    def doc_mask(doc_set):
        m = 0
        for d_ in doc_set:
            m |= 1 << d_
        return m

    full_cov = []
    cands = []
    for c in range(ncl):
        hypo_full = collect_hypos(set(gated[c]), c, gated[c])
        base_full = sorted(set(gated[c]) | set(hypo_full))
        nodes_full, added_full = expand_block(base_full, anchors[c], gated[c])
        cov_full = cover(nodes_full)
        full_cov.append(cov_full)
        min_full = minimal_terms(nodes_full)
        if N > 0 and len(cov_full) / N >= P["min_block_coverage"]:
            cf_full = cover_free(nodes_full)
            cands.append({
                "parent": c,
                "nodes": nodes_full,
                "node_set": frozenset(nodes_full),
                "repaired": set(added_full),
                "hypo_add": hypo_full,
                "gated": gated[c],
                "cov": cov_full,
                "cov_free": cf_full,
                "cov_mask": doc_mask(cov_full),
                "free_mask": doc_mask(cf_full),
                "min_terms": min_full,
                "prev": block_prev(nodes_full),
            })

        # if the cluster mixes very common single words with narrower terms, also
        # evaluate a specific sub-block without the broad single words
        broad = {
            i for i in gated[c]
            if not specific[i] and len(vlists[i][0][0]) == 1 and node_p[i] > 0.05
        }
        narrow = [i for i in gated[c] if i not in broad]
        if broad and narrow:
            a_sub = sorted(narrow, key=lambda i: (-len(free_docs[i]), -df[i], i))[0]
            gated_sub = [i for i in narrow if i == a_sub or F[i][a_sub] >= P["anchor_threshold"]]
            hypo_sub = collect_hypos(set(gated_sub), c, gated[c])
            base_sub = sorted(set(gated_sub) | set(hypo_sub))
            nodes_sub, added_sub = expand_block(base_sub, a_sub, gated_sub)
            cov_sub = cover(nodes_sub)
            min_sub = minimal_terms(nodes_sub)
            if N > 0 and len(cov_sub) / N >= P["min_block_coverage"] and min_sub != min_full:
                cf_sub = cover_free(nodes_sub)
                cands.append({
                    "parent": c,
                    "nodes": nodes_sub,
                    "node_set": frozenset(nodes_sub),
                    "repaired": set(added_sub),
                    "hypo_add": hypo_sub,
                    "gated": gated_sub,
                    "cov": cov_sub,
                    "cov_free": cf_sub,
                    "cov_mask": doc_mask(cov_sub),
                    "free_mask": doc_mask(cf_sub),
                    "min_terms": min_sub,
                    "prev": block_prev(nodes_sub),
                })

    def centroid(model_idx, node_list):
        acc = np.zeros(vectors[model_idx].shape[1], dtype=np.int64)
        for i in node_list:
            acc = acc + vectors[model_idx][i]
        return quantize_unit(acc.astype(np.float64))

    cents = [[centroid(mi, core_members[c]) for mi in range(len(models))] for c in range(ncl)]

    def cluster_sim(a, b):
        if not models:
            return 0.0
        s = 0.0
        for mi in range(len(models)):
            s += float(int(cents[a][mi] @ cents[b][mi])) / QSCALE2
        return s / len(models)

    def lexically_nested_cands(ca, cb):
        """True if a minimal term of one block contains one of the other (not orthogonal)."""
        for x in ca["min_terms"]:
            for y in cb["min_terms"]:
                if x == y or _contains_seq(x, y) or _contains_seq(y, x):
                    return True
        return False

    # ---- 6. block selection -------------------------------------------------
    # Two-tier combinatorial selection over orthogonal blocks (up to max_blocks):
    # - Tier 1: combinations meeting target_recall with specificity >= 4.0 bits,
    #   preferring high free coverage and specificity.
    # - Tier 2 (heterogeneous fallback): balances recall^2 * spec / (spec + 8)
    #   above min_joint_recall, with a 1-block fallback at min_block_coverage.
    all_docs = set(range(N))
    selected = []
    if N > 0 and cands:
        tr = P["target_recall"]
        mbc = P["min_block_coverage"]
        min_joint_recall = min(tr, max(mbc, 0.6 * tr))

        def t2_score(cc, prod_p):
            r_cov = cc / float(N)
            sp = _log2_approx(1.0 / (prod_p if prod_p > 1e-12 else 1e-12))
            return (r_cov * r_cov) * (sp / (sp + 8.0))

        single_t2 = []
        for idx, cd in enumerate(cands):
            sc = t2_score(len(cd["cov"]), cd["prev"])
            single_t2.append((sc, len(cd["cov_free"]), -idx, idx))
        single_t2.sort(reverse=True)
        top_sc = [idx for _, _, _, idx in single_t2[:30]]
        by_free = sorted(range(len(cands)),
                         key=lambda i: (-len(cands[i]["cov_free"]), -len(cands[i]["cov"]), i))[:15]
        by_cov = sorted(range(len(cands)),
                        key=lambda i: (-len(cands[i]["cov"]), -len(cands[i]["cov_free"]), i))[:15]
        pool_ids = sorted(set(top_sc) | set(by_free) | set(by_cov))
        pool = [cands[i] for i in pool_ids]
        m = len(pool)

        compat = [[False] * m for _ in range(m)]
        for i in range(m):
            ci = pool[i]
            for j in range(i + 1, m):
                cj = pool[j]
                if ci["parent"] == cj["parent"]:
                    continue
                if ci["node_set"] & cj["node_set"]:
                    continue
                if cluster_sim(ci["parent"], cj["parent"]) > P["max_block_similarity"]:
                    continue
                if not lexically_nested_cands(ci, cj):
                    compat[i][j] = True
                    compat[j][i] = True

        single_map = [t2_score(len(pool[i]["cov"]), pool[i]["prev"]) for i in range(m)]

        best_t1 = None
        best_t1_key = None
        best_t2 = None
        best_t2_key = None
        best_fb = None
        best_fb_key = None

        def consider(idxs, cc, fc, pp):
            nonlocal best_t1, best_t1_key, best_t2, best_t2_key, best_fb, best_fb_key
            r_cov = cc / float(N)
            r_free = fc / float(N)
            sp = _log2_approx(1.0 / (pp if pp > 1e-12 else 1e-12))
            tie = tuple(-x for x in idxs)
            if r_cov >= tr and sp >= 4.0:
                k1 = ((0.5 + 0.5 * r_free) * sp, -pp, cc) + tie
                if best_t1_key is None or k1 > best_t1_key:
                    best_t1_key, best_t1 = k1, idxs
            sc2 = t2_score(cc, pp)
            k2 = (sc2, -pp, cc) + tie
            if r_cov >= min_joint_recall:
                if best_t2_key is None or k2 > best_t2_key:
                    best_t2_key, best_t2 = k2, idxs
            if len(idxs) == 1:
                if best_fb_key is None or k2 > best_fb_key:
                    best_fb_key, best_fb = k2, idxs

        max_b = P["max_blocks"]

        def search(start_idx, chosen_idxs, cm, fm, pp):
            for idx in range(start_idx, m):
                if any(not compat[prev][idx] for prev in chosen_idxs):
                    continue
                cd = pool[idx]
                cm_new = cd["cov_mask"] if not chosen_idxs else (cm & cd["cov_mask"])
                cc_new = cm_new.bit_count()
                r_new = cc_new / float(N)
                if chosen_idxs and r_new < min_joint_recall and r_new < tr:
                    continue
                fm_new = cd["free_mask"] if not chosen_idxs else (fm & cd["free_mask"])
                fc_new = fm_new.bit_count()
                pp_new = cd["prev"] if not chosen_idxs else (pp * cd["prev"])
                next_idxs = chosen_idxs + (idx,)
                consider(next_idxs, cc_new, fc_new, pp_new)
                if len(next_idxs) < max_b and (r_new >= min_joint_recall or r_new >= tr):
                    search(idx + 1, next_idxs, cm_new, fm_new, pp_new)

        search(0, (), 0, 0, 1.0)
        chosen_pool = best_t1 if best_t1 is not None else (best_t2 if best_t2 is not None else best_fb)
        if chosen_pool is not None:
            ordered = sorted(chosen_pool, key=lambda idx: (-len(pool[idx]["cov_free"]), -single_map[idx], idx))
            selected = [pool_ids[idx] for idx in ordered]

    in_block = {}
    block_nodes = []
    provenance = {}
    hypo_evidence = {}
    for b, ci in enumerate(selected):
        cd = cands[ci]
        c = cd["parent"]
        block_nodes.append(list(cd["nodes"]))
        for i in cd["nodes"]:
            in_block[i] = b
            if i in cd["repaired"]:
                provenance[i] = "repair"
            elif i in cd["hypo_add"] and labels[i] != c and attached.get(i) != c:
                provenance[i] = "hyponym"
                x, y, d = cd["hypo_add"][i]
                hypo_evidence[i] = {"hypernym": displays[x], "hyponym": displays[y], "key": docs[d].key}
            else:
                provenance[i] = "attached" if i in attached else "cluster"

    def block_cover(b):
        return cover(block_nodes[b])

    # terms per block, prune phrases subsumed by a shorter phrase of the same block
    blocks_out = []
    block_terms = []
    for b in range(len(selected)):
        order = sorted(block_nodes[b], key=lambda i: (-df[i], displays[i], i))
        terms = []
        seen_norms = set()
        for i in order:
            for norms, disp, cnt in vlists[i]:
                if norms in seen_norms:
                    continue
                seen_norms.add(norms)
                terms.append((norms, disp, i))
        kept = []
        pruned = []
        for norms, disp, i in terms:
            sub = None
            for norms2, disp2, i2 in terms:
                if _contains_seq(norms, norms2):
                    sub = disp2
                    break
            if sub is None:
                kept.append((norms, disp, i))
            else:
                pruned.append({"term": disp, "subsumed_by": sub})
        block_terms.append(kept)
        c = cands[selected[b]]["parent"]
        # suggestions for unmatched seeds: unused candidates occurring in them,
        # ranked by seeds recovered, then fused similarity to the block
        missing = all_docs - block_cover(b)
        sugg = []
        for t in range(n):
            if t in in_block:
                continue
            gain = len(missing & set(node_docs[t]))
            if gain == 0:
                continue
            score = max(F[t][i] for i in block_nodes[b])
            if score <= 0.0:
                continue
            sugg.append((-gain, -score, -df[t], t))
        sugg.sort()
        blocks_out.append({
            "id": b,
            "cluster": c,
            "label": "",
            "terms": [disp for _, disp, _ in kept],
            "nodes": [{"term": displays[i], "provenance": provenance[i], "df": df[i],
                       "evidence": hypo_evidence.get(i)} for i in order],
            "pruned": pruned,
            "coverage": len(block_cover(b)),
            "suggestions": [{"term": displays[t], "recovers": -g, "fused": r6(-sc)}
                            for g, sc, _, t in sugg[:5]],
        })

    # ---- 7. query + verification -----------------------------------------------
    term_lists = [[disp for _, disp, _ in kept] for kept in block_terms]
    query = {dl: render_query(term_lists, dl) for dl in DIALECTS}
    field_name = lambda d, si: d.segs[si].field
    ver_docs = []
    matched = 0
    for d in docs:
        evid = []
        ok = True
        for b, kept in enumerate(block_terms):
            hit = None
            for norms, disp, i in kept:
                h = d.find(list(norms))
                if h:
                    hit = {"block": b, "term": disp, "field": field_name(d, h[0][0])}
                    break
            if hit is None:
                ok = False
                hit = {"block": b, "term": None, "field": None}
            evid.append(hit)
        if not block_terms:
            ok = False
        matched += 1 if ok else 0
        ver_docs.append({"key": d.key, "title": d.title, "matched": ok, "blocks": evid})

    # ---- 8. canonical tags (Zotero) ---------------------------------------------
    def centrality(i, group):
        s = 0.0
        for j in group:
            if j != i:
                s += F[i][j]
        return s

    concepts = []
    concept_of_cluster = {}
    sel_by_cluster = {cands[ci]["parent"]: b for b, ci in enumerate(selected)}
    sel_clusters = [cands[ci]["parent"] for ci in selected]
    order_clusters = sel_clusters + [c for c in range(ncl) if c not in sel_by_cluster]
    for c in order_clusters:
        b = sel_by_cluster.get(c)
        if b is not None:
            sel_node_set = set(block_nodes[b])
            group = [i for i in core_members[c] if i in sel_node_set]
            if not group:
                group = cands[selected[b]]["gated"]
            if not group:
                group = core_members[c]
        else:
            group = core_members[c]
            if len(full_cov[c]) < min_df or not any(nodes[i].is_tag for i in group):
                continue  # other clusters only when grounded in an author keyword
        canon = sorted(group, key=lambda i: (-int(nodes[i].is_tag), -df[i], -centrality(i, group),
                                             displays[i], i))[0]
        tnodes = block_nodes[b] if b is not None else members[c]
        concept_of_cluster[c] = len(concepts)
        concepts.append({"tag": P["tag_prefix"] + displays[canon], "block": b, "cluster": c,
                         "terms": [displays[i] for i in sorted(tnodes, key=lambda i: (-df[i], displays[i], i))],
                         "nodes": sorted(tnodes)})
    for b, ci in enumerate(selected):
        c = cands[ci]["parent"]
        blocks_out[b]["label"] = concepts[concept_of_cluster[c]]["tag"][len(P["tag_prefix"]):]
    assignments = []
    for d in docs:
        tags = []
        for con in concepts:
            ev = None
            for i in sorted(con["nodes"], key=lambda i: (-df[i], displays[i], i)):
                for norms, disp, cnt in vlists[i]:
                    h = d.find(list(norms))
                    if h:
                        ev = {"tag": con["tag"], "term": disp, "field": field_name(d, h[0][0])}
                        break
                if ev:
                    break
            if ev:
                tags.append(ev)
        assignments.append({"key": d.key, "doi": d.doi, "title": d.title, "tags": tags})
    con_docs = []
    for con in concepts:
        con_docs.append(sum(1 for a in assignments if any(t["tag"] == con["tag"] for t in a["tags"])))
    for con, cnt in zip(concepts, con_docs):
        con["documents"] = cnt
        del con["nodes"]

    # ---- report ---------------------------------------------------------------
    cand_out = []
    for i in range(n):
        nb = []
        order = sorted((j for j in range(n) if j != i and F[i][j] > 0.0), key=lambda j: (-F[i][j], j))[:5]
        for j in order:
            rk = {}
            for s in range(len(sims)):
                lst = lists_all[s][i]
                rk[signal_names[s]] = lst.index(j) + 1 if j in lst else None
            nb.append({"term": displays[j], "fused": r6(F[i][j]), "ranks": rk})
        cand_out.append({
            "id": i,
            "term": displays[i],
            "variants": [v[1] for v in vlists[i]],
            "aliases": sorted(set(nodes[i].aliases)),
            "df": df[i],
            "tag": nodes[i].is_tag,
            "cluster": labels[i],
            "block": in_block.get(i),
            "neighbors": nb,
        })
    clusters_out = []
    for c in range(ncl):
        clusters_out.append({
            "id": c,
            "terms": [displays[i] for i in core_members[c]],
            "attached": [displays[i] for i in members[c] if i in attached],
            "coverage": len(full_cov[c]),
            "stability": r6(cinfo[c]["stability"]),
        })
    model_out = [{"name": m.name, "repo": m.spec.get("repo", ""), "revision": m.spec.get("revision", ""),
                  "role": m.spec.get("role", ""), "dim": m.dim, "vocab": m.rows} for m in models]
    report = {
        "tool": "bib2boolsearch",
        "version": VERSION,
        "inputs": input_info,
        "models": model_out,
        "params": P,
        "corpus": {
            "documents": N,
            "with_abstract": sum(1 for d in docs if d.abstract),
            "with_keywords": sum(1 for d in docs if d.tags),
            "skipped": skipped,
            "duplicates": duplicates,
            "effective_min_df": min_df,
        },
        "signals": [{"name": signal_names[s], "gate": r6(gates[s])} for s in range(len(sims))],
        "acronyms": [{"short": sf, "long": lf} for sf, lf in merged],
        "candidates": cand_out,
        "clusters": clusters_out,
        "blocks": blocks_out,
        "query": query,
        "query_sha256": sha256_hex(query["generic"].encode("utf-8")),
        "verification": {
            "total": N,
            "matched": matched,
            "seed_recall": r6(matched / N) if N else 0.0,
            "documents": ver_docs,
        },
        "zotero": {"concepts": concepts, "assignments": assignments},
        "warnings": warnings,
    }
    tag_map = {}
    for a, d in zip(assignments, docs):
        tag_map[id(d.entry)] = [t["tag"] for t in a["tags"]]
    for src, e in all_entries:
        if id(e) in dup_of:
            tag_map[id(e)] = [t["tag"] for t in assignments[dup_of[id(e)]]["tags"]]
    aug = augment_bib(inputs, all_entries, tag_map)
    zjs = zotero_script(assignments, report)
    return report, aug, zjs


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------

def augment_bib(inputs, all_entries, tag_map):
    """Original BibTeX with canonical tags merged into each entry's keywords field."""
    outs = []
    for src, (name, text) in enumerate(inputs):
        edits = []  # (pos_start, pos_end, replacement)
        for s, e in all_entries:
            if s != src:
                continue
            tags = tag_map.get(id(e), [])
            if not tags:
                continue
            existing = set()
            kw_field = None
            for fname in TAG_FIELDS:
                if fname in e["fields"]:
                    for part in latex_to_text(e["fields"][fname]).replace(";", ",").split(","):
                        if strip_ws(part):
                            existing.add(lower_str(strip_ws(part)))
                    if kw_field is None and fname in ("keywords", "keyword"):
                        kw_field = fname
            new = [t for t in tags if lower_str(t) not in existing]
            if not new:
                continue
            if kw_field is not None:
                vs, ve = e["spans"][kw_field]
                raw = text[vs:ve]
                if raw.startswith("{") and raw.endswith("}") and _single_group(raw):
                    inner = raw[1:-1]
                    sep = ", " if strip_ws(inner) else ""
                    edits.append((vs, ve, "{" + inner + sep + ", ".join(new) + "}"))
                else:
                    value = e["fields"][kw_field]
                    sep = ", " if strip_ws(value) else ""
                    edits.append((vs, ve, "{" + value + sep + ", ".join(new) + "}"))
            else:
                close = e["close"]
                p = close
                while p > e["start"] and text[p - 1] in WHITESPACE:
                    p -= 1
                field = "keywords = {" + ", ".join(new) + "}"
                if text[p - 1] == ",":
                    edits.append((p, p, "\n  " + field + ","))
                else:
                    edits.append((p, p, ",\n  " + field))
        edits.sort()
        buf = []
        last = 0
        for a, b, rep in edits:
            buf.append(text[last:a])
            buf.append(rep)
            last = b
        buf.append(text[last:])
        outs.append("".join(buf))
    return "\n".join(outs)


def _single_group(raw):
    depth = 0
    i = 0
    n = len(raw)
    while i < n:
        c = raw[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and i != n - 1:
                return False
        i += 1
    return True


def _js(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def zotero_script(assignments, report):
    lines = [
        "// bib2boolsearch " + VERSION + " - canonical tags for your seed papers.",
        "// Query fingerprint (SHA-256 of the generic query): " + report["query_sha256"],
        "// Zotero 7: Tools > Developer > Run JavaScript, tick 'Run as async function', paste, Run.",
        "// Items are matched by DOI, then by exact title, in your personal library.",
        "const ASSIGNMENTS = [",
    ]
    for a in assignments:
        if not a["tags"]:
            continue
        lines.append("  " + _js({"key": a["key"], "doi": a["doi"], "title": a["title"],
                                 "tags": [t["tag"] for t in a["tags"]]}) + ",")
    lines += [
        "];",
        "const libraryID = Zotero.Libraries.userLibraryID;",
        "let tagged = 0;",
        "const missing = [];",
        "for (const a of ASSIGNMENTS) {",
        "  let ids = [];",
        "  if (a.doi) {",
        "    const s = new Zotero.Search();",
        "    s.libraryID = libraryID;",
        "    s.addCondition('DOI', 'is', a.doi);",
        "    ids = await s.search();",
        "  }",
        "  if (!ids.length && a.title) {",
        "    const s = new Zotero.Search();",
        "    s.libraryID = libraryID;",
        "    s.addCondition('title', 'is', a.title);",
        "    ids = await s.search();",
        "  }",
        "  if (!ids.length) { missing.push(a.key); continue; }",
        "  for (const id of ids) {",
        "    const item = await Zotero.Items.getAsync(id);",
        "    for (const t of a.tags) item.addTag(t);",
        "    await item.saveTx();",
        "    tagged++;",
        "  }",
        "}",
        "return `Tagged ${tagged} item(s); not found: ${missing.length ? missing.join(', ') : 'none'}`;",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Model loading / download
# --------------------------------------------------------------------------

def default_cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "bib2boolsearch")


def model_file_url(spec, fname):
    """Download URL of a model file: Hugging Face, or the spec's own URL template."""
    if spec.get("url"):
        return spec["url"].replace("{file}", fname)
    return f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{fname}"


def fetch_model_files(spec, cache_dir, offline=False):
    d = os.path.join(cache_dir, spec["repo"].replace("/", "__"), spec["revision"])
    out = {}
    for fname in MODEL_FILES:
        expected = spec["files"][fname]
        data = None
        # a model shipped in this repository (models/...) is read from the checkout
        if spec.get("path"):
            local = os.path.join(os.path.dirname(os.path.abspath(__file__)), spec["path"], fname)
            if os.path.exists(local):
                with open(local, "rb") as fh:
                    data = fh.read()
                if sha256_hex(data) != expected:
                    data = None
            if data is not None:
                out[fname] = data
                continue
        path = os.path.join(d, fname)
        if os.path.exists(path):
            with open(path, "rb") as fh:
                data = fh.read()
            if sha256_hex(data) != expected:
                data = None
        if data is None:
            if offline:
                raise RuntimeError(f"{spec['repo']}/{fname} not in cache and --offline given")
            os.makedirs(d, exist_ok=True)
            url = model_file_url(spec, fname)
            print(f"downloading {url}", file=sys.stderr)
            req = urllib.request.Request(url, headers={"User-Agent": "bib2boolsearch/" + VERSION})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            got = sha256_hex(data)
            if got != expected:
                raise RuntimeError(f"checksum mismatch for {url}: {got} != {expected}")
            tmp = path + ".part"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        out[fname] = data
    return out


def load_models(names, cache_dir, model_dirs=None, offline=False):
    model_dirs = model_dirs or {}
    reg = {m["name"]: m for m in MODEL_REGISTRY}
    models = []
    for name in names:
        if name not in reg:
            raise ValueError(f"unknown model '{name}' (choose from {', '.join(reg)})")
        spec = reg[name]
        if name in model_dirs:
            files = {}
            for fname in MODEL_FILES:
                with open(os.path.join(model_dirs[name], fname), "rb") as fh:
                    files[fname] = fh.read()
                got = sha256_hex(files[fname])
                if got != spec["files"][fname]:
                    raise RuntimeError(f"{name}/{fname}: checksum {got} does not match the pinned revision")
        else:
            files = fetch_model_files(spec, cache_dir, offline)
        models.append(StaticModel(spec, files["tokenizer.json"], files["model.safetensors"]))
    return models


def read_text(path):
    with open(path, "rb") as fh:
        data = fh.read()
    text = data.decode("utf-8", errors="replace")
    if text.startswith("﻿"):
        text = text[1:]
    return text


def _parse_param(s):
    if "=" not in s:
        raise argparse.ArgumentTypeError("expected key=value")
    k, v = s.split("=", 1)
    k = k.strip().replace("-", "_")
    if k in INT_PARAMS:
        return k, int(v)
    if k in FLOAT_PARAMS:
        return k, float(v)
    if k in STR_PARAMS:
        return k, v
    raise argparse.ArgumentTypeError(f"unknown parameter '{k}'")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deterministic BibTeX/BibLaTeX -> Boolean search query.")
    ap.add_argument("inputs", nargs="+", help=".bib files (BibTeX or BibLaTeX)")
    ap.add_argument("-o", "--report", help="write the JSON report here")
    ap.add_argument("--format", default="generic", choices=DIALECTS, help="query dialect printed to stdout")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help=f"comma-separated models ({','.join(m['name'] for m in MODEL_REGISTRY)}) or 'none'; "
                         f"default {','.join(DEFAULT_MODELS)}")
    ap.add_argument("--model-dir", action="append", default=[], metavar="NAME=DIR",
                    help="load a model from a local directory (tokenizer.json + model.safetensors)")
    ap.add_argument("--cache-dir", default=default_cache_dir())
    ap.add_argument("--offline", action="store_true", help="never download models")
    ap.add_argument("--param", action="append", default=[], type=_parse_param, metavar="KEY=VALUE",
                    help="override a pipeline parameter (see DEFAULT_PARAMS)")
    ap.add_argument("--bib-out", help="write the seed BibTeX with canonical tags added to keywords")
    ap.add_argument("--zotero-js", help="write a Zotero 'Run JavaScript' snippet that adds the tags")
    ap.add_argument("--verify-terms", metavar="BLOCKS.json",
                    help="instead of building a query, verify the OR-blocks in this JSON file "
                         "([[term, ...], ...], e.g. an edited query) against the seeds and print the result")
    args = ap.parse_args(argv)

    if args.verify_terms:
        try:
            with open(args.verify_terms, encoding="utf-8") as fh:
                blocks = json.load(fh)
            if not (isinstance(blocks, list) and all(isinstance(b, list) and all(isinstance(t, str) for t in b)
                                                     for b in blocks)):
                raise ValueError("--verify-terms expects a JSON list of lists of strings")
            inputs = [(os.path.basename(p), read_text(p)) for p in args.inputs]
        except (ValueError, OSError) as e:
            print(f"bib2boolsearch: {e}", file=sys.stderr)
            return 1
        res = verify_terms(inputs, blocks)
        text = json.dumps(res, ensure_ascii=False, indent=2) + "\n"
        if args.report:
            with open(args.report, "w", encoding="utf-8") as fh:
                fh.write(text)
        else:
            sys.stdout.write(text)
        v = res["verification"]
        print(f"# seed recall {v['matched']}/{v['total']}  sha256={res['query_sha256'][:16]}", file=sys.stderr)
        return 0

    names = [] if args.models.strip() in ("", "none") else [x.strip() for x in args.models.split(",") if x.strip()]
    model_dirs = {}
    for md in args.model_dir:
        if "=" not in md:
            ap.error("--model-dir expects NAME=DIR")
        k, v = md.split("=", 1)
        model_dirs[k] = v
    try:
        models = load_models(names, args.cache_dir, model_dirs, args.offline)
        inputs = [(os.path.basename(p), read_text(p)) for p in args.inputs]
        report, aug, zjs = run_pipeline(inputs, models, dict(args.param))
    except (ValueError, RuntimeError, OSError) as e:
        print(f"bib2boolsearch: {e}", file=sys.stderr)
        return 1
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    if args.bib_out:
        with open(args.bib_out, "w", encoding="utf-8") as fh:
            fh.write(aug)
    if args.zotero_js:
        with open(args.zotero_js, "w", encoding="utf-8") as fh:
            fh.write(zjs)
    v = report["verification"]
    print(report["query"][args.format])
    print(f"# seed recall {v['matched']}/{v['total']}  blocks={len(report['blocks'])}  "
          f"candidates={len(report['candidates'])}  sha256={report['query_sha256'][:16]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
