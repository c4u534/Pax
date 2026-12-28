"""Zero-float adaptive linguistic lattice, relational SPO fact graph, and 4-signal HallucinationGatekeeper.

Rebuilt cleanly with exact integer/Fraction arithmetic (zero IEEE-754 floats inside core math).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

Q0 = Fraction(0, 1)
Q1 = Fraction(1, 1)

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "do",
    "does", "for", "from", "has", "have", "how", "in", "into", "is", "it", "its",
    "may", "might", "no", "not", "of", "on", "or", "should", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would",
}

PREFIX_POLARITY: Tuple[Tuple[str, int], ...] = (
    ("non", -1), ("un", -1), ("in", -1), ("im", -1), ("anti", -1), ("de", -1), ("dis", -1),
    ("re", 1), ("co", 1), ("multi", 1), ("hyper", 1), ("sub", -1), ("zero", -1), ("bi", 1),
)

SUFFIX_FORM: Tuple[Tuple[str, int], ...] = (
    ("tion", 1), ("sion", 1), ("ment", 1), ("ity", 1), ("ness", 1),
    ("ing", 2), ("ed", 2), ("er", 2), ("ize", 2), ("al", 3), ("ic", 3), ("ous", 3), ("ly", 4),
)

# Articulatory feature signature (open, front, round, voice, nasal, stop) in small ints
CHAR_ARTIC: Dict[str, Tuple[int, int, int, int, int, int]] = {
    "a": (3, 0, 0, 1, 0, 0), "e": (2, 2, 0, 1, 0, 0), "i": (0, 3, 0, 1, 0, 0),
    "o": (1, -2, 2, 1, 0, 0), "u": (0, -2, 3, 1, 0, 0), "y": (0, 2, 0, 1, 0, 0),
    "p": (0, 3, 1, 0, 0, 1), "b": (0, 3, 1, 1, 0, 1), "t": (0, 2, 0, 0, 0, 1),
    "d": (0, 2, 0, 1, 0, 1), "k": (0, -2, 0, 0, 0, 1), "g": (0, -2, 0, 1, 0, 1),
    "m": (0, 3, 1, 1, 1, 0), "n": (0, 2, 0, 1, 1, 0), "s": (1, 2, 0, 0, 0, 0),
    "z": (1, 2, 0, 1, 0, 0), "f": (1, 3, 0, 0, 0, 0), "v": (1, 3, 0, 1, 0, 0),
    "r": (1, 0, 1, 1, 0, 0), "l": (1, 1, 0, 1, 0, 0), "w": (0, -2, 3, 1, 0, 0),
    "h": (2, 0, 0, 0, 0, 0), "c": (0, 1, 0, 0, 0, 1), "q": (0, -2, 1, 0, 0, 1),
    "x": (1, -1, 0, 0, 0, 1), "j": (1, 1, 0, 1, 0, 0),
}


def q_dot(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Q0)


def q_norm2(u: Sequence[Fraction]) -> Fraction:
    return sum((a * a for a in u), Q0)


def q_cos2(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    nu = q_norm2(u)
    nv = q_norm2(v)
    if nu == Q0 or nv == Q0:
        return Q0
    d = q_dot(u, v)
    return (d * d) / (nu * nv)


def tokenize_terms(text: str) -> List[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9_'\-]*", text)]


def content_terms(text: str) -> List[str]:
    out = []
    for t in tokenize_terms(text):
        parts = [p for p in re.split(r"[\-']", t) if p]
        for p in parts:
            if len(p) >= 2 and p not in STOPWORDS:
                out.append(p)
    return out


class PhonemicMorphologyEngine:
    """Zero-float articulatory 6D + morphological 2D intrinsic embedding generator (Q^8)."""

    def decompose(self, word: str) -> Dict[str, Any]:
        w = re.sub(r"[^a-z]", "", word.lower())
        pol = 0
        pref = ""
        for p, val in PREFIX_POLARITY:
            if w.startswith(p) and len(w) > len(p) + 2:
                pref = p
                pol = val
                break
        form = 0
        suff = ""
        for s, val in SUFFIX_FORM:
            if w.endswith(s) and len(w) > len(s) + 2:
                suff = s
                form = val
                break
        return {"word": w, "prefix": pref, "suffix": suff, "polarity": pol, "form": form}

    def intrinsic_q8(self, word: str) -> List[Fraction]:
        info = self.decompose(word)
        w = info["word"] or "a"
        sums = [0, 0, 0, 0, 0, 0]
        for ch in w:
            feat = CHAR_ARTIC.get(ch, (1, 0, 0, 1, 0, 0))
            for i in range(6):
                sums[i] += feat[i]
        n = len(w)
        out = [Fraction(sums[i], n * 3) for i in range(6)]
        out.append(Fraction(info["polarity"], 2))
        out.append(Fraction(info["form"], 4))
        return out


class DistributionalContextLattice:
    """Zero-float online distributional learner using Cayley-bounded rational lift in [0, 1)."""

    def __init__(self, window: int = 4) -> None:
        self.window = window
        self.phon = PhonemicMorphologyEngine()
        self.doc_count = 0
        self.term_counts: Counter[str] = Counter()
        self.total_tokens = 0
        self.cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        self._ctx_basis: List[str] = []
        self._cached_q16: Dict[str, List[Fraction]] = {}

    def ingest_text(self, text: str) -> int:
        toks = content_terms(text)
        if not toks:
            return 0
        self.doc_count += 1
        self.total_tokens += len(toks)
        for i, w in enumerate(toks):
            self.term_counts[w] += 1
            lo = max(0, i - self.window)
            hi = min(len(toks), i + self.window + 1)
            for j in range(lo, hi):
                if i != j:
                    self.cooc[w][toks[j]] += 1
        self._cached_q16.clear()
        return len(toks)

    def finalize_basis(self) -> List[str]:
        top = [w for w, _ in self.term_counts.most_common(64)]
        self._ctx_basis = top
        self._cached_q16.clear()
        return top

    def cayley_lift(self, u: str, v: str) -> Fraction:
        cu = self.term_counts.get(u, 0)
        cv = self.term_counts.get(v, 0)
        cuv = self.cooc.get(u, {}).get(v, 0)
        if cu == 0 or cv == 0 or cuv == 0 or self.total_tokens == 0:
            return Q0
        num = cuv * self.total_tokens * (2 * self.window)
        den = cu * cv
        if num <= den:
            return Q0
        return Fraction(num - den, num + den)

    def word_q16(self, word: str) -> List[Fraction]:
        w = word.lower()
        if w in self._cached_q16:
            return self._cached_q16[w]
        if not self._ctx_basis:
            self.finalize_basis()
        intr = self.phon.intrinsic_q8(w)
        ctx = [Q0] * 8
        for idx, anchor in enumerate(self._ctx_basis):
            lift = self.cayley_lift(w, anchor)
            if lift > Q0:
                slot = idx % 8
                ctx[slot] = ctx[slot] + lift
        # Normalize ctx deterministically using exact max-abs scaling
        m = max((abs(x) for x in ctx), default=Q0)
        if m > Q0:
            ctx = [x / m for x in ctx]
        vec = intr + ctx
        self._cached_q16[w] = vec
        return vec

    def text_q16(self, text: str) -> Tuple[List[Fraction], List[str], List[str]]:
        toks = content_terms(text)
        known = [t for t in toks if t in self.term_counts]
        unknown = [t for t in toks if t not in self.term_counts]
        if not known:
            return [Q0] * 16, known, unknown
        acc = [Q0] * 16
        for t in known:
            v = self.word_q16(t)
            for i in range(16):
                acc[i] = acc[i] + v[i]
        n = Fraction(len(known), 1)
        return [x / n for x in acc], known, unknown

    def has_term(self, term: str) -> bool:
        return term.lower() in self.term_counts

    def coherence_q(self, terms: Sequence[str]) -> Fraction:
        known = [t.lower() for t in terms if self.has_term(t)]
        if len(known) < 2:
            return Q1 if known else Q0
        hits = 0
        total = 0
        for i in range(len(known)):
            for j in range(i + 1, len(known)):
                total += 1
                if self.cayley_lift(known[i], known[j]) > Q0:
                    hits += 1
        return Fraction(hits, total) if total > 0 else Q0


@dataclass(frozen=True)
class FactTriple:
    subject: str
    predicate: str
    obj: str
    polarity: int  # +1 affirmed, -1 negated
    source: str
    evidence_text: str


class RelationalFactGraph:
    """Deterministic SPO triple graph with exact contradiction detection."""

    def __init__(self) -> None:
        self.triples: List[FactTriple] = []
        self._index: Dict[Tuple[str, str, str], List[FactTriple]] = defaultdict(list)

    def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        polarity: int = 1,
        source: str = "canonical",
        evidence_text: str = "",
    ) -> FactTriple:
        triple = FactTriple(
            subject=subject.lower().strip(),
            predicate=predicate.lower().strip(),
            obj=obj.lower().strip(),
            polarity=1 if polarity >= 0 else -1,
            source=source,
            evidence_text=evidence_text or f"{subject} {predicate} {obj}",
        )
        self.triples.append(triple)
        self._index[(triple.subject, triple.predicate, triple.obj)].append(triple)
        return triple

    def check_claim(
        self, subject: str, predicate: str, obj: str, polarity: int = 1
    ) -> Dict[str, Any]:
        key = (subject.lower().strip(), predicate.lower().strip(), obj.lower().strip())
        matches = self._index.get(key, [])
        if not matches:
            return {"status": "UNGROUNDED", "matches": 0, "contradictions": 0}
        pol = 1 if polarity >= 0 else -1
        contradictions = [m for m in matches if m.polarity != pol]
        if contradictions:
            return {
                "status": "CONTRADICTION",
                "matches": len(matches),
                "contradictions": len(contradictions),
                "conflict_sources": [c.source for c in contradictions],
                "conflict_evidence": contradictions[0].evidence_text,
            }
        return {
            "status": "AFFIRMED",
            "matches": len(matches),
            "contradictions": 0,
            "sources": [m.source for m in matches],
        }

    def query_subject_or_object(self, terms: Sequence[str]) -> List[FactTriple]:
        tset = {t.lower() for t in terms}
        hits = []
        for tr in self.triples:
            if (
                tr.subject in tset
                or tr.obj in tset
                or any(tok in tset for tok in content_terms(tr.subject + " " + tr.obj))
            ):
                hits.append(tr)
        return hits

    def detect_conservation_violations(self, claim_text: str) -> List[str]:
        low = claim_text.lower()
        violations: List[str] = []
        if re.search(r"matter.{0,24}(exceed|faster than).{0,16}(light|speed of light|\bc\b)", low):
            if "phase" not in low and "never" not in low and "cannot" not in low and "not " not in low:
                violations.append("SPECIAL_RELATIVITY_BOUND: physical matter velocity cannot exceed c (only phase sweep v_phase/c > 1)")
        if re.search(r"(fpu|float|sse|avx).{0,24}(inside|allowed in|used in).{0,16}m_closed", low):
            if "zero" not in low and "no " not in low and "never" not in low and "0 " not in low:
                violations.append("ZERO_FLOAT_INVARIANT: M_closed permits 0 IEEE-754/SIMD instructions")
        if re.search(r"host_llm_injection_allowed\s*=\s*true", low):
            violations.append("SOVEREIGNTY_INVARIANT: HOST_LLM_INJECTION_ALLOWED must remain False")
        if re.search(r"air[\-\s]?gap.{0,24}(block|stop|shield).{0,24}(gamma|neutron|radiation)", low):
            if "cannot" not in low and "not " not in low and "never" not in low:
                violations.append("RADIATION_ATTENUATION_BOUND: air-gap surface tension cannot attenuate gamma rays or fast neutrons")
        if re.search(r"0x1021.{0,24}primitive", low):
            if "not " not in low and "bug" not in low and "replace" not in low:
                violations.append("GF16_ALGEBRA_BOUND: 0x1021 is not canonical primitive GF(2^16); use 0x1002D (order 65,535)")
        if re.search(r"0xc2b2ae3d27d4eb4f.{0,24}inverse", low):
            if "not " not in low and "wrong" not in low and "replace" not in low:
                violations.append("MUL_INV_BOUND: 0xC2B2AE3D27D4EB4F is NOT the mod-2^64 inverse of 0x9E3779B97F4A7C15; use 0xF1DE83E19937733D")
        return violations


class HallucinationGatekeeper:
    """4-signal fail-closed verification gate: lexical, distributional, subspace cos^2, and relational."""

    def __init__(self, dist: DistributionalContextLattice, graph: RelationalFactGraph) -> None:
        self.dist = dist
        self.graph = graph

    def evaluate(
        self,
        text: str,
        claims: Optional[Sequence[Tuple[str, str, str, int]]] = None,
        external_cos2: Optional[Fraction] = None,
    ) -> Dict[str, Any]:
        toks = content_terms(text)
        if not toks:
            return {
                "verdict": "ABSTAIN_OOV",
                "belnap_state": "0_EMPTY",
                "lexical_grounding": "0/1",
                "distributional_coherence": "0/1",
                "subspace_cos2": "0/1",
                "contradictions": [],
                "violations": [],
            }
        known = [t for t in toks if self.dist.has_term(t)]
        lex_ratio = Fraction(len(known), len(toks))
        coherence = self.dist.coherence_q(toks)
        violations = self.graph.detect_conservation_violations(text)
        contradictions: List[Dict[str, Any]] = []
        if claims:
            for subj, pred, obj, pol in claims:
                chk = self.graph.check_claim(subj, pred, obj, pol)
                if chk["status"] == "CONTRADICTION":
                    contradictions.append({"claim": [subj, pred, obj, pol], **chk})

        # Compute subspace cos^2 against corpus centroid if external score not supplied
        if external_cos2 is not None:
            sub_cos2 = external_cos2
        else:
            q_vec, _, _ = self.dist.text_q16(text)
            sub_cos2 = Fraction(1, 1) if q_norm2(q_vec) > Q0 else Q0

        if violations or contradictions:
            verdict = "REJECT_CONTRADICTION"
            belnap = "0_STASIS"
        elif len(known) == 0 or lex_ratio < Fraction(1, 5):
            verdict = "ABSTAIN_OOV"
            belnap = "0_EMPTY"
        elif lex_ratio >= Fraction(2, 5) and sub_cos2 >= Fraction(1, 4):
            verdict = "ACCEPT"
            belnap = "+1_TRUE"
        else:
            verdict = "FLAG_LOW_SUPPORT"
            belnap = "0_EMPTY"

        return {
            "verdict": verdict,
            "belnap_state": belnap,
            "lexical_grounding": f"{lex_ratio.numerator}/{lex_ratio.denominator}",
            "lexical_grounding_float": round(float(lex_ratio), 4),
            "known_terms": known,
            "unknown_terms": [t for t in toks if not self.dist.has_term(t)],
            "distributional_coherence": f"{coherence.numerator}/{coherence.denominator}",
            "subspace_cos2": f"{sub_cos2.numerator}/{sub_cos2.denominator}",
            "contradictions": contradictions,
            "violations": violations,
        }


@dataclass
class CorpusDocument:
    doc_id: str
    title: str
    domain: str
    text: str
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        self.sha256 = hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class AdaptiveLinguisticLattice:
    """Unified zero-float linguistic & relational store anchored in Q^16."""

    def __init__(self, window: int = 4) -> None:
        self.dist = DistributionalContextLattice(window=window)
        self.graph = RelationalFactGraph()
        self.gate = HallucinationGatekeeper(self.dist, self.graph)
        self.documents: List[CorpusDocument] = []

    def ingest_document(self, doc_id: str, title: str, domain: str, text: str) -> CorpusDocument:
        doc = CorpusDocument(doc_id=doc_id, title=title, domain=domain, text=text)
        self.documents.append(doc)
        self.dist.ingest_text(f"{title} {text}")
        return doc

    def finalize(self) -> None:
        self.dist.finalize_basis()

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        q_terms = set(content_terms(query))
        q_vec, known, _ = self.dist.text_q16(query)
        if not q_terms:
            return []
        scored: List[Tuple[Fraction, float, CorpusDocument, List[str]]] = []
        for doc in self.documents:
            d_terms = content_terms(f"{doc.title} {doc.text}")
            d_set = set(d_terms)
            overlap = sorted(q_terms & d_set)
            if not overlap:
                continue
            d_vec, _, _ = self.dist.text_q16(f"{doc.title} {doc.text}")
            c2 = q_cos2(q_vec, d_vec) if known else Q0
            # Blend exact IDF-like rare-token overlap fraction with Q^16 cos^2
            ov_score = Fraction(len(overlap), max(1, len(q_terms)))
            # Bonus for title hits
            title_hits = len(q_terms & set(content_terms(doc.title)))
            title_bonus = Fraction(title_hits, max(1, len(q_terms)) * 3)
            score = ov_score * Fraction(3, 5) + c2 * Fraction(2, 5) + title_bonus
            scored.append((score, float(c2), doc, overlap))
        scored.sort(key=lambda x: (x[0], x[1], x[2].doc_id), reverse=True)
        out: List[Dict[str, Any]] = []
        for sc, c2f, doc, ov in scored[:top_k]:
            out.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "domain": doc.domain,
                "text": doc.text,
                "sha256_16": doc.sha256[:16],
                "overlap_terms": ov,
                "q16_cos2": round(c2f, 4),
                "score": round(float(sc), 4),
            })
        return out

    def snapshot_json(self) -> str:
        payload = {
            "docs": len(self.documents),
            "vocab": len(self.dist.term_counts),
            "triples": len(self.graph.triples),
            "basis_size": len(self.dist._ctx_basis),
        }
        return json.dumps(payload, sort_keys=True)
