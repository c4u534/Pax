"""BDPMI v4.0.0 44-English-Phoneme Catalog, VowelLattice6D, Radix-45, LOO Probes & SVD Procrustes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .constants import K_BRIDGE

PHONEME_44_CATALOG: List[Tuple[str, str, str, str, Tuple[int, int, int], List[float]]] = [
    ("IY", "iː", "vowel", "I3", (270, 2290, 3010), [1, 1, 1, 0, 0, 0, 0.2, 1.0]),
    ("IH", "ɪ", "vowel", "I3", (390, 1990, 2550), [1, 1, 1, 0, 0, 0, 0.3, 0.8]),
    ("EY", "eɪ", "vowel", "E2", (480, 1900, 2600), [1, 1, 1, 0, 0, 0, 0.2, 0.7]),
    ("EH", "ɛ", "vowel", "E2", (530, 1840, 2480), [1, 1, 1, 0, 0, 0, 0.3, 0.5]),
    ("AE", "æ", "vowel", "A1", (660, 1720, 2410), [1, 1, 1, 0, 0, 0, 0.3, 0.2]),
    ("AA", "ɑː", "vowel", "A1", (730, 1090, 2440), [1, 1, 1, 0, 0, 0, 0.9, 0.1]),
    ("AO", "ɔː", "vowel", "O5", (570, 840, 2410), [1, 1, 1, 0, 0.7, 0, 0.9, 0.3]),
    ("OW", "oʊ", "vowel", "O5", (500, 900, 2400), [1, 1, 1, 0, 0.8, 0, 0.9, 0.6]),
    ("UH", "ʊ", "vowel", "U7", (440, 1020, 2240), [1, 1, 1, 0, 0.8, 0, 0.8, 0.8]),
    ("UW", "uː", "vowel", "U7", (300, 870, 2240), [1, 1, 1, 0, 0.9, 0, 0.9, 1.0]),
    ("AH", "ʌ", "vowel", "A1", (640, 1190, 2390), [1, 1, 1, 0, 0, 0, 0.6, 0.4]),
    ("AX", "ə", "vowel", "E2", (500, 1500, 2500), [1, 1, 1, 0, 0, 0, 0.5, 0.5]),
    ("AY", "aɪ", "vowel", "Y25", (700, 1450, 2550), [1, 1, 1, 0, 0, 0, 0.4, 0.4]),
    ("AW", "aʊ", "vowel", "O5", (700, 1050, 2350), [1, 1, 1, 0, 0.6, 0, 0.8, 0.3]),
    ("OY", "ɔɪ", "vowel", "Y25", (540, 1250, 2480), [1, 1, 1, 0, 0.6, 0, 0.6, 0.5]),
    ("ER", "ɜːr", "vowel", "E2", (490, 1350, 1690), [1, 1, 1, 0, 0.4, 0.7, 0.5, 0.5]),
    ("AR", "ɑːr", "vowel", "A1", (680, 1180, 1750), [1, 1, 1, 0, 0.2, 0.6, 0.8, 0.2]),
    ("OR", "ɔːr", "vowel", "O5", (530, 920, 1720), [1, 1, 1, 0, 0.7, 0.6, 0.8, 0.4]),
    ("IR", "ɪər", "vowel", "I3", (360, 1920, 1850), [1, 1, 1, 0, 0.2, 0.6, 0.4, 0.8]),
    ("UR", "ʊər", "vowel", "U7", (410, 1080, 1780), [1, 1, 1, 0, 0.7, 0.6, 0.7, 0.7]),
    ("P", "p", "stop", "A1", (180, 750, 2100), [0, 0, 0, 0, 1, 0, 0, 0]),
    ("B", "b", "stop", "A1", (200, 1100, 2500), [1, 0, 0, 0, 1, 0, 0, 0]),
    ("T", "t", "stop", "E2", (200, 1800, 2700), [0, 0, 0, 0, 0, 1, 0, 0]),
    ("D", "d", "stop", "E2", (250, 1800, 3000), [1, 0, 0, 0, 0, 1, 0, 0]),
    ("K", "k", "stop", "O5", (220, 2300, 2300), [0, 0, 0, 0, 0, 0, 1, 0]),
    ("G", "g", "stop", "O5", (220, 1600, 2700), [1, 0, 0, 0, 0, 0, 1, 0]),
    ("CH", "tʃ", "affricate", "I3", (240, 2100, 2900), [0, 0, 0.2, 0, 0.2, 0.9, 0.2, 0]),
    ("JH", "dʒ", "affricate", "I3", (250, 2050, 2850), [1, 0, 0.2, 0, 0.2, 0.9, 0.2, 0]),
    ("F", "f", "fricative", "U7", (300, 1300, 2400), [0, 0, 1, 0, 1, 0, 0, 0]),
    ("V", "v", "fricative", "U7", (280, 1350, 2450), [1, 0, 1, 0, 1, 0, 0, 0]),
    ("TH", "θ", "fricative", "E2", (320, 1650, 2600), [0, 0, 1, 0, 0.1, 1, 0, 0]),
    ("DH", "ð", "fricative", "E2", (310, 1680, 2620), [1, 0, 1, 0, 0.1, 1, 0, 0]),
    ("S", "s", "fricative", "I3", (350, 1850, 2800), [0, 0, 1, 0, 0, 1, 0, 0]),
    ("Z", "z", "fricative", "I3", (320, 1820, 2780), [1, 0, 1, 0, 0, 1, 0, 0]),
    ("SH", "ʃ", "fricative", "I3", (300, 2150, 2850), [0, 0, 1, 0, 0.3, 0.9, 0.2, 0]),
    ("ZH", "ʒ", "fricative", "I3", (290, 2120, 2820), [1, 0, 1, 0, 0.3, 0.9, 0.2, 0]),
    ("HH", "h", "fricative", "A1", (500, 1500, 2500), [0, 0, 1, 0, 0, 0, 0.2, 0]),
    ("M", "m", "nasal", "A1", (250, 1000, 2200), [1, 1, 0, 1, 1, 0, 0, 0]),
    ("N", "n", "nasal", "E2", (280, 1700, 2600), [1, 1, 0, 1, 0, 1, 0, 0]),
    ("NG", "ŋ", "nasal", "O5", (260, 2000, 2500), [1, 1, 0, 1, 0, 0, 1, 0]),
    ("L", "l", "liquid", "E2", (350, 1200, 2700), [1, 1, 1, 0, 0, 1, 0.2, 0.3]),
    ("R", "ɹ", "liquid", "E2", (420, 1300, 1650), [1, 1, 1, 0, 0.4, 0.7, 0.5, 0.4]),
    ("W", "w", "glide", "U7", (310, 760, 2200), [1, 1, 1, 0, 1, 0, 0.9, 0.9]),
    ("Y", "j", "glide", "Y25", (280, 2250, 3000), [1, 1, 1, 0, 0, 0.4, 0.8, 0.9]),
]

ARPABET_44: Tuple[str, ...] = tuple(r[0] for r in PHONEME_44_CATALOG)
PHONEME_IDX_45: Dict[str, int] = {ph: i + 1 for i, ph in enumerate(ARPABET_44)}
PHONEME_META: Dict[str, Tuple[str, str, str, Tuple[int, int, int], List[float]]] = {
    r[0]: (r[1], r[2], r[3], r[4], r[5]) for r in PHONEME_44_CATALOG
}
PHONEME_FORMANTS: Dict[str, Tuple[int, int, int]] = {r[0]: r[4] for r in PHONEME_44_CATALOG}
VOWEL_CORE_PRIME: Dict[str, int] = {"A1": 2, "E2": 3, "I3": 5, "O5": 7, "U7": 11, "Y25": 13}

_DIGRAPH_G2P: Dict[str, str] = {
    "ch": "CH", "sh": "SH", "th": "TH", "ng": "NG", "ph": "F",
    "ee": "IY", "oo": "UW", "ai": "EY", "ay": "EY", "ea": "IY",
    "oa": "OW", "ou": "AW", "ow": "OW", "oi": "OY", "oy": "OY",
    "ar": "AR", "or": "OR", "er": "ER", "ir": "IR", "ur": "UR", "qu": "K",
}
_CHAR_G2P: Dict[str, str] = {
    "a": "AE", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F", "g": "G",
    "h": "HH", "i": "IH", "j": "JH", "k": "K", "l": "L", "m": "M", "n": "N",
    "o": "AA", "p": "P", "q": "K", "r": "R", "s": "S", "t": "T", "u": "AH",
    "v": "V", "w": "W", "x": "S", "y": "Y", "z": "Z",
}

FEATURE_NAMES: Tuple[str, ...] = (
    "voiced", "sonorant", "continuant", "nasal",
    "labial", "coronal", "dorsal", "vowel_height",
)


def encode_phoneme_seq_int(phonemes: Sequence[str]) -> int:
    pid = 0
    for ph in phonemes:
        pid = pid * 45 + PHONEME_IDX_45[ph]
    return pid


def decode_phoneme_seq_int(pid: int) -> Tuple[str, ...]:
    out: List[str] = []
    n = int(pid)
    while n > 0:
        n, rem = divmod(n, 45)
        out.append(ARPABET_44[rem - 1])
    return tuple(reversed(out))


def word_to_phonemes_44(word: str) -> Tuple[str, ...]:
    w = "".join(c for c in word.lower() if "a" <= c <= "z")
    out: List[str] = []
    i = 0
    while i < len(w):
        if i + 1 < len(w) and w[i : i + 2] in _DIGRAPH_G2P:
            out.append(_DIGRAPH_G2P[w[i : i + 2]])
            i += 2
        else:
            out.append(_CHAR_G2P[w[i]])
            i += 1
    return tuple(out) if out else ("AX",)


def build_phoneme_basis_12d() -> np.ndarray:
    basis = np.zeros((44, 12), dtype=np.float64)
    for idx, (_, _, _, vc, (f1, f2, f3), feat8) in enumerate(PHONEME_44_CATALOG):
        basis[idx, :8] = feat8
        basis[idx, 8:11] = [f1 / 800.0, f2 / 2500.0, f3 / 3200.0]
        basis[idx, 11] = math.log(VOWEL_CORE_PRIME[vc]) / math.log(13.0)
    return basis


@dataclass
class PhonemeProcrustesBundle:
    d_phon: int
    d_model_target: int
    basis_12d: np.ndarray
    e_phon_init: np.ndarray
    e_phon_tuned: np.ndarray
    e_phon_online: np.ndarray
    w_procrustes_bridge: np.ndarray
    probe_scores: Dict[str, float]
    mean_probe_acc: float
    orth_err: float
    recon_err: float
    online_updates: int = 0

    def compose_syllable_vec(
        self, onset: Tuple[str, ...], nucleus: str, coda: Tuple[str, ...]
    ) -> np.ndarray:
        o = (
            np.mean([self.e_phon_tuned[PHONEME_IDX_45[p] - 1] for p in onset], axis=0)
            if onset
            else np.zeros(self.d_phon, dtype=np.float64)
        )
        n = self.e_phon_tuned[PHONEME_IDX_45[nucleus] - 1]
        c = (
            np.mean([self.e_phon_tuned[PHONEME_IDX_45[p] - 1] for p in coda], axis=0)
            if coda
            else np.zeros(self.d_phon, dtype=np.float64)
        )
        v = 0.30 * o + 0.45 * n + 0.25 * c
        return v / (np.linalg.norm(v) + 1e-12)

    def adapt_online_phoneme_stream(
        self, phonemes: Sequence[str], lr: float = 0.015
    ) -> Dict[str, float]:
        """Updates e_phon_online (never mutates frozen e_phon_tuned reference) via coarticulation pull."""
        if len(phonemes) < 2:
            return {"drift_from_tuned": 0.0, "online_updates": float(self.online_updates)}
        for i in range(len(phonemes) - 1):
            p0 = PHONEME_IDX_45.get(phonemes[i], 12) - 1
            p1 = PHONEME_IDX_45.get(phonemes[i + 1], 12) - 1
            tgt = self.e_phon_tuned[p1]
            # Pull toward coarticulation neighbor anchored softly to frozen basis
            upd = (1.0 - lr) * self.e_phon_online[p0] + (0.65 * lr) * tgt + (0.35 * lr) * self.e_phon_tuned[p0]
            self.e_phon_online[p0] = upd / (np.linalg.norm(upd) + 1e-12)
            self.online_updates += 1
        drift = float(np.mean(np.linalg.norm(self.e_phon_online - self.e_phon_tuned, axis=1)))
        return {"drift_from_tuned": round(drift, 6), "online_updates": float(self.online_updates)}


def train_phoneme_procrustes_bundle(
    d_phon: int = 64,
    d_model_target: int = 256,
    epochs: int = 40,
    seed: int = 2026,
) -> PhonemeProcrustesBundle:
    """Trains contrastive 44-phoneme embeddings, evaluates LOO ridge probes, and locks SVD Procrustes."""
    basis = build_phoneme_basis_12d()
    rng = np.random.default_rng(seed)
    q_init, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_phon, 12)))
    e_init = (basis @ q_init.T).copy()
    e_cur = e_init.copy()

    b_norm = basis / (np.linalg.norm(basis, axis=1, keepdims=True) + 1e-12)
    s_tgt = b_norm @ b_norm.T
    for _ in range(epochs):
        en = e_cur / (np.linalg.norm(e_cur, axis=1, keepdims=True) + 1e-12)
        e_cur -= 0.08 * (2.0 / (44.0 * 44.0)) * ((en @ en.T - s_tgt) @ en)
    e_tuned = e_cur / (np.linalg.norm(e_cur, axis=1, keepdims=True) + 1e-12)

    probe_scores: Dict[str, float] = {}
    eye_d = 1e-2 * np.eye(d_phon, dtype=np.float64)
    for fi, fn in enumerate(FEATURE_NAMES):
        yb = (basis[:, fi] >= 0.5).astype(np.float64) * 2.0 - 1.0
        if np.sum(yb > 0) < 3 or np.sum(yb < 0) < 3:
            continue
        correct = 0
        for h in range(44):
            mask = np.ones(44, dtype=bool)
            mask[h] = False
            x_tr, y_tr = e_tuned[mask], yb[mask]
            wp = np.linalg.solve(x_tr.T @ x_tr + eye_d, x_tr.T @ y_tr)
            pred = 1.0 if float(e_tuned[h] @ wp) >= 0.0 else -1.0
            if pred == yb[h]:
                correct += 1
        probe_scores[fn] = correct / 44.0
    mean_acc = float(np.mean(list(probe_scores.values())))

    a_ref, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_model_target, d_phon)))
    y_anc = (e_tuned @ a_ref.T) * K_BRIDGE
    up, _, vtp = np.linalg.svd(e_tuned.T @ y_anc, full_matrices=False)
    w_proc = (up @ vtp) * K_BRIDGE
    w_unit = w_proc / K_BRIDGE
    orth_err = float(np.max(np.abs(w_unit @ w_unit.T - np.eye(d_phon))))
    recon_err = float(np.max(np.abs(e_tuned @ w_proc - y_anc)))

    return PhonemeProcrustesBundle(
        d_phon=d_phon,
        d_model_target=d_model_target,
        basis_12d=basis,
        e_phon_init=e_init,
        e_phon_tuned=e_tuned,
        e_phon_online=e_tuned.copy(),
        w_procrustes_bridge=w_proc,
        probe_scores=probe_scores,
        mean_probe_acc=mean_acc,
        orth_err=orth_err,
        recon_err=recon_err,
    )
