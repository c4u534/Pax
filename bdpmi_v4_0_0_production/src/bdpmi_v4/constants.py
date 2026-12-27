"""BDPMI v4.0.0 Dual-Plane Constants & Immutable Governance Locks.

All values in the M_closed section are exact integers (zero IEEE-754 floats).
M_disparate constants are explicitly partitioned below the boundary comment.
"""

from __future__ import annotations

from typing import Dict, Final, FrozenSet, Tuple

# === IMMUTABLE ANTI-SELF-INJECTION LOCK ===
HOST_LLM_INJECTION_ALLOWED: Final[bool] = False
VERSION: Final[str] = "4.0.0"

# === M_CLOSED ZERO-FLOAT CONSTANTS ===
GF16_POLY_FULL: Final[int] = 0x0001_002D
GF16_POLY_MASK: Final[int] = 0x002D
GF16_POLY_REDUCIBLE_LEGACY: Final[int] = 0x11021
CCBS_MAGIC: Final[bytes] = b"CCBS"

# Atlas-28 / Root-34 / Vowel-6 Cryptographic Provenance Anchors
P28_SHA256_HEX: Final[str] = "f2b04d41e2700bc0c21644620cb76cbabf297dfc601aebe1f1c5cb3e44fc9021"
P28_XOR32: Final[int] = 0xB46BA35B
P28_GF16_HASH: Final[int] = 0xFDA5
ATLAS_27_XOR32: Final[int] = 0xC078ADF1
ATLAS_27_CHAIN_HEX: Final[str] = "d8d3d03202ec9705014f8bb6fb999db580a2570dbbd25f3aeff0b3b6bbac4f54"
ATLAS_28_XOR32: Final[int] = 0x74130EAA
ATLAS_28_CHAIN_HEX: Final[str] = "43c30fb3a4c074d89a9c9bc0d832bab9acd63d931accf4ccd91d049ee4d07f01"
VOWEL6_CHAIN_HEX: Final[str] = "cd190f1c7440e3401107ddad1cf5b77f266382d2193a45e44bb58be375ea8b8c"
ROOT_34_SEAL_HEX: Final[str] = "6553c343277c33f258e821442249e044823fc40e4b79f5c0d73deb034fdff37d"

# Q16.16 & Q32.32 Fixed-Point Scales
Q16_SHIFT: Final[int] = 16
Q16_ONE: Final[int] = 1 << 16
Q16_HALF: Final[int] = 1 << 15
Q32_ONE: Final[int] = 1 << 32
Q16_G0: Final[int] = 55188
Q16_COS30: Final[int] = 56756
Q16_SIN30: Final[int] = 32768
Q16_COS60: Final[int] = 32768
Q16_SIN60: Final[int] = 56756
Q16_PI_OVER_6: Final[int] = 34315
Q16_PI_OVER_2: Final[int] = 102944
Q16_X_MIN: Final[int] = (Q16_ONE + 4) // 9  # 7282 ~= 1/9
SPHERE_R2_Q16: Final[int] = Q16_ONE
DEC_SCALE: Final[int] = 10_000
G0_BPS: Final[int] = 8421
ACTIVE_LANE_TAG: Final[int] = 0x78E8

# ECPE Reverse Diffusion Weights (Q16.16)
ECPE_W_S_Q16: Final[int] = 51118
ECPE_W_A_Q16: Final[int] = 9175

# Exact 64-bit Invertible SplitMix Multiplier Pair (verified MUL_FWD * MUL_INV == 1 mod 2^64)
MASK64: Final[int] = 0xFFFF_FFFF_FFFF_FFFF
MUL_FWD: Final[int] = 0x9E37_79B9_7F4A_7C15
MUL_INV: Final[int] = 0xF1DE_83E1_9937_733D
SEED_FWD_DEFAULT: Final[int] = 0xA5A5_5A5A_F0F0_0F0F
SEED_REV_DEFAULT: Final[int] = 0x5A5A_A5A5_0F0F_F0F0

# 4-Zone Belnap Paraconsistent Register Constants
Q_REG: Final[int] = 256
HALF_Q: Final[int] = 128
TAG_DYADIC: Final[int] = 0b00
TAG_RATIO: Final[int] = 0b01
TAG_EMPTY: Final[int] = 0b10
TAG_STASIS: Final[int] = 0b11
ZONE_NAMES: Final[Dict[int, str]] = {
    0b00: "LEFT_DOT_DYADIC",
    0b01: "RIGHT_SLASH_RATIO",
    0b10: "GATE_OR_EMPTY",
    0b11: "GATE_OR_STASIS",
}

# English 98-pair Bigram Zero-Set Z_0 (x=676, z=578, z/2=289=17^2, D=390728)
Z0_BIGRAMS_98: Final[FrozenSet[str]] = frozenset({
    "bq", "bx", "bz", "cf", "cg", "cj", "cp", "cv", "cw", "cx", "dx", "fq", "fv", "fx",
    "gv", "gx", "hx", "hz", "jb", "jc", "jd", "jf", "jg", "jh", "jj", "jl", "jm", "jn",
    "jq", "jt", "jv", "jw", "jx", "jy", "jz", "kq", "kv", "kx", "kz", "lx", "mg", "mj",
    "mz", "pq", "pv", "px", "qc", "qd", "qe", "qf", "qg", "qh", "qj", "qk", "ql", "qm",
    "qo", "qp", "qq", "qr", "qs", "qt", "qv", "qw", "qx", "qy", "qz", "sx", "tq", "tx",
    "vc", "vf", "vj", "vk", "vm", "vp", "vq", "vw", "vx", "vz", "wj", "wq", "wv", "wx",
    "xj", "xk", "xm", "xr", "yq", "zf", "zj", "zx", "fb", "fh", "fj", "fk", "fm", "fp",
})
X_TOTAL: Final[int] = 676
Z_ACTIVE: Final[int] = X_TOTAL - len(Z0_BIGRAMS_98)  # 578
Z_HALF: Final[int] = Z_ACTIVE // 2  # 289 == 17^2
D_JOINT: Final[int] = X_TOTAL * Z_ACTIVE  # 390728

# POS Tags, 4x4 Integer Syntactic Operator G_INT & 8-Octant Integer Rotors
POS_TAGS: Final[Tuple[str, ...]] = ("NOUN", "VERB", "ADJ", "PREP")
POS_IDX: Final[Dict[str, int]] = {t: i for i, t in enumerate(POS_TAGS)}
G_INT_ROWS: Final[Tuple[Tuple[int, ...], ...]] = (
    (-1, 1, -1, 1),
    (1, -1, 1, 1),
    (1, -1, 0, -1),
    (1, -1, 1, -1),
)
ROTORS_8_INT: Final[Tuple[Tuple[int, int], ...]] = (
    (1024, 0), (724, 724), (0, 1024), (-724, 724),
    (-1024, 0), (-724, -724), (0, -1024), (724, -724),
)

# Mersenne Prime Lattice Anchors (M_2 through M_31)
MERSENNE_PRIMES: Final[Dict[str, int]] = {
    "M2": 3,
    "M3": 7,
    "M5": 31,
    "M7": 127,
    "M13": 8191,
    "M17": 131071,
    "M19": 524287,
    "M31": 2147483647,
}

# 384-Point Cubesphere Verification Layering & 4D Tesseract Parcel Registries
CUBESPHERE_LAYERS: Final[Tuple[int, ...]] = (1, 8, 24, 48, 96, 207)
INNER_DB_NAMES: Final[Tuple[str, ...]] = (
    "Qdrant", "Milvus", "Weaviate", "Pinecone", "FAISS", "LanceDB", "Vespa", "Chroma",
)
OUTER_DB_NAMES: Final[Tuple[str, ...]] = (
    "Neo4j", "SurrealDB", "FalkorDB", "pgvector", "Vald", "Marqo", "Elasticsearch", "RedisVector",
)

# Sim0-000 Mechanical Budget (Exact Joules)
SIM0_Q_TOTAL_J: Final[int] = 2_344_960

# === M_DISPARATE BOUNDARY (Smooth ML, Gyro, Acoustic & UI Constants) ===
G0_FLOAT: Final[float] = 0.8421
PHI_FLOAT: Final[float] = 1.618033988749895
K_BRIDGE: Final[float] = G0_FLOAT / PHI_FLOAT  # 0.52044642...
CCBS_PALETTE_16X9_V1: Final[Dict[str, str]] = {
    "bg_dark": "#0B121E",
    "panel_bg": "#142030",
    "primary_cyan": "#3689A0",
    "accent_teal": "#66BBB2",
    "alert_crimson": "#DC143C",
    "text_light": "#EAF2FA",
    "text_muted": "#9BB2C9",
    "border_slate": "#4D7C96",
}
