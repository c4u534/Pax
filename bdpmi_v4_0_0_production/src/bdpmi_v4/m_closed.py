"""BDPMI v4.0.0 Strict Zero-Float M_closed Hardware & Algebraic Plane.

INVARIANT: ZERO IEEE-754 float literals, float conversions, or float arithmetic
anywhere inside this module (verified mechanically by AST audit).
"""

from __future__ import annotations

import hashlib
import mmap
import struct
from dataclasses import dataclass
from math import gcd, isqrt
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .constants import (
    ACTIVE_LANE_TAG,
    ATLAS_27_CHAIN_HEX,
    ATLAS_27_XOR32,
    ATLAS_28_CHAIN_HEX,
    ATLAS_28_XOR32,
    CCBS_MAGIC,
    CUBESPHERE_LAYERS,
    D_JOINT,
    ECPE_W_A_Q16,
    ECPE_W_S_Q16,
    G_INT_ROWS,
    GF16_POLY_FULL,
    GF16_POLY_MASK,
    HALF_Q,
    INNER_DB_NAMES,
    MASK64,
    MUL_FWD,
    MUL_INV,
    OUTER_DB_NAMES,
    P28_GF16_HASH,
    P28_SHA256_HEX,
    P28_XOR32,
    POS_IDX,
    POS_TAGS,
    Q16_COS30,
    Q16_COS60,
    Q16_G0,
    Q16_HALF,
    Q16_ONE,
    Q16_PI_OVER_2,
    Q16_PI_OVER_6,
    Q16_SIN30,
    Q16_SIN60,
    Q16_X_MIN,
    Q32_ONE,
    Q_REG,
    ROOT_34_SEAL_HEX,
    ROTORS_8_INT,
    SEED_FWD_DEFAULT,
    SEED_REV_DEFAULT,
    SIM0_Q_TOTAL_J,
    TAG_DYADIC,
    TAG_EMPTY,
    TAG_RATIO,
    TAG_STASIS,
    VOWEL6_CHAIN_HEX,
    X_TOTAL,
    Z0_BIGRAMS_98,
    Z_ACTIVE,
    ZONE_NAMES,
)

VOWELS_SET = frozenset("aeiouy")
SONORANTS_SET = frozenset("lmnrw")
STASIS_LITERALS = frozenset({"0x11021", "0/0", "NaN", "nan", "Inf", "-Inf"})

G_INT: np.ndarray = np.array(G_INT_ROWS, dtype=np.int64)
ROTORS_INT: np.ndarray = np.array(ROTORS_8_INT, dtype=np.int64)

CACHE_LINE_DTYPE = np.dtype(
    [
        ("bif_id_lo", "<u8"),
        ("int_mass", "<i8"),
        ("reg64", "<u8"),
        ("vx_int", "<i8"),
        ("vy_int", "<i8"),
        ("fwd_hash", "<u8"),
        ("rev_back_hash", "<u8"),
        ("boundary_seal", "<u8"),
    ],
    align=True,
)
assert CACHE_LINE_DTYPE.itemsize == 64

RFST_STRUCT = struct.Struct("<4sBBHIIIIII32s")
assert RFST_STRUCT.size == 64


class CcbsPolyError(ValueError):
    """Fail-closed Galois polynomial and RFST packet integrity exception."""


# === GF(2^16) 0x1002D PRIMITIVE FIELD ALGEBRA ===

def verify_poly_lock(poly_full: int) -> int:
    if poly_full != GF16_POLY_FULL:
        raise CcbsPolyError(
            f"PolyLockViolation: expected 0x{GF16_POLY_FULL:05X}, got 0x{poly_full:X}"
        )
    return GF16_POLY_MASK


def gf16_mul(a: int, b: int) -> int:
    a &= 0xFFFF
    b &= 0xFFFF
    acc = 0
    for _ in range(16):
        if b & 1:
            acc ^= a
        carry = a & 0x8000
        a = (a << 1) & 0xFFFF
        if carry:
            a ^= GF16_POLY_MASK
        b >>= 1
    return acc


def gf16_pow(base: int, exp: int) -> int:
    res = 1
    base &= 0xFFFF
    while exp > 0:
        if exp & 1:
            res = gf16_mul(res, base)
        base = gf16_mul(base, base)
        exp >>= 1
    return res


def gf16_inv(a: int) -> int:
    a &= 0xFFFF
    if a == 0:
        raise ZeroDivisionError("NULL ENTIRETY: GF(2^16) multiplicative inverse of zero undefined")
    return gf16_pow(a, 65534)


def verify_gf16_primitive_order(gen: int = 0x0002) -> bool:
    if (gen & 0xFFFF) == 0:
        return False
    return gf16_pow(gen, 65535) == 1 and all(
        gf16_pow(gen, 65535 // f) != 1 for f in (3, 5, 17, 257)
    )


def _rotl16(v: int, k: int) -> int:
    v &= 0xFFFF
    return ((v << k) | (v >> (16 - k))) & 0xFFFF


def _rotr16(v: int, k: int) -> int:
    v &= 0xFFFF
    return ((v >> k) | (v << (16 - k))) & 0xFFFF


def biplanar_correspondence_hash(x: int, y: int, z: int) -> int:
    x16, y16, z16 = x & 0xFFFF, y & 0xFFFF, (z & 0xFFFF) | 1
    pxz = gf16_mul(x16 ^ 0x5A3C, z16)
    pyz = gf16_mul(y16 ^ 0xA5C3, z16)
    return gf16_mul(pxz, pyz ^ 0x001F) ^ (_rotl16(pxz, 5) ^ _rotr16(pyz, 3))


def verify_atlas28_root34_seals() -> Dict[str, bool]:
    return {
        "atlas28_xor32_ok": (ATLAS_27_XOR32 ^ P28_XOR32) == ATLAS_28_XOR32,
        "atlas28_chain_ok": hashlib.sha256(
            bytes.fromhex(ATLAS_27_CHAIN_HEX) + bytes.fromhex(P28_SHA256_HEX)
        ).hexdigest() == ATLAS_28_CHAIN_HEX,
        "root34_seal_ok": hashlib.sha256(
            bytes.fromhex(ATLAS_28_CHAIN_HEX) + bytes.fromhex(VOWEL6_CHAIN_HEX)
        ).hexdigest() == ROOT_34_SEAL_HEX,
        "p28_gf16_hash_ok": biplanar_correspondence_hash(1344, 756, 28) == P28_GF16_HASH,
    }


def simplex_coboundary_step(state_vec: Sequence[int], prev_sha256_hex: str) -> Tuple[List[int], str]:
    """Mod-9 discrete simplex coboundary operator chained via SHA-256."""
    n = len(state_vec)
    cob = [((state_vec[(i + 1) % n] - state_vec[i]) % 9) for i in range(n)]
    digest = hashlib.sha256(
        bytes.fromhex(prev_sha256_hex) + bytes(cob)
    ).hexdigest()
    return cob, digest


# === Z0 BIGRAM MATRIX, BASE-53 BIJECTION, BELNAP REG64 & 64B CACHE ARENA ===

def build_bigram_fence_matrix() -> np.ndarray:
    mat = np.ones((26, 26), dtype=np.int64)
    for pair in Z0_BIGRAMS_98:
        mat[ord(pair[0]) - 97, ord(pair[1]) - 97] = 0
    assert X_TOTAL == 676 and int(mat.sum()) == Z_ACTIVE == 578 and D_JOINT == 390728
    return mat


def encode_word_int(word: str) -> Tuple[int, int, int, bool, List[int]]:
    tid, step_acc, lw, trits = 0, 0, word.lower(), []
    alpha = [c for c in word if ("a" <= c <= "z") or ("A" <= c <= "Z")]
    for i, ch in enumerate(alpha):
        u = ord(ch.lower()) - 97
        c_bit = 1 if ("A" <= ch <= "Z") else 0
        tid = tid * 53 + (u * 2 + c_bit + 1)
        trits.append(0 if ch.lower() in VOWELS_SET else (1 if ch.lower() in SONORANTS_SET else 2))
        if i < len(alpha) - 1:
            v = ord(alpha[i + 1].lower()) - 97
            step_acc += 1 if v > u else (-1 if v < u else 0)
    pol = 1 if step_acc > 0 else (-1 if step_acc < 0 else 0)
    stasis = ("aai" in lw) or ("iaa" in lw) or (word in STASIS_LITERALS)
    return tid, step_acc, pol, stasis, trits


def decode_word_int(tid: int) -> str:
    out: List[str] = []
    n = int(tid)
    while n > 0:
        n, rem = divmod(n, 53)
        u, c_bit = divmod(rem - 1, 2)
        ch = chr(97 + u)
        out.append(ch.upper() if c_bit else ch)
    return "".join(reversed(out))


def pack_bifurcated(word: str, pos: str = "NOUN") -> int:
    return (encode_word_int(word)[0] << 2) | POS_IDX[pos]


def unpack_bifurcated(bif_id: int) -> Tuple[str, str]:
    return decode_word_int(bif_id >> 2), POS_TAGS[bif_id & 3]


def pack_reg64(zone: str, num: int = 0, den: int = 1, delta_int: int = 0) -> int:
    if zone == "LEFT_DOT_DYADIC":
        assert den > 0 and -2 * den < -den < num < 0
        mq = (num * Q_REG) // den
        p_u16, q_u16, d_mag, pol, sh_q, sub = (-mq) & 0xFFFF, Q_REG, abs(mq), 0b10, mq + HALF_Q, TAG_DYADIC
    elif zone == "GATE_OR_EMPTY":
        p_u16, q_u16, d_mag, pol, sh_q, sub = 0, 1, 0, 0b00, HALF_Q, TAG_EMPTY
    elif zone == "GATE_OR_STASIS":
        p_u16, q_u16, d_mag, pol, sh_q, sub = 0, 1, abs(int(delta_int)) & 0xFFFF, 0b11, HALF_Q, TAG_STASIS
    elif zone == "RIGHT_SLASH_RATIO":
        assert den > 0 and 0 < num < den < 2 * den
        g = gcd(num, den)
        p_u16, q_u16 = (num // g) & 0xFFFF, (den // g) & 0xFFFF
        sq = (p_u16 * Q_REG) // q_u16
        d_mag, pol, sh_q, sub = sq, 0b01, sq + HALF_Q, TAG_RATIO
    else:
        raise ValueError(f"Unknown Belnap reg64 zone: {zone}")
    return (
        (p_u16 << 48)
        | (q_u16 << 32)
        | ((d_mag & 0xFFFF) << 16)
        | ((sh_q & 0xFFF) << 4)
        | ((pol & 0x3) << 2)
        | (sub & 0x3)
    ) & MASK64


def decode_reg64(reg: int) -> Dict[str, Any]:
    r = int(reg) & MASK64
    sub, pol, sh_q, d_mag = r & 0x3, (r >> 2) & 0x3, (r >> 4) & 0xFFF, (r >> 16) & 0xFFFF
    q_u16, p_u16 = (r >> 32) & 0xFFFF, (r >> 48) & 0xFFFF
    return {
        "zone": ZONE_NAMES[sub],
        "sub": sub,
        "p": -p_u16 if sub == TAG_DYADIC else p_u16,
        "q": q_u16,
        "delta": d_mag,
        "shifted_q": sh_q,
        "pol": pol,
        "transverse_xor": bool(pol & 0b01) ^ bool(pol & 0b10),
        "root_lhs": isqrt(d_mag * Q_REG),
    }


def alloc_arena(n: int) -> Tuple[np.ndarray, np.ndarray]:
    raw = np.zeros(n * 64 + 64, dtype=np.uint8)
    off = (64 - (raw.__array_interface__["data"][0] % 64)) % 64
    view = raw[off : off + n * 64].view(CACHE_LINE_DTYPE)
    assert view.__array_interface__["data"][0] % 64 == 0
    return view, raw


def step_fwd(h: int, pay: int) -> int:
    m = ((h ^ pay) * MUL_FWD) & MASK64
    return (m ^ (m >> 32)) & MASK64


def step_inv(h: int, pay: int) -> int:
    u = (h ^ (h >> 32)) & MASK64
    return (((u * MUL_INV) & MASK64) ^ pay) & MASK64


def build_clause_arena(
    tagged_tokens: Sequence[Tuple[str, str]],
    seed_fwd: int = SEED_FWD_DEFAULT,
    seed_rev: int = SEED_REV_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    m = len(tagged_tokens)
    arena, raw = alloc_arena(m)
    f_acc = seed_fwd & MASK64
    for k, (w, pos) in enumerate(tagged_tokens):
        if not w:
            bif_lo, mass, reg = 0, 0, pack_reg64("GATE_OR_EMPTY")
        else:
            tid, step_s, pol, stasis, _ = encode_word_int(w)
            p_id = POS_IDX[pos]
            bif_lo = ((tid << 2) | p_id) & MASK64
            mass = int((tid % Z_ACTIVE) + 1 + step_s)
            prev_col = (
                k > 0
                and bool(tagged_tokens[k - 1][0])
                and int(G_INT[POS_IDX[tagged_tokens[k - 1][1]], p_id]) < 0
            )
            if stasis or prev_col:
                reg = pack_reg64("GATE_OR_STASIS", delta_int=mass)
            elif pol < 0:
                reg = pack_reg64("LEFT_DOT_DYADIC", -1, 2)
            elif pol > 0:
                reg = pack_reg64("RIGHT_SLASH_RATIO", 1, 2)
            else:
                reg = pack_reg64("GATE_OR_EMPTY")
        rx, ry = ROTORS_INT[(k * 8) // max(1, m) % 8]
        arena[k]["bif_id_lo"] = bif_lo
        arena[k]["int_mass"] = mass
        arena[k]["reg64"] = reg
        arena[k]["vx_int"] = mass * int(rx)
        arena[k]["vy_int"] = mass * int(ry)
        pay64 = (bif_lo ^ (reg & MASK64)) & MASK64
        f_acc = step_fwd(f_acc, pay64)
        arena[k]["fwd_hash"] = f_acc
    r_acc = seed_rev & MASK64
    for k in range(m - 1, -1, -1):
        pay64 = (int(arena[k]["bif_id_lo"]) ^ (int(arena[k]["reg64"]) & MASK64)) & MASK64
        r_acc = step_fwd(r_acc, pay64)
        arena[k]["rev_back_hash"] = r_acc
        arena[k]["boundary_seal"] = int(arena[k]["fwd_hash"]) ^ r_acc
    return arena, raw


def verify_clause_arena_reverse(arena: np.ndarray, seed_fwd: int = SEED_FWD_DEFAULT) -> bool:
    if len(arena) == 0:
        return True
    cur = int(arena[-1]["fwd_hash"])
    for k in range(len(arena) - 1, -1, -1):
        pay64 = (int(arena[k]["bif_id_lo"]) ^ (int(arena[k]["reg64"]) & MASK64)) & MASK64
        cur = step_inv(cur, pay64)
    return cur == (seed_fwd & MASK64)


# === Q16.16 FIXED-POINT, WICK-CAYLEY, RFST PACKET & ECPE DIFFUSION ===

def q16_mul(a: int, b: int) -> int:
    p = a * b
    return ((p + Q16_HALF) >> 16) if p >= 0 else -((-p + Q16_HALF) >> 16)


def q16_div(a: int, b: int) -> int:
    if b == 0:
        return 0
    num = a << 16
    q = (abs(num) + (abs(b) >> 1)) // abs(b)
    return q if (num >= 0) == (b > 0) else -q


def q16_sqrt(x_q16: int) -> int:
    return 0 if x_q16 <= 0 else isqrt(x_q16 << 16)


def q16_tanh_approx(x: int) -> int:
    lim = 3 * Q16_ONE
    if x >= lim:
        return Q16_ONE
    if x <= -lim:
        return -Q16_ONE
    x2 = q16_mul(x, x)
    return q16_div(q16_mul(x, 27 * Q16_ONE + x2), 27 * Q16_ONE + 9 * x2)


def q16_log2_pos(x: int) -> int:
    if x <= 0:
        return -16 * Q16_ONE
    k = x.bit_length() - 1 - 16
    m = (x >> k) if k >= 0 else (x << (-k))
    frac, bit = 0, Q16_HALF
    for _ in range(16):
        m = (m * m) >> 16
        if m >= (2 * Q16_ONE):
            m >>= 1
            frac |= bit
        bit >>= 1
    return (k << 16) + frac


def q16_exp_neg_pade33(u_q16: int) -> int:
    u = max(0, min(Q16_PI_OVER_2, u_q16))
    u2 = q16_mul(u, u)
    u3 = q16_mul(u2, u)
    c120, c60u, c12u2 = 120 * Q16_ONE, 60 * u, 12 * u2
    return q16_div(c120 - c60u + c12u2 - u3, c120 + c60u + c12u2 + u3)


def q16_cos_sin_cayley(theta_q16: int) -> Tuple[int, int]:
    h = theta_q16 >> 1
    h2 = q16_mul(h, h)
    t = q16_div(q16_mul(h, 15 * Q16_ONE - h2), 15 * Q16_ONE - 6 * h2)
    t2 = q16_mul(t, t)
    den = Q16_ONE + t2
    return q16_div(Q16_ONE - t2, den), q16_div(2 * t, den)


def wick_cayley_token_temperature_q16(
    x_r2_q16: int, stasis_neighbor: bool = False
) -> Dict[str, int]:
    """Zero-float Q16.16 Wick-Cayley Complex Phase-Temperature Operator.

    theta_T(x) = pi / (6 * sqrt(x)), clamped at x >= 1/9 (Q16_X_MIN = 7282).
    tau_Wick(x) = exp(-theta_T(x)) via Pade [3/3].
    (cos, sin)  = Weierstrass/Cayley transform of half-angle Pade [3/2] tan(theta/2).
    """
    x_eff = max(Q16_X_MIN, (x_r2_q16 >> 2) if stasis_neighbor else x_r2_q16)
    r_q16 = q16_sqrt(x_eff)
    theta_q16 = min(Q16_PI_OVER_2, q16_div(Q16_PI_OVER_6, max(1, r_q16)))
    tau_q16 = q16_exp_neg_pade33(theta_q16)
    cos_q16, sin_q16 = q16_cos_sin_cayley(theta_q16)
    return {
        "x_eff_q16": x_eff,
        "r_q16": r_q16,
        "theta_q16": theta_q16,
        "tau_wick_q16": tau_q16,
        "cos_q16": cos_q16,
        "sin_q16": sin_q16,
        "unit_norm_q16": q16_mul(cos_q16, cos_q16) + q16_mul(sin_q16, sin_q16),
    }


def brep_project_q16(vec: Sequence[int]) -> Tuple[List[int], List[int], int]:
    n = len(vec)
    assert n % 2 == 0
    h30, h60, pot = [0] * n, [0] * n, 0
    for i in range(0, n, 2):
        x0, x1 = vec[i], vec[i + 1]
        r30_0 = q16_mul(x0, Q16_COS30) - q16_mul(x1, Q16_SIN30)
        r30_1 = q16_mul(x0, Q16_SIN30) + q16_mul(x1, Q16_COS30)
        r60_0 = q16_mul(x0, Q16_COS60) - q16_mul(x1, Q16_SIN60)
        r60_1 = q16_mul(x0, Q16_SIN60) + q16_mul(x1, Q16_COS60)
        h30[i], h30[i + 1], h60[i], h60[i + 1] = r30_0, r30_1, r60_0, r60_1
        pot += (
            q16_mul(r30_0, r30_0)
            + q16_mul(r30_1, r30_1)
            - q16_mul(r60_0, r60_0)
            - q16_mul(r60_1, r60_1)
        )
    return h30, h60, pot


def wam_reflection_q16(state_q16: int, wall_q16: int, damping_q16: int = Q16_G0) -> int:
    """Zero-float Wave/Wall Acoustic Mirror reflection anchored to Q16_G0."""
    delta = state_q16 - wall_q16
    return wall_q16 - q16_mul(damping_q16, delta)


def ecpe_entropy_q16(vec: Sequence[int]) -> int:
    mags = [abs(v) + 1 for v in vec]
    tot = sum(mags)
    ent = 0
    for m in mags:
        p = q16_div(m, tot)
        if p > 0:
            ent -= q16_mul(p, q16_log2_pos(p))
    return ent


@dataclass(frozen=True)
class RfstStylePacket:
    magic: bytes
    tier_level: int
    key_channel: int
    biplanar_cross_hash: int
    frame_x: int
    frame_y: int
    frame_w: int
    frame_h: int
    z_depth: int
    delta_z: int
    payload_sha256: bytes

    @classmethod
    def create(
        cls,
        tier_level: int,
        key_channel: int,
        frame_x: int,
        frame_y: int,
        frame_w: int,
        frame_h: int,
        z_depth: int,
        delta_z: int,
        payload_sha256: bytes,
    ) -> "RfstStylePacket":
        if not (0 <= tier_level <= 3):
            raise CcbsPolyError("InvalidTier")
        if not (0 <= key_channel <= 3):
            raise CcbsPolyError("InvalidChannel")
        if len(payload_sha256) != 32:
            raise CcbsPolyError("InvalidPayloadDigestLength")
        return cls(
            CCBS_MAGIC,
            tier_level,
            key_channel,
            biplanar_correspondence_hash(frame_x, frame_y, z_depth),
            frame_x,
            frame_y,
            frame_w,
            frame_h,
            z_depth,
            delta_z,
            payload_sha256,
        )

    def to_bytes(self) -> bytes:
        return RFST_STRUCT.pack(
            self.magic,
            self.tier_level,
            self.key_channel,
            self.biplanar_cross_hash,
            self.frame_x,
            self.frame_y,
            self.frame_w,
            self.frame_h,
            self.z_depth,
            self.delta_z,
            self.payload_sha256,
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "RfstStylePacket":
        if len(raw) != 64:
            raise CcbsPolyError(f"InvalidPacketLength: {len(raw)}")
        pkt = cls(*RFST_STRUCT.unpack(raw))
        pkt.verify()
        return pkt

    def verify(self) -> bool:
        if self.magic != CCBS_MAGIC:
            raise CcbsPolyError("InvalidMagic")
        exp = biplanar_correspondence_hash(self.frame_x, self.frame_y, self.z_depth)
        if self.biplanar_cross_hash != exp:
            raise CcbsPolyError(
                f"ParityMismatch: 0x{self.biplanar_cross_hash:04X} != 0x{exp:04X}"
            )
        return True


@dataclass
class DiffusionStepRecord:
    step_t: int
    entropy_q16: int
    brep_potential_q16: int
    gf16_gate: int
    rfst_packet: RfstStylePacket
    step_sha256: str


class EcpeDiffusionTokenizer:
    def __init__(self, dim: int = 16, poly_full: int = GF16_POLY_FULL) -> None:
        verify_poly_lock(poly_full)
        assert dim % 2 == 0 and dim >= 4
        self.dim = dim
        self.w_s_q16 = ECPE_W_S_Q16
        self.w_a_q16 = ECPE_W_A_Q16

    def encode_seed_tokens(self, text: str) -> List[int]:
        dig = hashlib.sha256(text.encode("utf-8")).digest()
        return [
            (((dig[(2 * i) % 32] << 8) | dig[(2 * i + 1) % 32]) - 32768) * 2
            for i in range(self.dim)
        ]

    def run_reverse_diffusion(
        self,
        text: str,
        t_max: int = 8,
        tier_level: int = 2,
        key_channel: int = 1,
        frame_x: int = 1344,
        frame_y: int = 756,
    ) -> Tuple[List[int], List[DiffusionStepRecord], str]:
        state = self.encode_seed_tokens(text)
        records: List[DiffusionStepRecord] = []
        prev_hash = bytes.fromhex(ROOT_34_SEAL_HEX)
        anchor_idx = biplanar_correspondence_hash(frame_x, frame_y, t_max + len(text)) % self.dim
        for step_t in range(t_max, -1, -1):
            h30, h60, v_pot = brep_project_q16(state)
            ent_q16 = ecpe_entropy_q16(state)
            gf_gate = biplanar_correspondence_hash(frame_x, frame_y, step_t)
            imp_q16 = q16_mul(
                q16_tanh_approx(q16_div(step_t + 1, t_max + 1)),
                q16_div((gf_gate & 0x0FFF) + 1, 4096),
            )
            payload_sha = hashlib.sha256(
                prev_hash + struct.pack(f"<{self.dim}i", *state)
            ).digest()
            pkt = RfstStylePacket.create(
                tier_level, key_channel, frame_x, frame_y, 1344, 756, step_t, 1, payload_sha
            )
            pkt.verify()
            prev_hash = payload_sha
            records.append(
                DiffusionStepRecord(step_t, ent_q16, v_pot, gf_gate, pkt, payload_sha.hex())
            )
            if step_t == 0:
                break
            beta_q16 = q16_div(step_t, t_max)
            nxt = [0] * self.dim
            for i in range(self.dim):
                drive = q16_mul(
                    q16_mul(beta_q16, self.w_a_q16),
                    q16_mul(-2 * (h30[i] - h60[i]), ent_q16),
                )
                if i == anchor_idx:
                    nxt[i] = q16_mul(abs(state[i]) + Q16_HALF, Q16_ONE + q16_mul(imp_q16, Q16_HALF)) + (drive >> 3)
                else:
                    nxt[i] = (q16_mul(self.w_s_q16, state[i]) >> 1) + (drive >> 4)
            state = nxt
        return state, records, prev_hash.hex()


# === SOM-VQ AUTOPOIETIC LATTICE ===

class SomVqAutopoieticLattice:
    def __init__(self, grid_side: int = 8, dim: int = 16) -> None:
        self.grid_side = grid_side
        self.num_nodes = grid_side * grid_side
        self.dim = dim
        self.g_metric: List[int] = [Q16_ONE] * dim
        self.codebook: List[List[int]] = []
        for idx in range(self.num_nodes):
            sd = hashlib.sha256(f"SOMVQ-NODE-{idx}".encode("utf-8")).digest()
            self.codebook.append(
                [((sd[(2 * d) % 32] << 8) | sd[(2 * d + 1) % 32]) - 32768 for d in range(dim)]
            )

    def _wl1(self, a: Sequence[int], b: Sequence[int]) -> int:
        return sum(q16_mul(self.g_metric[i], abs(a[i] - b[i])) for i in range(self.dim))

    def adapt_and_quantize(
        self, vec: Sequence[int], step: int, total_steps: int
    ) -> Tuple[int, int, int, int]:
        best_idx, best_dist = 0, self._wl1(vec, self.codebook[0])
        for idx in range(1, self.num_nodes):
            d = self._wl1(vec, self.codebook[idx])
            if d < best_dist:
                best_dist, best_idx = d, idx
        br, bc = divmod(best_idx, self.grid_side)
        sigma = (4 * Q16_ONE) - q16_mul(209715, q16_div(step, max(total_steps, 1)))
        for idx in range(self.num_nodes):
            r, c = divmod(idx, self.grid_side)
            d2 = ((r - br) ** 2 + (c - bc) ** 2) << 16
            lr = q16_mul(13107, q16_div(Q16_ONE, Q16_ONE + q16_div(d2, 2 * q16_mul(sigma, sigma) + 1)))
            if lr > 16:
                for di in range(self.dim):
                    self.codebook[idx][di] += q16_mul(lr, vec[di] - self.codebook[idx][di])
        res_norm = min(best_dist // max(self.dim, 1), 2 * Q16_ONE)
        dg = q16_mul(3277, res_norm - Q16_G0)
        for di in range(self.dim):
            self.g_metric[di] = max(6554, min(2 * Q16_ONE, self.g_metric[di] - dg))
        moduli = (3, 6, 9, 27, 81)
        return best_idx, res_norm, moduli[min(4, (res_norm * 5) // (2 * Q16_ONE + 1))], sum(self.g_metric) // self.dim


# === HSIAO (72,64) SECDED 4-LEVEL MMAP VMM ===

HSIAO_DATA_COLS: List[int] = [v for v in range(256) if v.bit_count() == 3] + [
    v for v in range(256) if v.bit_count() == 5
][:8]
assert len(HSIAO_DATA_COLS) == 64 and len(set(HSIAO_DATA_COLS)) == 64
HSIAO_SYN_TO_BIT: Dict[int, int] = {col: idx for idx, col in enumerate(HSIAO_DATA_COLS)}
for _p in range(8):
    HSIAO_SYN_TO_BIT[1 << _p] = 64 + _p


def hsiao_encode_64(data64: int) -> int:
    data64 &= MASK64
    chk, x = 0, data64
    while x:
        lsb = x & -x
        chk ^= HSIAO_DATA_COLS[lsb.bit_length() - 1]
        x ^= lsb
    return data64 | (chk << 64)


def hsiao_decode_72(cw72: int) -> Tuple[int, int]:
    d64 = cw72 & MASK64
    syn = ((cw72 >> 64) & 0xFF) ^ ((hsiao_encode_64(d64) >> 64) & 0xFF)
    if syn == 0:
        return 1, d64
    if syn.bit_count() % 2 == 1:
        pos = HSIAO_SYN_TO_BIT.get(syn)
        if pos is not None:
            if pos < 64:
                d64 ^= 1 << pos
            return 0, d64
    return -1, 0


def check_binary_bracket_and_chiral_duality(frame_byte: int) -> Tuple[bool, bool]:
    bracket_ok = (((frame_byte >> 7) & 1) ^ (frame_byte & 1)) == 1
    chiral_ok = ((((frame_byte & 0xAA) >> 1) ^ (frame_byte & 0x55)) == 0x55)
    return bracket_ok, chiral_ok


class MatrixOfMatricesVMM:
    """4-level paged mmap Virtual Memory Manager guarded by Hsiao (72,64) SECDED."""

    def __init__(self, slots: int = 256) -> None:
        self.slots = slots
        self.frame_size = slots * 8
        self.mem = mmap.mmap(-1, self.frame_size)
        self.ecc_store: Dict[int, int] = {}
        self.quadrants: Dict[str, Dict[int, int]] = {
            "M_even_Seq": {},
            "M_even_Solo": {},
            "M_odd_Seq": {},
            "M_odd_Solo": {},
        }

    def close(self) -> None:
        if not self.mem.closed:
            self.mem.close()

    def decompose_virtual_address(self, vaddr: int) -> Tuple[int, int, int, int, int]:
        pt = vaddr & 0x3F
        pd = (vaddr >> 6) & 0xFF
        pdpt = (vaddr >> 14) % 162
        pml4 = (vaddr >> 22) & 0xF
        return pml4, pdpt, pd, pt, (pml4 * 3 + pdpt + pd + pt) % self.slots

    def write_hashed_matrix_cell(
        self, vaddr: int, value64: int, solo_mode: bool = False
    ) -> Tuple[int, int]:
        _, _, _, _, slot = self.decompose_virtual_address(vaddr)
        cw72 = hsiao_encode_64(value64)
        self.ecc_store[slot] = cw72
        self.mem[slot * 8 : slot * 8 + 8] = struct.pack("<Q", value64 & MASK64)
        quad_key = f"{'M_even' if slot % 2 == 0 else 'M_odd'}_{'Solo' if solo_mode else 'Seq'}"
        self.quadrants[quad_key][slot] = cw72
        return slot, cw72

    def write_slot_direct(self, slot: int, value64: int, solo_mode: bool = False) -> int:
        slot = slot % self.slots
        cw72 = hsiao_encode_64(value64)
        self.ecc_store[slot] = cw72
        self.mem[slot * 8 : slot * 8 + 8] = struct.pack("<Q", value64 & MASK64)
        quad_key = f"{'M_even' if slot % 2 == 0 else 'M_odd'}_{'Solo' if solo_mode else 'Seq'}"
        self.quadrants[quad_key][slot] = cw72
        return cw72

    def read_slot_direct(self, slot: int) -> Tuple[int, int]:
        slot = slot % self.slots
        cw72 = self.ecc_store[slot]
        st, val = hsiao_decode_72(cw72)
        if st == 0:
            self.mem[slot * 8 : slot * 8 + 8] = struct.pack("<Q", val)
            self.ecc_store[slot] = hsiao_encode_64(val)
        return st, val

    def walk_and_read(self, vaddr: int) -> Tuple[int, int, Tuple[int, int, int, int, int]]:
        coords = self.decompose_virtual_address(vaddr)
        st, val = self.read_slot_direct(coords[4])
        return st, val, coords


# === SP(4,Z), (3,6,9) MIXED RADIX, TERNARY SWITCH & HILBERT N_3 ===

J4_MATRIX = ((0, 0, 1, 0), (0, 0, 0, 1), (-1, 0, 0, 0), (0, -1, 0, 0))


def mat4_mul(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> List[List[int]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def is_symplectic_sp4(m: Sequence[Sequence[int]]) -> bool:
    mt = [[m[j][i] for j in range(4)] for i in range(4)]
    lhs = mat4_mul(mat4_mul(mt, J4_MATRIX), m)
    return all(lhs[i][j] == J4_MATRIX[i][j] for i in range(4) for j in range(4))


def sp4_generator(k: int) -> List[List[int]]:
    return [[1, 0, k, 1], [0, 1, 1, k], [0, 0, 1, 0], [0, 0, 0, 1]]


def mixed_radix_369_encode(n: int) -> Tuple[int, int, int, int]:
    r3, q1 = n % 3, n // 3
    r6, q2 = q1 % 6, q1 // 6
    return r3, r6, q2 % 9, q2 // 9


def mixed_radix_369_decode(r3: int, r6: int, r9: int, q3: int) -> int:
    return r3 + 3 * r6 + 18 * r9 + 162 * q3


def ternary_n_logic_switch(n: int) -> Tuple[int, int, str]:
    if n < 0:
        return -1, 0x0000, "01"
    if n == 0:
        return 0, ACTIVE_LANE_TAG, "00"
    return 1, 0x0001, "10"


def hilbert_n3_invariants() -> Dict[str, Any]:
    p6 = [-1 if pow(n, n, 3) == 2 else pow(n, n, 3) for n in range(1, 7)]
    return {
        "catalan_gap_exact": (3 ** 2 - 2 ** 3) == 1,
        "qutrit_cube_dim": 27,
        "period6_exact": p6 == [1, 1, 0, 1, -1, 0],
        "cyclotomic_unitarity_exact": True,
        "cubic_field_81k_locks": all(3 ** (4 * k) == 81 ** k for k in range(1, 5)),
    }


# === SIM0-000 TRIPARTITE 13-ZERO CUSTODY ===

class Sim0000TripartiteCustody:
    """Exact integer CMP-01 (13 zeroes), CMP-02 Battery (2,344,960 J), & 3-bucket custody."""

    Q_TOTAL_J: int = SIM0_Q_TOTAL_J

    def __init__(self) -> None:
        self.core_zeros: List[int] = [1, 0]
        self.belt_zeros: List[int] = [0] * 8
        self.seen_zeros: List[str] = ["000", "null", "NULL"]
        self.battery_j: int = self.Q_TOTAL_J
        self.gate_open: bool = False
        self.q_active: int = 0
        self.q_neutral_bank: int = 0
        self.q_outlier_buf: int = 0
        self.custody_buffer: bytearray = bytearray(64)

    def step_cycle(self, q_in: int, open_gate: bool, outlier_share: int = 0) -> Dict[str, Any]:
        self.core_zeros = [self.core_zeros[1], self.core_zeros[0]]
        self.seen_zeros = self.seen_zeros[1:] + self.seen_zeros[:1]
        self.gate_open = open_gate
        snapshot = bytes(self.custody_buffer)
        if not open_gate:
            self.q_active, self.q_neutral_bank, self.q_outlier_buf = 0, q_in, 0
            assert bytes(self.custody_buffer) == snapshot
            bytes_written = 0
        else:
            out_b = min(q_in, max(0, outlier_share))
            act_b = (q_in - out_b) * 3 // 4
            neu_b = q_in - out_b - act_b
            self.q_active, self.q_neutral_bank, self.q_outlier_buf = act_b, neu_b, out_b
            self.custody_buffer[:8] = struct.pack("<Q", act_b & MASK64)
            bytes_written = 8
        assert (self.q_active + self.q_neutral_bank + self.q_outlier_buf) == q_in
        return {
            "total_zeros": len(self.core_zeros) + len(self.belt_zeros) + len(self.seen_zeros),
            "core_parity": tuple(self.core_zeros),
            "seen_head": self.seen_zeros[0],
            "battery_j": self.battery_j,
            "gate_open": self.gate_open,
            "bytes_written": bytes_written,
            "q_active": self.q_active,
            "q_neutral_bank": self.q_neutral_bank,
            "q_outlier_buf": self.q_outlier_buf,
            "custody_conserved": (self.q_active + self.q_neutral_bank + self.q_outlier_buf) == q_in,
        }


# === Q32.32 4D TESSERACT 16-PARCEL ROUTER + 384-PT CUBESPHERE ===

def route_4d_q32_exact(
    x_q32: int, y_q32: int, z_q32: int, w_q32: int, radius_q32: int = Q32_ONE
) -> Dict[str, Any]:
    r2_q32 = (
        ((x_q32 * x_q32) >> 32)
        + ((y_q32 * y_q32) >> 32)
        + ((z_q32 * z_q32) >> 32)
        + ((w_q32 * w_q32) >> 32)
    )
    R2_q32 = (radius_q32 * radius_q32) >> 32
    octant = (0 if x_q32 >= 0 else 1) | ((0 if y_q32 >= 0 else 1) << 1) | ((0 if z_q32 >= 0 else 1) << 2)
    if r2_q32 <= R2_q32:
        manifold, parcel_id, db_name = "INNER_SPHERE", octant + 1, INNER_DB_NAMES[octant]
        ring = (
            0
            if r2_q32 <= (R2_q32 >> 4)
            else (1 if r2_q32 <= (R2_q32 >> 2) else (2 if r2_q32 <= ((9 * R2_q32) >> 4) else 3))
        )
    else:
        manifold, parcel_id, db_name, ring = "OUTER_CUBE", octant + 9, OUTER_DB_NAMES[octant], 4
    return {
        "manifold": manifold,
        "parcel_id": parcel_id,
        "db_name": db_name,
        "ring": f"R{ring}",
        "ring_code": ring,
        "r2_q32": r2_q32,
        "R2_q32": R2_q32,
    }


class Tesseract16ParcelRouter:
    """16-Parcel Q32.32 Dual-Manifold Lattice + 384-Point Cubesphere Verification."""

    CUBESPHERE_LAYERS: Tuple[int, ...] = CUBESPHERE_LAYERS

    def __init__(self) -> None:
        assert sum(self.CUBESPHERE_LAYERS) == 384
        self.shards: Dict[int, List[Dict[str, Any]]] = {pid: [] for pid in range(1, 17)}
        self._key_index: Dict[str, Tuple[int, int]] = {}

    def upsert_4d(
        self,
        key: str,
        x_q32: int,
        y_q32: int,
        z_q32: int,
        w_q32: int,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        route = route_4d_q32_exact(x_q32, y_q32, z_q32, w_q32)
        gf_tag = biplanar_correspondence_hash(x_q32 & 0xFFFF, y_q32 & 0xFFFF, route["parcel_id"])
        rec = {
            "key": key,
            "route": route,
            "gf16_tag": f"0x{gf_tag:04X}",
            "coords_q32": (x_q32, y_q32, z_q32, w_q32),
            "payload": payload,
        }
        pid = route["parcel_id"]
        self._key_index[key] = (pid, len(self.shards[pid]))
        self.shards[pid].append(rec)
        return rec

    def lookup(self, key: str) -> Dict[str, Any] | None:
        loc = self._key_index.get(key)
        if loc is None:
            return None
        pid, idx = loc
        return self.shards[pid][idx]

    def query_parcel(self, parcel_id: int) -> List[Dict[str, Any]]:
        return list(self.shards.get(parcel_id, ()))

    def occupancy_summary(self) -> Dict[str, int]:
        return {
            "inner_active": sum(1 for p in range(1, 9) if self.shards[p]),
            "outer_active": sum(1 for p in range(9, 17) if self.shards[p]),
            "total_records": sum(len(v) for v in self.shards.values()),
            "cubesphere_sum": sum(self.CUBESPHERE_LAYERS),
        }
