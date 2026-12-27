/*
 * BDPMI v4.0.0 — Bare-Metal Zero-FPU C11 M_closed Kernel
 * Strictly integer / fixed-point (Q16.16, Q32.32, GF(2^16) 0x1002D, Hsiao (72,64),
 * full 64-bit invertible SplitMix chain, 64-byte cache-aligned IntrinsicTokenWeight64).
 *
 * Compile (x86_64):
 *   gcc -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared \
 *       -mgeneral-regs-only -mno-sse -mno-sse2 -mno-mmx -mno-avx \
 *       native/bdpmi_mclosed.c -o native/libbdpmi_mclosed.so
 */

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
typedef __int128 bdpmi_i128;
typedef unsigned __int128 bdpmi_u128;
#else
#error "BDPMI zero-FPU C11 kernel requires __int128 support (GCC/Clang)."
#endif

#define BDPMI_GF16_POLY_FULL        0x0001002DU
#define BDPMI_GF16_POLY_MASK        0x002DU
#define BDPMI_GF16_POLY_LEGACY_BAD  0x11021U

#define BDPMI_MUL_FWD               0x9E3779B97F4A7C15ULL
#define BDPMI_MUL_INV               0xF1DE83E19937733DULL

#define BDPMI_Q16_ONE               65536
#define BDPMI_Q16_HALF              32768
#define BDPMI_Q16_G0                55188
#define BDPMI_Q16_PI_OVER_6         34315
#define BDPMI_Q16_PI_OVER_2         102944
#define BDPMI_Q16_X_MIN             7282   /* (65536 + 4) / 9 ~= 1/9 */

#define BDPMI_Q32_ONE               (1LL << 32)

/* Exact 64-byte cache-line aligned IntrinsicTokenWeight64 struct */
typedef struct {
    _Alignas(64) uint64_t base53_id;
    uint64_t reg64;
    uint64_t fwd_hash64;
    int32_t  radial_r2_q16;
    int32_t  tau_wick_q16;
    int32_t  wick_cos_q16;
    int32_t  wick_sin_q16;
    int32_t  base10_metric_bps;
    int32_t  theta_q16;
    int16_t  base3_spin_trit;
    uint16_t gf16_seal;
    uint8_t  base2_zone;
    uint8_t  base2_parity;
    uint8_t  base3_mod9_class;
    uint8_t  parcel_id_4d;
    uint8_t  som_row;
    uint8_t  som_col;
    uint8_t  role_code;
    uint8_t  reserved[5];
} IntrinsicTokenWeight64;

_Static_assert(sizeof(IntrinsicTokenWeight64) == 64,
               "IntrinsicTokenWeight64 MUST be exactly 64 bytes");
_Static_assert(_Alignof(IntrinsicTokenWeight64) == 64,
               "IntrinsicTokenWeight64 MUST be 64-byte aligned");

/* Exact Hsiao (72,64) SECDED parity columns (56 weight-3 + 8 weight-5) */
static const uint8_t BDPMI_HSIAO_DATA_COLS[64] = {
    0x07, 0x0B, 0x0D, 0x0E, 0x13, 0x15, 0x16, 0x19,
    0x1A, 0x1C, 0x23, 0x25, 0x26, 0x29, 0x2A, 0x2C,
    0x31, 0x32, 0x34, 0x38, 0x43, 0x45, 0x46, 0x49,
    0x4A, 0x4C, 0x51, 0x52, 0x54, 0x58, 0x61, 0x62,
    0x64, 0x68, 0x70, 0x83, 0x85, 0x86, 0x89, 0x8A,
    0x8C, 0x91, 0x92, 0x94, 0x98, 0xA1, 0xA2, 0xA4,
    0xA8, 0xB0, 0xC1, 0xC2, 0xC4, 0xC8, 0xD0, 0xE0,
    0x1F, 0x2F, 0x37, 0x3B, 0x3D, 0x3E, 0x4F, 0x57
};

int32_t bdpmi_verify_poly_lock(uint32_t poly_full) {
    if (poly_full != BDPMI_GF16_POLY_FULL) {
        return -1;
    }
    return (int32_t)BDPMI_GF16_POLY_MASK;
}

uint16_t bdpmi_gf16_mul(uint16_t a, uint16_t b) {
    uint16_t acc = 0;
    for (int i = 0; i < 16; ++i) {
        if (b & 1U) {
            acc ^= a;
        }
        uint16_t carry = (uint16_t)(a & 0x8000U);
        a = (uint16_t)(a << 1);
        if (carry) {
            a ^= (uint16_t)BDPMI_GF16_POLY_MASK;
        }
        b >>= 1;
    }
    return acc;
}

uint16_t bdpmi_gf16_pow(uint16_t base, uint32_t exp) {
    uint16_t res = 1;
    while (exp > 0U) {
        if (exp & 1U) {
            res = bdpmi_gf16_mul(res, base);
        }
        base = bdpmi_gf16_mul(base, base);
        exp >>= 1;
    }
    return res;
}

uint16_t bdpmi_gf16_inv(uint16_t a) {
    if (a == 0U) {
        return 0U; /* Fail-closed zero sentinel; callers must check non-zero */
    }
    return bdpmi_gf16_pow(a, 65534U);
}

int32_t bdpmi_gf16_verify_primitive_order(uint16_t gen) {
    if (gen == 0U) {
        return 0;
    }
    if (bdpmi_gf16_pow(gen, 65535U) != 1U) {
        return 0;
    }
    const uint32_t factors[4] = {3U, 5U, 17U, 257U};
    for (int i = 0; i < 4; ++i) {
        if (bdpmi_gf16_pow(gen, 65535U / factors[i]) == 1U) {
            return 0;
        }
    }
    return 65535;
}

static inline uint16_t rotl16(uint16_t v, unsigned int k) {
    return (uint16_t)((v << k) | (v >> (16U - k)));
}

static inline uint16_t rotr16(uint16_t v, unsigned int k) {
    return (uint16_t)((v >> k) | (v << (16U - k)));
}

uint16_t bdpmi_biplanar_hash(uint16_t x, uint16_t y, uint16_t z) {
    uint16_t z16 = (uint16_t)(z | 1U);
    uint16_t pxz = bdpmi_gf16_mul((uint16_t)(x ^ 0x5A3CU), z16);
    uint16_t pyz = bdpmi_gf16_mul((uint16_t)(y ^ 0xA5C3U), z16);
    return (uint16_t)(bdpmi_gf16_mul(pxz, (uint16_t)(pyz ^ 0x001FU)) ^
                      (rotl16(pxz, 5U) ^ rotr16(pyz, 3U)));
}

uint64_t bdpmi_step_fwd_u64(uint64_t h, uint64_t payload) {
    uint64_t m = (h ^ payload) * BDPMI_MUL_FWD;
    return m ^ (m >> 32);
}

uint64_t bdpmi_step_inv_u64(uint64_t h, uint64_t payload) {
    uint64_t u = h ^ (h >> 32);
    return (u * BDPMI_MUL_INV) ^ payload;
}

uint64_t bdpmi_chain_fwd_batch_u64(uint64_t seed, const uint64_t *payloads, size_t count) {
    uint64_t h = seed;
    for (size_t i = 0; i < count; ++i) {
        h = bdpmi_step_fwd_u64(h, payloads[i]);
    }
    return h;
}

void bdpmi_hsiao72_encode(uint64_t data64, uint8_t *parity8_out) {
    uint8_t chk = 0;
    uint64_t x = data64;
    while (x != 0ULL) {
        int idx = __builtin_ctzll(x);
        chk ^= BDPMI_HSIAO_DATA_COLS[idx];
        x &= (x - 1ULL);
    }
    *parity8_out = chk;
}

int32_t bdpmi_hsiao72_decode(uint64_t data64_in, uint8_t parity8_in, uint64_t *data64_out) {
    uint8_t expected = 0;
    bdpmi_hsiao72_encode(data64_in, &expected);
    uint8_t syn = (uint8_t)(parity8_in ^ expected);
    if (syn == 0U) {
        *data64_out = data64_in;
        return 1; /* clean */
    }
    if ((__builtin_popcount((unsigned int)syn) & 1) == 1) {
        for (int i = 0; i < 64; ++i) {
            if (BDPMI_HSIAO_DATA_COLS[i] == syn) {
                *data64_out = data64_in ^ (1ULL << i);
                return 0; /* single-bit data error auto-healed */
            }
        }
        for (int p = 0; p < 8; ++p) {
            if ((uint8_t)(1U << p) == syn) {
                *data64_out = data64_in;
                return 0; /* single-bit parity error auto-healed */
            }
        }
    }
    *data64_out = 0ULL;
    return -1; /* uncorrectable multi-bit error: fail closed */
}

int32_t bdpmi_q16_mul(int32_t a, int32_t b) {
    bdpmi_i128 p = (bdpmi_i128)a * (bdpmi_i128)b;
    if (p >= 0) {
        return (int32_t)((p + BDPMI_Q16_HALF) >> 16);
    }
    return (int32_t)(-((-p + BDPMI_Q16_HALF) >> 16));
}

int32_t bdpmi_q16_div(int32_t a, int32_t b) {
    if (b == 0) {
        return 0; /* fail-closed zero */
    }
    bdpmi_i128 num = ((bdpmi_i128)a) << 16;
    bdpmi_i128 abs_num = num >= 0 ? num : -num;
    bdpmi_i128 abs_b = b >= 0 ? (bdpmi_i128)b : -(bdpmi_i128)b;
    bdpmi_i128 q = (abs_num + (abs_b >> 1)) / abs_b;
    int neg = ((num >= 0) != (b > 0));
    return (int32_t)(neg ? -q : q);
}

int32_t bdpmi_q16_sqrt(int32_t x_q16) {
    if (x_q16 <= 0) {
        return 0;
    }
    bdpmi_u128 n = ((bdpmi_u128)(uint32_t)x_q16) << 16;
    bdpmi_u128 x = n;
    bdpmi_u128 y = (x + 1U) >> 1;
    while (y < x) {
        x = y;
        y = (x + n / x) >> 1;
    }
    return (int32_t)x;
}

static int32_t q16_exp_neg_pade33(int32_t u_q16) {
    int32_t u = u_q16;
    if (u < 0) u = 0;
    if (u > BDPMI_Q16_PI_OVER_2) u = BDPMI_Q16_PI_OVER_2;
    int32_t u2 = bdpmi_q16_mul(u, u);
    int32_t u3 = bdpmi_q16_mul(u2, u);
    int32_t c120 = 120 * BDPMI_Q16_ONE;
    int32_t c60u = 60 * u;
    int32_t c12u2 = 12 * u2;
    return bdpmi_q16_div(c120 - c60u + c12u2 - u3, c120 + c60u + c12u2 + u3);
}

static void q16_cos_sin_cayley(int32_t theta_q16, int32_t *cos_out, int32_t *sin_out) {
    int32_t h = theta_q16 >> 1;
    int32_t h2 = bdpmi_q16_mul(h, h);
    int32_t t = bdpmi_q16_div(bdpmi_q16_mul(h, 15 * BDPMI_Q16_ONE - h2),
                              15 * BDPMI_Q16_ONE - 6 * h2);
    int32_t t2 = bdpmi_q16_mul(t, t);
    int32_t den = BDPMI_Q16_ONE + t2;
    *cos_out = bdpmi_q16_div(BDPMI_Q16_ONE - t2, den);
    *sin_out = bdpmi_q16_div(2 * t, den);
}

/*
 * Computes Wick-Cayley Complex Phase-Temperature Operator in zero-FPU Q16.16.
 * out_vec7 = [x_eff_q16, r_q16, theta_q16, tau_wick_q16, cos_q16, sin_q16, unit_norm_q16]
 */
void bdpmi_wick_cayley_q16(int32_t x_r2_q16, int32_t stasis_neighbor, int32_t out_vec7[7]) {
    int32_t scaled = stasis_neighbor ? (x_r2_q16 >> 2) : x_r2_q16;
    int32_t x_eff = scaled > BDPMI_Q16_X_MIN ? scaled : BDPMI_Q16_X_MIN;
    int32_t r_q16 = bdpmi_q16_sqrt(x_eff);
    int32_t denom = r_q16 > 1 ? r_q16 : 1;
    int32_t theta = bdpmi_q16_div(BDPMI_Q16_PI_OVER_6, denom);
    if (theta > BDPMI_Q16_PI_OVER_2) {
        theta = BDPMI_Q16_PI_OVER_2;
    }
    int32_t tau = q16_exp_neg_pade33(theta);
    int32_t c = 0, s = 0;
    q16_cos_sin_cayley(theta, &c, &s);
    out_vec7[0] = x_eff;
    out_vec7[1] = r_q16;
    out_vec7[2] = theta;
    out_vec7[3] = tau;
    out_vec7[4] = c;
    out_vec7[5] = s;
    out_vec7[6] = bdpmi_q16_mul(c, c) + bdpmi_q16_mul(s, s);
}

/*
 * Exact Q32.32 4D Tesseract Dual-Manifold router (uses __int128 for zero overflow).
 * out_info5 = [manifold (0=INNER_SPHERE, 1=OUTER_CUBE), parcel_id (1..16), ring (0..4), r2_q32_lo64, R2_q32_lo64]
 */
void bdpmi_route_4d_q32(int64_t x, int64_t y, int64_t z, int64_t w, int64_t radius, int64_t out_info5[5]) {
    bdpmi_i128 r2 = (((bdpmi_i128)x * (bdpmi_i128)x) >> 32) +
                    (((bdpmi_i128)y * (bdpmi_i128)y) >> 32) +
                    (((bdpmi_i128)z * (bdpmi_i128)z) >> 32) +
                    (((bdpmi_i128)w * (bdpmi_i128)w) >> 32);
    bdpmi_i128 R2 = ((bdpmi_i128)radius * (bdpmi_i128)radius) >> 32;
    int64_t octant = (x >= 0 ? 0 : 1) | ((y >= 0 ? 0 : 1) << 1) | ((z >= 0 ? 0 : 1) << 2);
    if (r2 <= R2) {
        int64_t ring = 3;
        if (r2 <= (R2 >> 4)) ring = 0;
        else if (r2 <= (R2 >> 2)) ring = 1;
        else if (r2 <= ((9 * R2) >> 4)) ring = 2;
        out_info5[0] = 0;
        out_info5[1] = octant + 1;
        out_info5[2] = ring;
    } else {
        out_info5[0] = 1;
        out_info5[1] = octant + 9;
        out_info5[2] = 4;
    }
    out_info5[3] = (int64_t)r2;
    out_info5[4] = (int64_t)R2;
}

int32_t bdpmi_intrinsic_weight64_size(void) {
    return (int32_t)sizeof(IntrinsicTokenWeight64);
}

void bdpmi_intrinsic_weight64_pack(
    uint64_t base53_id,
    uint64_t reg64,
    int32_t radial_r2_q16,
    int32_t base10_metric_bps,
    int16_t base3_spin_trit,
    uint8_t base2_zone,
    uint8_t base2_parity,
    uint8_t base3_mod9_class,
    uint8_t parcel_id_4d,
    uint8_t som_row,
    uint8_t som_col,
    uint8_t role_code,
    uint64_t prev_hash64,
    IntrinsicTokenWeight64 *out_pkt
) {
    int32_t wc[7];
    int32_t is_stasis = (base2_zone == 3U) ? 1 : 0;
    bdpmi_wick_cayley_q16(radial_r2_q16, is_stasis, wc);
    uint64_t pay = base53_id ^ reg64;
    uint64_t fwd = bdpmi_step_fwd_u64(prev_hash64, pay);
    uint16_t seal = bdpmi_biplanar_hash((uint16_t)(base10_metric_bps & 0xFFFF),
                                        (uint16_t)(radial_r2_q16 & 0xFFFF),
                                        (uint16_t)(parcel_id_4d | 1U));
    out_pkt->base53_id = base53_id;
    out_pkt->reg64 = reg64;
    out_pkt->fwd_hash64 = fwd;
    out_pkt->radial_r2_q16 = wc[0];
    out_pkt->tau_wick_q16 = wc[3];
    out_pkt->wick_cos_q16 = wc[4];
    out_pkt->wick_sin_q16 = wc[5];
    out_pkt->base10_metric_bps = base10_metric_bps;
    out_pkt->theta_q16 = wc[2];
    out_pkt->base3_spin_trit = base3_spin_trit;
    out_pkt->gf16_seal = seal;
    out_pkt->base2_zone = base2_zone;
    out_pkt->base2_parity = base2_parity;
    out_pkt->base3_mod9_class = base3_mod9_class;
    out_pkt->parcel_id_4d = parcel_id_4d;
    out_pkt->som_row = som_row;
    out_pkt->som_col = som_col;
    out_pkt->role_code = role_code;
    for (int i = 0; i < 5; ++i) {
        out_pkt->reserved[i] = 0U;
    }
}
