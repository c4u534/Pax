#include "lattice_q24_multiblock.h"

typedef __int128 i128;
typedef unsigned __int128 u128;

/* =========================================================================
 * 1. Pure-Integer 128-Bit Primitives (Zero libgcc / Zero libc / Zero FPU)
 * ========================================================================= */

static inline u128 i128_abs_u(i128 x) {
    return (x < 0) ? ((u128)(-(x + 1)) + (u128)1) : (u128)x;
}

static u128 u128_divmod(u128 n, u128 d, u128 *rem_out) {
    if ((n >> 64) == 0 && (d >> 64) == 0) {
        uint64_t nu = (uint64_t)n, du = (uint64_t)d;
        if (rem_out) *rem_out = (u128)(nu % du);
        return (u128)(nu / du);
    }
    if (n < d) { if (rem_out) *rem_out = n; return 0; }
    u128 q = 0, r = 0;
    for (int i = 127; i >= 0; --i) {
        int carry = (int)(r >> 127);
        r = (r << 1) | ((n >> i) & (u128)1);
        if (carry || r >= d) { r -= d; q |= ((u128)1 << i); }
    }
    if (rem_out) *rem_out = r;
    return q;
}

static inline i128 i128_rne_shr(i128 x, unsigned k) {
    if (k == 0) return x;
    int neg = (x < 0);
    u128 ux = i128_abs_u(x);
    u128 q = ux >> k;
    u128 rem = ux & (((u128)1 << k) - (u128)1);
    u128 half = (u128)1 << (k - 1);
    if (rem > half || (rem == half && (q & (u128)1))) q += 1;
    return neg ? -(i128)q : (i128)q;
}

static int i128_div_q24(i128 num, i128 den, i128 *out) {
    if (den == 0) return 0;
    int neg = (num < 0) ^ (den < 0);
    u128 an = i128_abs_u(num), ad = i128_abs_u(den), rem = 0;
    u128 ip = u128_divmod(an, ad, &rem);
    if (ip >= ((u128)1 << 102)) return 0;
    u128 res = ip << LAT_Q24_SHIFT;
    for (int bit = LAT_Q24_SHIFT - 1; bit >= 0; --bit) {
        int carry = (int)(rem >> 127);
        rem <<= 1;
        if (carry || rem >= ad) { rem -= ad; res |= ((u128)1 << bit); }
    }
    int carry = (int)(rem >> 127);
    rem <<= 1;
    if (carry || rem >= ad) res += 1;
    *out = neg ? -(i128)res : (i128)res;
    return 1;
}

static inline int32_t clamp_i32(i128 x) {
    if (x > 2147483647LL) return 2147483647;
    if (x < -2147483647LL) return -2147483647;
    return (int32_t)x;
}

static void zero_bytes(void *p, uint32_t n) {
    volatile uint8_t *b = (volatile uint8_t *)p;
    for (uint32_t i = 0; i < n; ++i) b[i] = 0;
}

static int compute_cos2_from_sums(i128 dot, i128 na, i128 nb, int32_t *cos2_out, int32_t *sgn_out) {
    if (na <= 0 || nb <= 0) {
        *cos2_out = 0;
        if (sgn_out) *sgn_out = 0;
        return 1;
    }
    int32_t sgn = (dot > 0) ? 1 : ((dot < 0) ? -1 : 0);
    if (sgn_out) *sgn_out = sgn;
    u128 udot = i128_abs_u(dot), una = (u128)na, unb = (u128)nb;
    while ((udot >> 62) != 0 || (una >> 62) != 0 || (unb >> 62) != 0) {
        udot >>= 1; una >>= 1; unb >>= 1;
    }
    if (!una || !unb) { *cos2_out = 0; return 1; }
    i128 c2 = 0;
    if (!i128_div_q24((i128)(udot * udot), (i128)(una * unb), &c2)) return 0;
    if (c2 > LAT_Q24_ONE) c2 = LAT_Q24_ONE;
    *cos2_out = (sgn >= 0) ? (int32_t)c2 : 0;
    return 1;
}

/* =========================================================================
 * 2. Hadamard-16 Pre-Rotation & Variable-Dimension / Progressive 1/8 cos^2
 * ========================================================================= */

void lat_hadamard16_q24(const int32_t in_vec[LAT_MICRO_DIM], int32_t out_vec[LAT_MICRO_DIM]) {
    i128 buf[LAT_MICRO_DIM];
    for (int i = 0; i < LAT_MICRO_DIM; ++i) buf[i] = (i128)in_vec[i];
    for (int len = 1; len < LAT_MICRO_DIM; len <<= 1) {
        for (int i = 0; i < LAT_MICRO_DIM; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                i128 u = buf[i + j], v = buf[i + j + len];
                buf[i + j] = u + v; buf[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < LAT_MICRO_DIM; ++i) out_vec[i] = clamp_i32(i128_rne_shr(buf[i], 2));
}

int lat_mb_cos2_drift_q24(
    int32_t dim, const int32_t *a, const int32_t *b,
    int32_t drift_threshold_q24, lat_xref_result_t *out) {
    if (!a || !b || !out || dim <= 0 || dim > LAT_MAX_DIM) return 0;
    i128 dot = 0, na = 0, nb = 0;
    for (int32_t i = 0; i < dim; ++i) {
        i128 ai = (i128)a[i], bi = (i128)b[i];
        dot += ai * bi; na += ai * ai; nb += bi * bi;
    }
    int32_t c2 = 0, sgn = 0;
    if (!compute_cos2_from_sums(dot, na, nb, &c2, &sgn)) return 0;
    int32_t drift = (int32_t)LAT_Q24_ONE - c2;
    out->cos2_q24 = c2;
    out->drift_sq_q24 = drift;
    out->dot_sign = sgn;
    out->aligned = (drift <= drift_threshold_q24) ? 1 : 0;
    return 1;
}

int lat_mb_progressive_cos2_q24(
    int32_t dim, const int32_t *a, const int32_t *b,
    int32_t cos2_eighths_out[8]) {
    if (!a || !b || !cos2_eighths_out || dim < 16 || dim > LAT_MAX_DIM || (dim & 15) != 0) return 0;
    i128 dot = 0, na = 0, nb = 0;
    int32_t next_k = 0;
    for (int32_t i = 0; i < dim; ++i) {
        i128 ai = (i128)a[i], bi = (i128)b[i];
        dot += ai * bi; na += ai * ai; nb += bi * bi;
        while (next_k < 8) {
            int32_t boundary = (dim * (next_k + 1)) / 8;
            if (boundary < 1) boundary = 1;
            if (i + 1 == boundary) {
                int32_t c2 = 0;
                if (!compute_cos2_from_sums(dot, na, nb, &c2, 0)) return 0;
                cos2_eighths_out[next_k] = c2;
                next_k++;
            } else {
                break;
            }
        }
    }
    return (next_k == 8) ? 1 : 0;
}

/* =========================================================================
 * 3. 16D Micro-Block Compression: Tri-Ceiling (6/6, 3/4, 4/6) + 1/8 Steps
 * ========================================================================= */

static const int8_t E2M1_X2[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static const int8_t QUAT2_X3[4] = { -3, -1, 1, 3 };

static void eval_e2m1_cand(
    const int32_t work[LAT_MICRO_DIM], int32_t scale_q24, uint8_t packed[8], u128 *err_out) {
    u128 total_err = 0;
    for (int i = 0; i < 8; ++i) packed[i] = 0;
    for (int i = 0; i < LAT_MICRO_DIM; ++i) {
        i128 target = (i128)work[i];
        uint8_t best_idx = 0; u128 best_err = (u128)-1;
        for (uint8_t idx = 0; idx < 16; ++idx) {
            if (idx == 8) continue;
            i128 cand = i128_rne_shr((i128)E2M1_X2[idx] * (i128)scale_q24, 1);
            u128 ad = i128_abs_u(target - cand);
            u128 sq = (ad >> 60) ? ((u128)1 << 120) : (ad * ad);
            if (sq < best_err) { best_err = sq; best_idx = idx; }
        }
        total_err += best_err;
        if ((i & 1) == 0) packed[i >> 1] |= (uint8_t)(best_idx & 0x0Fu);
        else              packed[i >> 1] |= (uint8_t)((best_idx & 0x0Fu) << 4);
    }
    *err_out = total_err;
}

int lat_micro_compress_tier(
    const int32_t vec_q24[LAT_MICRO_DIM], uint8_t tier, uint8_t use_hadamard,
    int32_t super_max_q24, lat_mb_block_t *out) {
    if (!vec_q24 || !out || tier > LAT_TIER_8BIT_INT8) return 0;
    zero_bytes(out, (uint32_t)sizeof(*out));

    int32_t work[LAT_MICRO_DIM];
    if (use_hadamard) lat_hadamard16_q24(vec_q24, work);
    else for (int i = 0; i < LAT_MICRO_DIM; ++i) work[i] = vec_q24[i];

    int32_t max_abs = 0;
    for (int i = 0; i < LAT_MICRO_DIM; ++i) {
        int32_t a = (work[i] < 0) ? -work[i] : work[i];
        if (a > max_abs) max_abs = a;
    }

    out->tier = tier;
    out->hadamard_rot = use_hadamard ? 1 : 0;

    /* Compute exact 1/8-scale step relative to parent 64D super-block max (1..8) */
    uint8_t estep = 8;
    if (super_max_q24 > 0 && max_abs > 0) {
        u128 num = (u128)max_abs * 8 + ((u128)super_max_q24 >> 1);
        u128 st = u128_divmod(num, (u128)super_max_q24, 0);
        if (st < 1) st = 1;
        if (st > 8) st = 8;
        estep = (uint8_t)st;
    }
    out->eighth_step = estep;

    if (max_abs == 0) {
        out->block_scale_q24 = 1;
        out->cos2_q24 = (int32_t)LAT_Q24_ONE;
        out->ceiling_mode = LAT_CEIL_6_OVER_6;
        out->packed_bytes = (tier == LAT_TIER_2BIT_QUAT) ? 5 : ((tier == LAT_TIER_4BIT_E2M1) ? 9 : 17);
        return 1;
    }

    if (tier == LAT_TIER_2BIT_QUAT) {
        /* 2-bit quaternary {-3, -1, +1, +3} with 1/8-scale candidate search (8/8, 7/8, 6/8[=3/4], 5/8) */
        int32_t base_s = (int32_t)u128_divmod((u128)max_abs + 1, 3, 0);
        if (base_s < 1) base_s = 1;
        int32_t best_s = base_s;
        uint8_t best_mode = LAT_CEIL_6_OVER_6;
        u128 best_err = (u128)-1;
        uint8_t best_pack[4] = { 0, 0, 0, 0 };

        for (int k = 8; k >= 5; --k) {
            int32_t sc = (int32_t)i128_rne_shr((i128)base_s * (i128)k, 3);
            if (sc < 1) sc = 1;
            uint8_t pack[4] = { 0, 0, 0, 0 };
            u128 err = 0;
            for (int i = 0; i < LAT_MICRO_DIM; ++i) {
                i128 tgt = (i128)work[i];
                uint8_t bk = 0; u128 be = (u128)-1;
                for (uint8_t c = 0; c < 4; ++c) {
                    u128 ad = i128_abs_u(tgt - (i128)QUAT2_X3[c] * (i128)sc);
                    u128 sq = (ad >> 60) ? ((u128)1 << 120) : (ad * ad);
                    if (sq < be) { be = sq; bk = c; }
                }
                err += be;
                pack[i >> 2] |= (uint8_t)((bk & 0x03u) << ((i & 3) * 2));
            }
            if (err < best_err) {
                best_err = err; best_s = sc;
                best_mode = (k == 8) ? LAT_CEIL_6_OVER_6 : ((k == 6) ? LAT_CEIL_3_OVER_4 : LAT_CEIL_EIGHTH);
                for (int b = 0; b < 4; ++b) best_pack[b] = pack[b];
            }
        }
        out->block_scale_q24 = best_s;
        out->ceiling_mode = best_mode;
        out->packed_bytes = 5;
        for (int b = 0; b < 4; ++b) out->payload[b] = best_pack[b];
    } else if (tier == LAT_TIER_4BIT_E2M1) {
        /* Exact Tri-Ceiling + 1/8-Scale Dyadic Adaptive Search:
         *   0: 6/6 standard       -> max_abs / 6
         *   1: 3/4 nested (4.5/6) -> (2 * max_abs) / 9
         *   2: 4/6 damped (2/3)   -> max_abs / 4
         *   3: 7/8 & 5/8 dyadic   -> (max_abs / 6) * 8/7 and * 8/5 (equiv. 7/8 & 5/8 ceiling) */
        int32_t s_cands[5];
        uint8_t m_cands[5] = {
            LAT_CEIL_6_OVER_6, LAT_CEIL_3_OVER_4, LAT_CEIL_4_OVER_6, LAT_CEIL_EIGHTH, LAT_CEIL_EIGHTH
        };
        s_cands[0] = (int32_t)u128_divmod((u128)max_abs + 3, 6, 0);          /* 6/6 ceiling */
        s_cands[1] = (int32_t)u128_divmod((u128)max_abs * 2 + 4, 9, 0);      /* 3/4 ceiling (4.5/6) */
        s_cands[2] = (int32_t)u128_divmod((u128)max_abs + 2, 4, 0);          /* 4/6 ceiling (2/3) */
        s_cands[3] = (int32_t)u128_divmod((u128)max_abs * 4 + 10, 21, 0);    /* 7/8 of 6 = 21/4 */
        s_cands[4] = (int32_t)u128_divmod((u128)max_abs * 4 + 7, 15, 0);     /* 5/8 of 6 = 15/4 */

        u128 best_err = (u128)-1;
        int32_t best_s = 1;
        uint8_t best_mode = LAT_CEIL_6_OVER_6;
        uint8_t best_pack[8] = { 0 };

        for (int c = 0; c < 5; ++c) {
            int32_t sc = (s_cands[c] < 1) ? 1 : s_cands[c];
            uint8_t pk[8]; u128 err = 0;
            eval_e2m1_cand(work, sc, pk, &err);
            if (err < best_err) {
                best_err = err; best_s = sc; best_mode = m_cands[c];
                for (int b = 0; b < 8; ++b) best_pack[b] = pk[b];
            }
        }
        out->block_scale_q24 = best_s;
        out->ceiling_mode = best_mode;
        out->packed_bytes = 9;
        for (int b = 0; b < 8; ++b) out->payload[b] = best_pack[b];
    } else {
        int32_t scale = (int32_t)u128_divmod((u128)max_abs + 63, 127, 0);
        if (scale < 1) scale = 1;
        out->block_scale_q24 = scale;
        out->ceiling_mode = LAT_CEIL_6_OVER_6;
        out->packed_bytes = 17;
        for (int i = 0; i < LAT_MICRO_DIM; ++i) {
            int neg = (work[i] < 0);
            u128 q = u128_divmod((u128)(neg ? -work[i] : work[i]) + ((u128)scale >> 1), (u128)scale, 0);
            if (q > 127) q = 127;
            out->payload[i] = (uint8_t)(neg ? -(int8_t)q : (int8_t)q);
        }
    }

    int32_t recon[LAT_MICRO_DIM];
    if (!lat_micro_decompress(out, recon)) return 0;
    lat_xref_result_t xr;
    if (!lat_mb_cos2_drift_q24(LAT_MICRO_DIM, vec_q24, recon, (int32_t)LAT_Q24_ONE, &xr)) return 0;
    out->cos2_q24 = xr.cos2_q24;
    return 1;
}

int lat_micro_decompress(const lat_mb_block_t *blk, int32_t vec_out_q24[LAT_MICRO_DIM]) {
    if (!blk || !vec_out_q24) return 0;
    int32_t work[LAT_MICRO_DIM];
    i128 sc = (i128)blk->block_scale_q24;
    if (blk->tier == LAT_TIER_2BIT_QUAT) {
        for (int i = 0; i < LAT_MICRO_DIM; ++i) {
            uint8_t code = (uint8_t)((blk->payload[i >> 2] >> ((i & 3) * 2)) & 0x03u);
            work[i] = clamp_i32((i128)QUAT2_X3[code] * sc);
        }
    } else if (blk->tier == LAT_TIER_4BIT_E2M1) {
        for (int i = 0; i < LAT_MICRO_DIM; ++i) {
            uint8_t b = blk->payload[i >> 1];
            uint8_t idx = (i & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);
            work[i] = clamp_i32(i128_rne_shr((i128)E2M1_X2[idx] * sc, 1));
        }
    } else if (blk->tier == LAT_TIER_8BIT_INT8) {
        for (int i = 0; i < LAT_MICRO_DIM; ++i) work[i] = clamp_i32((i128)((int8_t)blk->payload[i]) * sc);
    } else return 0;

    if (blk->hadamard_rot) lat_hadamard16_q24(work, vec_out_q24);
    else for (int i = 0; i < LAT_MICRO_DIM; ++i) vec_out_q24[i] = work[i];
    return 1;
}

/* =========================================================================
 * 4. Variable-Dimension Multi-Block Adaptive Compressor (Up to 4096D)
 * ========================================================================= */

int lat_mb_compress_adaptive(
    int32_t dim, const int32_t *vec_q24,
    int32_t min_cos2_core_q24, int32_t min_cos2_tail_q24,
    uint8_t use_hadamard,
    lat_mb_block_t *blocks_out,
    int32_t *recon_out_opt,
    lat_mb_summary_t *summary_out) {
    if (!vec_q24 || !blocks_out || !summary_out) return 0;
    if (dim < 16 || dim > LAT_MAX_DIM || (dim & 15) != 0) return 0;
    zero_bytes(summary_out, (uint32_t)sizeof(*summary_out));

    int32_t n_blk = dim / LAT_MICRO_DIM;
    int32_t core_cutoff_blk = (n_blk * 3) / 4; /* Exact 3/4 nesting boundary! */
    if (core_cutoff_blk < 1) core_cutoff_blk = n_blk;

    int32_t recon_stack[LAT_MAX_DIM];
    int32_t *recon = recon_out_opt ? recon_out_opt : recon_stack;

    uint32_t total_unshared = 0;
    uint32_t total_shared_bits = 0;

    for (int32_t sb = 0; sb < n_blk; sb += LAT_SUPER_BLOCKS) {
        int32_t sb_end = (sb + LAT_SUPER_BLOCKS <= n_blk) ? (sb + LAT_SUPER_BLOCKS) : n_blk;
        int32_t super_max = 0;
        for (int32_t b = sb; b < sb_end; ++b) {
            const int32_t *sub = vec_q24 + (b * LAT_MICRO_DIM);
            for (int i = 0; i < LAT_MICRO_DIM; ++i) {
                int32_t a = (sub[i] < 0) ? -sub[i] : sub[i];
                if (a > super_max) super_max = a;
            }
        }
        /* 1 shared 8-bit macro-scale per 64D super-block */
        total_shared_bits += 8u;

        for (int32_t b = sb; b < sb_end; ++b) {
            const int32_t *sub = vec_q24 + (b * LAT_MICRO_DIM);
            int32_t floor_q24 = (b < core_cutoff_blk) ? min_cos2_core_q24 : min_cos2_tail_q24;
            lat_mb_block_t chosen;
            int found = 0;
            for (uint8_t t = LAT_TIER_2BIT_QUAT; t <= LAT_TIER_8BIT_INT8; ++t) {
                lat_mb_block_t cand;
                if (!lat_micro_compress_tier(sub, t, use_hadamard, super_max, &cand)) return 0;
                if (cand.cos2_q24 >= floor_q24 || t == LAT_TIER_8BIT_INT8) {
                    chosen = cand; found = 1; break;
                }
            }
            if (!found) return 0;
            blocks_out[b] = chosen;
            if (!lat_micro_decompress(&chosen, recon + (b * LAT_MICRO_DIM))) return 0;

            total_unshared += (uint32_t)chosen.packed_bytes;
            /* Shared-scale wire size: payload + 4 bits (3-bit 1/8 step + 1-bit ceiling/tier tag) */
            uint32_t pay_bits = (chosen.tier == LAT_TIER_2BIT_QUAT) ? 32u
                              : ((chosen.tier == LAT_TIER_4BIT_E2M1) ? 64u : 128u);
            total_shared_bits += pay_bits + 4u;

            if (chosen.tier == LAT_TIER_2BIT_QUAT) summary_out->count_tier_2b++;
            else if (chosen.tier == LAT_TIER_4BIT_E2M1) summary_out->count_tier_4b++;
            else summary_out->count_tier_8b++;

            if (chosen.ceiling_mode == LAT_CEIL_6_OVER_6) summary_out->count_ceil_66++;
            else if (chosen.ceiling_mode == LAT_CEIL_3_OVER_4) summary_out->count_ceil_34++;
            else if (chosen.ceiling_mode == LAT_CEIL_4_OVER_6) summary_out->count_ceil_46++;
            else summary_out->count_ceil_eighth++;
        }
    }

    if (!lat_mb_progressive_cos2_q24(dim, vec_q24, recon, summary_out->cos2_eighths_q24)) return 0;
    summary_out->dim = dim;
    summary_out->num_blocks = n_blk;
    summary_out->cos2_at_3_over_4_q24 = summary_out->cos2_eighths_q24[5]; /* 6/8 == 3/4 */
    summary_out->global_cos2_q24 = summary_out->cos2_eighths_q24[7];      /* 8/8 == full */
    summary_out->total_packed_bytes = total_unshared;
    summary_out->superblock_shared_bytes = (total_shared_bits + 7u) >> 3;
    summary_out->ok = 1;
    return 1;
}

int lat_mb_decompress_all(int32_t dim, const lat_mb_block_t *blocks, int32_t *vec_out_q24) {
    if (!blocks || !vec_out_q24 || dim < 16 || dim > LAT_MAX_DIM || (dim & 15) != 0) return 0;
    int32_t n_blk = dim / LAT_MICRO_DIM;
    for (int32_t b = 0; b < n_blk; ++b) {
        if (!lat_micro_decompress(&blocks[b], vec_out_q24 + (b * LAT_MICRO_DIM))) return 0;
    }
    return 1;
}

/* =========================================================================
 * 5. Exact Dual-Kernel Ridge-Gram Solver (Arbitrary D <= 4096 -> 16D!)
 *    Solves (X X^T + lambda I_N) * Alpha = Y  (N x N, N <= 64)
 *    Then   W (D x 16) = X^T * Alpha          (Exact dual Woodbury identity!)
 * ========================================================================= */

int lat_dual_ridge_fit_q24(
    int32_t n_anchors, int32_t dim, int32_t lambda_q24,
    const int32_t *X_q24, const int32_t *Y_q24,
    int32_t *W_out_q24) {
    if (!X_q24 || !Y_q24 || !W_out_q24) return 0;
    if (n_anchors <= 0 || n_anchors > LAT_MAX_ANCHORS || dim <= 0 || dim > LAT_MAX_DIM) return 0;

    i128 aug[LAT_MAX_ANCHORS][LAT_MAX_ANCHORS + LAT_TARGET_DIM];
    /* Build N x N Gram kernel K = X * X^T + lambda * I_N and RHS Y (N x 16) */
    for (int32_t r = 0; r < n_anchors; ++r) {
        const int32_t *xr = X_q24 + (r * dim);
        for (int32_t c = r; c < n_anchors; ++c) {
            const int32_t *xc = X_q24 + (c * dim);
            i128 acc = 0;
            for (int32_t k = 0; k < dim; ++k) acc += (i128)xr[k] * (i128)xc[k];
            i128 val = i128_rne_shr(acc, LAT_Q24_SHIFT) + ((r == c) ? (i128)lambda_q24 : 0);
            aug[r][c] = val;
            aug[c][r] = val;
        }
        for (int32_t c = 0; c < LAT_TARGET_DIM; ++c) {
            aug[r][n_anchors + c] = (i128)Y_q24[r * LAT_TARGET_DIM + c];
        }
    }

    /* Gauss-Jordan elimination on N x (N + 16) in exact Q24 integer math */
    int32_t cols = n_anchors + LAT_TARGET_DIM;
    for (int32_t col = 0; col < n_anchors; ++col) {
        int32_t piv = col;
        u128 best = i128_abs_u(aug[col][col]);
        for (int32_t r = col + 1; r < n_anchors; ++r) {
            u128 cand = i128_abs_u(aug[r][col]);
            if (cand > best) { best = cand; piv = r; }
        }
        if (best == 0) return 0;
        if (piv != col) {
            for (int32_t c = 0; c < cols; ++c) {
                i128 t = aug[col][c]; aug[col][c] = aug[piv][c]; aug[piv][c] = t;
            }
        }
        i128 pval = aug[col][col];
        for (int32_t c = col; c < cols; ++c) {
            i128 qv = 0;
            if (!i128_div_q24(aug[col][c], pval, &qv)) return 0;
            aug[col][c] = qv;
        }
        for (int32_t r = 0; r < n_anchors; ++r) {
            if (r == col || aug[r][col] == 0) continue;
            i128 fac = aug[r][col];
            for (int32_t c = col; c < cols; ++c) {
                aug[r][c] -= i128_rne_shr(fac * aug[col][c], LAT_Q24_SHIFT);
            }
        }
    }

    /* Recover primal projection matrix W (dim x 16) = X^T * Alpha */
    for (int32_t d = 0; d < dim; ++d) {
        for (int32_t j = 0; j < LAT_TARGET_DIM; ++j) {
            i128 acc = 0;
            for (int32_t r = 0; r < n_anchors; ++r) {
                acc += (i128)X_q24[r * dim + d] * aug[r][n_anchors + j];
            }
            W_out_q24[d * LAT_TARGET_DIM + j] = clamp_i32(i128_rne_shr(acc, LAT_Q24_SHIFT));
        }
    }
    return 1;
}

int lat_mb_project_to_16d_q24(
    int32_t dim, const int32_t *x_q24, const int32_t *W_q24,
    int32_t y_out_q24[LAT_TARGET_DIM]) {
    if (!x_q24 || !W_q24 || !y_out_q24 || dim <= 0 || dim > LAT_MAX_DIM) return 0;
    for (int j = 0; j < LAT_TARGET_DIM; ++j) {
        i128 acc = 0;
        for (int32_t d = 0; d < dim; ++d) {
            acc += (i128)x_q24[d] * (i128)W_q24[d * LAT_TARGET_DIM + j];
        }
        y_out_q24[j] = clamp_i32(i128_rne_shr(acc, LAT_Q24_SHIFT));
    }
    return 1;
}

/* =========================================================================
 * 6. Built-In Freestanding 4096D Self-Test Suite
 * ========================================================================= */

uint32_t lat_mb_run_self_test(void) {
    uint32_t fail = 0;

    /* Synthesize a deterministic 4096D heavy-tailed embedding (256 micro-blocks of 16D) */
    int32_t v4096[LAT_MAX_DIM];
    int32_t recon4096[LAT_MAX_DIM];
    lat_mb_block_t blks[LAT_MAX_BLOCKS];
    lat_mb_summary_t sum;

    uint32_t st = 0x13579BDFu;
    for (int i = 0; i < LAT_MAX_DIM; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        int32_t base = (int32_t)(st & 0x3FFFFFu) - 2097152; /* ~[-0.125, +0.125] in Q24 */
        /* Inject sparse heavy outliers on every 16th lane to trigger 3/4 & 4/6 ceilings */
        if ((i & 15) == 3) base *= 5;
        v4096[i] = base;
    }

    /* Bit 0: Full 4096D adaptive compression (3/4 core >= 0.990, 1/4 tail >= 0.960) with H_16 */
    if (!lat_mb_compress_adaptive(4096, v4096, 16609444, 16106127, 1, blks, recon4096, &sum) ||
        !sum.ok || sum.dim != 4096 || sum.num_blocks != 256 ||
        sum.cos2_at_3_over_4_q24 < 16600000 || sum.global_cos2_q24 < 16400000) {
        fail |= (1u << 0);
    }

    /* Bit 1: Standalone decompress reproduces exact same global cos^2 */
    int32_t recon_chk[LAT_MAX_DIM];
    lat_xref_result_t xr;
    if (!lat_mb_decompress_all(4096, blks, recon_chk) ||
        !lat_mb_cos2_drift_q24(4096, v4096, recon_chk, 500000, &xr) ||
        xr.cos2_q24 != sum.global_cos2_q24) {
        fail |= (1u << 1);
    }

    /* Bit 2: Progressive 1/8-scale evaluator matches full vector at index 7 */
    int32_t prog[8];
    if (!lat_mb_progressive_cos2_q24(4096, v4096, recon_chk, prog) ||
        prog[7] != sum.global_cos2_q24 || prog[5] != sum.cos2_at_3_over_4_q24) {
        fail |= (1u << 2);
    }

    /* Bit 3: Dual-Kernel Ridge-Gram 4096D -> 16D fit on 4 orthogonal 4096D anchors */
    static int32_t X4[4 * LAT_MAX_DIM];
    static int32_t Y4[4 * LAT_TARGET_DIM];
    static int32_t W4[LAT_MAX_DIM * LAT_TARGET_DIM];
    zero_bytes(X4, (uint32_t)sizeof(X4));
    zero_bytes(Y4, (uint32_t)sizeof(Y4));
    for (int r = 0; r < 4; ++r) {
        X4[r * LAT_MAX_DIM + r * 64] = (int32_t)LAT_Q24_ONE;
        Y4[r * LAT_TARGET_DIM + r] = (int32_t)LAT_Q24_ONE;
    }
    if (!lat_dual_ridge_fit_q24(4, 4096, 0, X4, Y4, W4)) {
        fail |= (1u << 3);
    } else {
        int32_t pred[LAT_TARGET_DIM];
        if (!lat_mb_project_to_16d_q24(4096, X4 + 2 * LAT_MAX_DIM, W4, pred) ||
            pred[2] != (int32_t)LAT_Q24_ONE || pred[0] != 0) {
            fail |= (1u << 3);
        }
    }

    return fail;
}
