#include "oct_gyr_8med_sp4q.h"

static __int128 i128_abs(__int128 v) { return v < 0 ? -v : v; }

static __int128 i128_gcd(__int128 a, __int128 b) {
    a = i128_abs(a);
    b = i128_abs(b);
    while (b != 0) {
        __int128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

static uint32_t fnv1a_bytes(const uint8_t *buf, size_t len) {
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint32_t)buf[i];
        h *= 16777619U;
    }
    return h;
}

/* ---------------- 0. Reversible 64-bit Mixer & Base-53 Codec ---------------- */
uint64_t oct_mix64_fwd(uint64_t x) {
    uint64_t y = x ^ (x >> 30);
    y *= OCT_MUL_FWD_U64;
    y ^= (y >> 27);
    return y;
}

static uint64_t inv_xorshift_r(uint64_t y, unsigned s) {
    uint64_t x = y;
    for (unsigned i = s; i < 64U; i += s) {
        x ^= (y >> i);
    }
    return x;
}

uint64_t oct_mix64_inv(uint64_t y) {
    uint64_t t = inv_xorshift_r(y, 27U);
    t *= OCT_MUL_INV_U64;
    return inv_xorshift_r(t, 30U);
}

static int32_t base53_char_idx(uint8_t ch) {
    if (ch >= 'a' && ch <= 'z') return (int32_t)(ch - 'a') + 1;
    if (ch >= 'A' && ch <= 'Z') return (int32_t)(ch - 'A') + 27;
    return -1;
}

static uint8_t base53_idx_char(uint64_t idx) {
    if (idx >= 1ULL && idx <= 26ULL) return (uint8_t)('a' + (idx - 1ULL));
    if (idx >= 27ULL && idx <= 52ULL) return (uint8_t)('A' + (idx - 27ULL));
    return 0U;
}

uint64_t oct_base53_encode(const uint8_t *chars, size_t len) {
    if (!chars || len == 0 || len > 11U) return 0ULL;
    uint64_t acc = 0ULL;
    for (size_t i = 0; i < len; ++i) {
        int32_t d = base53_char_idx(chars[i]);
        if (d <= 0) return 0ULL;
        acc = acc * 53ULL + (uint64_t)d;
    }
    return acc;
}

size_t oct_base53_decode(uint64_t code, uint8_t *out, size_t max_len) {
    if (!out || max_len == 0 || code == 0ULL) return 0U;
    uint8_t tmp[12];
    size_t n = 0U;
    uint64_t v = code;
    while (v > 0ULL && n < 12U) {
        uint64_t r = v % 53ULL;
        if (r == 0ULL) return 0U;
        tmp[n++] = base53_idx_char(r);
        v /= 53ULL;
    }
    if (v != 0ULL || n > max_len) return 0U;
    for (size_t i = 0; i < n; ++i) {
        out[i] = tmp[n - 1U - i];
    }
    return n;
}

/* ---------------- 1. Z[1/2, sqrt(2)] Dyadic Ring ---------------- */
DyadicSqrt2_t oct_dyadic_norm(int64_t a, int64_t b, uint32_t k) {
    while (k > 0 && ((a & 1LL) == 0) && ((b & 1LL) == 0)) {
        a >>= 1;
        b >>= 1;
        k -= 1;
    }
    if (a == 0 && b == 0) k = 0;
    DyadicSqrt2_t r = { a, b, k, 0 };
    return r;
}

DyadicSqrt2_t oct_dyadic_add(DyadicSqrt2_t x, DyadicSqrt2_t y) {
    uint32_t km = x.k > y.k ? x.k : y.k;
    uint32_t s1 = km - x.k;
    uint32_t s2 = km - y.k;
    int64_t na = (int64_t)(((__int128)x.a << s1) + ((__int128)y.a << s2));
    int64_t nb = (int64_t)(((__int128)x.b << s1) + ((__int128)y.b << s2));
    return oct_dyadic_norm(na, nb, km);
}

DyadicSqrt2_t oct_dyadic_sub(DyadicSqrt2_t x, DyadicSqrt2_t y) {
    uint32_t km = x.k > y.k ? x.k : y.k;
    uint32_t s1 = km - x.k;
    uint32_t s2 = km - y.k;
    int64_t na = (int64_t)(((__int128)x.a << s1) - ((__int128)y.a << s2));
    int64_t nb = (int64_t)(((__int128)x.b << s1) - ((__int128)y.b << s2));
    return oct_dyadic_norm(na, nb, km);
}

DyadicSqrt2_t oct_dyadic_mul(DyadicSqrt2_t x, DyadicSqrt2_t y) {
    __int128 na = (__int128)x.a * (__int128)y.a + 2 * (__int128)x.b * (__int128)y.b;
    __int128 nb = (__int128)x.a * (__int128)y.b + (__int128)x.b * (__int128)y.a;
    uint32_t nk = x.k + y.k;
    while (nk > 0 && ((na & 1) == 0) && ((nb & 1) == 0)) {
        na >>= 1;
        nb >>= 1;
        nk -= 1;
    }
    return oct_dyadic_norm((int64_t)na, (int64_t)nb, nk);
}

void oct_rotate_45_exact(DyadicSqrt2_t *x, DyadicSqrt2_t *y, uint32_t steps) {
    DyadicSqrt2_t inv_s2 = oct_dyadic_norm(0, 1, 1);
    uint32_t n = steps & 7U;
    for (uint32_t i = 0; i < n; ++i) {
        DyadicSqrt2_t nx = oct_dyadic_sub(oct_dyadic_mul(inv_s2, *x), oct_dyadic_mul(inv_s2, *y));
        DyadicSqrt2_t ny = oct_dyadic_add(oct_dyadic_mul(inv_s2, *x), oct_dyadic_mul(inv_s2, *y));
        *x = nx;
        *y = ny;
    }
}

int32_t oct_verify_8_median_closure(DyadicSqrt2_t out_x[8], DyadicSqrt2_t out_y[8]) {
    DyadicSqrt2_t vx = oct_dyadic_norm(1, 0, 0);
    DyadicSqrt2_t vy = oct_dyadic_norm(0, 0, 0);
    DyadicSqrt2_t sx = oct_dyadic_norm(0, 0, 0);
    DyadicSqrt2_t sy = oct_dyadic_norm(0, 0, 0);
    for (int i = 0; i < 8; ++i) {
        if (out_x) out_x[i] = vx;
        if (out_y) out_y[i] = vy;
        sx = oct_dyadic_add(sx, vx);
        sy = oct_dyadic_add(sy, vy);
        oct_rotate_45_exact(&vx, &vy, 1);
    }
    int ok_closure = (vx.a == 1 && vx.b == 0 && vx.k == 0 && vy.a == 0 && vy.b == 0 && vy.k == 0);
    int ok_sum     = (sx.a == 0 && sx.b == 0 && sy.a == 0 && sy.b == 0);
    return (ok_closure && ok_sum) ? 1 : 0;
}

/* ---------------- 2. Exact Rational Sp(4, Q) & Sp(8, Q) ---------------- */
static Rat64_t rat_from_i128(__int128 p, __int128 q) {
    if (q == 0) { Rat64_t z = {0, 0}; return z; }
    if (q < 0) { p = -p; q = -q; }
    __int128 g = i128_gcd(p, q);
    Rat64_t r = { (int64_t)(p / g), (int64_t)(q / g) };
    return r;
}

Rat64_t oct_rat_make(int64_t p, int64_t q) { return rat_from_i128((__int128)p, (__int128)q); }
Rat64_t oct_rat_add(Rat64_t a, Rat64_t b) { return rat_from_i128((__int128)a.p * b.q + (__int128)b.p * a.q, (__int128)a.q * b.q); }
Rat64_t oct_rat_sub(Rat64_t a, Rat64_t b) { return rat_from_i128((__int128)a.p * b.q - (__int128)b.p * a.q, (__int128)a.q * b.q); }
Rat64_t oct_rat_mul(Rat64_t a, Rat64_t b) { return rat_from_i128((__int128)a.p * b.p, (__int128)a.q * b.q); }
Rat64_t oct_rat_div(Rat64_t a, Rat64_t b) { return rat_from_i128((__int128)a.p * b.q, (__int128)a.q * b.p); }

int32_t oct_sp4q_verify_coupler(int64_t kp, int64_t kq, Rat64_t *out_c, Rat64_t *out_s) {
    if (kq == 0) return 0;
    __int128 p2 = (__int128)kp * kp;
    __int128 q2 = (__int128)kq * kq;
    __int128 den = q2 + p2;
    if (den == 0) return 0;
    Rat64_t c = rat_from_i128(q2 - p2, den);
    Rat64_t s = rat_from_i128(2 * (__int128)kp * kq, den);
    if (out_c) *out_c = c;
    if (out_s) *out_s = s;

    Rat64_t z = {0, 1}, neg_s = {-s.p, s.q};
    Rat64_t U[4][4] = {
        {c, z, s, z}, {z, c, z, s}, {neg_s, z, c, z}, {z, neg_s, z, c}
    };
    Rat64_t J[4][4] = {
        {{0,1}, {1,1}, {0,1}, {0,1}}, {{-1,1},{0,1}, {0,1}, {0,1}},
        {{0,1}, {0,1}, {0,1}, {1,1}}, {{0,1}, {0,1}, {-1,1},{0,1}}
    };
    Rat64_t UTJ[4][4], UTJU[4][4], UTU[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            Rat64_t acc1 = {0, 1}, acc2 = {0, 1};
            for (int m = 0; m < 4; ++m) {
                acc1 = oct_rat_add(acc1, oct_rat_mul(U[m][i], J[m][j]));
                acc2 = oct_rat_add(acc2, oct_rat_mul(U[m][i], U[m][j]));
            }
            UTJ[i][j] = acc1;
            UTU[i][j] = acc2;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            Rat64_t acc = {0, 1};
            for (int m = 0; m < 4; ++m) acc = oct_rat_add(acc, oct_rat_mul(UTJ[i][m], U[m][j]));
            UTJU[i][j] = acc;
            if (UTJU[i][j].p != J[i][j].p || UTJU[i][j].q != J[i][j].q) return 0;
            int64_t want = (i == j) ? 1 : 0;
            if (UTU[i][j].p != want || UTU[i][j].q != 1) return 0;
        }
    }
    return 1;
}

int32_t oct_sp4q_apply_state(int64_t kp, int64_t kq, const Rat64_t in_v[4], Rat64_t out_v[4]) {
    Rat64_t c, s;
    if (!oct_sp4q_verify_coupler(kp, kq, &c, &s)) return 0;
    out_v[0] = oct_rat_add(oct_rat_mul(c, in_v[0]), oct_rat_mul(s, in_v[2]));
    out_v[1] = oct_rat_add(oct_rat_mul(c, in_v[1]), oct_rat_mul(s, in_v[3]));
    out_v[2] = oct_rat_sub(oct_rat_mul(c, in_v[2]), oct_rat_mul(s, in_v[0]));
    out_v[3] = oct_rat_sub(oct_rat_mul(c, in_v[3]), oct_rat_mul(s, in_v[1]));
    return 1;
}

int32_t oct_sp8q_verify_metriplectic(int64_t wp, int64_t wq, int64_t gp, int64_t gq,
                                     Rat64_t *out_eta, Rat64_t *out_afric) {
    if (wq == 0 || gq == 0) return 0;
    Rat64_t w = oct_rat_make(wp, wq);
    Rat64_t g = oct_rat_make(gp, gq);
    Rat64_t one = {1, 1}, four = {4, 1};
    Rat64_t gp1 = oct_rat_add(one, g);
    Rat64_t gm1 = oct_rat_sub(one, g);
    Rat64_t denom = oct_rat_add(oct_rat_mul(gp1, gp1), oct_rat_mul(w, w));
    Rat64_t eta   = oct_rat_div(oct_rat_add(oct_rat_mul(gm1, gm1), oct_rat_mul(w, w)), denom);
    Rat64_t afric = oct_rat_div(oct_rat_mul(four, g), denom);
    Rat64_t total = oct_rat_add(eta, afric);
    if (out_eta) *out_eta = eta;
    if (out_afric) *out_afric = afric;
    return (total.p == 1 && total.q == 1) ? 1 : 0;
}

/* ---------------- 3. GF(2^16) Bijective NLI ALU ---------------- */
uint16_t oct_gf16_mul(uint16_t a, uint16_t b, uint32_t poly) {
    uint32_t res = 0, x = (uint32_t)a, y = (uint32_t)b;
    for (int i = 0; i < 16; ++i) {
        if (y & 1U) res ^= x;
        x <<= 1;
        if (x & 0x10000U) x ^= poly;
        y >>= 1;
    }
    return (uint16_t)(res & 0xFFFFU);
}

uint16_t oct_gf16_inv(uint16_t a, uint32_t poly) {
    if (a == 0) return 0;
    uint16_t res = 1, base = a;
    uint32_t exp = 65534U;
    while (exp > 0) {
        if (exp & 1U) res = oct_gf16_mul(res, base, poly);
        base = oct_gf16_mul(base, base, poly);
        exp >>= 1;
    }
    return res;
}

static uint16_t nibble_swap16(uint16_t m) { return (uint16_t)(((m & 0x000FU) << 12) | (m & 0x0FF0U) | ((m >> 12) & 0x000FU)); }
static uint16_t rotl16(uint16_t v, unsigned r) { return (uint16_t)((v << r) | (v >> (16U - r))); }
static uint16_t rotr16(uint16_t v, unsigned r) { return (uint16_t)((v >> r) | (v << (16U - r))); }

uint16_t oct_gf16_nli_fwd(uint16_t state, uint16_t key, uint32_t poly) {
    uint16_t k_odd = (uint16_t)(key | 1U);
    uint16_t m = (uint16_t)(state ^ key);
    uint16_t sw = rotl16(nibble_swap16(m), 3U);
    return oct_gf16_mul(sw, k_odd, poly);
}

uint16_t oct_gf16_nli_inv(uint16_t cipher, uint16_t key, uint32_t poly) {
    uint16_t k_odd = (uint16_t)(key | 1U);
    uint16_t k_inv = oct_gf16_inv(k_odd, poly);
    uint16_t unmul = oct_gf16_mul(cipher, k_inv, poly);
    uint16_t unsw = nibble_swap16(rotr16(unmul, 3U));
    return (uint16_t)(unsw ^ key);
}

int32_t oct_gf16_verify_full_bijection(uint16_t key, uint32_t poly) {
    for (uint32_t x = 0; x < 65536U; ++x) {
        uint16_t c = oct_gf16_nli_fwd((uint16_t)x, key, poly);
        uint16_t r = oct_gf16_nli_inv(c, key, poly);
        if (r != (uint16_t)x) return 0;
    }
    return 1;
}

/* ---------------- 4. Dual SECDED Codecs: Hsiao (72,64) & Hamming (72,64) ---------------- */
static void build_hsiao_cols(uint8_t cols[64]) {
    int idx = 0;
    for (int a = 0; a < 8 && idx < 56; ++a)
        for (int b = a + 1; b < 8 && idx < 56; ++b)
            for (int c = b + 1; c < 8 && idx < 56; ++c)
                cols[idx++] = (uint8_t)((1U << a) | (1U << b) | (1U << c));
    for (int i = 0; i < 8; ++i) {
        uint8_t drop = (uint8_t)((1U << i) | (1U << ((i + 1) & 7)) | (1U << ((i + 2) & 7)));
        cols[idx++] = (uint8_t)(0xFFU ^ drop);
    }
}

uint8_t oct_hsiao72_encode(uint64_t data) {
    uint8_t cols[64];
    build_hsiao_cols(cols);
    uint8_t ecc = 0;
    for (int i = 0; i < 64; ++i)
        if ((data >> i) & 1ULL) ecc ^= cols[i];
    return ecc;
}

int32_t oct_hsiao72_decode_heal(uint64_t *data, uint8_t *ecc) {
    uint8_t calc = oct_hsiao72_encode(*data);
    uint8_t syn = (uint8_t)(calc ^ (*ecc));
    if (syn == 0) return 0;
    int wt = 0;
    for (int b = 0; b < 8; ++b) wt += (syn >> b) & 1;
    if ((wt & 1) == 0) return -2;
    if (wt == 1) { *ecc ^= syn; return 1; }
    uint8_t cols[64];
    build_hsiao_cols(cols);
    for (int i = 0; i < 64; ++i) {
        if (cols[i] == syn) { *data ^= (1ULL << i); return 1; }
    }
    return -2;
}

/* Canonical Hamming (72,64) SECDED: 7 parity bits (positions 1,2,4,8,16,32,64) + overall parity bit 7 */
static uint8_t parity_u64(uint64_t v) {
    v ^= v >> 32;
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    v ^= v >> 2;
    v ^= v >> 1;
    return (uint8_t)(v & 1ULL);
}

static void hamming72_data_pos(uint8_t pos_map[64]) {
    int di = 0;
    for (uint8_t p = 1U; p <= 71U && di < 64; ++p) {
        if ((p & (uint8_t)(p - 1U)) != 0U) {
            pos_map[di++] = p;
        }
    }
}

uint8_t oct_secded72_encode(uint64_t data) {
    uint8_t pos_map[64];
    hamming72_data_pos(pos_map);
    uint8_t p7 = 0U;
    for (int i = 0; i < 64; ++i) {
        if ((data >> i) & 1ULL) {
            p7 ^= (uint8_t)(pos_map[i] & 0x7FU);
        }
    }
    uint8_t overall = (uint8_t)(parity_u64(data) ^ parity_u64((uint64_t)p7));
    return (uint8_t)((overall << 7) | (p7 & 0x7FU));
}

int32_t oct_secded72_decode(uint64_t *data, uint8_t *ecc) {
    if (!data || !ecc) return -3;
    uint8_t calc = oct_secded72_encode(*data);
    uint8_t syn7 = (uint8_t)((calc ^ *ecc) & 0x7FU);
    uint8_t p_tot = (uint8_t)(((calc ^ *ecc) >> 7) & 1U);
    p_tot ^= parity_u64((uint64_t)syn7);
    if (syn7 == 0U && p_tot == 0U) return 0;
    if (p_tot == 0U && syn7 != 0U) return -2; /* Double-bit error detected (fail-closed) */
    if (syn7 == 0U && p_tot == 1U) {
        *ecc ^= 0x80U;
        return 1; /* Overall parity bit flipped */
    }
    if ((syn7 & (uint8_t)(syn7 - 1U)) == 0U) {
        *ecc ^= syn7;
        return 1; /* Single Hamming parity bit flipped */
    }
    uint8_t pos_map[64];
    hamming72_data_pos(pos_map);
    for (int i = 0; i < 64; ++i) {
        if (pos_map[i] == syn7) {
            *data ^= (1ULL << i);
            return 1;
        }
    }
    return -2;
}

int32_t oct_secded72_selftest(uint64_t sample_word) {
    uint8_t orig_ecc = oct_secded72_encode(sample_word);
    int32_t repaired = 0;
    /* All 64 single-bit data flips */
    for (int b = 0; b < 64; ++b) {
        uint64_t d = sample_word ^ (1ULL << b);
        uint8_t e = orig_ecc;
        if (oct_secded72_decode(&d, &e) == 1 && d == sample_word && e == orig_ecc) {
            repaired++;
        }
    }
    /* All 8 single-bit ECC flips */
    for (int b = 0; b < 8; ++b) {
        uint64_t d = sample_word;
        uint8_t e = (uint8_t)(orig_ecc ^ (1U << b));
        if (oct_secded72_decode(&d, &e) == 1 && d == sample_word && e == orig_ecc) {
            repaired++;
        }
    }
    /* 6 double-bit error detections (must return -2 fail-closed) */
    static const int d_pairs[6][2] = {{0, 1}, {5, 19}, {12, 47}, {31, 32}, {0, 63}, {17, 55}};
    for (int k = 0; k < 6; ++k) {
        uint64_t d = sample_word ^ (1ULL << d_pairs[k][0]) ^ (1ULL << d_pairs[k][1]);
        uint8_t e = orig_ecc;
        if (oct_secded72_decode(&d, &e) != -2) return -1;
    }
    return repaired; /* Exact 72 on full SEC(72/72)+DED(6/6) pass */
}

/* ---------------- 5. Neutral-Line Belnap, 16-Wind & 9-Pitch Classifiers ---------------- */
uint8_t oct_belnap_from_pair(int32_t pos_pole, int32_t neg_pole) {
    uint8_t p = (pos_pole != 0) ? 1U : 0U;
    uint8_t n = (neg_pole != 0) ? 1U : 0U;
    return (uint8_t)((p << 1) | n);
}

uint8_t oct_classify_16wind(int64_t dx, int64_t dy) {
    if (dx == 0 && dy == 0) return 255U;
    int quad = 0;
    __int128 u = 0, v = 0;
    if (dx > 0 && dy >= 0)       { quad = 0; u = dx;  v = dy;  }
    else if (dx <= 0 && dy > 0)  { quad = 1; u = dy;  v = -dx; }
    else if (dx < 0 && dy <= 0)  { quad = 2; u = -dx; v = -dy; }
    else                         { quad = 3; u = -dy; v = dx;  }
    int sub = 0;
    __int128 upv = u + v, vmu = v - u, u2_2 = 2 * u * u;
    if (v == 0 || (upv * upv < u2_2)) sub = 0;
    else if (v < u)                   sub = 1;
    else if (vmu * vmu < u2_2)        sub = 2;
    else                              sub = 3;
    return (uint8_t)(quad * 4 + sub);
}

int8_t oct_classify_9pitch(int64_t dx, int64_t dy, int64_t dz) {
    if (dz == 0) return 0;
    int8_t sgn = (dz > 0) ? 1 : -1;
    __int128 rho2 = (__int128)dx * dx + (__int128)dy * dy;
    __int128 z2   = (__int128)dz * dz;
    if (rho2 == 0) return (int8_t)(sgn * 4);
    int8_t mag = 0;
    if (z2 < rho2) {
        __int128 lhs = 8 * rho2 * rho2, d3 = 3 * rho2 - z2;
        mag = (lhs < d3 * d3) ? 1 : 2;
    } else {
        if (z2 <= 3 * rho2) mag = 3;
        else {
            __int128 d3 = z2 - 3 * rho2;
            mag = (d3 * d3 < 8 * rho2 * rho2) ? 3 : 4;
        }
    }
    return (int8_t)(sgn * mag);
}

/* ---------------- 6. 15-Node 4D Honeycomb & Q32.32 4D Tesseract Router ---------------- */
int32_t oct_build_15node_honeycomb(ConicalNode64_t out_nodes[15]) {
    static const int8_t COORDS[15][4] = {
        {0, 0, 0, 0},
        { 1, 0, 0, 0}, {-1, 0, 0, 0}, {0,  1, 0, 0}, {0, -1, 0, 0}, {0, 0,  1, 0}, {0, 0, -1, 0},
        {-1,-1,-1,-1}, {-1,-1, 1, 1}, {-1, 1,-1, 1}, {-1, 1, 1,-1},
        { 1,-1,-1, 1}, { 1,-1, 1,-1}, { 1, 1,-1,-1}, { 1, 1, 1, 1}
    };
    int32_t clean_count = 0;
    for (int i = 0; i < 15; ++i) {
        ConicalNode64_t n;
        uint8_t *raw = (uint8_t *)&n;
        for (size_t b = 0; b < sizeof(n); ++b) raw[b] = 0;
        n.node_id = i;
        for (int d = 0; d < 4; ++d) n.coord_4d[d] = COORDS[i][d];
        if (i == 0) { n.coupling_mode = 0U; n.belnap_rail = 3U; }
        else if (i <= 6) { n.coupling_mode = ((i & 1) == 1) ? 1U : 2U; n.belnap_rail = ((i & 1) == 1) ? 2U : 1U; }
        else { n.coupling_mode = 3U; n.belnap_rail = (COORDS[i][3] > 0) ? 2U : 1U; }
        n.pitch_q16 = 148182U;
        uint16_t seed = (uint16_t)((OCT_ANCHOR_U16 ^ (uint16_t)(i * 0x137U)) & 0xFFFFU);
        n.gf16_tag = oct_gf16_nli_fwd(seed, OCT_ANCHOR_U16, OCT_GF16_POLY_CANONICAL);
        n.wind16 = oct_classify_16wind(COORDS[i][0], COORDS[i][1]);
        n.pitch9 = oct_classify_9pitch(COORDS[i][0], COORDS[i][1], COORDS[i][2]);
        n.helical_phase_q = (int64_t)i * 45LL;
        n.secded_data = ((uint64_t)n.gf16_tag << 48) | ((uint64_t)n.pitch_q16 << 16) |
                        ((uint64_t)n.coupling_mode << 8) | (uint64_t)n.belnap_rail;
        n.secded_ecc = oct_hsiao72_encode(n.secded_data);
        n.status_flags = 3U;
        n.fnv1a_32 = fnv1a_bytes((const uint8_t *)&n, 32);
        uint64_t chk_d = n.secded_data;
        uint8_t  chk_e = n.secded_ecc;
        if (oct_hsiao72_decode_heal(&chk_d, &chk_e) == 0) clean_count++;
        out_nodes[i] = n;
    }
    return clean_count;
}

void oct_route_4d_tesseract_q32(int64_t x, int64_t y, int64_t z, int64_t w, TesseractRoute64_t *out) {
    uint8_t *raw = (uint8_t *)out;
    for (size_t b = 0; b < sizeof(*out); ++b) raw[b] = 0;
    out->x_q32 = x; out->y_q32 = y; out->z_q32 = z; out->w_q32 = w;
    unsigned __int128 ax = (unsigned __int128)(x < 0 ? -((__int128)x) : (__int128)x);
    unsigned __int128 ay = (unsigned __int128)(y < 0 ? -((__int128)y) : (__int128)y);
    unsigned __int128 az = (unsigned __int128)(z < 0 ? -((__int128)z) : (__int128)z);
    unsigned __int128 aw = (unsigned __int128)(w < 0 ? -((__int128)w) : (__int128)w);
    unsigned __int128 r2 = ax * ax + ay * ay + az * az + aw * aw;
    unsigned __int128 R2 = ((unsigned __int128)1U) << 64;
    out->r2_hi = (uint64_t)(r2 >> 64);
    out->r2_lo = (uint64_t)(r2 & 0xFFFFFFFFFFFFFFFFULL);
    uint8_t octant = (uint8_t)(((x >= 0) ? 4U : 0U) | ((y >= 0) ? 2U : 0U) | ((z >= 0) ? 1U : 0U));
    out->orthant_16 = (uint8_t)((octant << 1) | ((w >= 0) ? 1U : 0U));
    out->belnap_neutral = (uint8_t)((x == 0 || y == 0 || z == 0 || w == 0) ? 1U : 0U);
    if (r2 <= R2) {
        out->parcel_id = (uint8_t)(octant + 1U);
        if (r2 <= (R2 >> 4))             out->ring_layer = 0U;
        else if (r2 <= (R2 >> 2))        out->ring_layer = 1U;
        else if (r2 <= ((R2 >> 4) * 9U)) out->ring_layer = 2U;
        else                             out->ring_layer = 3U;
    } else {
        out->parcel_id = (uint8_t)(octant + 9U);
        out->ring_layer = 4U;
    }
    out->fnv1a_32 = fnv1a_bytes((const uint8_t *)out, 48);
}

/* ---------------- 7. Remediated Discrete Counter-Propagating Standing-Wave Verifier ---------------- */
/*
 * Evolves exact integer counter-propagating D'Alembert modes psi_+(z - t) and psi_-(z + t)
 * on a periodic N-ring coaxial waveguide (symmetric integer harmonic profile across 8 sectors).
 * Computes genuine total standing field Psi(z, t) = psi_+(z, t) + psi_-(z, t),
 * potentiated standing energy E = sum_z Psi(z, t)^2 > 0, and discrete axial momentum flux
 * P_net = sum_z (Psi(z+1, t) - Psi(z-1, t)) * (Psi(z, t+1) - Psi(z, t-1)) == 0.
 */
static int64_t sector8_profile(uint32_t idx, uint32_t n) {
    /* Exact periodic symmetric 8-lobed triangle/step integer wave (zero-mean, non-trivial) */
    uint32_t period = (n >= 8U) ? (n / 8U) : 1U;
    if (period == 0U) period = 1U;
    uint32_t ph = idx % period;
    uint32_t half = period / 2U;
    if (half == 0U) return ((idx & 1U) == 0U) ? 16LL : -16LL;
    /* Symmetric piecewise-linear wave in [-half, +half] scaled by 8 for clean integer resolution */
    int64_t d = (ph <= half) ? (int64_t)ph : (int64_t)(period - ph);
    return (2LL * d - (int64_t)half) * 8LL;
}

int32_t oct_verify_helical_standing_wave(uint32_t n_nodes, uint32_t ticks,
                                         int64_t *out_net_momentum_num,
                                         uint64_t *out_standing_energy) {
    if (n_nodes == 0U || n_nodes > 512U) return 0;
    if (ticks == 0U) ticks = 1U;
    int64_t net_p = 0;
    uint64_t energy = 0ULL;
    for (uint32_t z = 0; z < n_nodes; ++z) {
        uint32_t zp1 = (z + 1U) % n_nodes;
        uint32_t zm1 = (z + n_nodes - 1U) % n_nodes;

        /* Standing field Psi(z, t) = psi_+(z - t) + psi_-(z + t) */
        int64_t psi_t   = sector8_profile((z + n_nodes - (ticks % n_nodes)) % n_nodes, n_nodes)
                        + sector8_profile((z + (ticks % n_nodes)) % n_nodes, n_nodes);
        int64_t psi_tp1 = sector8_profile((z + n_nodes - ((ticks + 1U) % n_nodes)) % n_nodes, n_nodes)
                        + sector8_profile((z + ((ticks + 1U) % n_nodes)) % n_nodes, n_nodes);
        int64_t psi_tm1 = sector8_profile((z + n_nodes - ((ticks - 1U) % n_nodes)) % n_nodes, n_nodes)
                        + sector8_profile((z + ((ticks - 1U) % n_nodes)) % n_nodes, n_nodes);
        int64_t psi_zp1 = sector8_profile((zp1 + n_nodes - (ticks % n_nodes)) % n_nodes, n_nodes)
                        + sector8_profile((zp1 + (ticks % n_nodes)) % n_nodes, n_nodes);
        int64_t psi_zm1 = sector8_profile((zm1 + n_nodes - (ticks % n_nodes)) % n_nodes, n_nodes)
                        + sector8_profile((zm1 + (ticks % n_nodes)) % n_nodes, n_nodes);

        int64_t dpsi_dz = psi_zp1 - psi_zm1;
        int64_t dpsi_dt = psi_tp1 - psi_tm1;
        net_p += dpsi_dz * dpsi_dt;
        energy += (uint64_t)(psi_t * psi_t);
    }
    if (out_net_momentum_num) *out_net_momentum_num = net_p;
    if (out_standing_energy) *out_standing_energy = energy;
    return (net_p == 0 && energy > 0ULL) ? 1 : 0;
}
