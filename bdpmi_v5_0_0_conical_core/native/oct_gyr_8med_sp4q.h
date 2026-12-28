#ifndef OCT_GYR_8MED_SP4Q_H
#define OCT_GYR_8MED_SP4Q_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical GF(2^16) primitive polynomial: x^16 + x^5 + x^3 + x^2 + 1 (ord(2) = 65535) */
#define OCT_GF16_POLY_CANONICAL  0x1002DU
/* Legacy compatibility irreducible polynomial: x^16 + x^5 + x^3 + x + 1 (ord(2) = 21845) */
#define OCT_GF16_POLY_LEGACY     0x1002BU
/* Ground & Neutral Hardware Anchors */
#define OCT_ANCHOR_U16           0x78E8U
#define OCT_NEUTRAL_NULL_U16     0x0A00U
/* Reversible 64-bit bijection constants: (MUL_FWD * MUL_INV) mod 2^64 == 1 */
#define OCT_MUL_FWD_U64          0x9E3779B97F4A7C15ULL
#define OCT_MUL_INV_U64          0xF1DE83E19937733DULL

/* Exact element x = (a + b * sqrt(2)) / 2^k in Z[1/2, sqrt(2)] */
typedef struct {
    int64_t a;
    int64_t b;
    uint32_t k;
    uint32_t _pad;
} DyadicSqrt2_t;

/* Exact reduced rational p / q (q > 0, gcd(|p|, q) == 1) */
typedef struct {
    int64_t p;
    int64_t q;
} Rat64_t;

/* 64-byte cache-line-aligned Honeycomb Conical Lattice Node (15 nodes total) */
typedef struct {
    _Alignas(64) int32_t node_id;        /* 0=CORE_0, 1..6=CARD_0..5, 7..14=DIAG_0..7 */
    int8_t   coord_4d[4];                /* (x, y, z, w) in {-1, 0, +1}^4 */
    uint8_t  coupling_mode;              /* 0=4WAY_ROOT, 1=BASE_TO_BASE, 2=TIP_TO_TIP, 3=TIP_TO_BASE */
    uint8_t  belnap_rail;                /* 00=void, 01=-1, 10=+1, 11=active_neutral */
    uint16_t gf16_tag;                   /* GF(2^16) 0x1002D NLI state tag */
    uint32_t pitch_q16;                  /* Guaranteed 360-deg pitch in Q16.16 (2.261083 * 65536 = 148182) */
    uint64_t secded_data;                /* 64-bit payload protected by Hsiao (72, 64) */
    uint8_t  secded_ecc;                 /* 8-bit Hsiao SECDED check byte */
    uint8_t  wind16;                     /* 16-wind 22.5-deg azimuth sector (0..15, 255=neutral) */
    int8_t   pitch9;                     /* 9-stratum vertical pitch (-4..+4) */
    uint8_t  status_flags;               /* Bit 0: verified, Bit 1: standing_wave_locked */
    uint32_t fnv1a_32;                   /* Deterministic FNV-1a 32-bit integrity tag */
    int64_t  helical_phase_q;            /* Potentiated static helicoil standing-wave phase index */
    uint8_t  _reserved[24];              /* Pad strictly to 64 bytes */
} ConicalNode64_t;

/* 64-byte cache-line-aligned Q32.32 4D Tesseract Router Output */
typedef struct {
    _Alignas(64) int64_t x_q32;
    int64_t  y_q32;
    int64_t  z_q32;
    int64_t  w_q32;
    uint64_t r2_hi;
    uint64_t r2_lo;
    uint8_t  parcel_id;                  /* 1..8 Inner Sphere (r^2 <= R^2), 9..16 Outer Cube (r^2 > R^2) */
    uint8_t  ring_layer;                 /* 0..3 for Inner Sphere, 4 for Outer Cube */
    uint8_t  orthant_16;                 /* 0..15 */
    uint8_t  belnap_neutral;             /* 1 if any coordinate sits exactly on neutral line 0 */
    uint32_t fnv1a_32;
    uint8_t  _reserved[8];
} TesseractRoute64_t;

_Static_assert(sizeof(ConicalNode64_t) == 64, "ConicalNode64_t must be exactly 64 bytes");
_Static_assert(_Alignof(ConicalNode64_t) == 64, "ConicalNode64_t must be 64-byte aligned");
_Static_assert(sizeof(TesseractRoute64_t) == 64, "TesseractRoute64_t must be exactly 64 bytes");
_Static_assert(_Alignof(TesseractRoute64_t) == 64, "TesseractRoute64_t must be 64-byte aligned");

/* 0. Reversible 64-bit Mixer & Base-53 Codec */
uint64_t oct_mix64_fwd(uint64_t x);
uint64_t oct_mix64_inv(uint64_t y);
uint64_t oct_base53_encode(const uint8_t *chars, size_t len);
size_t   oct_base53_decode(uint64_t code, uint8_t *out, size_t max_len);

/* 1. Z[1/2, sqrt(2)] 8-Median 45-deg Octagonal Operations */
DyadicSqrt2_t oct_dyadic_norm(int64_t a, int64_t b, uint32_t k);
DyadicSqrt2_t oct_dyadic_add(DyadicSqrt2_t x, DyadicSqrt2_t y);
DyadicSqrt2_t oct_dyadic_sub(DyadicSqrt2_t x, DyadicSqrt2_t y);
DyadicSqrt2_t oct_dyadic_mul(DyadicSqrt2_t x, DyadicSqrt2_t y);
void          oct_rotate_45_exact(DyadicSqrt2_t *x, DyadicSqrt2_t *y, uint32_t steps);
int32_t       oct_verify_8_median_closure(DyadicSqrt2_t out_x[8], DyadicSqrt2_t out_y[8]);

/* 2. Exact Rational Sp(4, Q) Weierstrass Coupler & Sp(8, Q) Metriplectic Dilation */
Rat64_t oct_rat_make(int64_t p, int64_t q);
Rat64_t oct_rat_add(Rat64_t a, Rat64_t b);
Rat64_t oct_rat_sub(Rat64_t a, Rat64_t b);
Rat64_t oct_rat_mul(Rat64_t a, Rat64_t b);
Rat64_t oct_rat_div(Rat64_t a, Rat64_t b);
int32_t oct_sp4q_verify_coupler(int64_t kp, int64_t kq, Rat64_t *out_c, Rat64_t *out_s);
int32_t oct_sp4q_apply_state(int64_t kp, int64_t kq, const Rat64_t in_v[4], Rat64_t out_v[4]);
int32_t oct_sp8q_verify_metriplectic(int64_t wp, int64_t wq, int64_t gp, int64_t gq,
                                     Rat64_t *out_eta, Rat64_t *out_afric);

/* 3. GF(2^16) Canonical 0x1002D & Legacy 0x1002B Bijective NLI ALU */
uint16_t oct_gf16_mul(uint16_t a, uint16_t b, uint32_t poly);
uint16_t oct_gf16_inv(uint16_t a, uint32_t poly);
uint16_t oct_gf16_nli_fwd(uint16_t state, uint16_t key, uint32_t poly);
uint16_t oct_gf16_nli_inv(uint16_t cipher, uint16_t key, uint32_t poly);
int32_t  oct_gf16_verify_full_bijection(uint16_t key, uint32_t poly);

/* 4. Dual SECDED Hardware Codecs: Hsiao (72, 64) & Canonical Hamming (72, 64) */
uint8_t oct_hsiao72_encode(uint64_t data);
int32_t oct_hsiao72_decode_heal(uint64_t *data, uint8_t *ecc);
uint8_t oct_secded72_encode(uint64_t data);
int32_t oct_secded72_decode(uint64_t *data, uint8_t *ecc);
int32_t oct_secded72_selftest(uint64_t sample_word);

/* 5. Neutral-Line Belnap Rail, 16-Wind & 9-Stratum Pitch Integer Classifiers */
uint8_t oct_belnap_from_pair(int32_t pos_pole, int32_t neg_pole);
uint8_t oct_classify_16wind(int64_t dx, int64_t dy);
int8_t  oct_classify_9pitch(int64_t dx, int64_t dy, int64_t dz);

/* 6. 15-Node 4D Honeycomb Builder & Q32.32 4D Tesseract Router */
int32_t oct_build_15node_honeycomb(ConicalNode64_t out_nodes[15]);
void    oct_route_4d_tesseract_q32(int64_t x, int64_t y, int64_t z, int64_t w, TesseractRoute64_t *out);

/* 7. Remediated Counter-Propagating Discrete Helicoil Standing-Wave Verifier (Zero-Float) */
int32_t oct_verify_helical_standing_wave(uint32_t n_nodes, uint32_t ticks,
                                         int64_t *out_net_momentum_num,
                                         uint64_t *out_standing_energy);

#ifdef __cplusplus
}
#endif
#endif
