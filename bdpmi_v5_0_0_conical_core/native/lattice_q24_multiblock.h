#ifndef LATTICE_Q24_MULTIBLOCK_H
#define LATTICE_Q24_MULTIBLOCK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LAT_MICRO_DIM     16
#define LAT_SUPER_BLOCKS  4      /* 4 x 16D = 64D super-block for 1/8-scale sharing */
#define LAT_MAX_BLOCKS    256    /* 256 x 16D = 4096D frontier LLM embedding ceiling */
#define LAT_MAX_DIM       4096
#define LAT_TARGET_DIM    16     /* Deterministic lattice semantic manifold dimension */
#define LAT_MAX_ANCHORS   64     /* Dual-Kernel N x N Ridge-Gram anchor limit */
#define LAT_Q24_SHIFT     24
#define LAT_Q24_ONE       (1LL << 24) /* 16,777,216 */

typedef enum {
    LAT_TIER_2BIT_QUAT = 0,  /* 4B payload + 1B scale = 5B  (12.80x vs FP32) */
    LAT_TIER_4BIT_E2M1 = 1,  /* 8B payload + 1B scale = 9B  ( 7.11x vs FP32) */
    LAT_TIER_8BIT_INT8 = 2   /* 16B payload + 1B scale = 17B (3.76x vs FP32) */
} lat_comp_tier_t;

typedef enum {
    LAT_CEIL_6_OVER_6 = 0,   /* Standard NVFP4 ceiling (max_abs / 6)          */
    LAT_CEIL_3_OVER_4 = 1,   /* Nested 3/4 ceiling (4.5/6 = max_abs * 2 / 9)  */
    LAT_CEIL_4_OVER_6 = 2,   /* Damped 4/6 ceiling (2/3   = max_abs / 4)      */
    LAT_CEIL_EIGHTH   = 3    /* 1/8-scale dyadic sub-step refinement          */
} lat_ceiling_mode_t;

/* 32-byte exact C-ABI compressed 16D micro-block. */
typedef struct {
    uint8_t payload[16];     /* 2b: 4B, 4b E2M1: 8B, 8b INT8: 16B             */
    int32_t block_scale_q24; /* Exact positive Q24 micro-block scale          */
    int32_t cos2_q24;        /* Verified micro-block cos^2 in Q24 [0..2^24]   */
    uint8_t tier;            /* lat_comp_tier_t                               */
    uint8_t ceiling_mode;    /* lat_ceiling_mode_t (6/6, 3/4, 4/6, 1/8)       */
    uint8_t eighth_step;     /* 1..8 dyadic 1/8-scale step inside super-block */
    uint8_t hadamard_rot;    /* 1 if unimodular H_16/4 pre-rotation applied   */
    uint8_t packed_bytes;    /* Unshared wire bytes: 5, 9, or 17              */
    uint8_t _pad[3];
} lat_mb_block_t;

/* Summary telemetry for a variable-dimension multi-block vector (dim <= 4096). */
typedef struct {
    int32_t  dim;                  /* Vector dimension (multiple of 16, <= 4096) */
    int32_t  num_blocks;           /* dim / 16 (<= 256)                          */
    int32_t  global_cos2_q24;      /* Full-vector reconstruction cos^2 in Q24    */
    int32_t  cos2_at_3_over_4_q24; /* Reconstruction cos^2 on nested 3/4 prefix  */
    int32_t  cos2_eighths_q24[8];  /* Progressive cos^2 at 1/8, 2/8, ..., 8/8    */
    uint32_t total_packed_bytes;   /* Sum of unshared micro-block wire bytes     */
    uint32_t superblock_shared_bytes; /* Wire bytes with 64D 1/8-scale sharing   */
    uint32_t count_tier_2b;
    uint32_t count_tier_4b;
    uint32_t count_tier_8b;
    uint32_t count_ceil_66;
    uint32_t count_ceil_34;
    uint32_t count_ceil_46;
    uint32_t count_ceil_eighth;
    int32_t  ok;
} lat_mb_summary_t;

typedef struct {
    int32_t cos2_q24;
    int32_t drift_sq_q24;
    int32_t dot_sign;
    int32_t aligned;
} lat_xref_result_t;

_Static_assert(sizeof(lat_mb_block_t) == 32, "lat_mb_block_t must be 32 bytes");
_Static_assert(sizeof(lat_xref_result_t) == 16, "lat_xref_result_t must be 16 bytes");
_Static_assert(sizeof(lat_mb_summary_t) == 88, "lat_mb_summary_t must be 88 bytes");

/* Core 16D & Variable-Dimension Operations */
void lat_hadamard16_q24(const int32_t in_vec[LAT_MICRO_DIM], int32_t out_vec[LAT_MICRO_DIM]);

int lat_mb_cos2_drift_q24(
    int32_t dim, const int32_t *a, const int32_t *b,
    int32_t drift_threshold_q24, lat_xref_result_t *out);

/* Single-pass progressive cos^2 across all 8 nested 1/8-scale strata (1/8 .. 6/8[=3/4] .. 8/8). */
int lat_mb_progressive_cos2_q24(
    int32_t dim, const int32_t *a, const int32_t *b,
    int32_t cos2_eighths_out[8]);

/* 16D micro-block compress/decompress with tri-ceiling (6/6, 3/4, 4/6) + 1/8-scale refinement. */
int lat_micro_compress_tier(
    const int32_t vec_q24[LAT_MICRO_DIM], uint8_t tier, uint8_t use_hadamard,
    int32_t super_max_q24, lat_mb_block_t *out);
int lat_micro_decompress(const lat_mb_block_t *blk, int32_t vec_out_q24[LAT_MICRO_DIM]);

/* Variable-dimension multi-block adaptive compressor (dim = 16..4096, multiple of 16):
 *   - Uses 3/4 nesting: first 3/4 of blocks enforce min_cos2_core_q24;
 *     outer 1/4 tail blocks enforce min_cos2_tail_q24 (allowing tighter 2b/4b tail).
 *   - Inside every 64D super-block (4x16D), snaps/records exact 1/8-scale step (1..8).
 *   - Caller supplies blocks_out[dim/16] and scratch recon_out[dim] (or NULL). */
int lat_mb_compress_adaptive(
    int32_t dim, const int32_t *vec_q24,
    int32_t min_cos2_core_q24, int32_t min_cos2_tail_q24,
    uint8_t use_hadamard,
    lat_mb_block_t *blocks_out,
    int32_t *recon_out_opt,
    lat_mb_summary_t *summary_out);

int lat_mb_decompress_all(
    int32_t dim, const lat_mb_block_t *blocks, int32_t *vec_out_q24);

/* Exact Dual-Kernel Ridge-Gram Solver for arbitrary dim <= 4096 -> 16D!
 *   W (dim x 16) = X^T * (X * X^T + lambda * I_N)^(-1) * Y
 *   X_q24: n_anchors * dim; Y_q24: n_anchors * 16; W_out_q24: dim * 16. */
int lat_dual_ridge_fit_q24(
    int32_t n_anchors, int32_t dim, int32_t lambda_q24,
    const int32_t *X_q24, const int32_t *Y_q24,
    int32_t *W_out_q24);

int lat_mb_project_to_16d_q24(
    int32_t dim, const int32_t *x_q24, const int32_t *W_q24,
    int32_t y_out_q24[LAT_TARGET_DIM]);

/* Freestanding zero-I/O self-test including full 4096D multi-block & Dual Ridge test. */
uint32_t lat_mb_run_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* LATTICE_Q24_MULTIBLOCK_H */
