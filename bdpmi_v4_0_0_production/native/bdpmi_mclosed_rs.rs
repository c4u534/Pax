//! BDPMI v4.0.0 — Companion `#![no_std]` Rust Zero-FPU C-ABI Kernel
//! Implements 64-byte `#[repr(C, align(64))]` IntrinsicTokenWeight64,
//! GF(2^16) 0x1002D primitive field arithmetic, full 64-bit invertible
//! SplitMix chain (MUL_INV = 0xF1DE83E19937733D), and Q16.16 Wick-Cayley.
//!
//! Compile:
//!   rustc --crate-type cdylib -C opt-level=3 -C target-feature=-sse,-sse2,-avx \
//!         -C panic=abort native/bdpmi_mclosed_rs.rs -o native/libbdpmi_mclosed_rs.so

#![no_std]

use core::panic::PanicInfo;

const GF16_POLY_FULL: u32 = 0x0001_002D;
const GF16_POLY_MASK: u16 = 0x002D;
const MUL_FWD: u64 = 0x9E37_79B9_7F4A_7C15;
const MUL_INV: u64 = 0xF1DE_83E1_9937_733D;

const Q16_ONE: i32 = 65_536;
const Q16_HALF: i128 = 32_768;
const Q16_PI_OVER_6: i32 = 34_315;
const Q16_PI_OVER_2: i32 = 102_944;
const Q16_X_MIN: i32 = 7_282;

#[repr(C, align(64))]
pub struct IntrinsicTokenWeight64 {
    pub base53_id: u64,
    pub reg64: u64,
    pub fwd_hash64: u64,
    pub radial_r2_q16: i32,
    pub tau_wick_q16: i32,
    pub wick_cos_q16: i32,
    pub wick_sin_q16: i32,
    pub base10_metric_bps: i32,
    pub theta_q16: i32,
    pub base3_spin_trit: i16,
    pub gf16_seal: u16,
    pub base2_zone: u8,
    pub base2_parity: u8,
    pub base3_mod9_class: u8,
    pub parcel_id_4d: u8,
    pub som_row: u8,
    pub som_col: u8,
    pub role_code: u8,
    pub reserved: [u8; 5],
}

const _: () = assert!(core::mem::size_of::<IntrinsicTokenWeight64>() == 64);
const _: () = assert!(core::mem::align_of::<IntrinsicTokenWeight64>() == 64);

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[no_mangle]
pub extern "C" fn rust_eh_personality() -> ! {
    loop {}
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_verify_poly_lock(poly_full: u32) -> i32 {
    if poly_full != GF16_POLY_FULL {
        -1
    } else {
        GF16_POLY_MASK as i32
    }
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_gf16_mul(mut a: u16, mut b: u16) -> u16 {
    let mut acc: u16 = 0;
    let mut i = 0;
    while i < 16 {
        if (b & 1) != 0 {
            acc ^= a;
        }
        let carry = a & 0x8000;
        a <<= 1;
        if carry != 0 {
            a ^= GF16_POLY_MASK;
        }
        b >>= 1;
        i += 1;
    }
    acc
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_gf16_pow(mut base: u16, mut exp: u32) -> u16 {
    let mut res: u16 = 1;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = bdpmi_rs_gf16_mul(res, base);
        }
        base = bdpmi_rs_gf16_mul(base, base);
        exp >>= 1;
    }
    res
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_gf16_verify_order(gen: u16) -> i32 {
    if gen == 0 || bdpmi_rs_gf16_pow(gen, 65_535) != 1 {
        return 0;
    }
    let factors: [u32; 4] = [3, 5, 17, 257];
    let mut i = 0;
    while i < 4 {
        if bdpmi_rs_gf16_pow(gen, 65_535 / factors[i]) == 1 {
            return 0;
        }
        i += 1;
    }
    65_535
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_step_fwd_u64(h: u64, payload: u64) -> u64 {
    let m = (h ^ payload).wrapping_mul(MUL_FWD);
    m ^ (m >> 32)
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_step_inv_u64(h: u64, payload: u64) -> u64 {
    let u = h ^ (h >> 32);
    u.wrapping_mul(MUL_INV) ^ payload
}

fn q16_mul(a: i32, b: i32) -> i32 {
    let p = (a as i128) * (b as i128);
    if p >= 0 {
        ((p + Q16_HALF) >> 16) as i32
    } else {
        (-((-p + Q16_HALF) >> 16)) as i32
    }
}

fn q16_div(a: i32, b: i32) -> i32 {
    if b == 0 {
        return 0;
    }
    let num = (a as i128) << 16;
    let abs_num = if num >= 0 { num } else { -num };
    let abs_b = if b >= 0 { b as i128 } else { -(b as i128) };
    let q = (abs_num + (abs_b >> 1)) / abs_b;
    if (num >= 0) == (b > 0) {
        q as i32
    } else {
        (-q) as i32
    }
}

fn q16_sqrt(x_q16: i32) -> i32 {
    if x_q16 <= 0 {
        return 0;
    }
    let n = (x_q16 as u128) << 16;
    let mut x = n;
    let mut y = (x + 1) >> 1;
    while y < x {
        x = y;
        y = (x + n / x) >> 1;
    }
    x as i32
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_wick_cayley_q16(
    x_r2_q16: i32,
    stasis_neighbor: i32,
    out_ptr: *mut i32,
) {
    if out_ptr.is_null() {
        return;
    }
    let scaled = if stasis_neighbor != 0 {
        x_r2_q16 >> 2
    } else {
        x_r2_q16
    };
    let x_eff = if scaled > Q16_X_MIN { scaled } else { Q16_X_MIN };
    let r = q16_sqrt(x_eff);
    let den_r = if r > 1 { r } else { 1 };
    let mut theta = q16_div(Q16_PI_OVER_6, den_r);
    if theta > Q16_PI_OVER_2 {
        theta = Q16_PI_OVER_2;
    }
    let u2 = q16_mul(theta, theta);
    let u3 = q16_mul(u2, theta);
    let c120 = 120 * Q16_ONE;
    let c60u = 60 * theta;
    let c12u2 = 12 * u2;
    let tau = q16_div(c120 - c60u + c12u2 - u3, c120 + c60u + c12u2 + u3);

    let h = theta >> 1;
    let h2 = q16_mul(h, h);
    let t = q16_div(q16_mul(h, 15 * Q16_ONE - h2), 15 * Q16_ONE - 6 * h2);
    let t2 = q16_mul(t, t);
    let den_c = Q16_ONE + t2;
    let c = q16_div(Q16_ONE - t2, den_c);
    let s = q16_div(2 * t, den_c);
    let unit_norm = q16_mul(c, c) + q16_mul(s, s);

    unsafe {
        *out_ptr.add(0) = x_eff;
        *out_ptr.add(1) = r;
        *out_ptr.add(2) = theta;
        *out_ptr.add(3) = tau;
        *out_ptr.add(4) = c;
        *out_ptr.add(5) = s;
        *out_ptr.add(6) = unit_norm;
    }
}

#[no_mangle]
pub extern "C" fn bdpmi_rs_weight64_size() -> i32 {
    core::mem::size_of::<IntrinsicTokenWeight64>() as i32
}
