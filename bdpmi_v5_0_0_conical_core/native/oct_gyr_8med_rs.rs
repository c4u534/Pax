#![no_std]
//! OCT-GYR-8MED-4DH-v5.0 — Zero-Float `#![no_std]` Rust + WASM32 Core Kernel
//! Bit-exact mirror of `oct_gyr_8med_sp4q.c` (strict integer/rational only, zero heap).

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

#[cfg(not(target_arch = "wasm32"))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn rust_eh_personality() -> ! {
    loop {}
}

pub const OCT_GF16_POLY_CANONICAL: u32 = 0x1002D;
pub const OCT_GF16_POLY_LEGACY: u32 = 0x1002B;
pub const OCT_ANCHOR_U16: u16 = 0x78E8;
pub const OCT_MUL_FWD_U64: u64 = 0x9E3779B97F4A7C15;
pub const OCT_MUL_INV_U64: u64 = 0xF1DE83E19937733D;

#[repr(C)]
#[derive(Copy, Clone, Eq, PartialEq)]
pub struct DyadicSqrt2 { pub a: i64, pub b: i64, pub k: u32, pub _pad: u32 }

#[repr(C)]
#[derive(Copy, Clone, Eq, PartialEq)]
pub struct Rat64 { pub p: i64, pub q: i64 }

#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct ConicalNode64 {
    pub node_id: i32,
    pub coord_4d: [i8; 4],
    pub coupling_mode: u8,
    pub belnap_rail: u8,
    pub gf16_tag: u16,
    pub pitch_q16: u32,
    pub secded_data: u64,
    pub secded_ecc: u8,
    pub wind16: u8,
    pub pitch9: i8,
    pub status_flags: u8,
    pub fnv1a_32: u32,
    pub helical_phase_q: i64,
    pub _reserved: [u8; 24],
}

const _: [(); 64] = [(); core::mem::size_of::<ConicalNode64>()];

#[inline]
fn inv_xorshift_r(y: u64, s: u32) -> u64 {
    let mut x = y;
    let mut i = s;
    while i < 64 {
        x ^= y >> i;
        i += s;
    }
    x
}

#[no_mangle]
pub extern "C" fn wasm_mix64_fwd(x: u64) -> u64 {
    let mut y = x ^ (x >> 30);
    y = y.wrapping_mul(OCT_MUL_FWD_U64);
    y ^ (y >> 27)
}

#[no_mangle]
pub extern "C" fn wasm_mix64_inv(y: u64) -> u64 {
    let mut t = inv_xorshift_r(y, 27);
    t = t.wrapping_mul(OCT_MUL_INV_U64);
    inv_xorshift_r(t, 30)
}

#[inline]
fn i128_gcd(mut a: i128, mut b: i128) -> i128 {
    if a < 0 { a = -a; }
    if b < 0 { b = -b; }
    while b != 0 { let t = a % b; a = b; b = t; }
    if a == 0 { 1 } else { a }
}

impl DyadicSqrt2 {
    pub fn norm(mut a: i64, mut b: i64, mut k: u32) -> Self {
        while k > 0 && (a & 1) == 0 && (b & 1) == 0 { a >>= 1; b >>= 1; k -= 1; }
        if a == 0 && b == 0 { k = 0; }
        Self { a, b, k, _pad: 0 }
    }
    pub fn add(self, o: Self) -> Self {
        let km = if self.k > o.k { self.k } else { o.k };
        let (s1, s2) = (km - self.k, km - o.k);
        Self::norm((((self.a as i128) << s1) + ((o.a as i128) << s2)) as i64,
                   (((self.b as i128) << s1) + ((o.b as i128) << s2)) as i64, km)
    }
    pub fn sub(self, o: Self) -> Self {
        let km = if self.k > o.k { self.k } else { o.k };
        let (s1, s2) = (km - self.k, km - o.k);
        Self::norm((((self.a as i128) << s1) - ((o.a as i128) << s2)) as i64,
                   (((self.b as i128) << s1) - ((o.b as i128) << s2)) as i64, km)
    }
    pub fn mul(self, o: Self) -> Self {
        let mut na = (self.a as i128) * (o.a as i128) + 2 * (self.b as i128) * (o.b as i128);
        let mut nb = (self.a as i128) * (o.b as i128) + (self.b as i128) * (o.a as i128);
        let mut nk = self.k + o.k;
        while nk > 0 && (na & 1) == 0 && (nb & 1) == 0 { na >>= 1; nb >>= 1; nk -= 1; }
        Self::norm(na as i64, nb as i64, nk)
    }
}

impl Rat64 {
    pub fn from_i128(mut p: i128, mut q: i128) -> Self {
        if q == 0 { return Self { p: 0, q: 0 }; }
        if q < 0 { p = -p; q = -q; }
        let g = i128_gcd(p, q);
        Self { p: (p / g) as i64, q: (q / g) as i64 }
    }
    pub fn add(self, o: Self) -> Self {
        Self::from_i128((self.p as i128) * (o.q as i128) + (o.p as i128) * (self.q as i128), (self.q as i128) * (o.q as i128))
    }
    pub fn mul(self, o: Self) -> Self {
        Self::from_i128((self.p as i128) * (o.p as i128), (self.q as i128) * (o.q as i128))
    }
}

#[no_mangle]
pub extern "C" fn wasm_verify_8_median_closure() -> i32 {
    let inv_s2 = DyadicSqrt2::norm(0, 1, 1);
    let (mut vx, mut vy) = (DyadicSqrt2::norm(1, 0, 0), DyadicSqrt2::norm(0, 0, 0));
    let (mut sx, mut sy) = (DyadicSqrt2::norm(0, 0, 0), DyadicSqrt2::norm(0, 0, 0));
    let mut i = 0;
    while i < 8 {
        sx = sx.add(vx); sy = sy.add(vy);
        let nx = inv_s2.mul(vx).sub(inv_s2.mul(vy));
        let ny = inv_s2.mul(vx).add(inv_s2.mul(vy));
        vx = nx; vy = ny; i += 1;
    }
    if vx.a == 1 && vx.b == 0 && vx.k == 0 && vy.a == 0 && vy.b == 0 && sx.a == 0 && sx.b == 0 && sy.a == 0 && sy.b == 0 { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn wasm_verify_sp4q_coupler(kp: i64, kq: i64) -> i32 {
    if kq == 0 { return 0; }
    let (p2, q2) = ((kp as i128) * (kp as i128), (kq as i128) * (kq as i128));
    let den = q2 + p2;
    let c = Rat64::from_i128(q2 - p2, den);
    let s = Rat64::from_i128(2 * (kp as i128) * (kq as i128), den);
    let norm2 = c.mul(c).add(s.mul(s));
    if norm2.p == 1 && norm2.q == 1 { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn wasm_gf16_mul(a: u16, b: u16, poly: u32) -> u16 {
    let (mut res, mut x, mut y, mut i) = (0u32, a as u32, b as u32, 0);
    while i < 16 {
        if (y & 1) != 0 { res ^= x; }
        x <<= 1;
        if (x & 0x10000) != 0 { x ^= poly; }
        y >>= 1; i += 1;
    }
    (res & 0xFFFF) as u16
}

#[no_mangle]
pub extern "C" fn wasm_gf16_inv(a: u16, poly: u32) -> u16 {
    if a == 0 { return 0; }
    let (mut res, mut base, mut exp) = (1u16, a, 65534u32);
    while exp > 0 {
        if (exp & 1) != 0 { res = wasm_gf16_mul(res, base, poly); }
        base = wasm_gf16_mul(base, base, poly);
        exp >>= 1;
    }
    res
}

#[inline]
fn nswap16(m: u16) -> u16 { ((m & 0x000F) << 12) | (m & 0x0FF0) | ((m >> 12) & 0x000F) }

#[no_mangle]
pub extern "C" fn wasm_gf16_nli_fwd(state: u16, key: u16) -> u16 {
    wasm_gf16_mul(nswap16(state ^ key).rotate_left(3), key | 1, OCT_GF16_POLY_CANONICAL)
}

#[no_mangle]
pub extern "C" fn wasm_gf16_nli_inv(cipher: u16, key: u16) -> u16 {
    let k_inv = wasm_gf16_inv(key | 1, OCT_GF16_POLY_CANONICAL);
    let unmul = wasm_gf16_mul(cipher, k_inv, OCT_GF16_POLY_CANONICAL);
    nswap16(unmul.rotate_right(3)) ^ key
}

#[no_mangle]
pub extern "C" fn wasm_run_full_self_audit() -> i32 {
    if wasm_verify_8_median_closure() != 1 { return -1; }
    if wasm_verify_sp4q_coupler(1, 2) != 1 { return -2; }
    if wasm_verify_sp4q_coupler(13, 31) != 1 { return -3; }
    if wasm_mix64_inv(wasm_mix64_fwd(0xDEADBEEF_CAFEBABE)) != 0xDEADBEEF_CAFEBABE { return -5; }
    let mut x: u32 = 0;
    while x < 65536 {
        let c = wasm_gf16_nli_fwd(x as u16, OCT_ANCHOR_U16);
        if wasm_gf16_nli_inv(c, OCT_ANCHOR_U16) != x as u16 { return -4; }
        x += 1;
    }
    1
}
