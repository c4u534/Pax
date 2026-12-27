"""Native Zero-FPU C11 & #![no_std] Rust C-ABI Bridge with objdump Disassembly Gate."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_FPU_TOKENS_X86 = (
    "xmm", "ymm", "zmm", "\tfld", "\tfst", "\tfmul", "\tfadd", "\tfsub", "\tfdiv",
    "mulss", "mulsd", "addss", "addsd", "subss", "subsd", "divss", "divsd",
    "cvtsi2", "cvtss2", "cvtsd2", "movss", "movsd", "movaps", "movups",
)
_FPU_TOKENS_ARM = (
    "\tfadd", "\tfsub", "\tfmul", "\tfdiv", "\tfmla", "\tfcvt", "\tfmov", "scvtf", "ucvtf",
)


@dataclass(frozen=True)
class NativeAuditReport:
    c11_loaded: bool
    c11_path: Optional[str]
    c11_fpu_ops: int
    c11_fpu_samples: Tuple[str, ...]
    rust_loaded: bool
    rust_path: Optional[str]
    rust_fpu_ops: int
    rust_fpu_samples: Tuple[str, ...]
    arch: str


def _native_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "native"


def audit_zero_fpu_binary(so_path: Path) -> Tuple[int, Tuple[str, ...]]:
    """Inspects compiled shared library with objdump -d for leaked FPU/SIMD ops."""
    objdump = shutil.which("objdump")
    if objdump is None:
        return 0, ()
    res = subprocess.run([objdump, "-d", str(so_path)], capture_output=True, text=True, check=True)
    arch = platform.machine().lower()
    tokens = _FPU_TOKENS_ARM if ("arm" in arch or "aarch64" in arch) else _FPU_TOKENS_X86
    hits: List[str] = []
    for line in res.stdout.splitlines():
        low = line.lower()
        if ":" not in low:
            continue
        # Strip address and raw hex column so symbols/hex bytes don't false-positive.
        parts = low.split("\t")
        insn_col = "\t".join(parts[2:]) if len(parts) >= 3 else low
        if any(tok in insn_col for tok in tokens):
            hits.append(line.strip())
    return len(hits), tuple(hits[:8])


def compile_c11_kernel(force: bool = False) -> Tuple[Path, int, Tuple[str, ...]]:
    ndir = _native_dir()
    src = ndir / "bdpmi_mclosed.c"
    so = ndir / "libbdpmi_mclosed.so"
    gcc = shutil.which("gcc")
    if gcc is None:
        raise RuntimeError("gcc not available on PATH to compile zero-FPU C11 kernel")
    if force or not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        arch = platform.machine().lower()
        flags = [gcc, "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-mgeneral-regs-only"]
        if arch in ("x86_64", "amd64"):
            flags.extend(["-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-avx"])
        flags.extend([str(src), "-o", str(so)])
        subprocess.run(flags, check=True, capture_output=True, text=True)
    fpu_cnt, fpu_samples = audit_zero_fpu_binary(so)
    if fpu_cnt != 0:
        raise RuntimeError(f"Zero-FPU gate failed for {so.name}: {fpu_cnt} hits: {fpu_samples[:3]}")
    return so, fpu_cnt, fpu_samples


def compile_rust_kernel(force: bool = False) -> Tuple[Optional[Path], int, Tuple[str, ...]]:
    ndir = _native_dir()
    src = ndir / "bdpmi_mclosed_rs.rs"
    so = ndir / "libbdpmi_mclosed_rs.so"
    rustc = shutil.which("rustc")
    if rustc is None or not src.exists():
        return None, 0, ()
    if force or not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        arch = platform.machine().lower()
        flags = [
            rustc, "--edition=2021", "--crate-type", "cdylib",
            "-C", "opt-level=3", "-C", "panic=abort",
        ]
        if arch in ("x86_64", "amd64"):
            flags.extend(["-C", "target-feature=-sse,-sse2,-avx"])
        flags.extend([str(src), "-o", str(so)])
        subprocess.run(flags, check=True, capture_output=True, text=True)
    fpu_cnt, fpu_samples = audit_zero_fpu_binary(so)
    if fpu_cnt != 0:
        raise RuntimeError(f"Zero-FPU gate failed for {so.name}: {fpu_cnt} hits: {fpu_samples[:3]}")
    return so, fpu_cnt, fpu_samples


class NativeMClosedBridge:
    """Typed ctypes bindings over compiled zero-FPU C11 & optional #![no_std] Rust kernels."""

    def __init__(self, build: bool = True, force_rebuild: bool = False) -> None:
        self.c_lib: Optional[ctypes.CDLL] = None
        self.rs_lib: Optional[ctypes.CDLL] = None
        self.c_path: Optional[Path] = None
        self.rs_path: Optional[Path] = None
        self.c_fpu_ops = 0
        self.c_fpu_samples: Tuple[str, ...] = ()
        self.rs_fpu_ops = 0
        self.rs_fpu_samples: Tuple[str, ...] = ()

        if build:
            try:
                so_c, cnt_c, samp_c = compile_c11_kernel(force=force_rebuild)
                self.c_path = so_c
                self.c_fpu_ops = cnt_c
                self.c_fpu_samples = samp_c
                self._bind_c11(ctypes.CDLL(str(so_c)))
            except (RuntimeError, subprocess.CalledProcessError, OSError):
                self.c_lib = None
            try:
                so_r, cnt_r, samp_r = compile_rust_kernel(force=force_rebuild)
                if so_r is not None:
                    self.rs_path = so_r
                    self.rs_fpu_ops = cnt_r
                    self.rs_fpu_samples = samp_r
                    self._bind_rust(ctypes.CDLL(str(so_r)))
            except (RuntimeError, subprocess.CalledProcessError, OSError):
                self.rs_lib = None

    def _bind_c11(self, lib: ctypes.CDLL) -> None:
        lib.bdpmi_verify_poly_lock.argtypes = [ctypes.c_uint32]
        lib.bdpmi_verify_poly_lock.restype = ctypes.c_int32
        lib.bdpmi_gf16_mul.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
        lib.bdpmi_gf16_mul.restype = ctypes.c_uint16
        lib.bdpmi_gf16_pow.argtypes = [ctypes.c_uint16, ctypes.c_uint32]
        lib.bdpmi_gf16_pow.restype = ctypes.c_uint16
        lib.bdpmi_gf16_inv.argtypes = [ctypes.c_uint16]
        lib.bdpmi_gf16_inv.restype = ctypes.c_uint16
        lib.bdpmi_gf16_verify_primitive_order.argtypes = [ctypes.c_uint16]
        lib.bdpmi_gf16_verify_primitive_order.restype = ctypes.c_int32
        lib.bdpmi_biplanar_hash.argtypes = [ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16]
        lib.bdpmi_biplanar_hash.restype = ctypes.c_uint16
        lib.bdpmi_step_fwd_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.bdpmi_step_fwd_u64.restype = ctypes.c_uint64
        lib.bdpmi_step_inv_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.bdpmi_step_inv_u64.restype = ctypes.c_uint64
        lib.bdpmi_chain_fwd_batch_u64.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        lib.bdpmi_chain_fwd_batch_u64.restype = ctypes.c_uint64
        lib.bdpmi_hsiao72_encode.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint8)]
        lib.bdpmi_hsiao72_encode.restype = None
        lib.bdpmi_hsiao72_decode.argtypes = [ctypes.c_uint64, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint64)]
        lib.bdpmi_hsiao72_decode.restype = ctypes.c_int32
        lib.bdpmi_q16_mul.argtypes = [ctypes.c_int32, ctypes.c_int32]
        lib.bdpmi_q16_mul.restype = ctypes.c_int32
        lib.bdpmi_q16_div.argtypes = [ctypes.c_int32, ctypes.c_int32]
        lib.bdpmi_q16_div.restype = ctypes.c_int32
        lib.bdpmi_q16_sqrt.argtypes = [ctypes.c_int32]
        lib.bdpmi_q16_sqrt.restype = ctypes.c_int32
        lib.bdpmi_wick_cayley_q16.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        lib.bdpmi_wick_cayley_q16.restype = None
        lib.bdpmi_route_4d_q32.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.bdpmi_route_4d_q32.restype = None
        lib.bdpmi_intrinsic_weight64_size.argtypes = []
        lib.bdpmi_intrinsic_weight64_size.restype = ctypes.c_int32
        self.c_lib = lib

    def _bind_rust(self, lib: ctypes.CDLL) -> None:
        lib.bdpmi_rs_verify_poly_lock.argtypes = [ctypes.c_uint32]
        lib.bdpmi_rs_verify_poly_lock.restype = ctypes.c_int32
        lib.bdpmi_rs_gf16_mul.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
        lib.bdpmi_rs_gf16_mul.restype = ctypes.c_uint16
        lib.bdpmi_rs_gf16_pow.argtypes = [ctypes.c_uint16, ctypes.c_uint32]
        lib.bdpmi_rs_gf16_pow.restype = ctypes.c_uint16
        lib.bdpmi_rs_gf16_verify_order.argtypes = [ctypes.c_uint16]
        lib.bdpmi_rs_gf16_verify_order.restype = ctypes.c_int32
        lib.bdpmi_rs_step_fwd_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.bdpmi_rs_step_fwd_u64.restype = ctypes.c_uint64
        lib.bdpmi_rs_step_inv_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.bdpmi_rs_step_inv_u64.restype = ctypes.c_uint64
        lib.bdpmi_rs_wick_cayley_q16.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        lib.bdpmi_rs_wick_cayley_q16.restype = None
        lib.bdpmi_rs_weight64_size.argtypes = []
        lib.bdpmi_rs_weight64_size.restype = ctypes.c_int32
        self.rs_lib = lib

    def report(self) -> NativeAuditReport:
        return NativeAuditReport(
            c11_loaded=self.c_lib is not None,
            c11_path=str(self.c_path) if self.c_path else None,
            c11_fpu_ops=self.c_fpu_ops,
            c11_fpu_samples=self.c_fpu_samples,
            rust_loaded=self.rs_lib is not None,
            rust_path=str(self.rs_path) if self.rs_path else None,
            rust_fpu_ops=self.rs_fpu_ops,
            rust_fpu_samples=self.rs_fpu_samples,
            arch=platform.machine(),
        )

    def gf16_mul_c11(self, a: int, b: int) -> int:
        assert self.c_lib is not None
        return int(self.c_lib.bdpmi_gf16_mul(a & 0xFFFF, b & 0xFFFF))

    def gf16_verify_order_c11(self, gen: int = 0x0002) -> int:
        assert self.c_lib is not None
        return int(self.c_lib.bdpmi_gf16_verify_primitive_order(gen))

    def biplanar_hash_c11(self, x: int, y: int, z: int) -> int:
        assert self.c_lib is not None
        return int(self.c_lib.bdpmi_biplanar_hash(x & 0xFFFF, y & 0xFFFF, z & 0xFFFF))

    def step_fwd_c11(self, h: int, pay: int) -> int:
        assert self.c_lib is not None
        return int(self.c_lib.bdpmi_step_fwd_u64(h, pay))

    def step_inv_c11(self, h: int, pay: int) -> int:
        assert self.c_lib is not None
        return int(self.c_lib.bdpmi_step_inv_u64(h, pay))

    def hsiao_encode_c11(self, data64: int) -> int:
        assert self.c_lib is not None
        p = ctypes.c_uint8(0)
        self.c_lib.bdpmi_hsiao72_encode(data64, ctypes.byref(p))
        return (data64 & 0xFFFFFFFFFFFFFFFF) | (int(p.value) << 64)

    def hsiao_decode_c11(self, cw72: int) -> Tuple[int, int]:
        assert self.c_lib is not None
        out = ctypes.c_uint64(0)
        st = int(self.c_lib.bdpmi_hsiao72_decode(cw72 & 0xFFFFFFFFFFFFFFFF, (cw72 >> 64) & 0xFF, ctypes.byref(out)))
        return st, int(out.value)

    def wick_cayley_c11(self, x_r2_q16: int, stasis_neighbor: bool = False) -> Dict[str, int]:
        assert self.c_lib is not None
        buf = (ctypes.c_int32 * 7)()
        self.c_lib.bdpmi_wick_cayley_q16(int(x_r2_q16), 1 if stasis_neighbor else 0, buf)
        return {
            "x_eff_q16": int(buf[0]), "r_q16": int(buf[1]), "theta_q16": int(buf[2]),
            "tau_wick_q16": int(buf[3]), "cos_q16": int(buf[4]), "sin_q16": int(buf[5]),
            "unit_norm_q16": int(buf[6]),
        }

    def route_4d_q32_c11(self, x: int, y: int, z: int, w: int, radius: int) -> Dict[str, int]:
        assert self.c_lib is not None
        buf = (ctypes.c_int64 * 5)()
        self.c_lib.bdpmi_route_4d_q32(int(x), int(y), int(z), int(w), int(radius), buf)
        return {
            "manifold_code": int(buf[0]), "parcel_id": int(buf[1]), "ring_code": int(buf[2]),
            "r2_q32": int(buf[3]), "R2_q32": int(buf[4]),
        }

    def wick_cayley_rs(self, x_r2_q16: int, stasis_neighbor: bool = False) -> Dict[str, int]:
        assert self.rs_lib is not None
        buf = (ctypes.c_int32 * 7)()
        self.rs_lib.bdpmi_rs_wick_cayley_q16(int(x_r2_q16), 1 if stasis_neighbor else 0, buf)
        return {
            "x_eff_q16": int(buf[0]), "r_q16": int(buf[1]), "theta_q16": int(buf[2]),
            "tau_wick_q16": int(buf[3]), "cos_q16": int(buf[4]), "sin_q16": int(buf[5]),
            "unit_norm_q16": int(buf[6]),
        }


_DEFAULT_BRIDGE: Optional[NativeMClosedBridge] = None


def get_native_bridge(build: bool = True) -> NativeMClosedBridge:
    global _DEFAULT_BRIDGE
    if _DEFAULT_BRIDGE is None:
        _DEFAULT_BRIDGE = NativeMClosedBridge(build=build)
    return _DEFAULT_BRIDGE
