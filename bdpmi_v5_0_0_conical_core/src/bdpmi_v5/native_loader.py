"""Content-addressed auto-compiler, ctypes loader, and zero-FPU verifier for BDPMI v5 native kernels."""

from __future__ import annotations

import ctypes
import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

FPU_RE = re.compile(
    r"\b(xmm\d+|ymm\d+|zmm\d+|fld\w*|fst\w*|fadd\w*|fsub\w*|fmul\w*|fdiv\w*|cvt\w*|movss|movsd|movaps|movups)\b",
    re.IGNORECASE,
)

Q24 = 1 << 24


class DyadicSqrt2C(ctypes.Structure):
    _fields_ = [
        ("a", ctypes.c_int64),
        ("b", ctypes.c_int64),
        ("k", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class Rat64C(ctypes.Structure):
    _fields_ = [("p", ctypes.c_int64), ("q", ctypes.c_int64)]


class ConicalNode64C(ctypes.Structure):
    _fields_ = [
        ("node_id", ctypes.c_int32),
        ("coord_4d", ctypes.c_int8 * 4),
        ("coupling_mode", ctypes.c_uint8),
        ("belnap_rail", ctypes.c_uint8),
        ("gf16_tag", ctypes.c_uint16),
        ("pitch_q16", ctypes.c_uint32),
        ("secded_data", ctypes.c_uint64),
        ("secded_ecc", ctypes.c_uint8),
        ("wind16", ctypes.c_uint8),
        ("pitch9", ctypes.c_int8),
        ("status_flags", ctypes.c_uint8),
        ("fnv1a_32", ctypes.c_uint32),
        ("helical_phase_q", ctypes.c_int64),
        ("_reserved", ctypes.c_uint8 * 24),
    ]


class TesseractRoute64C(ctypes.Structure):
    _fields_ = [
        ("x_q32", ctypes.c_int64),
        ("y_q32", ctypes.c_int64),
        ("z_q32", ctypes.c_int64),
        ("w_q32", ctypes.c_int64),
        ("r2_hi", ctypes.c_uint64),
        ("r2_lo", ctypes.c_uint64),
        ("parcel_id", ctypes.c_uint8),
        ("ring_layer", ctypes.c_uint8),
        ("orthant_16", ctypes.c_uint8),
        ("belnap_neutral", ctypes.c_uint8),
        ("fnv1a_32", ctypes.c_uint32),
        ("_reserved", ctypes.c_uint8 * 8),
    ]


class LatMbBlockC(ctypes.Structure):
    _fields_ = [
        ("payload", ctypes.c_uint8 * 16),
        ("block_scale_q24", ctypes.c_int32),
        ("cos2_q24", ctypes.c_int32),
        ("tier", ctypes.c_uint8),
        ("ceiling_mode", ctypes.c_uint8),
        ("eighth_step", ctypes.c_uint8),
        ("hadamard_rot", ctypes.c_uint8),
        ("packed_bytes", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class LatMbSummaryC(ctypes.Structure):
    _fields_ = [
        ("dim", ctypes.c_int32),
        ("num_blocks", ctypes.c_int32),
        ("global_cos2_q24", ctypes.c_int32),
        ("cos2_at_3_over_4_q24", ctypes.c_int32),
        ("cos2_eighths_q24", ctypes.c_int32 * 8),
        ("total_packed_bytes", ctypes.c_uint32),
        ("superblock_shared_bytes", ctypes.c_uint32),
        ("count_tier_2b", ctypes.c_uint32),
        ("count_tier_4b", ctypes.c_uint32),
        ("count_tier_8b", ctypes.c_uint32),
        ("count_ceil_66", ctypes.c_uint32),
        ("count_ceil_34", ctypes.c_uint32),
        ("count_ceil_46", ctypes.c_uint32),
        ("count_ceil_eighth", ctypes.c_uint32),
        ("ok", ctypes.c_int32),
    ]


class LatXrefResultC(ctypes.Structure):
    _fields_ = [
        ("cos2_q24", ctypes.c_int32),
        ("drift_sq_q24", ctypes.c_int32),
        ("dot_sign", ctypes.c_int32),
        ("aligned", ctypes.c_int32),
    ]


class VocalCmdV6C(ctypes.Structure):
    _fields_ = [
        ("f1_hz", ctypes.c_float),
        ("f2_hz", ctypes.c_float),
        ("f3_hz", ctypes.c_float),
        ("bw1_hz", ctypes.c_float),
        ("bw2_hz", ctypes.c_float),
        ("bw3_hz", ctypes.c_float),
        ("f0_hz", ctypes.c_float),
        ("psub_pa", ctypes.c_float),
        ("fric_fc_hz", ctypes.c_float),
        ("fric_bw_hz", ctypes.c_float),
        ("fric_gain", ctypes.c_float),
        ("nasal_z_hz", ctypes.c_float),
        ("velum", ctypes.c_float),
        ("dur_ms", ctypes.c_float),
        ("voiced", ctypes.c_uint8),
        ("manner", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


assert ctypes.sizeof(ConicalNode64C) == 64
assert ctypes.sizeof(TesseractRoute64C) == 64
assert ctypes.sizeof(LatMbBlockC) == 32
assert ctypes.sizeof(LatMbSummaryC) == 88
assert ctypes.sizeof(LatXrefResultC) == 16


def default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _file_sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def check_zero_fpu_binary(binary_path: Path) -> int:
    dis = subprocess.run(
        ["objdump", "-d", str(binary_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    hits = [ln.strip() for ln in dis.splitlines() if FPU_RE.search(ln)]
    if hits:
        raise RuntimeError(f"FPU/SIMD contamination in {binary_path.name}: {hits[:5]}")
    return len(dis.splitlines())


def check_zero_undef_symbols(obj_path: Path) -> None:
    undef = subprocess.run(
        ["nm", "-u", str(obj_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if undef:
        raise RuntimeError(f"Undefined symbols in freestanding object {obj_path.name}: {undef}")


@dataclass
class NativeBundle:
    root: Path
    build_dir: Path
    oct_so: Path
    q24_obj: Path
    q24_so: Path
    rs_so: Path
    rs_wasm: Optional[Path]
    voc_so: Path
    oct_lib: ctypes.CDLL
    q24_lib: ctypes.CDLL
    rs_lib: ctypes.CDLL
    voc_lib: ctypes.CDLL
    fpu_audit: Dict[str, int]
    disasm_lines: Dict[str, int]


def _bind_oct_lib(lib: ctypes.CDLL) -> None:
    lib.oct_mix64_fwd.argtypes = [ctypes.c_uint64]
    lib.oct_mix64_fwd.restype = ctypes.c_uint64
    lib.oct_mix64_inv.argtypes = [ctypes.c_uint64]
    lib.oct_mix64_inv.restype = ctypes.c_uint64
    lib.oct_base53_encode.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.oct_base53_encode.restype = ctypes.c_uint64
    lib.oct_base53_decode.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t]
    lib.oct_base53_decode.restype = ctypes.c_size_t
    lib.oct_verify_8_median_closure.argtypes = [ctypes.POINTER(DyadicSqrt2C), ctypes.POINTER(DyadicSqrt2C)]
    lib.oct_verify_8_median_closure.restype = ctypes.c_int32
    lib.oct_sp4q_verify_coupler.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(Rat64C), ctypes.POINTER(Rat64C)]
    lib.oct_sp4q_verify_coupler.restype = ctypes.c_int32
    lib.oct_sp4q_apply_state.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(Rat64C), ctypes.POINTER(Rat64C)]
    lib.oct_sp4q_apply_state.restype = ctypes.c_int32
    lib.oct_sp8q_verify_metriplectic.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(Rat64C), ctypes.POINTER(Rat64C),
    ]
    lib.oct_sp8q_verify_metriplectic.restype = ctypes.c_int32
    lib.oct_gf16_nli_fwd.argtypes = [ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32]
    lib.oct_gf16_nli_fwd.restype = ctypes.c_uint16
    lib.oct_gf16_nli_inv.argtypes = [ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32]
    lib.oct_gf16_nli_inv.restype = ctypes.c_uint16
    lib.oct_gf16_verify_full_bijection.argtypes = [ctypes.c_uint16, ctypes.c_uint32]
    lib.oct_gf16_verify_full_bijection.restype = ctypes.c_int32
    lib.oct_hsiao72_encode.argtypes = [ctypes.c_uint64]
    lib.oct_hsiao72_encode.restype = ctypes.c_uint8
    lib.oct_hsiao72_decode_heal.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8)]
    lib.oct_hsiao72_decode_heal.restype = ctypes.c_int32
    lib.oct_secded72_encode.argtypes = [ctypes.c_uint64]
    lib.oct_secded72_encode.restype = ctypes.c_uint8
    lib.oct_secded72_decode.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8)]
    lib.oct_secded72_decode.restype = ctypes.c_int32
    lib.oct_secded72_selftest.argtypes = [ctypes.c_uint64]
    lib.oct_secded72_selftest.restype = ctypes.c_int32
    lib.oct_belnap_from_pair.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.oct_belnap_from_pair.restype = ctypes.c_uint8
    lib.oct_classify_16wind.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.oct_classify_16wind.restype = ctypes.c_uint8
    lib.oct_classify_9pitch.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.oct_classify_9pitch.restype = ctypes.c_int8
    lib.oct_build_15node_honeycomb.argtypes = [ctypes.POINTER(ConicalNode64C)]
    lib.oct_build_15node_honeycomb.restype = ctypes.c_int32
    lib.oct_route_4d_tesseract_q32.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(TesseractRoute64C),
    ]
    lib.oct_route_4d_tesseract_q32.restype = None
    lib.oct_verify_helical_standing_wave.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.oct_verify_helical_standing_wave.restype = ctypes.c_int32


def _bind_q24_lib(lib: ctypes.CDLL) -> None:
    lib.lat_mb_run_self_test.argtypes = []
    lib.lat_mb_run_self_test.restype = ctypes.c_uint32
    lib.lat_mb_cos2_drift_q24.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.POINTER(LatXrefResultC),
    ]
    lib.lat_mb_cos2_drift_q24.restype = ctypes.c_int
    lib.lat_mb_progressive_cos2_q24.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.lat_mb_progressive_cos2_q24.restype = ctypes.c_int
    lib.lat_mb_compress_adaptive.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint8,
        ctypes.POINTER(LatMbBlockC), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(LatMbSummaryC),
    ]
    lib.lat_mb_compress_adaptive.restype = ctypes.c_int
    lib.lat_mb_decompress_all.argtypes = [
        ctypes.c_int32, ctypes.POINTER(LatMbBlockC), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.lat_mb_decompress_all.restype = ctypes.c_int
    lib.lat_dual_ridge_fit_q24.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.lat_dual_ridge_fit_q24.restype = ctypes.c_int
    lib.lat_mb_project_to_16d_q24.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.lat_mb_project_to_16d_q24.restype = ctypes.c_int


def _bind_rs_lib(lib: ctypes.CDLL) -> None:
    lib.wasm_mix64_fwd.argtypes = [ctypes.c_uint64]
    lib.wasm_mix64_fwd.restype = ctypes.c_uint64
    lib.wasm_mix64_inv.argtypes = [ctypes.c_uint64]
    lib.wasm_mix64_inv.restype = ctypes.c_uint64
    lib.wasm_verify_8_median_closure.argtypes = []
    lib.wasm_verify_8_median_closure.restype = ctypes.c_int32
    lib.wasm_verify_sp4q_coupler.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.wasm_verify_sp4q_coupler.restype = ctypes.c_int32
    lib.wasm_gf16_nli_fwd.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
    lib.wasm_gf16_nli_fwd.restype = ctypes.c_uint16
    lib.wasm_gf16_nli_inv.argtypes = [ctypes.c_uint16, ctypes.c_uint16]
    lib.wasm_gf16_nli_inv.restype = ctypes.c_uint16
    lib.wasm_run_full_self_audit.argtypes = []
    lib.wasm_run_full_self_audit.restype = ctypes.c_int32


def _bind_voc_lib(lib: ctypes.CDLL) -> None:
    lib.kl44_verify_double_buffer_delay.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.kl44_verify_double_buffer_delay.restype = None
    lib.avs_v6_synth_stream.argtypes = [
        ctypes.POINTER(VocalCmdV6C), ctypes.c_uint32, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.avs_v6_synth_stream.restype = ctypes.c_int32


_CACHED_BUNDLE: Optional[NativeBundle] = None


def load_native_bundle(root: Optional[Path] = None, force_rebuild: bool = False) -> NativeBundle:
    global _CACHED_BUNDLE
    resolved_root = Path(root).resolve() if root is not None else default_root()
    if _CACHED_BUNDLE is not None and not force_rebuild and _CACHED_BUNDLE.root == resolved_root:
        return _CACHED_BUNDLE

    nat = resolved_root / "native"
    bld = resolved_root / "build"
    bld.mkdir(parents=True, exist_ok=True)

    oct_c = nat / "oct_gyr_8med_sp4q.c"
    oct_h = nat / "oct_gyr_8med_sp4q.h"
    q24_c = nat / "lattice_q24_multiblock.c"
    q24_h = nat / "lattice_q24_multiblock.h"
    rs_src = nat / "oct_gyr_8med_rs.rs"
    voc_c = nat / "vocal_tract_v7_eco.c"

    oct_tag = hashlib.sha256(oct_c.read_bytes() + oct_h.read_bytes()).hexdigest()[:12]
    q24_tag = hashlib.sha256(q24_c.read_bytes() + q24_h.read_bytes()).hexdigest()[:12]
    rs_tag = _file_sha12(rs_src)
    voc_tag = _file_sha12(voc_c)

    oct_so = bld / f"liboct_gyr_8med_sp4q_{oct_tag}.so"
    q24_obj = bld / f"lattice_q24_multiblock_{q24_tag}.o"
    q24_so = bld / f"liblattice_q24_mb_{q24_tag}.so"
    rs_so = bld / f"liboct_gyr_8med_rs_{rs_tag}.so"
    rs_wasm = bld / f"oct_gyr_8med_{rs_tag}.wasm"
    voc_so = bld / f"libvocal_v7_eco_{voc_tag}.so"

    if force_rebuild or not oct_so.exists():
        subprocess.run([
            "gcc", "-std=c11", "-O2", "-fPIC", "-shared",
            "-mgeneral-regs-only", "-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-avx", "-mno-80387",
            "-Wall", "-Wextra", "-Werror",
            str(oct_c), "-o", str(oct_so),
        ], check=True)

    if force_rebuild or not q24_so.exists() or not q24_obj.exists():
        subprocess.run([
            "gcc", "-std=c11", "-O2", "-ffreestanding", "-nostdlib", "-fno-builtin",
            "-mgeneral-regs-only", "-mno-sse", "-mno-sse2", "-mno-mmx", "-mno-avx", "-mno-80387",
            "-Wall", "-Wextra", "-Werror", "-fPIC",
            "-c", str(q24_c), "-o", str(q24_obj),
        ], check=True)
        check_zero_undef_symbols(q24_obj)
        subprocess.run(["gcc", "-shared", "-nostdlib", str(q24_obj), "-o", str(q24_so)], check=True)

    if force_rebuild or not rs_so.exists():
        subprocess.run([
            "rustc", "--edition", "2021", "-O", "--crate-type", "cdylib",
            "-C", "panic=abort", "-C", "target-feature=-sse,-sse2,-avx,-avx2",
            str(rs_src), "-o", str(rs_so),
        ], check=True)

    wasm_out: Optional[Path] = None
    try:
        if force_rebuild or not rs_wasm.exists():
            subprocess.run([
                "rustc", "--edition", "2021", "-O", "--target", "wasm32-unknown-unknown",
                "--crate-type", "cdylib", "-C", "panic=abort",
                str(rs_src), "-o", str(rs_wasm),
            ], check=True)
        if rs_wasm.exists() and rs_wasm.read_bytes()[:8] == b"\x00asm\x01\x00\x00\x00":
            wasm_out = rs_wasm
    except (FileNotFoundError, subprocess.CalledProcessError):
        wasm_out = None

    if force_rebuild or not voc_so.exists():
        subprocess.run([
            "gcc", "-std=c11", "-O3", "-fPIC", "-shared",
            str(voc_c), "-o", str(voc_so), "-lm",
        ], check=True)

    disasm_lines: Dict[str, int] = {
        oct_so.name: check_zero_fpu_binary(oct_so),
        q24_obj.name: check_zero_fpu_binary(q24_obj),
        q24_so.name: check_zero_fpu_binary(q24_so),
        rs_so.name: check_zero_fpu_binary(rs_so),
    }
    check_zero_undef_symbols(q24_obj)
    fpu_audit: Dict[str, int] = {k: 0 for k in disasm_lines}

    oct_lib = ctypes.CDLL(str(oct_so.resolve()))
    q24_lib = ctypes.CDLL(str(q24_so.resolve()))
    rs_lib = ctypes.CDLL(str(rs_so.resolve()))
    voc_lib = ctypes.CDLL(str(voc_so.resolve()))
    _bind_oct_lib(oct_lib)
    _bind_q24_lib(q24_lib)
    _bind_rs_lib(rs_lib)
    _bind_voc_lib(voc_lib)

    bundle = NativeBundle(
        root=resolved_root,
        build_dir=bld,
        oct_so=oct_so,
        q24_obj=q24_obj,
        q24_so=q24_so,
        rs_so=rs_so,
        rs_wasm=wasm_out,
        voc_so=voc_so,
        oct_lib=oct_lib,
        q24_lib=q24_lib,
        rs_lib=rs_lib,
        voc_lib=voc_lib,
        fpu_audit=fpu_audit,
        disasm_lines=disasm_lines,
    )
    if root is None:
        _CACHED_BUNDLE = bundle
    return bundle


def verify_native_zero_fpu(bundle: Optional[NativeBundle] = None) -> Dict[str, object]:
    b = bundle or load_native_bundle()
    oct_ok = int(b.oct_lib.oct_verify_8_median_closure(None, None)) == 1
    sp4_ok = int(b.oct_lib.oct_sp4q_verify_coupler(1, 2, None, None)) == 1
    sp8_ok = int(b.oct_lib.oct_sp8q_verify_metriplectic(3, 5, 1, 7, None, None)) == 1
    gf16_ok = int(b.oct_lib.oct_gf16_verify_full_bijection(0x78E8, 0x1002D)) == 1
    sec_ok = int(b.oct_lib.oct_secded72_selftest(0x78E8_078E_1002_D55A)) == 72
    q24_ok = int(b.q24_lib.lat_mb_run_self_test()) == 0
    rs_ok = int(b.rs_lib.wasm_run_full_self_audit()) == 1

    net_p = ctypes.c_int64()
    en = ctypes.c_uint64()
    sw_ok = (
        int(b.oct_lib.oct_verify_helical_standing_wave(72, 3, ctypes.byref(net_p), ctypes.byref(en))) == 1
        and net_p.value == 0
        and en.value > 0
    )

    lip_d, rt_d = ctypes.c_int32(), ctypes.c_int32()
    b.voc_lib.kl44_verify_double_buffer_delay(ctypes.byref(lip_d), ctypes.byref(rt_d))
    kl_ok = lip_d.value == 43 and rt_d.value == 87

    parity_vectors: List[int] = [0, 1, 42, 0x78E8_078E_1002_D55A, 0xFFFF_FFFF_FFFF_FFFF]
    parity_ok = all(
        int(b.oct_lib.oct_mix64_fwd(v)) == int(b.rs_lib.wasm_mix64_fwd(v))
        and int(b.oct_lib.oct_mix64_inv(int(b.oct_lib.oct_mix64_fwd(v)))) == v
        and int(b.rs_lib.wasm_mix64_inv(int(b.rs_lib.wasm_mix64_fwd(v)))) == v
        for v in parity_vectors
    )
    return {
        "passed": all([oct_ok, sp4_ok, sp8_ok, gf16_ok, sec_ok, q24_ok, rs_ok, sw_ok, kl_ok, parity_ok]),
        "fpu_hits_total": sum(b.fpu_audit.values()),
        "fpu_audit": b.fpu_audit,
        "disasm_lines": b.disasm_lines,
        "wasm32_ready": b.rs_wasm is not None,
        "wasm32_bytes": b.rs_wasm.stat().st_size if b.rs_wasm else 0,
        "oct_8_median_closure": oct_ok,
        "sp4q_exact": sp4_ok,
        "sp8q_metriplectic": sp8_ok,
        "gf16_0x1002d_65536": gf16_ok,
        "hamming_72_64_secded": 72 if sec_ok else 0,
        "q24_multiblock_4096d_self_test": q24_ok,
        "rust_nostd_audit": rs_ok,
        "standing_wave_net_p": net_p.value,
        "standing_wave_energy": en.value,
        "kl44_delay": [lip_d.value, rt_d.value],
        "c11_rust_mix64_parity": parity_ok,
    }
