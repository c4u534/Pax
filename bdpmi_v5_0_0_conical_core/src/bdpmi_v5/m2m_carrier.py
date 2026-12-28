"""Zero-float M2M quaternary PNG carrier (16 x 64B BdpmiUnified64) and AV7Q lossless JSON PNG codec."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

M2M_MAGIC_U32 = 0x0403BD40
M2M_ANCHOR_U32 = 0x52122D6D
M2M_REF_W = 1280
M2M_REF_H = 720
M2M_CELL = 8
M2M_X0 = 128
M2M_Y0 = 232
M2M_ROWS = 32
M2M_COLS = 128

M2M_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (75, 36, 115),
    (54, 137, 160),
    (102, 187, 178),
    (220, 20, 60),
)

AV7Q_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (11, 18, 30),
    (75, 36, 115),
    (54, 137, 160),
    (220, 20, 60),
)


@dataclass(frozen=True)
class BdpmiUnified64:
    """Exact 64-byte M2M carrier slot layout decoded from 2-bit quaternary pixels."""

    magic_u32: int
    col_pitch: int
    gray_code_lo: int
    chiral_comp: int
    reserved_b7: int
    sp4q_tuple: Tuple[int, int, int, int]
    tangential_proj_q16: Tuple[int, int, int]
    anchor_u32: int
    cubesphere_normal_q16: Tuple[int, int, int]
    phase_counter_a: int
    phase_counter_b: int
    reserved_i32: int
    gf16_nli_tag: int
    slot_tag_u16: int
    energy_step_u16: int
    integrity_u16: int

    @property
    def header_valid(self) -> bool:
        return self.magic_u32 == M2M_MAGIC_U32 and self.anchor_u32 == M2M_ANCHOR_U32

    @property
    def chiral_complement_valid(self) -> bool:
        return self.chiral_comp == ((~self.col_pitch) & 0xFF)

    @property
    def slot_index(self) -> int:
        return self.slot_tag_u16 & 0x0FFF

    @property
    def normal_q16_magnitude(self) -> int:
        nx, ny, nz = self.cubesphere_normal_q16
        s = nx * nx + ny * ny + nz * nz
        return int(round(s ** 0.5))

    def to_bytes(self) -> bytes:
        return struct.pack(
            "<IBBBB4H3iI3i3i4H",
            self.magic_u32,
            self.col_pitch,
            self.gray_code_lo,
            self.chiral_comp,
            self.reserved_b7,
            *self.sp4q_tuple,
            *self.tangential_proj_q16,
            self.anchor_u32,
            *self.cubesphere_normal_q16,
            self.phase_counter_a,
            self.phase_counter_b,
            self.reserved_i32,
            self.gf16_nli_tag,
            self.slot_tag_u16,
            self.energy_step_u16,
            self.integrity_u16,
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "BdpmiUnified64":
        if len(data) != 64:
            raise ValueError(f"BdpmiUnified64 requires exactly 64 bytes, got {len(data)}")
        unp = struct.unpack("<IBBBB4H3iI3i3i4H", data)
        return cls(
            magic_u32=unp[0],
            col_pitch=unp[1],
            gray_code_lo=unp[2],
            chiral_comp=unp[3],
            reserved_b7=unp[4],
            sp4q_tuple=(unp[5], unp[6], unp[7], unp[8]),
            tangential_proj_q16=(unp[9], unp[10], unp[11]),
            anchor_u32=unp[12],
            cubesphere_normal_q16=(unp[13], unp[14], unp[15]),
            phase_counter_a=unp[16],
            phase_counter_b=unp[17],
            reserved_i32=unp[18],
            gf16_nli_tag=unp[19],
            slot_tag_u16=unp[20],
            energy_step_u16=unp[21],
            integrity_u16=unp[22],
        )

    def to_summary(self) -> Dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "magic_hex": f"0x{self.magic_u32:08X}",
            "header_valid": self.header_valid,
            "chiral_complement_valid": self.chiral_complement_valid,
            "col_pitch": self.col_pitch,
            "gray_code_lo": self.gray_code_lo,
            "cubesphere_normal_q16": list(self.cubesphere_normal_q16),
            "normal_mag_q16": self.normal_q16_magnitude,
            "gf16_nli_tag": f"0x{self.gf16_nli_tag:04X}",
            "energy_step": self.energy_step_u16,
            "integrity_u16": f"0x{self.integrity_u16:04X}",
        }


def _scale_coord(coord: int, actual_size: int, ref_size: int) -> int:
    return (coord * actual_size + (ref_size // 2)) // ref_size


def decode_m2m_carrier_png(png_path: str | Path) -> Tuple[bytes, Dict[str, Any]]:
    """Self-calibrating zero-float M2M decoder supporting 1280x720 native and integer-scaled PNGs."""
    pil_img = Image.open(png_path).convert("RGB")
    w, h = pil_img.size
    img = np.array(pil_img)

    sx = lambda x: _scale_coord(x, w, M2M_REF_W)
    sy = lambda y: _scale_coord(y, h, M2M_REF_H)

    cal_pal = np.array([
        img[sy(M2M_Y0 - 16), sx(M2M_X0 + 8)],
        img[sy(M2M_Y0 - 16), sx(M2M_X0 + M2M_COLS * M2M_CELL - 8)],
        img[sy(M2M_Y0 + M2M_ROWS * M2M_CELL + 16), sx(M2M_X0 + 8)],
        img[sy(M2M_Y0 + M2M_ROWS * M2M_CELL + 16), sx(M2M_X0 + M2M_COLS * M2M_CELL - 8)],
    ], dtype=np.int32)

    quats = np.empty(M2M_ROWS * M2M_COLS, dtype=np.uint8)
    max_l1_err = 0
    min_margin = 1 << 20
    idx = 0
    for r in range(M2M_ROWS):
        py = sy(M2M_Y0 + r * M2M_CELL + (M2M_CELL // 2))
        for c in range(M2M_COLS):
            px = sx(M2M_X0 + c * M2M_CELL + (M2M_CELL // 2))
            dists = np.sum(np.abs(cal_pal - img[py, px].astype(np.int32)), axis=1)
            order = np.sort(dists)
            err = int(order[0])
            margin = int(order[1] - order[0])
            if err > max_l1_err:
                max_l1_err = err
            if margin < min_margin:
                min_margin = margin
            quats[idx] = int(np.argmin(dists))
            idx += 1

    out = bytearray(1024)
    for i in range(1024):
        out[i] = int(
            (int(quats[4 * i]) << 6)
            | (int(quats[4 * i + 1]) << 4)
            | (int(quats[4 * i + 2]) << 2)
            | int(quats[4 * i + 3])
        )
    payload = bytes(out)
    slots = [BdpmiUnified64.from_bytes(payload[i * 64 : (i + 1) * 64]) for i in range(16)]
    meta: Dict[str, Any] = {
        "width": w,
        "height": h,
        "payload_bytes": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "calibrated_palette": cal_pal.tolist(),
        "max_l1_err": max_l1_err,
        "min_decision_margin": min_margin,
        "valid_headers": sum(1 for s in slots if s.header_valid),
        "valid_chiral_complements": sum(1 for s in slots if s.chiral_complement_valid),
        "slots": slots,
    }
    return payload, meta


def encode_m2m_carrier_png(payload: bytes, out_path: str | Path) -> Dict[str, Any]:
    """Encodes exact 1,024-byte (16 x 64B BdpmiUnified64) payload onto a 1280x720 4-fiducial PNG."""
    if len(payload) != 1024:
        raise ValueError(f"M2M carrier requires exactly 1024 bytes, got {len(payload)}")
    img = np.zeros((M2M_REF_H, M2M_REF_W, 3), dtype=np.uint8)
    img[:, :] = np.array([11, 18, 30], dtype=np.uint8)

    # 4 corner fiducial calibration blocks
    fid_coords = [
        (M2M_Y0 - 24, M2M_X0, 0),
        (M2M_Y0 - 24, M2M_X0 + M2M_COLS * M2M_CELL - 16, 1),
        (M2M_Y0 + M2M_ROWS * M2M_CELL + 8, M2M_X0, 2),
        (M2M_Y0 + M2M_ROWS * M2M_CELL + 8, M2M_X0 + M2M_COLS * M2M_CELL - 16, 3),
    ]
    for fy, fx, pal_i in fid_coords:
        img[fy : fy + 16, fx : fx + 16] = np.array(M2M_PALETTE[pal_i], dtype=np.uint8)

    quats = np.empty(4096, dtype=np.uint8)
    for i, b in enumerate(payload):
        quats[4 * i] = (b >> 6) & 0x3
        quats[4 * i + 1] = (b >> 4) & 0x3
        quats[4 * i + 2] = (b >> 2) & 0x3
        quats[4 * i + 3] = b & 0x3

    idx = 0
    for r in range(M2M_ROWS):
        y = M2M_Y0 + r * M2M_CELL
        for c in range(M2M_COLS):
            x = M2M_X0 + c * M2M_CELL
            img[y : y + M2M_CELL, x : x + M2M_CELL] = np.array(M2M_PALETTE[int(quats[idx])], dtype=np.uint8)
            idx += 1

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(out_p, format="PNG")
    return {
        "path": str(out_p),
        "width": M2M_REF_W,
        "height": M2M_REF_H,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }


def encode_av7q_lossless_png(payload_obj: Any, out_path: str | Path, cell_px: int = 4) -> Dict[str, Any]:
    """Encodes an arbitrary JSON-serializable object into a CRC32-protected AV7Q 2-bit PNG."""
    raw_json = json.dumps(payload_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    comp = zlib.compress(raw_json, level=9)
    crc = zlib.crc32(raw_json) & 0xFFFFFFFF
    frame = b"AV7Q" + struct.pack(">II", len(comp), crc) + comp

    n_quats = len(frame) * 4
    side = int(np.ceil(np.sqrt(n_quats)))
    padded_quats = np.zeros(side * side, dtype=np.uint8)
    for i, b in enumerate(frame):
        padded_quats[4 * i] = (b >> 6) & 0x3
        padded_quats[4 * i + 1] = (b >> 4) & 0x3
        padded_quats[4 * i + 2] = (b >> 2) & 0x3
        padded_quats[4 * i + 3] = b & 0x3

    pal = np.array(AV7Q_PALETTE, dtype=np.uint8)
    grid = pal[padded_quats.reshape((side, side))]
    canvas = np.repeat(np.repeat(grid, cell_px, axis=0), cell_px, axis=1)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(out_p, format="PNG")
    return {
        "path": str(out_p),
        "grid_side": side,
        "cell_px": cell_px,
        "raw_bytes": len(raw_json),
        "frame_bytes": len(frame),
        "crc32_hex": f"0x{crc:08X}",
    }


def decode_av7q_lossless_png(png_path: str | Path, cell_px: int = 4) -> Tuple[Any, Dict[str, Any]]:
    """Decodes and CRC32-verifies an AV7Q 2-bit quaternary JSON PNG."""
    img = np.array(Image.open(png_path).convert("RGB"))
    sampled = img[cell_px // 2 :: cell_px, cell_px // 2 :: cell_px].reshape(-1, 3).astype(np.int32)
    pal = np.array(AV7Q_PALETTE, dtype=np.int32)
    dists = np.sum(np.abs(sampled[:, None, :] - pal[None, :, :]), axis=2)
    quats = np.argmin(dists, axis=1).astype(np.uint8)
    n_bytes = len(quats) // 4
    raw = bytearray(n_bytes)
    for i in range(n_bytes):
        raw[i] = int(
            (int(quats[4 * i]) << 6)
            | (int(quats[4 * i + 1]) << 4)
            | (int(quats[4 * i + 2]) << 2)
            | int(quats[4 * i + 3])
        )
    buf = bytes(raw)
    if buf[:4] != b"AV7Q":
        raise ValueError(f"Invalid AV7Q magic: {buf[:4]!r}")
    comp_len, expected_crc = struct.unpack(">II", buf[4:12])
    comp = buf[12 : 12 + comp_len]
    decomp = zlib.decompress(comp)
    actual_crc = zlib.crc32(decomp) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"AV7Q CRC32 mismatch: got 0x{actual_crc:08X}, expected 0x{expected_crc:08X}")
    obj = json.loads(decomp.decode("utf-8"))
    return obj, {
        "crc32_hex": f"0x{actual_crc:08X}",
        "raw_bytes": len(decomp),
        "comp_bytes": comp_len,
        "verified": True,
    }


def extract_m2m_packet_features(slots: List[BdpmiUnified64]) -> np.ndarray:
    """Projects 16 decoded BdpmiUnified64 slots into a normalized 16D geometric descriptor vector."""
    vals = []
    for s in slots[:16]:
        nx, ny, nz = s.cubesphere_normal_q16
        mag = max(1.0, float((nx * nx + ny * ny + nz * nz) ** 0.5))
        vals.append((nx + ny + nz) / (3.0 * mag))
    while len(vals) < 16:
        vals.append(0.0)
    vec = np.array(vals[:16], dtype=np.float64)
    nrm = float(np.linalg.norm(vec))
    return vec / nrm if nrm > 1e-12 else vec
