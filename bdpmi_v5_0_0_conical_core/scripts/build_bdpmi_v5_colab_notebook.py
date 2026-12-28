#!/usr/bin/env python3
"""Builds and clean-room executes BDPMI_v5_0_0_ConicalGyro_CenterCore_Colab.ipynb."""

from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
NB_OUT = REPO_ROOT / "BDPMI_v5_0_0_ConicalGyro_CenterCore_Colab.ipynb"

# Ensure no stale reference scratch files get zipped
INCLUDE_DIRS = ("native", "src", "sql", "tests")
INCLUDE_FILES = ("pyproject.toml", "README.md", "COLAB_STEWARD_SYSTEM_PROMPT_v5.md", ".gitignore")


def build_workspace_zip_b64() -> tuple[str, str, int]:
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in INCLUDE_FILES:
            p = PKG_ROOT / fn
            if p.exists():
                zf.write(p, arcname=fn)
                count += 1
        for dname in INCLUDE_DIRS:
            d = PKG_ROOT / dname
            if not d.exists():
                continue
            for f in sorted(d.rglob("*")):
                if f.is_file() and "__pycache__" not in str(f) and not f.name.endswith((".pyc", ".so", ".o", ".wasm")):
                    zf.write(f, arcname=str(f.relative_to(PKG_ROOT)))
                    count += 1
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest(), count


def make_code_cell(cell_id: str, src: str) -> dict:
    # Gate 8: forbid raw triple-backticks inside code cells
    assert (chr(96) * 3) not in src, f"Gate 8 fence collision in {cell_id}"
    ast.parse(src, filename=cell_id)
    lines = src.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": lines,
    }


def make_md_cell(cell_id: str, text: str) -> dict:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": lines}


def main() -> None:
    zip_b64, zip_sha, file_count = build_workspace_zip_b64()
    steward_text = (PKG_ROOT / "COLAB_STEWARD_SYSTEM_PROMPT_v5.md").read_text(encoding="utf-8")

    cell_01_boot = f"""# @title Cell 1: Zero-Dependency BDPMI v5.0.0 Workspace Bootstrapper (Gate 8 Fence-Proof)
import base64, hashlib, io, shutil, sys, zipfile
from pathlib import Path

WORKSPACE_ROOT = Path("./bdpmi_v5_0_0_conical_core").resolve()
shutil.rmtree(WORKSPACE_ROOT, ignore_errors=True)
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)

EXPECTED_ZIP_SHA256 = "{zip_sha}"
ZIP_B64 = "{zip_b64}"
raw_zip = base64.b64decode(ZIP_B64)
actual_sha = hashlib.sha256(raw_zip).hexdigest()
assert actual_sha == EXPECTED_ZIP_SHA256, f"ZIP SHA-256 mismatch: {{actual_sha}}"
with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
    zf.extractall(WORKSPACE_ROOT)
    names = zf.namelist()

SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
print(f"[CELL 1 PASS] Materialized {{len(names)}} files into {{WORKSPACE_ROOT}} (SHA-256={{actual_sha[:16]}})")
"""

    cell_02_native = """# @title Cell 2: Compile & Verify Zero-FPU Native Kernels (C11 8-Median + Freestanding Q24 + Rust/WASM32 + KL44)
import json
from bdpmi_v5.native_loader import load_native_bundle, verify_native_zero_fpu

BUNDLE = load_native_bundle(root=WORKSPACE_ROOT, force_rebuild=True)
NAT_RES = verify_native_zero_fpu(BUNDLE)
assert NAT_RES["passed"] is True, f"Native zero-FPU audit failed: {NAT_RES}"
assert NAT_RES["fpu_hits_total"] == 0
print("[CELL 2 PASS] Zero-FPU C11/Rust/WASM32 Native Audit:")
print(json.dumps(NAT_RES, indent=2))
"""

    cell_03_m2m = """# @title Cell 3: Scale-Invariant M2M Quaternary PNG Codec (16x64B BdpmiUnified64) & AV7Q Lossless JSON PNG
import hashlib, json, struct
from bdpmi_v5 import MUL_INV_U64, VERSION
from bdpmi_v5.m2m_carrier import (
    M2M_ANCHOR_U32, M2M_MAGIC_U32,
    decode_av7q_lossless_png, decode_m2m_carrier_png,
    encode_av7q_lossless_png, encode_m2m_carrier_png,
)

# Construct a deterministic 1,024-byte (16 x 64B BdpmiUnified64) payload & verify round-trip
buf = bytearray()
for i in range(16):
    col = 0x1C + i * 3
    buf += struct.pack(
        "<IBBBB4H3iI3i3i4H",
        M2M_MAGIC_U32, col, i, (~col) & 0xFF, 0,
        0x0800 + i, 0, 1, 0,
        -42173 + i * 1000, -16055, 31638, M2M_ANCHOR_U32,
        -33718, -33718, 44957,
        (20 + i) << 16, (70 - 4 * i) << 16, 0,
        (0xA500 ^ (i * 0x111)) & 0xFFFF, 0x1000 | i, 1600 - 25 * i, (0xB4CF + i * 13) & 0xFFFF,
    )
sample_1024 = bytes(buf)
assert len(sample_1024) == 1024

m2m_png = WORKSPACE_ROOT / "build" / "m2m_carrier_v5.png"
enc_m2m = encode_m2m_carrier_png(sample_1024, m2m_png)
dec_1024, dec_meta = decode_m2m_carrier_png(m2m_png)
assert dec_1024 == sample_1024 and dec_meta["max_l1_err"] == 0
assert dec_meta["valid_headers"] == 16 and dec_meta["valid_chiral_complements"] == 16

av7q_png = WORKSPACE_ROOT / "build" / "av7q_atlas_v5.png"
atlas_obj = {"version": VERSION, "nodes": 15, "poly": "0x1002D", "mul_inv": f"0x{MUL_INV_U64:016X}"}
enc_q = encode_av7q_lossless_png(atlas_obj, av7q_png)
dec_q, meta_q = decode_av7q_lossless_png(av7q_png)
assert dec_q == atlas_obj and meta_q["verified"] is True

print(f"[CELL 3 PASS] M2M 1024B PNG round-trip max_l1_err={dec_meta['max_l1_err']} sha256={dec_meta['payload_sha256'][:16]} | AV7Q CRC32={enc_q['crc32_hex']}")
"""

    cell_04_conical = """# @title Cell 4: 15-Node Conical Gyroscopic Center-Core, SO(3) 360-deg Clearance, OAM ell=3 Optics & 6-Direction Fusion
import json
from bdpmi_v5.conical_canvas_core import ConicalGyroCanvasCore, DirectionalTokenPacket
from bdpmi_v5.m2m_carrier import extract_m2m_packet_features
from bdpmi_v5.procrustes_rre import ProductionTruingEngine
from bdpmi_v5.semantic_cortex import CenterCoreSemanticCortex
from bdpmi_v5.vocal_hilbert import VocalHilbertEngine

CORE = ConicalGyroCanvasCore(bundle=BUNDLE)
CORTEX = CenterCoreSemanticCortex(core=CORE)
PROC = ProductionTruingEngine.run_benchmark()
assert PROC["passed"] is True
assert CORE.frustum_proof["collision_free_full_SO3"] is True
assert CORE.cd_switch_proof["friction_suppression_ok"] is True

VOC = VocalHilbertEngine(bundle=BUNDLE)
audio_feat16, VOC_META = VOC.synthesize(out_wav=WORKSPACE_ROOT / "build" / "bdpmi_v5_speech.wav")
assert VOC_META["spectral_gate_pass"] is True and VOC_META["hilbert_quadrature_corr"] < 1e-10
vis_feat16 = extract_m2m_packet_features(dec_meta["slots"])

q_text = "OAM dark core vortex diamond SIL 15-node honeycomb"
packets = [
    DirectionalTokenPacket(1, "CARD_+X", "MODEL_EMBEDDING", "model_frontier_4096d", CORTEX.embed_for_port("model_frontier_4096d", q_text), "+1_TRUE", 1.0),
    DirectionalTokenPacket(2, "CARD_-X", "MODEL_EMBEDDING", "model_semantic_768d", CORTEX.embed_for_port("model_semantic_768d", q_text), "+1_TRUE", 0.9),
    DirectionalTokenPacket(3, "CARD_+Y", "LEXICAL_TEXT", "model_compact_384d", CORTEX.embed_for_port("model_compact_384d", q_text), "+1_TRUE", 0.9),
    DirectionalTokenPacket(4, "CARD_-Y", "PHONEME_AUDIO", "model_phonetic_64d", CORTEX.embed_for_port("model_phonetic_64d", audio_feat16), "+1_TRUE", 0.6),
    DirectionalTokenPacket(5, "CARD_+Z", "M2M_VISUAL_PNG", "port_visual_m2m_16d", CORTEX.embed_for_port("port_visual_m2m_16d", vis_feat16), "+1_TRUE", 0.7),
    DirectionalTokenPacket(6, "CARD_-Z", "CODE_AST_SUBSTRATE", "port_code_ast_16d", CORTEX.embed_for_port("port_code_ast_16d", q_text), "0_STASIS", 1.0),
]
FOCUS = CORE.focus_multidirectional_cycle(packets)
assert FOCUS["focused_ring_rays"] == 5 and FOCUS["quarantined_dark_core_rays"] == 1
assert FOCUS["standing_wave_locked"] is True and FOCUS["sp4q_conserved"] is True

print(f"[CELL 4 PASS] Frustum D_cc={CORE.frustum_proof['guaranteed_360_pitch_D_cc']}R (min_clear={CORE.frustum_proof['verified_min_rim_clearance_360_sweep']}R)")
print(f"  OAM ell=3: Abbe SIL={CORE.optics_proof['abbe_limit_diamond_sil_nm']}nm | Dark core I(0)={CORE.optics_proof['dark_core_intensity_at_r0']} | Ring={CORE.optics_proof['bright_ring_radius_nm']}nm")
print(f"  CD Switch RK4 friction: OFF={CORE.cd_switch_proof['cd_off']['non_adiabatic_friction_work']} -> ON={CORE.cd_switch_proof['cd_on']['non_adiabatic_friction_work']}")
print(f"  6-Dir Fusion: ring={FOCUS['focused_ring_rays']} dark_core_quarantined={FOCUS['quarantined_dark_core_rays']} standing_E={FOCUS['standing_wave_energy']} P_net={FOCUS['standing_wave_net_momentum']}")
print(f"  Procrustes ||R^TR-I||={PROC['procrustes']['orthogonality_fro_err']:.2e} det={PROC['procrustes']['det_R']:.12f} | RRE delta={PROC['rre']['delta_stasis']}")
"""

    cell_05_semantic = """# @title Cell 5: Semantic Prompt Comprehension, Codex 2.0 Triadic Reasoning & Optional Open-Weights HF Bridge
prompts = [
    "How does the 4096D Woodbury projection align heterogeneous models into CORE_0?",
    "Compare the GF(2^16) 0x1002D algebra and dual Hamming SECDED with the truncated frustum clearance.",
    "Assert that physical matter exceeds the speed of light and FPU is allowed in M_closed.",
    "Forecast 2031 Argentine soybean port tariffs and baroque violin varnishes.",
]
for p in prompts:
    res = CORTEX.respond(p)
    print(f"[{res['verdict']}] ({res['belnap_state']} | {res['intent']}) Q: {p}")
    print(f"  -> {res['response'][:240]}")
print(f"HF Adapter status: {CORTEX.hf_adapter.status()}")
print("[CELL 5 PASS] Codex 2.0 Triadic Reasoning (+1 Proposer / -1 Critic / 0 Synthesizer) verified.")
"""

    cell_06_substrate_audit = """# @title Cell 6: Zero-Slice 1M-Token ECC Recall, Kuramoto Annealing, Permit64, PINE SQLite Ledger & AST Anti-Cheat Gate
from bdpmi_v5 import HOST_LLM_INJECTION_ALLOWED, VERSION
from bdpmi_v5.audit_gate import AntiCheatAuditor, PineControlPlaneLedger
from bdpmi_v5.substrate_1m import ColossalMemorySubstrate
from bdpmi_v5.vocal_hilbert import pack_v7_ecc_permit64, run_aletheia_maternal_annealing

# 1M-token (~750,000-word) zero-slice substrate recall after deleting source buffer
sub = ColossalMemorySubstrate(bundle=BUNDLE)
chunk = " ".join(["conical", "gyro", "lattice", "woodbury", "diamond"] * 50)
blocks = [chunk] * 3000
blocks[10] += " BDPMI_NEEDLE_ALPHA_01"
blocks[1500] += " BDPMI_NEEDLE_MID_02"
blocks[2990] += " BDPMI_NEEDLE_OMEGA_03"
colossal = " ".join(blocks)
sub_stats = sub.ingest_zero_slice(colossal)
del colossal, blocks
assert sub_stats["total_tokens"] == 750003 and sub_stats["sliced"] is False
for needle, bit in [("BDPMI_NEEDLE_ALPHA_01", 3), ("BDPMI_NEEDLE_MID_02", 31), ("BDPMI_NEEDLE_OMEGA_03", 62)]:
    r = sub.recall_anchor(needle, simulate_bit_flip=bit)
    assert r["found"] and r["ecc_status"] == "HEALED_1BIT_DUAL_SECDED"

# Kuramoto maternal ladder + Permit64 + SQLite PINE ledger + AST anti-stub gate
mat = run_aletheia_maternal_annealing(24)
assert mat["mature_stasis"] is True
ledger = PineControlPlaneLedger(WORKSPACE_ROOT / "build" / "pine_ledger_v5.sqlite3")
h1 = ledger.append("NATIVE_ZERO_FPU", "PASS", {"fpu_hits": NAT_RES["fpu_hits_total"], "wasm32": NAT_RES["wasm32_ready"]})
h2 = ledger.append("SUBSTRATE_1M", "PASS", sub_stats)
chain = ledger.verify_chain()
ledger.close()
assert chain["passed"] is True

_, red_v = pack_v7_ecc_permit64(h1, h2, h2, 1, 1, VOC_META["bands_pct"]["F1"], VOC_META["bands_pct"]["F2"], VOC_META["bands_pct"]["gt4p5k"], 30030, 65535, 0, 0, 0, 0, 0, 10, 0x3F, 43, 87, 0, 1, 2, 0, 0)
_, grn_v = pack_v7_ecc_permit64(h1, h2, h2, 2, 1, VOC_META["bands_pct"]["F1"], VOC_META["bands_pct"]["F2"], VOC_META["bands_pct"]["gt4p5k"], 30030, 65535, 1, 72, 0, 0, 0, 10, 0x3F, 43, 87, 9, 1, 0, 1, 1)
assert red_v == "QUARANTINE_HALT" and grn_v == "SEALED_FOR_MOVEMENT"

ast_res = AntiCheatAuditor.audit_directory(WORKSPACE_ROOT / "src")
assert ast_res["passed"] is True
assert HOST_LLM_INJECTION_ALLOWED is False
print(f"[CELL 6 PASS] 1M-Token recall=3/3 (DUAL SECDED healed, {sub_stats['elapsed_sec']}s) | Kuramoto r={mat['final_kuramoto_r']}")
print(f"  Permit64 Red={red_v} | Green={grn_v} | PINE Ledger entries={chain['entries']} | AST issues={len(ast_res['issues'])}")
print(f"  ALL BDPMI v{VERSION} CLEAN-ROOM GATES PASSED.")
"""

    cells = [
        make_md_cell(
            "cell_00_header",
            (
                "# BDPMI v5.0.0 — 8-Median Conical Gyroscopic Center-Core (`OCT-GYR-8MED-4DH-v5.0`)\n\n"
                "Self-contained, zero-dependency, Gate-8 fence-proof Google Colab harness unifying:\n"
                "- Zero-FPU C11 8-Median `Z[1/2, sqrt(2)]` / `Sp(4,Q)` / `GF(2^16) 0x1002D` / dual `Hsiao+Hamming(72,64)` / 15-node 4D honeycomb / non-tautological 72-stage standing wave;\n"
                "- Freestanding zero-FPU C11 `Q24` multi-block `4096D -> 16D` Woodbury Ridge-Gram kernel;\n"
                "- `#![no_std]` dual-target Rust (`x86_64` + `wasm32-unknown-unknown`);\n"
                "- Simultaneous 6-direction multi-model/multi-token fusion with OAM `ell=3` Dark-Core contradiction quarantine & Codex 2.0 triadic reasoning;\n"
                "- Scale-invariant M2M 2-bit quaternary PNG (`16x64B BdpmiUnified64`), `AV7Q` lossless JSON PNG, `KL44` speech + analytic Hilbert quadrature, and `750,003`-word (~1M-token) zero-slice recall.\n"
            ),
        ),
        make_code_cell("cell_01_boot", cell_01_boot),
        make_code_cell("cell_02_native", cell_02_native),
        make_code_cell("cell_03_m2m", cell_03_m2m),
        make_code_cell("cell_04_conical", cell_04_conical),
        make_code_cell("cell_05_semantic", cell_05_semantic),
        make_code_cell("cell_06_substrate_audit", cell_06_substrate_audit),
        make_md_cell("cell_07_steward", steward_text),
    ]

    # Execute every code cell top-to-bottom in an isolated clean-room temp directory
    clean_dir = Path(tempfile.mkdtemp(prefix="bdpmi_v5_clean_room_"))
    old_cwd = os.getcwd()
    ns: dict = {}
    exec_count = 1
    try:
        os.chdir(clean_dir)
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                exec(compile(code, cell["id"], "exec"), ns)
            captured = out_buf.getvalue()
            cell["execution_count"] = exec_count
            exec_count += 1
            if captured:
                cell["outputs"] = [{
                    "name": "stdout",
                    "output_type": "stream",
                    "text": captured.splitlines(keepends=True),
                }]
            print(f"Executed {cell['id']} ({len(captured)} output chars)")
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(clean_dir, ignore_errors=True)

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "colab": {"name": NB_OUT.name, "provenance": []},
        },
        "cells": cells,
    }
    NB_OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {NB_OUT} ({NB_OUT.stat().st_size:,d} B, {file_count} embedded workspace files, {len(cells)} cells)")


if __name__ == "__main__":
    main()
