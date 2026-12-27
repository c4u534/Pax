"""Comprehensive End-to-End Test Suite for BDPMI v4.0.0 Sovereign Full-Stack Assembly."""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from bdpmi_v4 import (
    ARPABET_44,
    HOST_LLM_INJECTION_ALLOWED,
    AntiCheatAuditor,
    BicameralCallosalAttentionBlock,
    CcbsPolyError,
    ConicalGyroLightConeEngine,
    EcpeDiffusionTokenizer,
    FinalModularResponseAssembler,
    MatrixOfMatricesVMM,
    MersenneContextMorphologyMeter,
    NativeMClosedBridge,
    RfstStylePacket,
    RosenbergFormantSynthesizer,
    Sim0000TripartiteCustody,
    SimplexHashedEmbeddingCompressor,
    Tesseract16ParcelRouter,
    TransductiveContextEnhancer,
    VolumetricTIPAEngine,
    extract_wav_formant_energy_profile,
    metricize_intrinsic_token,
    route_4d_q32_exact,
    run_full_verification_suite,
    train_phoneme_procrustes_bundle,
    wick_cayley_token_temperature_q16,
    word_to_phonemes_44,
)
from bdpmi_v4.constants import (
    GF16_POLY_REDUCIBLE_LEGACY,
    MASK64,
    MUL_FWD,
    MUL_INV,
    Q16_ONE,
    Q16_X_MIN,
    Q32_ONE,
    SEED_FWD_DEFAULT,
    Z0_BIGRAMS_98,
    Z_ACTIVE,
)
from bdpmi_v4.m_closed import (
    biplanar_correspondence_hash,
    build_clause_arena,
    gf16_inv,
    gf16_mul,
    hsiao_encode_64,
    step_fwd,
    step_inv,
    verify_atlas28_root34_seals,
    verify_gf16_primitive_order,
    verify_poly_lock,
)
from bdpmi_v4.server import BDPMIMCPHandler


PROD_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROD_ROOT.parent
COLAB_NB = REPO_ROOT / "BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb"


def test_steward_prompt_budget_and_anti_injection_lock():
    prompt = (PROD_ROOT / "COLAB_STEWARD_SYSTEM_PROMPT.md").read_text(encoding="utf-8").strip()
    assert 1000 < len(prompt) <= 4500
    assert HOST_LLM_INJECTION_ALLOWED is False
    assert "0xF1DE83E19937733D" in prompt
    assert "0x1002D" in prompt
    assert "0x11021" in prompt


def test_exact_mul_inv_and_gf16_field_laws():
    assert ((MUL_FWD * MUL_INV) & MASK64) == 1
    assert len(Z0_BIGRAMS_98) == 98
    assert Z_ACTIVE == 578
    assert verify_gf16_primitive_order(0x0002) is True
    assert all(verify_atlas28_root34_seals().values())
    with pytest.raises(CcbsPolyError):
        verify_poly_lock(GF16_POLY_REDUCIBLE_LEGACY)
    assert gf16_mul(0x3141, gf16_inv(0x3141)) == 1
    with pytest.raises(ZeroDivisionError):
        gf16_inv(0)


def test_native_c11_rust_zero_fpu_and_bit_exact_parity():
    bridge = NativeMClosedBridge(build=True)
    rep = bridge.report()
    assert rep.c11_loaded is True and rep.c11_fpu_ops == 0
    assert rep.rust_loaded is True and rep.rust_fpu_ops == 0
    assert bridge.gf16_verify_order_c11(0x0002) == 65535
    assert bridge.rs_lib.bdpmi_rs_gf16_verify_order(0x0002) == 65535
    assert bridge.c_lib.bdpmi_intrinsic_weight64_size() == 64
    assert bridge.rs_lib.bdpmi_rs_weight64_size() == 64

    for xq in (Q16_X_MIN, Q16_ONE // 4, Q16_ONE, 4 * Q16_ONE, 9 * Q16_ONE, 81 * Q16_ONE):
        py_wc = wick_cayley_token_temperature_q16(xq)
        assert py_wc == bridge.wick_cayley_c11(xq) == bridge.wick_cayley_rs(xq)

    for bit in (0, 15, 31, 32, 48, 63):
        pay = (0xA55A_5AA5_1234_5678 ^ (1 << bit)) & MASK64
        h_py = step_fwd(SEED_FWD_DEFAULT, pay)
        assert h_py == bridge.step_fwd_c11(SEED_FWD_DEFAULT, pay) == int(bridge.rs_lib.bdpmi_rs_step_fwd_u64(SEED_FWD_DEFAULT, pay))
        assert step_inv(h_py, pay) == bridge.step_inv_c11(h_py, pay) == int(bridge.rs_lib.bdpmi_rs_step_inv_u64(h_py, pay)) == SEED_FWD_DEFAULT

    cw = hsiao_encode_64(0xCAFEBABE_DEADBEEF)
    assert cw == bridge.hsiao_encode_c11(0xCAFEBABE_DEADBEEF)
    assert bridge.hsiao_decode_c11(cw) == (1, 0xCAFEBABE_DEADBEEF)
    assert bridge.hsiao_decode_c11(cw ^ (1 << 23)) == (0, 0xCAFEBABE_DEADBEEF)
    assert bridge.hsiao_decode_c11(cw ^ (1 << 5) ^ (1 << 41))[0] == -1

    r_py = route_4d_q32_exact(Q32_ONE // 2, -Q32_ONE // 2, Q32_ONE, Q32_ONE // 4)
    r_c = bridge.route_4d_q32_c11(Q32_ONE // 2, -Q32_ONE // 2, Q32_ONE, Q32_ONE // 4, Q32_ONE)
    assert r_py["parcel_id"] == r_c["parcel_id"] and r_py["ring_code"] == r_c["ring_code"] and r_py["r2_q32"] == r_c["r2_q32"]


def test_full_64bit_reg64_tamper_sweep_bits_0_to_63():
    cs = [("Pure", "ADJ"), ("tokens", "NOUN"), ("AaI", "NOUN"), ("lock", "VERB")]
    for bit in range(64):
        ar, _ = build_clause_arena(cs)
        ar[2]["reg64"] ^= np.uint64(1 << bit)
        cur = int(ar[-1]["fwd_hash"])
        for k in range(len(cs) - 1, -1, -1):
            cur = step_inv(cur, (int(ar[k]["bif_id_lo"]) ^ (int(ar[k]["reg64"]) & MASK64)) & MASK64)
        assert cur != SEED_FWD_DEFAULT


def test_rosenberg_wav_no_24_cap_and_spectral_roundtrip(tmp_path: Path):
    synth = RosenbergFormantSynthesizer(sample_rate=16000)
    # 36 phonemes (> legacy 24 cap) including stops, fricatives, nasals, and vowels
    phs = ("P", "AA", "T", "M", "IY", "N", "S", "UW", "NG", "CH", "AE", "K") * 3
    assert len(phs) == 36
    wav_out = tmp_path / "rosenberg_36.wav"
    info = synth.synthesize_phonemes(phs, wav_out, max_phonemes=128)
    assert info["phoneme_count"] == 36 and info["truncated"] is False
    assert info["rms_energy"] > 0.01 and info["spectral_centroid_hz"] > 100.0
    with wave.open(str(wav_out), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000
    rt = extract_wav_formant_energy_profile(wav_out)
    assert abs(sum(rt["band_energies"]) - 1.0) < 0.01


def test_conical_gyro_functional_m6_hook_and_html5_canvas():
    gyro = ConicalGyroLightConeEngine(canvas_side=16, cant_deg=27.0)
    hook = gyro.make_m6_non_invasive_hook(alpha_blend=0.18)
    x = np.random.default_rng(123).normal(size=(2, 10, 32))
    y = hook(None, None, x)
    assert y.shape == x.shape
    assert float(np.max(np.abs(y - x))) > 1e-3
    assert abs(gyro.hook_history[-1]["vortex_net_torque"]) < 1e-12
    html = gyro.render_lightcone_canvas_html(turn_id=1, modality="MATH_PHYSICS", block_gf16="0xEBF1")
    assert "<canvas id='coneCanvas'" in html and "<canvas id='heatCanvas'" in html
    assert "Faraday Sinks" in html


def test_simplex_compressor_and_transductive_zero_slice_substrate_recall():
    comp = SimplexHashedEmbeddingCompressor(k_simplex=16)
    s_rep = comp.compress_to_simplex([1.0, -2.0, 3.5, 0.25, 4.0])
    assert abs(s_rep["simplex_sum"] - 1.0) < 1e-9
    assert len(s_rep["coboundary_mod9"]) == 16

    # Build 40,000-word corpus spanning both Inner Sphere and Outer Cube meso-frames
    base = "conical gyro spindle rotates five degrees spiral pitch geometric closure".split()
    block = (base * 100)[:1000]
    words = []
    for b in range(40):
        if b == 2:
            words.append("NeedleStartAlpha")
        elif b == 20:
            words.append("NeedleMidTesseract")
        elif b == 38:
            words.append("NeedleEndGalois")
        words.extend(block)
    corpus = " ".join(words)
    del words

    enh = TransductiveContextEnhancer(frame_size=512, vmm_slots=256)
    try:
        ing = enh.ingest_full_corpus(corpus)
        del corpus  # Verify recall works strictly WITHOUT raw string
        assert ing["sliced"] is False and ing["total_words_ingested"] == 40_003
        assert ing["tesseract_occupancy"]["inner_active"] > 0
        assert ing["tesseract_occupancy"]["outer_active"] > 0
        rec = enh.recall_needles_from_substrate(["NeedleStartAlpha", "NeedleMidTesseract", "NeedleEndGalois"], context_radius=2)
        assert rec["recall_rate"] == 1.0
        for row in rec["results"]:
            assert row["found_in_substrate"] is True and row["vmm_secded_status"] == 1
            assert row["source"] == "SUBSTRATE_VMM_UINT64_ONLY"
    finally:
        enh.close()


def test_anti_cheat_auditor_catches_all_cheats_and_passes_clean_pkg():
    pkg_rep = AntiCheatAuditor.audit_package_dir(PROD_ROOT / "src" / "bdpmi_v4")
    assert pkg_rep["clean"] is True and pkg_rep["total_issues"] == 0

    bad_stub = "def foo():\n    pass\ndef bar():\n    ...\ndef _m6_hook(m, i, output):\n    return output\n"
    res = AntiCheatAuditor.audit_python_source(bad_stub)
    kinds = {x["kind"] for x in res["issues"]}
    assert "FORBIDDEN_PASS_STUB" in kinds
    assert "FORBIDDEN_ELLIPSIS_STUB" in kinds
    assert "FORBIDDEN_NOOP_HOOK_STUB" in kinds

    bad_float = "def f(x):\n    return x / 2 + 0.5\n"
    res_f = AntiCheatAuditor.audit_python_source(bad_float, enforce_zero_float=True)
    f_kinds = {x["kind"] for x in res_f["issues"]}
    assert "M_CLOSED_FLOAT_LITERAL" in f_kinds and "M_CLOSED_TRUE_DIV" in f_kinds

    bad_slice = "x = colossal_sequence[:120000]\nok = target_needle_start in colossal_sequence\n"
    res_s = AntiCheatAuditor.audit_python_source(bad_slice)
    s_kinds = {x["kind"] for x in res_s["issues"]}
    assert "FORBIDDEN_SILENT_CONTEXT_SLICE" in s_kinds and "FORBIDDEN_RAW_STRING_NEEDLE_CHECK" in s_kinds


def test_diffuser_router_and_full_anchorgate(tmp_path: Path):
    receipt = run_full_verification_suite(workspace_dir=tmp_path)
    assert receipt["anchor_gate"] == "QUEEN_SEALED_PASS"
    assert receipt["critical_flags"] == 0
    assert receipt["consistency"] > 0.90
    assert receipt["fidelity"] > 0.92
    assert receipt["delta_E"] <= 0.05
    assert receipt["mersenne_meter"]["formula_source"] == "REAL_SHA256_RADIAL_PROJECTION_AND_SVD_TRUING"

    router = FinalModularResponseAssembler(workspace_dir=tmp_path)
    try:
        r1 = router.bdpmi_chat_turn("Enforce 0x1002D Hsiao SECDED and quarantine AaI")
        r2 = router.bdpmi_chat_turn("Explore silver harmonics", wav_input_path=Path(r1["audio_panel"]["wav_path"]))
    finally:
        router.close()
    assert r1["stasis_bleed"] < 1e-12
    assert r1["sim0_custody"]["bytes_written"] == 0  # stasis trap keeps Sim0 gate closed!
    assert r2["sim0_custody"]["bytes_written"] == 8 and r2["audio_input_profile"] is not None
    assert Path(r1["code_panel"]).exists() and "<canvas " in Path(r1["canvas_panel"]).read_text(encoding="utf-8")


def test_mcp_jsonrpc_stdio_protocol(tmp_path: Path):
    handler = BDPMIMCPHandler(workspace_dir=tmp_path)
    try:
        init_r = handler.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_r["result"]["serverInfo"]["version"] == "4.0.0"
        tools_r = handler.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in tools_r["result"]["tools"]}
        assert {"bdpmi_chat_turn", "bdpmi_verify_anchorgate", "bdpmi_query_tesseract4d"} == names
        q_r = handler.handle_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "bdpmi_query_tesseract4d", "arguments": {"x": 0.25, "y": 0.25, "z": 0.25, "w": 0.1}},
        })
        assert q_r["result"]["isError"] is False
        parsed = json.loads(q_r["result"]["content"][0]["text"])
        assert parsed["manifold"] == "INNER_SPHERE" and 1 <= parsed["parcel_id"] <= 8
    finally:
        handler.close()


def test_compiled_colab_notebook_integrity_and_ast_audit():
    assert COLAB_NB.exists(), f"Missing generated Colab notebook: {COLAB_NB}"
    nb = json.loads(COLAB_NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    assert len(nb["cells"]) == 16
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c["execution_count"] is not None for c in code_cells)
    audit = AntiCheatAuditor.audit_notebook_file(COLAB_NB)
    assert audit["clean"] is True and audit["total_issues"] == 0, json.dumps(audit, indent=2)
