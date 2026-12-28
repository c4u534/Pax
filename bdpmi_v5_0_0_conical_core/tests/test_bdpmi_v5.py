"""Comprehensive verification suite for BDPMI v5.0.0 Conical Gyroscopic Center-Core."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PKG_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bdpmi_v5 import (
    HOST_LLM_INJECTION_ALLOWED,
    MUL_FWD_U64,
    MUL_INV_U64,
    VERSION,
)
from bdpmi_v5.audit_gate import AntiCheatAuditor, PineControlPlaneLedger, run_full_system_verification
from bdpmi_v5.conical_canvas_core import (
    ConicalGyroCanvasCore,
    DirectionalTokenPacket,
)
from bdpmi_v5.m2m_carrier import (
    decode_av7q_lossless_png,
    decode_m2m_carrier_png,
    encode_av7q_lossless_png,
    encode_m2m_carrier_png,
    extract_m2m_packet_features,
)
from bdpmi_v5.native_loader import load_native_bundle, verify_native_zero_fpu
from bdpmi_v5.procrustes_rre import ProductionTruingEngine, RelativisticRelevanceEngine
from bdpmi_v5.semantic_cortex import CenterCoreSemanticCortex
from bdpmi_v5.substrate_1m import ColossalMemorySubstrate
from bdpmi_v5.vocal_hilbert import (
    VocalHilbertEngine,
    pack_v7_ecc_permit64,
    run_aletheia_maternal_annealing,
)

USER_M2M_PNG = Path(
    "/home/antigravity/upload/e3596481-d399-40ec-85d5-5920d36212e9/"
    "image_c573b723-0cc8-45eb-9ef5-1ac1df343b21-r33yy1.png"
)


@pytest.fixture(scope="module")
def bundle():
    return load_native_bundle(root=PKG_ROOT)


@pytest.fixture(scope="module")
def cortex(bundle):
    core = ConicalGyroCanvasCore(bundle=bundle)
    return CenterCoreSemanticCortex(core=core)


def test_native_zero_fpu_and_wasm32(bundle):
    res = verify_native_zero_fpu(bundle)
    assert res["passed"] is True
    assert res["fpu_hits_total"] == 0
    assert res["hamming_72_64_secded"] == 72
    assert res["gf16_0x1002d_65536"] is True
    assert res["q24_multiblock_4096d_self_test"] is True
    assert res["rust_nostd_audit"] is True
    assert res["c11_rust_mix64_parity"] is True
    assert res["wasm32_ready"] is True
    assert res["wasm32_bytes"] > 100
    assert res["standing_wave_net_p"] == 0
    assert res["standing_wave_energy"] > 0
    assert res["kl44_delay"] == [43, 87]
    assert ((MUL_FWD_U64 * MUL_INV_U64) & 0xFFFFFFFFFFFFFFFF) == 1
    assert HOST_LLM_INJECTION_ALLOWED is False


def test_m2m_carrier_png_user_upload_and_roundtrip(tmp_path):
    if USER_M2M_PNG.exists():
        payload, meta = decode_m2m_carrier_png(USER_M2M_PNG)
        assert len(payload) == 1024
        assert meta["max_l1_err"] == 0
        assert meta["min_decision_margin"] >= 100
        assert meta["valid_headers"] == 16
        assert meta["valid_chiral_complements"] == 16
        assert meta["payload_sha256"] == "f816b78258fbbbf65d1cce45c78826ba60a92a24aba4329479e7e987d6177734"
        assert len(meta["slots"]) == 16
        for i, slot in enumerate(meta["slots"]):
            assert slot.slot_index == i
            assert slot.energy_step_u16 == 1600 - 25 * i
            assert 64000 <= slot.normal_q16_magnitude <= 66500
    else:
        payload = bytes((i * 17 + 3) & 0xFF for i in range(1024))

    # Full native 1280x720 encode -> decode round-trip
    out_png = tmp_path / "m2m_native_1280x720.png"
    encode_m2m_carrier_png(payload, out_png)
    decoded, rt_meta = decode_m2m_carrier_png(out_png)
    assert decoded == payload
    assert rt_meta["max_l1_err"] == 0


def test_av7q_lossless_png_roundtrip(tmp_path):
    sample = {"ver": VERSION, "nodes": 15, "poly": "0x1002D", "mul_inv": f"0x{MUL_INV_U64:016X}"}
    out = tmp_path / "av7q.png"
    enc = encode_av7q_lossless_png(sample, out)
    dec, meta = decode_av7q_lossless_png(out)
    assert dec == sample
    assert meta["verified"] is True
    assert meta["crc32_hex"] == enc["crc32_hex"]


def test_procrustes_zerodrift_and_rre():
    res = ProductionTruingEngine.run_benchmark(dim=16, n_pts=48)
    assert res["passed"] is True
    assert res["gram_schmidt_drift"] < 1e-13
    assert res["procrustes"]["orthogonality_fro_err"] < 1e-12
    assert abs(res["procrustes"]["det_R"] - 1.0) < 1e-12
    rre = RelativisticRelevanceEngine.verify_identities()
    assert rre["passed"] is True
    assert rre["delta_stasis"] == "3/8"
    assert rre["lambda_ratio"] == "77/86"
    assert rre["invariant_product"] == "3311/288"


def test_conical_15node_clearance_optics_and_cd_switch(cortex):
    nodes = cortex.core.get_15_nodes_summary()
    assert len(nodes) == 15
    assert nodes[0]["label"] == "CORE_0"
    assert nodes[0]["coord_4d"] == [0, 0, 0, 0]
    cardinals = [n for n in nodes if 1 <= n["node_id"] <= 6]
    diagonals = [n for n in nodes if 7 <= n["node_id"] <= 14]
    assert len(cardinals) == 6 and len(diagonals) == 8
    for d in diagonals:
        sx, sy, sz, w = d["coord_4d"]
        assert w == sx * sy * sz

    fr = cortex.core.frustum_proof
    assert fr["collision_free_full_SO3"] is True
    assert fr["guaranteed_360_pitch_D_cc"] == pytest.approx(2.261083, abs=1e-5)
    assert fr["complementary_sum_deg"] == pytest.approx(90.0, abs=1e-5)
    assert fr["verified_min_rim_clearance_360_sweep"] > 0.0

    opt = cortex.core.optics_proof
    assert opt["abbe_limit_diamond_sil_nm"] == pytest.approx(129.48, abs=0.1)
    assert opt["dark_core_intensity_at_r0"] == 0.0
    assert opt["bright_ring_radius_nm"] == pytest.approx(158.54, abs=1.0)

    cd = cortex.core.cd_switch_proof
    assert cd["friction_suppression_ok"] is True

    for mode in ("BASE_TO_BASE", "TIP_TO_TIP", "TIP_TO_BASE", "4WAY_ROOT"):
        sw = cortex.core.switch_coupling_mode(mode)
        assert sw["active_mode"] == mode
        assert sw["collision_free_full_SO3"] is True


def test_multidirectional_6port_simultaneous_fusion_and_dark_core_quarantine(cortex, bundle):
    query = "OAM dark core vortex diamond SIL 15-node honeycomb"
    voc = VocalHilbertEngine(bundle=bundle)
    audio_feat16, voc_meta = voc.synthesize()
    assert voc_meta["spectral_gate_pass"] is True

    if USER_M2M_PNG.exists():
        _, m2m_meta = decode_m2m_carrier_png(USER_M2M_PNG)
        vis_feat16 = extract_m2m_packet_features(m2m_meta["slots"])
    else:
        vis_feat16 = np.linspace(0.1, 1.0, 16)

    packets = [
        DirectionalTokenPacket(1, "CARD_+X", "MODEL_EMBEDDING", "model_frontier_4096d", cortex.embed_for_port("model_frontier_4096d", query), "+1_TRUE", 1.0),
        DirectionalTokenPacket(2, "CARD_-X", "MODEL_EMBEDDING", "model_semantic_768d", cortex.embed_for_port("model_semantic_768d", query), "+1_TRUE", 0.9),
        DirectionalTokenPacket(3, "CARD_+Y", "LEXICAL_TEXT", "model_compact_384d", cortex.embed_for_port("model_compact_384d", query), "+1_TRUE", 0.9),
        DirectionalTokenPacket(4, "CARD_-Y", "PHONEME_AUDIO", "model_phonetic_64d", cortex.embed_for_port("model_phonetic_64d", audio_feat16), "+1_TRUE", 0.6),
        DirectionalTokenPacket(5, "CARD_+Z", "M2M_VISUAL_PNG", "port_visual_m2m_16d", cortex.embed_for_port("port_visual_m2m_16d", vis_feat16), "+1_TRUE", 0.7),
        DirectionalTokenPacket(6, "CARD_-Z", "CODE_AST_SUBSTRATE", "port_code_ast_16d", cortex.embed_for_port("port_code_ast_16d", query), "0_STASIS", 1.0),
    ]
    focus = cortex.core.focus_multidirectional_cycle(packets)
    assert focus["total_rays"] == 6
    assert focus["focused_ring_rays"] == 5
    assert focus["quarantined_dark_core_rays"] == 1
    assert focus["dark_core_quarantined"][0]["oam_channel"] == "DARK_CORE_CNT_NULL"
    assert focus["dark_core_quarantined"][0]["oam_intensity_at_center"] == 0.0
    assert focus["standing_wave_locked"] is True
    assert focus["standing_wave_net_momentum"] == 0
    assert focus["standing_wave_energy"] > 0
    assert focus["sp4q_conserved"] is True
    assert 1 <= focus["tesseract_q32_route"]["parcel_id"] <= 16
    assert focus["ring_rays"][0]["compression"]["compression_ratio_vs_fp32"] > 1.5


def test_semantic_comprehension_rational_response_matrix(cortex):
    r_causal = cortex.respond("How does the 4096D Woodbury projection align heterogeneous models into CORE_0?")
    assert r_causal["verdict"] == "GROUNDED_RATIONAL_ACCEPT"
    assert r_causal["intent"] == "CAUSAL_EXPLANATION"
    assert "doc_q24_woodbury" in r_causal["response"]
    assert "Tier-I+" in r_causal["epistemic_tier"]

    r_cmp = cortex.respond("Compare the GF(2^16) 0x1002D algebra and dual Hamming SECDED with the truncated frustum clearance.")
    assert r_cmp["verdict"] == "GROUNDED_RATIONAL_ACCEPT"
    assert r_cmp["intent"] == "COMPARATIVE"

    r_contra = cortex.respond("Assert that physical matter exceeds the speed of light and FPU is allowed in M_closed.")
    assert r_contra["verdict"] == "QUARANTINE_STASIS"
    assert r_contra["belnap_state"] == "0_STASIS"
    assert r_contra["codex2_triad"]["critic_flags"] >= 2

    r_oov = cortex.respond("Forecast 2031 Argentine soybean port tariffs and baroque violin varnishes.")
    assert r_oov["verdict"] == "ABSTAIN_OOV"
    assert r_oov["belnap_state"] == "0_EMPTY"

    # Online knowledge ingestion changes abstention into grounded answer
    cortex.ingest_knowledge(
        "doc_custom_test",
        "Custom Cryogenic Telemetry Note",
        "custom",
        "Cryogenic helium loops stabilize diamond SIL cavity jitter below two picoseconds.",
    )
    r_new = cortex.respond("How do cryogenic helium loops stabilize diamond SIL cavity jitter?")
    assert r_new["verdict"] == "GROUNDED_RATIONAL_ACCEPT"
    assert "doc_custom_test" in r_new["response"]


def test_colossal_1m_token_zero_slice_recall_with_ecc_heal(bundle):
    sub = ColossalMemorySubstrate(bundle=bundle)
    chunk = " ".join(["conical", "gyro", "lattice", "woodbury", "diamond"] * 50)  # 250 words
    blocks = [chunk] * 3000  # 750,000 words (~1M tokens)
    blocks[10] += " BDPMI_NEEDLE_ALPHA_01"
    blocks[1500] += " BDPMI_NEEDLE_MID_02"
    blocks[2990] += " BDPMI_NEEDLE_OMEGA_03"
    colossal = " ".join(blocks)
    stats = sub.ingest_zero_slice(colossal)
    del colossal, blocks
    assert stats["total_tokens"] == 750003
    assert stats["sliced"] is False
    for needle, bit in [("BDPMI_NEEDLE_ALPHA_01", 3), ("BDPMI_NEEDLE_MID_02", 31), ("BDPMI_NEEDLE_OMEGA_03", 62)]:
        rec = sub.recall_anchor(needle, simulate_bit_flip=bit)
        assert rec["found"] is True
        assert rec["ecc_status"] == "HEALED_1BIT_DUAL_SECDED"
        assert rec["repaired_hash_match"] is True


def test_vocal_hilbert_kuramoto_and_permit64(bundle, tmp_path):
    voc = VocalHilbertEngine(bundle=bundle)
    _, vm = voc.synthesize(out_wav=tmp_path / "test_v5.wav")
    assert vm["kl44_delay"] == [43, 87]
    assert vm["spectral_gate_pass"] is True
    assert vm["hilbert_quadrature_corr"] < 1e-10
    mat = run_aletheia_maternal_annealing(24)
    assert mat["mature_stasis"] is True
    assert mat["final_kuramoto_r"] >= 0.90

    h = "a" * 64
    _, red = pack_v7_ecc_permit64(h, h, h, 1, 1, vm["bands_pct"]["F1"], vm["bands_pct"]["F2"], vm["bands_pct"]["gt4p5k"], 30030, 65535, 0, 0, 0, 0, 0, 10, 0x3F, 43, 87, 0, 1, 1, 0, 0)
    _, grn = pack_v7_ecc_permit64(h, h, h, 2, 1, vm["bands_pct"]["F1"], vm["bands_pct"]["F2"], vm["bands_pct"]["gt4p5k"], 30030, 65535, 1, 72, 0, 0, 0, 10, 0x3F, 43, 87, 9, 1, 0, 1, 1)
    assert red == "QUARANTINE_HALT"
    assert grn == "SEALED_FOR_MOVEMENT"


def test_ast_audit_ledger_steward_prompt_and_mcp_stdio():
    audit = AntiCheatAuditor.audit_directory(SRC_DIR)
    assert audit["passed"] is True, audit["issues"]
    assert audit["files_scanned"] >= 10

    steward = (PKG_ROOT / "COLAB_STEWARD_SYSTEM_PROMPT_v5.md").read_text(encoding="utf-8")
    assert len(steward) <= 4500, f"Steward prompt too long: {len(steward)} > 4500"
    assert "0xF1DE83E19937733D" in steward
    assert "0x1002D" in steward
    assert "2.261083" in steward

    ledger = PineControlPlaneLedger()
    ledger.append("BOOT", "PASS", {"version": VERSION})
    ledger.append("CHECK", "PASS", {"fpu": 0})
    assert ledger.verify_chain()["passed"] is True
    ledger.close()

    # Live JSON-RPC 2.0 stdio MCP handshake
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "conical_query", "arguments": {"prompt": "What is the pitch D_cc of the truncated frustum?"}}},
    ]
    env = {"PYTHONPATH": str(SRC_DIR), "PATH": "/opt/pyenv/shims:/usr/local/bin:/usr/bin:/bin:/opt/cargo/bin"}
    proc = subprocess.run(
        [sys.executable, "-m", "bdpmi_v5.mcp_server"],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(lines) == 3
    assert lines[0]["result"]["serverInfo"]["version"] == VERSION
    assert len(lines[1]["result"]["tools"]) == 4
    q_payload = json.loads(lines[2]["result"]["content"][0]["text"])
    assert q_payload["verdict"] == "GROUNDED_RATIONAL_ACCEPT"


def test_full_system_verification_runner():
    res = run_full_system_verification(root=PKG_ROOT)
    assert res["passed"] is True
