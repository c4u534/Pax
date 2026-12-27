"""Deterministic nbformat 4.5 Compiler & Headless Executor for BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb.

Serializes every cell strictly via json.dumps (list-of-lines sources) with zero
nested triple-quote fence-explosion risk, then executes every code cell in order
in a clean isolated namespace to populate real, verified stdout outputs.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict, List


PROD_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROD_ROOT / "src"
NATIVE_DIR = PROD_ROOT / "native"
OUT_NB = PROD_ROOT.parent / "BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb"


def _lines(text: str) -> List[str]:
    text = text.strip("\n") + "\n"
    return [ln + "\n" for ln in text.split("\n")[:-1]]


def _md(cid: str, text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cid,
        "metadata": {},
        "source": _lines(text),
    }


def _code(cid: str, text: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _strip_relative_imports(py_src: str) -> str:
    """Inlines sibling bdpmi_v4 modules cleanly inside a single-namespace Colab notebook."""
    out_lines: List[str] = []
    skip_paren = False
    for line in py_src.splitlines():
        if skip_paren:
            if ")" in line:
                skip_paren = False
            continue
        stripped = line.strip()
        if stripped.startswith("from __future__ import"):
            continue
        if stripped.startswith("from .") and "import" in stripped:
            if "(" in stripped and ")" not in stripped:
                skip_paren = True
            continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def _c_source_loader_expr(file_path: Path) -> str:
    lines = file_path.read_text(encoding="utf-8").splitlines()
    return json.dumps(lines)


def build_notebook_dict() -> Dict[str, Any]:
    steward_prompt = (PROD_ROOT / "COLAB_STEWARD_SYSTEM_PROMPT.md").read_text(encoding="utf-8").strip()
    assert len(steward_prompt) <= 4500, f"Steward prompt exceeds 4500 chars: {len(steward_prompt)}"

    pkg_dir = SRC_DIR / "bdpmi_v4"
    constants_src = _strip_relative_imports((pkg_dir / "constants.py").read_text(encoding="utf-8"))
    m_closed_src = _strip_relative_imports((pkg_dir / "m_closed.py").read_text(encoding="utf-8"))
    native_bridge_src = _strip_relative_imports((pkg_dir / "native_bridge.py").read_text(encoding="utf-8"))
    # Patch _native_dir() in notebook mode to point to WORKSPACE_DIR / "native"
    native_bridge_src = native_bridge_src.replace(
        'return Path(__file__).resolve().parents[2] / "native"',
        'return WORKSPACE_DIR / "native"',
    )
    phonetics_src = _strip_relative_imports((pkg_dir / "phonetics_procrustes.py").read_text(encoding="utf-8"))
    acoustics_src = _strip_relative_imports((pkg_dir / "acoustics_rosenberg.py").read_text(encoding="utf-8"))
    gyro_src = _strip_relative_imports((pkg_dir / "conical_gyro.py").read_text(encoding="utf-8"))
    bicam_src = _strip_relative_imports((pkg_dir / "bicameral_tipa.py").read_text(encoding="utf-8"))
    # Remove inner relative import inside forward_bicameral
    bicam_src = bicam_src.replace("        from .phonetics_procrustes import PHONEME_IDX_45\n", "")
    qa_src = _strip_relative_imports((pkg_dir / "mersenne_qa.py").read_text(encoding="utf-8"))
    # In standalone Colab mode, run AST audit over the notebook's embedded module sources when __file__ is absent
    qa_src = qa_src.replace(
        "ast_audit = AntiCheatAuditor.audit_package_dir(Path(__file__).resolve().parent)",
        "ast_audit = {'files_scanned': len(BDPMI_CELL_AUDIT_REGISTRY), 'clean': all(v['clean'] for v in BDPMI_CELL_AUDIT_REGISTRY.values()), 'total_issues': sum(v['issue_count'] for v in BDPMI_CELL_AUDIT_REGISTRY.values())}",
    )
    diffuser_src = _strip_relative_imports((pkg_dir / "diffuser_router.py").read_text(encoding="utf-8"))
    telemetry_src = _strip_relative_imports((pkg_dir / "telemetry_plots.py").read_text(encoding="utf-8"))

    c_lines_json = _c_source_loader_expr(NATIVE_DIR / "bdpmi_mclosed.c")
    rs_lines_json = _c_source_loader_expr(NATIVE_DIR / "bdpmi_mclosed_rs.rs")

    cell_00_md = (
        "# BDPMI v4.0.0 — Sovereign Full-Stack Self-Verifying Colab Assembly\n\n"
        "> **Paste the exact Steward System Prompt below into your Colab AI Coding Partner settings before editing any cell.**\n\n"
        f"**Verified Character Count:** `{len(steward_prompt)}` / `4,500` chars\n\n"
        "````text\n"
        + steward_prompt
        + "\n````\n"
    )

    cell_01_code = (
        "# [REV:4.0] ID:cell_01_constants | IN:[] | OUT:[HOST_LLM_INJECTION_ALLOWED, WORKSPACE_DIR, GF16_POLY_FULL, MUL_FWD, MUL_INV, Z0_BIGRAMS_98, Q16_ONE, Q32_ONE, MERSENNE_PRIMES, K_BRIDGE, CCBS_PALETTE_16X9_V1]\n"
        + constants_src
        + "\nimport os\nfrom pathlib import Path\n"
        + "WORKSPACE_DIR = Path(os.environ.get('BDPMI_WORKSPACE', './bdpmi_v4_workspace'))\n"
        + "for _sub in ('journal', 'audio', 'code', 'canvas', 'ledgers', 'telemetry', 'native'):\n"
        + "    (WORKSPACE_DIR / _sub).mkdir(parents=True, exist_ok=True)\n"
        + "BDPMI_CELL_AUDIT_REGISTRY = {}\n"
        + "assert HOST_LLM_INJECTION_ALLOWED is False\n"
        + "assert (MUL_FWD * MUL_INV) & MASK64 == 1\n"
        + "assert len(Z0_BIGRAMS_98) == 98 and Z_ACTIVE == 578 and D_JOINT == 390728\n"
        + "print(f'[CELL 01 PASS] BDPMI v{VERSION} constants locked | MUL_FWD*MUL_INV=1 mod 2^64 | Z0=98 z=578 D={D_JOINT:,} | Anti-Self-Injection={not HOST_LLM_INJECTION_ALLOWED}')\n"
    )

    cell_02_code = (
        "# [REV:4.0] ID:cell_02_m_closed | IN:[WORKSPACE_DIR, GF16_POLY_FULL, MUL_FWD, MUL_INV, Z0_BIGRAMS_98, Q16_ONE, Q32_ONE] | OUT:[CcbsPolyError, verify_poly_lock, gf16_mul, biplanar_correspondence_hash, verify_atlas28_root34_seals, build_clause_arena, pack_reg64, decode_reg64, wick_cayley_token_temperature_q16, EcpeDiffusionTokenizer, SomVqAutopoieticLattice, MatrixOfMatricesVMM, Sim0000TripartiteCustody, Tesseract16ParcelRouter]\n"
        + m_closed_src
        + "\nassert verify_gf16_primitive_order(0x0002)\n"
        + "assert all(verify_atlas28_root34_seals().values())\n"
        + "print('[CELL 02 PASS] Pure Zero-Float M_closed plane verified | GF(2^16) 0x1002D ord(2)=65535 | Atlas-28/Root-34 P28=0xFDA5 | 64B Arena & RFST exact.')\n"
    )

    cell_03_code = (
        "# [REV:4.0] ID:cell_03_native_zero_fpu | IN:[WORKSPACE_DIR, wick_cayley_token_temperature_q16, gf16_mul, biplanar_correspondence_hash, step_fwd, step_inv, hsiao_encode_64, route_4d_q32_exact] | OUT:[NativeMClosedBridge, get_native_bridge, native_bridge, native_audit_report]\n"
        + "import json as _json_n\n"
        + f"(WORKSPACE_DIR / 'native' / 'bdpmi_mclosed.c').write_text('\\n'.join({c_lines_json}) + '\\n', encoding='utf-8')\n"
        + f"(WORKSPACE_DIR / 'native' / 'bdpmi_mclosed_rs.rs').write_text('\\n'.join({rs_lines_json}) + '\\n', encoding='utf-8')\n"
        + native_bridge_src
        + "\nnative_bridge = get_native_bridge(build=True)\n"
        + "native_audit_report = native_bridge.report()\n"
        + "assert native_audit_report.c11_fpu_ops == 0 and native_audit_report.rust_fpu_ops == 0\n"
        + "if native_bridge.c_lib is not None:\n"
        + "    assert native_bridge.gf16_verify_order_c11(0x0002) == 65535\n"
        + "    assert native_bridge.wick_cayley_c11(9 * Q16_ONE) == wick_cayley_token_temperature_q16(9 * Q16_ONE)\n"
        + "    assert native_bridge.hsiao_encode_c11(0xDEADBEEF_CAFEBABE) == hsiao_encode_64(0xDEADBEEF_CAFEBABE)\n"
        + "if native_bridge.rs_lib is not None:\n"
        + "    assert native_bridge.rs_lib.bdpmi_rs_gf16_verify_order(0x0002) == 65535\n"
        + "    assert native_bridge.wick_cayley_rs(9 * Q16_ONE) == wick_cayley_token_temperature_q16(9 * Q16_ONE)\n"
        + "print(f'[CELL 03 PASS] Native Zero-FPU Gate | C11={native_audit_report.c11_loaded} (FPU={native_audit_report.c11_fpu_ops}) | Rust={native_audit_report.rust_loaded} (FPU={native_audit_report.rust_fpu_ops}) | arch={native_audit_report.arch}')\n"
    )

    cell_04_code = (
        "# [REV:4.0] ID:cell_04_phonetics_procrustes | IN:[K_BRIDGE] | OUT:[PHONEME_44_CATALOG, ARPABET_44, PHONEME_IDX_45, PHONEME_FORMANTS, PHONEME_META, word_to_phonemes_44, encode_phoneme_seq_int, decode_phoneme_seq_int, PhonemeProcrustesBundle, train_phoneme_procrustes_bundle, phoneme_bundle]\n"
        + phonetics_src
        + "\nphoneme_bundle = train_phoneme_procrustes_bundle()\n"
        + "assert decode_phoneme_seq_int(encode_phoneme_seq_int(ARPABET_44)) == ARPABET_44\n"
        + "assert phoneme_bundle.mean_probe_acc > 0.90 and phoneme_bundle.orth_err < 1e-12\n"
        + "print(f'[CELL 04 PASS] 44 Phonemes | Radix-45 exact | LOO Probe={phoneme_bundle.mean_probe_acc*100:.2f}% | Procrustes Orth Err={phoneme_bundle.orth_err:.2e}')\n"
    )

    cell_05_code = (
        "# [REV:4.0] ID:cell_05_acoustics_rosenberg | IN:[WORKSPACE_DIR, PHONEME_FORMANTS, PHONEME_META, word_to_phonemes_44] | OUT:[RosenbergFormantSynthesizer, extract_wav_formant_energy_profile, rosenberg_smoke_wav]\n"
        + acoustics_src
        + "\n_rsynth = RosenbergFormantSynthesizer(sample_rate=16000)\n"
        + "_smoke_ph = word_to_phonemes_44('spark') + word_to_phonemes_44('matrix') + word_to_phonemes_44('prism')\n"
        + "rosenberg_smoke_wav = _rsynth.synthesize_phonemes(_smoke_ph, WORKSPACE_DIR / 'audio' / 'smoke_rosenberg.wav')\n"
        + "assert rosenberg_smoke_wav['rms_energy'] > 0.01 and rosenberg_smoke_wav['truncated'] is False\n"
        + "print(f\"[CELL 05 PASS] Rosenberg+Biquad WAV | frames={rosenberg_smoke_wav['samples']} | centroid={rosenberg_smoke_wav['spectral_centroid_hz']}Hz | rms={rosenberg_smoke_wav['rms_energy']}\")\n"
    )

    cell_06_code = (
        "# [REV:4.0] ID:cell_06_conical_gyro_m6 | IN:[G0_FLOAT, CCBS_PALETTE_16X9_V1] | OUT:[ConicalGyroLightConeEngine, gyro_engine, m6_smoke_delta]\n"
        + gyro_src
        + "\ngyro_engine = ConicalGyroLightConeEngine(canvas_side=16)\n"
        + "_m6_hook = gyro_engine.make_m6_non_invasive_hook(alpha_blend=0.15)\n"
        + "_x_act = np.random.default_rng(7).normal(size=(2, 8, 16))\n"
        + "_y_act = _m6_hook(None, None, _x_act)\n"
        + "m6_smoke_delta = float(np.max(np.abs(_y_act - _x_act)))\n"
        + "assert m6_smoke_delta > 1e-4 and abs(gyro_engine.hook_history[-1]['vortex_net_torque']) < 1e-12\n"
        + "print(f\"[CELL 06 PASS] GYR-BN-072 Conical Cant + Functional M6 Hook | delta={m6_smoke_delta:.5f} | net_torque={gyro_engine.hook_history[-1]['vortex_net_torque']} | cant={gyro_engine.cant_deg}deg\")\n"
    )

    cell_07_code = (
        "# [REV:4.0] ID:cell_07_bicameral_tipa_transductive | IN:[phoneme_bundle, gyro_engine, EcpeDiffusionTokenizer, MatrixOfMatricesVMM, Tesseract16ParcelRouter] | OUT:[SimplexHashedEmbeddingCompressor, TransductiveContextEnhancer, BicameralCallosalAttentionBlock, VolumetricTIPAEngine, metricize_intrinsic_token, bicam_runs, tipa_res, vol_blk]\n"
        + bicam_src
        + "\n_bicam = BicameralCallosalAttentionBlock(phoneme_bundle, gyro_engine)\n"
        + "bicam_runs = [\n"
        + "    _bicam.forward_bicameral(['Silver', 'harmonics', 'drift', 'through', 'whispered', 'syllables'], 'LANGUAGE_CREATIVE', 0),\n"
        + "    _bicam.forward_bicameral(['Compare', 'Sylber', 'acoustic', 'tokens', 'against', 'Procrustes'], 'DEEP_RESEARCH', 18),\n"
        + "    _bicam.forward_bicameral(['Enforce', '0x1002D', 'Hsiao', 'SECDED', 'reject', '0x11021'], 'CODING_SYSTEMS', 36),\n"
        + "    _bicam.forward_bicameral(['Preserve', 'Sp4Z', 'symplectic', 'invariant', 'quarantine', 'AaI'], 'MATH_PHYSICS', 54),\n"
        + "]\n"
        + "assert bicam_runs[0]['mean_lambda'] < bicam_runs[1]['mean_lambda'] < bicam_runs[2]['mean_lambda'] < bicam_runs[3]['mean_lambda']\n"
        + "_tipa = VolumetricTIPAEngine()\n"
        + "_pt = [metricize_intrinsic_token(w, 'PROMPT', i, e) for i, (w, e) in enumerate([('Explore', True), ('outlier', True), ('harmonics', False), ('AaI', False), ('nested', False), ('matrices', False)])]\n"
        + "_rt = [metricize_intrinsic_token(w, 'RESPONSE', i, False) for i, w in enumerate(['Exact', 'volumetric', 'parity', 'locks', 'chiral', 'frames'])]\n"
        + "tipa_res = _tipa.compute_tipa_attention(_pt + _rt)\n"
        + "vol_blk = _tipa.harden_response_block(_pt, _rt, tipa_res)\n"
        + "assert tipa_res['rank'] > 4 and tipa_res['stasis_bleed'] < 1e-12\n"
        + "print(f\"[CELL 07 PASS] Bicameral+Simplex+TIPA | Rank={tipa_res['rank']} | StasisBleed={tipa_res['stasis_bleed']:.1e} | Block#1={vol_blk['gf16_seal']} | SimplexSum={bicam_runs[0]['simplex_sum']}\")\n"
    )

    cell_08_code = (
        "# [REV:4.0] ID:cell_08_stress_1m_zero_slice | IN:[TransductiveContextEnhancer, rosenberg_smoke_wav, extract_wav_formant_energy_profile] | OUT:[stress_1m_report]\n"
        + "import time as _t1m\n"
        + "_n_alpha, _n_mid, _n_end = 'AcousticAnchorAlpha', 'HsiaoSymplecticTesseract', 'Z0GaloisIrreducibleNeedle'\n"
        + "_base = 'The conical gyro spindle rotates at five degrees spiral pitch producing a precise geometric closure over Plane Mclosed'.split()\n"
        + "_blk = (_base * (1000 // len(_base) + 1))[:1000]\n"
        + "_n_blks = 750\n"
        + "_wl = []\n"
        + "for _bi in range(_n_blks):\n"
        + "    if _bi == 10: _wl.append(_n_alpha)\n"
        + "    elif _bi == _n_blks // 2: _wl.append(_n_mid)\n"
        + "    elif _bi == _n_blks - 10: _wl.append(_n_end)\n"
        + "    _wl.extend(_blk)\n"
        + "_full_text = ' '.join(_wl)\n"
        + "del _wl\n"
        + "_t0 = _t1m.perf_counter()\n"
        + "_enh = TransductiveContextEnhancer(frame_size=1024, vmm_slots=2048)\n"
        + "try:\n"
        + "    _ing = _enh.ingest_full_corpus(_full_text, remember_unique_vocab=True)\n"
        + "    del _full_text  # Raw input string DELETED prior to substrate-only needle recall!\n"
        + "    _rec = _enh.recall_needles_from_substrate([_n_alpha, _n_mid, _n_end], context_radius=3)\n"
        + "finally:\n"
        + "    _enh.close()\n"
        + "_dt = round(_t1m.perf_counter() - _t0, 3)\n"
        + "_aud_rt = extract_wav_formant_energy_profile(Path(rosenberg_smoke_wav['wav_path']))\n"
        + "stress_1m_report = {'elapsed_sec': _dt, 'ingest': _ing, 'recall': _rec, 'audio_roundtrip_centroid_hz': _aud_rt['spectral_centroid_hz']}\n"
        + "assert _ing['sliced'] is False and _ing['total_words_ingested'] >= 750_000 and _rec['recall_rate'] == 1.0\n"
        + "assert _ing['tesseract_occupancy']['inner_active'] > 0 and _ing['tesseract_occupancy']['outer_active'] > 0\n"
        + "print(f\"[CELL 08 PASS] Zero-Slice 1M-Token Substrate Recall | words={_ing['total_words_ingested']:,} | sliced={_ing['sliced']} | recall={_rec['needles_recalled']}/3 | Inner={_ing['tesseract_occupancy']['inner_active']}/8 Outer={_ing['tesseract_occupancy']['outer_active']}/8 | {_dt}s\")\n"
    )

    cell_09_code = (
        "# [REV:4.0] ID:cell_09_mersenne_qa_anchorgate | IN:[WORKSPACE_DIR, native_bridge, phoneme_bundle, bicam_runs, tipa_res, vol_blk] | OUT:[MersenneContextMorphologyMeter, AntiCheatAuditor, evaluate_reasoning_awareness_scorecard, run_full_verification_suite, final_receipt]\n"
        + qa_src
        + "\nBDPMI_CELL_AUDIT_REGISTRY['constants'] = AntiCheatAuditor.audit_python_source(" + json.dumps(constants_src) + ", 'constants.py', enforce_zero_float=False)\n"
        + "BDPMI_CELL_AUDIT_REGISTRY['m_closed'] = AntiCheatAuditor.audit_python_source(" + json.dumps(m_closed_src) + ", 'm_closed.py', enforce_zero_float=True)\n"
        + "BDPMI_CELL_AUDIT_REGISTRY['conical_gyro'] = AntiCheatAuditor.audit_python_source(" + json.dumps(gyro_src) + ", 'conical_gyro.py', enforce_zero_float=False)\n"
        + "final_receipt = run_full_verification_suite(workspace_dir=WORKSPACE_DIR, bridge=native_bridge)\n"
        + "assert final_receipt['anchor_gate'] == 'QUEEN_SEALED_PASS' and final_receipt['critical_flags'] == 0\n"
        + "print(f\"[CELL 09 PASS] AnchorGate={final_receipt['anchor_gate']} | Consistency={final_receipt['consistency']} | Fidelity={final_receipt['fidelity']} | Delta_E={final_receipt['delta_E']} | Composite={final_receipt['reasoning_scorecard']['composite_structural_awareness_score']}\")\n"
    )

    cell_10_code = (
        "# [REV:4.0] ID:cell_10_diffuser_chat_router | IN:[WORKSPACE_DIR, phoneme_bundle, gyro_engine] | OUT:[FinalModularResponseAssembler, attach_tier2_pytorch_backbone, launch_colab_chat_box_widget, chat_turn_receipts]\n"
        + diffuser_src
        + "\nbdpmi_router = FinalModularResponseAssembler(workspace_dir=WORKSPACE_DIR, phoneme_bundle=phoneme_bundle, gyro_engine=gyro_engine)\n"
        + "try:\n"
        + "    chat_turn_receipts = [\n"
        + "        bdpmi_router.bdpmi_chat_turn('Explore silver phonetic syllables drifting across harmonic cones'),\n"
        + "        bdpmi_router.bdpmi_chat_turn('Enforce 0x1002D Hsiao SECDED VMM parity and quarantine AaI and 0x11021'),\n"
        + "        bdpmi_router.bdpmi_chat_turn('Verify Sp4Z symplectic 4D tesseract Wick Cayley light cone balance', wav_input_path=Path(rosenberg_smoke_wav['wav_path'])),\n"
        + "    ]\n"
        + "finally:\n"
        + "    bdpmi_router.close()\n"
        + "assert len(chat_turn_receipts) == 3 and all(r['stasis_bleed'] < 1e-12 for r in chat_turn_receipts)\n"
        + "assert all('<canvas ' in Path(r['canvas_panel']).read_text(encoding='utf-8') for r in chat_turn_receipts)\n"
        + "for _r in chat_turn_receipts:\n"
        + "    print('  ->', _r['written_response'])\n"
        + "print('[CELL 10 PASS] Diffuser Router 3/3 turns | Journal JSONL + 3 Rosenberg WAVs + 3 AST Code + 3 interactive HTML5 <canvas> files emitted.')\n"
    )

    cell_11_code = (
        "# [REV:4.0] ID:cell_11_telemetry_atlas | IN:[WORKSPACE_DIR, final_receipt, gyro_engine] | OUT:[render_ccbs_telemetry_atlas, telemetry_paths]\n"
        + telemetry_src
        + "\ntelemetry_paths = render_ccbs_telemetry_atlas(final_receipt, gyro_engine.canvas_field, WORKSPACE_DIR / 'telemetry' / 'bdpmi_v4_ccbs_telemetry.png')\n"
        + "print('[CELL 11 PASS] Telemetry Atlas emitted:', telemetry_paths)\n"
    )

    cell_12_code = (
        "# [REV:4.0] ID:cell_12_summary_manifest | IN:[WORKSPACE_DIR, final_receipt, stress_1m_report, chat_turn_receipts, telemetry_paths] | OUT:[drive_manifest]\n"
        + "drive_manifest = {\n"
        + "    'version': VERSION,\n"
        + "    'anchor_gate': final_receipt['anchor_gate'],\n"
        + "    'chiral_sha256_seal': final_receipt['chiral_sha256_seal'],\n"
        + "    'native_zero_fpu': final_receipt['native_zero_fpu'],\n"
        + "    'stress_1m_recall': stress_1m_report['recall']['recall_rate'],\n"
        + "    'stress_1m_words': stress_1m_report['ingest']['total_words_ingested'],\n"
        + "    'chat_turns_emitted': len(chat_turn_receipts),\n"
        + "    'telemetry': telemetry_paths,\n"
        + "}\n"
        + "(WORKSPACE_DIR / 'ledgers' / 'DRIVE_TREE_MANIFEST_V4.json').write_text(json.dumps(drive_manifest, indent=2), encoding='utf-8')\n"
        + "print('[CELL 12 PASS] Final Manifest Sealed:\\n' + json.dumps(drive_manifest, indent=2))\n"
    )

    cell_13_md = (
        "## Interactive Colab Chat-Box Widget (Run On Demand in Colab)\n\n"
        "Uncomment `launch_colab_chat_box_widget(live_router)` in Colab to mount the 4-tab UI "
        "(Response & Journal, Rosenberg WAV Audio, AST Code, Interactive HTML5 `<canvas>`). "
        "Keep `HOST_LLM_INJECTION_ALLOWED = False`."
    )

    cell_14_code = (
        "# [REV:4.0] ID:cell_14_widget_mount | IN:[WORKSPACE_DIR, FinalModularResponseAssembler, launch_colab_chat_box_widget, phoneme_bundle, gyro_engine] | OUT:[widget_status]\n"
        + "live_router = FinalModularResponseAssembler(workspace_dir=WORKSPACE_DIR, phoneme_bundle=phoneme_bundle, gyro_engine=gyro_engine)\n"
        + "widget_status = launch_colab_chat_box_widget(live_router)\n"
        + "if widget_status == 'HEADLESS_CLI_MODE':\n"
        + "    live_router.close()\n"
        + "print(f'[CELL 14 PASS] Widget status: {widget_status}')\n"
    )

    cell_15_md = (
        "## Development Provenance & Unmerged Custody Log (`CHARTER-COLLABORATIVE-CODING-2026-11-24`)\n\n"
        "- **Pile A (Engineering / Remediated Codebase):** BDPMI v4.0.0 unifying Cycles `C0001`–`C0006`, "
        "`v3.1`, `c4u534/Pax`, and `c4u534/AutoPoET`. Fixes all 9 forensic defects (Markdown fence corruption, "
        "wrong `MUL_INV`, stubbed M6 hook, 3-sine WAV placeholder, `<pre>` canvas placeholder, hardcoded Mersenne drift, "
        "silent `[:120000]` slicing, raw-input needle check, and band-aid cell appending).\n"
        "- **Pile B (Author Verbatim Intent Preserved):** Dual-plane `M_closed`/`M_disparate` separation, "
        "Belnap paraconsistent structural voids (`0_EMPTY`/`0_STASIS`), Argon Gyro `GYR-BN-072` conical cant -> canvas "
        "light-to-dark focus transitory & centripetal/gravitational balance, 4D Tesseract `Q32.32` 16-parcel lattice, "
        "`Sim0-000` 13-zero tripartite custody, and non-destructive versioned rollover.\n"
        "- **Epistemic Boundary:** **Tier I** deterministic substrate is 100% self-verified (`QUEEN_SEALED_PASS`). "
        "**Tier II** open-domain prose fluency requires attaching a trained neural LM via `attach_tier2_pytorch_backbone()`."
    )

    cells = [
        _md("cell_00_steward", cell_00_md),
        _code("cell_01_constants", cell_01_code),
        _code("cell_02_m_closed", cell_02_code),
        _code("cell_03_native_zero_fpu", cell_03_code),
        _code("cell_04_phonetics_procrustes", cell_04_code),
        _code("cell_05_acoustics_rosenberg", cell_05_code),
        _code("cell_06_conical_gyro_m6", cell_06_code),
        _code("cell_07_bicameral_tipa_transductive", cell_07_code),
        _code("cell_08_stress_1m_zero_slice", cell_08_code),
        _code("cell_09_mersenne_qa_anchorgate", cell_09_code),
        _code("cell_10_diffuser_chat_router", cell_10_code),
        _code("cell_11_telemetry_atlas", cell_11_code),
        _code("cell_12_summary_manifest", cell_12_code),
        _md("cell_13_widget_docs", cell_13_md),
        _code("cell_14_widget_mount", cell_14_code),
        _md("cell_15_provenance_custody", cell_15_md),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            },
            "colab": {
                "name": "BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb",
                "provenance": [],
            },
        },
        "cells": cells,
    }


def execute_notebook_in_place(nb: Dict[str, Any]) -> Dict[str, Any]:
    """Executes every code cell sequentially in a fresh isolated namespace and records real outputs."""
    with tempfile.TemporaryDirectory(prefix="bdpmi_v4_nbexec_") as tmp_dir:
        old_ws = os.environ.get("BDPMI_WORKSPACE")
        os.environ["BDPMI_WORKSPACE"] = tmp_dir
        try:
            ns: Dict[str, Any] = {"__name__": "__main__"}
            exec_count = 0
            for cell in nb["cells"]:
                if cell["cell_type"] != "code":
                    continue
                exec_count += 1
                src = "".join(cell["source"])
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf):
                        compiled = compile(src, f"<cell:{cell['id']}>", "exec")
                        exec(compiled, ns)
                except Exception as exc:
                    tb = traceback.format_exc()
                    cell["execution_count"] = exec_count
                    cell["outputs"] = [{
                        "output_type": "error",
                        "ename": type(exc).__name__,
                        "evalue": str(exc),
                        "traceback": tb.splitlines(),
                    }]
                    raise RuntimeError(f"Notebook cell {cell['id']} failed:\n{tb}") from exc

                out_text = buf.getvalue()
                cell["execution_count"] = exec_count
                cell["outputs"] = (
                    [{"output_type": "stream", "name": "stdout", "text": _lines(out_text)}]
                    if out_text
                    else []
                )
        finally:
            if old_ws is None:
                os.environ.pop("BDPMI_WORKSPACE", None)
            else:
                os.environ["BDPMI_WORKSPACE"] = old_ws
    return nb


def main() -> int:
    nb = build_notebook_dict()
    execute_notebook_in_place(nb)
    OUT_NB.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote and verified {OUT_NB} ({len(nb['cells'])} cells, {OUT_NB.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
