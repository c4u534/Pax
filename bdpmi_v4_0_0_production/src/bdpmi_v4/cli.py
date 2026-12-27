"""BDPMI v4.0.0 Full-Stack CLI Entry Point."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional

from .bicameral_tipa import TransductiveContextEnhancer
from .conical_gyro import ConicalGyroLightConeEngine
from .diffuser_router import FinalModularResponseAssembler
from .mersenne_qa import AntiCheatAuditor, run_full_verification_suite
from .server import serve_http
from .telemetry_plots import render_ccbs_telemetry_atlas


def _run_stress_1m(total_words: int = 750_000) -> dict:
    """TRUE zero-slice single-cycle 1,000,000-token ingestion & substrate-only needle recall."""
    n_alpha = "AcousticAnchorAlpha"
    n_mid = "HsiaoSymplecticTesseract"
    n_end = "Z0GaloisIrreducibleNeedle"
    base_words = (
        "The conical gyro spindle rotates at five degrees spiral pitch producing "
        "a precise geometric closure over Plane Mclosed"
    ).split()
    block_size = 1000
    block = (base_words * (block_size // len(base_words) + 1))[:block_size]
    num_blocks = max(30, total_words // block_size)

    word_list: List[str] = []
    for b_idx in range(num_blocks):
        if b_idx == 10:
            word_list.append(n_alpha)
        elif b_idx == num_blocks // 2:
            word_list.append(n_mid)
        elif b_idx == num_blocks - 10:
            word_list.append(n_end)
        word_list.extend(block)
    colossal_text = " ".join(word_list)
    del word_list

    t0 = time.perf_counter()
    enhancer = TransductiveContextEnhancer(frame_size=1024, vmm_slots=2048)
    try:
        ingest_rep = enhancer.ingest_full_corpus(colossal_text, remember_unique_vocab=True)
        # Drop the raw input string completely before performing substrate-only needle recall
        del colossal_text
        recall_rep = enhancer.recall_needles_from_substrate([n_alpha, n_mid, n_end], context_radius=3)
    finally:
        enhancer.close()
    dt = time.perf_counter() - t0
    return {"elapsed_sec": round(dt, 3), "ingest": ingest_rep, "recall": recall_rep}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="bdpmi-cli", description="BDPMI v4.0.0 Sovereign Full-Stack CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Run full AnchorGate verification suite")
    p_ver.add_argument("--workspace", type=Path, default=Path("./bdpmi_v4_workspace"))

    p_chat = sub.add_parser("chat", help="Route a prompt through FinalModularResponseAssembler")
    p_chat.add_argument("prompt", type=str)
    p_chat.add_argument("--modality", type=str, default="AUTO")
    p_chat.add_argument("--workspace", type=Path, default=Path("./bdpmi_v4_workspace"))

    p_s1m = sub.add_parser("stress-1m", help="Run zero-slice single-cycle ~1M-token substrate recall stress test")
    p_s1m.add_argument("--words", type=int, default=750_000)

    p_ast = sub.add_parser("audit-ast", help="Run AntiCheatAuditor over package and optional notebook")
    p_ast.add_argument("--notebook", type=Path, default=None)

    p_tel = sub.add_parser("render-telemetry", help="Verify and emit CCBS-16x9-v1 telemetry atlas")
    p_tel.add_argument("--out", type=Path, default=Path("./bdpmi_v4_workspace/telemetry/bdpmi_v4_ccbs_telemetry.png"))

    p_srv = sub.add_parser("serve-http", help="Launch zero-dependency HTTP REST + /mcp adapter")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--workspace", type=Path, default=Path("./bdpmi_v4_workspace"))

    args = parser.parse_args(argv)
    if args.cmd == "verify":
        rep = run_full_verification_suite(workspace_dir=args.workspace)
        print(json.dumps(rep, indent=2))
        return 0 if rep["anchor_gate"] == "QUEEN_SEALED_PASS" else 1
    if args.cmd == "chat":
        router = FinalModularResponseAssembler(workspace_dir=args.workspace)
        try:
            rec = router.bdpmi_chat_turn(args.prompt, modality_hint=args.modality)
        finally:
            router.close()
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "stress-1m":
        rep = _run_stress_1m(total_words=args.words)
        print(json.dumps(rep, indent=2))
        return 0 if rep["recall"]["recall_rate"] == 1.0 else 1
    if args.cmd == "audit-ast":
        pkg_rep = AntiCheatAuditor.audit_package_dir(Path(__file__).resolve().parent)
        out = {"package": pkg_rep}
        ok = pkg_rep["clean"]
        if args.notebook is not None:
            nb_rep = AntiCheatAuditor.audit_notebook_file(args.notebook)
            out["notebook"] = nb_rep
            ok = ok and nb_rep["clean"]
        print(json.dumps(out, indent=2))
        return 0 if ok else 1
    if args.cmd == "render-telemetry":
        rep = run_full_verification_suite(workspace_dir=args.out.parent.parent)
        gyro = ConicalGyroLightConeEngine(canvas_side=16)
        gyro.paint_interstitial_canvas([(-0.4, 0.2, 0.9), (0.5, -0.3, 1.2), (0.0, 0.0, 0.8421)])
        paths = render_ccbs_telemetry_atlas(rep, gyro.canvas_field, args.out)
        print(json.dumps({"receipt": rep["anchor_gate"], "artifacts": paths}, indent=2))
        return 0
    if args.cmd == "serve-http":
        serve_http(host=args.host, port=args.port, workspace_dir=args.workspace)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
