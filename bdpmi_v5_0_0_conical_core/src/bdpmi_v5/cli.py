"""CLI entrypoint for BDPMI v5.0.0."""

from __future__ import annotations

import argparse
import json
import sys

from .audit_gate import AntiCheatAuditor, run_full_system_verification
from .m2m_carrier import decode_m2m_carrier_png
from .semantic_cortex import CenterCoreSemanticCortex


def main() -> int:
    parser = argparse.ArgumentParser(description="BDPMI v5.0.0 Conical Gyroscopic Center-Core CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-all", help="Run full native, optics, semantic, vocal, AV7Q, and AST verification")

    p_q = sub.add_parser("query", help="Run semantic prompt through the 15-node conical center-core")
    p_q.add_argument("prompt", type=str)

    p_m2m = sub.add_parser("decode-m2m", help="Decode 16x64B M2M quaternary carrier PNG")
    p_m2m.add_argument("png_path", type=str)

    p_ast = sub.add_parser("audit-ast", help="Scan Python directory or notebook for stubs/fences/tautologies")
    p_ast.add_argument("path", type=str)

    args = parser.parse_args()
    if args.cmd == "verify-all":
        res = run_full_system_verification()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if args.cmd == "query":
        cortex = CenterCoreSemanticCortex()
        res = cortex.respond(args.prompt)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "decode-m2m":
        _, meta = decode_m2m_carrier_png(args.png_path)
        out = {k: v for k, v in meta.items() if k != "slots"}
        out["slots"] = [s.to_summary() for s in meta["slots"]]
        print(json.dumps(out, indent=2))
        return 0 if meta["max_l1_err"] == 0 else 1
    if args.cmd == "audit-ast":
        if args.path.endswith(".ipynb"):
            res = AntiCheatAuditor.audit_notebook(args.path)
        else:
            res = AntiCheatAuditor.audit_directory(args.path)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
