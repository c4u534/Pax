"""JSON-RPC 2.0 MCP stdio sidecar server for BDPMI v5.0.0."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

from . import DRAWING_NO, HOST_LLM_INJECTION_ALLOWED, VERSION
from .audit_gate import AntiCheatAuditor, run_full_system_verification
from .m2m_carrier import decode_m2m_carrier_png
from .semantic_cortex import CenterCoreSemanticCortex

TOOLS = [
    {
        "name": "conical_query",
        "description": "Route a natural-language prompt through the 15-node 8-median conical gyroscopic center-core with Codex 2.0 triadic reasoning.",
        "inputSchema": {
            "type": "object",
            "properties": {"prompt": {"type": "string"}, "top_k": {"type": "integer", "default": 3}},
            "required": ["prompt"],
        },
    },
    {
        "name": "switch_coupling_mode",
        "description": "Switch conical frustum coupling topology (4WAY_ROOT, BASE_TO_BASE, TIP_TO_TIP, TIP_TO_BASE) with verified 360-deg clearance.",
        "inputSchema": {
            "type": "object",
            "properties": {"mode": {"type": "string"}},
            "required": ["mode"],
        },
    },
    {
        "name": "decode_m2m_png",
        "description": "Decode a 4-fiducial 2-bit quaternary M2M PNG carrier into 16 x 64B BdpmiUnified64 structs.",
        "inputSchema": {
            "type": "object",
            "properties": {"png_path": {"type": "string"}},
            "required": ["png_path"],
        },
    },
    {
        "name": "verify_all",
        "description": "Run the complete BDPMI v5 zero-FPU C11/Rust/WASM, Q24, Procrustes, OAM optics, semantic, vocal, AV7Q, and AST audit.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_request(req: Dict[str, Any], cortex: CenterCoreSemanticCortex) -> Dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    try:
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "bdpmi-v5-conical-core", "version": VERSION, "drawing_no": DRAWING_NO},
                "capabilities": {"tools": {}},
                "host_llm_injection_allowed": HOST_LLM_INJECTION_ALLOWED,
            }
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            if name == "conical_query":
                payload = cortex.respond(str(args.get("prompt", "")), top_k=int(args.get("top_k", 3)))
            elif name == "switch_coupling_mode":
                payload = cortex.core.switch_coupling_mode(str(args.get("mode", "4WAY_ROOT")))
            elif name == "decode_m2m_png":
                _, meta = decode_m2m_carrier_png(str(args["png_path"]))
                payload = {
                    k: v for k, v in meta.items() if k != "slots"
                }
                payload["slots"] = [s.to_summary() for s in meta["slots"]]
            elif name == "verify_all":
                payload = run_full_system_verification()
            else:
                raise ValueError(f"Unknown tool: {name}")
            result = {"content": [{"type": "text", "text": json.dumps(payload)}]}
        elif method == "ping":
            result = {"ok": True, "version": VERSION}
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}


def main() -> None:
    cortex = CenterCoreSemanticCortex()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if "id" not in req:
            continue
        resp = handle_request(req, cortex)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
