"""BDPMI v4.0.0 Zero-Dependency JSON-RPC 2.0 MCP Stdio Server & HTTP REST Adapter."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from .constants import HOST_LLM_INJECTION_ALLOWED, Q32_ONE, VERSION
from .diffuser_router import FinalModularResponseAssembler
from .m_closed import route_4d_q32_exact
from .mersenne_qa import run_full_verification_suite


MCP_TOOLS = [
    {
        "name": "bdpmi_chat_turn",
        "description": "Route a prompt through the zero-self-injection BDPMI v4.0.0 Diffuser Router (Journal + Rosenberg WAV + AST Code + HTML5 Light-Cone Canvas).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "modality_hint": {"type": "string", "default": "AUTO"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "bdpmi_verify_anchorgate",
        "description": "Execute the full BDPMI v4.0.0 5-Stressor, Red-Team, zero-FPU C11/Rust, AST anti-cheat, and AnchorGate verification suite.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "bdpmi_query_tesseract4d",
        "description": "Route a 4D coordinate (x, y, z, w in [-2, 2]) via bit-exact Q32.32 dual-manifold Tesseract geometry (Inner Sphere 1..8 vs Outer Cube 9..16).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
                "w": {"type": "number", "default": 0.0},
            },
            "required": ["x", "y", "z"],
        },
    },
]


class BDPMIMCPHandler:
    """Handles JSON-RPC 2.0 MCP requests over stdio or HTTP without external SDK dependencies."""

    def __init__(self, workspace_dir: Optional[Path] = None) -> None:
        self.router = FinalModularResponseAssembler(workspace_dir=workspace_dir)

    def close(self) -> None:
        self.router.close()

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "bdpmi-sovereign-mcp", "version": VERSION},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                if name == "bdpmi_chat_turn":
                    rec = self.router.bdpmi_chat_turn(
                        str(args.get("prompt", "")),
                        modality_hint=str(args.get("modality_hint", "AUTO")),
                    )
                    payload = rec
                elif name == "bdpmi_verify_anchorgate":
                    payload = run_full_verification_suite(workspace_dir=self.router.workspace_dir)
                elif name == "bdpmi_query_tesseract4d":
                    x = int(float(args["x"]) * Q32_ONE)
                    y = int(float(args["y"]) * Q32_ONE)
                    z = int(float(args["z"]) * Q32_ONE)
                    w = int(float(args.get("w", 0.0)) * Q32_ONE)
                    payload = route_4d_q32_exact(x, y, z, w)
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def main_mcp_stdio() -> None:
    handler = BDPMIMCPHandler()
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            resp = handler.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        handler.close()


def serve_http(host: str = "127.0.0.1", port: int = 8765, workspace_dir: Optional[Path] = None) -> None:
    handler = BDPMIMCPHandler(workspace_dir=workspace_dir)

    class _ReqHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "version": VERSION, "host_llm_injection_allowed": HOST_LLM_INJECTION_ALLOWED})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/mcp":
                resp = handler.handle_request(body)
                self._send_json(200, resp if resp is not None else {"status": "accepted"})
            elif self.path == "/chat":
                rec = handler.router.bdpmi_chat_turn(str(body.get("prompt", "")), str(body.get("modality_hint", "AUTO")))
                self._send_json(200, rec)
            else:
                self._send_json(404, {"error": "not_found"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer((host, port), _ReqHandler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        handler.close()
