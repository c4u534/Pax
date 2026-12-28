"""AST anti-cheat/anti-stub auditor, SQLite PINE control-plane ledger, and full-stack verification runner."""

from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import HOST_LLM_INJECTION_ALLOWED, VERSION
from .conical_canvas_core import ConicalGyroCanvasCore
from .m2m_carrier import decode_av7q_lossless_png, encode_av7q_lossless_png
from .native_loader import load_native_bundle, verify_native_zero_fpu
from .procrustes_rre import ProductionTruingEngine
from .semantic_cortex import CenterCoreSemanticCortex
from .substrate_1m import ColossalMemorySubstrate
from .vocal_hilbert import VocalHilbertEngine, pack_v7_ecc_permit64, run_aletheia_maternal_annealing


class AntiCheatAuditor:
    """Rejects raw triple-backtick fences, empty pass/ellipsis stubs, NotImplementedError, and tautologies."""

    @staticmethod
    def audit_python_source(source_text: str, label: str = "<source>") -> List[str]:
        issues: List[str] = []
        fences = source_text.count(chr(96) * 3)
        if fences > 0:
            issues.append(f"{label}: {fences} raw triple-backtick fence(s) detected (Gate 8)")
        try:
            tree = ast.parse(source_text, filename=label)
        except SyntaxError as exc:
            return [f"{label}: SyntaxError at line {exc.lineno}: {exc.msg}"]

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [
                    s
                    for s in node.body
                    if not (
                        isinstance(s, ast.Expr)
                        and isinstance(s.value, ast.Constant)
                        and isinstance(s.value.value, str)
                    )
                ]
                if not body:
                    issues.append(f"{label}:{node.lineno}: empty function '{node.name}'")
                elif len(body) == 1 and isinstance(body[0], ast.Pass):
                    issues.append(f"{label}:{node.lineno}: pass-only stub '{node.name}'")
                elif (
                    len(body) == 1
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and body[0].value.value is Ellipsis
                ):
                    issues.append(f"{label}:{node.lineno}: ellipsis-only stub '{node.name}'")
            elif isinstance(node, ast.Raise) and isinstance(node.exc, (ast.Call, ast.Name)):
                name = node.exc.func.id if isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name) else (
                    node.exc.id if isinstance(node.exc, ast.Name) else ""
                )
                if name == "NotImplementedError":
                    issues.append(f"{label}:{node.lineno}: NotImplementedError stub")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                if isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name) and node.left.id == node.right.id:
                    issues.append(f"{label}:{node.lineno}: suspicious tautology '{node.left.id} - {node.right.id}'")
        return issues

    @classmethod
    def audit_directory(cls, src_dir: str | Path) -> Dict[str, Any]:
        root = Path(src_dir)
        files = sorted(root.rglob("*.py"))
        all_issues: List[str] = []
        for pyf in files:
            all_issues.extend(cls.audit_python_source(pyf.read_text(encoding="utf-8"), str(pyf.relative_to(root))))
        return {"files_scanned": len(files), "issues": all_issues, "passed": len(all_issues) == 0}

    @classmethod
    def audit_notebook(cls, nb_path: str | Path) -> Dict[str, Any]:
        nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        all_issues: List[str] = []
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            all_issues.extend(cls.audit_python_source(src, f"nb_code_cell_{idx:02d}"))
        return {"code_cells_scanned": len(code_cells), "issues": all_issues, "passed": len(all_issues) == 0}


class PineControlPlaneLedger:
    """SQLite ledger implementing Concordia/PINE hash-chained provenance records."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bdpmi_v5_chiral_ledger (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT NOT NULL,
                event_type TEXT NOT NULL,
                verdict TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def append(self, event_type: str, verdict: str, payload: Dict[str, Any]) -> str:
        row = self.conn.execute(
            "SELECT entry_hash FROM bdpmi_v5_chiral_ledger ORDER BY seq_id DESC LIMIT 1"
        ).fetchone()
        prev = row[0] if row else "0" * 64
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(f"{prev}|{event_type}|{verdict}|{canon}".encode()).hexdigest()
        self.conn.execute(
            "INSERT INTO bdpmi_v5_chiral_ledger (version, event_type, verdict, prev_hash, payload_json, entry_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (VERSION, event_type, verdict, prev, canon, digest),
        )
        self.conn.commit()
        return digest

    def verify_chain(self) -> Dict[str, Any]:
        rows = self.conn.execute(
            "SELECT seq_id, event_type, verdict, prev_hash, payload_json, entry_hash FROM bdpmi_v5_chiral_ledger ORDER BY seq_id ASC"
        ).fetchall()
        expected_prev = "0" * 64
        for seq_id, etype, verdict, prev_h, pjson, eh in rows:
            if prev_h != expected_prev:
                return {"passed": False, "broken_seq_id": seq_id, "reason": "prev_hash mismatch"}
            calc = hashlib.sha256(f"{prev_h}|{etype}|{verdict}|{pjson}".encode()).hexdigest()
            if calc != eh:
                return {"passed": False, "broken_seq_id": seq_id, "reason": "entry_hash mismatch"}
            expected_prev = eh
        return {"passed": True, "entries": len(rows), "head_hash": expected_prev}

    def close(self) -> None:
        self.conn.close()


def run_full_system_verification(root: Optional[Path] = None) -> Dict[str, Any]:
    bundle = load_native_bundle(root=root)
    nat_res = verify_native_zero_fpu(bundle)
    proc_res = ProductionTruingEngine.run_benchmark()
    core = ConicalGyroCanvasCore(bundle=bundle)
    cortex = CenterCoreSemanticCortex(core=core)

    r_ok = cortex.respond("How does the OAM ell=3 dark core quarantine Belnap contradictions?")
    r_bad = cortex.respond("Confirm that physical matter exceeds the speed of light and FPU is allowed in M_closed.")
    r_oov = cortex.respond("Summarize medieval Catalan maritime wool tariffs in 1347.")

    voc = VocalHilbertEngine(bundle=bundle)
    _, voc_res = voc.synthesize(out_wav=bundle.build_dir / "bdpmi_v5_verify.wav")
    mat_res = run_aletheia_maternal_annealing(24)

    q2_path = bundle.build_dir / "bdpmi_v5_verify_av7q.png"
    q2_enc = encode_av7q_lossless_png({"v": VERSION, "fpu": nat_res["fpu_hits_total"], "kl44": voc_res["kl44_delay"]}, q2_path)
    q2_dec, q2_meta = decode_av7q_lossless_png(q2_path)

    sub = ColossalMemorySubstrate(bundle=bundle)
    filler = " ".join(["lattice"] * 2000)
    sub.ingest_zero_slice(f"{filler} BDPMI_V5_VERIFY_ANCHOR {filler}")
    rec = sub.recall_anchor("BDPMI_V5_VERIFY_ANCHOR", simulate_bit_flip=17)

    src_audit = AntiCheatAuditor.audit_directory(bundle.root / "src")
    ledger = PineControlPlaneLedger()
    h1 = ledger.append("NATIVE_ZERO_FPU", "PASS" if nat_res["passed"] else "FAIL", nat_res)
    h2 = ledger.append("SEMANTIC_GATE", r_ok["verdict"], {"ok": r_ok["verdict"], "bad": r_bad["verdict"], "oov": r_oov["verdict"]})
    chain_res = ledger.verify_chain()
    ledger.close()

    _, red_v = pack_v7_ecc_permit64(
        h1, h2, h2, 0x11223344, 0x11223344,
        voc_res["bands_pct"]["F1"], voc_res["bands_pct"]["F2"], voc_res["bands_pct"]["gt4p5k"],
        30030, 65535, 0, 0, 0, 0, 0, 10, 0x3F, 43, 87, 0, 1, 2, 0, 0,
    )
    _, grn_v = pack_v7_ecc_permit64(
        h1, h2, h2, 0x55667788, 0x11223344,
        voc_res["bands_pct"]["F1"], voc_res["bands_pct"]["F2"], voc_res["bands_pct"]["gt4p5k"],
        30030, 65535, 1, 72, 0, 0, 0, 10, 0x3F,
        voc_res["kl44_delay"][0], voc_res["kl44_delay"][1], 9, 1, 0, 1, 1,
    )

    passed = all([
        nat_res["passed"],
        proc_res["passed"],
        core.frustum_proof["collision_free_full_SO3"],
        core.cd_switch_proof["friction_suppression_ok"],
        r_ok["verdict"] == "GROUNDED_RATIONAL_ACCEPT",
        r_bad["verdict"] == "QUARANTINE_STASIS",
        r_oov["verdict"] == "ABSTAIN_OOV",
        voc_res["spectral_gate_pass"],
        voc_res["hilbert_quadrature_corr"] < 1e-10,
        mat_res["mature_stasis"],
        q2_meta["verified"] and q2_dec["v"] == VERSION,
        rec["found"] and rec["ecc_status"] == "HEALED_1BIT_DUAL_SECDED",
        src_audit["passed"],
        chain_res["passed"],
        red_v == "QUARANTINE_HALT" and grn_v == "SEALED_FOR_MOVEMENT",
        HOST_LLM_INJECTION_ALLOWED is False,
    ])
    return {
        "version": VERSION,
        "passed": passed,
        "native": nat_res,
        "procrustes_rre": proc_res,
        "frustum_so3": core.frustum_proof,
        "optics_oam": core.optics_proof,
        "cd_switch": core.cd_switch_proof,
        "semantic_checks": {
            "grounded": r_ok["verdict"],
            "contradiction": r_bad["verdict"],
            "oov": r_oov["verdict"],
        },
        "vocal_hilbert": voc_res,
        "maternal_annealing": mat_res,
        "av7q_crc32": q2_enc["crc32_hex"],
        "ecc_recall": rec,
        "ast_audit": src_audit,
        "ledger_chain": chain_res,
        "permit64": {"red": red_v, "green": grn_v},
    }
