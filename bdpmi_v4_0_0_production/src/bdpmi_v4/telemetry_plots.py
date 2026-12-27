"""BDPMI v4.0.0 CCBS-16x9-v1 6-Panel Telemetry Atlas Renderer.

Uses matplotlib when available; falls back cleanly to standalone SVG generation
so headless minimal environments still emit valid visual telemetry artifacts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from .constants import CCBS_PALETTE_16X9_V1, G0_FLOAT


def _render_svg_fallback(
    receipt: Dict[str, Any], canvas_field: np.ndarray, out_svg: Path
) -> str:
    pal = CCBS_PALETTE_16X9_V1
    wick = receipt.get("wick_curve", [])
    probes = receipt.get("mersenne_probes", [])
    sc = receipt.get("reasoning_scorecard", {})
    axes_vals = [
        ("Phonetic", sc.get("axis_1_phonetic_discrimination", 0.0)),
        ("Ortho/Syn", sc.get("axis_2_orthographic_syntactic_awareness", 0.0)),
        ("StasisQ", sc.get("axis_3_paraconsistent_quarantine", 0.0)),
        ("Bicameral", sc.get("axis_4_bicameral_modality_articulation", 0.0)),
        ("VolChain", sc.get("axis_5_volumetric_blockchain_integrity", 0.0)),
    ]
    w, h = 1280, 720
    lines = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='{pal['bg_dark']}'/>",
        f"<text x='32' y='40' fill='{pal['text_light']}' font-family='monospace' font-size='20' font-weight='bold'>"
        f"BDPMI v4.0.0 Telemetry Atlas (CCBS-16x9-v1) — AnchorGate: {receipt.get('anchor_gate', 'UNKNOWN')}</text>",
        f"<text x='32' y='64' fill='{pal['accent_teal']}' font-family='monospace' font-size='13'>"
        f"Consistency={receipt.get('consistency', 0):.6f} | Fidelity={receipt.get('fidelity', 0):.6f} | "
        f"FPU Ops (C11/Rust)={receipt.get('native_zero_fpu', {}).get('c11_fpu_ops', -1)}/{receipt.get('native_zero_fpu', {}).get('rust_fpu_ops', -1)} | "
        f"64b Tamper={receipt.get('stressor_3_full_64bit_reg64_tamper', '')}</text>",
    ]

    # Panel 1: Wick-Cayley Curve
    px, py, pw, ph = 32, 92, 390, 270
    lines.append(f"<rect x='{px}' y='{py}' width='{pw}' height='{ph}' rx='8' fill='{pal['panel_bg']}' stroke='{pal['border_slate']}'/>")
    lines.append(f"<text x='{px+14}' y='{py+24}' fill='{pal['text_light']}' font-family='monospace' font-size='12'>1. WICK-CAYLEY Q16.16 TAU(x)</text>")
    if wick:
        pts = []
        for i, pt in enumerate(wick):
            x = px + 36 + i * ((pw - 64) / max(1, len(wick) - 1))
            y = py + ph - 34 - pt["tau_wick"] * (ph - 82)
            pts.append(f"{x:.1f},{y:.1f}")
            lines.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4' fill='{pal['accent_teal']}'/>")
            lines.append(f"<text x='{x-10:.1f}' y='{py+ph-16}' fill='{pal['text_muted']}' font-family='monospace' font-size='10'>{pt['label']}</text>")
        lines.append(f"<polyline fill='none' stroke='{pal['primary_cyan']}' stroke-width='2.5' points='{' '.join(pts)}'/>")
        gy = py + ph - 34 - G0_FLOAT * (ph - 82)
        lines.append(f"<line x1='{px+30}' y1='{gy:.1f}' x2='{px+pw-20}' y2='{gy:.1f}' stroke='{pal['alert_crimson']}' stroke-dasharray='5,4'/>")
        lines.append(f"<text x='{px+36}' y='{gy-5:.1f}' fill='{pal['alert_crimson']}' font-family='monospace' font-size='10'>G0=0.8421</text>")

    # Panel 2: 5-Axis Reasoning Scorecard
    px = 445
    lines.append(f"<rect x='{px}' y='{py}' width='{pw}' height='{ph}' rx='8' fill='{pal['panel_bg']}' stroke='{pal['border_slate']}'/>")
    lines.append(f"<text x='{px+14}' y='{py+24}' fill='{pal['text_light']}' font-family='monospace' font-size='12'>2. 5-AXIS REASONING (ZERO SELF-INJECTION)</text>")
    for i, (lbl, val) in enumerate(axes_vals):
        by = py + 54 + i * 39
        bw = max(4.0, float(val) * (pw - 160))
        lines.append(f"<text x='{px+14}' y='{by+16}' fill='{pal['text_muted']}' font-family='monospace' font-size='11'>{lbl}</text>")
        lines.append(f"<rect x='{px+96}' y='{by}' width='{bw:.1f}' height='22' rx='3' fill='{pal['accent_teal'] if val >= 0.9 else pal['primary_cyan']}'/>")
        lines.append(f"<text x='{px+102+bw:.1f}' y='{by+16}' fill='{pal['text_light']}' font-family='monospace' font-size='11'>{val:.4f}</text>")

    # Panel 3: Interstitial Canvas Heatmap
    px = 858
    lines.append(f"<rect x='{px}' y='{py}' width='{pw}' height='{ph}' rx='8' fill='{pal['panel_bg']}' stroke='{pal['border_slate']}'/>")
    lines.append(f"<text x='{px+14}' y='{py+24}' fill='{pal['text_light']}' font-family='monospace' font-size='12'>3. INTERSTITIAL LIGHT-PAINTED CANVAS</text>")
    n = canvas_field.shape[0]
    mx = max(0.01, float(np.max(canvas_field)))
    cw = (pw - 60) / n
    ch = (ph - 60) / n
    for r in range(n):
        for c in range(n):
            v = float(canvas_field[r, c]) / mx
            rv = int(11 + v * 209)
            gv = int(24 + v * 168)
            bv = int(42 + v * 136)
            lines.append(f"<rect x='{px+30+c*cw:.1f}' y='{py+40+r*ch:.1f}' width='{cw+0.4:.1f}' height='{ch+0.4:.1f}' fill='rgb({rv},{gv},{bv})'/>")

    # Panel 4: Mersenne Z-Latency Curve
    py2 = 392
    px = 32
    lines.append(f"<rect x='{px}' y='{py2}' width='600' height='292' rx='8' fill='{pal['panel_bg']}' stroke='{pal['border_slate']}'/>")
    lines.append(f"<text x='{px+14}' y='{py2+24}' fill='{pal['text_light']}' font-family='monospace' font-size='12'>4. MERSENNE HORIZON Z-LATENCY (REAL SHA-256 + PROCRUSTES)</text>")
    if probes:
        zmax = max(p["Z_latency_ms"] for p in probes) * 1.15
        pts = []
        for i, pr in enumerate(probes):
            x = px + 48 + i * (510 / max(1, len(probes) - 1))
            y = py2 + 250 - (pr["Z_latency_ms"] / max(1e-9, zmax)) * 190
            pts.append(f"{x:.1f},{y:.1f}")
            lines.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.5' fill='{pal['accent_teal']}'/>")
            lines.append(f"<text x='{x-16:.1f}' y='{py2+272}' fill='{pal['text_muted']}' font-family='monospace' font-size='10'>{pr['N_tokens']//1000}K</text>")
        lines.append(f"<polyline fill='none' stroke='{pal['primary_cyan']}' stroke-width='2.5' points='{' '.join(pts)}'/>")

    # Panel 5: GYR-BN-072 72-Stage Ring & Faraday Sinks
    px = 656
    lines.append(f"<rect x='{px}' y='{py2}' width='592' height='292' rx='8' fill='{pal['panel_bg']}' stroke='{pal['border_slate']}'/>")
    lines.append(f"<text x='{px+14}' y='{py2+24}' fill='{pal['text_light']}' font-family='monospace' font-size='12'>5. GYR-BN-072 72x5deg CONICAL RING &amp; 4D TESSERACT (8+8)</text>")
    cx, cy, rad = px + 165, py2 + 160, 96
    for i in range(72):
        a = math.radians(i * 5.0)
        lines.append(f"<line x1='{cx+math.cos(a)*rad*0.72:.1f}' y1='{cy+math.sin(a)*rad*0.72:.1f}' x2='{cx+math.cos(a)*rad:.1f}' y2='{cy+math.sin(a)*rad:.1f}' stroke='{pal['primary_cyan']}' stroke-width='1.2'/>")
    for q in range(4):
        qa = math.radians(q * 90 + 45)
        lines.append(f"<line x1='{cx}' y1='{cy}' x2='{cx+math.cos(qa)*rad*1.12:.1f}' y2='{cy+math.sin(qa)*rad*1.12:.1f}' stroke='{pal['alert_crimson']}' stroke-width='2'/>")
    tess = receipt.get("tesseract_occupancy", {})
    lines.append(f"<text x='{px+305}' y='{py2+108}' fill='{pal['accent_teal']}' font-family='monospace' font-size='13'>Inner Sphere: {tess.get('inner_active', 0)}/8</text>")
    lines.append(f"<text x='{px+305}' y='{py2+136}' fill='{pal['primary_cyan']}' font-family='monospace' font-size='13'>Outer Cube:   {tess.get('outer_active', 0)}/8</text>")
    lines.append(f"<text x='{px+305}' y='{py2+164}' fill='{pal['text_light']}' font-family='monospace' font-size='13'>Cubesphere:   {tess.get('cubesphere_sum', 0)} pts</text>")
    lines.append(f"<text x='{px+305}' y='{py2+192}' fill='{pal['text_muted']}' font-family='monospace' font-size='12'>Net Torque:   {receipt.get('vortex_net_precession_torque', 0.0):.2e}</text>")
    lines.append(f"<text x='{px+305}' y='{py2+220}' fill='{pal['text_muted']}' font-family='monospace' font-size='12'>M6 Delta:     {receipt.get('m6_hook_max_activation_delta', 0.0):.5f}</text>")
    lines.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(lines), encoding="utf-8")
    return str(out_svg)


def render_ccbs_telemetry_atlas(
    receipt: Dict[str, Any],
    canvas_field: np.ndarray,
    out_path: Path,
) -> Dict[str, str]:
    """Renders PNG via matplotlib if installed; always emits a clean vector SVG too."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path = out_path.with_suffix(".svg")
    _render_svg_fallback(receipt, canvas_field, svg_path)
    out: Dict[str, str] = {"svg_path": str(svg_path)}
    try:
        import matplotlib  # type: ignore[import-not-found]
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]

        pal = CCBS_PALETTE_16X9_V1
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor=pal["bg_dark"])
        fig.suptitle(
            f"BDPMI v4.0.0 CCBS-16x9-v1 Telemetry Atlas — {receipt.get('anchor_gate', 'UNKNOWN')}",
            color=pal["text_light"], fontsize=14, fontweight="bold",
        )
        for ax in axes.flat:
            ax.set_facecolor(pal["panel_bg"])
            ax.tick_params(colors=pal["text_muted"], labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(pal["border_slate"])

        wick = receipt.get("wick_curve", [])
        if wick:
            xs = list(range(len(wick)))
            ys = [p["tau_wick"] for p in wick]
            axes[0, 0].plot(xs, ys, color=pal["accent_teal"], marker="o", lw=2)
            axes[0, 0].axhline(G0_FLOAT, color=pal["alert_crimson"], ls="--", label="G0=0.8421")
            axes[0, 0].set_xticks(xs)
            axes[0, 0].set_xticklabels([p["label"] for p in wick])
            axes[0, 0].legend(facecolor=pal["panel_bg"], labelcolor=pal["text_light"], fontsize=8)
        axes[0, 0].set_title("1. Wick-Cayley Q16.16 tau(x)", color=pal["text_light"], fontsize=10)

        sc = receipt.get("reasoning_scorecard", {})
        labels = ["Phon", "Ortho", "Stasis", "Bicam", "Chain"]
        vals = [
            sc.get("axis_1_phonetic_discrimination", 0.0),
            sc.get("axis_2_orthographic_syntactic_awareness", 0.0),
            sc.get("axis_3_paraconsistent_quarantine", 0.0),
            sc.get("axis_4_bicameral_modality_articulation", 0.0),
            sc.get("axis_5_volumetric_blockchain_integrity", 0.0),
        ]
        axes[0, 1].barh(labels, vals, color=pal["accent_teal"])
        axes[0, 1].set_xlim(0.0, 1.08)
        axes[0, 1].set_title("2. 5-Axis Reasoning (Zero Injection)", color=pal["text_light"], fontsize=10)

        axes[0, 2].imshow(canvas_field, cmap="magma", aspect="auto")
        axes[0, 2].set_title("3. Interstitial Light-Painted Canvas", color=pal["text_light"], fontsize=10)

        probes = receipt.get("mersenne_probes", [])
        if probes:
            axes[1, 0].plot(
                [p["N_tokens"] for p in probes],
                [p["Z_latency_ms"] for p in probes],
                color=pal["primary_cyan"], marker="s", lw=2,
            )
            axes[1, 0].set_xscale("log")
        axes[1, 0].set_title("4. Mersenne Z-Latency (Real SHA-256)", color=pal["text_light"], fontsize=10)

        theta = np.linspace(0, 2 * math.pi, 73)
        axes[1, 1].plot(np.cos(theta), np.sin(theta), color=pal["primary_cyan"], lw=1.5)
        for q in range(4):
            qa = math.radians(q * 90 + 45)
            axes[1, 1].plot([0, 1.15 * math.cos(qa)], [0, 1.15 * math.sin(qa)], color=pal["alert_crimson"], lw=2)
        axes[1, 1].set_aspect("equal")
        axes[1, 1].set_title("5. GYR-BN-072 ±45deg Faraday Sinks", color=pal["text_light"], fontsize=10)

        axes[1, 2].axis("off")
        summary_lines = [
            f"Version: {receipt.get('version')}",
            f"AnchorGate: {receipt.get('anchor_gate')}",
            f"Consistency: {receipt.get('consistency')}",
            f"Fidelity: {receipt.get('fidelity')}",
            f"Delta_E: {receipt.get('delta_E')}",
            f"C11 FPU Ops: {receipt.get('native_zero_fpu', {}).get('c11_fpu_ops')}",
            f"Rust FPU Ops: {receipt.get('native_zero_fpu', {}).get('rust_fpu_ops')}",
            f"64b Tamper: {receipt.get('stressor_3_full_64bit_reg64_tamper')}",
            f"LOO Probe: {receipt.get('phoneme_loo_probe_acc')}",
            f"AST Clean: {receipt.get('ast_anti_cheat_audit', {}).get('clean')}",
        ]
        axes[1, 2].text(0.05, 0.90, "\n".join(summary_lines), va="top", color=pal["text_light"], family="monospace", fontsize=9.5)
        axes[1, 2].set_title("6. Cryptographic QA Receipt", color=pal["text_light"], fontsize=10)

        png_path = out_path.with_suffix(".png")
        plt.tight_layout()
        fig.savefig(str(png_path), dpi=130, facecolor=pal["bg_dark"])
        plt.close(fig)
        out["png_path"] = str(png_path)
    except ImportError:
        out["png_note"] = "matplotlib not installed; emitted standalone CCBS SVG telemetry atlas"
    return out
