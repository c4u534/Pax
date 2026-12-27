"""BDPMI v4.0.0 Argon Gyro GYR-BN-072 Conical Light-Cone, Helicoil, Canvas & Functional M6 Hook.

Remediates two major defects caught in BDPMI v3.1:
  1. make_m6_non_invasive_hook() is now a REAL functional forward hook (both PyTorch
     nn.Module and pure-NumPy callable compatible) that computes conical-cant locus
     tensile flex, light-to-dark focus gating, and bounded interstitial canvas
     return-to-origin residual modulation WITHOUT mutating any base weight tensor.
  2. render_lightcone_canvas_html() emits a genuine interactive HTML5 <canvas>
     visualization (never a <pre> JSON dump).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .constants import CCBS_PALETTE_16X9_V1, G0_FLOAT


class ConicalGyroLightConeEngine:
    """GYR-BN-072 Compound Biconical Spindles + 4-Shell Helicoil + Conical Cant -> Canvas."""

    STAGE_RINGS: int = 72
    SPIRAL_PITCH_DEG: float = 5.0
    BRIDGE_COLLAR_RATIO: float = 2.40 / 3.20
    PRUNE_MASK_THRESHOLD: float = 0.12
    RING_LATTICE_STATES: int = 6 ** 9
    DEFAULT_CANT_DEG: float = 27.0  # Nominal 27° conical cant envelope

    def __init__(self, canvas_side: int = 16, cant_deg: float = DEFAULT_CANT_DEG) -> None:
        assert abs(self.STAGE_RINGS * self.SPIRAL_PITCH_DEG - 360.0) < 1e-12
        assert Fraction(2, 5) + Fraction(3, 5) == 1
        assert Fraction(2, 3) + Fraction(1, 3) == 1
        assert Fraction(7, 8) + Fraction(1, 8) == 1
        assert self.RING_LATTICE_STATES == 10_077_696
        self.canvas_side = int(canvas_side)
        self.cant_deg = float(cant_deg)
        self.canvas_field = np.zeros((self.canvas_side, self.canvas_side), dtype=np.float64)
        self.vortex_sinks = np.zeros(4, dtype=np.float64)
        self.hook_history: List[Dict[str, float]] = []
        self.stage_cursor: int = 0

    def compute_conical_cant_dynamics(
        self, stage_idx: int, radial_tension: float = 1.0
    ) -> Dict[str, float]:
        """Models biconical cant projection, light-to-dark focus cycle, cardinal
        approach/egress/regress vectors, and centripetal vs gravitational balance."""
        ring = stage_idx % self.STAGE_RINGS
        phase_rad = math.radians(ring * self.SPIRAL_PITCH_DEG)
        cant_rad = math.radians(self.cant_deg)
        # Light-to-dark transitory focus duty cycle across the 360° ring
        light_focus = 0.5 * (1.0 + math.cos(phase_rad))
        dark_retention = 1.0 - light_focus
        # Cardinal approach (+x), egress (+y), regress (-x) co-planar axial components
        approach = math.cos(phase_rad) * math.cos(cant_rad)
        egress = math.sin(phase_rad) * math.cos(cant_rad)
        regress = -approach * (1.0 - G0_FLOAT)
        # Locus tensile flex scaled by bridge collar ratio
        locus_flex = radial_tension * (self.BRIDGE_COLLAR_RATIO + (1.0 - self.BRIDGE_COLLAR_RATIO) * light_focus)
        # Centripetal acceleration v_t^2 / r vs normalized gravitational pull g_n
        omega = math.radians(self.SPIRAL_PITCH_DEG)
        r_eff = max(0.25, self.BRIDGE_COLLAR_RATIO + 0.25 * math.sin(cant_rad))
        v_t = omega * r_eff * (1.0 + abs(radial_tension))
        a_centripetal = (v_t * v_t) / r_eff
        g_norm = math.sin(cant_rad) * (omega * omega) * r_eff
        eq_ratio = a_centripetal / max(1e-12, a_centripetal + g_norm)
        return {
            "stage_ring": float(ring),
            "phase_deg": round(math.degrees(phase_rad), 2),
            "cant_deg": round(self.cant_deg, 2),
            "light_focus": round(light_focus, 5),
            "dark_retention": round(dark_retention, 5),
            "cardinal_approach": round(approach, 5),
            "cardinal_egress": round(egress, 5),
            "cardinal_regress": round(regress, 5),
            "locus_tensile_flex": round(locus_flex, 5),
            "centripetal_accel": round(a_centripetal, 6),
            "gravitational_eq_ratio": round(eq_ratio, 5),
        }

    def apply_light_cone_mask(
        self, attn_logits: np.ndarray, stage_idx: int
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        n = attn_logits.shape[0]
        cant = self.compute_conical_cant_dynamics(stage_idx)
        phase_rad = math.radians(cant["phase_deg"])
        lo, hi = float(np.min(attn_logits)), float(np.max(attn_logits))
        norm = (attn_logits - lo) / max(1e-9, hi - lo)
        # Dynamic threshold modulates gently around PRUNE_MASK_THRESHOLD via conical cant light/dark cycle
        dyn_thresh = self.PRUNE_MASK_THRESHOLD * (0.90 + 0.20 * cant["dark_retention"])
        mask = norm >= dyn_thresh
        for i in range(n):
            mask[i, i] = True
        shunted_energy = float(np.sum(np.where(~mask, norm, 0.0)))
        v_idx = (stage_idx // 18) % 4
        # Conjugate opposite ±45° Faraday vortex sink pairing guarantees zero net precession torque
        self.vortex_sinks[v_idx] += shunted_energy * (1.0 / math.sqrt(2.0))
        self.vortex_sinks[(v_idx + 2) % 4] += shunted_energy * (1.0 / math.sqrt(2.0))
        gain = G0_FLOAT + 0.15 * math.cos(phase_rad)
        masked_logits = np.where(mask, attn_logits * gain, -1e9)
        net_torque = float(
            self.vortex_sinks[0] - self.vortex_sinks[2] + self.vortex_sinks[1] - self.vortex_sinks[3]
        )
        return masked_logits, {
            "stage_ring": int(cant["stage_ring"]),
            "phase_deg": cant["phase_deg"],
            "pruned_tile_fraction": round(float(np.mean(~mask)), 4),
            "vortex_net_precession_torque": round(net_torque, 12),
            "dyn_threshold": round(dyn_thresh, 5),
            "light_focus": cant["light_focus"],
            "dark_retention": cant["dark_retention"],
            "locus_tensile_flex": cant["locus_tensile_flex"],
            "gravitational_eq_ratio": cant["gravitational_eq_ratio"],
        }

    def paint_interstitial_canvas(
        self, token_coords: Sequence[Tuple[float, float, float]]
    ) -> Dict[str, Any]:
        buf = np.zeros_like(self.canvas_field)
        for x, y, amp in token_coords:
            gx = min(self.canvas_side - 1, max(0, int((x + 1.0) * 0.5 * self.canvas_side)))
            gy = min(self.canvas_side - 1, max(0, int((y + 1.0) * 0.5 * self.canvas_side)))
            buf[gy, gx] += abs(float(amp))
        dissem = 0.5 * buf + 0.125 * (
            np.roll(buf, 1, 0) + np.roll(buf, -1, 0) + np.roll(buf, 1, 1) + np.roll(buf, -1, 1)
        )
        self.canvas_field = np.clip(G0_FLOAT * self.canvas_field + (1.0 - G0_FLOAT) * dissem, 0.0, 10.0)
        return {
            "canvas_energy_mean": round(float(np.mean(self.canvas_field)), 5),
            "canvas_peak": round(float(np.max(self.canvas_field)), 5),
            "bounded": bool(np.all(np.isfinite(self.canvas_field)) and np.max(self.canvas_field) <= 10.0),
        }

    def modulate_activations_numpy(self, arr: np.ndarray, alpha_blend: float = 0.15) -> np.ndarray:
        """Applies genuine conical light-cone gating + interstitial canvas return-to-origin blend."""
        x = np.asarray(arr, dtype=np.float64)
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1]) if x.ndim >= 2 else x.reshape(1, -1)
        t_len, d_dim = flat.shape
        stage = self.stage_cursor % self.STAGE_RINGS
        self.stage_cursor += 1
        cant = self.compute_conical_cant_dynamics(stage, radial_tension=float(np.mean(np.abs(flat)) + 1e-6))

        # Project tokens onto 2D conical cant plane -> paint interstitial canvas
        norms = np.linalg.norm(flat, axis=1) + 1e-9
        u_dir = flat / norms[:, None]
        if d_dim >= 2:
            coords = [
                (
                    float(u_dir[i, 0]) * cant["cardinal_approach"] - float(u_dir[i, 1]) * cant["cardinal_egress"],
                    float(u_dir[i, 1]) * cant["cardinal_approach"] + float(u_dir[i, 0]) * cant["cardinal_egress"],
                    float(norms[i]),
                )
                for i in range(t_len)
            ]
        else:
            coords = [(float(u_dir[i, 0]), 0.0, float(norms[i])) for i in range(t_len)]
        canv_rep = self.paint_interstitial_canvas(coords)

        # Compute Gram affinity across positions and prune via conical light cone
        sim = u_dir @ u_dir.T
        masked_sim, cone_rep = self.apply_light_cone_mask(sim, stage)
        shifted = masked_sim - np.max(masked_sim, axis=-1, keepdims=True)
        w = np.exp(shifted)
        w /= np.sum(w, axis=-1, keepdims=True) + 1e-12
        routed = w @ flat

        # Bounded return-to-origin feedback weighted by light/dark focus cycle & canvas peak
        focus_gain = G0_FLOAT * (0.5 + 0.5 * cant["light_focus"])
        eff_blend = max(0.02, min(0.45, alpha_blend * (0.6 + 0.4 * focus_gain)))
        out = (1.0 - eff_blend) * flat + eff_blend * (routed * cant["locus_tensile_flex"])

        # Preserve per-token L2 energy envelope to stay non-invasive on frozen backbones
        out_norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        energy_cap = norms[:, None] * (1.0 + 0.08 * cant["light_focus"])
        scale = np.minimum(1.0, energy_cap / out_norms)
        out = out * scale

        self.hook_history.append({
            "stage_ring": float(cone_rep["stage_ring"]),
            "pruned_tile_fraction": float(cone_rep["pruned_tile_fraction"]),
            "vortex_net_torque": float(cone_rep["vortex_net_precession_torque"]),
            "canvas_peak": float(canv_rep["canvas_peak"]),
            "locus_tensile_flex": float(cant["locus_tensile_flex"]),
            "eff_blend": round(eff_blend, 5),
        })
        return out.reshape(orig_shape)

    def make_m6_non_invasive_hook(self, alpha_blend: float = 0.15):
        """Returns a REAL functional non-invasive forward hook for PyTorch or NumPy modules.

        Applies conical light-cone attention gating and interstitial canvas modulation
        to forward-pass activations while leaving all module weight tensors 100% frozen.
        """
        def _m6_hook(module: Any, inputs: Any, output: Any) -> Any:
            _ = (module, inputs)
            # PyTorch tensor detection without requiring torch at import time
            if hasattr(output, "detach") and hasattr(output, "cpu") and hasattr(output, "numpy"):
                device = output.device
                dtype = output.dtype
                arr = output.detach().cpu().numpy()
                mod_arr = self.modulate_activations_numpy(arr, alpha_blend=alpha_blend)
                import torch  # local optional import only when invoked with a real Torch tensor
                return torch.as_tensor(mod_arr, device=device, dtype=dtype)
            if isinstance(output, np.ndarray):
                return self.modulate_activations_numpy(output, alpha_blend=alpha_blend)
            if isinstance(output, tuple) and len(output) > 0:
                first = output[0]
                if hasattr(first, "detach") and hasattr(first, "cpu") and hasattr(first, "numpy"):
                    arr = first.detach().cpu().numpy()
                    mod_arr = self.modulate_activations_numpy(arr, alpha_blend=alpha_blend)
                    import torch
                    return (torch.as_tensor(mod_arr, device=first.device, dtype=first.dtype),) + output[1:]
                if isinstance(first, np.ndarray):
                    return (self.modulate_activations_numpy(first, alpha_blend=alpha_blend),) + output[1:]
            raise TypeError(f"M6 hook received unsupported activation type: {type(output).__name__}")

        return _m6_hook

    def render_lightcone_canvas_html(
        self, turn_id: int, modality: str, block_gf16: str, stage_idx: Optional[int] = None
    ) -> str:
        """Emits a real standalone interactive HTML5 <canvas> conical light-cone visualizer."""
        st = self.stage_cursor if stage_idx is None else stage_idx
        cant = self.compute_conical_cant_dynamics(st)
        payload = {
            "turn": turn_id,
            "modality": modality,
            "block": block_gf16,
            "stageRing": int(cant["stage_ring"]),
            "phaseDeg": cant["phase_deg"],
            "cantDeg": cant["cant_deg"],
            "lightFocus": cant["light_focus"],
            "darkRetention": cant["dark_retention"],
            "locusFlex": cant["locus_tensile_flex"],
            "approach": cant["cardinal_approach"],
            "egress": cant["cardinal_egress"],
            "regress": cant["cardinal_regress"],
            "gravEqRatio": cant["gravitational_eq_ratio"],
            "vortexSinks": [round(float(v), 4) for v in self.vortex_sinks],
            "field": np.round(self.canvas_field, 4).tolist(),
            "palette": CCBS_PALETTE_16X9_V1,
        }
        data_json = json.dumps(payload)
        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>BDPMI v4.0 Turn {turn_id:03d} — GYR-BN-072 Light-Cone Canvas</title>"
            "<style>"
            "body{margin:0;padding:18px;background:#0B121E;color:#EAF2FA;font-family:ui-monospace,monospace;}"
            ".hdr{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #4D7C96;padding-bottom:8px;margin-bottom:14px;}"
            ".grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;}"
            ".card{background:#142030;border:1px solid #4D7C96;border-radius:8px;padding:12px;}"
            "canvas{width:100%;height:300px;display:block;border-radius:6px;background:#080E17;}"
            ".ctrl{margin-top:10px;display:flex;gap:12px;align-items:center;font-size:12px;color:#9BB2C9;}"
            ".kpi{font-size:12px;color:#66BBB2;margin-top:8px;line-height:1.5;}"
            "</style></head><body>"
            f"<div class='hdr'><h3>BDPMI v4.0 · GYR-BN-072 Conical Light-Cone Canvas · Turn {turn_id:03d}</h3>"
            f"<span>{modality} · GF16 {block_gf16}</span></div>"
            "<div class='grid'>"
            "<div class='card'><div><b>Biconical Cant &amp; ±45° Faraday Vortex Sinks</b></div>"
            "<canvas id='coneCanvas' width='480' height='320'></canvas>"
            "<div class='ctrl'>Stage Ring: <input id='ringSlider' type='range' min='0' max='71' value='"
            f"{int(cant['stage_ring'])}'><span id='ringLbl'>{int(cant['stage_ring']) * 5}°</span>"
            "<button id='animBtn'>Pause</button></div></div>"
            "<div class='card'><div><b>16×16 Interstitial Light-Painted Heatmap</b></div>"
            "<canvas id='heatCanvas' width='480' height='320'></canvas>"
            "<div class='kpi' id='kpiBox'></div></div>"
            "</div>"
            f"<script>const D={data_json};"
            "const c1=document.getElementById('coneCanvas'),x1=c1.getContext('2d');"
            "const c2=document.getElementById('heatCanvas'),x2=c2.getContext('2d');"
            "const sl=document.getElementById('ringSlider'),lbl=document.getElementById('ringLbl');"
            "const btn=document.getElementById('animBtn'),kpi=document.getElementById('kpiBox');"
            "let run=true,ang=D.stageRing;"
            "btn.onclick=()=>{run=!run;btn.textContent=run?'Pause':'Play';};"
            "sl.oninput=()=>{ang=+sl.value;draw();};"
            "function drawHeat(){const f=D.field,n=f.length,cw=c2.width/n,ch=c2.height/n;let mx=0.01;"
            "for(let r=0;r<n;r++)for(let c=0;c<n;c++)mx=Math.max(mx,f[r][c]);"
            "for(let r=0;r<n;r++)for(let c=0;c<n;c++){const v=f[r][c]/mx;"
            "const R=Math.round(11+v*209),G=Math.round(24+v*168),B=Math.round(42+v*136);"
            "x2.fillStyle=`rgb(${R},${G},${B})`;x2.fillRect(c*cw,r*ch,cw+0.5,ch+0.5);}}"
            "function draw(){const w=c1.width,h=c1.height,cx=w/2,cy=h/2,rad=112;"
            "x1.fillStyle='#080E17';x1.fillRect(0,0,w,h);"
            "x1.strokeStyle='#1E354D';x1.lineWidth=1;"
            "for(let i=0;i<72;i++){const a=i*5*Math.PI/180;"
            "x1.beginPath();x1.moveTo(cx+Math.cos(a)*rad*0.72,cy+Math.sin(a)*rad*0.72);"
            "x1.lineTo(cx+Math.cos(a)*rad,cy+Math.sin(a)*rad);x1.stroke();}"
            "for(let q=0;q<4;q++){const qa=(q*90+45)*Math.PI/180;"
            "x1.strokeStyle='#DC143C';x1.beginPath();x1.moveTo(cx,cy);"
            "x1.lineTo(cx+Math.cos(qa)*rad*1.12,cy+Math.sin(qa)*rad*1.12);x1.stroke();}"
            "const p=ang*5*Math.PI/180,cant=D.cantDeg*Math.PI/180;"
            "const lf=0.5*(1+Math.cos(p)),app=Math.cos(p)*Math.cos(cant),egr=Math.sin(p)*Math.cos(cant);"
            "x1.fillStyle=`rgba(102,187,178,${0.18+0.25*lf})`;"
            "x1.beginPath();x1.moveTo(cx,cy);x1.arc(cx,cy,rad,p-0.42,p+0.42);x1.closePath();x1.fill();"
            "x1.strokeStyle='#66BBB2';x1.lineWidth=2.4;x1.beginPath();x1.moveTo(cx,cy);"
            "x1.lineTo(cx+app*rad,cy+egr*rad);x1.stroke();"
            "x1.strokeStyle='#3689A0';x1.beginPath();x1.moveTo(cx,cy);"
            "x1.arc(cx,cy,rad*D.cantDeg/45,0,Math.PI*2);x1.stroke();"
            "lbl.textContent=`${Math.round(ang)*5}°`;"
            "kpi.innerHTML=`Stage Ring: ${Math.round(ang)}/72 | Cant: ${D.cantDeg}° | Light Focus: ${lf.toFixed(3)} | Dark Ret: ${(1-lf).toFixed(3)}<br>`+"
            "`Locus Flex: ${D.locusFlex} | Grav Eq Ratio: ${D.gravEqRatio}<br>`+"
            "`Faraday Sinks: [${D.vortexSinks.join(', ')}]`;}drawHeat();draw();"
            "setInterval(()=>{if(run){ang=(ang+0.35)%72;sl.value=Math.floor(ang);draw();}},60);"
            "</script></body></html>"
        )
