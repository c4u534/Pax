"""BDPMI v4.0.0 Diffuser Router, Interactive Colab Chat-Box & Tier-II Non-Invasive Hook Harness."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .acoustics_rosenberg import RosenbergFormantSynthesizer, extract_wav_formant_energy_profile
from .bicameral_tipa import (
    BicameralCallosalAttentionBlock,
    TransductiveContextEnhancer,
    VolumetricTIPAEngine,
    metricize_intrinsic_token,
)
from .conical_gyro import ConicalGyroLightConeEngine
from .constants import HOST_LLM_INJECTION_ALLOWED, Q16_ONE, Q32_ONE, TAG_STASIS
from .m_closed import (
    EcpeDiffusionTokenizer,
    MatrixOfMatricesVMM,
    Sim0000TripartiteCustody,
    SomVqAutopoieticLattice,
    Tesseract16ParcelRouter,
)
from .phonetics_procrustes import (
    PhonemeProcrustesBundle,
    train_phoneme_procrustes_bundle,
    word_to_phonemes_44,
)


class FinalModularResponseAssembler:
    """Zero-self-injection multi-modal router separating Journal, Rosenberg WAV Audio,
    AST-checked Python code, and interactive HTML5 <canvas> Light-Cone visualizer."""

    def __init__(
        self,
        workspace_dir: Optional[Path] = None,
        phoneme_bundle: Optional[PhonemeProcrustesBundle] = None,
        gyro_engine: Optional[ConicalGyroLightConeEngine] = None,
    ) -> None:
        assert HOST_LLM_INJECTION_ALLOWED is False
        self.workspace_dir = Path(
            workspace_dir if workspace_dir is not None else os.environ.get("BDPMI_WORKSPACE", "./bdpmi_v4_workspace")
        )
        for sub in ("journal", "audio", "code", "canvas", "ledgers", "telemetry"):
            (self.workspace_dir / sub).mkdir(parents=True, exist_ok=True)

        self.phoneme_bundle = phoneme_bundle if phoneme_bundle is not None else train_phoneme_procrustes_bundle()
        self.gyro_engine = gyro_engine if gyro_engine is not None else ConicalGyroLightConeEngine(canvas_side=16)
        self.bicam_block = BicameralCallosalAttentionBlock(self.phoneme_bundle, self.gyro_engine)
        self.tipa_engine = VolumetricTIPAEngine()
        self.tesseract_router = Tesseract16ParcelRouter()
        self.ecpe = EcpeDiffusionTokenizer(dim=16)
        self.som = SomVqAutopoieticLattice(grid_side=8, dim=16)
        self.vmm = MatrixOfMatricesVMM(slots=256)
        self.sim0 = Sim0000TripartiteCustody()
        self.synth = RosenbergFormantSynthesizer(sample_rate=16000)
        self.transductive = TransductiveContextEnhancer(frame_size=256, vmm_slots=512)
        self.turn_count = 0
        self.journal_path = self.workspace_dir / "journal" / "journal_chat_log.jsonl"

    def close(self) -> None:
        self.vmm.close()
        self.transductive.close()

    def _detect_modality(self, text: str) -> str:
        low = text.lower()
        if any(k in low for k in ("code", "rust", "c11", "python", "0x1002d", "vmm", "secded")):
            return "CODING_SYSTEMS"
        if any(k in low for k in ("math", "physics", "sp4", "symplectic", "wick", "tesseract", "gyro")):
            return "MATH_PHYSICS"
        if any(k in low for k in ("research", "compare", "audit", "phoneme", "syllable", "acoustic", "wav")):
            return "DEEP_RESEARCH"
        return "LANGUAGE_CREATIVE"

    def bdpmi_chat_turn(
        self,
        user_prompt: str,
        modality_hint: str = "AUTO",
        wav_input_path: Optional[Path] = None,
        max_audio_phonemes: int = 128,
    ) -> Dict[str, Any]:
        assert HOST_LLM_INJECTION_ALLOWED is False
        self.turn_count += 1
        modality = self._detect_modality(user_prompt) if modality_hint == "AUTO" else modality_hint
        words = [w.strip(".,!?;:()[]{}") for w in user_prompt.split() if w.strip(".,!?;:()[]{}")]
        if not words:
            words = ["Null"]

        audio_in_profile = (
            extract_wav_formant_energy_profile(Path(wav_input_path))
            if wav_input_path is not None and Path(wav_input_path).exists()
            else None
        )

        p_toks = [
            metricize_intrinsic_token(w, "PROMPT", i, modality == "LANGUAGE_CREATIVE")
            for i, w in enumerate(words)
        ]
        ph_stream: List[str] = []
        canvas_pts: List[Tuple[float, float, float]] = []
        for idx, pt in enumerate(p_toks):
            ph_stream.extend(word_to_phonemes_44(pt.text))
            sx = (pt.som_grid_pos[0] - 3.5) / 4.0
            sy = (pt.som_grid_pos[1] - 3.5) / 4.0
            canvas_pts.append((sx, sy, pt.base10_metric_bps / 10000.0))
            self.tesseract_router.upsert_4d(
                f"T{self.turn_count}_P{idx}",
                int(sx * Q32_ONE),
                int(sy * Q32_ONE),
                (idx + 1) * (Q32_ONE // 8),
                pt.base10_metric_bps * (Q32_ONE // 10000),
                {"word": pt.text, "turn": self.turn_count},
            )

        # Online adaptation tracks coarticulation drift without touching frozen anchor reference
        online_adapt = self.phoneme_bundle.adapt_online_phoneme_stream(ph_stream)

        stage_idx = (self.turn_count * 9) % 72
        bicam_rep = self.bicam_block.forward_bicameral(words, modality=modality, stage_idx=stage_idx)
        ecpe_vec, ecpe_recs, ecpe_sha = self.ecpe.run_reverse_diffusion(
            f"T{self.turn_count}:{modality}:{user_prompt}", t_max=8
        )
        bmu, _, active_mod, mean_g = self.som.adapt_and_quantize(ecpe_vec, self.turn_count, 32)
        canv_rep = self.gyro_engine.paint_interstitial_canvas(canvas_pts)
        cant_rep = self.gyro_engine.compute_conical_cant_dynamics(stage_idx)

        clean_words = [t.text for t in p_toks if t.base2_reg64_zone != TAG_STASIS]
        stasis_words = [t.text for t in p_toks if t.base2_reg64_zone == TAG_STASIS]
        sim0_rep = self.sim0.step_cycle(
            q_in=1000 + len(words) * 10,
            open_gate=(len(stasis_words) == 0),
            outlier_share=len(stasis_words) * 100,
        )

        resp_vocab = [
            "Verified", modality.split("_")[0].title(), "frame",
            f"BMU{bmu}", f"Mod{active_mod}", "sealed",
        ] + clean_words[:3]
        r_toks = [metricize_intrinsic_token(w, "RESPONSE", i, False) for i, w in enumerate(resp_vocab)]
        tipa_turn = self.tipa_engine.compute_tipa_attention(p_toks + r_toks)
        blk = self.tipa_engine.harden_response_block(p_toks, r_toks, tipa_turn)

        vaddr = ((bmu & 0xF) << 22) | ((self.turn_count % 162) << 14) | ((active_mod & 0xFF) << 6) | (len(words) & 0x3F)
        vmm_w = int(ecpe_sha[:16], 16)
        slot, _ = self.vmm.write_hashed_matrix_cell(vaddr, vmm_w, solo_mode=bool(stasis_words))
        st_ecc, rb_val, _ = self.vmm.walk_and_read(vaddr)
        assert st_ecc == 1 and rb_val == vmm_w

        audio_suffix = ""
        if audio_in_profile is not None:
            audio_suffix = f" Audio-in centroid={audio_in_profile['spectral_centroid_hz']}Hz."

        written_response = (
            f"[BDPMI-v4.0 Turn {self.turn_count:03d} | {modality} | lambda={bicam_rep['mean_lambda']} | "
            f"tau_Wick={bicam_rep['wick_tau']} | cant={cant_rep['cant_deg']}deg] "
            f"Ingested {len(words)} prompt tokens ({len(ph_stream)} phonemes), quarantined {len(stasis_words)} "
            f"stasis traps ({stasis_words}), contracted ECPE entropy "
            f"{ecpe_recs[0].entropy_q16 / Q16_ONE:.3f}->{ecpe_recs[-1].entropy_q16 / Q16_ONE:.3f} bits, "
            f"mean_g={mean_g}, sealed Volumetric Block #{blk['height']} ({blk['gf16_seal']}) "
            f"into Hsiao VMM slot {slot} (Sim0 gate_open={sim0_rep['gate_open']}, "
            f"bytes_written={sim0_rep['bytes_written']}).{audio_suffix}"
        )

        # Real Rosenberg glottal + nasal zero-notch + cascaded biquad F1/F2/F3 WAV
        wav_path = self.workspace_dir / "audio" / f"turn_{self.turn_count:03d}.wav"
        wav_info = self.synth.synthesize_phonemes(ph_stream, wav_path, max_phonemes=max_audio_phonemes)

        # AST-verified executable Python construct
        code_path = self.workspace_dir / "code" / f"turn_{self.turn_count:03d}_construct.py"
        code_src = (
            "# Auto-assembled by BDPMI v4.0.0 Diffuser (HOST_LLM_INJECTION_ALLOWED = False)\n"
            f"TURN_ID = {self.turn_count}\n"
            f"MODALITY = {modality!r}\n"
            f"ECPE_SHA256 = {ecpe_sha!r}\n"
            f"BLOCK_GF16 = {blk['gf16_seal']!r}\n"
            f"VMM_SLOT = {slot}\n"
            f"SIMPLEX_SHA256 = {bicam_rep['simplex_receipt_sha256']!r}\n"
            f"SIM0_GATE_OPEN = {sim0_rep['gate_open']!r}\n"
            f"PHONEMES_44 = {tuple(ph_stream[:max_audio_phonemes])!r}\n"
        )
        ast.parse(code_src)
        code_path.write_text(code_src, encoding="utf-8")

        # Real interactive HTML5 <canvas> conical light-cone visualizer
        canvas_path = self.workspace_dir / "canvas" / f"turn_{self.turn_count:03d}_lightcone_canvas.html"
        canvas_html = self.gyro_engine.render_lightcone_canvas_html(
            turn_id=self.turn_count,
            modality=modality,
            block_gf16=blk["gf16_seal"],
            stage_idx=stage_idx,
        )
        canvas_path.write_text(canvas_html, encoding="utf-8")

        record = {
            "turn": self.turn_count,
            "modality": modality,
            "written_response": written_response,
            "bicameral": bicam_rep,
            "tipa_rank": tipa_turn["rank"],
            "stasis_bleed": tipa_turn["stasis_bleed"],
            "volumetric_block": blk,
            "vmm_slot": slot,
            "ecpe_sha256": ecpe_sha,
            "sim0_custody": sim0_rep,
            "online_phoneme_adapt": online_adapt,
            "audio_input_profile": audio_in_profile,
            "audio_panel": wav_info,
            "code_panel": str(code_path),
            "canvas_panel": str(canvas_path),
            "canvas_metrics": canv_rep,
            "conical_cant": cant_rep,
        }
        with self.journal_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(record) + "\n")
        return record


def attach_tier2_pytorch_backbone(
    model: Any,
    gyro_engine: ConicalGyroLightConeEngine,
    target_layer_names: Optional[Sequence[str]] = None,
    alpha_blend: float = 0.15,
) -> Dict[str, Any]:
    """Attaches real functional M6 hooks to a PyTorch nn.Module without modifying any weight tensor."""
    before_hashes: Dict[str, str] = {}
    for name, param in model.named_parameters():
        raw = param.detach().cpu().numpy().tobytes()
        before_hashes[name] = hashlib.sha256(raw).hexdigest()

    handles = []
    attached: List[str] = []
    hook_fn = gyro_engine.make_m6_non_invasive_hook(alpha_blend=alpha_blend)
    for name, mod in model.named_modules():
        if not name:
            continue
        if target_layer_names is None or name in target_layer_names:
            handles.append(mod.register_forward_hook(hook_fn))
            attached.append(name)

    return {
        "handles": handles,
        "attached_layers": attached,
        "weight_sha256_before": before_hashes,
        "verify_frozen_weights": lambda: all(
            hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest() == before_hashes[n]
            for n, p in model.named_parameters()
        ),
    }


def launch_colab_chat_box_widget(router: FinalModularResponseAssembler) -> str:
    """Mounts an interactive 4-tab Colab AI Chat-Box routing exclusively to router.bdpmi_chat_turn."""
    try:
        import ipywidgets as widgets  # type: ignore[import-not-found]
        from IPython.display import Audio, HTML, display  # type: ignore[import-not-found]

        inp = widgets.Text(
            placeholder="Enter prompt for BDPMI v4.0 Diffuser Router (zero host-LLM injection)...",
            layout=widgets.Layout(width="75%"),
        )
        btn = widgets.Button(description="Route Through Diffuser", button_style="info")
        out_journal = widgets.Output()
        out_audio = widgets.Output()
        out_code = widgets.Output()
        out_canvas = widgets.Output()
        tabs = widgets.Tab(children=[out_journal, out_audio, out_code, out_canvas])
        for i, title in enumerate(("Response & Journal", "Rosenberg WAV Audio", "AST Code", "HTML5 Light-Cone Canvas")):
            tabs.set_title(i, title)

        def _on_click(_evt: Any) -> None:
            rec = router.bdpmi_chat_turn(inp.value)
            with out_journal:
                print(rec["written_response"])
            with out_audio:
                display(Audio(rec["audio_panel"]["wav_path"]))
            with out_code:
                print(Path(rec["code_panel"]).read_text(encoding="utf-8"))
            with out_canvas:
                display(HTML(Path(rec["canvas_panel"]).read_text(encoding="utf-8")))

        btn.on_click(_on_click)
        display(widgets.HBox([inp, btn]), tabs)
        return "WIDGET_MOUNTED"
    except ImportError:
        return "HEADLESS_CLI_MODE"
