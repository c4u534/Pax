"""CenterCoreSemanticCortex: multi-directional prompt comprehension, Codex 2.0 triadic reasoning, and optional HF adapter."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import HOST_LLM_INJECTION_ALLOWED
from .conical_canvas_core import (
    ConicalGyroCanvasCore,
    DirectionalTokenPacket,
)
from .linguistic_lattice import (
    AdaptiveLinguisticLattice,
    content_terms,
)

# Curated multi-domain canonical knowledge corpus (Tier I+ grounded semantic store)
CANONICAL_CORPUS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "doc_oct_8med",
        "8-Median Cross-Axial Conical Gyroscopic Skeleton",
        "geometry",
        "The OCT-GYR-8MED-4DH conical gyroscopic lattice organizes 8 median cross-axials in exact zero-float dyadic ring Z[1/2, sqrt(2)]. Four cardinal 90-degree axes carry the optical-structural frame while four diagonal 45-degree double-offsetting medians carry slotless Halbach MagLev rotary actuators with zero net torque and exact 8-step closure.",
    ),
    (
        "doc_frustum_so3",
        "Truncated-Pinnacle Dual-Frustum 360-Degree Clearance",
        "kinematics",
        "Truncating the equilateral cone (H = sqrt(2)*R) at one-third height yields open throat radius r_top = R/3 and frustum height h_f = 0.942809*R. With circumsphere radius R_env = 1.105542*R and center-to-center pitch D_cc = 2.261083*R, full unrestricted 360-degree SO(3) repositioning across Base-to-Base, Tip-to-Tip, Tip-to-Base, and 4-Way Root couplings is continuously collision-free.",
    ),
    (
        "doc_oam_optics",
        "Inverted Dome Collector, 3x3 Diamond SIL MLA, and OAM Dark-Core Vortex",
        "optics",
        "The inverted hemispheric geodesic dome collects multi-directional rays into a Compound Parabolic Concentrator (9.0x macro concentration) feeding a 3x3 microlens array inside the open R/3 throat. A crystalline diamond solid-immersion lattice (n = 2.417) compresses the 532 nm Abbe diffraction limit from 312.94 nm in air to 129.48 nm in diamond. An OAM charge ell=3 Laguerre-Gaussian vortex enforces an exact zero-intensity dark core (I(0) = 0.0) backed by CNT null absorber (R < 0.05%) that quarantines Belnap 0_STASIS contradictions while corroborated signals focus on the bright annular ring at 158.54 nm.",
    ),
    (
        "doc_honeycomb_15",
        "15-Node 4D Honeycomb Matrix and Chiral Parity",
        "topology",
        "The center-set core sphere-cube contains 15 total nodes: 1 central nested multi-planar hub CORE_0 at (0,0,0,0), 6 cardinal octahedral face cones CARD_0..5 providing orthogonal ingress and egress directions, and 8 cubic-corner diagonal cones DIAG_0..7 carrying fourth-dimensional chiral parity w = s_x * s_y * s_z in {-1, +1}. Exact rational Sp(4,Q) and Sp(8,Q) Weierstrass symplectic couplers conserve invariants without IEEE-754 drift.",
    ),
    (
        "doc_q24_woodbury",
        "Woodbury Dual-Kernel 4096D to 16D Compression and Procrustes Alignment",
        "multimodel",
        "Heterogeneous input models from 16D up to 4096D connect to directional cone ports via the freestanding zero-FPU C11 Q24 multi-block kernel. Adaptive 16D micro-blocks apply tri-ceiling (6/6, 3/4, 4/6) plus 1/8-scale dyadic refinement while Dual-Kernel Woodbury Ridge-Gram projection W = X^T (X X^T + lambda I_N)^(-1) Y maps each model onto CORE_0's 16D manifold, followed by SO(16) SVD Orthogonal Procrustes truing (det(R) = +1, orthogonality error < 1e-12).",
    ),
    (
        "doc_ecc_secded",
        "GF(2^16) 0x1002D NLI Algebra and Dual Hsiao/Hamming (72,64) SECDED",
        "error_correction",
        "Canonical GF(2^16) uses primitive polynomial 0x1002D (multiplicative order 65,535), NOT 0x1021. The reversible 64-bit mixer uses MUL_FWD = 0x9E3779B97F4A7C15 and exact modular inverse MUL_INV = 0xF1DE83E19937733D (replacing the erroneous prose constant 0xC2B2AE3D27D4EB4F). Dual Hsiao(72,64) and Hamming(72,64) SECDED codecs repair all 72/72 single-bit errors and fail-closed on double-bit faults.",
    ),
    (
        "doc_relativity_bounds",
        "Physical Matter Velocity Bounds vs Superluminal Optical Phase Sweep",
        "physics",
        "Physical rotor matter strictly obeys special relativity and never exceeds c; a CNT composite ring (R=0.15m, sigma_y=3.5GPa, SF=2) is bounded below light speed. Apparent superluminal sweeping around the 8-median ring occurs strictly via phased-array phase velocity v_phase/c > 1 while causal group velocity remains v_group <= c. Air-gap surface tension cannot attenuate ionizing gamma rays or fast neutrons.",
    ),
    (
        "doc_belnap_codex",
        "Belnap Paraconsistent Logic, Codex 2.0 Triadic Reasoning, and Sovereignty",
        "reasoning",
        "Four-valued Belnap logic tracks +1_TRUE, -1_FALSE, 0_EMPTY (ungrounded void), and 0_STASIS (contradiction quarantine) without destroying load-bearing voids. Codex 2.0 runs triadic adjudication: +1 Proposer on w=+1 diagonal cones, -1 Critic via 4-signal HallucinationGatekeeper on w=-1 diagonal cones, and 0 Synthesizer at CORE_0. HOST_LLM_INJECTION_ALLOWED remains strictly False and M_closed enforces zero FPU/SIMD instructions.",
    ),
    (
        "doc_vocal_m2m",
        "KL44 Articulatory Speech, Analytic Hilbert Quadrature, and M2M PNG Carriers",
        "modalities",
        "Acoustic output uses the double-buffered 44-section Kelly-Lochbaum vocal tract (ECO-001..006) with exact 43-sample lip delay and 87-sample round-trip delay at 96 kHz decimated to 48 kHz, validated by Welch PSD and 2D analytic Hilbert quadrature (|r| < 1e-12) with AEIOU+Y prime valency 30030. Visual M2M carrier PNGs store 1,024 bytes (16 x 64B BdpmiUnified64 structs, header 0x0403BD40) in self-calibrating 2-bit quaternary pixels, while AV7Q PNGs carry CRC32-protected compressed JSON.",
    ),
    (
        "doc_standing_wave",
        "Counter-Propagating Helicoil Standing Wave and Counterdiabatic Switching",
        "dynamics",
        "The remediated 72-stage discrete integer D'Alembert standing-wave verifier evolves counter-propagating psi_+(z-t) and psi_-(z+t) modes to confirm non-zero potentiated standing energy E > 0 and zero net axial momentum flux P_net = 0. Mode switching uses real RK4 integration of the Berry-Demirplak-Rice counterdiabatic term H_CD = 0.5 * theta_dot * sigma_y to suppress non-adiabatic friction work.",
    ),
)

CANONICAL_FACTS: Tuple[Tuple[str, str, str, int, str], ...] = (
    ("gf16", "uses_poly", "0x1002d", 1, "doc_ecc_secded"),
    ("gf16", "uses_poly", "0x1021", -1, "doc_ecc_secded"),
    ("mul_inv", "equals", "0xf1de83e19937733d", 1, "doc_ecc_secded"),
    ("mul_inv", "equals", "0xc2b2ae3d27d4eb4f", -1, "doc_ecc_secded"),
    ("m_closed", "allows", "fpu", -1, "doc_belnap_codex"),
    ("matter", "exceeds", "light_speed", -1, "doc_relativity_bounds"),
    ("phase_velocity", "can_exceed", "light_speed", 1, "doc_relativity_bounds"),
    ("oam_vortex", "center_intensity", "zero", 1, "doc_oam_optics"),
    ("honeycomb", "node_count", "15", 1, "doc_honeycomb_15"),
    ("host_llm_injection_allowed", "equals", "false", 1, "doc_belnap_codex"),
    ("host_llm_injection_allowed", "equals", "true", -1, "doc_belnap_codex"),
    ("frustum_clearance", "collision_free_360", "true", 1, "doc_frustum_so3"),
)


class OpenWeightsHFAdapter:
    """Optional Tier-II open-weights PyTorch/HuggingFace causal LM & embedding adapter.

    Automatically detects whether torch and transformers are installed. Never injects weights
    into M_closed and attaches non-invasive M6 telemetry forward hooks when loaded.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct") -> None:
        self.model_name = model_name
        self.host_llm_injection_allowed = HOST_LLM_INJECTION_ALLOWED
        self.backend_available = False
        self.reason = ""
        self._model = None
        self._tokenizer = None
        self._hook_stats: Dict[str, Any] = {"calls": 0, "last_norm": 0.0}
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            self.backend_available = True
            self.reason = "torch+transformers installed (ready to load local/HF weights)"
        except ImportError as exc:
            self.reason = f"optional Tier-II HF stack not installed in current runtime ({exc.name})"

    def load_if_available(self) -> bool:
        if not self.backend_available:
            return False
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self._model.eval()
        # Attach real non-invasive M6 observation hook on final layer (read-only telemetry)
        if hasattr(self._model, "model") and hasattr(self._model.model, "layers"):
            target_layer = self._model.model.layers[-1]

            def m6_telemetry_hook(_mod: Any, _inp: Any, output: Any) -> Any:
                tensor = output[0] if isinstance(output, tuple) else output
                self._hook_stats["calls"] += 1
                self._hook_stats["last_norm"] = float(tensor.detach().float().norm().item())
                return output

            target_layer.register_forward_hook(m6_telemetry_hook)
        return True

    def generate_with_context(self, prompt: str, evidence: str, max_new_tokens: int = 128) -> Optional[str]:
        if self._model is None or self._tokenizer is None:
            return None
        import torch

        full = f"Evidence:\n{evidence}\n\nQuestion: {prompt}\nAnswer concisely based strictly on the evidence:"
        inputs = self._tokenizer(full, return_tensors="pt")
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return str(self._tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)).strip()

    def status(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "backend_available": self.backend_available,
            "loaded": self._model is not None,
            "host_llm_injection_allowed": self.host_llm_injection_allowed,
            "reason": self.reason,
            "m6_hook_stats": dict(self._hook_stats),
        }


def _classify_intent(prompt: str) -> str:
    low = prompt.lower().strip()
    if any(w in low for w in ("compare", "difference", "versus", "vs", "between")):
        return "COMPARATIVE"
    if any(w in low for w in ("why", "how", "explain", "mechanism", "architecture")):
        return "CAUSAL_EXPLANATION"
    if any(w in low for w in ("is ", "are ", "can ", "does ", "true that", "allowed")):
        return "VERIFICATION_CHECK"
    if any(w in low for w in ("list", "what are", "which", "count", "how many")):
        return "ENUMERATION_LOOKUP"
    return "SEMANTIC_QUERY"


def _deterministic_model_matrix(dim: int, n_anchors: int, seed: int, true_basis: np.ndarray) -> np.ndarray:
    """Builds a deterministic orthogonal embedding map (N x dim) sharing exact semantic anchor geometry."""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(dim, 16))
    q, _ = np.linalg.qr(g, mode="reduced")  # (dim, 16) orthonormal columns
    # Mix true 16D semantic structure with small controlled model-specific jitter
    noise = rng.normal(scale=0.02, size=(n_anchors, dim))
    mat = true_basis @ q.T + noise
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    return mat / norms


class CenterCoreSemanticCortex:
    """Combines ConicalGyroCanvasCore, zero-float AdaptiveLinguisticLattice, and Codex 2.0 triadic synthesis."""

    def __init__(self, core: Optional[ConicalGyroCanvasCore] = None) -> None:
        self.core = core or ConicalGyroCanvasCore()
        self.lattice = AdaptiveLinguisticLattice(window=4)
        self.hf_adapter = OpenWeightsHFAdapter()
        self._bootstrap_canonical_knowledge()
        self._setup_default_directional_model_ports()

    def _bootstrap_canonical_knowledge(self) -> None:
        for doc_id, title, domain, text in CANONICAL_CORPUS:
            self.lattice.ingest_document(doc_id, title, domain, text)
        for subj, pred, obj, pol, src in CANONICAL_FACTS:
            self.lattice.graph.add_fact(subj, pred, obj, polarity=pol, source=src)
        self.lattice.finalize()

    def _setup_default_directional_model_ports(self) -> None:
        """Registers 4 heterogeneous input model ports (4096D, 768D, 384D, 64D) plus 16D acoustic & visual ports."""
        n_anchors = len(self.lattice.documents) + 2  # 12 canonical anchors (<= 64 Woodbury limit)
        anchor_vecs = []
        for doc in self.lattice.documents:
            q16, _, _ = self.lattice.dist.text_q16(f"{doc.title} {doc.text}")
            anchor_vecs.append([float(x) for x in q16])
        # Add 2 contrast anchors for stronger span
        rng = np.random.default_rng(7711)
        anchor_vecs.append(rng.normal(size=16).tolist())
        anchor_vecs.append(rng.normal(size=16).tolist())
        anchors_16 = np.array(anchor_vecs, dtype=np.float64)
        anchors_16 = anchors_16 / np.maximum(np.linalg.norm(anchors_16, axis=1, keepdims=True), 1e-12)
        self.core.set_canonical_anchors(anchors_16)

        port_specs = [
            ("model_frontier_4096d", 1, 4096, "MODEL_EMBEDDING", 101),
            ("model_semantic_768d", 2, 768, "MODEL_EMBEDDING", 202),
            ("model_compact_384d", 3, 384, "LEXICAL_TEXT", 303),
            ("model_phonetic_64d", 4, 64, "PHONEME_AUDIO", 404),
            ("port_visual_m2m_16d", 5, 16, "M2M_VISUAL_PNG", 505),
            ("port_code_ast_16d", 6, 16, "CODE_AST_SUBSTRATE", 606),
        ]
        self._port_proj_bases: Dict[str, np.ndarray] = {}
        for mid, nid, dim, mod, seed in port_specs:
            rng_p = np.random.default_rng(seed)
            q_col, _ = np.linalg.qr(rng_p.normal(size=(dim, 16)), mode="reduced")
            self._port_proj_bases[mid] = q_col
            src_anc = anchors_16 @ q_col.T
            src_anc = src_anc / np.maximum(np.linalg.norm(src_anc, axis=1, keepdims=True), 1e-12)
            self.core.register_model_port(
                model_id=mid,
                direction_node_id=nid,
                modality=mod,
                source_anchors=src_anc,
                target_anchors_16d=anchors_16,
                lambda_reg=0.04,
            )

    def embed_for_port(self, model_id: str, text_or_vec: str | np.ndarray) -> np.ndarray:
        q_col = self._port_proj_bases[model_id]
        if isinstance(text_or_vec, str):
            q16, _, _ = self.lattice.dist.text_q16(text_or_vec)
            v16 = np.array([float(x) for x in q16], dtype=np.float64)
        else:
            arr = np.asarray(text_or_vec, dtype=np.float64).ravel()
            if arr.shape[0] == q_col.shape[0]:
                return arr
            v16 = np.resize(arr, 16)
        nrm = float(np.linalg.norm(v16))
        if nrm > 1e-12:
            v16 = v16 / nrm
        return v16 @ q_col.T

    def ingest_knowledge(self, doc_id: str, title: str, domain: str, text: str) -> Dict[str, Any]:
        doc = self.lattice.ingest_document(doc_id, title, domain, text)
        self.lattice.finalize()
        return {"doc_id": doc.doc_id, "sha256_16": doc.sha256[:16], "total_docs": len(self.lattice.documents)}

    def respond(
        self,
        prompt: str,
        extra_packets: Optional[Sequence[DirectionalTokenPacket]] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Executes full multi-directional conical routing + Codex 2.0 triadic reasoning on a prompt."""
        intent = _classify_intent(prompt)
        gate_res = self.lattice.gate.evaluate(prompt)
        retrieved = self.lattice.retrieve(prompt, top_k=top_k)

        # Build simultaneous multi-directional ray bundle for the center-core conical canvas
        prompt_belnap = gate_res["belnap_state"]
        packets: List[DirectionalTokenPacket] = [
            DirectionalTokenPacket(
                port_node_id=1,
                direction_label="CARD_+X",
                modality="MODEL_EMBEDDING",
                model_id="model_frontier_4096d",
                raw_vector=self.embed_for_port("model_frontier_4096d", prompt),
                belnap_state=prompt_belnap,
                weight=1.0,
            ),
            DirectionalTokenPacket(
                port_node_id=2,
                direction_label="CARD_-X",
                modality="MODEL_EMBEDDING",
                model_id="model_semantic_768d",
                raw_vector=self.embed_for_port("model_semantic_768d", prompt),
                belnap_state=prompt_belnap,
                weight=0.9,
            ),
            DirectionalTokenPacket(
                port_node_id=3,
                direction_label="CARD_+Y",
                modality="LEXICAL_TEXT",
                model_id="model_compact_384d",
                raw_vector=self.embed_for_port(
                    "model_compact_384d",
                    retrieved[0]["text"] if retrieved else prompt,
                ),
                belnap_state="+1_TRUE" if retrieved and prompt_belnap != "0_STASIS" else "0_EMPTY",
                weight=1.0,
            ),
        ]
        if extra_packets:
            packets.extend(extra_packets)

        focus = self.core.focus_multidirectional_cycle(packets)

        # Codex 2.0 Triadic Reasoning (+1 Proposer / -1 Critic / 0 Synthesizer)
        terms = content_terms(prompt)
        matched_facts = self.lattice.graph.query_subject_or_object(terms)

        if gate_res["verdict"] == "REJECT_CONTRADICTION":
            proposer = "Draft premise conflicts with verified conservation/algebraic constraints."
            critic_flags = len(gate_res["violations"]) + len(gate_res["contradictions"])
            reasons = gate_res["violations"] + [c.get("conflict_evidence", "") for c in gate_res["contradictions"]]
            critic = f"VETO ({critic_flags} critical violation(s)): " + "; ".join(r for r in reasons if r)
            verdict = "QUARANTINE_STASIS"
            synthesized = (
                f"[BELNAP 0_STASIS -> DARK CORE QUARANTINE] The premise in your prompt contradicts verified "
                f"system invariants and was shunted into the OAM ell=3 dark core (I(0)=0.0). "
                f"Violations detected: {' | '.join(r for r in reasons if r)}."
            )
        elif gate_res["verdict"] == "ABSTAIN_OOV" or not retrieved:
            proposer = "Insufficient grounded corpus overlap to propose a verified claim."
            critic_flags = 0
            critic = "ABSTAIN: out-of-domain / ungrounded query terms cannot be fabricated."
            verdict = "ABSTAIN_OOV"
            synthesized = (
                f"[BELNAP 0_EMPTY -> HONEST ABSTENTION] The ingested Tier-I+ corpus does not contain sufficient "
                f"grounded facts to answer this query safely (lexical grounding={gate_res['lexical_grounding']}). "
                f"Unknown terms: {', '.join(gate_res['unknown_terms'][:10]) or 'none'}. "
                f"Ingest relevant documents via ingest_knowledge() or attach a loaded Tier-II open-weights LM."
            )
        else:
            lead = retrieved[0]
            proposer = f"Proposed grounding from [{lead['doc_id']}] ({lead['title']}, q16_cos2={lead['q16_cos2']})."
            critic_flags = 0
            critic = (
                f"PASS: 0 conservation violations, lexical grounding={gate_res['lexical_grounding']}, "
                f"standing_wave_locked={focus['standing_wave_locked']}, sp4q_conserved={focus['sp4q_conserved']}."
            )
            verdict = "GROUNDED_RATIONAL_ACCEPT"

            hf_text = None
            if self.hf_adapter.status()["loaded"]:
                ev_blob = "\n".join(f"- {d['title']}: {d['text']}" for d in retrieved)
                hf_text = self.hf_adapter.generate_with_context(prompt, ev_blob)

            if hf_text:
                synthesized = hf_text
            else:
                # Deterministic grounded synthesis combining top evidence sentences & intent framing
                sentences: List[str] = []
                q_set = set(terms)
                for doc in retrieved:
                    for raw_sent in re.split(r"(?<=[.!?])\s+", doc["text"].strip()):
                        if raw_sent:
                            ov = len(q_set & set(content_terms(raw_sent)))
                            if ov > 0 or doc["doc_id"] == lead["doc_id"]:
                                sentences.append(f"{raw_sent} [{doc['doc_id']}]")
                # Deduplicate preserving order
                dedup = list(dict.fromkeys(sentences))[:4]
                if intent == "COMPARATIVE" and len(retrieved) >= 2:
                    prefix = (
                        f"Comparing {retrieved[0]['title']} and {retrieved[1]['title']} "
                        f"(fused Q24 cos^2={focus['mean_ring_cos2_q24']}): "
                    )
                elif intent == "CAUSAL_EXPLANATION":
                    prefix = f"Mechanism summary ({lead['title']}, Q24 cos^2={focus['mean_ring_cos2_q24']}): "
                else:
                    prefix = f"Grounded synthesis ({lead['title']}, Q24 cos^2={focus['mean_ring_cos2_q24']}): "
                fact_note = ""
                if matched_facts:
                    f_str = "; ".join(
                        f"{f.subject} {'is' if f.polarity > 0 else 'is NOT'} {f.predicate}={f.obj}"
                        for f in matched_facts[:3]
                    )
                    fact_note = f" Verified graph invariants: {f_str}."
                synthesized = prefix + " ".join(dedup) + fact_note

        return {
            "prompt": prompt,
            "intent": intent,
            "verdict": verdict,
            "belnap_state": gate_res["belnap_state"],
            "response": synthesized,
            "epistemic_tier": (
                "Tier-II (Attached HF LM + Tier-I+ Conical Gate)"
                if self.hf_adapter.status()["loaded"]
                else "Tier-I+ (Deterministic Conical Core + Q24 Woodbury + SPO Graph; no neural LM weights loaded)"
            ),
            "codex2_triad": {
                "proposer_plus1": proposer,
                "critic_minus1": critic,
                "critic_flags": critic_flags,
                "synthesizer_0_verdict": verdict,
            },
            "gatekeeper": gate_res,
            "retrieved_docs": [
                {k: d[k] for k in ("doc_id", "title", "domain", "score", "q16_cos2", "overlap_terms", "sha256_16")}
                for d in retrieved
            ],
            "conical_focus": focus,
            "hf_adapter": self.hf_adapter.status(),
            "host_llm_injection_allowed": HOST_LLM_INJECTION_ALLOWED,
            "trace_sha256_16": hashlib.sha256(f"{prompt}|{verdict}|{focus['fused_16d_sha256_16']}".encode()).hexdigest()[:16],
        }
