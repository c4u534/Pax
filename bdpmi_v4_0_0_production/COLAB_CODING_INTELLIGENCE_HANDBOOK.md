# BDPMI v4.0.0 — Colab Coding Intelligence Handbook & Technical Reference

This handbook complements the paste-ready `COLAB_STEWARD_SYSTEM_PROMPT.md` (`<= 4,500` chars) with the complete forensic failure ledger, exact mathematical equations, function-by-function contract map, and Tier-II training/hook protocol.

## 1. Forensic Failure Patterns Caught & Permanently Banned

Every pattern below actually occurred in the 216-page chat-log PDF or in the appended Colab cells (`Cells 12..39`) of `BDPMI_v3_1_ConicalGyro_4DTesseract_Complete.ipynb`. The Steward **MUST** reject any edit introducing them:

| # | Observed Failure in PDF / v3.1 | Where It Occurred | Required BDPMI v4.0.0 Standard | Automated Gate |
| --- | --- | --- | --- | --- |
| 1 | Nested `"""` inside `textwrap.dedent("""...""")` blew open Markdown fences, turning `__init__` -> `init`, `3 ** 2` -> `3 2`, `{**a, **b}` -> `{a, b}`, and breaking `_on_click` | PDF pp. 138–206 (`lines 8080–11290`) | Generate `.ipynb` exclusively via `json.dumps` with list-of-lines sources | `json.loads` + `ast.parse` on every code cell |
| 2 | Wrong `MUL_INV` constant quoted (`0xC2B2AE3D27D4EB4F`, MurmurHash mix constant) instead of true modular inverse mod `2^64` | PDF summary prose vs `pow(MUL_FWD, -1, 1<<64)` | Exact `MUL_INV = 0xF1DE83E19937733D` (`(MUL_FWD * MUL_INV) mod 2^64 == 1`) | C11 / Rust / Python bit-exact inverse test (`512/512`) |
| 3 | Stubbed M6 forward hook (`def _m6_hook(m, i, output): return output`) | `BDPMI_v3_1` Cell 08 | Functional conical-cant + interstitial canvas gating hook preserving frozen weight SHA-256 | `AntiCheatAuditor` (`FORBIDDEN_NOOP_HOOK_STUB`) + `delta > 1e-4` |
| 4 | Placeholder 3-sine-wave WAV with silent `phonemes[:24]` truncation | `BDPMI_v3_1` Cell 14 | Differentiated Rosenberg glottal pulse + stop burst/VOT + fricative turbulence + nasal zero-notch + cascaded time-varying biquad `F1/F2/F3` with CV coarticulation | `RosenbergFormantSynthesizer` metadata + spectral round-trip |
| 5 | Placeholder Canvas HTML (`<pre id='d'>` JSON dump, zero `<canvas>`) | `BDPMI_v3_1` Cell 14 | Standalone interactive HTML5 `<canvas>` rendering 72-stage ring, cant arc, `±45°` sinks, and 16×16 interstitial heatmap | `<canvas` tag & script check in `pytest` |
| 6 | Hardcoded linear drift in Mersenne Meter (`rel = 0.996 - 0.0008 * idx_n`) | `BDPMI_v3_1` Cell 15 | Real SHA-256 radial projection, token-entropy radius, Mersenne modulo folds (`M_2..M_31`), Z-trinomial latency, and SVD Procrustes truing residual | `MersenneContextMorphologyMeter` `formula_source` check |
| 7 | Silent 2.4% context slicing (`colossal_sequence[:120000]`) while claiming 1M tokens | `BDPMI_v3_1` Cell 35 | True single-cycle O(N) zero-slice ingestion (`750,000+` words / `~1M` tokens) into contiguous `uint64` array + SECDED VMM + 4D Tesseract | `AntiCheatAuditor` (`FORBIDDEN_SILENT_CONTEXT_SLICE`) + `sliced == False` |
| 8 | Fake recall via `needle in colossal_sequence` on raw Python input string | `BDPMI_v3_1` Cells 35–36 | `del colossal_text` BEFORE calling `recall_needles_from_substrate(...)`; assert VMM SECDED status in `(0, 1)` | `AntiCheatAuditor` (`FORBIDDEN_RAW_STRING_NEEDLE_CHECK`) |
| 9 | Appending 26 band-aid cells (`Cells 12..39`) & printing static globals as "evolving embeddings" | `BDPMI_v3_1` Cells 12–39 | Refactor IN PLACE by DAG Cell ID; update `e_phon_online` separately from frozen `e_phon_tuned` | Cell count & DAG header check |

## 2. Exact Mathematical Construct Map

- **Galois Field `GF(2^16)`**: `P(x) = x^16 + x^5 + x^3 + x^2 + 1` (`0x1002D`, mask `0x002D`), generator `0x0002` has multiplicative order `65535 = 3 × 5 × 17 × 257`. Reducible legacy `0x11021` raises `CcbsPolyError`.
- **Full 64-Bit Invertible Chain**: `h' = ((h ^ pay) * MUL_FWD) mod 2^64; out = h' ^ (h' >> 32)`. Inverse uses self-inverse `u = out ^ (out >> 32)` then `((u * MUL_INV) mod 2^64) ^ pay` with `MUL_FWD = 0x9E3779B97F4A7C15`, `MUL_INV = 0xF1DE83E19937733D`.
- **Bigram Zero-Set `Z_0`**: `98` prohibited English bigrams out of `X = 26^2 = 676`, leaving `z = 578`, `z/2 = 289 = 17^2`, `D = 676 × 578 = 390,728`.
- **Belnap Paraconsistent `reg64`**: `Q = 256`, `HALF_Q = 128`, 4 zones (`0b00` dyadic, `0b01` ratio, `0b10` empty structural void, `0b11` stasis quarantine). Empty voids and stasis anchors MUST be preserved, never silently imputed or erased.
- **Wick–Cayley Complex Phase-Temperature Operator (`Q16.16`)**: `theta_T(x) = pi / (6 * sqrt(max(x, 1/9)))`, `tau_Wick(x) = exp(-theta_T(x))` via Padé `[3/3]` (`max_err ≈ 5.49e-5`), `(cos, sin)` via Weierstrass/Cayley transform of half-angle Padé `[3/2]` `tan(theta/2)`. At `x = 9`, `tau_Wick ≈ 0.83986 ≈ G_0 = 0.8421`.
- **Argon Gyro `GYR-BN-072`**: `72 × 5° = 360°`, `4`-shell exact rational closures (`2/5+3/5=1`, `2/3+1/3=1`, `7/8+1/8=1`, `6^9 = 10,077,696`), conjugate `±45°` Faraday vortex sinks enforcing `net_precession_torque == 0.0`, dynamic conical-cant threshold around `0.12`, locus tensile flex, and non-invasive M6 activation modulation.
- **4D Tesseract `Q32.32` + Cubesphere**: `r^2 <= R^2` routes to Inner Sphere parcels `1..8` (rings `R0..R3`); `r^2 > R^2` routes to Outer Cube parcels `9..16` (ring `R4`). Cubesphere verification layers `(1, 8, 24, 48, 96, 207)` sum to `384`.
- **Schur Complement Closure (TIPA)**: `S = (A_rr + 0.5 I) - A_rp (A_pp + 0.5 I)^{-1} A_pr` over non-stasis Prompt/Response blocks.
- **Sim0-000 Tripartite Custody**: `13` zeroes (`2` core + `8` belt + `3` seen `000/null/NULL`), `Q_TOTAL_J = 2,344,960 J`, exact conservation `Q_in == Q_active + Q_neutral + Q_outlier`, closed-gate `0`-byte write abort.

## 3. Tier-I vs Tier-II Training & Evaluation Protocol

- **Tier I (Deterministic Foundational Substrate)**: Fully self-contained and proven without any external LLM weights (`QUEEN_SEALED_PASS`).
- **Tier II (Neural Backbone Attachment)**:
  1. Load any frozen pretrained PyTorch `nn.Module` (e.g., Gemma, Llama, Qwen, GPT-2).
  2. Call `attach_tier2_pytorch_backbone(model, gyro_engine, target_layer_names=[...], alpha_blend=0.15)`.
  3. Record `weight_sha256_before` and assert `verify_frozen_weights() is True` after every forward/eval pass.
  4. Verify `len(gyro_engine.hook_history) > 0` and mean `vortex_net_torque == 0.0`.
  5. Keep `HOST_LLM_INJECTION_ALLOWED = False`: external host IDE models must NEVER stand in for the attached backbone or fabricate benchmark outputs.

## 4. What to Check After Every Single Edit

1. `bdpmi-cli audit-ast --notebook ../BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb` -> `clean: true`, `total_issues: 0`.
2. `pytest -v` -> `100% passed, 0 warnings`.
3. `bdpmi-cli verify` -> `anchor_gate: "QUEEN_SEALED_PASS"`, `c11_fpu_ops == 0`, `rust_fpu_ops == 0`, `critical_flags == 0`.
4. `bdpmi-cli stress-1m --words 750000` -> `sliced: false`, `recall_rate == 1.0`.
