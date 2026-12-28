# BDPMI v5.0.0 — 8-Median Conical Gyroscopic Center-Core (`OCT-GYR-8MED-4DH-v5.0`)

Non-destructive evolution of `BDPMI v4.0.0` integrating:
- **Zero-FPU C11 Core (`native/oct_gyr_8med_sp4q.c`)**: `Z[1/2, sqrt(2)]` 8-median closure, exact rational `Sp(4,Q)`/`Sp(8,Q)`, `GF(2^16)` `0x1002D` full 65,536-state bijection, `MUL_INV = 0xF1DE83E19937733D`, dual `Hsiao(72,64)` & `Hamming(72,64)` SECDED, 15-node 4D honeycomb, `Q32.32` 4D Tesseract router, and remediated non-tautological 72-stage counter-propagating D'Alembert standing-wave verifier.
- **Freestanding Zero-FPU C11 `Q24` Multi-Block Kernel (`native/lattice_q24_multiblock.c`)**: `0` undefined symbols, `0` FPU ops, `16D..4096D` adaptive tri-ceiling compression + exact Dual-Kernel Woodbury Ridge-Gram `4096D -> 16D` projection.
- **Dual-Target `#![no_std]` Rust Core (`native/oct_gyr_8med_rs.rs`)**: `x86_64` shared library (`0` FPU ops, bit-exact parity with C11) + `wasm32-unknown-unknown` binary.
- **Tier-II Acoustic & Optical/Visual Bridges**: `KL44` double-buffered `ECO-001..006` vocal tract (`43`/`87`), pure-NumPy Welch PSD + analytic Hilbert quadrature (`|r| < 1e-10`), scale-invariant M2M 2-bit quaternary PNG codec (`16 x 64B BdpmiUnified64`, header `0x0403BD40`), and `AV7Q` CRC32 lossless JSON PNG codec.
- **Center-Core Semantic Cortex (`src/bdpmi_v5/semantic_cortex.py`)**: Simultaneous 6-direction multi-model/multi-token fusion (`4096D`, `768D`, `384D`, `64D`, `16D` M2M visual, `16D` code AST), OAM `ell=3` Dark-Core contradiction quarantine, Codex 2.0 triadic adjudication (`+1`/`-1`/`0`), honest `ABSTAIN_OOV`, and optional `OpenWeightsHFAdapter` (`HOST_LLM_INJECTION_ALLOWED = False`).

## Quickstart
```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m bdpmi_v5.cli verify-all
PYTHONPATH=src python3 -m bdpmi_v5.cli audit-ast src
```
