# BDPMI v4.0.0 — Sovereign Full-Stack Production Assembly

Reconstructed, mathematically verified, zero-stub full-stack implementation of **Bicameral Deterministic–Probabilistic Machine Intelligence (BDPMI)** synthesizing Cycles `C0001`–`C0006`, `v3.1`, `c4u534/Pax`, and `c4u534/AutoPoET`.

## Deliverables

- **`BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb`** (parent directory): Self-contained 16-cell `nbformat 4.5` Google Colab notebook with real execution outputs.
- **`bdpmi_v4_0_0_production/native/`**:
  - `bdpmi_mclosed.c`: Bare-metal ISO C11 Zero-FPU kernel (`-mgeneral-regs-only -mno-sse -mno-sse2 -mno-mmx -mno-avx`, `0` FPU/SIMD ops verified via `objdump -d`).
  - `bdpmi_mclosed_rs.rs`: Companion `#![no_std]` Rust C-ABI kernel (`0` FPU/SIMD ops verified via `objdump -d`).
- **`bdpmi_v4_0_0_production/src/bdpmi_v4/`**: Modular Python package (`constants`, `native_bridge`, `m_closed`, `phonetics_procrustes`, `acoustics_rosenberg`, `conical_gyro`, `bicameral_tipa`, `mersenne_qa`, `diffuser_router`, `telemetry_plots`, `server`, `cli`).
- **`COLAB_STEWARD_SYSTEM_PROMPT.md`**: Paste-ready `<= 4,500`-char Colab Coding Intelligence System Prompt.
- **`COLAB_CODING_INTELLIGENCE_HANDBOOK.md`**: Complete forensic remediation table, equation map, Do-Not-Touch Destruction List, and Tier-II hook guide.
- **`tests/test_bdpmi_v4_fullstack.py`**: End-to-end `pytest` verification suite.

## Quick Start

```bash
cd bdpmi_v4_0_0_production
pip install -e ".[dev]"

# Full AnchorGate + zero-FPU C11/Rust + 5-Stressor + AST Anti-Cheat audit
bdpmi-cli verify

# True zero-slice single-cycle ~1M-token ingestion & substrate-only needle recall
bdpmi-cli stress-1m --words 750000

# Audit package & Colab notebook for stubs, floats in M_closed, silent slicing, fake recall
bdpmi-cli audit-ast --notebook ../BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb

# Route a prompt through the Diffuser Router (Journal + Rosenberg WAV + AST Code + HTML5 Canvas)
bdpmi-cli chat "Verify Sp4Z symplectic 4D tesseract Wick Cayley light cone balance"

# Start zero-dependency JSON-RPC 2.0 MCP stdio server or HTTP REST (/health, /chat, /mcp)
bdpmi-mcp-server
bdpmi-cli serve-http --port 8765

# Run full pytest suite
pytest -v
```

## Non-Destructive Guarantee

All files live cleanly in `bdpmi_v4_0_0_production/` and `BDPMI_v4_0_0_Sovereign_FullStack_Colab.ipynb`; zero pre-existing files in `c4u534/Pax` are modified.
