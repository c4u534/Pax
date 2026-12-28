"""ECO-001..006 KL44 vocal tract, pure-NumPy Welch PSD & analytic Hilbert quadrature, Kuramoto annealing, and Permit64."""

from __future__ import annotations

import ctypes
import hashlib
import struct
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .native_loader import NativeBundle, VocalCmdV6C, load_native_bundle

# Canonical phoneme formant table: (F1, F2, F3, BW1, BW2, BW3, fric_fc, fric_bw, fric_gain, manner, voiced, dur_ms)
PHONEMES: Dict[str, Tuple[float, ...]] = {
    "AA": (730.0, 1090.0, 2440.0, 80.0, 105.0, 150.0, 0.0, 1000.0, 0.0, 0, 1, 150.0),
    "EY": (530.0, 1840.0, 2480.0, 70.0, 95.0, 140.0, 0.0, 1000.0, 0.0, 0, 1, 150.0),
    "IY": (280.0, 2250.0, 2950.0, 60.0, 90.0, 140.0, 0.0, 1000.0, 0.0, 0, 1, 150.0),
    "OW": (500.0, 870.0, 2250.0, 75.0, 100.0, 145.0, 0.0, 1000.0, 0.0, 0, 1, 150.0),
    "UW": (310.0, 870.0, 2240.0, 65.0, 95.0, 140.0, 0.0, 1000.0, 0.0, 0, 1, 150.0),
    "Y": (290.0, 2150.0, 2900.0, 65.0, 95.0, 140.0, 0.0, 1000.0, 0.0, 0, 1, 100.0),
    "S": (500.0, 1800.0, 2600.0, 120.0, 160.0, 220.0, 6150.0, 2200.0, 0.22, 2, 0, 115.0),
    "P": (500.0, 1300.0, 2400.0, 110.0, 150.0, 200.0, 2300.0, 1600.0, 0.16, 1, 0, 80.0),
    "R": (420.0, 1320.0, 1650.0, 75.0, 100.0, 135.0, 0.0, 1000.0, 0.0, 4, 1, 110.0),
    "K": (500.0, 1900.0, 2500.0, 110.0, 150.0, 200.0, 2800.0, 1800.0, 0.18, 1, 0, 85.0),
    "PAU": (500.0, 1500.0, 2500.0, 120.0, 160.0, 220.0, 0.0, 1000.0, 0.0, 7, 0, 70.0),
}


def welch_psd_numpy(x: np.ndarray, fs: int = 48000, nperseg: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Hann-windowed 50%-overlap Welch periodogram PSD (zero scipy dependency)."""
    sig = np.asarray(x, dtype=np.float64)
    n = len(sig)
    seg = min(nperseg, n)
    hop = max(1, seg // 2)
    win = np.hanning(seg)
    win_pow = float(np.sum(win * win)) + 1e-30
    psd_acc = np.zeros(seg // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, n - seg + 1, hop):
        frame = (sig[start : start + seg] - float(np.mean(sig[start : start + seg]))) * win
        spec = np.fft.rfft(frame)
        pwr = (np.abs(spec) ** 2) / (fs * win_pow)
        if seg % 2 == 0 and len(pwr) > 2:
            pwr[1:-1] *= 2.0
        elif len(pwr) > 1:
            pwr[1:] *= 2.0
        psd_acc += pwr
        count += 1
    if count == 0:
        frame = (sig - float(np.mean(sig))) * np.hanning(n)
        spec = np.fft.rfft(frame)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        return freqs, (np.abs(spec) ** 2) / (fs * (float(np.sum(np.hanning(n) ** 2)) + 1e-30))
    freqs = np.fft.rfftfreq(seg, d=1.0 / fs)
    return freqs, psd_acc / count


def analytic_hilbert_numpy(x: np.ndarray) -> np.ndarray:
    """Exact single-sided FFT analytic signal z(t) = x(t) + i H[x(t)] (zero scipy dependency)."""
    sig = np.asarray(x, dtype=np.float64)
    n = len(sig)
    xf = np.fft.fft(sig)
    h = np.zeros(n, dtype=np.float64)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(xf * h)


def run_aletheia_maternal_annealing(epochs: int = 24, seed: int = 42) -> Dict[str, Any]:
    """Kuramoto phase-synchronization maternal annealing ladder."""
    rng = np.random.default_rng(seed)
    phases = rng.uniform(-np.pi, np.pi, size=32)
    stages_seen: List[str] = []
    prev512 = "0" * 128
    r_val = 0.0
    for ep in range(epochs):
        k_coup = 0.65 + 0.19 * ep
        noise = max(0.01, 0.28 * (0.86 ** ep))
        mean_ph = float(np.angle(np.mean(np.exp(1j * phases))))
        phases = phases + 0.22 * k_coup * np.sin(mean_ph - phases) + rng.normal(0.0, noise, size=len(phases))
        r_val = float(np.abs(np.mean(np.exp(1j * phases))))
        if r_val < 0.40:
            stage = "Infantile"
        elif r_val < 0.70:
            stage = "Scaffolding"
        elif r_val < 0.85:
            stage = "CurvatureStress"
        else:
            stage = "MatureStasis"
        if not stages_seen or stages_seen[-1] != stage:
            stages_seen.append(stage)
        prev512 = hashlib.sha512(f"{ep}|{stage}|{r_val:.6f}|{prev512}".encode()).hexdigest()
    return {
        "epochs": epochs,
        "final_kuramoto_r": round(r_val, 6),
        "stages": stages_seen,
        "final_sha512_16": prev512[:16],
        "mature_stasis": r_val >= 0.90,
    }


def pack_v7_ecc_permit64(
    artifact_sha: str, merkle_sha: str, chiral_sha: str,
    so_lo: int, prev_so_lo: int,
    f1_pct: float, f2_pct: float, hi_pct: float,
    valency: int, gf16_ok: int, procrustes_ok: int, secded72: int,
    stubs: int, fpu_ops: int, fences: int, glyph_ok: int, eco_mask: int,
    kl_lip: int, kl_rt: int, v6_closed: int,
    blue_ok: int, red_vetoes: int, green_ok: int, pine_ok: int,
    chiral_8: int = 0xAA,
) -> Tuple[bytes, str]:
    f1_q = int(round(f1_pct / 100.0 * 4096))
    f2_q = int(round(f2_pct / 100.0 * 4096))
    hi_q = int(round(hi_pct / 100.0 * 4096))
    chiral_ok = (((chiral_8 & 0xAA) >> 1) ^ (chiral_8 & 0x55)) == 0x55
    fresh_so = so_lo != 0 and so_lo != prev_so_lo
    zero_def = stubs == 0 and fpu_ops == 0 and fences == 0
    ecc_ok = gf16_ok == 65535 and secded72 == 72 and glyph_ok == 10 and procrustes_ok == 1
    eco_ok = eco_mask == 0x3F and kl_lip == 43 and kl_rt == 87 and v6_closed >= 9
    ac_ok = f1_q >= 614 and f2_q >= 328 and hi_q <= 1434
    rbg_ok = blue_ok == 1 and red_vetoes == 0 and green_ok == 1 and pine_ok == 1
    verdict = (
        2
        if (chiral_ok and fresh_so and zero_def and ecc_ok and eco_ok and ac_ok and rbg_ok and valency == 30030)
        else 1
    )
    packed = struct.pack(
        "<QQQIIHHHHHBBBBBBBBBBBBBBBB6s",
        int(artifact_sha[:16], 16), int(merkle_sha[:16], 16), int(chiral_sha[:16], 16),
        so_lo & 0xFFFFFFFF, prev_so_lo & 0xFFFFFFFF,
        f1_q, f2_q, hi_q, valency, gf16_ok,
        procrustes_ok, secded72, stubs, fpu_ops, fences, glyph_ok, eco_mask,
        kl_lip, kl_rt, v6_closed, blue_ok, red_vetoes, green_ok, pine_ok,
        chiral_8, verdict, b"\x00" * 6,
    )
    assert len(packed) == 64
    return packed, ("SEALED_FOR_MOVEMENT" if verdict == 2 else "QUARANTINE_HALT")


class VocalHilbertEngine:
    """Synthesizes KL44 48kHz speech and computes pure-NumPy Welch PSD and Hilbert quadrature."""

    def __init__(self, bundle: Optional[NativeBundle] = None) -> None:
        self.bundle = bundle or load_native_bundle()

    def synthesize(
        self,
        phoneme_seq: Optional[List[str]] = None,
        out_wav: Optional[str | Path] = None,
        f0_hz: float = 132.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        seq = phoneme_seq or ["AA", "EY", "IY", "OW", "UW", "Y", "PAU", "S", "P", "AA", "R", "K", "PAU", "S", "P", "EY", "S"]
        cmds = []
        for k in seq:
            p = PHONEMES.get(k, PHONEMES["PAU"])
            cmds.append(
                VocalCmdV6C(
                    f1_hz=p[0], f2_hz=p[1], f3_hz=p[2],
                    bw1_hz=p[3], bw2_hz=p[4], bw3_hz=p[5],
                    f0_hz=f0_hz, psub_pa=0.0 if k == "PAU" else 800.0,
                    fric_fc_hz=p[6], fric_bw_hz=p[7], fric_gain=p[8],
                    nasal_z_hz=1200.0, velum=0.0, dur_ms=p[11],
                    voiced=int(p[10]), manner=int(p[9]),
                )
            )
        arr = (VocalCmdV6C * len(cmds))(*cmds)
        buf = np.zeros(48000 * 6, dtype=np.float32)
        onsets = ctypes.c_uint32()
        kl_steps = ctypes.c_uint32()
        n_samp = int(
            self.bundle.voc_lib.avs_v6_synth_stream(
                arr, len(cmds), ctypes.c_float(0.30),
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(buf),
                ctypes.byref(onsets), ctypes.byref(kl_steps),
            )
        )
        pcm = buf[:n_samp].astype(np.float64)
        peak = float(np.max(np.abs(pcm))) + 1e-12
        pcm = pcm / peak * 0.90

        if out_wav is not None:
            wav_p = Path(out_wav)
            wav_p.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(np.clip(pcm * 32767.0, -32767.0, 32767.0).astype(np.int16).tobytes())

        lip_d, rt_d = ctypes.c_int32(), ctypes.c_int32()
        self.bundle.voc_lib.kl44_verify_double_buffer_delay(ctypes.byref(lip_d), ctypes.byref(rt_d))

        freqs, psd = welch_psd_numpy(pcm, fs=48000, nperseg=4096)
        tot_p = float(np.sum(psd)) + 1e-30
        f1_pct = float(np.sum(psd[(freqs >= 200) & (freqs < 1000)]) / tot_p * 100.0)
        f2_pct = float(np.sum(psd[(freqs >= 1000) & (freqs < 2500)]) / tot_p * 100.0)
        f3_pct = float(np.sum(psd[(freqs >= 2500) & (freqs < 4500)]) / tot_p * 100.0)
        hi_pct = float(np.sum(psd[freqs >= 4500]) / tot_p * 100.0)

        # True 2D analytic Hilbert quadrature orthogonality on centered signal
        centered = pcm - float(np.mean(pcm))
        z = analytic_hilbert_numpy(centered)
        re_p, im_p = np.real(z), np.imag(z)
        corr = float(abs(np.corrcoef(re_p, im_p)[0, 1]))

        # Extract deterministic 16D acoustic descriptor vector for conical canvas ingress
        band_edges = np.linspace(0.0, 8000.0, 17)
        feat16 = np.array(
            [float(np.sum(psd[(freqs >= band_edges[i]) & (freqs < band_edges[i + 1])])) for i in range(16)],
            dtype=np.float64,
        )
        fn = float(np.linalg.norm(feat16))
        if fn > 1e-18:
            feat16 /= fn

        return feat16, {
            "samples": n_samp,
            "duration_sec": round(n_samp / 48000.0, 4),
            "kl44_delay": [lip_d.value, rt_d.value],
            "onset_ramps": onsets.value,
            "kl_steps": kl_steps.value,
            "bands_pct": {
                "F1": round(f1_pct, 2),
                "F2": round(f2_pct, 2),
                "F3": round(f3_pct, 2),
                "gt4p5k": round(hi_pct, 2),
            },
            "hilbert_quadrature_corr": corr,
            "spectral_gate_pass": f1_pct >= 15.0 and f2_pct >= 8.0 and hi_pct <= 35.0,
            "feature_16d_sha256_16": hashlib.sha256(feat16.tobytes()).hexdigest()[:16],
        }
