"""BDPMI v4.0.0 Parametric Articulatory Speech Synthesizer (Pure NumPy, Zero Scipy Required).

Implements genuine physical acoustic mechanisms recovered from AutoPoET:
  - Differentiated Rosenberg glottal pulse train (T_open=0.40*T0, T_close=0.16*T0)
  - Plosive closure silence + burst transient + VOT aspiration (/P,T,K,B,D,G/)
  - Band-shaped fricative & affricate turbulence (/F,V,TH,DH,S,Z,SH,ZH,HH,CH,JH/)
  - Velopharyngeal nasal murmur with 2nd-order antiresonant zero notch (/M,N,NG/)
  - Cascaded time-varying 2nd-order biquad formant resonators (F1, F2, F3)
    with smooth CV coarticulation trajectories across the FULL phoneme stream
  - Real WAV spectral formant energy extractor for acoustic round-trip verification
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .phonetics_procrustes import PHONEME_FORMANTS, PHONEME_META


_FORMANT_BW: Tuple[float, float, float] = (70.0, 110.0, 170.0)
_NASAL_ZERO_HZ: Dict[str, float] = {"M": 950.0, "N": 1750.0, "NG": 2700.0}
_FRIC_CENTER_HZ: Dict[str, float] = {
    "F": 4200.0, "V": 3900.0, "TH": 4500.0, "DH": 4100.0,
    "S": 5600.0, "Z": 5300.0, "SH": 3100.0, "ZH": 2950.0,
    "HH": 1800.0, "CH": 3600.0, "JH": 3300.0,
}


class RosenbergFormantSynthesizer:
    """Pure-NumPy physical articulatory synthesizer + WAV spectral analyzer."""

    def __init__(self, sample_rate: int = 16000, base_f0: float = 132.0, seed: int = 2026) -> None:
        self.sr = int(sample_rate)
        self.base_f0 = float(base_f0)
        self._rng = np.random.default_rng(seed)

    def _rosenberg_pulse_deriv(self, f0_traj: np.ndarray) -> np.ndarray:
        """Differentiated Rosenberg glottal pulse with time-varying pitch contour."""
        n = len(f0_traj)
        pulse = np.zeros(n, dtype=np.float64)
        phase = 0.0
        for i in range(n):
            t_open = 0.40
            t_close = 0.16
            if phase < t_open:
                pulse[i] = 0.5 * (1.0 - math.cos(math.pi * phase / t_open))
            elif phase < t_open + t_close:
                pulse[i] = math.cos(math.pi * (phase - t_open) / (2.0 * t_close))
            else:
                pulse[i] = 0.0
            phase += f0_traj[i] / self.sr
            if phase >= 1.0:
                phase -= math.floor(phase)
        d_pulse = np.diff(pulse, prepend=0.0)
        peak = float(np.max(np.abs(d_pulse)))
        return d_pulse / (peak + 1e-9)

    def _biquad_pole(self, x: np.ndarray, f_traj: np.ndarray, bw: float) -> np.ndarray:
        """Time-varying 2nd-order resonant pole (formant resonator)."""
        n = len(x)
        y = np.zeros(n, dtype=np.float64)
        r = math.exp(-math.pi * max(10.0, min(bw, self.sr * 0.25)) / self.sr)
        a2 = r * r
        b0 = 1.0 - r
        w1 = 0.0
        w2 = 0.0
        scale = 2.0 * math.pi / self.sr
        hi_f = self.sr * 0.48
        # Chunked coefficient update (every 1 sample stays smooth and exact for short streams)
        for i in range(n):
            f = f_traj[i]
            if f < 20.0:
                f = 20.0
            elif f > hi_f:
                f = hi_f
            a1 = -2.0 * r * math.cos(f * scale)
            y_n = b0 * x[i] + w1
            w1 = -a1 * y_n + w2
            w2 = -a2 * y_n
            y[i] = y_n
        return y

    def _biquad_zero_notch(
        self, x: np.ndarray, f_zero_traj: np.ndarray, depth_traj: np.ndarray, bw_zero: float = 130.0
    ) -> np.ndarray:
        """Time-varying 2nd-order antiresonant zero notch (nasal stub antiformant)."""
        n = len(x)
        y = np.zeros(n, dtype=np.float64)
        r_z = 0.985
        scale = 2.0 * math.pi / self.sr
        hi_f = self.sr * 0.47
        x1 = 0.0
        x2 = 0.0
        y1 = 0.0
        y2 = 0.0
        for i in range(n):
            depth = depth_traj[i]
            xn = x[i]
            if depth < 1e-3:
                yn = xn
            else:
                fz = f_zero_traj[i]
                if fz < 50.0:
                    fz = 50.0
                elif fz > hi_f:
                    fz = hi_f
                r_p = r_z - (bw_zero / self.sr) * math.pi * depth
                c = math.cos(fz * scale)
                b1 = -2.0 * r_z * c
                b2 = r_z * r_z
                a1 = -2.0 * r_p * c
                a2 = r_p * r_p
                y_notch = xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
                yn = (1.0 - depth) * xn + depth * y_notch
            x2, x1 = x1, xn
            y2, y1 = y1, yn
            y[i] = yn
        return y

    def _bandpass_noise(self, n_samples: int, center_hz: float, bw_hz: float = 900.0) -> np.ndarray:
        noise = self._rng.normal(0.0, 1.0, size=n_samples)
        f_traj = np.full(n_samples, min(center_hz, self.sr * 0.46), dtype=np.float64)
        return self._biquad_pole(noise, f_traj, bw_hz)

    def synthesize_phonemes(
        self,
        phonemes: Sequence[str],
        out_path: Path,
        max_phonemes: int = 128,
    ) -> Dict[str, Any]:
        """Synthesizes full articulatory 16-bit PCM WAV with CV coarticulation & zero silent 24-cap."""
        seq = list(phonemes) if phonemes else ["AX"]
        truncated = len(seq) > max_phonemes
        if truncated:
            seq = seq[:max_phonemes]

        # Build continuous per-sample parameter trajectories with linear coarticulation ramps
        durations: List[int] = []
        f1_pts: List[float] = []
        f2_pts: List[float] = []
        f3_pts: List[float] = []
        voiced_flags: List[bool] = []
        manners: List[str] = []
        for ph in seq:
            meta = PHONEME_META.get(ph, PHONEME_META["AX"])
            manner = meta[1]
            f1, f2, f3 = PHONEME_FORMANTS.get(ph, (500, 1500, 2500))
            voiced = meta[4][0] >= 0.5
            dur_s = 0.085 if manner == "vowel" else (0.068 if manner in ("nasal", "liquid", "glide") else 0.062)
            durations.append(max(64, int(self.sr * dur_s)))
            f1_pts.append(float(f1))
            f2_pts.append(float(f2))
            f3_pts.append(float(f3))
            voiced_flags.append(voiced)
            manners.append(manner)

        total_n = sum(durations)
        f1_traj = np.zeros(total_n, dtype=np.float64)
        f2_traj = np.zeros(total_n, dtype=np.float64)
        f3_traj = np.zeros(total_n, dtype=np.float64)
        f0_traj = np.zeros(total_n, dtype=np.float64)
        voice_gain = np.zeros(total_n, dtype=np.float64)
        noise_src = np.zeros(total_n, dtype=np.float64)
        nasal_fz = np.full(total_n, 1200.0, dtype=np.float64)
        nasal_depth = np.zeros(total_n, dtype=np.float64)

        pos = 0
        for idx, (ph, n_seg, manner, voiced) in enumerate(zip(seq, durations, manners, voiced_flags)):
            nxt = min(idx + 1, len(seq) - 1)
            # Smooth CV coarticulation: hold 65% of segment, ramp final 35% toward next phoneme target
            ramp = np.zeros(n_seg, dtype=np.float64)
            ramp_start = int(0.65 * n_seg)
            if ramp_start < n_seg:
                ramp[ramp_start:] = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_seg - ramp_start)))
            f1_traj[pos : pos + n_seg] = f1_pts[idx] + (f1_pts[nxt] - f1_pts[idx]) * ramp
            f2_traj[pos : pos + n_seg] = f2_pts[idx] + (f2_pts[nxt] - f2_pts[idx]) * ramp
            f3_traj[pos : pos + n_seg] = f3_pts[idx] + (f3_pts[nxt] - f3_pts[idx]) * ramp

            # Declining natural intonation contour with gentle micro-vibrato
            t_glob = np.arange(pos, pos + n_seg, dtype=np.float64) / max(1, total_n)
            f0_traj[pos : pos + n_seg] = self.base_f0 * (1.10 - 0.22 * t_glob + 0.015 * np.sin(2.0 * math.pi * 5.2 * (pos + np.arange(n_seg)) / self.sr))

            env_win = np.sin(math.pi * np.linspace(0.0, 1.0, n_seg)) ** 0.35
            if manner == "stop":
                # Closure silence -> burst impulse -> VOT aspiration
                cl = int(0.45 * n_seg)
                bu = min(n_seg, cl + max(8, int(0.008 * self.sr)))
                if voiced:
                    voice_gain[pos : pos + cl] = 0.14
                    voice_gain[pos + bu : pos + n_seg] = 0.65 * np.linspace(0.3, 1.0, n_seg - bu)
                burst = self._bandpass_noise(bu - cl, f2_pts[idx], 1200.0) * 1.4
                noise_src[pos + cl : pos + bu] = burst
                if not voiced and bu < n_seg:
                    noise_src[pos + bu : pos + n_seg] = self._bandpass_noise(n_seg - bu, 2600.0, 1500.0) * np.linspace(0.8, 0.1, n_seg - bu)
            elif manner in ("fricative", "affricate"):
                c_hz = _FRIC_CENTER_HZ.get(ph, 3500.0)
                if manner == "affricate":
                    cl = int(0.30 * n_seg)
                    noise_src[pos + cl : pos + n_seg] = self._bandpass_noise(n_seg - cl, c_hz, 1100.0) * 0.9 * np.sin(math.pi * np.linspace(0.0, 1.0, n_seg - cl)) ** 0.4
                else:
                    noise_src[pos : pos + n_seg] = self._bandpass_noise(n_seg, c_hz, 1000.0) * 0.72 * env_win
                if voiced:
                    voice_gain[pos : pos + n_seg] = 0.50 * env_win
            elif manner == "nasal":
                voice_gain[pos : pos + n_seg] = 0.85 * env_win
                nasal_fz[pos : pos + n_seg] = _NASAL_ZERO_HZ.get(ph, 1200.0)
                nasal_depth[pos : pos + n_seg] = 0.90 * env_win
            else:
                voice_gain[pos : pos + n_seg] = 1.0 * env_win
            pos += n_seg

        glottal = self._rosenberg_pulse_deriv(f0_traj)
        excitation = glottal * voice_gain + noise_src * 0.45

        # Apply nasal antiresonant zero notch then cascade F1 -> F2 -> F3 resonant poles
        notched = self._biquad_zero_notch(excitation, nasal_fz, nasal_depth)
        y1 = self._biquad_pole(notched, f1_traj, _FORMANT_BW[0])
        y2 = self._biquad_pole(y1, f2_traj, _FORMANT_BW[1])
        y3 = self._biquad_pole(y2, f3_traj, _FORMANT_BW[2])

        # Pre-emphasis blend preserves natural glottal + formant warmth without clipping
        out = 0.55 * y1 + 0.30 * y2 + 0.15 * y3
        peak = float(np.max(np.abs(out)))
        out = (out / max(1e-9, peak)) * 0.86
        pcm16 = np.clip(out * 32767.0, -32767, 32767).astype(np.int16)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm16.tobytes())

        spectral = extract_wav_formant_energy_profile(out_path)
        return {
            "wav_path": str(out_path),
            "sample_rate": self.sr,
            "samples": int(len(pcm16)),
            "duration_sec": round(len(pcm16) / self.sr, 4),
            "phoneme_count": len(seq),
            "total_input_phonemes": len(phonemes),
            "truncated": truncated,
            "engine": "RosenbergGlottal_BiquadF1F2F3_NasalZeroNotch_CVCoarticulation",
            "rms_energy": spectral["rms_energy"],
            "spectral_centroid_hz": spectral["spectral_centroid_hz"],
            "band_energies": spectral["band_energies"],
        }


def extract_wav_formant_energy_profile(wav_path: Path) -> Dict[str, Any]:
    """Reads a 16-bit PCM WAV file and computes real spectral centroid & F1/F2/F3 band energies."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if len(samples) == 0:
        return {"sample_rate": sr, "rms_energy": 0.0, "spectral_centroid_hz": 0.0, "band_energies": [0.0, 0.0, 0.0]}
    rms = float(np.sqrt(np.mean(samples * samples)))
    win = np.hanning(len(samples))
    spec = np.abs(np.fft.rfft(samples * win))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    mag_sum = float(np.sum(spec)) + 1e-12
    centroid = float(np.sum(freqs * spec) / mag_sum)
    b_f1 = float(np.sum(spec[(freqs >= 150.0) & (freqs < 900.0)] ** 2))
    b_f2 = float(np.sum(spec[(freqs >= 900.0) & (freqs < 2300.0)] ** 2))
    b_f3 = float(np.sum(spec[(freqs >= 2300.0) & (freqs < 4500.0)] ** 2))
    tot = b_f1 + b_f2 + b_f3 + 1e-12
    return {
        "sample_rate": sr,
        "frames": int(len(samples)),
        "rms_energy": round(rms, 6),
        "spectral_centroid_hz": round(centroid, 2),
        "band_energies": [round(b_f1 / tot, 4), round(b_f2 / tot, 4), round(b_f3 / tot, 4)],
    }
