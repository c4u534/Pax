"""AutoPoET Zero-Drift ProductionTruingEngine (Gram-Schmidt + SO(N) SVD Procrustes) and exact Fraction RRE."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Tuple

import numpy as np


class RelativisticRelevanceEngine:
    """Exact rational Relativistic Relevance Engine (zero IEEE-754 drift)."""

    M_STASIS = Fraction(43, 12)
    H_LAT = Fraction(77, 24)
    DELTA_STASIS = Fraction(3, 8)
    LAMBDA_RATIO = Fraction(77, 86)
    INVARIANT_PROD = Fraction(3311, 288)

    @classmethod
    def verify_identities(cls) -> Dict[str, Any]:
        diff = cls.M_STASIS - cls.H_LAT
        ratio = cls.H_LAT / cls.M_STASIS
        prod = cls.M_STASIS * cls.H_LAT
        ok = (
            diff == cls.DELTA_STASIS
            and ratio == cls.LAMBDA_RATIO
            and prod == cls.INVARIANT_PROD
        )
        return {
            "passed": ok,
            "M_stasis": str(cls.M_STASIS),
            "H_lat": str(cls.H_LAT),
            "delta_stasis": str(diff),
            "lambda_ratio": str(ratio),
            "invariant_product": str(prod),
        }


class ProductionTruingEngine:
    """Single-vector Gram-Schmidt truing and batch SO(N) SVD Orthogonal Procrustes alignment."""

    @staticmethod
    def gram_schmidt_true(basis: np.ndarray) -> Tuple[np.ndarray, float]:
        """Orthonormalizes row vectors of basis (k x d) and returns max orthogonality drift."""
        arr = np.array(basis, dtype=np.float64, copy=True)
        k = arr.shape[0]
        q_rows = []
        for i in range(k):
            v = arr[i].copy()
            for q in q_rows:
                v -= float(np.dot(v, q)) * q
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-15:
                v /= nrm
            q_rows.append(v)
        q_mat = np.vstack(q_rows)
        drift = float(np.linalg.norm(q_mat @ q_mat.T - np.eye(k), ord="fro"))
        return q_mat, drift

    @staticmethod
    def procrustes_align(source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Computes proper rotation R in SO(d) minimizing ||source @ R - target||_F."""
        src = np.asarray(source, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)
        if src.shape != tgt.shape:
            raise ValueError(f"Procrustes shape mismatch: {src.shape} vs {tgt.shape}")
        cross = src.T @ tgt
        u, _, vt = np.linalg.svd(cross, full_matrices=True)
        r = u @ vt
        det_r = float(np.linalg.det(r))
        if det_r < 0.0:
            u[:, -1] *= -1.0
            r = u @ vt
            det_r = float(np.linalg.det(r))
        orth_err = float(np.linalg.norm(r.T @ r - np.eye(r.shape[0]), ord="fro"))
        residual = float(np.linalg.norm(src @ r - tgt, ord="fro"))
        return r, {
            "orthogonality_fro_err": orth_err,
            "det_R": det_r,
            "alignment_residual_fro": residual,
        }

    @classmethod
    def run_benchmark(cls, dim: int = 16, n_pts: int = 48, seed: int = 2026) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        raw_basis = rng.normal(size=(dim, dim))
        q_true, gs_drift = cls.gram_schmidt_true(raw_basis)
        if float(np.linalg.det(q_true)) < 0.0:
            q_true[-1, :] *= -1.0
        pts = rng.normal(size=(n_pts, dim))
        rotated = pts @ q_true.T
        r_est, metrics = cls.procrustes_align(rotated, pts)
        recover_err = float(np.linalg.norm(rotated @ r_est - pts, ord="fro"))
        rre = RelativisticRelevanceEngine.verify_identities()
        passed = (
            gs_drift < 1e-13
            and metrics["orthogonality_fro_err"] < 1e-12
            and abs(metrics["det_R"] - 1.0) < 1e-12
            and recover_err < 1e-11
            and bool(rre["passed"])
        )
        return {
            "passed": passed,
            "gram_schmidt_drift": gs_drift,
            "procrustes": {
                **metrics,
                "recover_err": recover_err,
            },
            "rre": rre,
        }
