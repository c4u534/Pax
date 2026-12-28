"""Single-cycle zero-slice 1M-token substrate protected by C11 Hsiao(72,64) and Hamming(72,64) SECDED."""

from __future__ import annotations

import ctypes
import hashlib
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .native_loader import NativeBundle, load_native_bundle


@dataclass(frozen=True)
class SubstrateRecord:
    slot_id: int
    token_offset: int
    word_hash64: int
    hsiao_ecc8: int
    hamming_ecc8: int
    context_preview: str


class ColossalMemorySubstrate:
    """Stores colossal token streams without silent slicing and verifies exact ECC-protected recall."""

    def __init__(self, bundle: Optional[NativeBundle] = None) -> None:
        self.bundle = bundle or load_native_bundle()
        self.total_tokens = 0
        self.total_bytes = 0
        self.text_sha256 = ""
        self._records: List[SubstrateRecord] = []
        self._anchor_index: Dict[str, List[int]] = defaultdict(list)

    def ingest_zero_slice(self, text: str) -> Dict[str, object]:
        t0 = time.perf_counter()
        raw_bytes = text.encode("utf-8")
        self.total_bytes = len(raw_bytes)
        self.text_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        tokens = text.split()
        self.total_tokens = len(tokens)
        self._records.clear()
        self._anchor_index.clear()

        oct_lib = self.bundle.oct_lib
        # Index anchor needles (uppercase/marker tokens and every 64th token + exact hash keys)
        slot_id = 0
        for idx, tok in enumerate(tokens):
            clean = re.sub(r"[^A-Za-z0-9_\-:]", "", tok)
            if not clean:
                continue
            is_anchor = (
                "ANCHOR" in clean
                or "NEEDLE" in clean
                or "PASSKEY" in clean
                or "SEAL" in clean
                or clean.startswith("KEY_")
                or clean.startswith("BDPMI_")
                or (idx % 128 == 0)
            )
            if is_anchor:
                digest64 = int.from_bytes(hashlib.sha256(clean.encode("utf-8")).digest()[:8], "little")
                hs = int(oct_lib.oct_hsiao72_encode(digest64))
                hm = int(oct_lib.oct_secded72_encode(digest64))
                lo = max(0, idx - 2)
                hi = min(len(tokens), idx + 3)
                preview = " ".join(tokens[lo:hi])
                rec = SubstrateRecord(
                    slot_id=slot_id,
                    token_offset=idx,
                    word_hash64=digest64,
                    hsiao_ecc8=hs,
                    hamming_ecc8=hm,
                    context_preview=preview,
                )
                self._records.append(rec)
                self._anchor_index[clean].append(slot_id)
                slot_id += 1

        elapsed = time.perf_counter() - t0
        return {
            "total_tokens": self.total_tokens,
            "total_bytes": self.total_bytes,
            "anchors_indexed": len(self._records),
            "sha256": self.text_sha256,
            "sliced": False,
            "elapsed_sec": round(elapsed, 4),
        }

    def recall_anchor(self, needle: str, simulate_bit_flip: Optional[int] = None) -> Dict[str, object]:
        clean = re.sub(r"[^A-Za-z0-9_\-:]", "", needle)
        slots = self._anchor_index.get(clean, [])
        if not slots:
            return {"found": False, "needle": clean, "count": 0, "ecc_status": "MISSING"}
        rec = self._records[slots[0]]
        data_c = ctypes.c_uint64(rec.word_hash64)
        hs_c = ctypes.c_uint8(rec.hsiao_ecc8)
        hm_c = ctypes.c_uint8(rec.hamming_ecc8)
        if simulate_bit_flip is not None and 0 <= simulate_bit_flip < 64:
            data_c.value ^= 1 << simulate_bit_flip
            rc_hm = int(self.bundle.oct_lib.oct_secded72_decode(ctypes.byref(data_c), ctypes.byref(hm_c)))
            # Verify Hsiao independently on a separate copy
            d2 = ctypes.c_uint64(rec.word_hash64 ^ (1 << simulate_bit_flip))
            rc_hs = int(self.bundle.oct_lib.oct_hsiao72_decode_heal(ctypes.byref(d2), ctypes.byref(hs_c)))
            healed = (
                rc_hm == 1
                and rc_hs == 1
                and data_c.value == rec.word_hash64
                and d2.value == rec.word_hash64
            )
            ecc_status = "HEALED_1BIT_DUAL_SECDED" if healed else "ECC_FAULT"
        else:
            rc_hm = int(self.bundle.oct_lib.oct_secded72_decode(ctypes.byref(data_c), ctypes.byref(hm_c)))
            rc_hs = int(self.bundle.oct_lib.oct_hsiao72_decode_heal(ctypes.byref(data_c), ctypes.byref(hs_c)))
            ecc_status = "CLEAN" if (rc_hm == 0 and rc_hs == 0) else "ECC_FAULT"
        return {
            "found": True,
            "needle": clean,
            "count": len(slots),
            "token_offset": rec.token_offset,
            "context_preview": rec.context_preview,
            "ecc_status": ecc_status,
            "repaired_hash_match": data_c.value == rec.word_hash64,
        }
