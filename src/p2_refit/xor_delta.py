"""CUDA BF16 Byte-Split + Warp-Ballot XOR-Delta Engine with PyTorch CPU fallback."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

_EXT = None
_EXT_TRIED = False


@dataclass(frozen=True)
class XorDeltaPayload:
    """Compact wire representation of a BF16 XOR delta."""

    hi_masks: torch.Tensor
    lo_masks: torch.Tensor
    packed_bytes: torch.Tensor
    num_elems: int
    original_bytes: int

    @property
    def wire_bytes(self) -> int:
        return (
            self.hi_masks.numel() * 4
            + self.lo_masks.numel() * 4
            + self.packed_bytes.numel()
        )

    @property
    def compression_ratio(self) -> float:
        if self.wire_bytes == 0:
            return 1.0
        return self.original_bytes / float(self.wire_bytes)

    @property
    def payload_reduction_pct(self) -> float:
        if self.original_bytes == 0:
            return 0.0
        return 100.0 * (1.0 - (self.wire_bytes / float(self.original_bytes)))


def _ensure_msvc_in_path() -> None:
    scripts_dir = str(Path(sys.executable).parent)
    if scripts_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = scripts_dir + os.pathsep + os.environ.get("PATH", "")
    if os.name != "nt":
        return
    import shutil

    if shutil.which("cl.exe"):
        return
    candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.40.33807\bin\Hostx64\x64",
    ]
    for path in candidates:
        if Path(path).is_dir():
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
            break


def load_cuda_extension(verbose: bool = False) -> Optional[object]:
    """JIT-compile and cache the CUDA XOR-delta extension when CUDA + nvcc are available."""
    global _EXT, _EXT_TRIED
    if _EXT is not None:
        return _EXT
    if _EXT_TRIED or not torch.cuda.is_available():
        return None
    _EXT_TRIED = True

    _ensure_msvc_in_path()
    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parents[2] / "csrc"
    build_dir = csrc_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="p2_xor_delta_cuda",
        sources=[str(csrc_dir / "bindings.cpp"), str(csrc_dir / "xor_delta.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build_dir),
        verbose=verbose,
    )
    return _EXT


def _encode_cpu_reference(w_prev: torch.Tensor, w_new: torch.Tensor) -> XorDeltaPayload:
    num_elems = w_prev.numel()
    num_warps = (num_elems + 31) // 32
    padded = num_warps * 32
    prev_i16 = w_prev.contiguous().view(torch.int16).reshape(-1)
    new_i16 = w_new.contiguous().view(torch.int16).reshape(-1)
    delta = torch.bitwise_xor(prev_i16, new_i16).to(torch.int32) & 0xFFFF
    if padded > num_elems:
        delta = torch.nn.functional.pad(delta, (0, padded - num_elems))
    warps = delta.view(num_warps, 32)
    hi = ((warps >> 8) & 0xFF).to(torch.uint8)
    lo = (warps & 0xFF).to(torch.uint8)

    bit_weights = (1 << torch.arange(32, device=w_prev.device, dtype=torch.int64)).unsqueeze(0)
    hi_masks = ((hi != 0).to(torch.int64) * bit_weights).sum(dim=1).to(torch.uint32)
    lo_masks = ((lo != 0).to(torch.int64) * bit_weights).sum(dim=1).to(torch.uint32)

    chunks = []
    for w in range(num_warps):
        h_nz = hi[w][hi[w] != 0]
        l_nz = lo[w][lo[w] != 0]
        if h_nz.numel():
            chunks.append(h_nz)
        if l_nz.numel():
            chunks.append(l_nz)
    packed = torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.uint8, device=w_prev.device)
    return XorDeltaPayload(
        hi_masks=hi_masks,
        lo_masks=lo_masks,
        packed_bytes=packed,
        num_elems=num_elems,
        original_bytes=num_elems * 2,
    )


def _decode_cpu_reference(w_prev: torch.Tensor, payload: XorDeltaPayload) -> None:
    if payload.packed_bytes.numel() == 0 or payload.num_elems == 0:
        return
    flat = w_prev.view(torch.int16).reshape(-1)
    packed = payload.packed_bytes
    offset = 0
    num_warps = payload.hi_masks.numel()
    for w in range(num_warps):
        hm = int(payload.hi_masks[w].item())
        lm = int(payload.lo_masks[w].item())
        if (hm | lm) == 0:
            continue
        base = w * 32
        for lane in range(32):
            if (hm >> lane) & 1:
                idx = base + lane
                if idx < payload.num_elems:
                    val = (int(flat[idx].item()) & 0xFFFF) ^ (int(packed[offset].item()) << 8)
                    flat[idx] = val - 65536 if val >= 32768 else val
                offset += 1
        for lane in range(32):
            if (lm >> lane) & 1:
                idx = base + lane
                if idx < payload.num_elems:
                    val = (int(flat[idx].item()) & 0xFFFF) ^ int(packed[offset].item())
                    flat[idx] = val - 65536 if val >= 32768 else val
                offset += 1


def encode_xor_delta(w_prev: torch.Tensor, w_new: torch.Tensor) -> XorDeltaPayload:
    """Encode BF16 weight delta using CUDA byte-split warp-ballot compaction."""
    if w_prev.dtype != torch.bfloat16 or w_new.dtype != torch.bfloat16:
        raise TypeError("encode_xor_delta requires torch.bfloat16 tensors")
    if w_prev.shape != w_new.shape:
        raise ValueError(f"Shape mismatch: {tuple(w_prev.shape)} vs {tuple(w_new.shape)}")

    w_prev_c = w_prev.contiguous().reshape(-1)
    w_new_c = w_new.contiguous().reshape(-1)

    if w_prev_c.is_cuda:
        ext = load_cuda_extension()
        if ext is not None:
            hi_masks, lo_masks, packed_bytes = ext.encode_xor_delta_cuda(w_prev_c, w_new_c)
            return XorDeltaPayload(
                hi_masks=hi_masks,
                lo_masks=lo_masks,
                packed_bytes=packed_bytes,
                num_elems=w_prev_c.numel(),
                original_bytes=w_prev_c.numel() * 2,
            )

    return _encode_cpu_reference(w_prev_c, w_new_c)


def decode_xor_delta_inplace(w_prev: torch.Tensor, payload: XorDeltaPayload) -> None:
    """Reconstruct target BF16 weights in-place on `w_prev` (bitwise exact)."""
    if w_prev.dtype != torch.bfloat16:
        raise TypeError("decode_xor_delta_inplace requires torch.bfloat16 tensor")
    if not w_prev.is_contiguous():
        raise ValueError("decode_xor_delta_inplace requires contiguous tensor for in-place update")
    if w_prev.numel() != payload.num_elems:
        raise ValueError(f"Element count mismatch: {w_prev.numel()} vs {payload.num_elems}")
    expected_warps = (payload.num_elems + 31) // 32
    if payload.hi_masks.numel() != expected_warps or payload.lo_masks.numel() != expected_warps:
        raise ValueError(
            f"Mask length mismatch: expected {expected_warps} warps, "
            f"got hi={payload.hi_masks.numel()} lo={payload.lo_masks.numel()}"
        )
    if payload.hi_masks.device != payload.lo_masks.device or payload.hi_masks.device != w_prev.device:
        raise ValueError("Payload masks must live on the same device as w_prev")
    if payload.packed_bytes.numel() > 2 * payload.num_elems:
        raise ValueError("Packed payload is longer than 2 bytes per element")

    if w_prev.is_cuda:
        ext = load_cuda_extension()
        if ext is not None:
            ext.decode_xor_delta_inplace_cuda(
                w_prev.reshape(-1),
                payload.hi_masks,
                payload.lo_masks,
                payload.packed_bytes,
            )
            return

    _decode_cpu_reference(w_prev, payload)
