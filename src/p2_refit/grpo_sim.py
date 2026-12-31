"""GRPO policy-step BF16 weight simulator and net effective refit bandwidth model."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from p2_refit.xor_delta import decode_xor_delta_inplace, encode_xor_delta


@dataclass(frozen=True)
class GrpoStepResult:
    lr: float
    num_elems: int
    original_bytes: int
    wire_bytes: int
    compression_ratio: float
    payload_reduction_pct: float
    bitwise_exact: bool


@dataclass(frozen=True)
class EffectiveBandwidthResult:
    original_bytes: int
    wire_bytes: int
    encode_ms: float
    wire_ms: float
    decode_ms: float
    total_refit_ms: float
    raw_refit_ms: float
    net_effective_gbps: float
    speedup_vs_raw: float


def simulate_grpo_step(
    w_prev: torch.Tensor,
    lr: float,
    seed: int = 0,
) -> GrpoStepResult:
    """Simulate one GRPO AdamW-style BF16 update and measure XOR-delta compression."""
    if w_prev.dtype != torch.bfloat16:
        raise TypeError("w_prev must be torch.bfloat16")

    gen = torch.Generator(device=w_prev.device)
    gen.manual_seed(seed)

    # AdamW normalized step ~ lr * sign/clipped-normal update
    adam_dir = torch.randn(w_prev.shape, dtype=torch.float32, device=w_prev.device, generator=gen)
    adam_dir = torch.clamp(adam_dir, -3.0, 3.0)
    w_new = (w_prev.float() - lr * adam_dir).to(torch.bfloat16)

    payload = encode_xor_delta(w_prev, w_new)
    recon = w_prev.clone()
    decode_xor_delta_inplace(recon, payload)
    exact = bool(torch.equal(recon.view(torch.uint16), w_new.view(torch.uint16)))

    return GrpoStepResult(
        lr=lr,
        num_elems=w_prev.numel(),
        original_bytes=payload.original_bytes,
        wire_bytes=payload.wire_bytes,
        compression_ratio=payload.compression_ratio,
        payload_reduction_pct=payload.payload_reduction_pct,
        bitwise_exact=exact,
    )


def compute_effective_refit_gbps(
    original_bytes: int,
    wire_bytes: int,
    encode_ms: float,
    decode_ms: float,
    link_gbps: float,
) -> EffectiveBandwidthResult:
    """Compute net effective refit GB/s including encode + wire + decode overhead."""
    if link_gbps <= 0:
        raise ValueError("link_gbps must be positive")
    wire_gb = wire_bytes / 1e9
    orig_gb = original_bytes / 1e9
    wire_ms = (wire_gb / link_gbps) * 1e3
    raw_refit_ms = (orig_gb / link_gbps) * 1e3
    total_refit_ms = encode_ms + wire_ms + decode_ms
    net_effective_gbps = orig_gb / (total_refit_ms / 1e3) if total_refit_ms > 0 else 0.0
    speedup_vs_raw = raw_refit_ms / total_refit_ms if total_refit_ms > 0 else 1.0

    return EffectiveBandwidthResult(
        original_bytes=original_bytes,
        wire_bytes=wire_bytes,
        encode_ms=encode_ms,
        wire_ms=wire_ms,
        decode_ms=decode_ms,
        total_refit_ms=total_refit_ms,
        raw_refit_ms=raw_refit_ms,
        net_effective_gbps=net_effective_gbps,
        speedup_vs_raw=speedup_vs_raw,
    )


def break_even_link_gbps(
    original_bytes: int,
    wire_bytes: int,
    encode_ms: float,
    decode_ms: float,
) -> float:
    """Link rate (GB/s) below which total codec + wire time beats raw transfer.

    Speedup > 1 when (orig - wire) / link > encode + decode, i.e.
    link < (orig - wire) / (encode + decode).
    """
    saved_gb = (original_bytes - wire_bytes) / 1e9
    total_s = (encode_ms + decode_ms) / 1e3
    if saved_gb <= 0.0 or total_s <= 0.0:
        return 0.0
    return saved_gb / total_s


def decode_overlapped_break_even_link_gbps(
    original_bytes: int,
    wire_bytes: int,
    decode_ms: float,
) -> float:
    """Link rate below which codec wins if encode is fully hidden behind training.

    Speedup > 1 when (orig - wire) / link > decode, i.e.
    link < (orig - wire) / decode.
    """
    saved_gb = (original_bytes - wire_bytes) / 1e9
    decode_s = decode_ms / 1e3
    if saved_gb <= 0.0 or decode_s <= 0.0:
        return 0.0
    return saved_gb / decode_s
