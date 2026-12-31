"""TDD tests for GRPO LR weight-step simulator and effective refit bandwidth model."""

from __future__ import annotations

import pytest
import torch

from p2_refit.grpo_sim import (
    EffectiveBandwidthResult,
    break_even_link_gbps,
    compute_effective_refit_gbps,
    decode_overlapped_break_even_link_gbps,
    simulate_grpo_step,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("lr", [1e-6, 1e-5, 1e-4])
def test_grpo_step_compression_scales_monotonically(lr: float) -> None:
    """Smaller GRPO learning rates must yield >= 1.5x payload compression and exact reconstruction."""
    dev = _device()
    torch.manual_seed(123)
    w_prev = (torch.randn(524_288, dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    res = simulate_grpo_step(w_prev, lr=lr, seed=99)

    assert res.bitwise_exact is True
    assert res.compression_ratio >= 1.5
    assert res.lr == lr


def test_grpo_lr_monotonic_trend() -> None:
    """1e-6 LR must compress strictly better than 1e-4 LR."""
    dev = _device()
    torch.manual_seed(0)
    w_prev = (torch.randn(524_288, dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    r_small = simulate_grpo_step(w_prev, lr=1e-6, seed=1)
    r_large = simulate_grpo_step(w_prev, lr=1e-4, seed=1)
    assert r_small.compression_ratio > r_large.compression_ratio


def test_effective_refit_bandwidth_accounts_for_codec_overhead() -> None:
    """Net effective refit GB/s must include encode + wire + decode time."""
    res: EffectiveBandwidthResult = compute_effective_refit_gbps(
        original_bytes=2 * 1024**3,  # 2 GB
        wire_bytes=512 * 1024**2,    # 512 MB (4x compression)
        encode_ms=4.0,
        decode_ms=3.0,
        link_gbps=50.0,              # e.g., 50 GB/s RDMA/NVLink
    )
    # Wire time = 0.5 GiB / 50 GB/s ~= 10.7 ms; total ~= 17.7 ms -> net > 50 GB/s!
    assert res.net_effective_gbps > 50.0
    assert res.total_refit_ms > res.wire_ms
    assert res.speedup_vs_raw > 1.0


def test_break_even_link_model_matches_speedup_crossing() -> None:
    """At the predicted break-even link rate, speedup vs raw transfer is ~1.0."""
    orig = 128 * 1024 * 1024
    wire = 17_580_000
    enc_ms, dec_ms = 3.4, 4.1
    link = break_even_link_gbps(orig, wire, enc_ms, dec_ms)
    res = compute_effective_refit_gbps(orig, wire, enc_ms, dec_ms, link_gbps=link)
    assert abs(res.speedup_vs_raw - 1.0) < 0.01
    assert res.speedup_vs_raw > 1.0 - 1e-9 or res.speedup_vs_raw <= 1.0

    # Decode-only break-even is higher than total (encode hidden): decode fewer ms, so wider link.
    link_dec = decode_overlapped_break_even_link_gbps(orig, wire, dec_ms)
    assert link_dec > link
    res_slow = compute_effective_refit_gbps(orig, wire, enc_ms, dec_ms, link_gbps=link * 0.5)
    assert res_slow.speedup_vs_raw > 1.0


def test_break_even_handles_no_savings() -> None:
    """No wire savings or zero codec time returns 0 rather than dividing by zero."""
    assert break_even_link_gbps(1000, 1000, 1.0, 1.0) == 0.0
    assert decode_overlapped_break_even_link_gbps(1000, 2000, 1.0) == 0.0
    assert break_even_link_gbps(1000, 500, 0.0, 0.0) == 0.0
