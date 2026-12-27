"""TDD tests for CUDA BF16 XOR-delta encoder and in-place reconstructor."""

from __future__ import annotations

import pytest
import torch

from p2_refit.xor_delta import encode_xor_delta, decode_xor_delta_inplace


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("num_elems", [1, 7, 31, 32, 33, 255, 256, 1024, 65537])
def test_xor_delta_bitwise_exact_roundtrip(num_elems: int) -> None:
    """In-place decode must reproduce w_new bitwise (torch.equal == True) for any length."""
    dev = _device()
    torch.manual_seed(42)
    w_prev = torch.randn(num_elems, dtype=torch.bfloat16, device=dev)
    w_new = w_prev.clone()
    # Perturb ~15% of elements with small and large deltas
    mask = torch.rand(num_elems, device=dev) < 0.15
    noise = (torch.randn(num_elems, dtype=torch.float32, device=dev) * 1e-3).to(torch.bfloat16)
    w_new[mask] = (w_new[mask].float() + noise[mask].float()).to(torch.bfloat16)

    payload = encode_xor_delta(w_prev, w_new)
    target = w_prev.clone()
    decode_xor_delta_inplace(target, payload)

    assert target.data_ptr() != w_new.data_ptr()
    assert torch.equal(target.view(torch.uint16), w_new.view(torch.uint16))


def test_xor_delta_special_bf16_bit_patterns() -> None:
    """Verify -0.0, +0.0, inf, -inf, subnormals, and NaN bit patterns survive XOR round-trip."""
    dev = _device()
    bits_prev = torch.tensor(
        [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x3F80, 0xBF80],
        dtype=torch.uint16,
        device=dev,
    )
    bits_new = torch.tensor(
        [0x8000, 0x0000, 0xFF80, 0x7FC0, 0x7F81, 0x0002, 0x3F81, 0xBF80],
        dtype=torch.uint16,
        device=dev,
    )
    w_prev = bits_prev.view(torch.bfloat16)
    w_new = bits_new.view(torch.bfloat16)

    payload = encode_xor_delta(w_prev, w_new)
    recon = w_prev.clone()
    decode_xor_delta_inplace(recon, payload)

    assert torch.equal(recon.view(torch.uint16), bits_new)


def test_xor_delta_identical_tensors_zero_payload_bytes() -> None:
    """Identical tensors must produce 0 compacted data bytes (only mask headers)."""
    dev = _device()
    w = torch.randn(4096, dtype=torch.bfloat16, device=dev)
    payload = encode_xor_delta(w, w.clone())
    assert payload.packed_bytes.numel() == 0
    assert payload.compression_ratio > 7.5


def test_xor_delta_grpo_lr_compression() -> None:
    """At realistic GRPO LR (1e-5), byte-split XOR delta achieves >= 2x compression."""
    dev = _device()
    torch.manual_seed(7)
    n = 1_048_576  # 2 MB BF16 slab
    w_prev = (torch.randn(n, dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    grad = torch.randn(n, dtype=torch.float32, device=dev)
    w_new = (w_prev.float() - 1e-5 * grad).to(torch.bfloat16)

    payload = encode_xor_delta(w_prev, w_new)
    assert payload.compression_ratio >= 2.0

    recon = w_prev.clone()
    decode_xor_delta_inplace(recon, payload)
    assert torch.equal(recon.view(torch.uint16), w_new.view(torch.uint16))
