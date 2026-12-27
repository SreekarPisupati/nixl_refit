"""TDD tests for nixlXferReqH handle-repost hazard & per-chunk checksum torture suite."""

from __future__ import annotations

import pytest
import torch

from p2_refit.repost_torture import (
    HandleState,
    XferHandlePool,
    chunk_fnv1a_checksums,
    run_repost_torture,
)


def test_handle_state_machine_rejects_premature_repost() -> None:
    """Reposting an active POSTED handle must raise RuntimeError when state-gated."""
    pool = XferHandlePool(num_handles=4, enforce_state_gate=True)
    h = pool.acquire_and_post(slot_id=0)
    assert h.state == HandleState.POSTED

    with pytest.raises(RuntimeError, match="stale|POSTED"):
        pool.repost(h, slot_id=1)

    pool.complete(h)
    assert h.state == HandleState.COMPLETED
    pool.repost(h, slot_id=1)
    assert h.state == HandleState.POSTED


def test_torture_suite_10k_ungated_catches_corruption_and_gated_zero_corruption() -> None:
    """Over 10,000 iterations, ungated repost reproduces corruption while gated has 0 errors."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ungated = run_repost_torture(
        iterations=10_000,
        num_handles=4,
        chunk_elems=1024,
        enforce_state_gate=False,
        device=dev,
        seed=7,
    )
    assert ungated.total_iterations == 10_000
    assert ungated.corruption_count > 0

    gated = run_repost_torture(
        iterations=10_000,
        num_handles=4,
        chunk_elems=1024,
        enforce_state_gate=True,
        device=dev,
        seed=7,
    )
    assert gated.total_iterations == 10_000
    assert gated.corruption_count == 0
    assert gated.repost_blocked_or_waited > 0


def test_chunk_checksums_detect_single_bit_flip() -> None:
    """Per-chunk checksums must detect a 1-bit flip anywhere in a BF16 slab."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    slab = torch.arange(4096, dtype=torch.int16, device=dev).view(torch.bfloat16)
    cs_a = chunk_fnv1a_checksums(slab, chunk_elems=512)

    corrupted = slab.clone()
    i16 = corrupted.view(torch.int16)
    i16[1337] ^= 1
    cs_b = chunk_fnv1a_checksums(corrupted, chunk_elems=512)

    assert cs_a.shape == (8,)
    assert not torch.equal(cs_a, cs_b)
    assert torch.equal(cs_a[:2], cs_b[:2])
    assert cs_a[2] != cs_b[2]
