"""Handle-repost state-machine & per-chunk checksum torture suite (nixl#1433)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import torch


class HandleState(str, Enum):
    IDLE = "IDLE"
    POSTED = "POSTED"
    COMPLETED = "COMPLETED"


@dataclass
class XferHandle:
    handle_id: int
    slot_id: int = -1
    generation: int = 0
    state: HandleState = HandleState.IDLE


@dataclass(frozen=True)
class TortureReport:
    total_iterations: int
    enforce_state_gate: bool
    corruption_count: int
    repost_blocked_or_waited: int


class XferHandlePool:
    """Models nixlXferReqH lifecycle with optional state-machine gating."""

    def __init__(self, num_handles: int, enforce_state_gate: bool = True) -> None:
        if num_handles <= 0:
            raise ValueError("num_handles must be positive")
        self.enforce_state_gate = enforce_state_gate
        self.handles = [XferHandle(handle_id=i) for i in range(num_handles)]
        self._cursor = 0

    def next_handle(self) -> XferHandle:
        h = self.handles[self._cursor]
        self._cursor = (self._cursor + 1) % len(self.handles)
        return h

    def acquire_and_post(self, slot_id: int) -> XferHandle:
        h = self.next_handle()
        if h.state == HandleState.POSTED:
            self.repost(h, slot_id)
            return h
        h.slot_id = slot_id
        h.generation += 1
        h.state = HandleState.POSTED
        return h

    def complete(self, handle: XferHandle) -> None:
        handle.state = HandleState.COMPLETED

    def repost(self, handle: XferHandle, slot_id: int) -> None:
        if self.enforce_state_gate and handle.state == HandleState.POSTED:
            raise RuntimeError(
                f"Cannot repost stale handle {handle.handle_id} while state is POSTED"
            )
        handle.slot_id = slot_id
        handle.generation += 1
        handle.state = HandleState.POSTED


def chunk_fnv1a_checksums(slab: torch.Tensor, chunk_elems: int) -> torch.Tensor:
    """Compute a deterministic position-weighted 64-bit checksum per chunk."""
    flat = slab.contiguous().view(torch.uint16).reshape(-1)
    if flat.numel() % chunk_elems != 0:
        raise ValueError(f"Slab length {flat.numel()} not divisible by chunk_elems={chunk_elems}")
    num_chunks = flat.numel() // chunk_elems
    chunks = flat.view(num_chunks, chunk_elems).to(torch.int64) + 1
    weights = (
        torch.arange(1, chunk_elems + 1, device=flat.device, dtype=torch.int64) * 2654435761
    ) | 1
    return (chunks * weights.unsqueeze(0)).sum(dim=1)


def run_repost_torture(
    iterations: int = 10_000,
    num_handles: int = 4,
    chunk_elems: int = 1024,
    enforce_state_gate: bool = True,
    device: torch.device | str = "cpu",
    seed: int = 7,
) -> TortureReport:
    """Stress-test async handle reposts with per-chunk checksum validation."""
    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    pool = XferHandlePool(num_handles=num_handles, enforce_state_gate=enforce_state_gate)
    src_slots = torch.randint(
        0, 65536, (num_handles, chunk_elems), dtype=torch.int32, device=dev, generator=gen
    ).to(torch.uint16).view(torch.bfloat16)
    dst_slots = torch.zeros_like(src_slots)

    in_flight: list[tuple[XferHandle, int, torch.Tensor]] = []
    corruption_count = 0
    repost_blocked_or_waited = 0

    for step in range(iterations):
        slot = step % num_handles
        h = pool.next_handle()

        if h.state == HandleState.POSTED and enforce_state_gate:
            # State-gated: drain/complete in-flight handle BEFORE mutating src_slots[slot]
            repost_blocked_or_waited += 1
            for idx_f, (fh, fslot, fcs) in enumerate(in_flight):
                if fh.handle_id == h.handle_id:
                    dst_slots[fslot].copy_(src_slots[fslot])
                    actual_cs = chunk_fnv1a_checksums(dst_slots[fslot], chunk_elems=chunk_elems)
                    if not torch.equal(actual_cs, fcs):
                        corruption_count += 1
                    pool.complete(fh)
                    in_flight.pop(idx_f)
                    break

        # Produce fresh weights into `slot`
        src_slots[slot].view(torch.int16).copy_(
            torch.randint(
                -32768, 32768, (chunk_elems,), dtype=torch.int32, device=dev, generator=gen
            ).to(torch.int16)
        )
        expected_cs = chunk_fnv1a_checksums(src_slots[slot], chunk_elems=chunk_elems)

        if h.state == HandleState.POSTED and not enforce_state_gate:
            # Unsafe repost: overwrite descriptor while prior transfer hasn't drained!
            pool.repost(h, slot_id=slot)
            for idx_f, (fh, fslot, fcs) in enumerate(in_flight):
                if fh.handle_id == h.handle_id:
                    dst_slots[fslot].copy_(src_slots[fslot])
                    actual_cs = chunk_fnv1a_checksums(dst_slots[fslot], chunk_elems=chunk_elems)
                    if not torch.equal(actual_cs, fcs):
                        corruption_count += 1
                    in_flight.pop(idx_f)
                    break
            in_flight.append((h, slot, expected_cs))
            continue

        pool.repost(h, slot_id=slot)
        in_flight.append((h, slot, expected_cs))

        # Periodically complete older handles (lagging behind producer)
        if step % (num_handles + 1) == num_handles and in_flight:
            fh, fslot, fcs = in_flight.pop(0)
            dst_slots[fslot].copy_(src_slots[fslot])
            actual_cs = chunk_fnv1a_checksums(dst_slots[fslot], chunk_elems=chunk_elems)
            if not torch.equal(actual_cs, fcs):
                corruption_count += 1
            pool.complete(fh)

    # Drain remaining
    for fh, fslot, fcs in in_flight:
        dst_slots[fslot].copy_(src_slots[fslot])
        actual_cs = chunk_fnv1a_checksums(dst_slots[fslot], chunk_elems=chunk_elems)
        if not torch.equal(actual_cs, fcs):
            corruption_count += 1
        pool.complete(fh)

    return TortureReport(
        total_iterations=iterations,
        enforce_state_gate=enforce_state_gate,
        corruption_count=corruption_count,
        repost_blocked_or_waited=repost_blocked_or_waited,
    )
