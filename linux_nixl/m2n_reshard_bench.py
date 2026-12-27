"""Multi-GPU M2N Reshard vs. Gather-and-Broadcast Refit Benchmark (Spot 4x H100/IB).

Launch with:
    nsys profile -o m2n_vs_bcast --trace=cuda,nvtx,osrt \
        torchrun --nproc_per_node=4 linux_nixl/m2n_reshard_bench.py
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist

from p2_refit.xor_delta import decode_xor_delta_inplace, encode_xor_delta


def main() -> None:
    if not dist.is_available() or not torch.cuda.is_available():
        raise RuntimeError("Requires CUDA + torch.distributed (Linux multi-GPU tier)")

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # 256 MB BF16 shard per rank (1 GB total across 4 GPUs)
    shard_elems = 128 * 1024 * 1024
    w_prev = (torch.randn(shard_elems, dtype=torch.float32, device=device) * 0.02).to(torch.bfloat16)
    w_new = (w_prev.float() - 1e-5 * torch.randn(shard_elems, dtype=torch.float32, device=device)).to(
        torch.bfloat16
    )

    # 1. Gather-and-broadcast baseline (2x communication volume)
    gathered = [torch.empty_like(w_new) for _ in range(world_size)] if rank == 0 else None
    bcast_buf = torch.empty(shard_elems * world_size, dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.nvtx.range("gather_and_broadcast"):
        dist.gather(w_new, gather_list=gathered, dst=0)
        if rank == 0:
            torch.cat(gathered, out=bcast_buf)
        dist.broadcast(bcast_buf, src=0)
    torch.cuda.synchronize()
    bcast_ms = (time.perf_counter() - t0) * 1e3

    # 2. M2N direct point-to-point + XOR-delta refit
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.cuda.nvtx.range("m2n_xor_delta_refit"):
        payload = encode_xor_delta(w_prev, w_new)
        peer = (rank + 1) % world_size
        # Send compacted bytes to peer (ring P2P proxy for M2N shard)
        wire = payload.packed_bytes
        recv_buf = torch.empty_like(wire)
        send_op = dist.isend(wire, dst=peer)
        recv_op = dist.irecv(recv_buf, src=(rank - 1 + world_size) % world_size)
        send_op.wait()
        recv_op.wait()
        recon = w_prev.clone()
        decode_xor_delta_inplace(recon, payload)
    torch.cuda.synchronize()
    m2n_ms = (time.perf_counter() - t1) * 1e3

    if rank == 0:
        orig_gb = (shard_elems * 2 * world_size) / 1e9
        print(
            f"world_size={world_size} | "
            f"gather_bcast_ms={bcast_ms:.2f} | "
            f"m2n_xor_ms={m2n_ms:.2f} | "
            f"speedup={bcast_ms / max(m2n_ms, 1e-6):.2f}x | "
            f"compression={payload.compression_ratio:.2f}x | "
            f"effective_gbps={orig_gb / (m2n_ms / 1e3):.2f}"
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
