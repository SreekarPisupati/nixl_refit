"""Local RTX 4050 Benchmark: CUDA BF16 XOR-Delta & 10k Handle-Repost Torture Suite."""

from __future__ import annotations

import time
import torch

from p2_refit.grpo_sim import compute_effective_refit_gbps
from p2_refit.repost_torture import run_repost_torture
from p2_refit.xor_delta import decode_xor_delta_inplace, encode_xor_delta, load_cuda_extension


def bench_xor_delta() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for bench_xor_delta")
    device = torch.device("cuda")
    ext = load_cuda_extension()
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA extension loaded: {ext is not None}")

    num_elems = 64 * 1024 * 1024  # 128 MB BF16 slab (well within 4800 MB local-4050 cap)
    torch.manual_seed(42)
    w_prev = (torch.randn(num_elems, dtype=torch.float32, device=device) * 0.02).to(torch.bfloat16)
    grad = torch.randn(num_elems, dtype=torch.float32, device=device).clamp(-3.0, 3.0)

    print("\n### CUDA BF16 XOR-Delta Sweep (128 MB Slab, RTX 4050)")
    print("| LR | Wire MB | Reduction | Ratio | Encode ms | Decode ms | Net GB/s @50GB/s link | Bitwise Exact |")
    print("|---|---|---|---|---|---|---|---|")

    for lr in (1e-6, 1e-5, 1e-4):
        w_new = (w_prev.float() - lr * grad).to(torch.bfloat16)

        # Warmup
        _ = encode_xor_delta(w_prev, w_new)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(5):
            payload = encode_xor_delta(w_prev, w_new)
        torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - t0) * 1e3 / 5.0

        recon = w_prev.clone()
        decode_xor_delta_inplace(recon, payload)
        torch.cuda.synchronize()

        t1 = time.perf_counter()
        for _ in range(5):
            recon_loop = w_prev.clone()
            decode_xor_delta_inplace(recon_loop, payload)
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1e3 / 5.0

        exact = bool(torch.equal(recon.view(torch.int16), w_new.view(torch.int16)))
        eff = compute_effective_refit_gbps(
            original_bytes=payload.original_bytes,
            wire_bytes=payload.wire_bytes,
            encode_ms=encode_ms,
            decode_ms=decode_ms,
            link_gbps=50.0,
        )
        print(
            f"| {lr:.0e} | {payload.wire_bytes / 1e6:.2f} MB | "
            f"{payload.payload_reduction_pct:.1f}% | {payload.compression_ratio:.2f}x | "
            f"{encode_ms:.2f} ms | {decode_ms:.2f} ms | "
            f"{eff.net_effective_gbps:.2f} GB/s ({eff.speedup_vs_raw:.2f}x) | {exact} |"
        )


def bench_repost_torture() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n### 10,000-Iteration Handle-Repost & Checksum Torture Suite")
    print("| Mode | Iterations | Corruptions | Stale Reposts Gated |")
    print("|---|---|---|---|")
    for gated in (False, True):
        rep = run_repost_torture(
            iterations=10_000,
            num_handles=4,
            chunk_elems=1024,
            enforce_state_gate=gated,
            device=dev,
            seed=7,
        )
        label = "State-Gated (`IDLE->POSTED->COMPLETED`)" if gated else "Ungated (Reproduces `nixl#1433`)"
        print(f"| {label} | {rep.total_iterations} | {rep.corruption_count} | {rep.repost_blocked_or_waited} |")


if __name__ == "__main__":
    bench_xor_delta()
    bench_repost_torture()
