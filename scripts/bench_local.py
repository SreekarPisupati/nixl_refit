"""Local RTX 4050 benchmark: XOR-delta size/LR sweeps, link model, integrity audit, torture."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from p2_refit.grpo_sim import (
    break_even_link_gbps,
    compute_effective_refit_gbps,
    decode_overlapped_break_even_link_gbps,
)
from p2_refit.repost_torture import run_repost_torture
from p2_refit.xor_delta import decode_xor_delta_inplace, encode_xor_delta, load_cuda_extension


def _time_ms(fn, warmup: int = 2, reps: int = 5) -> float:
    """Return mean wall-clock ms over reps after warmup (CUDA synchronised)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / reps


def _make_weights(num_elems: int, device: torch.device, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    w_prev = (torch.randn(num_elems, dtype=torch.float32, device=device, generator=gen) * 0.02).to(
        torch.bfloat16
    )
    grad = torch.randn(num_elems, dtype=torch.float32, device=device, generator=gen).clamp(-3.0, 3.0)
    return w_prev, grad


def bench_lr_sweep(device: torch.device, lr_values=(1e-6, 1e-5, 1e-4), link_gbps: float = 50.0) -> list[dict]:
    num_elems = 64 * 1024 * 1024  # 128 MB BF16 slab
    w_prev, grad = _make_weights(num_elems, device)
    rows: list[dict] = []
    for lr in lr_values:
        w_new = (w_prev.float() - lr * grad).to(torch.bfloat16)
        payload = encode_xor_delta(w_prev, w_new)
        recon = w_prev.clone()
        decode_xor_delta_inplace(recon, payload)
        exact = bool(torch.equal(recon.view(torch.uint16), w_new.view(torch.uint16)))

        encode_ms = _time_ms(lambda: encode_xor_delta(w_prev, w_new))
        decode_ms = _time_ms(lambda: decode_xor_delta_inplace(w_prev.clone(), payload))
        eff = compute_effective_refit_gbps(
            original_bytes=payload.original_bytes,
            wire_bytes=payload.wire_bytes,
            encode_ms=encode_ms,
            decode_ms=decode_ms,
            link_gbps=link_gbps,
        )
        rows.append(
            {
                "lr": lr,
                "slab_elems": num_elems,
                "original_mb": round(payload.original_bytes / 1e6, 2),
                "wire_mb": round(payload.wire_bytes / 1e6, 2),
                "payload_reduction_pct": round(payload.payload_reduction_pct, 2),
                "compression_ratio": round(payload.compression_ratio, 3),
                "encode_ms": round(encode_ms, 3),
                "decode_ms": round(decode_ms, 3),
                "net_effective_gbps_at_50": round(eff.net_effective_gbps, 3),
                "speedup_vs_raw_at_50": round(eff.speedup_vs_raw, 3),
                "break_even_link_gbps": round(
                    break_even_link_gbps(payload.original_bytes, payload.wire_bytes, encode_ms, decode_ms), 2
                ),
                "decode_overlapped_break_even_gbps": round(
                    decode_overlapped_break_even_link_gbps(
                        payload.original_bytes, payload.wire_bytes, decode_ms
                    ),
                    2,
                ),
                "bitwise_exact": exact,
            }
        )
    return rows


def bench_size_sweep(device: torch.device, lr: float = 1e-5, link_gbps: float = 50.0) -> list[dict]:
    sizes_mb = [2, 16, 64, 128, 256]
    rows: list[dict] = []
    for size_mb in sizes_mb:
        num_elems = (size_mb * 1024 * 1024) // 2
        w_prev, grad = _make_weights(num_elems, device)
        w_new = (w_prev.float() - lr * grad).to(torch.bfloat16)
        payload = encode_xor_delta(w_prev, w_new)
        recon = w_prev.clone()
        decode_xor_delta_inplace(recon, payload)
        exact = bool(torch.equal(recon.view(torch.uint16), w_new.view(torch.uint16)))
        encode_ms = _time_ms(lambda: encode_xor_delta(w_prev, w_new), warmup=2, reps=3)
        decode_ms = _time_ms(lambda: decode_xor_delta_inplace(w_prev.clone(), payload), warmup=2, reps=3)
        eff = compute_effective_refit_gbps(
            original_bytes=payload.original_bytes,
            wire_bytes=payload.wire_bytes,
            encode_ms=encode_ms,
            decode_ms=decode_ms,
            link_gbps=link_gbps,
        )
        rows.append(
            {
                "slab_mb": size_mb,
                "lr": lr,
                "wire_mb": round(payload.wire_bytes / 1e6, 3),
                "payload_reduction_pct": round(payload.payload_reduction_pct, 2),
                "compression_ratio": round(payload.compression_ratio, 3),
                "encode_ms": round(encode_ms, 3),
                "decode_ms": round(decode_ms, 3),
                "net_effective_gbps_at_50": round(eff.net_effective_gbps, 3),
                "bitwise_exact": exact,
            }
        )
        del w_prev, grad, w_new, payload, recon
        torch.cuda.empty_cache()
    return rows


def bench_link_model(lr_rows: list[dict], link_gbps_values=(5.0, 10.0, 25.0, 50.0, 100.0)) -> list[dict]:
    rows: list[dict] = []
    for r in lr_rows:
        for link in link_gbps_values:
            eff = compute_effective_refit_gbps(
                original_bytes=int(round(r["original_mb"] * 1e6)),
                wire_bytes=int(round(r["wire_mb"] * 1e6)),
                encode_ms=r["encode_ms"],
                decode_ms=r["decode_ms"],
                link_gbps=link,
            )
            rows.append(
                {
                    "lr": r["lr"],
                    "link_gbps": link,
                    "total_refit_ms": round(eff.total_refit_ms, 3),
                    "raw_refit_ms": round(eff.raw_refit_ms, 3),
                    "speedup_vs_raw": round(eff.speedup_vs_raw, 3),
                    "net_effective_gbps": round(eff.net_effective_gbps, 3),
                }
            )
    return rows


def bench_integrity_audit(device: torch.device) -> dict:
    """Adversarial round-trip patterns across sizes and sparsity levels."""
    cases = []
    sizes = [1, 31, 32, 33, 1023, 1024, 65537]
    patterns = [
        ("all_flip", 1.0),
        ("sparse_1pct", 0.01),
        ("sparse_10pct", 0.10),
        ("half", 0.50),
        ("identical", 0.0),
    ]
    all_exact = True
    for n in sizes:
        gen = torch.Generator(device=device).manual_seed(1000 + n)
        w_prev = torch.randint(
            0, 65536, (n,), dtype=torch.int32, device=device, generator=gen
        ).to(torch.uint16).view(torch.bfloat16)
        for name, sparsity in patterns:
            if name == "all_flip":
                w_new = (
                    w_prev.view(torch.int16).to(torch.int32) ^ 0xFFFF
                ).to(torch.int16).view(torch.bfloat16)
            elif name == "identical":
                w_new = w_prev.clone()
            else:
                flip = torch.rand(n, device=device, generator=gen) < sparsity
                bits = torch.randint(
                    0, 65536, (n,), dtype=torch.int32, device=device, generator=gen
                ).to(torch.uint16)
                w_new = torch.where(flip, bits.view(torch.bfloat16), w_prev)
            payload = encode_xor_delta(w_prev, w_new)
            recon = w_prev.clone()
            decode_xor_delta_inplace(recon, payload)
            exact = bool(torch.equal(recon.view(torch.uint16), w_new.view(torch.uint16)))
            all_exact = all_exact and exact
            cases.append(
                {
                    "num_elems": n,
                    "pattern": name,
                    "wire_bytes": payload.wire_bytes,
                    "bitwise_exact": exact,
                }
            )
    return {"all_cases_exact": all_exact, "num_cases": len(cases), "cases": cases}


def bench_torture(device: torch.device) -> list[dict]:
    rows: list[dict] = []
    for gated in (False, True):
        rep = run_repost_torture(
            iterations=10_000,
            num_handles=4,
            chunk_elems=1024,
            enforce_state_gate=gated,
            device=device,
            seed=7,
        )
        rows.append(
            {
                "mode": "state_gated" if gated else "ungated",
                "iterations": rep.total_iterations,
                "corruptions": rep.corruption_count,
                "stale_reposts_gated": rep.repost_blocked_or_waited,
            }
        )
    return rows


def _write_markdown(out_path: Path, payload: dict) -> None:
    lines = [
        "# P2 Local Benchmarks - RTX 4050 Laptop (6 GB, SM 8.9)",
        "",
        f"Device: {payload['device']} | CUDA extension loaded: {payload['cuda_extension']} | "
        f"torch {payload['torch']}",
        "",
        "## 1. XOR-delta LR sweep (128 MB BF16 slab, 64M elements)",
        "",
        "Measured encode/decode on this GPU; net bandwidth and break-even link rates are derived",
        "from those measured timings. Wire bytes = mask headers + packed non-zero bytes (no transport framing).",
        "",
        "| LR | Wire MB | Reduction | Ratio | Encode ms | Decode ms | Net GB/s @50GB/s | Break-even link GB/s | Decode-only break-even GB/s | Bitwise exact |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["lr_sweep"]:
        lines.append(
            f"| {r['lr']:.0e} | {r['wire_mb']:.2f} | {r['payload_reduction_pct']:.1f}% | "
            f"{r['compression_ratio']:.2f}x | {r['encode_ms']:.2f} | {r['decode_ms']:.2f} | "
            f"{r['net_effective_gbps_at_50']:.2f} | {r['break_even_link_gbps']:.1f} | "
            f"{r['decode_overlapped_break_even_gbps']:.1f} | {r['bitwise_exact']} |"
        )
    lines += [
        "",
        "Break-even link = (original - wire) / (encode + decode). Decode-only = same numerator / decode,",
        "for the case where encode is hidden behind the training step. Above that link rate raw BF16",
        "transfer is faster on this GPU; the codec pays off on slower links or with encode overlap.",
        "",
        "## 2. Slab size sweep (LR 1e-5)",
        "",
        "| Slab MB | Wire MB | Reduction | Ratio | Encode ms | Decode ms | Net GB/s @50GB/s | Bitwise exact |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["size_sweep"]:
        lines.append(
            f"| {r['slab_mb']} | {r['wire_mb']:.3f} | {r['payload_reduction_pct']:.1f}% | "
            f"{r['compression_ratio']:.2f}x | {r['encode_ms']:.2f} | {r['decode_ms']:.2f} | "
            f"{r['net_effective_gbps_at_50']:.2f} | {r['bitwise_exact']} |"
        )
    lines += [
        "",
        "## 3. Link model (128 MB slab, LR 1e-5)",
        "",
        "| Link GB/s | Total refit ms | Raw transfer ms | Speedup vs raw | Net effective GB/s |",
        "|---|---|---|---|---|",
    ]
    for r in payload["link_model"]:
        if r["lr"] == 1e-5:
            lines.append(
                f"| {r['link_gbps']:.0f} | {r['total_refit_ms']:.2f} | {r['raw_refit_ms']:.2f} | "
                f"{r['speedup_vs_raw']:.2f}x | {r['net_effective_gbps']:.2f} |"
            )
    lines += [
        "",
        "## 4. 10,000-iteration handle-repost & checksum torture suite",
        "",
        "| Mode | Iterations | Corruptions | Stale reposts gated |",
        "|---|---|---|---|",
    ]
    for r in payload["torture"]:
        lines.append(
            f"| {r['mode']} | {r['iterations']} | {r['corruptions']} | {r['stale_reposts_gated']} |"
        )
    lines += [
        "",
        "## 5. Integrity audit",
        "",
        f"Adversarial round-trips across 7 sizes x 5 patterns: **{payload['integrity']['num_cases']} cases, "
        f"all exact = {payload['integrity']['all_cases_exact']}**.",
        "",
        "Note: local-4050 has no NIXL runtime, so NIXL slab registration, descriptor coalescing, and",
        "M2N measurements are not in this file. Those live in linux_nixl/ and require the Linux tiers.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the local benchmark")
    device = torch.device("cuda")
    ext = load_cuda_extension()
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA extension loaded: {ext is not None}")

    lr_rows = bench_lr_sweep(device)
    size_rows = bench_size_sweep(device)
    link_rows = bench_link_model(lr_rows)
    integrity = bench_integrity_audit(device)
    torture = bench_torture(device)

    payload = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda_extension": ext is not None,
        "timestamp_unix": int(time.time()),
        "lr_sweep": lr_rows,
        "size_sweep": size_rows,
        "link_model": link_rows,
        "integrity": integrity,
        "torture": torture,
    }
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "local_bench_rtx4050.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_markdown(out_dir / "local_bench_rtx4050.md", payload)
    print(json.dumps({"lr_sweep": lr_rows, "size_sweep": size_rows, "torture": torture}, indent=2))


if __name__ == "__main__":
    main()
