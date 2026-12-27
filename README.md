# P2: NIXL Allocation-Level Registration & XOR-Delta RL Weight-Refit Engine

Benchmarking and eliminating the three primary bottlenecks in iterative RL post-training (GRPO) weight refit from Megatron-Core to inference workers:

1. **Per-Tensor Registration & Lookup Overhead (`dynamo#9178`)**: Slab registration (`registerMem`) vs. 1,024+ per-tensor registrations, split-path `prepXferDlist` + `makeXferReq` vs. `createXferReq`, and descriptor coalescing (`skipDescMerge` on/off) with `nixlXferTelemetry` (`postDuration`, `xferDuration`, `totalBytes`).
2. **Redundant Bit Transfers (`NeMo-RL #2444`)**: **CUDA BF16 Byte-Split + Warp-Ballot Bitmask Compaction** (`csrc/xor_delta.cu`) achieving bitwise-exact (`torch.equal == True`) in-place reconstruction across GRPO learning rates (`1e-6` to `1e-4`).
3. **Async Handle-Repost Hazards (`nixl#1433`) & M2N Reshard**: 10,000-iteration handle-repost & per-chunk checksum torture suite comparing ungated reuse against `IDLE -> POSTED -> COMPLETED` state gating, plus 4× H100/IB `nsys` M2N vs. gather-and-broadcast.

## Repository Layout
- `csrc/` — CUDA BF16 XOR-delta kernels (`xor_delta.cu`) and PyTorch C++ extension (`bindings.cpp`).
- `src/p2_refit/` — Python API (`xor_delta.py`), GRPO step simulator & effective GB/s model (`grpo_sim.py`), and 10k handle-repost torture suite (`repost_torture.py`).
- `linux_nixl/` — C++20/Meson NIXL harnesses (`slab_bench.cpp`, `repost_torture.cpp`), 4× H100 M2N benchmark (`m2n_reshard_bench.py`), and remote tier runner (`run_remote_tier.sh`).
- `tests/` — TDD test suite (`test_xor_delta.py`, `test_grpo_refit_sim.py`, `test_repost_torture.py`).
- `scripts/bench_local.py` — Local RTX 4050 (`local-4050`) sweep & torture benchmark.

## Quickstart (Local `local-4050` Tier)
```powershell
pytest -v
python scripts/bench_local.py
python c:\dev\.agents\skills\gpu-tier-gate\scripts\verify_tier.py --tier auto
```

## Local Measured Results (`local-4050`: RTX 4050 6 GB, SM 8.9)
128 MB BF16 slab (`67,108,864` elements, `134.22 MB` raw), `torch.equal == True` on all runs:

| LR | Wire MB | Payload Reduction | Ratio | Encode ms | Decode ms |
|---|---|---|---|---|---|
| `1e-6` | `17.58 MB` | `86.9%` | `7.63x` | `3.62 ms` | `4.21 ms` |
| `1e-5` | `24.67 MB` | `81.6%` | `5.44x` | `4.19 ms` | `5.29 ms` |
| `1e-4` | `63.18 MB` | `52.9%` | `2.12x` | `4.39 ms` | `5.41 ms` |

10,000-iteration handle-repost & per-chunk checksum torture suite:
- Ungated (`nixl#1433` reproduction): `9,996` corruptions / `10,000` iterations.
- State-gated (`IDLE -> POSTED -> COMPLETED`): `0` corruptions / `10,000` iterations (`7,997` stale reposts gated).

## Remote Linux / Spot Tiers (`aikosh-5g`, `aikosh-20g`, `spot-h100-b200`)
```bash
bash linux_nixl/run_remote_tier.sh
```

## Frontier References
- `ai-dynamo/nixl` (`src/core/nixl_agent.cpp`, `src/infra/nixl_memory_section.cpp`, `src/bindings/python/nixl_bindings.cpp`)
- `kvcache-ai/Mooncake` Transfer Engine
- `fabric-lib` (MLSys 2026) one-sided RDMA weight transfer
