# P2 - NIXL Allocation-Level Registration & XOR-Delta RL Weight-Refit Engine

Weight refit from a Megatron-Core trainer to inference workers is one of the slowest parts of
iterative GRPO. I broke the cost into three pieces and built a local, testable harness for each:

1. **Per-tensor registration / lookup overhead** (`dynamo#9178`): registering 1,024+ individual
   weight tensors versus one contiguous slab, split `prepXferDlist` + `makeXferReq` versus
   `createXferReq`, and descriptor coalescing (`skipDescMerge`).
2. **Redundant bit transfers** (`NeMo-RL #2444`): BF16 XOR-delta codec. Split `w_new ^ w_prev`
   into high/low byte planes, pack non-zero bytes with warp ballots (`csrc/xor_delta.cu`), and
   reconstruct in place on the receiver (bitwise exact).
3. **Async handle-repost hazards** (`nixl#1433`): an `IDLE -> POSTED -> COMPLETED` state
   machine and per-chunk checksum torture suite that reproduces stale-handle corruption when
   ungated, and gates it to zero when enforced.

## What is measured vs. what is not

- **Measured locally (RTX 4050 Laptop, 6 GB, SM 8.9, CUDA 12.9):** the XOR-delta CUDA extension,
  LR/size sweeps, 35-case adversarial integrity audit, and the 10,000-iteration Python
  handle-repost torture suite. Results: `results/local_bench_rtx4050.md` + `.json`.
- **Derived from measured timings:** effective refit GB/s and break-even link bandwidth.
- **Measured locally in WSL2 (Ubuntu 24.04, single-node loopback):** the NIXL C++ harnesses
  (`slab_bench.cpp`, `repost_torture.cpp`) compiled with g++ 13.3 against the `nixl-cu12`
  1.6.0 wheel libraries and NIXL v1.6.0 headers, and ran with the wheel's UCX backend (two
  agents in one process on one host). Results: `results/local_wsl/SUMMARY.md`.
- **Not measured yet:** multi-node / InfiniBand M2N reshard (`linux_nixl/m2n_reshard_bench.py`,
  Spot 4x H100) and the Meson/pkg-config build path (`linux_nixl/meson.build`,
  `run_remote_tier.sh`). The previous `aikosh-5g` attempt passed the 20 tests and then stopped
  at `meson` because `pkg-config` was missing (`results/aikosh_5g/p2_nixl.log`). I am not
  reporting numbers for the multi-node/M2N part.

## Local measured results

### XOR-delta codec (128 MB BF16 slab, 64M elements)

Wire bytes = mask headers (2 x 4 B per 32 elements) + packed non-zero bytes, excluding transport
framing. Encode/decode are wall-clock means on the RTX 4050; the kernel is memory-bandwidth
bound (two reads of both tensors for encode, scan + scatter for decode).

| LR | Wire MB | Reduction | Ratio | Encode ms | Decode ms | Net GB/s @50GB/s | Break-even link GB/s | Decode-only break-even GB/s | Bitwise exact |
|---|---|---|---|---|---|---|---|---|---|
| 1e-6 | 17.58 | 86.9% | 7.63x | 4.14 | 4.88 | 14.31 | 12.9 | 23.9 | True |
| 1e-5 | 24.67 | 81.6% | 5.44x | 5.19 | 5.82 | 11.67 | 9.9 | 18.8 | True |
| 1e-4 | 63.18 | 52.9% | 2.12x | 5.08 | 6.42 | 10.51 | 6.2 | 11.1 | True |

**The honest read:** on this GPU the codec is compute-bound, not link-bound. At 50 GB/s raw
transfer of 128 MB takes 2.68 ms, while encode + decode costs 9-11.5 ms, so net effective
bandwidth is only ~10-14 GB/s (0.21-0.29x). XOR-delta wins only when the link is slower than
the break-even rate (6.2-12.9 GB/s at these LRs) or when encode is hidden behind the training
step and the link is below the decode-only break-even (11.1-23.9 GB/s). That break-even model is
the useful output here; it tells you when to turn the codec on instead of assuming it always wins.

Codec sizes scale linearly (table in `results/local_bench_rtx4050.md`), and 35 adversarial
round-trips across 7 sizes and 5 sparsity patterns (identical, 1%, 10%, 50%, all-bit-flip) are
bitwise exact.

### Handle-repost torture (10,000 iterations, per-chunk checksum validation)

| Mode | Iterations | Corruptions | Stale reposts gated |
|---|---|---|---|
| Ungated (reproduces `nixl#1433`) | 10,000 | 9,996 | 0 |
| State-gated (`IDLE -> POSTED -> COMPLETED`) | 10,000 | 0 | 7,997 |

This is a Python model of the handle lifecycle + checksums, not a NIXL runtime test.

### Local NIXL harness results (WSL2 Ubuntu 24.04, single-node loopback)

1,024 tensors x 64 KiB (64 MiB DRAM arena), 200 iterations, 5 runs per mode. `nixl-cu12` 1.6.0
wheel libs + NIXL v1.6.0 headers + bundled UCX backend, two agents in one process on one host.

| Metric (mean +/- sd over 5 runs) | Default | `--skip-desc-merge` |
|---|---|---|
| Per-tensor registration (1,024 descs) | 8,529.9 +/- 3,650.5 us | 6,856.1 +/- 3,742.9 us |
| Slab registration (1 desc) | 64.8 +/- 23.7 us | 55.5 +/- 18.6 us |
| Registration speedup | 135.9 +/- 44.4x | 136.4 +/- 86.7x |
| `prepXferDlist` | 92.0 +/- 38.7 us | 128.9 +/- 43.1 us |
| Avg `makeXferReq` vs `createXferReq` | 17.95 vs 8.44 us (0.47x) | 14.26 vs 9.34 us (0.66x) |
| Avg `postDuration` | 99.7 +/- 10.8 us | 101.2 +/- 20.8 us |
| Avg `xferDuration` | 10.72 +/- 1.09 ms | 9.41 +/- 0.38 ms |
| Telemetry bytes | 13,421,772,800 | 13,421,772,800 |

- **Slab registration wins:** ~46x-275x lower registration time (mean ~136x); run-to-run spread
  is large, so I quote the range rather than one point.
- **Split path did not pay off in NIXL 1.6.0 here:** `prepXferDlist` costs 92-129 us once, and
  `makeXferReq` is ~1.5x-2.1x slower than `createXferReq` on this loopback setup. Negative
  result, reported as measured.
- **Descriptor merge:** `--skip-desc-merge` moved transfer duration from ~10.7 ms to ~9.4 ms,
  but run-to-run noise is larger than the delta; not a clear win.
- **Handle-repost torture:** 3 runs x 10,000 state-gated iterations against real NIXL UCX
  loopback -> `0 corruptions` in all runs. Checksums are only validated in the gated path.

Still unmeasured: multi-node / IB M2N reshard (`m2n_reshard_bench.py`) and the Meson/pkg-config
build path. Details: `results/local_wsl/SUMMARY.md`.

## Layout

- `csrc/xor_delta.cu`, `csrc/bindings.cpp` - CUDA BF16 XOR-delta kernels and PyTorch extension.
- `src/p2_refit/` - `xor_delta.py` (loader + CPU fallback), `grpo_sim.py` (GRPO step model,
  effective refit bandwidth, break-even link helpers), `repost_torture.py` (state machine and
  checksum torture).
- `scripts/bench_local.py` - regenerates the local JSON/Markdown results.
- `linux_nixl/` - C++20/Meson NIXL harnesses for Linux/Spot tiers; `run_local_wsl_nixl.sh` builds and runs the C++ harnesses against the `nixl-cu12` wheel + NIXL v1.6.0 headers without Meson/pkg-config.
- `tests/` - 28 pytest tests.

## Reproduce

```powershell
.venv\Scripts\python.exe -m pytest -q                              # 28 tests
$env:PYTHONPATH="src"; .venv\Scripts\python.exe scripts\bench_local.py
```

On Linux with NIXL + pkg-config + Meson installed:

```bash
bash linux_nixl/run_remote_tier.sh
```

On WSL2 / Linux with the `nixl-cu12` 1.6.0 wheel and NIXL v1.6.0 headers (no Meson needed):

```bash
python3 -m pip install --user --no-deps nixl nixl-cu12
git clone --depth 1 --branch v1.6.0 https://github.com/ai-dynamo/nixl.git "$HOME/nixl-src"
bash linux_nixl/run_local_wsl_nixl.sh
```

## References

- `ai-dynamo/nixl` (`src/core/nixl_agent.cpp`, `src/infra/nixl_memory_section.cpp`)
- `kvcache-ai/Mooncake` Transfer Engine
- `fabric-lib` (MLSys 2026) one-sided RDMA weight transfer
