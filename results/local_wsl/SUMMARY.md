# P2 NIXL C++ Harness Results - WSL2 Ubuntu 24.04 (Local, Single-Node Loopback)

Raw runs and metadata: `results/local_wsl/` (`env.txt`, `slab_bench_*_run*.json`, `repost_torture_gated_run*.json`).

## Environment

- WSL2 Ubuntu 24.04.2 LTS, kernel 6.6.87.2-microsoft-standard-WSL2
- NVIDIA GeForce RTX 4050 Laptop GPU, driver 621.47 (host memory / DRAM arena used by NIXL)
- g++ 13.3.0, Python 3.12.3
- `nixl-cu12` 1.6.0 wheel shared libraries + NIXL v1.6.0 C++ headers (`cf2461e`)
- UCX backend bundled in the wheel; two NIXL agents inside one process on the same host (**single-node loopback**, not RDMA/InfiniBand, not multi-node M2N)
- Telemetry enabled (`NIXL_TELEMETRY_ENABLE=1 NIXL_TELEMETRY_EXPORTER=NOP`) so `getXferTelemetry` returns per-request timings

## Slab registration, split-path, and descriptor coalescing

Config per run: 1,024 tensors x 64 KiB = 64 MiB DRAM arena, 200 transfer iterations, 5 runs per mode.
Values are mean +/- sample standard deviation across runs [min-max].

| Metric | Default (`skipDescMerge=false`) | `--skip-desc-merge` |
|---|---|---|
| Per-tensor registration (1,024 descs) | 8,529.9 +/- 3,650.5 us [5,212.2-14,408.2] | 6,856.1 +/- 3,742.9 us [3,910.6-13,145.8] |
| Slab registration (1 desc) | 64.8 +/- 23.7 us [47.4-99.4] | 55.5 +/- 18.6 us [44.4-88.4] |
| Registration speedup | 135.9 +/- 44.4x [74.5-186.8] | 136.4 +/- 86.7x [46.9-275.2] |
| `prepXferDlist` | 92.0 +/- 38.7 us [66.7-156.3] | 128.9 +/- 43.1 us [68.6-177.2] |
| Avg `makeXferReq` (prepped dlists) | 17.95 +/- 2.14 us [16.12-21.25] | 14.26 +/- 1.49 us [13.11-16.84] |
| Avg `createXferReq` | 8.44 +/- 1.33 us [6.52-10.13] | 9.34 +/- 1.81 us [6.78-11.08] |
| `createXferReq / makeXferReq` ratio | 0.47 +/- 0.07x [0.39-0.56] | 0.66 +/- 0.16x [0.48-0.85] |
| Avg `postDuration` | 99.7 +/- 10.8 us [87.7-111.4] | 101.2 +/- 20.8 us [73.8-128.9] |
| Avg `xferDuration` | 10,717.7 +/- 1,093.8 us [9,714.8-12,365.1] | 9,411.7 +/- 378.8 us [9,154.4-10,073.1] |
| Telemetry bytes (200 x 64 MiB) | 13,421,772,800 (all runs) | 13,421,772,800 (all runs) |

Derived from mean telemetry `xferDuration`: 64 MiB / duration is **6.26 GB/s** (default) and
**7.13 GB/s** (`--skip-desc-merge`). This is a host-DRAM loopback number, not an IB/RDMA link.

### What I take from this

- **Slab registration wins clearly** over 1,024 per-tensor registrations: roughly 46x-275x lower
  registration time across runs (mean ~136x in both modes). The run-to-run spread is large, so I
  would quote the range, not a single speedup point.
- **The split path did not pay off in NIXL 1.6.0 here:** `prepXferDlist` costs 92-129 us once,
  and each `makeXferReq` still costs ~14-18 us, about 1.5x-2.1x slower than `createXferReq`
  (~8-9 us) on this loopback setup. I'm reporting that as a negative result rather than assuming
  the prepped descriptor handle is faster.
- **`skipDescMerge` is not a clear win or loss** in these 5 runs: transfer duration moved from
  ~10.7 ms to ~9.4 ms, but run-to-run noise in registration far exceeds that difference. Rule
  merge needs a lower-variance or multi-node test.

## Handle-repost torture

3 runs x 10,000 iterations, state-gated, real NIXL UCX loopback:

- `corruptions = 0` in all 3 runs (per-chunk FNV-1a checksum after completion).
- The harness only validates checksums in the state-gated path; ungated mode is not reported.

## Still not measured

- Multi-node / InfiniBand M2N reshard (`linux_nixl/m2n_reshard_bench.py`, Spot 4x H100) remains
  unrun; this laptop has no multi-GPU/RDMA fabric.
- The Meson/pkg-config build path (`linux_nixl/meson.build`, `run_remote_tier.sh`) is still
  untested; local runs compiled directly with g++ against the wheel libraries and headers.
- No AIKosh rerun of these harnesses yet.
