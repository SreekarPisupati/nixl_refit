# P2 Specification: NIXL Allocation-Level Registration & XOR-Delta RL Weight-Refit Engine

## Goal
Expose, quantify, and eliminate the three primary bottlenecks of iterative RL post-training (GRPO) weight refit from Megatron-Core to inference workers:

1. **Per-Tensor Registration & Lookup Overhead (`dynamo#9178`)**: Compare registering 1,024+ individual weight tensors (`registerMem` / `nixlMemSection::populate()`) against contiguous arena/slab registration, split-path `prepXferDlist` + `makeXferReq` vs. repeated `createXferReq`, and descriptor coalescing (`skipDescMerge = false` vs. `true`) with `nixlXferTelemetry` (`postDuration`, `xferDuration`, `totalBytes`).
2. **Redundant Bit Transfers Across Policy Steps (`NeMo-RL #2444`)**: Implement a **CUDA BF16 XOR-Delta Engine** (`csrc/xor_delta.cu`) that computes `delta = w_new ^ w_prev`, splits BF16 (`uint16_t`) into high-byte (sign + 7-bit exponent + MSB mantissa) and low-byte (mantissa) planes, compacts non-zero bytes via warp-ballot (`__ballot_sync` + `__popc`) bitmasks, and reconstructs `w_new` in-place on the receiver (`w_prev ^ delta == w_new`, strict `torch.equal == True`). Benchmarked across realistic GRPO learning rates (`1e-6` to `1e-4`).
3. **Async Handle-Repost Hazards (`nixl#1433`) & Topology Comparison**: Reproduce stale `nixlXferReqH` descriptor reuse corruption under a 10,000-iteration continuous repost torture test with per-chunk checksum validation, enforce state-machine gating (`IDLE -> POSTED -> COMPLETED -> REPOSTABLE`), and compare M2N reshard against gather-and-broadcast (`nccl_reshard`).

## Frontier References
- `ai-dynamo/nixl` (`src/core/nixl_agent.cpp`, `src/infra/nixl_memory_section.cpp`, `src/bindings/python/nixl_bindings.cpp`)
- `kvcache-ai/Mooncake` Transfer Engine
- `fabric-lib` (MLSys 2026) one-sided RDMA weight transfer

## Hardware & Cross-Platform Boundary (`gpu-tier-gate`)
- **`local-4050` (Windows, RTX 4050 6 GB, SM 8.9 Ada):** Native CUDA BF16 XOR-delta engine (`nvcc` + PyTorch C++ extension), `ncu` kernel profiling, GRPO LR (`1e-6`–`1e-4`) weight-step simulator + net effective refit GB/s model, and 10,000-iteration handle-repost + checksum torture suite. Zero Linux-only imports (`nixl`, `nccl`) on Windows.
- **`aikosh-5g` / `aikosh-20g` (Linux):** Meson build of `ai-dynamo/nixl` + `linux_nixl/` C++20 harnesses (`slab_bench`, `repost_torture`), two-agent single-host loopback over the NIXL UCX backend, and multi-GB slab + XOR-delta benchmarks. Requires `pkg-config` + NIXL installed; the earlier `aikosh-5g` attempt stopped at Meson because `pkg-config` was absent. The C++ harnesses were instead compiled directly with g++ against the `nixl-cu12` 1.6.0 wheel + NIXL v1.6.0 headers and run locally in WSL2 (single-node loopback, 64 MiB arena; `results/local_wsl/SUMMARY.md`); multi-node M2N and the Meson path remain pending.
- **`spot-h100-b200` (4× H100/IB, 3h):** Real multi-GPU RDMA/NVLink M2N reshard vs. gather-and-broadcast with `nsys` + `nixlXferTelemetry`.
