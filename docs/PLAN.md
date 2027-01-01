# P2 Implementation Plan & Pre-Code Contract

## Pre-Code Contract (`gpu-tier-gate`)
- **Target tier:** `local-4050` (Windows, RTX 4050 6 GB, SM 8.9 Ada); Linux/Spot harnesses gated to `aikosh-5g`, `aikosh-20g`, and `spot-h100-b200`.
- **Tensor shapes & dtypes:**
  - `BF16` (`torch.bfloat16`, viewed as `uint16_t` in CUDA) contiguous weight slabs.
  - Local `local-4050` shapes: `1M` to `128M` elements (`2 MB` to `256 MB` per slab), padded/aligned to 32 elements (warp tile) and 8 elements (`uint4` 128-bit load/store).
  - Remote `aikosh-20g` / `spot-h100-b200` shapes: up to `1B` elements (`2 GB` slabs).
- **Batch / Slab bounds:** Max single slab `<= 512 MB` on `local-4050` (`B <= 16` equivalent memory bound).
- **Peak VRAM estimate:**
  - `local-4050`: `< 2048 MB` (2× `256 MB` BF16 slabs + `512 MB` packed payload + checksum buffers, well under `4800 MB` cap).
  - `aikosh-5g`: `< 3200 MB` (`< 4200 MB` cap).
  - `aikosh-20g`: `< 12000 MB` (`< 18000 MB` cap).
- **Exact numerical tolerances:**
  - Bitwise-exact in-place reconstruction: `torch.equal(w_reconstructed, w_target) == True` (`0` ULP error, `atol=0.0, rtol=0.0`).
  - Checksum integrity: exact 32-bit FNV-1a / CRC32 match per chunk.

## Atomic Tasks (TDD Order)
1. **Task 1 (Scaffold & Env):** Create `pyproject.toml`, package layout `src/p2_refit/`, `csrc/`, `linux_nixl/`, `tests/`, and verify CUDA PyTorch + `nvcc` build toolchain.
2. **Task 2 (TDD - CUDA BF16 XOR-Delta Engine):** Write failing `tests/test_xor_delta.py` (round-trip bitwise exactness across edge cases, non-aligned/aligned sizes, GRPO LR `1e-6`..`1e-4` compression ratio, in-place decode), then implement `csrc/xor_delta.cu` + `csrc/bindings.cpp` + `src/p2_refit/xor_delta.py` (with PyTorch/CPU fallback if extension isn't compiled).
3. **Task 3 (TDD - GRPO Refit Simulator & Effective Bandwidth Model):** Write failing `tests/test_grpo_refit_sim.py`, then implement `src/p2_refit/grpo_sim.py` (realistic BF16 AdamW/GRPO weight step generator across `1e-6`..`1e-4`, net effective refit GB/s calculator combining encode + wire + decode).
4. **Task 4 (TDD - Handle-Repost & Checksum Torture Suite):** Write failing `tests/test_repost_torture.py`, then implement `src/p2_refit/repost_torture.py` (10,000-iteration async ring-buffer transfer simulator reproducing stale `nixlXferReqH` corruption when un-gated vs. 0-corruption under `IDLE -> POSTED -> COMPLETED -> REPOSTABLE` state gating + per-chunk checksums).
5. **Task 5 (Linux NIXL Meson Harness & Multi-GPU M2N):** Implement `linux_nixl/meson.build`, `linux_nixl/slab_bench.cpp` (1,024+ `registerMem` vs. slab, `prepXferDlist` + `makeXferReq` vs. `createXferReq`, `skipDescMerge` ablation, `nixlXferTelemetry`), `linux_nixl/repost_torture.cpp`, and `linux_nixl/run_remote_tier.sh` (for `aikosh-5g`, `aikosh-20g`, and `4x H100` `nsys` M2N vs. gather-and-broadcast).
   - **Status:** `slab_bench.cpp` and `repost_torture.cpp` compiled with g++ against the `nixl-cu12` 1.6.0 wheel + NIXL v1.6.0 headers and ran in WSL2 single-node loopback (`results/local_wsl/SUMMARY.md`; 5 runs per mode + 3 x 10k torture runs). Meson/pkg-config build and multi-node M2N (`m2n_reshard_bench.py`) remain unrun.
6. **Task 6 (Benchmarks & Gate):** Run local RTX 4050 benchmarks (`scripts/bench_local.py`), `ncu` kernel check if permitted, and `python c:\dev\.agents\skills\gpu-tier-gate\scripts\verify_tier.py --tier auto` (exit code `0`).
