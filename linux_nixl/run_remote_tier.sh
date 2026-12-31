#!/usr/bin/env bash
# Remote Linux/Spot Verification & Benchmark Bundle for P2 (aikosh-5g, aikosh-20g, spot-h100-b200)
set -euo pipefail

export GPU_TIER="${GPU_TIER:-aikosh-5g}"
export MAX_VRAM_MB="${MAX_VRAM_MB:-4200}"

echo "=== [1/4] GPU Tier Gate Check (tier=${GPU_TIER}, max_vram=${MAX_VRAM_MB} MB) ==="
PYTHONPATH=src python3 -m pytest -q

echo "=== [2/4] Build & Test NIXL Linux Harness via Meson ==="
meson setup linux_nixl/build linux_nixl --wipe || meson setup linux_nixl/build linux_nixl
meson compile -C linux_nixl/build

echo "=== [3/4] Slab Registration & Coalescing Ablation ==="
timeout 120s ./linux_nixl/build/slab_bench --num-tensors 1024 --tensor-bytes 65536 --iters 200
timeout 120s ./linux_nixl/build/slab_bench --num-tensors 1024 --tensor-bytes 65536 --iters 200 --skip-desc-merge

echo "=== [4/4] 10k Handle-Repost & Checksum Torture Suite ==="
timeout 120s ./linux_nixl/build/repost_torture --iters 10000
timeout 120s compute-sanitizer --tool memcheck --leak-check full ./linux_nixl/build/repost_torture --iters 200

if [[ "${GPU_TIER}" == "spot-h100-b200" ]]; then
  echo "=== [Spot 4x H100/IB] nsys M2N Reshard vs Gather-and-Broadcast ==="
  timeout 300s nsys profile -o p2_m2n_spot --force-overwrite true --trace=cuda,nvtx,osrt \
    torchrun --nproc_per_node=4 linux_nixl/m2n_reshard_bench.py
fi
