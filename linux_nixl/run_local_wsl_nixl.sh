#!/usr/bin/env bash
# Build and run the P2 NIXL C++ harnesses locally without Meson or pkg-config.
# Links against the shared libraries bundled in the PyPI nixl-cu12 wheel and
# compiles against NIXL v1.6.0 C++ headers.
#
# Usage: bash linux_nixl/run_local_wsl_nixl.sh [outdir]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
OUT_DIR="${1:-$ROOT_DIR/results/local_wsl}"
SP="${NIXL_PYTHON_SITE:-$(python3 -c 'import site; print(site.getusersitepackages())')}"
LIBDIR="$SP/.nixl_cu12.mesonpy.libs"
PLUGIN_DIR="$LIBDIR/plugins"
NIXL_SRC="${NIXL_SRC:-$HOME/nixl-src}"
INC="$NIXL_SRC/src/api/cpp"
BUILD_DIR="$ROOT_DIR/build/nixl_local"

if [[ ! -f "$LIBDIR/libnixl.so" ]]; then
  echo "nixl-cu12 wheel libs not found at $LIBDIR" >&2
  echo "Install with: python3 -m pip install --user --no-deps nixl nixl-cu12" >&2
  exit 1
fi
if [[ ! -f "$INC/nixl.h" ]]; then
  echo "NIXL v1.6.0 headers not found at $INC; cloning ai-dynamo/nixl v1.6.0..." >&2
  git clone --depth 1 --branch v1.6.0 https://github.com/ai-dynamo/nixl.git "$NIXL_SRC"
fi

mkdir -p "$BUILD_DIR" "$OUT_DIR"

CXXFLAGS=(-std=c++20 -O2 "-I$INC" "-I$INC/backend" "-I$INC/telemetry")
LDFLAGS=(
  "-L$LIBDIR" -lnixl -lnixl_build -lnixl_common -lserdes -lstream -lpthread
  "-Wl,-rpath,$LIBDIR"
  "-Wl,-rpath,$SP/nixl_cu12.libs"
  "-Wl,-rpath,$SP/nixl_cu12.libs/ucx"
  "-Wl,-rpath,$PLUGIN_DIR"
)

for bin in slab_bench repost_torture; do
  g++ "${CXXFLAGS[@]}" "$SCRIPT_DIR/${bin}.cpp" "${LDFLAGS[@]}" -o "$BUILD_DIR/$bin"
done

export NIXL_PLUGIN_DIR="$PLUGIN_DIR"
export NIXL_TELEMETRY_ENABLE=1
export NIXL_TELEMETRY_EXPORTER=NOP

{
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "distro: $(. /etc/os-release; echo "$PRETTY_NAME")"
  echo "kernel: $(uname -r)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo unknown)"
  echo "compiler: $(g++ --version | head -1)"
  echo "python: $(python3 --version)"
  echo "nixl_cu12_version: $(python3 -c "import importlib.metadata as m; print(m.version('nixl-cu12'))" 2>/dev/null || echo unknown)"
  echo "nixl_headers: $(git -C "$NIXL_SRC" log -1 --format='%h %s' 2>/dev/null || echo unknown)"
  echo "wheel_libdir: $LIBDIR"
  echo "plugin_dir: $PLUGIN_DIR"
  echo "transport: UCX backend from nixl-cu12 wheel, two agents in one process (single-node loopback)"
} > "$OUT_DIR/env.txt"

for rep in 1 2 3 4 5; do
  "$BUILD_DIR/slab_bench" --num-tensors 1024 --tensor-bytes 65536 --iters 200 \
    > "$OUT_DIR/slab_bench_default_run${rep}.json" 2> "$OUT_DIR/slab_bench_default_run${rep}.log"
done
for rep in 1 2 3 4 5; do
  "$BUILD_DIR/slab_bench" --num-tensors 1024 --tensor-bytes 65536 --iters 200 --skip-desc-merge \
    > "$OUT_DIR/slab_bench_skip_merge_run${rep}.json" 2> "$OUT_DIR/slab_bench_skip_merge_run${rep}.log"
done
for rep in 1 2 3; do
  "$BUILD_DIR/repost_torture" --iters 10000 \
    > "$OUT_DIR/repost_torture_gated_run${rep}.json" 2> "$OUT_DIR/repost_torture_gated_run${rep}.log"
done

echo "Wrote NIXL harness runs to $OUT_DIR"
