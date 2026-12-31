# P2 Local Benchmarks - RTX 4050 Laptop (6 GB, SM 8.9)

Device: NVIDIA GeForce RTX 4050 Laptop GPU | CUDA extension loaded: True | torch 2.11.0+cu128

## 1. XOR-delta LR sweep (128 MB BF16 slab, 64M elements)

Measured encode/decode on this GPU; net bandwidth and break-even link rates are derived
from those measured timings. Wire bytes = mask headers + packed non-zero bytes (no transport framing).

| LR | Wire MB | Reduction | Ratio | Encode ms | Decode ms | Net GB/s @50GB/s | Break-even link GB/s | Decode-only break-even GB/s | Bitwise exact |
|---|---|---|---|---|---|---|---|---|---|
| 1e-06 | 17.58 | 86.9% | 7.63x | 4.14 | 4.88 | 14.31 | 12.9 | 23.9 | True |
| 1e-05 | 24.67 | 81.6% | 5.44x | 5.19 | 5.82 | 11.67 | 9.9 | 18.8 | True |
| 1e-04 | 63.18 | 52.9% | 2.12x | 5.08 | 6.42 | 10.51 | 6.2 | 11.1 | True |

Break-even link = (original - wire) / (encode + decode). Decode-only = same numerator / decode,
for the case where encode is hidden behind the training step. Above that link rate raw BF16
transfer is faster on this GPU; the codec pays off on slower links or with encode overlap.

## 2. Slab size sweep (LR 1e-5)

| Slab MB | Wire MB | Reduction | Ratio | Encode ms | Decode ms | Net GB/s @50GB/s | Bitwise exact |
|---|---|---|---|---|---|---|---|
| 2 | 0.385 | 81.6% | 5.45x | 0.39 | 0.33 | 2.90 | True |
| 16 | 3.083 | 81.6% | 5.44x | 0.63 | 0.50 | 13.99 | True |
| 64 | 12.336 | 81.6% | 5.44x | 2.32 | 3.37 | 11.29 | True |
| 128 | 24.668 | 81.6% | 5.44x | 4.47 | 5.37 | 13.00 | True |
| 256 | 49.336 | 81.6% | 5.44x | 9.38 | 11.58 | 12.23 | True |

## 3. Link model (128 MB slab, LR 1e-5)

| Link GB/s | Total refit ms | Raw transfer ms | Speedup vs raw | Net effective GB/s |
|---|---|---|---|---|
| 5 | 15.94 | 26.84 | 1.68x | 8.42 |
| 10 | 13.47 | 13.42 | 1.00x | 9.96 |
| 25 | 11.99 | 5.37 | 0.45x | 11.19 |
| 50 | 11.50 | 2.68 | 0.23x | 11.67 |
| 100 | 11.25 | 1.34 | 0.12x | 11.93 |

## 4. 10,000-iteration handle-repost & checksum torture suite

| Mode | Iterations | Corruptions | Stale reposts gated |
|---|---|---|---|
| ungated | 10000 | 9996 | 0 |
| state_gated | 10000 | 0 | 7997 |

## 5. Integrity audit

Adversarial round-trips across 7 sizes x 5 patterns: **35 cases, all exact = True**.

Note: local-4050 has no NIXL runtime, so NIXL slab registration, descriptor coalescing, and
M2N measurements are not in this file. Those live in linux_nixl/ and require the Linux tiers.
