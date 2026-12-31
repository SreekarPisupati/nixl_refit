GPU: NVIDIA GeForce RTX 4050 Laptop GPU | CUDA extension loaded: True

### CUDA BF16 XOR-Delta Sweep (128 MB Slab, RTX 4050)
| LR | Wire MB | Reduction | Ratio | Encode ms | Decode ms | Net GB/s @50GB/s link | Bitwise Exact |
|---|---|---|---|---|---|---|---|
| 1e-06 | 17.58 MB | 86.9% | 7.63x | 3.43 ms | 4.11 ms | 17.02 GB/s (0.34x) | True |
| 1e-05 | 24.67 MB | 81.6% | 5.44x | 3.99 ms | 5.13 ms | 13.95 GB/s (0.28x) | True |
| 1e-04 | 63.18 MB | 52.9% | 2.12x | 4.23 ms | 5.13 ms | 12.63 GB/s (0.25x) | True |

### 10,000-Iteration Handle-Repost & Checksum Torture Suite
| Mode | Iterations | Corruptions | Stale Reposts Gated |
|---|---|---|---|
| Ungated (Reproduces `nixl#1433`) | 10000 | 9996 | 0 |
| State-Gated (`IDLE->POSTED->COMPLETED`) | 10000 | 0 | 7997 |
