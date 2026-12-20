# Apple Mac Mini M4 (16 GB) Empirical Benchmark (`P0` Universal 8 KB LUT-GEMV)

- **Device:** `Apple M4` (`4P + 6E` cores, `17 GB` Unified Memory)
- **Caches:** P-core L1d = `128 KB`, E-core L1d = `64 KB`, L2 = `16.0 MB` (`8 KB` codebook fits 8–16× inside L1d / Metal threadgroup SRAM)
- **Runtime:** PyTorch `2.15.0` Metal/MPS (`torch.mps.compile_shader`)

## 1. Cross-Platform Bit-Exact Parity (`0-LSB` vs. FPGA Golden Vectors)
| Tile | Shape | Max LSB Diff | Verdict |
|---|---|---:|---|
| `tile_64x64` | `64×64` | `0` | **`BIT-EXACT PASS`** |
| `tile_64x2048` | `64×2048` | `0` | **`BIT-EXACT PASS`** |

## 2. Cache-Flushed `B=1` Decode Microbenchmark (`>= 160 MB` Buffer Pool)
| Projection (`R×C`) | `FP16` (`µs`, `GB/s`) | `INT4 g=64` (`µs`, `GB/s`) | `P0 TG` (`µs`, `GB/s`) | `P0 L1` (`µs`, `GB/s`) | Speedup (`P0/FP16`) | Speedup (`P0/INT4`) |
|---|---:|---:|---:|---:|---:|---:|
| `3B_q_proj` (`2048×2048`) | `107.61` (`77.96`) | `37.35` (`59.67`) | `43.62` (`36.15`) | `49.34` (`31.96`) | **`2.47×`** | **`0.86×`** |
| `3B_gate_proj` (`11008×2048`) | `510.99` (`88.24`) | `131.11` (`91.35`) | `194.11` (`43.67`) | `153.78` (`55.12`) | **`3.32×`** | **`0.85×`** |
| `3B_down_proj` (`2048×11008`) | `482.55` (`93.44`) | `140.84` (`85.04`) | `147.77` (`57.24`) | `171.3` (`49.38`) | **`3.27×`** | **`0.95×`** |
| `32B_q_proj` (`5120×5120`) | `550.34` (`95.27`) | `159.08` (`87.54`) | `169.09` (`58.2`) | `154.71` (`63.61`) | **`3.56×`** | **`1.03×`** |
| `32B_gate_proj` (`27648×5120`) | `2679.11` (`105.68`) | `729.39` (`103.1`) | `675.24` (`78.7`) | `725.02` (`73.29`) | **`3.97×`** | **`1.08×`** |
| `32B_down_proj` (`5120×27648`) | `2690.54` (`105.23`) | `748.91` (`100.42`) | `579.05` (`91.69`) | `720.31` (`73.71`) | **`4.65×`** | **`1.29×`** |

- **Block-64 FWHT Metal Kernel Overhead:** `C=2048`: `3.58 µs`, `C=11008`: `3.54 µs`, `C=5120`: `3.29 µs`, `C=27648`: `4.52 µs`

## 3. Full 36-Layer `Qwen2.5-3B` End-to-End `B=1` Decode (`994 MiB` Resident Blocks)
| Kernel / Mode | Footprint (`MiB`) | Latency (`ms/tok`) | Throughput (`tok/s`) | Effective Mem BW (`GB/s`) |
|---|---:|---:|---:|---:|
| `FP16` (`12L×3` RAM-safe ref) | `5292.0` | `59.82` | `16.72` | `92.76` |
| **`P0` (`8 KB` Threadgroup SRAM + `FWHT64`)** | **`994.23`** (MPS `1014.54`) | **`13.8`** | **`72.47`** | **`75.55`** |
| **`P0` (`8 KB` Hardware L1 Cache + `FWHT64`)** | **`994.23`** (MPS `1014.54`) | **`15.31`** | **`65.32`** | **`68.1`** |

- **End-to-End `Qwen2.5-3B` `P0` Speedup vs. `FP16`:** **`4.33×`** (including all `FWHT64` input/output rotations).

## 4. `Qwen2.5-32B` (`64` Layers) `16 GB` Unified Memory Feasibility
- **Transformer Blocks:** `P0` = **`10.91 GiB`** (`11.71 GB`) vs. `FP16` = `58.12 GiB` (impossible in `16 GB`).
- **Derived `32B` `B=1` Decode (from Exp 2 cache-flushed layers + `FWHT64`):** **`6.74 tok/s`** (`148.38 ms/tok`) vs. `1.67 tok/s` hypothetical un-swapped `FP16` ceiling (**`4.04×`** faster).
