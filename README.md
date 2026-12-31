# Universal 8 KB Codebooks for On-the-Fly Edge LLM Weight Synthesis

Official artifact repository for our preprint:
> **Universal 8 KB Codebooks for On-the-Fly Edge LLM Weight Synthesis**
> Official artifact repository for the research paper:

Universal 8 KB Codebooks for On-the-Fly Edge LLM Weight Synthesis
By Mubarek Mohammed (2026)

📄 Permanent paper link: https://arxiv.org/abs/2612.48589

The paper and supporting open hardware–ML co-design artifacts are available in this repository.

---

## Intuitively: What Problem Does This Solve?

Running a Large Language Model one token at a time is **memory-bandwidth bound**, not compute bound. On a 3B-parameter FP16 model, the hardware must stream **5.55 GB** of weights from DRAM for every generated word.

Our **`P0` architecture** replaces heavy off-chip weight streaming with **one shared 8 KB INT8 lookup dictionary** (`2,048 × 4` entries) kept permanently inside fast on-chip memory (FPGA BRAM, GPU Threadgroup SRAM, or CPU L1d cache):
1. **Block-64 Walsh-Hadamard "Shaker" (`FWHT64`):** Equalizes outlier weight channels into an isotropic 4D bell curve using only additions/subtractions and a right-shift (zero multipliers).
2. **Universal 8 KB Dictionary + 1-bit Sign Folding:** Stores only 12-bit pointers in off-chip DRAM (`3.006 bits/weight`, **`5.32×` compression**), cutting `Qwen2.5-3B` Transformer blocks from **5,549 MB down to 994.2 MiB** — small enough to fit inside a single 1 GiB edge-FPGA LPDDR4 bank (`DE25-Nano`).
3. **Activation-Aware Vector-GPTQ:** Propagates quantization errors via rotated Hessians and refits per-row FP16 scales in closed form.

---

## Headline Empirical Results

| Platform / Experiment | Key Measured Result |
|---|---|
| **`Qwen2.5-3B-Instruct` (`P0`, 8 KB INT8 CB)** | **`5.32×` compression (`994.2 MiB`)**, WikiText-2 PPL `9.11` (`+0.99`), ARC-Easy `72.5%` (`-1.0%`) |
| **Intel MAX 10 DE10-Lite Silicon (`10M50DAF484C7G`)** | **`2,481` LEs (`5%`)**, `76` M9Ks, `8` DSPs, `clk_50` $F_{\max} = 57.41\text{ MHz}$, **0-LSB bit-exact** over 30 MHz SPI (`3.34 MB/s`, `45,248` cycles / `905 µs` per `64×2048` Qwen2.5-3B tile, 0 errors across `2.62M` weights) |
| **Apple M4 Mac Mini (`16 GB`, Native Metal GPU)** | **0-LSB GPU parity**; **`72.47 tok/s`** resident 3B decode (**`4.33×` vs. FP16**, `994.2 MiB`); beats FP16 (`4.65×`) & INT4 (`1.29×`) on 32B layers; **`32B` fits in `10.91 GiB` (`6.74 tok/s`)** |
| **Domain SFT (`Qwen2.5-Coder-3B`, Verilator + Cocotb 2.0)** | `P0 zero-shot` preserves RTL pass (`4–5/15` vs. `4/15` FP16); **`P0 + rsLoRA` reaches `6/15` (`+50%`)** while *improving* WikiText-2 PPL (`8.46 -> 8.41`) |

---

## Repository Structure

```text
├── paper/                         # Preprint LaTeX source & compiled PDF
├── rtl/                           # Synthesizable SystemVerilog (E4 LUT-GEMM, FWHT64, FT232H SPI, FT245 PHY, TBs)
│   └── sim_vectors/               # Pre-populated Qwen2.5-3B 64x64 golden_*.hex for instant Verilator sim
├── constraints/                   # DE10-Lite .qsf/.sdc constraints, Quartus evidence JSON, SYNTHESIS.md
├── host/                          # Python bit-exact emulator, 30 MHz SPI & 60 MHz FT245 drivers, 12-bit packer
├── golden_vectors/                # Real Qwen2.5-3B Layer-0 q_proj tiles (tile_64x64, tile_64x2048)
├── benchmarks/apple_m4_metal/     # Native Apple Silicon Metal shader benchmark & results
├── experiments/p0_dialect_sft/    # P0 Vector-GPTQ + Option A (CB/Scale) & Option B (rsLoRA) training + tests
└── notebooks/                     # Colab notebooks (0.5B/1.5B/3B VQ, entropy & Bonsai ablations)
```

---

## Quickstart Guide

### 1. Run Bit-Exact Emulation Immediately (CPU Only, Zero Hardware Required)

```bash
pip install numpy
python3 host/de10_e4_driver.py --backend emu --vectors-dir golden_vectors/tile_64x2048
```
Expected output: `[EMU] Tile 64x2048 from real vectors ... -> BIT-EXACT PASS!` (`45,248 cycles @ 50 MHz`).

### 2. Simulate RTL with Verilator (`-Wall`) & Build for DE10-Lite

See [`constraints/SYNTHESIS.md`](constraints/SYNTHESIS.md) for Verilator commands, Quartus Prime Lite build steps, JP1 pin wiring, and live 30 MHz FT232H SPI verification.

### 3. Reproduce Apple Silicon Metal GPU Benchmark (Apple M4 / M-series, macOS)

```bash
python3 benchmarks/apple_m4_metal/bench_m4_e4_metal.py --out-dir benchmarks/apple_m4_metal
```

### 4. Run Domain Adaptation Experiments (`P0` + Codebook Tuning / LoRA SFT)

```bash
# Run unit tests (pure-NumPy helpers on CPU, full autograd/STE/Vector-GPTQ tests if PyTorch is installed)
python3 -m unittest experiments/p0_dialect_sft/test_p0_sft.py -v

# Run standalone GPU SFT on any ChatML JSONL train/val dataset + optional WikiText-2 PPL
PYTHONPATH=experiments/p0_dialect_sft python3 experiments/p0_dialect_sft/train_p0_sft.py \
  --model Qwen/Qwen2.5-Coder-3B-Instruct \
  --mode p0_lora \
  --train-file /path/to/train.jsonl \
  --val-file /path/to/val.jsonl \
  --out-dir /path/to/out
```

---

## Citation

```bibtex
@misc{mohammed2026universal8kb,
  author        = {Mohammed, Mubarek},
  title         = {Universal 8 KB Codebooks for On-the-Fly Edge LLM Weight Synthesis},
  year          = {2026},
  eprint        = {2612.48589},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.48589},
  note          = {arXiv preprint and open hardware--ML co-design artifacts}
}
```
