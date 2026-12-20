# DE10-Lite Synthesis, Simulation, & Bring-Up Guide

Target device: **Intel MAX 10 DE10-Lite (`10M50DAF484C7G`)**.

## 1. Cycle-Accurate RTL Simulation (Verilator)

From the repository root:

```bash
# Core tile testbench (uses pre-loaded rtl/sim_vectors/golden_*.hex)
verilator --binary --timing -Wall -Irtl rtl/tb_e4_lut_gemm.sv rtl/hadamard64_butterfly.sv rtl/e4_lut_gemm_core.sv -o Vtb_core
./obj_dir/Vtb_core

# Full 30 MHz SPI pin-level top testbench
verilator --binary --timing -Wall -Irtl rtl/tb_de10_lite_e4_spi_top.sv rtl/de10_lite_e4_top.sv rtl/e4_lut_gemm_core.sv rtl/ft232h_spi_bridge.sv -o Vtb_spi
./obj_dir/Vtb_spi
```

Swap `rtl/sim_vectors/golden_*.hex` with `golden_vectors/tile_64x2048/golden_*.hex` (and update `ROWS=64, COLS=2048` in `rtl/tb_e4_lut_gemm.sv`) to simulate full 45,248-cycle `Qwen2.5-3B` `q_proj` tiles.

## 2. Quartus Prime Lite Build (`25.1` Verified)

Create or compile a Quartus project targeting `10M50DAF484C7G` with top-level entity `de10_lite_e4_top`:

- Add all RTL sources:
  - `rtl/de10_lite_e4_top.sv`
  - `rtl/e4_lut_gemm_core.sv`
  - `rtl/ft232h_spi_bridge.sv`
  - `rtl/hadamard64_butterfly.sv`
- Apply `constraints/de10_lite_e4_spi.qsf` and `constraints/de10_lite_e4_spi.sdc`.
- Run Analysis & Synthesis -> Fitter -> Assembler -> Timing Analyzer (`quartus_sh --flow compile de10_lite_e4_top`).
- Verified reference metrics are recorded in `constraints/fpga_evidence.json` (`2,481` LEs [5%], `76` M9Ks [42%], `8` DSPs [3%], `clk_50` $F_{\max} = 57.41\text{ MHz}$, `spi_sck` $F_{\max} = 90.35\text{ MHz}$).

## 3. JP1 40-Pin GPIO Wiring (Adafruit FT232H <-> DE10-Lite)

| FT232H Pin | SPI Role | DE10-Lite Pin | JP1 Header |
|---|---|---|---|
| `D0` (`SCK`) | `SPI_SCK` (Global Clock) | `PIN_V10` | JP1 Pin 1 |
| `D1` (`MOSI`) | `SPI_MOSI` | `PIN_W10` | JP1 Pin 2 |
| `D2` (`MISO`) | `SPI_MISO` (`8 mA`) | `PIN_V9` | JP1 Pin 3 |
| `D3` (`CS#`) | `SPI_CS_N` | `PIN_W9` | JP1 Pin 4 |
| `GND` | Common Ground | `GND` | JP1 Pin 12 / 30 |

## 4. Program & Verify Bit-Exact Live Silicon

```bash
quartus_pgm -m jtag -o "p;output_files/de10_lite_e4_top.sof"

sudo python3 host/de10_e4_driver.py \
  --backend spi --freq 30000000 \
  --vectors-dir golden_vectors/tile_64x2048
```
