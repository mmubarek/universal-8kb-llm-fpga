// =============================================================================
// de10_lite_e4_top.sv
// Top-level DE10-Lite wrapper for Universal INT8 E4 (P0) LUT-GEMM Emulation.
// Connects directly to existing 30 MHz Adafruit FT232H SPI wiring on JP1:
//   GPIO[0] (PIN_V10) = SPI_SCK  (D0)
//   GPIO[1] (PIN_W10) = SPI_MOSI (D1)
//   GPIO[2] (PIN_V9)  = SPI_MISO (D2, FAST_OUTPUT_REGISTER ON, 8MA)
//   GPIO[3] (PIN_W9)  = SPI_CS_N (D3, weak pull-up + 5-cycle 50 MHz glitch filter)
// =============================================================================
`timescale 1ns/1ps

module de10_lite_e4_top (
    input  logic       MAX10_CLK1_50,
    input  logic [1:0] KEY,        // KEY[0] = active-low reset, KEY[1] unused
    output logic [9:0] LEDR,

    // Phase 1: 30 MHz FT232H MPSSE SPI on JP1 Pins 1..4
    input  logic       SPI_SCK,
    input  logic       SPI_MOSI,
    output logic       SPI_MISO,
    input  logic       SPI_CS_N
);
    // 2-FF Active-Low Reset Synchronizer on KEY[0]
    logic rst_sync_0, rst_n_sync;
    always_ff @(posedge MAX10_CLK1_50 or negedge KEY[0]) begin
        if (!KEY[0]) begin
            rst_sync_0 <= 1'b0;
            rst_n_sync <= 1'b0;
        end else begin
            rst_sync_0 <= 1'b1;
            rst_n_sync <= rst_sync_0;
        end
    end

    // Shared Bridge <-> E4 Core Wires
    logic         core_strobe;
    logic [3:0]   core_ir;
    logic [255:0] core_wdata;
    logic [255:0] core_rdata_unused;
    logic         host_busy;
    logic [31:0]  status_reg;
    logic [31:0]  cycles_reg;
    logic [255:0] mem_rd256_reg;
    logic         spi_cs_n_clean;

    ft232h_spi_bridge #(
        .CHIP_ID           (32'hDE10_E401),
        .READ_IR_MASK      (16'b0000_1000_0001_0101), // IR 0,2,4,11
        .STROBE_RD_IR_MASK (16'b0000_1000_0000_0000), // IR 11 (0xB)
        .LEN256_IR_MASK    (16'b0000_1010_0000_0000), // IR 9,11
        .LEN64_IR_MASK     (16'b0000_0000_0000_0000),
        .IR_STATUS_CODE    (4'h2),
        .IR_CYCLES_CODE    (4'h4),
        .IR_MEM_RD256_CODE (4'hB)
    ) u_spi (
        .clk_50           (MAX10_CLK1_50),
        .rst_n            (rst_n_sync),
        .spi_sck          (SPI_SCK),
        .spi_mosi         (SPI_MOSI),
        .spi_miso         (SPI_MISO),
        .spi_cs_n         (SPI_CS_N),
        .status_reg       (status_reg),
        .cycles_reg       (cycles_reg),
        .mem_rd256_reg    (mem_rd256_reg),
        .core_strobe      (core_strobe),
        .core_ir          (core_ir),
        .core_wdata       (core_wdata),
        .spi_cs_n_clean_o (spi_cs_n_clean)
    );

    e4_lut_gemm_core #(
        .CHIP_ID       (32'hDE10_E401),
        .IDX_WORDS_256 (2048),
        .MAX_COLS      (2048),
        .MAX_ROWS      (256)
    ) u_e4_core (
        .clk           (MAX10_CLK1_50),
        .rst_n         (rst_n_sync),
        .core_strobe   (core_strobe),
        .core_ir       (core_ir),
        .core_wdata    (core_wdata),
        .core_rdata    (core_rdata_unused),
        .host_busy     (host_busy),
        .status_reg    (status_reg),
        .cycles_reg    (cycles_reg),
        .mem_rd256_reg (mem_rd256_reg)
    );

    // Status LEDs (also consumes KEY[1] harmlessly as LED test override / zero warn)
    assign LEDR[0]   = host_busy;
    assign LEDR[1]   = ~spi_cs_n_clean;
    assign LEDR[5:2] = core_ir;
    assign LEDR[6]   = status_reg[1]; // gemv_done
    assign LEDR[7]   = status_reg[0]; // gemv_busy
    assign LEDR[8]   = ~KEY[1];
    assign LEDR[9]   = 1'b0;
endmodule
