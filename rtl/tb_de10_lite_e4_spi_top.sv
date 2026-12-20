// =============================================================================
// tb_de10_lite_e4_spi_top.sv
// Full 30 MHz SPI Mode 0 Pin-Level Verification of de10_lite_e4_top
// (ft232h_spi_bridge + e4_lut_gemm_core) + standalone hadamard64_butterfly.
// Simulates real FT232H Mode 0 duplex=True transfers at 30 MHz async to 50 MHz.
// =============================================================================
`timescale 1ns/1ps

module tb_de10_lite_e4_spi_top;
    logic       MAX10_CLK1_50;
    logic [1:0] KEY           = 2'b11;
    logic [9:0] LEDR;
    logic       SPI_SCK       = 1'b0;
    logic       SPI_MOSI      = 1'b0;
    wire        SPI_MISO;
    logic       SPI_CS_N      = 1'b1;

    initial MAX10_CLK1_50 = 1'b0;
    always #10 MAX10_CLK1_50 = ~MAX10_CLK1_50; // 50 MHz FPGA clock

    de10_lite_e4_top dut (
        .MAX10_CLK1_50 (MAX10_CLK1_50),
        .KEY           (KEY),
        .LEDR          (LEDR),
        .SPI_SCK       (SPI_SCK),
        .SPI_MOSI      (SPI_MOSI),
        .SPI_MISO      (SPI_MISO),
        .SPI_CS_N      (SPI_CS_N)
    );

    // Standalone Block-64 Walsh-Hadamard Butterfly roundtrip check
    logic               had_start = 1'b0;
    logic               had_pre   = 1'b0;
    logic               had_post  = 1'b0;
    logic [63:0]        had_mask  = 64'hA5A5_5A5A_1234_5678;
    logic signed [15:0] had_in  [0:63];
    logic               had_done;
    logic signed [15:0] had_out [0:63];
    logic signed [15:0] had_orig[0:63];

    hadamard64_butterfly #(
        .IN_WIDTH  (16),
        .OUT_WIDTH (16)
    ) u_fwht64 (
        .clk             (MAX10_CLK1_50),
        .rst_n           (KEY[0]),
        .start           (had_start),
        .apply_pre_sign  (had_pre),
        .apply_post_sign (had_post),
        .sign_mask       (had_mask),
        .x_in            (had_in),
        .done            (had_done),
        .y_out           (had_out)
    );

    // Golden hex vectors (64 x 64 real Qwen2.5-3B Layer 0 self_attn.q_proj)
    logic [255:0] golden_cb  [0:255];
    logic [255:0] golden_act [0:1];
    logic [255:0] golden_idx [0:47];
    logic [255:0] golden_scl [0:3];
    logic [31:0]  golden_out [0:63];

    // 30 MHz SPI Mode 0 byte exchange (matches pyftdi duplex=True)
    // Master updates MOSI before posedge SCK, samples MISO on posedge SCK.
    task automatic spi_xfer_byte(input logic [7:0] tx_b, output logic [7:0] rx_b);
        logic [7:0] r;
        begin
            r = 8'd0;
            for (int b = 7; b >= 0; b--) begin
                SPI_MOSI = tx_b[b];
                #16.666;
                SPI_SCK = 1'b1;
                r[b] = SPI_MISO;
                #16.666;
                SPI_SCK = 1'b0;
            end
            rx_b = r;
        end
    endtask

    task automatic spi_begin();
        begin
            SPI_SCK = 1'b0;
            SPI_CS_N = 1'b0;
            #100;
        end
    endtask

    task automatic spi_end();
        begin
            #100;
            SPI_CS_N = 1'b1;
            SPI_MOSI = 1'b0;
            #250; // Clear 5-cycle 50 MHz CS# debounce + CDC settle
        end
    endtask

    task automatic spi_write_word32(input logic [3:0] ir, input logic [31:0] val);
        logic [7:0] dummy;
        begin
            spi_begin();
            spi_xfer_byte({4'h0, ir}, dummy);
            for (int k = 0; k < 4; k++) begin
                spi_xfer_byte(val[k*8 +: 8], dummy);
            end
            spi_end();
            if (dummy === 8'hxx) $display("x");
        end
    endtask

    task automatic spi_read_word32(input logic [3:0] ir, output logic [31:0] val);
        logic [7:0] dummy, rb;
        logic [31:0] out_v;
        begin
            spi_begin();
            spi_xfer_byte({4'h0, ir}, dummy);
            spi_xfer_byte(8'h00, dummy); // dummy turnaround byte (matches raw[2:])
            out_v = 32'd0;
            for (int k = 0; k < 4; k++) begin
                spi_xfer_byte(8'h00, rb);
                out_v[k*8 +: 8] = rb;
            end
            spi_end();
            val = out_v;
            if (dummy === 8'hxx) $display("x");
        end
    endtask

    task automatic spi_write_word256(input logic [255:0] word);
        logic [7:0] dummy;
        begin
            for (int k = 0; k < 32; k++) begin
                spi_xfer_byte(word[k*8 +: 8], dummy);
            end
            if (dummy === 8'hxx) $display("x");
        end
    endtask

    task automatic spi_read_word256(output logic [255:0] word);
        logic [7:0] rb;
        logic [255:0] w;
        begin
            w = 256'd0;
            for (int k = 0; k < 32; k++) begin
                spi_xfer_byte(8'h00, rb);
                w[k*8 +: 8] = rb;
            end
            word = w;
        end
    endtask

    logic [7:0]   dummy_b;
    logic [31:0]  r32;
    logic [255:0] r256;
    integer       i, j, errs, max_fwht_err;

    initial begin
        $readmemh("golden_cb.hex",  golden_cb);
        $readmemh("golden_act.hex", golden_act);
        $readmemh("golden_idx.hex", golden_idx);
        $readmemh("golden_scl.hex", golden_scl);
        $readmemh("golden_out.hex", golden_out);

        KEY = 2'b10; // KEY[0]=0 reset
        repeat (10) @(posedge MAX10_CLK1_50);
        KEY = 2'b11; // Release reset
        repeat (10) @(posedge MAX10_CLK1_50);

        // 0. Test standalone hadamard64_butterfly forward+inverse roundtrip
        for (i = 0; i < 64; i++) begin
            had_orig[i] = (16'(i) - 16'sd32) * 16'sd4;
            had_in[i]   = had_orig[i];
        end
        @(negedge MAX10_CLK1_50);
        had_pre   = 1'b1;
        had_post  = 1'b0;
        had_start = 1'b1;
        @(posedge MAX10_CLK1_50);
        @(negedge MAX10_CLK1_50);
        had_start = 1'b0;
        @(posedge had_done);
        for (i = 0; i < 64; i++) had_in[i] = had_out[i];
        @(negedge MAX10_CLK1_50);
        had_pre   = 1'b0;
        had_post  = 1'b1;
        had_start = 1'b1;
        @(posedge MAX10_CLK1_50);
        @(negedge MAX10_CLK1_50);
        had_start = 1'b0;
        @(posedge had_done);
        max_fwht_err = 0;
        for (i = 0; i < 64; i++) begin
            int d;
            d = (int'(had_out[i]) > int'(had_orig[i])) ? (int'(had_out[i]) - int'(had_orig[i])) : (int'(had_orig[i]) - int'(had_out[i]));
            if (d > max_fwht_err) max_fwht_err = d;
        end
        if (max_fwht_err > 1 || LEDR[9] !== 1'b0)
            $fatal(1, "FAIL: hadamard64_butterfly roundtrip error=%0d", max_fwht_err);
        $display("[SPI-TOP] hadamard64_butterfly roundtrip max_err=%0d LSB PASS", max_fwht_err);

        // 1. Verify CHIP_ID over 30 MHz SPI pins
        spi_read_word32(4'h0, r32);
        if (r32 !== 32'hDE10_E401)
            $fatal(1, "FAIL: SPI IR_ID mismatch got=0x%08X", r32);
        $display("[SPI-TOP] 30 MHz SPI IR_ID = 0x%08X PASS", r32);

        // 2. Burst-write full 8 KB Codebook (256 x 256b) & Burst-readback verify 100%
        spi_write_word32(4'h7, {4'd0, 28'd0});
        spi_begin();
        spi_xfer_byte(8'h09, dummy_b);
        for (i = 0; i < 256; i++) spi_write_word256(golden_cb[i]);
        spi_end();

        spi_write_word32(4'h7, {4'd0, 28'd0});
        #300; // Wait for word 0 prefetch (9 cycles = 180 ns)
        spi_begin();
        spi_xfer_byte(8'h0B, dummy_b);
        spi_xfer_byte(8'h00, dummy_b);
        errs = 0;
        for (i = 0; i < 256; i++) begin
            spi_read_word256(r256);
            if (r256 !== golden_cb[i]) begin
                $display("CB MISMATCH word %0d exp=%064x got=%064x", i, golden_cb[i], r256);
                errs++;
            end
        end
        spi_end();
        if (errs != 0) $fatal(1, "FAIL: 8 KB Codebook 30 MHz SPI readback had %0d errors", errs);
        $display("[SPI-TOP] 8 KB Codebook 30 MHz SPI Burst Write+Readback (8192 B, 0 errors) PASS");

        // 3. Load Activations (target 1), Packed Indices (target 2), Scales (target 3)
        spi_write_word32(4'h7, {4'd1, 28'd0});
        spi_begin();
        spi_xfer_byte(8'h09, dummy_b);
        for (i = 0; i < 2; i++) spi_write_word256(golden_act[i]);
        spi_end();

        spi_write_word32(4'h7, {4'd2, 28'd0});
        spi_begin();
        spi_xfer_byte(8'h09, dummy_b);
        for (i = 0; i < 48; i++) spi_write_word256(golden_idx[i]);
        spi_end();

        spi_write_word32(4'h7, {4'd3, 28'd0});
        spi_begin();
        spi_xfer_byte(8'h09, dummy_b);
        for (i = 0; i < 4; i++) spi_write_word256(golden_scl[i]);
        spi_end();

        // 4. Configure 64x64 dims & trigger GEMV over 30 MHz SPI
        spi_write_word32(4'h3, {16'd64, 16'd64});
        spi_write_word32(4'h1, 32'h0000_0001);

        // Poll IR_STATUS bit 1 (done) & !bit 0 (busy)
        r32 = 32'd0;
        while ((r32 & 32'h3) !== 32'h2) begin
            spi_read_word32(4'h2, r32);
        end

        spi_read_word32(4'h4, r32);
        $display("[SPI-TOP] 30 MHz SPI 64x64 GEMV done in %0d cycles (@50 MHz = %.2f us)", r32, r32 * 0.02);
        if (r32 !== 32'd1600)
            $fatal(1, "FAIL: Expected 1600 cycles, got %0d", r32);

        // 5. Burst-read 64 INT32 outputs (8 words) over 30 MHz SPI & check 0-LSB match
        spi_write_word32(4'h7, {4'd4, 28'd0});
        #300;
        spi_begin();
        spi_xfer_byte(8'h0B, dummy_b);
        spi_xfer_byte(8'h00, dummy_b);
        errs = 0;
        for (i = 0; i < 8; i++) begin
            spi_read_word256(r256);
            for (j = 0; j < 8; j++) begin
                if (r256[j*32 +: 32] !== golden_out[i*8 + j]) begin
                    $display("SPI OUT MISMATCH row %0d exp=%0d got=%0d", i*8+j, $signed(golden_out[i*8+j]), $signed(r256[j*32 +: 32]));
                    errs++;
                end
            end
        end
        spi_end();

        if (errs == 0 && dummy_b !== 8'hxx)
            $display("[SPI-TOP] 30 MHz SPI ALL 64 QWEN2.5-3B ROWS 0-LSB BIT-EXACT PASS! (LEDR=0x%03X)", LEDR);
        else
            $fatal(1, "FAIL: SPI output had %0d mismatches", errs);

        $finish;
    end
endmodule
