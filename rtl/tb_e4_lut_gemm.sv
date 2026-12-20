// =============================================================================
// tb_e4_lut_gemm.sv
// Parameterized self-checking testbench for e4_lut_gemm_core.sv.
// Default matches tile_64x64; override -GROWS=64 -GCOLS=2048 for full 64x2048 tile.
// Verifies CHIP_ID, BRAM write/readback (codebook + scales), exact cycles, and 0-LSB outputs.
// =============================================================================
`timescale 1ns/1ps

module tb_e4_lut_gemm #(
    parameter int ROWS = 64,
    parameter int COLS = 64
);
    localparam int ACT_WORDS = (COLS + 31) / 32;
    localparam int IDX_WORDS = (ROWS * (COLS / 4) * 12) / 256;
    localparam int SCL_WORDS = (ROWS * 2 + 31) / 32;
    localparam int OUT_WORDS = (ROWS * 4 + 31) / 32;

    logic         clk;
    logic         rst_n = 1'b0;
    logic         core_strobe = 1'b0;
    logic [3:0]   core_ir = 4'h0;
    logic [255:0] core_wdata = 256'd0;
    logic [255:0] core_rdata;
    logic         host_busy;
    logic [31:0]  status_reg;
    logic [31:0]  cycles_reg;
    logic [255:0] mem_rd256_reg;

    initial clk = 1'b0;
    always #10 clk = ~clk; // 50 MHz (20 ns period)

    e4_lut_gemm_core #(
        .CHIP_ID       (32'hDE10_E401),
        .IDX_WORDS_256 (2048),
        .MAX_COLS      (2048),
        .MAX_ROWS      (256)
    ) dut (.*);

    logic [255:0] golden_cb  [0:255];
    logic [255:0] golden_act [0:ACT_WORDS-1];
    logic [255:0] golden_idx [0:IDX_WORDS-1];
    logic [255:0] golden_scl [0:SCL_WORDS-1];
    logic [31:0]  golden_out [0:ROWS-1];

    task automatic send_cmd(input logic [3:0] ir, input logic [255:0] wdata);
        begin
            while (host_busy) @(posedge clk);
            @(negedge clk);
            core_ir     = ir;
            core_wdata  = wdata;
            core_strobe = 1'b1;
            @(posedge clk);
            @(negedge clk);
            core_strobe = 1'b0;
            @(posedge clk);
            while (host_busy) @(posedge clk);
        end
    endtask

    integer i, j, errs;
    logic [31:0] got_val, exp_val, cyc;

    initial begin
        $readmemh("golden_cb.hex",  golden_cb);
        $readmemh("golden_act.hex", golden_act);
        $readmemh("golden_idx.hex", golden_idx);
        $readmemh("golden_scl.hex", golden_scl);
        $readmemh("golden_out.hex", golden_out);

        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // 1. Check CHIP_ID
        send_cmd(4'h0, 256'd0);
        if (core_rdata[31:0] !== 32'hDE10_E401) begin
            $fatal(1, "FAIL: CHIP_ID mismatch got=0x%08X", core_rdata[31:0]);
        end
        $display("[TB %0dx%0d] CHIP_ID = 0x%08X PASS", ROWS, COLS, core_rdata[31:0]);

        // 2. Load 8 KB Universal Codebook (target 0, 256 words) & verify first+last readback
        send_cmd(4'h7, {224'd0, 4'd0, 28'd0});
        for (i = 0; i < 256; i++) send_cmd(4'h9, golden_cb[i]);
        send_cmd(4'h7, {224'd0, 4'd0, 28'd0});
        send_cmd(4'hB, 256'd0);
        if (core_rdata !== golden_cb[0])
            $fatal(1, "FAIL: CB[0] readback mismatch");
        send_cmd(4'h7, {224'd0, 4'd0, 28'd255});
        send_cmd(4'hB, 256'd0);
        if (core_rdata !== golden_cb[255])
            $fatal(1, "FAIL: CB[255] readback mismatch");

        // 3. Load Activations (target 1)
        send_cmd(4'h7, {224'd0, 4'd1, 28'd0});
        for (i = 0; i < ACT_WORDS; i++) send_cmd(4'h9, golden_act[i]);

        // 4. Load Packed 12-bit Indices (target 2)
        send_cmd(4'h7, {224'd0, 4'd2, 28'd0});
        for (i = 0; i < IDX_WORDS; i++) send_cmd(4'h9, golden_idx[i]);

        // 5. Load Q1.15 Row Scales (target 3) & verify word 0 readback
        send_cmd(4'h7, {224'd0, 4'd3, 28'd0});
        for (i = 0; i < SCL_WORDS; i++) send_cmd(4'h9, golden_scl[i]);
        send_cmd(4'h7, {224'd0, 4'd3, 28'd0});
        send_cmd(4'hB, 256'd0);
        if (core_rdata !== golden_scl[0])
            $fatal(1, "FAIL: scale_mem[0] readback mismatch exp=%064x got=%064x", golden_scl[0], core_rdata);

        // 6. Configure Dimensions & Trigger GEMV
        send_cmd(4'h3, {224'd0, COLS[15:0], ROWS[15:0]});
        send_cmd(4'h1, {255'd0, 1'b1});

        // 7. Read cycle counter & check status/prefetch windows
        send_cmd(4'h4, 256'd0);
        cyc = core_rdata[31:0];
        $display("[TB %0dx%0d] E4 LUT-GEMV completed in %0d cycles (@50 MHz = %.2f us)", ROWS, COLS, cyc, cyc * 0.02);
        if (cycles_reg !== cyc || status_reg !== 32'h0000_0002)
            $fatal(1, "FAIL: cycles_reg/status_reg mismatch");

        // 8. Read back INT32 outputs (target 4) & assert 0-LSB match
        send_cmd(4'h7, {224'd0, 4'd4, 28'd0});
        for (j = 0; j < 8; j++) begin
            if (mem_rd256_reg[j*32 +: 32] !== golden_out[j])
                $fatal(1, "FAIL: prefetched mem_rd256_reg[%0d] mismatch", j);
        end
        errs = 0;
        for (i = 0; i < OUT_WORDS; i++) begin
            send_cmd(4'hB, 256'd0);
            for (j = 0; j < 8; j++) begin
                if (i * 8 + j < ROWS) begin
                    got_val = core_rdata[j*32 +: 32];
                    exp_val = golden_out[i*8 + j];
                    if (got_val !== exp_val) begin
                        $display("MISMATCH row %0d: exp=%0d got=%0d", i*8+j, $signed(exp_val), $signed(got_val));
                        errs++;
                    end
                end
            end
        end

        if (errs == 0)
            $display("[TB %0dx%0d] ALL %0d OUTPUT ROWS BIT-EXACT PASS!", ROWS, COLS, ROWS);
        else
            $fatal(1, "[TB %0dx%0d] FAILED with %0d mismatches!", ROWS, COLS, errs);

        $finish;
    end
endmodule
