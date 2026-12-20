// =============================================================================
// e4_lut_gemm_core.sv
// Synthesizable P0 Universal INT8 E4 (8 KB BRAM Codebook) LUT-GEMM Core
//
// Protocol-compatible with ft232h_spi_bridge & Phase 2 ft245_core_bridge:
//   IR_ID        = 4'h0 : Returns 0xDE10E401 (or configurable CHIP_ID)
//   IR_CTRL      = 4'h1 : bit[0]=start_gemv
//   IR_STATUS    = 4'h2 : bit[0]=busy, bit[1]=done, bit[2]=host_busy
//   IR_DIM_CFG   = 4'h3 : [15:0]=num_rows (R, mult of 64), [31:16]=num_cols (C, mult of 64)
//   IR_CYCLES    = 4'h4 : 32-bit cycle counter of last GEMV execution
//   IR_MEM_ADDR  = 4'h7 : [31:28]=target_id, [27:0]=word256_addr (triggers prefetch)
//                         target 0: Universal 8 KB Codebook (2048 x 32-bit words)
//                         target 1: Input Activation BRAM  (up to 2048 INT8 = 512 x 32-bit words)
//                         target 2: Packed 12-bit Index BRAM (up to 64 KB = 16384 x 32-bit words)
//                         target 3: Row Scale BRAM (up to 256 rows x Q1.15, packed 2xINT16/word)
//                         target 4: Output Activation BRAM (up to 256 x INT32 words)
//   IR_MEM_WR256 = 4'h9 : Write 256-bit (32-byte) word to target BRAM & auto-increment
//   IR_MEM_RD256 = 4'hB : Latch prefetched 256-bit word -> core_rdata & prefetch next word
// =============================================================================
`timescale 1ns/1ps

module e4_lut_gemm_core #(
    parameter logic [31:0] CHIP_ID       = 32'hDE10_E401,
    parameter int          IDX_WORDS_256 = 2048,  // 2048 x 32B = 64 KB packed index BRAM
    parameter int          MAX_COLS      = 2048,  // Max input dim C (must be mult of 64)
    parameter int          MAX_ROWS      = 256    // Max output tile rows R per burst
) (
    input  logic         clk,
    input  logic         rst_n,

    // Unified Host Bridge Interface (from ft232h_spi_bridge or ft245_core_bridge)
    input  logic         core_strobe,
    input  logic [3:0]   core_ir,
    input  logic [255:0] core_wdata,
    output logic [255:0] core_rdata,
    output logic         host_busy,      // Backpressure for host / FT245 Sync FIFO

    // Live registered readback windows for SPI snapshot (ft232h_spi_bridge)
    output logic [31:0]  status_reg,
    output logic [31:0]  cycles_reg,
    output logic [255:0] mem_rd256_reg
);
    localparam logic [3:0] IR_ID        = 4'h0;
    localparam logic [3:0] IR_CTRL      = 4'h1;
    localparam logic [3:0] IR_STATUS    = 4'h2;
    localparam logic [3:0] IR_DIM_CFG   = 4'h3;
    localparam logic [3:0] IR_CYCLES    = 4'h4;
    localparam logic [3:0] IR_MEM_ADDR  = 4'h7;
    localparam logic [3:0] IR_MEM_WR256 = 4'h9;
    localparam logic [3:0] IR_MEM_RD256 = 4'hB;

    // -------------------------------------------------------------------------
    // 1. Single-Write + Single-Registered-Read M9K BRAMs (pure Quartus M9K inference)
    // -------------------------------------------------------------------------
    localparam int IDX_WORDS_32 = IDX_WORDS_256 * 8;

    (* ramstyle = "M9K" *) logic [31:0]        cb_mem    [0:2047];
    (* ramstyle = "M9K" *) logic [31:0]        act_mem   [0:(MAX_COLS/4)-1];
    (* ramstyle = "M9K" *) logic [31:0]        idx_mem   [0:IDX_WORDS_32-1];
    (* ramstyle = "M9K" *) logic [31:0]        scale_mem [0:(MAX_ROWS/2)-1]; // 2 x Q1.15 per 32b word
    (* ramstyle = "M9K" *) logic signed [31:0] out_mem   [0:MAX_ROWS-1];

    // -------------------------------------------------------------------------
    // 2. Control, Burst Unpacker & Prefetch Registers
    // -------------------------------------------------------------------------
    logic [3:0]   mem_target;
    logic [27:0]  mem_addr;
    logic [15:0]  cfg_rows;
    logic [15:0]  cfg_cols;
    logic         gemv_busy;
    logic         gemv_done;
    logic [31:0]  cycle_cnt;

    logic         wr_burst_active;
    logic [2:0]   burst_sub;
    logic [255:0] wr_shift_reg;

    logic         pf_active;
    logic [3:0]   pf_step;
    logic [10:0]  pf_addr;
    logic [255:0] mem_rd256_r;

    assign host_busy     = wr_burst_active || pf_active || gemv_busy;
    assign status_reg    = {29'd0, host_busy, gemv_done, gemv_busy};
    assign cycles_reg    = cycle_cnt;
    assign mem_rd256_reg = mem_rd256_r;

    wire [31:0] wr_word32      = wr_shift_reg[{burst_sub, 5'd0} +: 32];
    wire [13:0] wr_word32_addr = {mem_addr[10:0], burst_sub};
    wire [13:0] pf_word32_addr = {pf_addr, pf_step[2:0]};

    // -------------------------------------------------------------------------
    // 3. GEMV Compute FSM & Lookahead BRAM Read Muxes
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        G_IDLE      = 3'd0,
        G_LOAD_96_0 = 3'd1,
        G_LOAD_96_1 = 3'd2,
        G_LOAD_96_2 = 3'd3,
        G_LUT_PIPE  = 3'd4,
        G_ROW_SCALE = 3'd5
    } gstate_t;

    gstate_t gstate;
    logic [15:0]        cur_row;
    logic [15:0]        cur_col_vec;
    logic [2:0]         sub_idx;
    logic [13:0]        idx_word_ptr;
    logic [95:0]        idx_buf96;
    logic signed [31:0] acc;
    logic               pipe_valid;
    logic               pipe_sign;
    logic               pipe2_valid;
    logic signed [19:0] dot4_q;

    // Registered BRAM outputs (shared cleanly between GEMV & host prefetch)
    logic [31:0]        cb_rdata_q;
    logic [31:0]        act_rdata_q;
    logic [31:0]        idx_rdata_q;
    logic [31:0]        scale_rdata_q;
    logic signed [31:0] out_rdata_q;

    // Current 12-bit index from idx_buf96
    logic [11:0] cur_idx12;
    always_comb begin
        cur_idx12 = idx_buf96[sub_idx * 12 +: 12];
    end

    // Lookahead read address for idx_mem so 1-cycle registered read preserves exact timing
    wire start_gemv_pulse = core_strobe && (core_ir == IR_CTRL) && core_wdata[0] && !gemv_busy;
    logic [13:0] idx_raddr;
    always_comb begin
        if (start_gemv_pulse) begin
            idx_raddr = 14'd0;
        end else if (gemv_busy) begin
            if (gstate == G_LOAD_96_0 || gstate == G_LOAD_96_1 || gstate == G_LOAD_96_2)
                idx_raddr = idx_word_ptr + 14'd1;
            else
                idx_raddr = idx_word_ptr;
        end else begin
            idx_raddr = pf_word32_addr;
        end
    end

    wire [10:0] cb_raddr    = gemv_busy ? cur_idx12[10:0]     : pf_word32_addr[10:0];
    wire [8:0]  act_raddr   = gemv_busy ? cur_col_vec[8:0]    : pf_word32_addr[8:0];
    wire [6:0]  scale_raddr = gemv_busy ? cur_row[7:1]        : pf_word32_addr[6:0];
    wire [7:0]  out_raddr   = pf_word32_addr[7:0];

    // 4-lane INT8 x INT8 dot product + row-scale product
    logic signed [7:0]  w0, w1, w2, w3;
    logic signed [7:0]  a0, a1, a2, a3;
    logic signed [8:0]  ws0, ws1, ws2, ws3;
    logic signed [17:0] p0, p1, p2, p3;
    logic signed [19:0] dot4;
    logic signed [15:0] cur_scale_sel;
    logic signed [47:0] scaled_prod;
    logic signed [31:0] scaled_out32;

    always_comb begin
        w0 = cb_rdata_q[7:0];
        w1 = cb_rdata_q[15:8];
        w2 = cb_rdata_q[23:16];
        w3 = cb_rdata_q[31:24];

        a0 = act_rdata_q[7:0];
        a1 = act_rdata_q[15:8];
        a2 = act_rdata_q[23:16];
        a3 = act_rdata_q[31:24];

        ws0 = pipe_sign ? -$signed({w0[7], w0}) : $signed({w0[7], w0});
        ws1 = pipe_sign ? -$signed({w1[7], w1}) : $signed({w1[7], w1});
        ws2 = pipe_sign ? -$signed({w2[7], w2}) : $signed({w2[7], w2});
        ws3 = pipe_sign ? -$signed({w3[7], w3}) : $signed({w3[7], w3});

        p0 = ws0 * a0;
        p1 = ws1 * a1;
        p2 = ws2 * a2;
        p3 = ws3 * a3;
        dot4 = {{2{p0[17]}}, p0} + {{2{p1[17]}}, p1} + {{2{p2[17]}}, p2} + {{2{p3[17]}}, p3};

        cur_scale_sel = cur_row[0] ? $signed(scale_rdata_q[31:16]) : $signed(scale_rdata_q[15:0]);
        scaled_prod   = acc * cur_scale_sel;
        scaled_out32  = $signed(32'((scaled_prod + 48'sd16384) >>> 15));
    end

    // Prefetch mux from registered BRAM outputs
    logic [31:0] pf_mux_word;
    always_comb begin
        case (mem_target)
            4'd0:    pf_mux_word = cb_rdata_q;
            4'd1:    pf_mux_word = act_rdata_q;
            4'd2:    pf_mux_word = idx_rdata_q;
            4'd3:    pf_mux_word = scale_rdata_q;
            4'd4:    pf_mux_word = out_rdata_q;
            default: pf_mux_word = 32'h0;
        endcase
    end

    // Dedicated BRAM synchronous write/read blocks (clean single-clock M9K inference)
    wire wr_en_cb    = wr_burst_active && (mem_target == 4'd0);
    wire wr_en_act   = wr_burst_active && (mem_target == 4'd1);
    wire wr_en_idx   = wr_burst_active && (mem_target == 4'd2);
    wire wr_en_scale = wr_burst_active && (mem_target == 4'd3);
    wire wr_en_out   = gemv_busy && (gstate == G_ROW_SCALE) && !pipe_valid && !pipe2_valid;

    always_ff @(posedge clk) begin
        if (wr_en_cb)
            cb_mem[wr_word32_addr[10:0]] <= wr_word32;
        cb_rdata_q <= cb_mem[cb_raddr];

        if (wr_en_act)
            act_mem[wr_word32_addr[8:0]] <= wr_word32;
        act_rdata_q <= act_mem[act_raddr];

        if (wr_en_idx)
            idx_mem[wr_word32_addr] <= wr_word32;
        idx_rdata_q <= idx_mem[idx_raddr];

        if (wr_en_scale)
            scale_mem[wr_word32_addr[6:0]] <= wr_word32;
        scale_rdata_q <= scale_mem[scale_raddr];

        if (wr_en_out)
            out_mem[cur_row[7:0]] <= scaled_out32;
        out_rdata_q <= out_mem[out_raddr];
    end

    // -------------------------------------------------------------------------
    // 4. Main Sequential Control (Host Bus + Prefetch + GEMV FSM)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_target        <= 4'd0;
            mem_addr          <= 28'd0;
            cfg_rows          <= 16'd64;
            cfg_cols          <= 16'd64;
            gemv_busy         <= 1'b0;
            gemv_done         <= 1'b0;
            cycle_cnt         <= 32'd0;
            wr_burst_active   <= 1'b0;
            burst_sub         <= 3'd0;
            wr_shift_reg      <= 256'd0;
            pf_active         <= 1'b0;
            pf_step           <= 4'd0;
            pf_addr           <= 11'd0;
            mem_rd256_r       <= 256'd0;
            core_rdata        <= 256'd0;
            gstate            <= G_IDLE;
            cur_row           <= 16'd0;
            cur_col_vec       <= 16'd0;
            sub_idx           <= 3'd0;
            idx_word_ptr      <= 14'd0;
            idx_buf96         <= 96'd0;
            acc               <= 32'sd0;
            pipe_valid        <= 1'b0;
            pipe_sign         <= 1'b0;
            pipe2_valid       <= 1'b0;
            dot4_q            <= 20'sd0;
        end else begin
            // A. Host Strobe Decoding
            if (core_strobe) begin
                case (core_ir)
                    IR_ID: begin
                        core_rdata <= {224'd0, CHIP_ID};
                    end
                    IR_STATUS: begin
                        core_rdata <= {224'd0, status_reg};
                    end
                    IR_CYCLES: begin
                        core_rdata <= {224'd0, cycle_cnt};
                    end
                    IR_DIM_CFG: begin
                        cfg_rows <= core_wdata[15:0];
                        cfg_cols <= core_wdata[31:16];
                    end
                    IR_MEM_ADDR: begin
                        mem_target <= core_wdata[31:28];
                        mem_addr   <= core_wdata[27:0];
                        // Auto-prefetch word 0 for instant 30 MHz SPI readback
                        pf_active  <= 1'b1;
                        pf_step    <= 4'd0;
                        pf_addr    <= core_wdata[10:0];
                    end
                    IR_MEM_WR256: begin
                        wr_shift_reg    <= core_wdata;
                        wr_burst_active <= 1'b1;
                        burst_sub       <= 3'd0;
                        pf_active       <= 1'b0;
                    end
                    IR_MEM_RD256: begin
                        core_rdata <= mem_rd256_r;
                        mem_addr   <= mem_addr + 28'd1;
                        pf_active  <= 1'b1;
                        pf_step    <= 4'd0;
                        pf_addr    <= mem_addr[10:0] + 11'd1;
                    end
                    IR_CTRL: begin
                        if (core_wdata[0] && !gemv_busy) begin
                            gemv_busy         <= 1'b1;
                            gemv_done         <= 1'b0;
                            pf_active         <= 1'b0;
                            cycle_cnt         <= 32'd0;
                            cur_row           <= 16'd0;
                            cur_col_vec       <= 16'd0;
                            idx_word_ptr      <= 14'd0;
                            acc               <= 32'sd0;
                            pipe_valid        <= 1'b0;
                            pipe2_valid       <= 1'b0;
                            gstate            <= G_LOAD_96_0;
                        end
                    end
                    default: ;
                endcase
            end

            // B. 8-Cycle 256-bit Host Write Unpacker
            if (wr_burst_active) begin
                if (burst_sub == 3'd7) begin
                    wr_burst_active <= 1'b0;
                    mem_addr        <= mem_addr + 28'd1;
                end else begin
                    burst_sub <= burst_sub + 3'd1;
                end
            end

            // C. 9-Cycle 256-bit Prefetch Packer (populates mem_rd256_r from registered BRAMs)
            if (pf_active && !gemv_busy && !wr_burst_active) begin
                if (pf_step >= 4'd1 && pf_step <= 4'd8) begin
                    mem_rd256_r[{pf_step[2:0] - 3'd1, 5'd0} +: 32] <= pf_mux_word;
                end
                if (pf_step == 4'd8) begin
                    pf_active <= 1'b0;
                    pf_step   <= 4'd0;
                end else begin
                    pf_step <= pf_step + 4'd1;
                end
            end

            // D. Pipelined E4 LUT-GEMV Execution Engine
            if (gemv_busy) begin
                cycle_cnt   <= cycle_cnt + 32'd1;
                pipe2_valid <= pipe_valid;
                if (pipe_valid) begin
                    dot4_q <= dot4;
                end
                if (pipe2_valid) begin
                    acc <= acc + {{12{dot4_q[19]}}, dot4_q};
                end

                case (gstate)
                    G_LOAD_96_0: begin
                        pipe_valid      <= 1'b0;
                        idx_buf96[31:0] <= idx_rdata_q;
                        idx_word_ptr    <= idx_word_ptr + 14'd1;
                        gstate          <= G_LOAD_96_1;
                    end
                    G_LOAD_96_1: begin
                        idx_buf96[63:32] <= idx_rdata_q;
                        idx_word_ptr     <= idx_word_ptr + 14'd1;
                        gstate           <= G_LOAD_96_2;
                    end
                    G_LOAD_96_2: begin
                        idx_buf96[95:64] <= idx_rdata_q;
                        idx_word_ptr     <= idx_word_ptr + 14'd1;
                        sub_idx          <= 3'd0;
                        pipe_valid       <= 1'b0;
                        gstate           <= G_LUT_PIPE;
                    end

                    G_LUT_PIPE: begin
                        pipe_sign   <= cur_idx12[11];
                        pipe_valid  <= 1'b1;
                        cur_col_vec <= cur_col_vec + 16'd1;

                        if (sub_idx < 3'd7) begin
                            sub_idx <= sub_idx + 3'd1;
                        end else begin
                            if ((cur_col_vec + 16'd1) >= (cfg_cols >> 2)) begin
                                gstate <= G_ROW_SCALE;
                            end else begin
                                gstate <= G_LOAD_96_0;
                            end
                        end
                    end

                    G_ROW_SCALE: begin
                        if (pipe_valid) begin
                            pipe_valid <= 1'b0;
                        end else if (!pipe2_valid) begin
                            // wr_en_out writes scaled_out32 -> out_mem[cur_row[7:0]] on this posedge
                            acc         <= 32'sd0;
                            cur_col_vec <= 16'd0;
                            if ((cur_row + 16'd1) >= cfg_rows) begin
                                gemv_busy <= 1'b0;
                                gemv_done <= 1'b1;
                                gstate    <= G_IDLE;
                            end else begin
                                cur_row <= cur_row + 16'd1;
                                gstate  <= G_LOAD_96_0;
                            end
                        end
                    end

                    default: gstate <= G_IDLE;
                endcase
            end
        end
    end
endmodule
