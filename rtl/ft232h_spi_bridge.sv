// =============================================================================
// ft232h_spi_bridge.sv
// Reusable 30 MHz Adafruit FT232H MPSSE SPI Mode 0 Host Bridge for DE10-Lite.
// Provenance: Extracted and parameterized from experimental/fpga_de10_lite/
// tinyml_v3/spi_v3_bridge.sv (verified at 30 MHz: 3.38 MB/s WR, 1.64 MB/s RD).
//
// Features:
//   - Integrated 5-cycle clk_50 glitch filter on SPI_CS_N (0 ns fall latency)
//   - Single-edge posedge spi_sck MISO launch (full 33.3 ns setup budget @ 30 MHz)
//   - Integrated 3-FF toggle CDC (spi_sck -> clk_50) with persistent IR/payload regs
//   - Parameterized IR masks for payload length (4/8/32 B) and readback mapping
// =============================================================================
`timescale 1ns/1ps

module ft232h_spi_bridge #(
    parameter logic [31:0] CHIP_ID           = 32'hDE10_E401,
    parameter logic [15:0] READ_IR_MASK      = 16'b0000_1000_0001_0101, // IR 0,2,4,11
    parameter logic [15:0] STROBE_RD_IR_MASK = 16'b0000_1000_0000_0000, // IR 11 (0xB)
    parameter logic [15:0] LEN256_IR_MASK    = 16'b0000_1010_0000_0000, // IR 9,11
    parameter logic [15:0] LEN64_IR_MASK     = 16'b0000_0000_0000_0000, // Default: no 64b IRs
    parameter logic [3:0]  IR_STATUS_CODE    = 4'h2,
    parameter logic [3:0]  IR_CYCLES_CODE    = 4'h4,
    parameter logic [3:0]  IR_MEM_RD256_CODE = 4'hB
) (
    input  logic         clk_50,
    input  logic         rst_n,

    // FT232H MPSSE SPI Mode 0 Pins
    input  logic         spi_sck,
    input  logic         spi_mosi,
    output logic         spi_miso,
    input  logic         spi_cs_n,

    // Live Readback Windows from Target Core (snapshotted in clk_50 / stable across burst)
    input  logic [31:0]  status_reg,
    input  logic [31:0]  cycles_reg,
    input  logic [255:0] mem_rd256_reg,

    // Synchronized Single-Cycle Command Interface (clk_50 domain)
    output logic         core_strobe,
    output logic [3:0]   core_ir,
    output logic [255:0] core_wdata,
    output logic         spi_cs_n_clean_o
);
    localparam logic [3:0] IR_ID_CODE = 4'h0;

    // -------------------------------------------------------------------------
    // 1. 5-Cycle 50 MHz Glitch Filter on SPI_CS_N (0 ns async fall, ~100 ns rise)
    // -------------------------------------------------------------------------
    logic [3:0] cs_hi_pipe;
    logic       spi_cs_n_clean;

    always_ff @(posedge clk_50 or negedge spi_cs_n) begin
        if (!spi_cs_n) begin
            cs_hi_pipe     <= 4'b0000;
            spi_cs_n_clean <= 1'b0;
        end else begin
            cs_hi_pipe <= {cs_hi_pipe[2:0], 1'b1};
            if (&cs_hi_pipe) begin
                spi_cs_n_clean <= 1'b1;
            end
        end
    end
    assign spi_cs_n_clean_o = spi_cs_n_clean;

    // -------------------------------------------------------------------------
    // 2. Parameterized IR Helpers (spi_sck domain)
    // -------------------------------------------------------------------------
    function automatic logic is_read_ir(input logic [3:0] ir);
        is_read_ir = READ_IR_MASK[ir];
    endfunction

    function automatic logic is_strobe_rd_ir(input logic [3:0] ir);
        is_strobe_rd_ir = STROBE_RD_IR_MASK[ir];
    endfunction

    function automatic logic [4:0] payload_last_byte(input logic [3:0] ir);
        if (LEN256_IR_MASK[ir])
            payload_last_byte = 5'd31;
        else if (LEN64_IR_MASK[ir])
            payload_last_byte = 5'd7;
        else
            payload_last_byte = 5'd3;
    endfunction

    function automatic logic [255:0] snap_read_data(input logic [3:0] ir);
        if (ir == IR_ID_CODE)
            snap_read_data = {224'd0, CHIP_ID};
        else if (ir == IR_CYCLES_CODE)
            snap_read_data = {224'd0, cycles_reg};
        else if (ir == IR_MEM_RD256_CODE)
            snap_read_data = mem_rd256_reg;
        else if (ir == IR_STATUS_CODE)
            snap_read_data = {224'd0, status_reg};
        else
            snap_read_data = {224'd0, status_reg};
    endfunction

    // -------------------------------------------------------------------------
    // 3. Single-Edge posedge spi_sck Mode 0 Shift Engine
    // -------------------------------------------------------------------------
    logic         in_cmd;
    logic         is_dummy;
    logic         burst_rd_arm;
    logic [3:0]   cmd_ir;
    logic [2:0]   bit_cnt;
    logic [4:0]   byte_cnt;
    logic [6:0]   rx_shreg;
    logic [255:0] rx_buf;
    logic [255:0] tx_buf;
    logic [7:0]   tx_cur_byte;
    logic         miso_r;

    wire [7:0] rx_byte = {rx_shreg, spi_mosi};
    logic [255:0] rx_buf_next;
    always_comb begin
        rx_buf_next = rx_buf;
        rx_buf_next[{byte_cnt, 3'b000} +: 8] = rx_byte;
    end

    wire [4:0]   next_byte_idx = byte_cnt + 5'd1;
    wire [7:0]   next_tx_byte  = tx_buf[{next_byte_idx, 3'b000} +: 8];
    wire [255:0] snap_cmd_val  = snap_read_data(rx_byte[3:0]);
    wire [255:0] snap_cur_val  = snap_read_data(cmd_ir);

    wire wr_word_done = !in_cmd && !is_read_ir(cmd_ir) && (bit_cnt == 3'd7) && (byte_cnt == payload_last_byte(cmd_ir));
    wire rd_first_arm = !in_cmd &&  is_dummy           && (bit_cnt == 3'd0) && is_strobe_rd_ir(cmd_ir);
    wire rd_next_arm  = !in_cmd && !is_dummy && is_read_ir(cmd_ir) && burst_rd_arm &&
                        (byte_cnt == 5'd0) && (bit_cnt == 3'd0) && is_strobe_rd_ir(cmd_ir);

    always_ff @(posedge spi_sck or posedge spi_cs_n_clean) begin
        if (spi_cs_n_clean) begin
            in_cmd       <= 1'b1;
            is_dummy     <= 1'b0;
            burst_rd_arm <= 1'b0;
            cmd_ir       <= 4'd0;
            bit_cnt      <= 3'd0;
            byte_cnt     <= 5'd0;
            rx_shreg     <= 7'd0;
            rx_buf       <= 256'd0;
            tx_buf       <= 256'd0;
            tx_cur_byte  <= 8'd0;
            miso_r       <= 1'b0;
        end else begin
            rx_shreg <= rx_byte[6:0];
            bit_cnt  <= bit_cnt + 3'd1;

            if (bit_cnt == 3'd7) begin
                if (in_cmd) begin
                    cmd_ir   <= rx_byte[3:0];
                    in_cmd   <= 1'b0;
                    is_dummy <= is_read_ir(rx_byte[3:0]);
                    byte_cnt <= 5'd0;
                    rx_buf   <= 256'd0;
                    miso_r   <= 1'b0;
                    if (is_read_ir(rx_byte[3:0])) begin
                        tx_buf <= snap_cmd_val;
                    end
                end else if (is_dummy) begin
                    is_dummy     <= 1'b0;
                    byte_cnt     <= 5'd0;
                    burst_rd_arm <= 1'b0;
                    tx_cur_byte  <= tx_buf[7:0];
                    miso_r       <= tx_buf[7];
                end else if (is_read_ir(cmd_ir)) begin
                    if (byte_cnt == payload_last_byte(cmd_ir)) begin
                        byte_cnt     <= 5'd0;
                        tx_buf       <= snap_cur_val;
                        tx_cur_byte  <= snap_cur_val[7:0];
                        miso_r       <= snap_cur_val[7];
                        burst_rd_arm <= 1'b1;
                    end else begin
                        byte_cnt    <= next_byte_idx;
                        tx_cur_byte <= next_tx_byte;
                        miso_r      <= next_tx_byte[7];
                    end
                end else begin
                    miso_r <= 1'b0;
                    if (byte_cnt == payload_last_byte(cmd_ir)) begin
                        byte_cnt <= 5'd0;
                        rx_buf   <= 256'd0;
                    end else begin
                        rx_buf   <= rx_buf_next;
                        byte_cnt <= next_byte_idx;
                    end
                end
            end else begin
                if (!in_cmd && !is_dummy && is_read_ir(cmd_ir)) begin
                    miso_r <= tx_cur_byte[3'd6 - bit_cnt];
                end else begin
                    miso_r <= 1'b0;
                end
            end
        end
    end

    assign spi_miso = spi_cs_n_clean ? 1'bz : miso_r;

    // -------------------------------------------------------------------------
    // 4. CDC Outputs (spi_sck -> clk_50 via 3-FF toggle synchronizer)
    // -------------------------------------------------------------------------
    logic         req_tog_sck;
    logic [3:0]   req_ir_sck;
    logic [255:0] req_data_sck;

    always_ff @(posedge spi_sck or negedge rst_n) begin
        if (!rst_n) begin
            req_tog_sck  <= 1'b0;
            req_ir_sck   <= 4'd0;
            req_data_sck <= 256'd0;
        end else if (wr_word_done) begin
            req_ir_sck   <= cmd_ir;
            req_data_sck <= rx_buf_next;
            req_tog_sck  <= ~req_tog_sck;
        end else if (rd_first_arm || rd_next_arm) begin
            req_ir_sck   <= cmd_ir;
            req_data_sck <= 256'd0;
            req_tog_sck  <= ~req_tog_sck;
        end
    end

    logic tog_s0, tog_s1, tog_s2;
    always_ff @(posedge clk_50 or negedge rst_n) begin
        if (!rst_n) begin
            tog_s0 <= 1'b0;
            tog_s1 <= 1'b0;
            tog_s2 <= 1'b0;
        end else begin
            tog_s0 <= req_tog_sck;
            tog_s1 <= tog_s0;
            tog_s2 <= tog_s1;
        end
    end

    assign core_strobe = (tog_s1 ^ tog_s2);
    assign core_ir     = req_ir_sck;
    assign core_wdata  = req_data_sck;
endmodule
