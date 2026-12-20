// =============================================================================
// ft245_sync_phy.sv
// Phase 2 FT232H FT245 Synchronous FIFO PHY (60 MHz ft_clk, 8-bit parallel bus)
// Targets 25-40 MB/s sustained host <-> DE10-Lite transfers via two 1024x8 Intel dcfifos.
// =============================================================================
`timescale 1ns/1ps

module ft245_sync_phy (
    input  logic       ft_clk,       // 60 MHz CLKOUT from FT232H (PIN_W13, GLOBAL_CLOCK)
    input  logic       rst_n,

    // FT232H Synchronous 245 Pins
    inout  wire  [7:0] ft_data,
    input  logic       ft_rxf_n,     // 0 = FT232H has RX data for FPGA
    input  logic       ft_txe_n,     // 0 = FT232H has TX space from FPGA
    output logic       ft_rd_n,
    output logic       ft_wr_n,
    output logic       ft_oe_n,
    output logic       ft_siwu_n,    // Pulse low to flush short USB packets

    // RX dcfifo write side (60 MHz -> 50 MHz core_bridge)
    output logic [7:0] rx_fifo_din,
    output logic       rx_fifo_wrreq,
    input  logic       rx_fifo_full,

    // TX dcfifo read side (50 MHz core_bridge -> 60 MHz)
    input  logic [7:0] tx_fifo_q,
    output logic       tx_fifo_rdreq,
    input  logic       tx_fifo_empty
);
    typedef enum logic [2:0] {
        S_IDLE     = 3'd0,
        S_RX_OE    = 3'd1,  // Mandatory 1-cycle OE# low before RD#
        S_RX_READ  = 3'd2,
        S_TX_WRITE = 3'd3,
        S_TX_FLUSH = 3'd4
    } state_t;

    state_t state;
    logic   drive_bus;
    logic [7:0] tx_reg;

    assign ft_data = drive_bus ? tx_reg : 8'hZZ;

    always_ff @(posedge ft_clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_IDLE;
            ft_oe_n       <= 1'b1;
            ft_rd_n       <= 1'b1;
            ft_wr_n       <= 1'b1;
            ft_siwu_n     <= 1'b1;
            drive_bus     <= 1'b0;
            tx_reg        <= 8'h00;
            rx_fifo_din   <= 8'h00;
            rx_fifo_wrreq <= 1'b0;
            tx_fifo_rdreq <= 1'b0;
        end else begin
            // Defaults
            rx_fifo_wrreq <= 1'b0;
            tx_fifo_rdreq <= 1'b0;
            ft_siwu_n     <= 1'b1;

            case (state)
                S_IDLE: begin
                    ft_oe_n   <= 1'b1;
                    ft_rd_n   <= 1'b1;
                    ft_wr_n   <= 1'b1;
                    drive_bus <= 1'b0;
                    // Prioritize RX (host -> FPGA) when available
                    if (!ft_rxf_n && !rx_fifo_full) begin
                        ft_oe_n <= 1'b0;
                        state   <= S_RX_OE;
                    end else if (!tx_fifo_empty && !ft_txe_n) begin
                        drive_bus     <= 1'b1;
                        tx_reg        <= tx_fifo_q;
                        ft_wr_n       <= 1'b0;
                        tx_fifo_rdreq <= 1'b1;
                        state         <= S_TX_WRITE;
                    end
                end

                S_RX_OE: begin
                    // OE# was low for 1 cycle; now assert RD#
                    if (!ft_rxf_n && !rx_fifo_full) begin
                        ft_rd_n <= 1'b0;
                        state   <= S_RX_READ;
                    end else begin
                        ft_oe_n <= 1'b1;
                        state   <= S_IDLE;
                    end
                end

                S_RX_READ: begin
                    if (!ft_rxf_n && !rx_fifo_full) begin
                        rx_fifo_din   <= ft_data;
                        rx_fifo_wrreq <= 1'b1;
                    end else begin
                        ft_rd_n <= 1'b1;
                        ft_oe_n <= 1'b1;
                        state   <= S_IDLE;
                    end
                end

                S_TX_WRITE: begin
                    if (!tx_fifo_empty && !ft_txe_n) begin
                        tx_reg        <= tx_fifo_q;
                        ft_wr_n       <= 1'b0;
                        tx_fifo_rdreq <= 1'b1;
                    end else begin
                        ft_wr_n   <= 1'b1;
                        drive_bus <= 1'b0;
                        state     <= S_TX_FLUSH;
                    end
                end

                S_TX_FLUSH: begin
                    // Pulse SIWU# low for 1 cycle so host doesn't stall on short packet
                    ft_siwu_n <= 1'b0;
                    state     <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
