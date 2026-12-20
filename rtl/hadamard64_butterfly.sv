// =============================================================================
// hadamard64_butterfly.sv
// Multiplier-free 6-stage radix-2 Block-64 Walsh-Hadamard Transform (FWHT)
// Exact integer scaling: divide by 8 (>>> 3) with round-to-nearest (+4).
// Target: Intel MAX 10 (DE10-Lite) & Altera Agilex 5 (DE25-Nano)
// =============================================================================
`timescale 1ns/1ps

module hadamard64_butterfly #(
    parameter int IN_WIDTH  = 16,   // Signed input width (e.g., INT8 sign-ext or INT16)
    parameter int OUT_WIDTH = 16    // Signed output width after >>> 3 scaling
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         start,
    input  logic                         apply_pre_sign,   // 1 for forward H*(s*x)
    input  logic                         apply_post_sign,  // 1 for inverse s*(H*y)
    input  logic [63:0]                  sign_mask,        // 1 = -1, 0 = +1
    input  logic signed [IN_WIDTH-1:0]   x_in  [0:63],
    output logic                         done,
    output logic signed [OUT_WIDTH-1:0]  y_out [0:63]
);
    localparam int WORK_W = IN_WIDTH + 6;
    localparam logic signed [WORK_W-1:0] MAX_OUT_EXT = {{(WORK_W-OUT_WIDTH+1){1'b0}}, {(OUT_WIDTH-1){1'b1}}};
    localparam logic signed [WORK_W-1:0] MIN_OUT_EXT = {{(WORK_W-OUT_WIDTH+1){1'b1}}, {(OUT_WIDTH-1){1'b0}}};

    logic signed [WORK_W-1:0] buf_a [0:63];

    typedef enum logic [2:0] {
        S_IDLE = 3'd0,
        S_STG0 = 3'd1,
        S_STG1 = 3'd2,
        S_STG2 = 3'd3,
        S_STG3 = 3'd4,
        S_STG4 = 3'd5,
        S_STG5 = 3'd6,
        S_DONE = 3'd7
    } state_t;

    state_t state;

    logic [5:0] stride;
    always_comb begin
        case (state)
            S_STG0:  stride = 6'd1;
            S_STG1:  stride = 6'd2;
            S_STG2:  stride = 6'd4;
            S_STG3:  stride = 6'd8;
            S_STG4:  stride = 6'd16;
            S_STG5:  stride = 6'd32;
            default: stride = 6'd1;
        endcase
    end

    // Combinational next-state helpers (avoids blocking assignments inside always_ff)
    logic signed [WORK_W-1:0] pre_sign_ext [0:63];
    logic signed [WORK_W-1:0] scaled_sat   [0:63];

    always_comb begin
        for (int k = 0; k < 64; k++) begin
            logic signed [WORK_W-1:0] ext_val;
            logic signed [WORK_W-1:0] sc_val;
            ext_val = {{(WORK_W-IN_WIDTH){x_in[k][IN_WIDTH-1]}}, x_in[k]};
            pre_sign_ext[k] = (apply_pre_sign && sign_mask[k]) ? -ext_val : ext_val;

            sc_val = (buf_a[k] + WORK_W'(4)) >>> 3;
            if (apply_post_sign && sign_mask[k])
                sc_val = -sc_val;
            if (sc_val > MAX_OUT_EXT)
                scaled_sat[k] = MAX_OUT_EXT;
            else if (sc_val < MIN_OUT_EXT)
                scaled_sat[k] = MIN_OUT_EXT;
            else
                scaled_sat[k] = sc_val;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done  <= 1'b0;
            for (int i = 0; i < 64; i++) begin
                buf_a[i] <= '0;
                y_out[i] <= '0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        for (int i = 0; i < 64; i++) begin
                            buf_a[i] <= pre_sign_ext[i];
                        end
                        state <= S_STG0;
                    end
                end

                S_STG0, S_STG1, S_STG2, S_STG3, S_STG4, S_STG5: begin
                    for (int i = 0; i < 64; i++) begin
                        if ((i & int'(stride)) == 0) begin
                            buf_a[i]               <= buf_a[i] + buf_a[i | int'(stride)];
                            buf_a[i | int'(stride)] <= buf_a[i] - buf_a[i | int'(stride)];
                        end
                    end
                    if (state == S_STG5)
                        state <= S_DONE;
                    else
                        state <= state_t'(state + 3'd1);
                end

                S_DONE: begin
                    for (int i = 0; i < 64; i++) begin
                        y_out[i] <= scaled_sat[i][OUT_WIDTH-1:0];
                    end
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule
