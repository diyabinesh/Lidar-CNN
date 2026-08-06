// ============================================================================
// Module Name  : conv
// Project      : LiDAR-CNN Ground Segmentation FPGA IP
// Author       : Team Member 3 (FPGA RTL Simulation)
// Description  : Hardware-accelerated 2D 3x3 Convolution PE with integrated 
//                Q1.7 fixed-point Multiply-Accumulate (MAC) array, 
//                bias addition, scaling/clamping, and ReLU activation.
// Format       : Q1.7 Signed Fixed-Point (1 sign bit, 7 fractional bits)
// Range        : [-1.0, +0.9921875] -> [-128, +127]
// ============================================================================

`timescale 1ns / 1ps

module conv #(
    parameter DATA_WIDTH = 8,       // Q1.7 8-bit fixed point
    parameter FRAC_BITS  = 7,       // 7 fractional bits
    parameter ACC_WIDTH  = 24      // 24-bit accumulator for 9 MAC products + bias
)(
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   valid_in,

    // 3x3 Input Pixel Window (9 x 8-bit Q1.7 signed)
    input  wire signed [7:0]      p0, p1, p2,
    input  wire signed [7:0]      p3, p4, p5,
    input  wire signed [7:0]      p6, p7, p8,

    // 3x3 Kernel Weight Window (9 x 8-bit Q1.7 signed)
    input  wire signed [7:0]      w0, w1, w2,
    input  wire signed [7:0]      w3, w4, w5,
    input  wire signed [7:0]      w6, w7, w8,

    // Layer Bias (8-bit Q1.7 signed)
    input  wire signed [7:0]      bias,

    // Outputs
    output reg                    valid_out,
    output reg  signed [7:0]      conv_out,    // Pre-ReLU output (clamped Q1.7)
    output reg  signed [7:0]      relu_out,    // Post-ReLU output (clamped Q1.7)
    output reg  signed [23:0]     acc_out      // Raw accumulator for debugging
);

    // ------------------------------------------------------------------------
    // Stage 1: Parallel Multipliers (Q1.7 x Q1.7 -> Q2.14)
    // ------------------------------------------------------------------------
    reg signed [15:0] prod0, prod1, prod2;
    reg signed [15:0] prod3, prod4, prod5;
    reg signed [15:0] prod6, prod7, prod8;
    reg signed [23:0] bias_scaled;
    reg               stg1_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prod0      <= 16'sd0; prod1 <= 16'sd0; prod2 <= 16'sd0;
            prod3      <= 16'sd0; prod4 <= 16'sd0; prod5 <= 16'sd0;
            prod6      <= 16'sd0; prod7 <= 16'sd0; prod8 <= 16'sd0;
            bias_scaled<= 24'sd0;
            stg1_valid <= 1'b0;
        end else begin
            stg1_valid <= valid_in;
            if (valid_in) begin
                prod0 <= p0 * w0;
                prod1 <= p1 * w1;
                prod2 <= p2 * w2;
                prod3 <= p3 * w3;
                prod4 <= p4 * w4;
                prod5 <= p5 * w5;
                prod6 <= p6 * w6;
                prod7 <= p7 * w7;
                prod8 <= p8 * w8;
                // Align bias Q1.7 scale to Q2.14 scale by shifting by 7 bits
                bias_scaled <= $signed({{9{bias[7]}}, bias, 7'b0000000});
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage 2: Accumulator Tree (Sum 9 Products + Bias)
    // ------------------------------------------------------------------------
    reg signed [23:0] sum_products;
    reg signed [23:0] total_acc;
    reg               stg2_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sum_products <= 24'sd0;
            total_acc    <= 24'sd0;
            stg2_valid   <= 1'b0;
        end else begin
            stg2_valid <= stg1_valid;
            if (stg1_valid) begin
                sum_products <= $signed({{8{prod0[15]}}, prod0}) +
                                $signed({{8{prod1[15]}}, prod1}) +
                                $signed({{8{prod2[15]}}, prod2}) +
                                $signed({{8{prod3[15]}}, prod3}) +
                                $signed({{8{prod4[15]}}, prod4}) +
                                $signed({{8{prod5[15]}}, prod5}) +
                                $signed({{8{prod6[15]}}, prod6}) +
                                $signed({{8{prod7[15]}}, prod7}) +
                                $signed({{8{prod8[15]}}, prod8});
                total_acc    <= $signed({{8{prod0[15]}}, prod0}) +
                                $signed({{8{prod1[15]}}, prod1}) +
                                $signed({{8{prod2[15]}}, prod2}) +
                                $signed({{8{prod3[15]}}, prod3}) +
                                $signed({{8{prod4[15]}}, prod4}) +
                                $signed({{8{prod5[15]}}, prod5}) +
                                $signed({{8{prod6[15]}}, prod6}) +
                                $signed({{8{prod7[15]}}, prod7}) +
                                $signed({{8{prod8[15]}}, prod8}) +
                                bias_scaled;
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage 3: Fixed-Point Rounding, Saturation Clamping, & ReLU
    // ------------------------------------------------------------------------
    // Shift Q2.14 accumulator back to Q1.7 format with rounding (add 64 before >>> 7)
    wire signed [23:0] rounded_acc = total_acc + 24'sd64;
    wire signed [23:0] scaled_acc  = rounded_acc >>> 7; // Arithmetic right shift

    // Pre-ReLU Saturation: Clamp to [-128, +127]
    wire signed [7:0] clamped_conv = (scaled_acc > 24'sd127)  ? 8'sd127 :
                                     (scaled_acc < -24'sd128) ? -8'sd128 :
                                     scaled_acc[7:0];

    // ReLU Activation: max(0, conv_out)
    wire signed [7:0] activated_relu = (clamped_conv < 8'sd0) ? 8'sd0 : clamped_conv;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            conv_out  <= 8'sd0;
            relu_out  <= 8'sd0;
            acc_out   <= 24'sd0;
        end else begin
            valid_out <= stg2_valid;
            if (stg2_valid) begin
                acc_out  <= total_acc;
                conv_out <= clamped_conv;
                relu_out <= activated_relu;
            end
        end
    end

endmodule
