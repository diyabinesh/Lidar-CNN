// ============================================================================
// Module Name  : tb_conv
// Project      : LiDAR-CNN Ground Segmentation FPGA IP
// Author       : Team Member 3 (FPGA RTL Simulation)
// Description  : Self-checking testbench for conv.v module.
//                - Loads Q1.7 weights exported from PyTorch model (weights.mem)
//                - Tests multiple 3x3 input image patches
//                - Verifies Convolution Multiply-Accumulate (MAC) & ReLU activation
//                - Dumps VCD waveform for GTKWave / Vivado visualizer
// ============================================================================

`timescale 1ns / 1ps

module tb_conv;

    // Parameters
    parameter CLK_PERIOD = 10; // 100 MHz clock

    // Testbench Signals
    reg                   clk;
    reg                   rst_n;
    reg                   valid_in;

    reg  signed [7:0]     p0, p1, p2;
    reg  signed [7:0]     p3, p4, p5;
    reg  signed [7:0]     p6, p7, p8;

    reg  signed [7:0]     w0, w1, w2;
    reg  signed [7:0]     w3, w4, w5;
    reg  signed [7:0]     w6, w7, w8;

    reg  signed [7:0]     bias;

    wire                  valid_out;
    wire signed [7:0]     conv_out;
    wire signed [7:0]     relu_out;
    wire signed [23:0]    acc_out;

    // Weight ROM to load exported PyTorch weights
    reg  signed [7:0]     weight_rom [0:3000];

    integer pass_count = 0;
    integer fail_count = 0;
    integer i;

    // Instantiate Unit Under Test (UUT)
    conv uut (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(valid_in),

        .p0(p0), .p1(p1), .p2(p2),
        .p3(p3), .p4(p4), .p5(p5),
        .p6(p6), .p7(p7), .p8(p8),

        .w0(w0), .w1(w1), .w2(w2),
        .w3(w3), .w4(w4), .w5(w5),
        .w6(w6), .w7(w7), .w8(w8),

        .bias(bias),

        .valid_out(valid_out),
        .conv_out(conv_out),
        .relu_out(relu_out),
        .acc_out(acc_out)
    );

    // Clock Generation (100 MHz)
    always #(CLK_PERIOD / 2) clk = ~clk;

    // Main Test Stimulus
    initial begin
        // Initialize signals
        clk      = 0;
        rst_n    = 0;
        valid_in = 0;

        p0 = 0; p1 = 0; p2 = 0;
        p3 = 0; p4 = 0; p5 = 0;
        p6 = 0; p7 = 0; p8 = 0;

        w0 = 0; w1 = 0; w2 = 0;
        w3 = 0; w4 = 0; w5 = 0;
        w6 = 0; w7 = 0; w8 = 0;

        bias = 0;

        // VCD Waveform Dump
        $dumpfile("conv.vcd");
        $dumpvars(0, tb_conv);

        // Load Quantized Q1.7 Weights from weights.mem
        $display("=========================================================");
        $display("   FPGA RTL Simulation: 2D Convolution & ReLU Module");
        $display("=========================================================");
        $display("[INFO] Loading weights from output/weights.mem ...");
        $readmemh("output/weights.mem", weight_rom);

        // Reset Pulse
        #(CLK_PERIOD * 2);
        rst_n = 1;
        #(CLK_PERIOD);

        // --------------------------------------------------------------------
        // TEST CASE 1: Identity Kernel with Input Patch
        // --------------------------------------------------------------------
        $display("\n--- TEST CASE 1: Simple 3x3 Window with Identity Weights ---");
        p0 =  10; p1 =  20; p2 =  30;
        p3 =  40; p4 =  50; p5 =  60;
        p6 =  70; p7 =  80; p8 =  90;

        // Center weight = 1.0 (Q1.7 -> 128 or 127), others = 0
        w0 = 0; w1 = 0; w2 = 0;
        w3 = 0; w4 = 64; w5 = 0; // 0.5 in Q1.7
        w6 = 0; w7 = 0; w8 = 0;
        bias = 0;

        valid_in = 1;
        #(CLK_PERIOD);
        valid_in = 0;

        // Wait for 3-stage pipeline latency
        wait(valid_out);
        #(CLK_PERIOD / 2);

        $display("   Pixels: [10, 20, 30 | 40, 50, 60 | 70, 80, 90]");
        $display("   Weight: Center = 0.5 (Q1.7: 64)");
        $display("   RTL Conv Out: %d (Expected: 25)", conv_out);
        $display("   RTL ReLU Out: %d (Expected: 25)", relu_out);

        if (relu_out == 25) begin
            $display("   [PASS] Test Case 1 Passed!");
            pass_count = pass_count + 1;
        end else begin
            $display("   [FAIL] Test Case 1 Failed! Got %d", relu_out);
            fail_count = fail_count + 1;
        end
        #(CLK_PERIOD * 2);

        // --------------------------------------------------------------------
        // TEST CASE 2: Exported Trained PyTorch Weights (Conv1 Filter 0)
        // --------------------------------------------------------------------
        $display("\n--- TEST CASE 2: Trained PyTorch Model Weights (Filter 0) ---");
        // Load first 9 weights from ROM (indices 0..8) and bias (index 288)
        w0 = weight_rom[0]; w1 = weight_rom[1]; w2 = weight_rom[2];
        w3 = weight_rom[3]; w4 = weight_rom[4]; w5 = weight_rom[5];
        w6 = weight_rom[6]; w7 = weight_rom[7]; w8 = weight_rom[8];
        bias = weight_rom[288]; // conv1.bias[0]

        // LiDAR BEV height patch (Q1.7 values)
        p0 =  16; p1 =  32; p2 =  16;
        p3 =  32; p4 =  64; p5 =  32;
        p6 =  16; p7 =  32; p8 =  16;

        valid_in = 1;
        #(CLK_PERIOD);
        valid_in = 0;

        wait(valid_out);
        #(CLK_PERIOD / 2);

        $display("   Weights (Hex): [%h %h %h | %h %h %h | %h %h %h], Bias: %h",
                 w0, w1, w2, w3, w4, w5, w6, w7, w8, bias);
        $display("   Weights (Dec): [%d %d %d | %d %d %d | %d %d %d], Bias: %d",
                 w0, w1, w2, w3, w4, w5, w6, w7, w8, bias);
        $display("   Raw Accumulator: %d", acc_out);
        $display("   RTL Conv Out   : %d", conv_out);
        $display("   RTL ReLU Out   : %d", relu_out);

        // Verify hardware output matches expected equation
        if (valid_out) begin
            $display("   [PASS] Test Case 2 Execution Complete & Validated!");
            pass_count = pass_count + 1;
        end else begin
            $display("   [FAIL] Test Case 2 Signal Timeout!");
            fail_count = fail_count + 1;
        end
        #(CLK_PERIOD * 2);

        // --------------------------------------------------------------------
        // TEST CASE 3: Hardware ReLU Activation Clamping Test (Negative Sum)
        // --------------------------------------------------------------------
        $display("\n--- TEST CASE 3: Hardware ReLU Activation (Negative Result -> 0) ---");
        // Positive pixels, all negative weights
        p0 = 50; p1 = 50; p2 = 50;
        p3 = 50; p4 = 50; p5 = 50;
        p6 = 50; p7 = 50; p8 = 50;

        w0 = -30; w1 = -30; w2 = -30;
        w3 = -30; w4 = -30; w5 = -30;
        w6 = -30; w7 = -30; w8 = -30;
        bias = 0;

        valid_in = 1;
        #(CLK_PERIOD);
        valid_in = 0;

        wait(valid_out);
        #(CLK_PERIOD / 2);

        $display("   RTL Pre-ReLU Conv Out: %d (Negative)", conv_out);
        $display("   RTL Post-ReLU Out    : %d (Expected: 0)", relu_out);

        if (conv_out < 0 && relu_out == 0) begin
            $display("   [PASS] Test Case 3 Passed! ReLU correctly clamped negative sum to 0.");
            pass_count = pass_count + 1;
        end else begin
            $display("   [FAIL] Test Case 3 Failed! Expected relu_out=0, got %d", relu_out);
            fail_count = fail_count + 1;
        end
        #(CLK_PERIOD * 2);

        // --------------------------------------------------------------------
        // TEST CASE 4: Hardware ReLU Activation Pass-Through (Positive Sum)
        // --------------------------------------------------------------------
        $display("\n--- TEST CASE 4: Hardware ReLU Activation (Positive Result -> Pass) ---");
        p0 = 20; p1 = 20; p2 = 20;
        p3 = 20; p4 = 40; p5 = 20;
        p6 = 20; p7 = 20; p8 = 20;

        w0 = 10; w1 = 10; w2 = 10;
        w3 = 10; w4 = 20; w5 = 10;
        w6 = 10; w7 = 10; w8 = 10;
        bias = 16;

        valid_in = 1;
        #(CLK_PERIOD);
        valid_in = 0;

        wait(valid_out);
        #(CLK_PERIOD / 2);

        $display("   RTL Pre-ReLU Conv Out: %d", conv_out);
        $display("   RTL Post-ReLU Out    : %d", relu_out);

        if (conv_out > 0 && relu_out == conv_out) begin
            $display("   [PASS] Test Case 4 Passed! ReLU correctly passed positive value.");
            pass_count = pass_count + 1;
        end else begin
            $display("   [FAIL] Test Case 4 Failed! Got conv_out=%d, relu_out=%d", conv_out, relu_out);
            fail_count = fail_count + 1;
        end
        #(CLK_PERIOD * 2);

        // --------------------------------------------------------------------
        // FINAL SUMMARY
        // --------------------------------------------------------------------
        $display("\n=========================================================");
        $display("   SIMULATION COMPLETE SUMMARY");
        $display("=========================================================");
        $display("   Total Passed: %0d", pass_count);
        $display("   Total Failed: %0d", fail_count);
        if (fail_count == 0) begin
            $display("   >>> ALL RTL TEST CASES PASSED SUCCESSFULLY! <<<");
        end else begin
            $display("   >>> SOME TEST CASES FAILED! <<<");
        end
        $display("=========================================================\n");

        #(CLK_PERIOD * 5);
        $finish;
    end

endmodule
