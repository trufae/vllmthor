// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_hc_combine_norm_kernel/bdcb79db.ptx
// PTX SHA-256 fe10167364c81110a65a42995a3632a34181dcaeb7c6d1ada51c7c6b39c2f16d
// Resources are 40 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 32 dynamic shared bytes/CTA at launch.
// Map CTA to token and HC stream. Optional expert/injection sigmoid precedes the rounded BF16 residual store. SHFL/STS/LDS/BAR reduce squared rounded values, MUFU.RSQ computes inverse RMS, and a second group of stores writes the normalized row.
//
// Source phases
//   L545  One CTA per token and stream. More than one CTA consumes the same block result.
//   L563  Load the stream residual and the shared block tile. Optional MoE data are read in this phase.
//   L579  Compute injection sigmoids and select the value for this stream.
//   L586  Store the rounded combined residual. The normalization uses that same rounded value in registers.
//   L589  Reduce the whole stream and compute its reciprocal RMS.
//   L598  Store the normalized stream for the next layer.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._hc_combine_norm_kernel --------------------------
	.section	.text._hc_combine_norm_kernel,"ax",@progbits
	.align	128
        .global         _hc_combine_norm_kernel
        .type           _hc_combine_norm_kernel,@function
        .size           _hc_combine_norm_kernel,(.L_x_1 - _hc_combine_norm_kernel)
        .other          _hc_combine_norm_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_hc_combine_norm_kernel:
.text._hc_combine_norm_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 517
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0010*/                   S2R R24, SR_TID.X ;
        /*0020*/                   LDCU.64 UR10, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 557
        /*0030*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 543
        /*0040*/                   S2R R2, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*0050*/                   LDCU.64 UR12, c[0x0][0x3b8] ;
        /*0060*/                   LDCU.64 UR4, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0070*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR10 ;
        /*0080*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*0090*/                   USHF.R.S32.HI UR8, URZ, 0x1f, UR12 ;
        /*00a0*/                   USHF.R.S32.HI UR9, URZ, 0x1f, UR13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*00b0*/                   SHF.L.U32 R0, R24, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*00c0*/                   SHF.L.U32 R3, R2, 0xb, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*00d0*/                   LOP3.LUT R8, R0, 0x3f8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 544
        /*00e0*/                   SHF.R.U32.HI R2, RZ, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*00f0*/                   LOP3.LUT R0, R24, 0x40, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*0100*/                   LOP3.LUT R3, R8, 0x1800, R3, 0xf8, !PT ;
	// Load the stream residual and the shared block tile. Optional MoE data are read in this phase.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0110*/                   LDC.64 R28, c[0x0][0x388] ;
        /*0120*/                   IMAD.WIDE.U32 R4, R2, UR11, RZ ;
        /*0130*/                   IMAD R9, R2.reuse, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0140*/                   IMAD.WIDE.U32 R6, R2.reuse, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0150*/                   LDC.64 R12, c[0x0][0x380] ;
        /*0160*/                   IADD3 R5, PT, PT, R5, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0170*/                   IMAD R11, R2, UR6, RZ ;
        /*0180*/                   IADD3 R7, PT, PT, R7, R11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 559
        /*0190*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*01a0*/                   LEA R28, P0, R4, R28, 0x1 ;
	// Store the rounded combined residual. The normalization uses that same rounded value in registers.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*01b0*/                   LDC.64 R26, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*01c0*/                   LEA.HI.X R29, R4, R29, R5, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*01d0*/                   LEA R31, P1, R6, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*01e0*/                   IMAD.WIDE.U32 R28, R3, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 585
        /*01f0*/                   LDC.64 R20, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0200*/                   LEA.HI.X R7, R6, R13, R7, 0x1, P1 ;
        /*0210*/                   LEA R30, P0, R8.reuse, R31, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 566
        /*0220*/                   LDG.E.128 R16, desc[UR4][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0230*/                   LEA.HI.X R31, R8, R7, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 566
        /*0240*/                   LDG.E.128 R4, desc[UR4][R28.64+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 569
        /*0250*/                   LDG.E.128 R12, desc[UR4][R30.64] ;
        /*0260*/                   LDG.E.128 R8, desc[UR4][R30.64+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0270*/                   IMAD R25, R2, UR8, RZ ;
        /*0280*/                   IMAD.WIDE.U32 R22, R2, UR12, RZ ;
        /*0290*/                   LEA R26, P0, R22, R26, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 585
        /*02a0*/                   IMAD.WIDE.U32 R32, R3, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*02b0*/                   HFMA2.BF16_V2 R15, R19, 1, 1, R15 ;
        /*02c0*/                   HFMA2.BF16_V2 R12, R16, 1, 1, R12 ;
        /*02d0*/                   HADD2.BF16_V2 R13, R17, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*02e0*/                   IADD3 R16, PT, PT, R23, R25, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*02f0*/                   HADD2.BF16_V2 R18, R18, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0300*/                   LEA.HI.X R27, R22, R27, R16, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0310*/                   PRMT R14, R13, 0x7632, R14 ;
        /*0320*/                   PRMT R16, R15, 0x7632, R16 ;
        /*0330*/                   PRMT R29, R12, 0x7632, R29 ;
        /*0340*/                   PRMT R17, R18, 0x7632, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0350*/                   SHF.L.U32 R25, R14, 0x10, RZ ;
        /*0360*/                   SHF.L.U32 R28, R16, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0370*/                   PRMT R12, R12, 0x5410, R29 ;
	// Reduce the whole stream and compute its reciprocal RMS.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0380*/                   FMUL R22, R25, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0390*/                   SHF.L.U32 R29, R29, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*03a0*/                   FMUL R19, R28, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*03b0*/                   SHF.L.U32 R30, R17, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*03c0*/                   PRMT R13, R13, 0x5410, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*03d0*/                   FFMA R22, R29, R29, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*03e0*/                   PRMT R15, R15, 0x5410, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*03f0*/                   FFMA R19, R30, R30, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0400*/                   PRMT R14, R18, 0x5410, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0410*/                   IMAD.WIDE.U32 R26, R3, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0420*/                   SHF.L.U32 R31, R13, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0430*/                   HFMA2.BF16_V2 R5, R5, 1, 1, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0440*/                   SHF.L.U32 R34, R15, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0450*/                   FADD R37, R22, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0460*/                   SHF.L.U32 R35, R12, 0x10, RZ ;
        /*0470*/                   LDG.E.128 R16, desc[UR4][R32.64] ;
        /*0480*/                   SHF.L.U32 R36, R14, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0490*/                   HFMA2.BF16_V2 R4, R4, 1, 1, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*04a0*/                   LDG.E.128 R20, desc[UR4][R32.64+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*04b0*/                   STG.E.128 desc[UR4][R26.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*04c0*/                   HADD2.BF16_V2 R7, R7, R11 ;
        /*04d0*/                   PRMT R8, R5, 0x7632, R8 ;
        /*04e0*/                   HADD2.BF16_V2 R6, R6, R10 ;
        /*04f0*/                   PRMT R10, R7, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0500*/                   IMAD.U32 R9, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0510*/                   FMUL R12, R31, R31 ;
        /*0520*/                   FMUL R13, R34, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0530*/                   FFMA R12, R35, R35, R12 ;
        /*0540*/                   FFMA R13, R36, R36, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0550*/                   PRMT R5, R5, 0x5410, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0560*/                   FADD R32, R12, R13.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0570*/                   PRMT R13, R4, 0x7632, R13 ;
        /*0580*/                   PRMT R11, R6, 0x7632, R11 ;
        /*0590*/                   PRMT R7, R7, 0x5410, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*05a0*/                   SHF.L.U32 R8, R10, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*05b0*/                   PRMT R4, R4, 0x5410, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*05c0*/                   SHF.L.U32 R10, R13, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*05d0*/                   FMUL R13, R9, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*05e0*/                   PRMT R6, R6, 0x5410, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*05f0*/                   FADD R37, R32, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0600*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0610*/                   FMUL R14, R8, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0620*/                   FFMA R32, R10, R10, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0630*/                   SHF.L.U32 R12, R5, 0x10, RZ ;
        /*0640*/                   SHF.L.U32 R13, R7, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0650*/                   FFMA R33, R11, R11, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0660*/                   STG.E.128 desc[UR4][R26.64+0x800], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0670*/                   SHF.L.U32 R14, R4, 0x10, RZ ;
        /*0680*/                   SHF.L.U32 R15, R6, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0690*/                   FADD R33, R32, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*06a0*/                   FMUL R5, R12, R12 ;
        /*06b0*/                   FMUL R4, R13, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*06c0*/                   FFMA R5, R14, R14, R5 ;
        /*06d0*/                   FFMA R4, R15, R15, R4 ;
        /*06e0*/                   FADD R4, R5, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*06f0*/                   FADD R4, R4, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0700*/                   SHFL.BFLY PT, R6, R37, 0x10, 0x1f ;
        /*0710*/                   SHFL.BFLY PT, R7, R4, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0720*/                   FADD R6, R37, R6 ;
        /*0730*/                   FADD R27, R4, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0740*/                   SHFL.BFLY PT, R5, R6, 0x8, 0x1f ;
        /*0750*/                   SHFL.BFLY PT, R32, R27, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0760*/                   FADD R5, R6, R5 ;
        /*0770*/                   FADD R32, R27, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0780*/                   SHFL.BFLY PT, R26, R5, 0x4, 0x1f ;
        /*0790*/                   SHFL.BFLY PT, R33, R32, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*07a0*/                   FADD R26, R5, R26 ;
        /*07b0*/                   FADD R33, R32, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*07c0*/                   SHFL.BFLY PT, R7, R26, 0x2, 0x1f ;
        /*07d0*/                   SHFL.BFLY PT, R6, R33, 0x2, 0x1f ;
        /*07e0*/                   S2R R37, SR_CgaCtaId ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*07f0*/                   FADD R7, R26, R7 ;
        /*0800*/                   FADD R6, R33, R6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0810*/                   SHFL.BFLY PT, R4, R7, 0x1, 0x1f ;
        /*0820*/                   SHFL.BFLY PT, R5, R6, 0x1, 0x1f ;
        /*0830*/                   MOV R27, 0x400 ;
        /*0840*/                   SHF.R.U32.HI R32, RZ, 0x1, R24 ;
        /*0850*/                   LEA R27, R37, R27, 0x18 ;
        /*0860*/                   LOP3.LUT R32, R32, 0x10, RZ, 0xc0, !PT ;
        /*0870*/                   IADD3 R37, PT, PT, R32, R27, RZ ;
        /*0880*/                   LEA.HI R37, R0, R37, RZ, 0x1d ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0890*/                   FADD R4, R7, R4 ;
        /*08a0*/                   FADD R5, R6, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*08b0*/                   STS.64 [R37], R4 ;
        /*08c0*/                   LOP3.LUT R24, R24, 0x1, RZ, 0xc0, !PT ;
        /*08d0*/                   IMAD R7, R24, 0x10, R27 ;
        /*08e0*/                   LEA.HI R7, R0.reuse, R7, RZ, 0x1d ;
        /*08f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0900*/                   LDS.64 R6, [R7] ;
        /*0910*/                   LEA.HI R32, R0, R27, RZ, 0x1c ;
        /*0920*/                   SHFL.BFLY PT, R33, R6, 0x1, 0x1f ;
        /*0930*/                   SHFL.BFLY PT, R26, R7, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0940*/                   FADD R33, R6, R33 ;
        /*0950*/                   FADD R26, R7, R26 ;
        /*0960*/                   FADD R26, R33, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0970*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0980*/                   LEA R24, R24, R27, 0x2 ;
        /*0990*/                   STS [R32], R26 ;
        /*09a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*09b0*/                   LDS R24, [R24] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*09c0*/                   MOV R0, 0x3a000000 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09d0*/                   SHFL.BFLY PT, R5, R24, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*09e0*/                   FADD R5, R24, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*09f0*/                   FFMA R0, R5, R0, 9.9999999747524270788e-07 ;
        /*0a00*/                   MUFU.RSQ R0, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*0a10*/                   PRMT R7, R16, 0x7632, R7 ;
        /*0a20*/                   PRMT R4, R17, 0x7632, R4 ;
        /*0a30*/                   SHF.L.U32 R7, R7, 0x10, RZ ;
        /*0a40*/                   SHF.L.U32 R4, R4, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 596
        /*0a50*/                   FMUL R24, R29, R0.reuse ;
        /*0a60*/                   FMUL R35, R35, R0.reuse ;
        /*0a70*/                   FMUL R26, R31, R0.reuse ;
        /*0a80*/                   FMUL R25, R25, R0.reuse ;
        /*0a90*/                   FMUL R27, R36, R0.reuse ;
        /*0aa0*/                   FMUL R30, R30, R0.reuse ;
        /*0ab0*/                   FMUL R34, R34, R0.reuse ;
        /*0ac0*/                   FMUL R28, R28, R0.reuse ;
        /*0ad0*/                   FMUL R14, R14, R0.reuse ;
        /*0ae0*/                   FMUL R10, R10, R0.reuse ;
        /*0af0*/                   FMUL R12, R12, R0.reuse ;
        /*0b00*/                   FMUL R29, R9, R0.reuse ;
        /*0b10*/                   FMUL R15, R15, R0.reuse ;
        /*0b20*/                   FMUL R11, R11, R0.reuse ;
        /*0b30*/                   FMUL R13, R13, R0.reuse ;
        /*0b40*/                   FMUL R0, R8, R0 ;
	// Store the normalized stream for the next layer.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0b50*/                   LDC.64 R8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*0b60*/                   PRMT R5, R18, 0x7632, R5 ;
        /*0b70*/                   PRMT R6, R19, 0x7632, R6 ;
        /*0b80*/                   FFMA R7, R24, R7, R24 ;
        /*0b90*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
        /*0ba0*/                   FFMA R24, R25, R4, R25 ;
        /*0bb0*/                   SHF.L.U32 R18, R18, 0x10, RZ ;
        /*0bc0*/                   SHF.L.U32 R5, R5, 0x10, RZ ;
        /*0bd0*/                   SHF.L.U32 R33, R6, 0x10, RZ ;
        /*0be0*/                   PRMT R4, R20, 0x7632, R4 ;
        /*0bf0*/                   IMAD.U32 R31, R21.reuse, 0x10000, RZ ;
        /*0c00*/                   PRMT R25, R21, 0x7632, R25 ;
        /*0c10*/                   FFMA R16, R35, R16, R35 ;
        /*0c20*/                   FFMA R18, R27, R18, R27 ;
        /*0c30*/                   PRMT R21, R23.reuse, 0x7632, R21 ;
        /*0c40*/                   FFMA R28, R28, R33, R28 ;
        /*0c50*/                   SHF.L.U32 R6, R23, 0x10, RZ ;
        /*0c60*/                   FFMA R23, R30, R5, R30 ;
        /*0c70*/                   SHF.L.U32 R27, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0c80*/                   IMAD R33, R2, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*0c90*/                   SHF.L.U32 R35, R4, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0ca0*/                   IMAD.WIDE.U32 R4, R2, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*0cb0*/                   PRMT R20, R22, 0x7632, R20 ;
        /*0cc0*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
        /*0cd0*/                   SHF.L.U32 R19, R19, 0x10, RZ ;
        /*0ce0*/                   SHF.L.U32 R22, R22, 0x10, RZ ;
        /*0cf0*/                   SHF.L.U32 R2, R25, 0x10, RZ ;
        /*0d00*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
        /*0d10*/                   SHF.L.U32 R21, R21, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0d20*/                   IADD3 R5, PT, PT, R5, R33, RZ ;
        /*0d30*/                   LEA R8, P0, R4, R8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*0d40*/                   FFMA R17, R26, R17, R26 ;
        /*0d50*/                   FFMA R19, R34, R19, R34 ;
        /*0d60*/                   FFMA R27, R14, R27, R14 ;
        /*0d70*/                   FFMA R10, R10, R35, R10 ;
        /*0d80*/                   FFMA R31, R12, R31, R12 ;
        /*0d90*/                   FFMA R2, R29, R2, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0da0*/                   LEA.HI.X R9, R4, R9, R5, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*0db0*/                   FFMA R22, R15, R22, R15 ;
        /*0dc0*/                   FFMA R11, R11, R20, R11 ;
        /*0dd0*/                   FFMA R13, R13, R6, R13 ;
        /*0de0*/                   FFMA R0, R0, R21, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0df0*/                   F2FP.BF16.F32.PACK_AB R16, R7, R16 ;
        /*0e00*/                   IMAD.WIDE.U32 R8, R3, 0x2, R8 ;
        /*0e10*/                   F2FP.BF16.F32.PACK_AB R17, R24, R17 ;
        /*0e20*/                   F2FP.BF16.F32.PACK_AB R18, R23, R18 ;
        /*0e30*/                   F2FP.BF16.F32.PACK_AB R19, R28, R19 ;
        /*0e40*/                   F2FP.BF16.F32.PACK_AB R4, R10, R27 ;
        /*0e50*/                   F2FP.BF16.F32.PACK_AB R5, R2, R31 ;
        /*0e60*/                   F2FP.BF16.F32.PACK_AB R6, R11, R22 ;
        /*0e70*/                   F2FP.BF16.F32.PACK_AB R7, R0, R13 ;
        /*0e80*/                   STG.E.128 desc[UR4][R8.64], R16 ;
        /*0e90*/                   STG.E.128 desc[UR4][R8.64+0x800], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 517
        /*0ea0*/                   EXIT ;
.L_x_0:
        /*0eb0*/                   BRA `(.L_x_0);
        /*0ec0*/                   NOP;
        /*0ed0*/                   NOP;
        /*0ee0*/                   NOP;
        /*0ef0*/                   NOP;
        /*0f00*/                   NOP;
        /*0f10*/                   NOP;
        /*0f20*/                   NOP;
        /*0f30*/                   NOP;
        /*0f40*/                   NOP;
        /*0f50*/                   NOP;
        /*0f60*/                   NOP;
        /*0f70*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
