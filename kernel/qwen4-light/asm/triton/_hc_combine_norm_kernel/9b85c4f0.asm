// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_hc_combine_norm_kernel/9b85c4f0.ptx
// PTX SHA-256 c8c7f7dc291c6c4aa856d9c81dc076cce93291c1d62c07ef46a408fd6643a185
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
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 546
        /*0010*/                   S2R R23, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0020*/                   LDCU UR11, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 557
        /*0030*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 543
        /*0040*/                   S2R R25, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 546
        /*0050*/                   LDCU.64 UR12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*0060*/                   LDCU.64 UR14, c[0x0][0x3c0] ;
        /*0070*/                   LDCU.64 UR4, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0080*/                   USHF.R.S32.HI UR8, URZ, 0x1f, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 546
        /*0090*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*00a0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*00b0*/                   USHF.R.S32.HI UR9, URZ, 0x1f, UR14 ;
        /*00c0*/                   USHF.R.S32.HI UR10, URZ, 0x1f, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*00d0*/                   SHF.L.U32 R2, R23.reuse, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 546
        /*00e0*/                   LOP3.LUT R3, R23, 0x3, RZ, 0xc0, !PT ;
	// One CTA per token and stream. More than one CTA consumes the same block result.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 545
        /*00f0*/                   LOP3.LUT R0, R25, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0100*/                   LOP3.LUT R11, R2, 0x3f8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 544
        /*0110*/                   SHF.R.U32.HI R25, RZ, 0x2, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0120*/                   LOP3.LUT R29, R23, 0x40, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*0130*/                   LEA R17, R0, R11, 0xb ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*0140*/                   LDC.64 R8, c[0x0][0x390] ;
        /*0150*/                   IMAD R7, R25.reuse, UR8, RZ ;
        /*0160*/                   IMAD.WIDE.U32 R4, R25, UR11, RZ ;
        /*0170*/                   IMAD.IADD R2, R5, 0x1, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 559
        /*0180*/                   PREEXIT ;
	// Load the stream residual and the shared block tile. Optional MoE data are read in this phase.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0190*/                   LDC.64 R18, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*01a0*/                   LEA R6, P0, R4, R8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*01b0*/                   LDC.64 R20, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*01c0*/                   LEA.HI.X R4, R4, R9, R2, 0x1, P0 ;
        /*01d0*/                   LEA R6, P0, R3, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*01e0*/                   IMAD R13, R25.reuse, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*01f0*/                   IMAD R15, R25, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*0200*/                   LEA.HI.X R7, R3, R4, RZ, 0x1, P0 ;
	// Store the rounded combined residual. The normalization uses that same rounded value in registers.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0210*/                   LDC.64 R30, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*0220*/                   LDG.E.U16 R2, desc[UR4][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0230*/                   IMAD.WIDE.U32 R4, R25, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0240*/                   IMAD.WIDE.U32 R8, R25, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0250*/                   IADD3 R10, PT, PT, R5, R13, RZ ;
        /*0260*/                   LEA R18, P0, R4, R18, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0270*/                   IADD3 R5, PT, PT, R9, R15, RZ ;
        /*0280*/                   LEA R20, P1, R8, R20, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0290*/                   LEA.HI.X R19, R4, R19, R10, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*02a0*/                   LEA.HI.X R8, R8, R21, R5, 0x1, P1 ;
        /*02b0*/                   LEA R20, P0, R11, R20, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*02c0*/                   IMAD.WIDE.U32 R18, R17, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*02d0*/                   LEA.HI.X R21, R11, R8, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 566
        /*02e0*/                   LDG.E.128 R32, desc[UR4][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 569
        /*02f0*/                   LDG.E.128 R12, desc[UR4][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 566
        /*0300*/                   LDG.E.128 R4, desc[UR4][R18.64+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 569
        /*0310*/                   LDG.E.128 R8, desc[UR4][R20.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0320*/                   HFMA2 R19, -RZ, RZ, 1.625, 0 ;
	// Compute injection sigmoids and select the value for this stream.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 579
        /*0330*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
        /*0340*/                   FMUL R2, R2, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0350*/                   FMUL R2, R2, -1.4426950216293334961 ;
        /*0360*/                   FSETP.GEU.AND P0, PT, R2, -126, PT ;
        /*0370*/              @!P0 FMUL R2, R2, 0.5 ;
        /*0380*/                   MUFU.EX2 R16, R2 ;
        /*0390*/              @!P0 FMUL R16, R16, R16 ;
        /*03a0*/                   FADD R16, R16, 1 ;
        /*03b0*/                   FSETP.GT.AND P0, PT, R16, 8.50705917302346158658e+37, PT ;
        /*03c0*/               @P0 FMUL R16, R16, 0.25 ;
        /*03d0*/                   MUFU.RCP R16, R16 ;
        /*03e0*/                   FSEL R19, R19, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*03f0*/                   ISETP.NE.U32.AND P0, PT, R3, R0, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0400*/                   FMUL R19, R16, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 579
        /*0410*/                   FADD R19, R19, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0420*/                   FSEL R19, R19, RZ, !P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0430*/                   SHFL.BFLY PT, R0, R19, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0440*/                   FADD R0, R19, R0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0450*/                   SHFL.BFLY PT, R3, R0, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0460*/                   SHF.L.U32 R21, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0470*/                   IMAD.U32 R27, R32, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0480*/                   PRMT R12, R12, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0490*/                   PRMT R32, R32, 0x7632, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*04a0*/                   IMAD.U32 R19, R13.reuse, 0x10000, RZ ;
        /*04b0*/                   PRMT R13, R13, 0x7632, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*04c0*/                   FADD R16, R0, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*04d0*/                   FFMA R3, R16, R21, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*04e0*/                   SHF.L.U32 R21, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*04f0*/                   SHF.L.U32 R27, R32, 0x10, RZ ;
        /*0500*/                   FFMA R18, R16, R21, R27 ;
        /*0510*/                   SHF.L.U32 R21, R33.reuse, 0x10, RZ ;
        /*0520*/                   PRMT R33, R33, 0x7632, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0530*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0540*/                   IMAD.U32 R33, R33, 0x10000, RZ ;
        /*0550*/                   FFMA R19, R16, R19, R21 ;
        /*0560*/                   SHF.L.U32 R21, R34, 0x10, RZ ;
        /*0570*/                   FFMA R0, R16, R13, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0580*/                   SHF.L.U32 R13, R14.reuse, 0x10, RZ ;
        /*0590*/                   PRMT R14, R14, 0x7632, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*05a0*/                   PRMT R34, R34, 0x7632, R34 ;
        /*05b0*/                   FFMA R26, R16, R13, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*05c0*/                   IMAD.U32 R13, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*05d0*/                   SHF.L.U32 R21, R34, 0x10, RZ ;
        /*05e0*/                   F2F.BF16.F32 R27, R19 ;
        /*05f0*/                   FFMA R21, R16, R13, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0600*/                   SHF.L.U32 R13, R15.reuse, 0x10, RZ ;
        /*0610*/                   PRMT R15, R15, 0x7632, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0620*/                   SHF.L.U32 R19, R35, 0x10, RZ ;
        /*0630*/                   PRMT R35, R35, 0x7632, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0640*/                   IMAD.U32 R15, R15, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0650*/                   FFMA R19, R16, R13, R19 ;
        /*0660*/                   SHF.L.U32 R13, R35, 0x10, RZ ;
        /*0670*/                   SHF.L.U32 R33, R4, 0x10, RZ ;
        /*0680*/                   FFMA R15, R16, R15, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0690*/                   SHF.L.U32 R13, R8, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*06a0*/                   PRMT R4, R4, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*06b0*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*06c0*/                   FFMA R13, R16, R13, R33 ;
        /*06d0*/                   IMAD.U32 R37, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*06e0*/                   SHF.L.U32 R33, R8, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*06f0*/                   F2F.BF16.F32 R35, R19 ;
        /*0700*/                   FFMA R14, R16, R33, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0710*/                   IMAD R37, R25, UR9, RZ ;
        /*0720*/                   IMAD.WIDE.U32 R32, R25, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0730*/                   SHF.L.U32 R2, R5, 0x10, RZ ;
        /*0740*/                   F2F.BF16.F32 R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0750*/                   SHF.L.U32 R19, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0760*/                   IMAD.IADD R4, R33, 0x1, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0770*/                   PRMT R5, R5, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0780*/                   PRMT R9, R9, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0790*/                   LEA R30, P0, R32, R30, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*07a0*/                   F2F.BF16.F32 R3, R3 ;
        /*07b0*/                   SHF.L.U32 R5, R5, 0x10, RZ ;
        /*07c0*/                   FFMA R2, R16, R19, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*07d0*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
        /*07e0*/                   IMAD.U32 R19, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*07f0*/                   LEA.HI.X R31, R32, R31, R4, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0800*/                   SHF.L.U32 R33, R6.reuse, 0x10, RZ ;
        /*0810*/                   PRMT R8, R6, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0820*/                   PRMT R4, R10, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0830*/                   FFMA R5, R16.reuse, R9, R5 ;
        /*0840*/                   F2F.BF16.F32 R12, R2 ;
        /*0850*/                   PRMT R10, R7, 0x7632, R10 ;
        /*0860*/                   FFMA R32, R16, R19, R33 ;
        /*0870*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0880*/                   SHF.L.U32 R9, R4, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0890*/                   SHF.L.U32 R7, R7, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*08a0*/                   PRMT R6, R11.reuse, 0x7632, R6 ;
        /*08b0*/                   IMAD.U32 R11, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*08c0*/                   SHF.L.U32 R19, R27, 0x10, RZ ;
        /*08d0*/                   SHF.L.U32 R2, R35, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*08e0*/                   F2F.BF16.F32 R20, R15 ;
        /*08f0*/                   FFMA R8, R16, R9, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0900*/                   SHF.L.U32 R4, R26, 0x10, RZ ;
        /*0910*/                   IMAD.U32 R24, R3, 0x10000, RZ ;
	// Reduce the whole stream and compute its reciprocal RMS.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0920*/                   FMUL R9, R19, R19 ;
        /*0930*/                   FMUL R37, R2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0940*/                   FFMA R11, R16, R11, R7 ;
        /*0950*/                   F2F.BF16.F32 R0, R0 ;
        /*0960*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0970*/                   FFMA R9, R24, R24, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0980*/                   F2F.BF16.F32 R18, R18 ;
        /*0990*/                   F2F.BF16.F32 R21, R21 ;
        /*09a0*/                   F2F.BF16.F32 R15, R5 ;
        /*09b0*/                   F2F.BF16.F32 R22, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*09c0*/                   SHF.L.U32 R5, R6, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09d0*/                   FFMA R6, R4, R4, R37 ;
        /*09e0*/                   FADD R7, R9, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*09f0*/                   F2F.BF16.F32 R13, R13 ;
        /*0a00*/                   FFMA R6, R16, R5, R10 ;
        /*0a10*/                   PRMT R11, R35, 0x5410, R20 ;
        /*0a20*/                   F2F.BF16.F32 R32, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0a30*/                   SHF.L.U32 R5, R0, 0x10, RZ ;
        /*0a40*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0a50*/                   PRMT R9, R27, 0x5410, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0a60*/                   IMAD.WIDE.U32 R30, R17, 0x2, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0a70*/                   PRMT R10, R26, 0x5410, R21 ;
        /*0a80*/                   F2F.BF16.F32 R35, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0a90*/                   SHF.L.U32 R21, R21, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0aa0*/                   FMUL R0, R20, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0ab0*/                   IMAD.U32 R16, R12, 0x10000, RZ ;
        /*0ac0*/                   SHF.L.U32 R26, R22, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0ad0*/                   F2F.BF16.F32 R33, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0ae0*/                   SHF.L.U32 R28, R13, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0af0*/                   F2F.BF16.F32 R14, R14 ;
        /*0b00*/                   PRMT R8, R3, 0x5410, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0b10*/                   FMUL R3, R5, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0b20*/                   SHF.L.U32 R18, R18, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0b30*/                   STG.E.128 desc[UR4][R30.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0b40*/                   SHF.L.U32 R6, R32, 0x10, RZ ;
        /*0b50*/                   SHF.L.U32 R27, R33, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0b60*/                   FFMA R8, R18, R18, R3 ;
        /*0b70*/                   FFMA R11, R21, R21, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0b80*/                   FMUL R3, R16, R16 ;
        /*0b90*/                   FMUL R9, R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0ba0*/                   SHF.L.U32 R0, R15, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0bb0*/                   FADD R8, R8, R11 ;
        /*0bc0*/                   FFMA R10, R28, R28, R3 ;
        /*0bd0*/                   FFMA R9, R6, R6, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0be0*/                   IMAD.U32 R3, R35, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0bf0*/                   FADD R8, R7, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0c00*/                   SHF.L.U32 R7, R14, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0c10*/                   FADD R9, R10, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0c20*/                   FMUL R34, R3, R3 ;
        /*0c30*/                   FMUL R10, R0, R0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0c40*/                   FFMA R11, R27, R27, R34 ;
        /*0c50*/                   FFMA R10, R7, R7, R10 ;
        /*0c60*/                   FADD R10, R10, R11 ;
        /*0c70*/                   SHFL.BFLY PT, R11, R8, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0c80*/                   FADD R9, R9, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0c90*/                   SHFL.BFLY PT, R34, R9, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0ca0*/                   FADD R11, R8, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0cb0*/                   SHFL.BFLY PT, R10, R11, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0cc0*/                   FADD R34, R9, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0cd0*/                   SHFL.BFLY PT, R36, R34, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0ce0*/                   FADD R10, R11, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0cf0*/                   SHFL.BFLY PT, R37, R10, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0d00*/                   FADD R36, R34, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d10*/                   SHFL.BFLY PT, R9, R36, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0d20*/                   FADD R8, R10, R37 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d30*/                   SHFL.BFLY PT, R37, R8, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0d40*/                   FADD R9, R36, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d50*/                   SHFL.BFLY PT, R34, R9, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0d60*/                   FADD R36, R8, R37 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d70*/                   S2R R37, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0d80*/                   PRMT R8, R13, 0x5410, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0d90*/                   FADD R34, R9, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0da0*/                   SHFL.BFLY PT, R14, R36, 0x1, 0x1f ;
        /*0db0*/                   SHFL.BFLY PT, R13, R34, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0dc0*/                   PRMT R9, R12, 0x5410, R15 ;
        /*0dd0*/                   PRMT R11, R22, 0x5410, R35 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0de0*/                   MOV R22, 0x400 ;
        /*0df0*/                   SHF.R.U32.HI R12, RZ, 0x1, R23 ;
        /*0e00*/                   LOP3.LUT R15, R12, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0e10*/                   PRMT R10, R32, 0x5410, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e20*/                   LEA R22, R37, R22, 0x18 ;
        /*0e30*/                   IADD3 R32, PT, PT, R15, R22, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0e40*/                   FADD R13, R34, R13 ;
        /*0e50*/                   FADD R12, R36, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e60*/                   LEA.HI R34, R29, R32, RZ, 0x1d ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0e70*/                   STG.E.128 desc[UR4][R30.64+0x800], R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e80*/                   LOP3.LUT R23, R23, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 595
        /*0e90*/                   LDC.64 R32, c[0x0][0x398] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0ea0*/                   STS.64 [R34], R12 ;
        /*0eb0*/                   IMAD R14, R23, 0x10, R22 ;
        /*0ec0*/                   LEA.HI R14, R29.reuse, R14, RZ, 0x1d ;
        /*0ed0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0ee0*/                   LDS.64 R14, [R14] ;
        /*0ef0*/                   LEA.HI R29, R29, R22, RZ, 0x1c ;
        /*0f00*/                   SHFL.BFLY PT, R35, R14, 0x1, 0x1f ;
        /*0f10*/                   SHFL.BFLY PT, R36, R15, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0f20*/                   FADD R35, R14, R35 ;
        /*0f30*/                   FADD R36, R15, R36 ;
        /*0f40*/                   FADD R35, R35, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 595
        /*0f60*/                   IMAD.WIDE.U32 R32, R17, 0x2, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f70*/                   STS [R29], R35 ;
        /*0f80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	// Store the normalized stream for the next layer.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0f90*/                   LDG.E.128 R8, desc[UR4][R32.64] ;
        /*0fa0*/                   LDG.E.128 R12, desc[UR4][R32.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0fb0*/                   LEA R34, R23, R22, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*0fc0*/                   LDC.64 R22, c[0x0][0x3a8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0fd0*/                   LDS R34, [R34] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*0fe0*/                   MOV R36, 0x3a000000 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0ff0*/                   SHFL.BFLY PT, R31, R34, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1000*/                   FADD R31, R34, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*1010*/                   FFMA R36, R31, R36, 9.9999999747524270788e-07 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*1020*/                   IMAD.WIDE.U32 R30, R25, UR15, RZ ;
        /*1030*/                   IMAD R25, R25, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*1040*/                   MUFU.RSQ R29, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*1050*/                   LEA R22, P0, R30, R22, 0x1 ;
        /*1060*/                   IADD3 R25, PT, PT, R31, R25, RZ ;
        /*1070*/                   LEA.HI.X R23, R30, R23, R25, 0x1, P0 ;
        /*1080*/                   IMAD.WIDE.U32 R22, R17, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 596
        /*1090*/                   FMUL R24, R24, R29.reuse ;
        /*10a0*/                   FMUL R18, R18, R29.reuse ;
        /*10b0*/                   FMUL R19, R19, R29.reuse ;
        /*10c0*/                   FMUL R5, R5, R29.reuse ;
        /*10d0*/                   FMUL R4, R4, R29.reuse ;
        /*10e0*/                   FMUL R21, R21, R29.reuse ;
        /*10f0*/                   FMUL R2, R2, R29.reuse ;
        /*1100*/                   FMUL R20, R20, R29.reuse ;
        /*1110*/                   FMUL R28, R28, R29.reuse ;
        /*1120*/                   FMUL R7, R7, R29.reuse ;
        /*1130*/                   FMUL R16, R16, R29.reuse ;
        /*1140*/                   FMUL R0, R0, R29.reuse ;
        /*1150*/                   FMUL R6, R6, R29.reuse ;
        /*1160*/                   FMUL R27, R27, R29.reuse ;
        /*1170*/                   FMUL R26, R26, R29.reuse ;
        /*1180*/                   FMUL R3, R3, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*1190*/                   PRMT R17, R8.reuse, 0x7632, R17 ;
        /*11a0*/                   IMAD.U32 R25, R8, 0x10000, RZ ;
        /*11b0*/                   PRMT R8, R9, 0x7632, R8 ;
        /*11c0*/                   PRMT R31, R11.reuse, 0x7632, R31 ;
        /*11d0*/                   IMAD.U32 R11, R11, 0x10000, RZ ;
        /*11e0*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
        /*11f0*/                   SHF.L.U32 R30, R9, 0x10, RZ ;
        /*1200*/                   PRMT R29, R10.reuse, 0x7632, R29 ;
        /*1210*/                   SHF.L.U32 R9, R10, 0x10, RZ ;
        /*1220*/                   FFMA R8, R5, R8, R5 ;
        /*1230*/                   FFMA R11, R2, R11, R2 ;
        /*1240*/                   FFMA R24, R24, R25, R24 ;
        /*1250*/                   SHF.L.U32 R10, R29, 0x10, RZ ;
        /*1260*/                   IMAD.U32 R5, R12.reuse, 0x10000, RZ ;
        /*1270*/                   PRMT R2, R12, 0x7632, R2 ;
        /*1280*/                   FFMA R9, R4, R9, R4 ;
        /*1290*/                   PRMT R12, R14, 0x7632, R12 ;
        /*12a0*/                   SHF.L.U32 R25, R14, 0x10, RZ ;
        /*12b0*/                   PRMT R4, R13, 0x7632, R4 ;
        /*12c0*/                   PRMT R14, R15, 0x7632, R14 ;
        /*12d0*/                   FFMA R10, R21, R10, R21 ;
        /*12e0*/                   FFMA R28, R28, R5, R28 ;
        /*12f0*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
        /*1300*/                   IMAD.U32 R15, R15, 0x10000, RZ ;
        /*1310*/                   SHF.L.U32 R31, R31, 0x10, RZ ;
        /*1320*/                   SHF.L.U32 R21, R13, 0x10, RZ ;
        /*1330*/                   SHF.L.U32 R2, R2, 0x10, RZ ;
        /*1340*/                   SHF.L.U32 R5, R4, 0x10, RZ ;
        /*1350*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
        /*1360*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
        /*1370*/                   FFMA R17, R18, R17, R18 ;
        /*1380*/                   FFMA R19, R19, R30, R19 ;
        /*1390*/                   FFMA R20, R20, R31, R20 ;
        /*13a0*/                   FFMA R13, R7, R2, R7 ;
        /*13b0*/                   FFMA R21, R16, R21, R16 ;
        /*13c0*/                   FFMA R0, R0, R5, R0 ;
        /*13d0*/                   FFMA R25, R6, R25, R6 ;
        /*13e0*/                   FFMA R12, R27, R12, R27 ;
        /*13f0*/                   FFMA R15, R26, R15, R26 ;
        /*1400*/                   FFMA R14, R3, R14, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*1410*/                   F2FP.BF16.F32.PACK_AB R4, R17, R24 ;
        /*1420*/                   F2FP.BF16.F32.PACK_AB R5, R8, R19 ;
        /*1430*/                   F2FP.BF16.F32.PACK_AB R6, R10, R9 ;
        /*1440*/                   F2FP.BF16.F32.PACK_AB R7, R20, R11 ;
        /*1450*/                   F2FP.BF16.F32.PACK_AB R28, R13, R28 ;
        /*1460*/                   F2FP.BF16.F32.PACK_AB R29, R0, R21 ;
        /*1470*/                   F2FP.BF16.F32.PACK_AB R30, R12, R25 ;
        /*1480*/                   F2FP.BF16.F32.PACK_AB R31, R14, R15 ;
        /*1490*/                   STG.E.128 desc[UR4][R22.64], R4 ;
        /*14a0*/                   STG.E.128 desc[UR4][R22.64+0x800], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 517
        /*14b0*/                   EXIT ;
.L_x_0:
        /*14c0*/                   BRA `(.L_x_0);
        /*14d0*/                   NOP;
        /*14e0*/                   NOP;
        /*14f0*/                   NOP;
        /*1500*/                   NOP;
        /*1510*/                   NOP;
        /*1520*/                   NOP;
        /*1530*/                   NOP;
        /*1540*/                   NOP;
        /*1550*/                   NOP;
        /*1560*/                   NOP;
        /*1570*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
