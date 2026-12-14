// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_hc_combine_norm_kernel/6d3d105c.ptx
// PTX SHA-256 fffcdeceed218df3fc1496b6424bbb23b35379ba022b1625d81c26357b55a54e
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
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0020*/                   LDCU.128 UR12, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 557
        /*0030*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 543
        /*0040*/                   S2R R28, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 557
        /*0050*/                   LDCU UR11, c[0x0][0x3d0] ;
        /*0060*/                   LDCU.64 UR4, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0070*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR12 ;
        /*0080*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*0090*/                   USHF.R.S32.HI UR8, URZ, 0x1f, UR14 ;
        /*00a0*/                   USHF.R.S32.HI UR9, URZ, 0x1f, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 557
        /*00b0*/                   USHF.R.S32.HI UR10, URZ, 0x1f, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*00c0*/                   SHF.L.U32 R17, R0.reuse, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 546
        /*00d0*/                   LOP3.LUT R3, R0, 0x3, RZ, 0xc0, !PT ;
	// One CTA per token and stream. More than one CTA consumes the same block result.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 545
        /*00e0*/                   LOP3.LUT R30, R28, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*00f0*/                   LOP3.LUT R17, R17, 0x3f8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 544
        /*0100*/                   SHF.R.U32.HI R28, RZ, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 549
        /*0110*/                   LOP3.LUT R0, R0, 0x40, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 551
        /*0120*/                   LEA R2, R30, R17, 0xb ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*0130*/                   LDC.64 R10, c[0x0][0x390] ;
        /*0140*/                   IMAD.WIDE.U32 R4, R28, UR14, RZ ;
        /*0150*/                   IMAD R7, R28, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 575
        /*0160*/                   LDC.64 R12, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*0170*/                   IADD3 R8, PT, PT, R5, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 559
        /*0180*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*0190*/                   LEA R6, P0, R4, R10, 0x1 ;
	// Load the stream residual and the shared block tile. Optional MoE data are read in this phase.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*01a0*/                   LDC.64 R18, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*01b0*/                   LEA.HI.X R8, R4, R11, R8, 0x1, P0 ;
        /*01c0*/                   LEA R4, P0, R3, R6, 0x1 ;
        /*01d0*/                   LDC.64 R20, c[0x0][0x398] ;
        /*01e0*/                   LEA.HI.X R5, R3, R8, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 575
        /*01f0*/                   LEA R12, P0, R28, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 565
        /*0200*/                   LDG.E.U16 R3, desc[UR4][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 575
        /*0210*/                   LEA.HI.X R13, R28.reuse, R13, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0220*/                   IMAD R9, R28.reuse, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0230*/                   LDC.64 R32, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 576
        /*0240*/                   LDG.E.U16 R29, desc[UR4][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0250*/                   IMAD.WIDE.U32 R6, R28, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 573
        /*0260*/                   IMAD.WIDE.U32 R10, R28, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*0270*/                   LEA R8, P0, R6, R18, 0x1 ;
	// Store the rounded combined residual. The normalization uses that same rounded value in registers.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0280*/                   LDC.64 R34, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 573
        /*0290*/                   IMAD R15, R28, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*02a0*/                   IMAD.IADD R7, R7, 0x1, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 573
        /*02b0*/                   LEA R4, P1, R10, R20, 0x1 ;
        /*02c0*/                   IADD3 R5, PT, PT, R11, R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*02d0*/                   LEA.HI.X R9, R6, R19, R7, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 573
        /*02e0*/                   LEA.HI.X R5, R10, R21, R5, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 567
        /*02f0*/                   IMAD.WIDE.U32 R8, R17, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 573
        /*0300*/                   IMAD.WIDE.U32 R16, R17, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 569
        /*0310*/                   LDG.E.128 R24, desc[UR4][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 575
        /*0320*/                   LDG.E.128 R12, desc[UR4][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0330*/                   IMAD.WIDE.U32 R4, R28, UR13, RZ ;
        /*0340*/                   IMAD R7, R28, UR7, RZ ;
        /*0350*/                   LEA R32, P0, R4.reuse, R32, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 569
        /*0360*/                   LDG.E.128 R8, desc[UR4][R8.64+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 559
        /*0370*/                   LDCU UR7, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*0380*/                   IADD3 R5, PT, PT, R5, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 575
        /*0390*/                   LDG.E.128 R16, desc[UR4][R16.64+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 563
        /*03a0*/                   LEA.HI.X R33, R4, R33, R5, 0x1, P0 ;
        /*03b0*/                   IMAD.WIDE.U32 R32, R2, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 566
        /*03c0*/                   LDG.E.128 R20, desc[UR4][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*03d0*/                   IMAD R7, R28.reuse, UR10, RZ ;
        /*03e0*/                   IMAD.WIDE.U32 R4, R28, UR11, RZ ;
        /*03f0*/                   IADD3 R5, PT, PT, R5, R7, RZ ;
        /*0400*/                   LEA R34, P0, R4, R34, 0x1 ;
        /*0410*/                   LEA.HI.X R35, R4, R35, R5, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 566
        /*0420*/                   LDG.E.128 R4, desc[UR4][R32.64+0x800] ;
	// Compute injection sigmoids and select the value for this stream.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 579
        /*0430*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
        /*0440*/                   FMUL R3, R3, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0450*/                   FMUL R36, R3, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 576
        /*0460*/                   SHF.L.U32 R29, R29, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0470*/                   FSETP.GEU.AND P2, PT, R36, -126, PT ;
        /*0480*/                   FMUL R29, R29, -1.4426950216293334961 ;
        /*0490*/                   FSETP.GEU.AND P1, PT, R29, -126, PT ;
        /*04a0*/              @!P2 FMUL R36, R36, 0.5 ;
        /*04b0*/                   MUFU.EX2 R37, R36 ;
        /*04c0*/              @!P1 FMUL R29, R29, 0.5 ;
        /*04d0*/                   MUFU.EX2 R31, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 546
        /*04e0*/                   S2R R3, SR_TID.X ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*04f0*/              @!P2 FMUL R37, R37, R37 ;
        /*0500*/                   FADD R37, R37, 1 ;
        /*0510*/              @!P1 FMUL R31, R31, R31 ;
        /*0520*/                   FSETP.GT.AND P2, PT, R37, 8.50705917302346158658e+37, PT ;
        /*0530*/                   FADD R31, R31, 1 ;
        /*0540*/                   FSETP.GT.AND P1, PT, R31, 8.50705917302346158658e+37, PT ;
        /*0550*/               @P2 FMUL R37, R37, 0.25 ;
        /*0560*/                   HFMA2 R29, -RZ, RZ, 1.625, 0 ;
        /*0570*/                   MUFU.RCP R37, R37 ;
        /*0580*/               @P1 FMUL R31, R31, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 546
        /*0590*/                   LOP3.LUT R33, R3, 0x3, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*05a0*/                   MUFU.RCP R32, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*05b0*/                   ISETP.NE.U32.AND P0, PT, R33, R30, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*05c0*/                   FSEL R30, R29.reuse, 1, P2 ;
        /*05d0*/                   FSEL R29, R29, 1, P1 ;
        /*05e0*/                   FMUL R30, R37, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 579
        /*05f0*/                   FADD R30, R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0600*/                   IMAD.U32 R33, R12, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0610*/                   FMUL R32, R32, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0620*/                   SHF.L.U32 R29, R24, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 580
        /*0630*/                   FSEL R30, R30, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0640*/                   FFMA R29, R32, R33, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0650*/                   SHFL.BFLY PT, R33, R30, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0660*/                   PRMT R24, R24, 0x7632, R24 ;
        /*0670*/                   PRMT R12, R12, 0x7632, R12 ;
        /*0680*/                   SHF.L.U32 R31, R24, 0x10, RZ ;
        /*0690*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
        /*06a0*/                   FFMA R31, R32, R12, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*06b0*/                   FADD R12, R30, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*06c0*/                   SHFL.BFLY PT, R37, R12, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*06d0*/                   SHF.L.U32 R33, R25, 0x10, RZ ;
        /*06e0*/                   IMAD.U32 R24, R13, 0x10000, RZ ;
        /*06f0*/                   PRMT R25, R25, 0x7632, R25 ;
        /*0700*/                   FFMA R33, R32, R24, R33 ;
        /*0710*/                   PRMT R24, R13, 0x7632, R24 ;
        /*0720*/                   SHF.L.U32 R13, R25, 0x10, RZ ;
        /*0730*/                   SHF.L.U32 R24, R24, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0740*/                   SHF.L.U32 R25, R20.reuse, 0x10, RZ ;
        /*0750*/                   PRMT R20, R20, 0x7632, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0760*/                   FFMA R13, R32, R24, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0770*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0780*/                   FADD R24, R12, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0790*/                   PRMT R12, R14, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*07a0*/                   FFMA R29, R24, R29, R25.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*07b0*/                   PRMT R25, R26, 0x7632, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*07c0*/                   FFMA R30, R24, R31, R20 ;
        /*07d0*/                   SHF.L.U32 R31, R21, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*07e0*/                   SHF.L.U32 R25, R25, 0x10, RZ ;
        /*07f0*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0800*/                   PRMT R21, R21, 0x7632, R21 ;
        /*0810*/                   FFMA R20, R24, R33, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0820*/                   SHF.L.U32 R31, R27, 0x10, RZ ;
        /*0830*/                   FFMA R25, R32, R12, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0840*/                   SHF.L.U32 R21, R21, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0850*/                   IMAD.U32 R12, R15, 0x10000, RZ ;
        /*0860*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
        /*0870*/                   IMAD.U32 R37, R26, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0880*/                   FFMA R21, R24, R13, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0890*/                   FFMA R13, R32.reuse, R12, R31 ;
        /*08a0*/                   FFMA R37, R32, R14, R37 ;
        /*08b0*/                   PRMT R27, R27, 0x7632, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*08c0*/                   PRMT R12, R22.reuse, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*08d0*/                   PRMT R14, R15, 0x7632, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*08e0*/                   SHF.L.U32 R15, R22, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*08f0*/                   SHF.L.U32 R31, R27, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0900*/                   IMAD.U32 R27, R12, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0910*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0920*/                   PRMT R12, R23.reuse, 0x7632, R12 ;
        /*0930*/                   FFMA R22, R24.reuse, R37, R15 ;
        /*0940*/                   FFMA R27, R24, R25, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0950*/                   FFMA R15, R32, R14, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0960*/                   SHF.L.U32 R23, R23, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0970*/                   IMAD.U32 R26, R16, 0x10000, RZ ;
        /*0980*/                   SHF.L.U32 R25, R8, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0990*/                   SHF.L.U32 R14, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*09a0*/                   PRMT R8, R8, 0x7632, R8 ;
        /*09b0*/                   PRMT R16, R16, 0x7632, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*09c0*/                   FFMA R12, R24, R13, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*09d0*/                   SHF.L.U32 R31, R8, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*09e0*/                   FFMA R13, R24, R15, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*09f0*/                   SHF.L.U32 R23, R9, 0x10, RZ ;
        /*0a00*/                   IMAD.U32 R8, R16, 0x10000, RZ ;
        /*0a10*/                   SHF.L.U32 R14, R17, 0x10, RZ ;
        /*0a20*/                   FFMA R25, R32, R26, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0a30*/                   SHF.L.U32 R33, R4, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0a40*/                   FFMA R31, R32.reuse, R8, R31 ;
        /*0a50*/                   PRMT R9, R9, 0x7632, R9 ;
        /*0a60*/                   FFMA R23, R32, R14, R23 ;
        /*0a70*/                   PRMT R8, R17, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0a80*/                   PRMT R4, R4, 0x7632, R4 ;
        /*0a90*/                   F2F.BF16.F32 R15, R27 ;
        /*0aa0*/                   FFMA R14, R24, R25, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0ab0*/                   SHF.L.U32 R25, R10, 0x10, RZ ;
        /*0ac0*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0ad0*/                   PRMT R10, R5, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0ae0*/                   SHF.L.U32 R27, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0af0*/                   SHF.L.U32 R9, R4, 0x10, RZ ;
        /*0b00*/                   F2F.BF16.F32 R20, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0b10*/                   SHF.L.U32 R26, R18, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0b20*/                   SHF.L.U32 R33, R5, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0b30*/                   FFMA R27, R32, R8, R27 ;
        /*0b40*/                   PRMT R18, R10, 0x7632, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0b50*/                   FFMA R31, R24, R31, R9 ;
        /*0b60*/                   F2F.BF16.F32 R16, R12 ;
        /*0b70*/                   PRMT R8, R7.reuse, 0x7632, R8 ;
        /*0b80*/                   SHF.L.U32 R9, R7, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0b90*/                   FFMA R25, R32, R26, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0ba0*/                   SHF.L.U32 R7, R10, 0x10, RZ ;
        /*0bb0*/                   IMAD.U32 R5, R6.reuse, 0x10000, RZ ;
        /*0bc0*/                   PRMT R4, R6, 0x7632, R4 ;
        /*0bd0*/                   F2F.BF16.F32 R22, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0be0*/                   PRMT R10, R18, 0x7632, R10 ;
        /*0bf0*/                   PRMT R6, R11, 0x7632, R6 ;
        /*0c00*/                   PRMT R26, R19, 0x7632, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0c10*/                   F2F.BF16.F32 R12, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0c20*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
        /*0c30*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0c40*/                   F2F.BF16.F32 R29, R29 ;
        /*0c50*/                   FFMA R14, R24, R23, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0c60*/                   IMAD.U32 R23, R18, 0x10000, RZ ;
        /*0c70*/                   SHF.L.U32 R18, R19, 0x10, RZ ;
        /*0c80*/                   IMAD.U32 R26, R26, 0x10000, RZ ;
        /*0c90*/                   SHF.L.U32 R19, R6, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0ca0*/                   FFMA R25, R24, R25, R5 ;
        /*0cb0*/                   F2F.BF16.F32 R17, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0cc0*/                   FFMA R11, R32, R18, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0cd0*/                   SHF.L.U32 R5, R4, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0ce0*/                   FFMA R23, R32, R10, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0cf0*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
        /*0d00*/                   F2F.BF16.F32 R21, R21 ;
        /*0d10*/                   FFMA R7, R24, R27, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 577
        /*0d20*/                   FFMA R19, R32, R26, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0d30*/                   SHF.L.U32 R6, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0d40*/                   FFMA R9, R24, R11, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0d50*/                   SHF.L.U32 R4, R16, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0d60*/                   F2F.BF16.F32 R30, R30 ;
        /*0d70*/                   FFMA R32, R24, R23, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0d80*/                   SHF.L.U32 R5, R22, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0d90*/                   FFMA R33, R24, R19, R8 ;
	// Reduce the whole stream and compute its reciprocal RMS.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0da0*/                   FMUL R10, R6, R6 ;
        /*0db0*/                   FMUL R18, R4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0dc0*/                   F2F.BF16.F32 R13, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0dd0*/                   FFMA R23, R5, R5, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0de0*/                   PRMT R11, R16, 0x5410, R17 ;
        /*0df0*/                   F2F.BF16.F32 R14, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0e00*/                   SHF.L.U32 R16, R21, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0e10*/                   F2F.BF16.F32 R31, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0e20*/                   IMAD.U32 R17, R17, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0e30*/                   F2F.BF16.F32 R24, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0e40*/                   IMAD.U32 R7, R29, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e50*/                   FFMA R10, R7, R7, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0e60*/                   F2F.BF16.F32 R25, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e70*/                   FADD R23, R10, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0e80*/                   IMAD.WIDE.U32 R34, R2, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0e90*/                   PRMT R8, R29, 0x5410, R30 ;
        /*0ea0*/                   PRMT R9, R20, 0x5410, R21 ;
        /*0eb0*/                   PRMT R10, R22, 0x5410, R15 ;
        /*0ec0*/                   F2F.BF16.F32 R33, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0ed0*/                   SHF.L.U32 R30, R30, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0ee0*/                   FMUL R27, R17, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0ef0*/                   SHF.L.U32 R18, R15, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0f00*/                   FMUL R15, R16, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*0f10*/                   STG.E.128 desc[UR4][R34.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0f20*/                   IMAD.U32 R20, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*0f30*/                   F2F.BF16.F32 R32, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0f40*/                   SHF.L.U32 R21, R24, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f50*/                   FFMA R15, R30, R30, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0f60*/                   SHF.L.U32 R19, R12, 0x10, RZ ;
        /*0f70*/                   SHF.L.U32 R22, R25, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f80*/                   FFMA R10, R18, R18, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*0f90*/                   FMUL R8, R20, R20 ;
        /*0fa0*/                   FMUL R9, R21, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0fb0*/                   FADD R10, R15, R10 ;
        /*0fc0*/                   FFMA R11, R19, R19, R8 ;
        /*0fd0*/                   FFMA R36, R22, R22, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0fe0*/                   FADD R8, R23, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*0ff0*/                   SHF.L.U32 R23, R33, 0x10, RZ ;
        /*1000*/                   IMAD.U32 R26, R31, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1010*/                   FADD R9, R11, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 588
        /*1020*/                   SHF.L.U32 R27, R13, 0x10, RZ ;
        /*1030*/                   SHF.L.U32 R29, R32, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 589
        /*1040*/                   FMUL R36, R23, R23 ;
        /*1050*/                   FMUL R10, R26, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1060*/                   FFMA R11, R29, R29, R36 ;
        /*1070*/                   FFMA R10, R27, R27, R10 ;
        /*1080*/                   FADD R10, R10, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1090*/                   FADD R9, R9, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*10a0*/                   SHFL.BFLY PT, R11, R8, 0x10, 0x1f ;
        /*10b0*/                   SHFL.BFLY PT, R36, R9, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*10c0*/                   FADD R11, R8, R11 ;
        /*10d0*/                   FADD R36, R9, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*10e0*/                   SHFL.BFLY PT, R10, R11, 0x8, 0x1f ;
        /*10f0*/                   SHFL.BFLY PT, R37, R36, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1100*/                   FADD R10, R11, R10 ;
        /*1110*/                   FADD R37, R36, R37 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1120*/                   SHFL.BFLY PT, R15, R10, 0x4, 0x1f ;
        /*1130*/                   SHFL.BFLY PT, R36, R37, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1140*/                   FADD R8, R10, R15 ;
        /*1150*/                   FADD R9, R37, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1160*/                   SHFL.BFLY PT, R15, R8, 0x2, 0x1f ;
        /*1170*/                   SHFL.BFLY PT, R10, R9, 0x2, 0x1f ;
        /*1180*/                   S2R R37, SR_CgaCtaId ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1190*/                   FADD R36, R8, R15 ;
        /*11a0*/                   FADD R15, R9, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*11b0*/                   PRMT R8, R12, 0x5410, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*11c0*/                   SHFL.BFLY PT, R12, R36, 0x1, 0x1f ;
        /*11d0*/                   SHFL.BFLY PT, R13, R15, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*11e0*/                   PRMT R9, R14, 0x5410, R31 ;
        /*11f0*/                   PRMT R11, R24, 0x5410, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1200*/                   MOV R24, 0x400 ;
        /*1210*/                   SHF.R.U32.HI R14, RZ, 0x1, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 583
        /*1220*/                   PRMT R10, R25, 0x5410, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1230*/                   LEA R25, R37, R24, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 595
        /*1240*/                   LDC.64 R32, c[0x0][0x3a8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1250*/                   LOP3.LUT R14, R14, 0x10, RZ, 0xc0, !PT ;
        /*1260*/                   LOP3.LUT R24, R3, 0x1, RZ, 0xc0, !PT ;
        /*1270*/                   IADD3 R3, PT, PT, R14, R25, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1280*/                   FADD R12, R36, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1290*/                   LEA.HI R3, R0, R3, RZ, 0x1d ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*12a0*/                   FADD R13, R15, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 586
        /*12b0*/                   STG.E.128 desc[UR4][R34.64+0x800], R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*12c0*/                   STS.64 [R3], R12 ;
        /*12d0*/                   IMAD R31, R24, 0x10, R25 ;
        /*12e0*/                   LEA.HI R14, R0.reuse, R31, RZ, 0x1d ;
        /*12f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1300*/                   LDS.64 R14, [R14] ;
        /*1310*/                   LEA.HI R0, R0, R25, RZ, 0x1c ;
        /*1320*/                   SHFL.BFLY PT, R31, R14, 0x1, 0x1f ;
        /*1330*/                   SHFL.BFLY PT, R36, R15, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1340*/                   FADD R31, R14, R31 ;
        /*1350*/                   FADD R36, R15, R36 ;
        /*1360*/                   FADD R31, R31, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1370*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 595
        /*1380*/                   IMAD.WIDE.U32 R32, R2, 0x2, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1390*/                   STS [R0], R31 ;
        /*13a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	// Store the normalized stream for the next layer.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*13b0*/                   LDG.E.128 R8, desc[UR4][R32.64] ;
        /*13c0*/                   LDG.E.128 R12, desc[UR4][R32.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*13d0*/                   LEA R3, R24, R25, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*13e0*/                   LDC.64 R24, c[0x0][0x3b8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*13f0*/                   LDS R3, [R3] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*1400*/                   MOV R35, 0x3a000000 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 559
        /*1410*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*1420*/                   IMAD.WIDE.U32 R32, R28.reuse, UR7, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1430*/                   SHFL.BFLY PT, R34, R3, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*1440*/                   IMAD R31, R28, UR6, RZ ;
        /*1450*/                   LEA R24, P0, R32, R24, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1460*/                   FADD R34, R3, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*1470*/                   FFMA R0, R34, R35, 9.9999999747524270788e-07 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*1480*/                   IADD3 R3, PT, PT, R33, R31, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 590
        /*1490*/                   MUFU.RSQ R0, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*14a0*/                   LEA.HI.X R25, R32, R25, R3, 0x1, P0 ;
        /*14b0*/                   IMAD.WIDE.U32 R24, R2, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 596
        /*14c0*/                   FMUL R7, R7, R0.reuse ;
        /*14d0*/                   FMUL R30, R30, R0.reuse ;
        /*14e0*/                   FMUL R6, R6, R0.reuse ;
        /*14f0*/                   FMUL R16, R16, R0.reuse ;
        /*1500*/                   FMUL R5, R5, R0.reuse ;
        /*1510*/                   FMUL R18, R18, R0.reuse ;
        /*1520*/                   FMUL R4, R4, R0.reuse ;
        /*1530*/                   FMUL R17, R17, R0.reuse ;
        /*1540*/                   FMUL R19, R19, R0.reuse ;
        /*1550*/                   FMUL R27, R27, R0.reuse ;
        /*1560*/                   FMUL R20, R20, R0.reuse ;
        /*1570*/                   FMUL R26, R26, R0.reuse ;
        /*1580*/                   FMUL R22, R22, R0.reuse ;
        /*1590*/                   FMUL R29, R29, R0.reuse ;
        /*15a0*/                   FMUL R21, R21, R0.reuse ;
        /*15b0*/                   FMUL R0, R23, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 597
        /*15c0*/                   PRMT R2, R8, 0x7632, R2 ;
        /*15d0*/                   PRMT R23, R9, 0x7632, R23 ;
        /*15e0*/                   SHF.L.U32 R3, R2, 0x10, RZ ;
        /*15f0*/                   PRMT R2, R11, 0x7632, R2 ;
        /*1600*/                   PRMT R28, R10, 0x7632, R28 ;
        /*1610*/                   SHF.L.U32 R23, R23, 0x10, RZ ;
        /*1620*/                   SHF.L.U32 R2, R2, 0x10, RZ ;
        /*1630*/                   IMAD.U32 R11, R11, 0x10000, RZ ;
        /*1640*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
        /*1650*/                   FFMA R30, R30, R3, R30 ;
        /*1660*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
        /*1670*/                   FFMA R3, R16, R23, R16 ;
        /*1680*/                   SHF.L.U32 R31, R28, 0x10, RZ ;
        /*1690*/                   FFMA R2, R17, R2, R17 ;
        /*16a0*/                   FFMA R10, R5, R10, R5 ;
        /*16b0*/                   FFMA R11, R4, R11, R4 ;
        /*16c0*/                   PRMT R16, R14, 0x7632, R16 ;
        /*16d0*/                   SHF.L.U32 R17, R14, 0x10, RZ ;
        /*16e0*/                   FFMA R6, R6, R9, R6 ;
        /*16f0*/                   PRMT R4, R12, 0x7632, R4 ;
        /*1700*/                   PRMT R5, R13, 0x7632, R5 ;
        /*1710*/                   PRMT R14, R15, 0x7632, R14 ;
        /*1720*/                   FFMA R9, R18, R31, R18 ;
        /*1730*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
        /*1740*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
        /*1750*/                   IMAD.U32 R18, R15, 0x10000, RZ ;
        /*1760*/                   SHF.L.U32 R4, R4, 0x10, RZ ;
        /*1770*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*1780*/                   SHF.L.U32 R5, R5, 0x10, RZ ;
        /*1790*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
        /*17a0*/                   SHF.L.U32 R15, R14, 0x10, RZ ;
        /*17b0*/                   FFMA R7, R7, R8, R7 ;
        /*17c0*/                   FFMA R19, R19, R12, R19 ;
        /*17d0*/                   FFMA R8, R27, R4, R27 ;
        /*17e0*/                   FFMA R13, R20, R13, R20 ;
        /*17f0*/                   FFMA R26, R26, R5, R26 ;
        /*1800*/                   FFMA R17, R22, R17, R22 ;
        /*1810*/                   FFMA R16, R29, R16, R29 ;
        /*1820*/                   FFMA R18, R21, R18, R21 ;
        /*1830*/                   FFMA R15, R0, R15, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 598
        /*1840*/                   F2FP.BF16.F32.PACK_AB R4, R30, R7 ;
        /*1850*/                   F2FP.BF16.F32.PACK_AB R5, R3, R6 ;
        /*1860*/                   F2FP.BF16.F32.PACK_AB R6, R9, R10 ;
        /*1870*/                   F2FP.BF16.F32.PACK_AB R7, R2, R11 ;
        /*1880*/                   F2FP.BF16.F32.PACK_AB R8, R8, R19 ;
        /*1890*/                   F2FP.BF16.F32.PACK_AB R9, R26, R13 ;
        /*18a0*/                   F2FP.BF16.F32.PACK_AB R10, R16, R17 ;
        /*18b0*/                   F2FP.BF16.F32.PACK_AB R11, R15, R18 ;
        /*18c0*/                   STG.E.128 desc[UR4][R24.64], R4 ;
        /*18d0*/                   STG.E.128 desc[UR4][R24.64+0x800], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 517
        /*18e0*/                   EXIT ;
.L_x_0:
        /*18f0*/                   BRA `(.L_x_0);
        /*1900*/                   NOP;
        /*1910*/                   NOP;
        /*1920*/                   NOP;
        /*1930*/                   NOP;
        /*1940*/                   NOP;
        /*1950*/                   NOP;
        /*1960*/                   NOP;
        /*1970*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
