// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/f629c37f.ptx
// PTX SHA-256 e5e72c8dfdb7d04b1e70acc950991271afab1347f403dd0c7f8f0f77d0fff330
// Resources are 86 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 10752 dynamic shared bytes/CTA at launch.
// Scores visible compressed keys for uniformly sized decode or verification queries with a paged QK dot, ReLU and head reduction. A separate top-k kernel reads the FP32 logits.
//
// Source phases
//   L55  Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
//   L73  Load a query tile padded to powers of two in query rows and heads.
//   L82  Loop over one or more live key tiles, reusing Q within the CTA.
//   L85  Map columns through the logical page and physical page table before reading key rows.
//   L101  Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
//   L102  Apply the scoring ReLU and reduce across indexer heads.
//   L108  Write visible FP32 logits to the workspace for top-k.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._qsa_mqa_paged_uniform_kernel --------------------------
	.section	.text._qsa_mqa_paged_uniform_kernel,"ax",@progbits
	.align	128
        .global         _qsa_mqa_paged_uniform_kernel
        .type           _qsa_mqa_paged_uniform_kernel,@function
        .size           _qsa_mqa_paged_uniform_kernel,(.L_x_3 - _qsa_mqa_paged_uniform_kernel)
        .other          _qsa_mqa_paged_uniform_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_mqa_paged_uniform_kernel:
.text._qsa_mqa_paged_uniform_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 50
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R11, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0020*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0030*/                   S2R R0, SR_TID.X ;
        /*0040*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0050*/                   IMAD.SHL.U32 R45, R11, 0x2, RZ ;
        /*0060*/                   LOP3.LUT R3, R45, 0x1, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0070*/                   LEA R2, P0, R3, UR4, 0x2 ;
        /*0080*/                   LEA.HI.X.SX32 R3, R3, UR5, 0x2, P0 ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0090*/                   LDG.E R2, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00a0*/                   SHF.R.U32.HI R44, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00b0*/                   S2R R57, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00c0*/                   SGXT.U32 R44, R44, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*00d0*/                   LOP3.LUT R4, R44, R45, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*00e0*/                   LEA R20, P1, R4, UR4, 0x2 ;
        /*00f0*/                   LEA.HI.X.SX32 R21, R4, UR5, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0100*/                   IMAD.SHL.U32 R59, R57, 0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0110*/                   SHFL.BFLY PT, R5, R2, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0120*/                   IMNMX R52, R2, R5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0130*/                   ISETP.GE.AND P0, PT, R59, R52, PT ;
        /*0140*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0150*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0160*/                   LDC.64 R14, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0170*/                   SHF.R.U32.HI R2, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0180*/                   IMAD.SHL.U32 R3, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0190*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01a0*/                   IADD3 R4, PT, PT, R52, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*01b0*/                   LOP3.LUT R27, R59, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*01c0*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01d0*/                   SGXT.U32 R2, R2, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*01e0*/                   LDC.64 R6, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01f0*/                   SHF.R.S32.HI R5, RZ, 0x1f, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0200*/                   IMAD.MOV.U32 R33, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0210*/                   LOP3.LUT R3, R3, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0220*/                   IMAD.MOV.U32 R35, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0230*/                   LEA.HI R5, R5, R4, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0240*/                   LDG.E R53, desc[UR6][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0250*/                   IADD3 R4, PT, PT, R57, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0260*/                   SHF.R.S32.HI R5, RZ, 0x6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0270*/                   IMNMX R4, R4, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0280*/                   IMAD R8, R45, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0290*/                   IMAD R9, R2, R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*02a0*/                   IMNMX R4, R4, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02b0*/                   SHF.R.S32.HI R10, RZ, 0x1f, R8.reuse ;
        /*02c0*/                   IADD3 R8, P0, P1, R9, UR4, R8 ;
        /*02d0*/                   SHF.R.S32.HI R9, RZ, 0x1f, R9 ;
        /*02e0*/                   IADD3.X R10, PT, PT, R9, UR5, R10, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*02f0*/                   LOP3.LUT R9, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0300*/                   IADD3 R16, P0, PT, R3, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0310*/                   IMAD R8, R11, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0320*/                   LOP3.LUT R29, R59, 0x20, R9, 0xfe, !PT ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0330*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0340*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0350*/                   IMAD.X R17, RZ, RZ, R10, P0 ;
        /*0360*/                   IADD3 R12, P0, PT, R16, R14, RZ ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0370*/                   IMAD.HI.U32 R10, R27, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0380*/                   LEA.HI.X.SX32 R13, R14, R17, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0390*/                   IMAD.HI.U32 R5, R29, -0xf0f0f0f, RZ ;
        /*03a0*/                   SHF.R.U32.HI R30, RZ, 0x8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03b0*/                   LDG.E.128 R16, desc[UR6][R16.64] ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*03c0*/                   ISETP.GE.AND P0, PT, R57, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*03d0*/                   SHF.R.U32.HI R28, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03e0*/                   LDG.E.128 R12, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03f0*/                   LEA R5, P3, R8, R6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0400*/                   IMNMX.U32 R10, R30, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0410*/                   ISETP.LT.U32.AND P1, PT, R27, R52.reuse, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0420*/                   IMNMX.U32 R11, R28, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0430*/                   ISETP.LT.U32.AND P2, PT, R29, R52, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0440*/                   LEA.HI.X.SX32 R6, R8, R7, 0x2, P3 ;
        /*0450*/                   LEA R22, P3, R10, R5.reuse, 0x2 ;
        /*0460*/                   LEA R24, P4, R11, R5, 0x2 ;
        /*0470*/                   LEA.HI.X R23, R10, R6.reuse, RZ, 0x2, P3 ;
        /*0480*/                   LEA.HI.X R25, R11, R6, RZ, 0x2, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0490*/                   LDC.64 R10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*04a0*/               @P1 LDG.E R33, desc[UR6][R22.64] ;
        /*04b0*/               @P2 LDG.E R35, desc[UR6][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*04c0*/                   LOP3.LUT R8, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04d0*/                   IMAD.SHL.U32 R7, R9, 0x20, RZ ;
        /*04e0*/                   IMAD.SHL.U32 R26, R8, 0x4, RZ ;
        /*04f0*/                   UMOV UR4, 0x400 ;
        /*0500*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0510*/                   LOP3.LUT R34, R7, R26, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0520*/                   IMAD R26, R30, -0x110, R27 ;
        /*0530*/                   IMAD R24, R28, -0x110, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0540*/                   IMAD R7, R26, R11, RZ ;
        /*0550*/                   IMAD R11, R24, R11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0560*/                   SHF.R.S32.HI R37, RZ, 0x1f, R7 ;
        /*0570*/                   SHF.R.S32.HI R39, RZ, 0x1f, R11 ;
        /*0580*/                   IMAD.SHL.U32 R8, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0590*/                   LOP3.LUT R49, R59, 0x38, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05a0*/                   F2FP.F16.E4M3.UNPACK_B R20, R16.reuse ;
        /*05b0*/                   F2FP.F16.E4M3.UNPACK_B R21, R16.H1 ;
        /*05c0*/                   F2FP.F16.E4M3.UNPACK_B R22, R17 ;
        /*05d0*/                   F2FP.F16.E4M3.UNPACK_B R23, R17.H1 ;
        /*05e0*/                   F2FP.F16.E4M3.UNPACK_B R28, R18.reuse ;
        /*05f0*/                   F2FP.F16.E4M3.UNPACK_B R29, R18.H1 ;
        /*0600*/                   F2FP.F16.E4M3.UNPACK_B R30, R19.reuse ;
        /*0610*/                   F2FP.F16.E4M3.UNPACK_B R31, R19.H1 ;
        /*0620*/                   F2FP.F16.E4M3.UNPACK_B R16, R12 ;
        /*0630*/                   F2FP.F16.E4M3.UNPACK_B R17, R12.H1 ;
        /*0640*/                   F2FP.F16.E4M3.UNPACK_B R18, R13.reuse ;
        /*0650*/                   F2FP.F16.E4M3.UNPACK_B R19, R13.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0660*/                   IMAD.WIDE R12, R33, R10, RZ ;
        /*0670*/                   IMAD.WIDE R32, R35, R10, RZ ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0680*/                   STS.128 [R34+UR4+0x2010], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0690*/                   F2FP.F16.E4M3.UNPACK_B R24, R14.reuse ;
        /*06a0*/                   F2FP.F16.E4M3.UNPACK_B R25, R14.H1 ;
        /*06b0*/                   F2FP.F16.E4M3.UNPACK_B R26, R15.reuse ;
        /*06c0*/                   F2FP.F16.E4M3.UNPACK_B R27, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*06d0*/                   STS.128 [R34+UR4+0x2000], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*06e0*/                   IADD3 R28, P1, P2, R7, UR8, R12 ;
        /*06f0*/                   IADD3 R30, P3, P4, R11, UR8, R32 ;
        /*0700*/                   IMAD.SHL.U32 R7, R9, 0x10, RZ ;
        /*0710*/                   IADD3.X R29, PT, PT, R37, UR9, R13, P1, P2 ;
        /*0720*/                   IADD3.X R31, PT, PT, R39, UR9, R33, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0730*/                   STS.128 [R34+UR4+0x2400], R16 ;
        /*0740*/                   STS.128 [R34+UR4+0x2410], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0750*/                   STS.128 [R7+UR4+0x2800], R28 ;
        /*0760*/                   NOP ;
        /*0770*/                   LDS.128 R12, [R8+UR4+0x2800] ;
        /*0780*/                   LDS.128 R16, [R8+UR4+0x2880] ;
        /*0790*/                   LDS.128 R20, [R8+UR4+0x2900] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*07a0*/                   LOP3.LUT R11, R2, R59, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07b0*/                   LDS.128 R24, [R8+UR4+0x2980] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*07c0*/                   ISETP.GE.U32.AND P2, PT, R11, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*07d0*/                   LOP3.LUT R29, R59.reuse, 0x18, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07e0*/                   LDS.128 R36, [R8+UR4+0x2940] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*07f0*/                   SEL R11, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0800*/                   LOP3.LUT R33, R59.reuse, 0x8, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0810*/                   LDS.128 R40, [R8+UR4+0x29c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0820*/                   LOP3.LUT R35, R59, 0x10, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0830*/                   ISETP.GE.U32.AND P3, PT, R29, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0840*/                   LOP3.LUT R29, R59, 0x28, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0850*/                   SEL R28, R11, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0860*/                   ISETP.GE.U32.AND P1, PT, R33, R52.reuse, PT ;
        /*0870*/                   ISETP.GE.U32.AND P5, PT, R35, R52.reuse, PT ;
        /*0880*/                   ISETP.GE.U32.AND P2, PT, R29, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0890*/                   LDS.128 R32, [R8+UR4+0x28c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08a0*/                   ISETP.NE.U32.AND P4, PT, R28, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*08b0*/                   LOP3.LUT R31, R59, 0x20, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08c0*/                   SEL R28, R11, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08d0*/                   IADD3 R12, P6, PT, R3, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08e0*/                   SEL R29, R11, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*08f0*/                   ISETP.GE.U32.AND P0, PT, R31, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0900*/                   IMAD.X R13, RZ, RZ, R13, P6 ;
        /*0910*/                   IADD3 R46, P5, PT, R3, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0920*/                   ISETP.NE.U32.AND P1, PT, R28, RZ, PT ;
        /*0930*/                   LOP3.LUT R54, R7, R8, RZ, 0x3c, !PT ;
        /*0940*/                   ISETP.NE.U32.AND P6, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0950*/                   LDS.128 R28, [R8+UR4+0x2840] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0960*/                   IADD3 R54, PT, PT, R54, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0970*/                   IMAD.X R47, RZ, RZ, R17, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0980*/                   LOP3.LUT R17, R59, 0x30, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0990*/                   IADD3 R16, P5, PT, R3, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09a0*/              @!PT LDS RZ, [RZ] ;
        /*09b0*/              @!PT LDS RZ, [RZ] ;
        /*09c0*/              @!PT LDS RZ, [RZ] ;
        /*09d0*/                   LDGSTS.E.BYPASS.128 [R54], desc[UR6][R12.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*09e0*/                   ISETP.GE.U32.AND P4, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09f0*/                   IMAD.X R17, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a00*/                   SEL R20, R11, RZ, !P3 ;
        /*0a10*/                   LDGSTS.E.BYPASS.128 [R54+0x400], desc[UR6][R46.64], P1 ;
        /*0a20*/                   LDGSTS.E.BYPASS.128 [R54+0x800], desc[UR6][R16.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a30*/                   IADD3 R14, P6, PT, R3.reuse, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a40*/                   ISETP.NE.U32.AND P1, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a50*/                   IADD3 R20, P5, PT, R3, R24, RZ ;
        /*0a60*/                   IMAD.X R15, RZ, RZ, R15, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a70*/                   SEL R24, R11, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a80*/                   LOP3.LUT R13, R59, 0xc, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a90*/                   IADD3 R12, P6, PT, R3, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0aa0*/                   SEL R18, R11, RZ, !P2 ;
        /*0ab0*/                   ISETP.NE.U32.AND P2, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ac0*/                   IMAD.X R21, RZ, RZ, R25, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ad0*/                   ISETP.GE.U32.AND P0, PT, R13, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ae0*/                   IMAD.X R13, RZ, RZ, R19, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0af0*/                   ISETP.GE.U32.AND P3, PT, R49, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b00*/                   LOP3.LUT R49, R2, 0x4, R59, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b10*/                   LDGSTS.E.BYPASS.128 [R54+0xc00], desc[UR6][R20.64], P1 ;
        /*0b20*/                   SEL R17, R11, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b30*/                   IADD3 R16, P6, PT, R3, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b40*/                   ISETP.NE.U32.AND P4, PT, R18, RZ, PT ;
        /*0b50*/                   LDGSTS.E.BYPASS.128 [R54+0x1000], desc[UR6][R14.64], P2 ;
        /*0b60*/                   SEL R22, R11, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b70*/                   ISETP.GE.U32.AND P5, PT, R49, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b80*/                   ISETP.NE.U32.AND P1, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b90*/                   IMAD.X R17, RZ, RZ, R23, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ba0*/                   LOP3.LUT R19, R59, 0x14, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bb0*/                   IADD3 R18, P6, PT, R3, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bc0*/                   ISETP.NE.U32.AND P3, PT, R22, RZ, PT ;
        /*0bd0*/                   LDGSTS.E.BYPASS.128 [R54+0x1400], desc[UR6][R12.64], P4 ;
        /*0be0*/                   SEL R22, R11, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0bf0*/                   ISETP.GE.U32.AND P2, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c00*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c10*/                   LOP3.LUT R21, R59, 0x1c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c20*/                   LDGSTS.E.BYPASS.128 [R54+0x1800], desc[UR6][R16.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c30*/                   IADD3 R20, P5, PT, R3, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c40*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c50*/                   ISETP.GE.U32.AND P4, PT, R21, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c60*/                   IMAD.X R21, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c70*/                   LOP3.LUT R55, R7, 0x240, R8, 0x96, !PT ;
        /*0c80*/                   LDGSTS.E.BYPASS.128 [R54+0x1c00], desc[UR6][R18.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c90*/                   LOP3.LUT R15, R59, 0x24, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ca0*/                   IADD3 R14, P5, PT, R3, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cb0*/                   IADD3 R55, PT, PT, R55, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0cc0*/                   ISETP.GE.U32.AND P1, PT, R15, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cd0*/                   IMAD.X R15, RZ, RZ, R33, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ce0*/                   LOP3.LUT R13, R59, 0x34, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cf0*/                   LDGSTS.E.BYPASS.128 [R55], desc[UR6][R20.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d00*/                   IADD3 R12, P5, PT, R3, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d10*/                   LOP3.LUT R23, R59.reuse, 0x2c, R2.reuse, 0xfe, !PT ;
        /*0d20*/                   LOP3.LUT R17, R59, 0x3c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d30*/                   IADD3 R16, P6, PT, R3, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d40*/                   SEL R22, R11.reuse, RZ, !P2 ;
        /*0d50*/                   SEL R19, R11, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d60*/                   IADD3 R18, P2, PT, R3, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d70*/                   ISETP.GE.U32.AND P0, PT, R13, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d80*/                   IMAD.X R13, RZ, RZ, R37, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d90*/                   ISETP.GE.U32.AND P3, PT, R23, R52.reuse, PT ;
        /*0da0*/                   ISETP.GE.U32.AND P5, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0db0*/                   IMAD.X R17, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0dc0*/                   SEL R23, R11, RZ, !P4 ;
        /*0dd0*/                   ISETP.NE.U32.AND P4, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0de0*/                   IMAD.X R19, RZ, RZ, R31, P2 ;
        /*0df0*/                   IADD3 R20, P6, PT, R3, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e00*/                   ISETP.NE.U32.AND P2, PT, R22, RZ, PT ;
        /*0e10*/                   SEL R24, R11, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e20*/                   IADD3 R22, P1, PT, R3, R38, RZ ;
        /*0e30*/                   IMAD.X R21, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e40*/                   SEL R25, R11, RZ, !P3 ;
        /*0e50*/                   ISETP.NE.U32.AND P6, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e60*/                   IMAD.X R23, RZ, RZ, R39, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e70*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
        /*0e80*/                   LDGSTS.E.BYPASS.128 [R55+0x400], desc[UR6][R14.64], P4 ;
        /*0e90*/                   ISETP.NE.U32.AND P3, PT, R24, RZ, PT ;
        /*0ea0*/                   SEL R25, R11.reuse, RZ, !P0 ;
        /*0eb0*/                   LDGSTS.E.BYPASS.128 [R55+0x800], desc[UR6][R12.64], P2 ;
        /*0ec0*/                   SEL R11, R11, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ed0*/                   IADD3 R24, P0, PT, R3, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ee0*/                   ISETP.NE.U32.AND P5, PT, R25, RZ, PT ;
        /*0ef0*/                   LDGSTS.E.BYPASS.128 [R55+0xc00], desc[UR6][R16.64], P6 ;
        /*0f00*/                   ISETP.NE.U32.AND P4, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f10*/                   IMAD.X R25, RZ, RZ, R43, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f20*/                   ISETP.GE.AND P0, PT, R57, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f30*/                   LDGSTS.E.BYPASS.128 [R55+0x1000], desc[UR6][R18.64], P3 ;
        /*0f40*/                   LDGSTS.E.BYPASS.128 [R55+0x1400], desc[UR6][R20.64], P1 ;
        /*0f50*/                   LDGSTS.E.BYPASS.128 [R55+0x1800], desc[UR6][R22.64], P5 ;
        /*0f60*/                   LDGSTS.E.BYPASS.128 [R55+0x1c00], desc[UR6][R24.64], P4 ;
        /*0f70*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f80*/               @P0 BRA `(.L_x_0) ;
        /*0f90*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0fa0*/                   LOP3.LUT R80, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fb0*/                   IMAD.IADD R44, R44, 0x1, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0fc0*/                   LOP3.LUT R11, R0.reuse, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fd0*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
        /*0fe0*/                   IMAD.WIDE.U32 R12, R57, 0x100, RZ ;
        /*0ff0*/                   SHF.R.S32.HI R61, RZ, 0x1f, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1000*/                   LOP3.LUT R69, R0, 0xc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1010*/                   IMAD.WIDE.U32 R14, R80, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1020*/                   IADD3 R78, PT, PT, R4, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1030*/                   SHF.R.S32.HI R60, RZ, 0x1f, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1040*/                   IMAD.SHL.U32 R10, R80, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1050*/                   LOP3.LUT R17, R12, R14, RZ, 0xfc, !PT ;
        /*1060*/                   IMAD.MOV.U32 R56, RZ, RZ, RZ ;
        /*1070*/                   LOP3.LUT R12, R0, 0x10, RZ, 0xc0, !PT ;
        /*1080*/                   IMAD R44, R44, UR5, RZ ;
        /*1090*/                   LOP3.LUT R15, R13, R15, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10a0*/                   IMAD R16, R11, 0x8, R12 ;
        /*10b0*/                   LOP3.LUT R13, R0, 0xe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*10c0*/                   IMAD.SHL.U32 R14, R44, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10d0*/                   LOP3.LUT R77, R10, R3, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*10e0*/                   IMAD.HI R44, R44, 0x4, RZ ;
        /*10f0*/                   IADD3 R14, P0, P1, R14, UR8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1100*/                   IMAD.SHL.U32 R11, R0, 0x40, RZ ;
        /*1110*/                   LOP3.LUT R77, R77, 0x10, R0, 0x78, !PT ;
        /*1120*/                   IMAD R12, R13, 0x10, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1130*/                   IADD3.X R44, PT, PT, R44, UR9, R15, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1140*/                   IMAD R16, R16, 0x2, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1150*/                   IADD3 R59, P0, PT, R59, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1160*/                   IMAD.U32 R69, R12, 0x2, R69 ;
        /*1170*/                   LOP3.LUT R11, R11, 0x700, RZ, 0xc0, !PT ;
        /*1180*/                   IMAD.SHL.U32 R65, R16, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1190*/                   LEA.HI.X R58, R57, RZ, RZ, 0x6, P0 ;
        /*11a0*/                   IADD3 R82, P0, PT, R14, 0xc, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*11b0*/                   IMAD R73, R80, 0x8, R11 ;
        /*11c0*/                   LOP3.LUT R68, R69.reuse, 0x4, RZ, 0x3c, !PT ;
        /*11d0*/                   LOP3.LUT R67, R69, 0x8, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11e0*/                   IMAD.X R79, RZ, RZ, R44, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*11f0*/                   LOP3.LUT R72, R73.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1200*/                   LOP3.LUT R71, R73.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1210*/                   LOP3.LUT R70, R73, 0x60, RZ, 0x3c, !PT ;
        /*1220*/                   LOP3.LUT R66, R69, 0xc, RZ, 0x3c, !PT ;
        /*1230*/                   LOP3.LUT R76, R77.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1240*/                   LOP3.LUT R75, R77.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1250*/                   LOP3.LUT R74, R77, 0x60, RZ, 0x3c, !PT ;
        /*1260*/                   LOP3.LUT R64, R65.reuse, 0x84, RZ, 0x3c, !PT ;
        /*1270*/                   LOP3.LUT R63, R65, 0x108, RZ, 0x3c, !PT ;
        /*1280*/                   LOP3.LUT R62, R65, 0x18c, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1290*/                   DEPBAR.LE SB0, 0x0 ;
        /*12a0*/                   WARPSYNC.ALL ;
        /*12b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*12c0*/                   IMAD.MOV.U32 R83, RZ, RZ, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*12d0*/                   LDS.64 R44, [R73+UR4+0x2000] ;
        /*12e0*/                   LDS.64 R14, [R72+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*12f0*/                   LDSM.16.M88.4 R24, [R77+UR4] ;
        /*1300*/                   LDSM.16.M88.4 R16, [R77+UR4+0x800] ;
        /*1310*/                   LDSM.16.M88.4 R32, [R77+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1320*/                   LDS.64 R12, [R70+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1330*/                   LDSM.16.M88.4 R40, [R77+UR4+0x1800] ;
        /*1340*/                   IMAD.MOV.U32 R10, RZ, RZ, R44 ;
        /*1350*/                   IMAD.MOV.U32 R36, RZ, RZ, R44 ;
        /*1360*/                   IMAD.MOV.U32 R11, RZ, RZ, R14.reuse ;
        /*1370*/                   IMAD.MOV.U32 R37, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1380*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*1390*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*13a0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*13b0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*13c0*/                   F2FP.F16.E4M3.UNPACK_B R20, R16 ;
        /*13d0*/                   F2FP.F16.E4M3.UNPACK_B R21, R17 ;
        /*13e0*/                   F2FP.F16.E4M3.UNPACK_B R22, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*13f0*/                   HMMA.16816.F32 R28, R28, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1400*/                   F2FP.F16.E4M3.UNPACK_B R23, R19 ;
        /*1410*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1420*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1430*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1440*/                   HMMA.16816.F32 R20, R20, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1450*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1460*/                   IMAD.MOV.U32 R10, RZ, RZ, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1470*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1480*/                   IMAD.MOV.U32 R11, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1490*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*14a0*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
        /*14b0*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14c0*/                   HMMA.16816.F32 R28, R24, R10.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14d0*/                   F2FP.F16.E4M3.UNPACK_B R24, R32 ;
        /*14e0*/                   F2FP.F16.E4M3.UNPACK_B R25, R33 ;
        /*14f0*/                   F2FP.F16.E4M3.UNPACK_B R26, R34 ;
        /*1500*/                   F2FP.F16.E4M3.UNPACK_B R27, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1510*/                   HMMA.16816.F32 R16, R16, R10, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1520*/                   LDS.64 R10, [R71+UR4+0x2000] ;
        /*1530*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1540*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1550*/                   LDSM.16.M88.4 R20, [R76+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1560*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1570*/                   HMMA.16816.F32 R24, R24, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1580*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1590*/                   IMAD.MOV.U32 R36, RZ, RZ, R45 ;
        /*15a0*/                   IMAD.MOV.U32 R37, RZ, RZ, R15 ;
        /*15b0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*15c0*/                   HMMA.16816.F32 R24, R32, R36, R24 ;
        /*15d0*/                   IMAD.MOV.U32 R37, RZ, RZ, R12 ;
        /*15e0*/                   IMAD.MOV.U32 R36, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15f0*/                   F2FP.F16.E4M3.UNPACK_B R32, R20 ;
        /*1600*/                   F2FP.F16.E4M3.UNPACK_B R33, R21 ;
        /*1610*/                   F2FP.F16.E4M3.UNPACK_B R34, R22 ;
        /*1620*/                   F2FP.F16.E4M3.UNPACK_B R35, R23 ;
        /*1630*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1640*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1650*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1660*/                   HMMA.16816.F32 R28, R32, R36, R28 ;
        /*1670*/                   IMAD.MOV.U32 R36, RZ, RZ, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1680*/                   F2FP.F16.E4M3.UNPACK_B R32, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1690*/                   IMAD.MOV.U32 R37, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16a0*/                   F2FP.F16.E4M3.UNPACK_B R33, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16b0*/                   IMAD.MOV.U32 R14, RZ, RZ, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16c0*/                   F2FP.F16.E4M3.UNPACK_B R34, R42 ;
        /*16d0*/                   F2FP.F16.E4M3.UNPACK_B R35, R43 ;
        /*16e0*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*16f0*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1700*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1710*/                   HMMA.16816.F32 R32, R32, R36, RZ ;
        /*1720*/                   LDSM.16.M88.4 R36, [R76+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1730*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
        /*1740*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1750*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1760*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
        /*1770*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*1780*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*1790*/                   HMMA.16816.F32 R28, R20, R14, R28 ;
        /*17a0*/                   LDSM.16.M88.4 R20, [R76+UR4+0x1000] ;
        /*17b0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
        /*17c0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17d0*/                   F2FP.F16.E4M3.UNPACK_B R40, R36 ;
        /*17e0*/                   F2FP.F16.E4M3.UNPACK_B R41, R37 ;
        /*17f0*/                   F2FP.F16.E4M3.UNPACK_B R42, R38 ;
        /*1800*/                   F2FP.F16.E4M3.UNPACK_B R43, R39 ;
        /*1810*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1820*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1830*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1840*/                   HMMA.16816.F32 R40, R40, R14, R16 ;
        /*1850*/                   LDSM.16.M88.4 R16, [R76+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1860*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1870*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*1880*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*1890*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*18a0*/                   HMMA.16816.F32 R36, R36, R14, R40 ;
        /*18b0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R40, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18d0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R41, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18f0*/                   IMAD.MOV.U32 R12, RZ, RZ, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R42, R22 ;
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R43, R23 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1950*/                   HMMA.16816.F32 R24, R40, R14, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R40, R16 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R41, R17 ;
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R42, R18 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R43, R19 ;
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19e0*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19f0*/                   LDS.64 R14, [R73+UR4+0x2080] ;
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a10*/                   HMMA.16816.F32 R40, R20, R12.reuse, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a20*/                   LDS.64 R20, [R72+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a30*/                   LDSM.16.M88.4 R24, [R75+UR4] ;
        /*1a40*/                   HMMA.16816.F32 R32, R16, R12, R32 ;
        /*1a50*/                   LDSM.16.M88.4 R16, [R75+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a60*/                   LDS.64 R12, [R70+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a70*/                   IMAD.MOV.U32 R10, RZ, RZ, R14 ;
        /*1a80*/                   IMAD.MOV.U32 R11, RZ, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a90*/                   F2FP.F16.E4M3.UNPACK_B R44, R24 ;
        /*1aa0*/                   F2FP.F16.E4M3.UNPACK_B R45, R25 ;
        /*1ab0*/                   F2FP.F16.E4M3.UNPACK_B R46, R26 ;
        /*1ac0*/                   F2FP.F16.E4M3.UNPACK_B R47, R27 ;
        /*1ad0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1ae0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1af0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b00*/                   HMMA.16816.F32 R44, R44, R10, R28 ;
        /*1b10*/                   LDSM.16.M88.4 R28, [R75+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b20*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b30*/                   IMAD.MOV.U32 R10, RZ, RZ, R15 ;
        /*1b40*/                   IMAD.MOV.U32 R11, RZ, RZ, R21 ;
        /*1b50*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1b60*/                   HMMA.16816.F32 R24, R24, R10, R44 ;
        /*1b70*/                   IMAD.MOV.U32 R10, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b80*/                   F2FP.F16.E4M3.UNPACK_B R44, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b90*/                   IMAD.MOV.U32 R11, RZ, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ba0*/                   F2FP.F16.E4M3.UNPACK_B R45, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bb0*/                   IMAD.MOV.U32 R20, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R46, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bd0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R47, R19 ;
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c20*/                   HMMA.16816.F32 R36, R44, R10, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R44, R28 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R45, R29 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R46, R30 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R47, R31 ;
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*1ca0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cb0*/                   HMMA.16816.F32 R44, R44, R10, R40 ;
        /*1cc0*/                   LDSM.16.M88.4 R40, [R75+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cd0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ce0*/                   HMMA.16816.F32 R36, R16, R20.reuse, R36 ;
        /*1cf0*/                   LDSM.16.M88.4 R16, [R74+UR4] ;
        /*1d00*/                   HMMA.16816.F32 R44, R28, R20, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d10*/                   F2FP.F16.E4M3.UNPACK_B R48, R40 ;
        /*1d20*/                   F2FP.F16.E4M3.UNPACK_B R49, R41 ;
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R50, R42 ;
        /*1d40*/                   F2FP.F16.E4M3.UNPACK_B R51, R43 ;
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1d70*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d80*/                   HMMA.16816.F32 R32, R48, R10, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d90*/                   LDS.64 R10, [R71+UR4+0x2080] ;
        /*1da0*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
        /*1db0*/                   F2FP.F16.E4M3.UNPACK_B R28, R16 ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R29, R17 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R30, R18 ;
        /*1de0*/                   F2FP.F16.E4M3.UNPACK_B R31, R19 ;
        /*1df0*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*1e00*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*1e10*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
        /*1e20*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e30*/                   HMMA.16816.F32 R32, R40, R20, R32 ;
        /*1e40*/                   LDSM.16.M88.4 R20, [R74+UR4+0x800] ;
        /*1e50*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
        /*1e60*/                   HMMA.16816.F32 R28, R28, R14, R24 ;
        /*1e70*/                   LDSM.16.M88.4 R24, [R74+UR4+0x1000] ;
        /*1e80*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*1e90*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*1ea0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1eb0*/                   HMMA.16816.F32 R16, R16, R14, R28 ;
        /*1ec0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ed0*/                   F2FP.F16.E4M3.UNPACK_B R28, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ee0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ef0*/                   F2FP.F16.E4M3.UNPACK_B R29, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f00*/                   IMAD.MOV.U32 R12, RZ, RZ, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f10*/                   F2FP.F16.E4M3.UNPACK_B R30, R22 ;
        /*1f20*/                   F2FP.F16.E4M3.UNPACK_B R31, R23 ;
        /*1f30*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1f50*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f60*/                   HMMA.16816.F32 R36, R28, R14, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f70*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1f80*/                   FMNMX R16, RZ, R16, !PT ;
        /*1f90*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*1fa0*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*1fb0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*1fc0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*1fd0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1fe0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1ff0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2000*/                   HMMA.16816.F32 R44, R28, R14, R44 ;
        /*2010*/                   LDSM.16.M88.4 R28, [R74+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2020*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*2030*/                   FMNMX R17, RZ, R17, !PT ;
        /*2040*/                   FMNMX R18, RZ, R18, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2050*/                   HMMA.16816.F32 R20, R20, R12, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2060*/                   FMNMX R19, RZ, R19, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2070*/                   FADD R16, R16, R17 ;
        /*2080*/                   FADD R18, R18, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2090*/                   SHFL.BFLY PT, R11, R16, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20a0*/                   HMMA.16816.F32 R24, R24, R12, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20b0*/                   FMNMX R20, RZ, R20, !PT ;
        /*20c0*/                   FMNMX R21, RZ, R21, !PT ;
        /*20d0*/                   FMNMX R22, RZ, R22, !PT ;
        /*20e0*/                   FMNMX R23, RZ, R23, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20f0*/                   FADD R20, R20, R21 ;
        /*2100*/                   FADD R22, R22, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2110*/                   FMNMX R24, RZ, R24, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2120*/                   FADD R10, R16, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2130*/                   F2FP.F16.E4M3.UNPACK_B R40, R28 ;
        /*2140*/                   F2FP.F16.E4M3.UNPACK_B R41, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2150*/                   SHFL.BFLY PT, R17, R22, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2160*/                   F2FP.F16.E4M3.UNPACK_B R42, R30 ;
        /*2170*/                   F2FP.F16.E4M3.UNPACK_B R43, R31 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2180*/                   STS [R69+UR4+0x2800], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2190*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
        /*21a0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*21b0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21c0*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21d0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*21e0*/                   SHFL.BFLY PT, R15, R20, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21f0*/                   FMNMX R25, RZ, R25, !PT ;
        /*2200*/                   FMNMX R26, RZ, R26, !PT ;
        /*2210*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2220*/                   FADD R24, R24, R25 ;
        /*2230*/                   FADD R26, R26, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2240*/                   SHFL.BFLY PT, R19, R24, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2250*/                   FADD R17, R22, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2260*/                   IMAD.MOV.U32 R22, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2270*/                   SHFL.BFLY PT, R21, R26, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2280*/                   HMMA.16816.F32 R28, R28, R12, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2290*/                   SHFL.BFLY PT, R13, R18, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*22a0*/                   FADD R12, R20, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*22b0*/                   LEA R15, P1, R80, R59, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*22c0*/                   IMAD.MOV.U32 R20, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*22d0*/                   FADD R14, R24, R19 ;
        /*22e0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*22f0*/                   FMNMX R28, RZ, R28, !PT ;
        /*2300*/                   FMNMX R29, RZ, R29, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2310*/                   FADD R21, R26, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2320*/                   FMNMX R30, RZ, R30, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2330*/                   STS [R69+UR4+0x2810], R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2340*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2350*/                   FADD R28, R28, R29 ;
        /*2360*/                   FADD R13, R18, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2370*/                   STS [R68+UR4+0x2810], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2380*/                   IADD3 R18, P0, PT, R59, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2390*/                   FADD R30, R30, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*23a0*/                   SHFL.BFLY PT, R23, R28, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*23b0*/                   ISETP.GE.U32.AND P2, PT, R18, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23c0*/                   IMAD.X R14, RZ, RZ, R58, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*23d0*/                   IADD3.X R10, PT, PT, R58, -0x1, RZ, P0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*23e0*/                   SHFL.BFLY PT, R25, R30, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*23f0*/                   ISETP.GE.U32.AND.EX P2, PT, R10, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2400*/                   STS [R68+UR4+0x2800], R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2410*/                   IADD3 R10, P3, PT, R15, -0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2420*/                   STS [R67+UR4+0x2800], R12 ;
        /*2430*/                   ISETP.LT.U32.AND P1, PT, R10, R53.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2440*/                   IADD3 R10, P5, PT, R15.reuse, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2450*/                   IADD3 R12, P4, PT, R15, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2460*/                   FADD R16, R28, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2470*/                   IADD3.X R23, PT, PT, R14, -0x1, RZ, P3, !PT ;
        /*2480*/                   ISETP.LT.U32.AND P0, PT, R12, R53, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2490*/                   FADD R25, R30, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*24a0*/                   STS [R67+UR4+0x2810], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*24b0*/                   IADD3.X R13, PT, PT, R14, -0x1, RZ, P4, !PT ;
        /*24c0*/                   IADD3 R12, P6, PT, R15, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*24d0*/                   STS [R66+UR4+0x2800], R17 ;
        /*24e0*/                   ISETP.LT.AND.EX P0, PT, R13, R60, !P2, P0 ;
        /*24f0*/                   ISETP.LT.U32.AND P4, PT, R12, R53, PT ;
        /*2500*/                   STS [R66+UR4+0x2810], R25 ;
        /*2510*/                   NOP ;
        /*2520*/                   LDS R11, [R65+UR4+0x2800] ;
        /*2530*/                   ISETP.LT.U32.AND P3, PT, R10, R53, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2540*/                   LOP3.LUT R25, R59, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2550*/                   LDS R19, [R64+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2560*/                   IADD3.X R15, PT, PT, R14.reuse, -0x1, RZ, P6, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2570*/                   IADD3.X R13, PT, PT, R14, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2580*/                   LDS R21, [R63+UR4+0x2800] ;
        /*2590*/                   ISETP.LT.AND.EX P1, PT, R23, R60.reuse, !P2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*25a0*/                   IMAD.HI.U32 R12, R25, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*25b0*/                   LOP3.LUT R23, R59, 0x20, R9, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*25c0*/                   LDS R17, [R62+UR4+0x2800] ;
        /*25d0*/                   ISETP.LT.AND.EX P4, PT, R15, R60, !P2, P4 ;
        /*25e0*/                   ISETP.LT.AND.EX P3, PT, R13, R60, !P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*25f0*/                   IMAD.HI.U32 R10, R23, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2600*/                   ISETP.GE.U32.AND P2, PT, R57, R78, PT ;
        /*2610*/                   ISETP.LT.U32.AND P5, PT, R25, R52, PT ;
        /*2620*/                   ISETP.GE.U32.AND.EX P2, PT, R56, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2630*/                   SHF.R.U32.HI R18, RZ, 0x8, R12 ;
        /*2640*/                   SHF.R.U32.HI R16, RZ, 0x8, R10 ;
        /*2650*/                   ISETP.LT.U32.AND.EX P5, PT, R58, RZ, !P2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2660*/                   IMNMX.U32 R10, R18, 0x3c3, PT ;
        /*2670*/                   IMNMX.U32 R13, R16, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2680*/                   LEA R14, P6, R10, R5, 0x2 ;
        /*2690*/                   LEA.HI.X R15, R10, R6, RZ, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*26a0*/               @P0 STG.E desc[UR6][R82.64+-0xc], R11 ;
        /*26b0*/                   ISETP.LT.U32.AND P0, PT, R23, R52, PT ;
        /*26c0*/               @P1 STG.E desc[UR6][R82.64+-0x8], R19 ;
        /*26d0*/                   ISETP.LT.U32.AND.EX P0, PT, R58, RZ, !P2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*26e0*/                   LEA R12, P1, R13.reuse, R5, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*26f0*/               @P4 STG.E desc[UR6][R82.64+-0x4], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2700*/                   LEA.HI.X R13, R13, R6, RZ, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2710*/               @P3 STG.E desc[UR6][R82.64], R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2720*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2730*/               @P5 LDG.E R20, desc[UR6][R14.64] ;
        /*2740*/               @P0 LDG.E R22, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*2750*/                   IMAD R25, R18, -0x110, R25 ;
        /*2760*/                   IMAD R23, R16, -0x110, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2770*/                   IMAD R17, R25, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2780*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2790*/                   SHF.R.S32.HI R15, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*27a0*/                   SHF.R.S32.HI R19, RZ, 0x1f, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27b0*/                   IMAD.WIDE.U32 R12, R20, UR10, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*27c0*/                   SHF.R.S32.HI R16, RZ, 0x1f, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27d0*/                   IMAD R18, R19, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*27e0*/                   IMAD R19, R23, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27f0*/                   IMAD R16, R16, UR10, RZ ;
        /*2800*/                   IMAD R18, R20, R61, R18 ;
        /*2810*/                   IADD3 R20, P0, PT, R17, R12, RZ ;
        /*2820*/                   IMAD.WIDE.U32 R10, R22.reuse, UR10, R10 ;
        /*2830*/                   SHF.R.S32.HI R21, RZ, 0x1f, R19 ;
        /*2840*/                   IADD3.X R15, PT, PT, R15, R13, R18, P0, !PT ;
        /*2850*/                   IMAD R16, R22, R61, R16 ;
        /*2860*/                   IADD3 R22, P1, PT, R19, R10, RZ ;
        /*2870*/                   IADD3.X R23, PT, PT, R21, R11, R16, P1, !PT ;
        /*2880*/                   IMAD.MOV.U32 R21, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2890*/                   IADD3 R45, P1, PT, R2, R59, RZ ;
        /*28a0*/                   LOP3.LUT R11, R59, 0x8, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*28b0*/                   STS.128 [R7+UR4+0x2800], R20 ;
        /*28c0*/                   NOP ;
        /*28d0*/                   LDS.128 R12, [R8+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*28e0*/                   IMAD.X R44, RZ, RZ, R58, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*28f0*/                   ISETP.GE.U32.AND P0, PT, R45, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2900*/                   LDS.128 R16, [R8+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2910*/                   ISETP.GE.U32.AND.EX P1, PT, R44, RZ, PT, P0 ;
        /*2920*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2930*/                   LDS.128 R20, [R8+UR4+0x2900] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2940*/                   SEL R10, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2950*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2960*/                   LDS.128 R24, [R8+UR4+0x2840] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2970*/                   SEL R10, R10, RZ, !P2 ;
        /*2980*/                   SEL R11, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2990*/                   LDS.128 R28, [R8+UR4+0x28c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29a0*/                   ISETP.NE.U32.AND P0, PT, R10, RZ, PT ;
        /*29b0*/                   SEL R11, R11, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29c0*/                   LDS.128 R32, [R8+UR4+0x2940] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29d0*/                   ISETP.NE.U32.AND P1, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29e0*/                   LDS.128 R36, [R8+UR4+0x2980] ;
        /*29f0*/                   LDS.128 R40, [R8+UR4+0x29c0] ;
        /*2a00*/                   IADD3 R10, P3, PT, R3, R12, RZ ;
        /*2a10*/                   IADD3 R12, P4, PT, R3, R16, RZ ;
        /*2a20*/                   IMAD.X R11, RZ, RZ, R13, P3 ;
        /*2a30*/                   IMAD.X R13, RZ, RZ, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a40*/                   LOP3.LUT R17, R59, 0x10, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a50*/              @!PT LDS RZ, [RZ] ;
        /*2a60*/              @!PT LDS RZ, [RZ] ;
        /*2a70*/              @!PT LDS RZ, [RZ] ;
        /*2a80*/                   LDGSTS.E.BYPASS.128 [R54], desc[UR6][R10.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2a90*/                   ISETP.GE.U32.AND P0, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2aa0*/                   LDGSTS.E.BYPASS.128 [R54+0x400], desc[UR6][R12.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ab0*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ac0*/                   SEL R16, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2ad0*/                   LOP3.LUT R11, R59, 0x20, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ae0*/                   SEL R16, R16, RZ, !P2 ;
        /*2af0*/                   ISETP.NE.U32.AND P0, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b00*/                   IADD3 R16, P3, PT, R3, R20, RZ ;
        /*2b10*/                   IMAD.X R17, RZ, RZ, R21, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b20*/                   LOP3.LUT R21, R59, 0x18, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b30*/                   ISETP.GE.U32.AND P1, PT, R21, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2b40*/                   LDGSTS.E.BYPASS.128 [R54+0x800], desc[UR6][R16.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b50*/                   ISETP.GE.U32.AND P0, PT, R11, R52.reuse, PT ;
        /*2b60*/                   ISETP.GE.U32.AND.EX P3, PT, R58.reuse, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b70*/                   LOP3.LUT R11, R59, 0x28, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b80*/                   ISETP.GE.U32.AND.EX P1, PT, R58, RZ, PT, P0 ;
        /*2b90*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ba0*/                   SEL R11, RZ, 0x10, P1 ;
        /*2bb0*/                   SEL R10, RZ, 0x10, P3 ;
        /*2bc0*/                   SEL R11, R11, RZ, !P2 ;
        /*2bd0*/                   SEL R10, R10, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2be0*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2bf0*/                   ISETP.NE.U32.AND P5, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c00*/                   LOP3.LUT R11, R59, 0x30, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c10*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*2c20*/                   SEL R10, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c30*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c40*/                   SEL R10, R10, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c50*/                   ISETP.GE.U32.AND.EX P1, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c60*/                   ISETP.NE.U32.AND P4, PT, R10, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c70*/                   LOP3.LUT R11, R59, 0x38, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c80*/                   IADD3 R10, P6, PT, R3, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c90*/                   SEL R12, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ca0*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2cb0*/                   IMAD.X R11, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cc0*/                   SEL R13, R12, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2cd0*/                   IADD3 R12, P6, PT, R3, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ce0*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cf0*/                   LDGSTS.E.BYPASS.128 [R54+0xc00], desc[UR6][R10.64], P3 ;
        /*2d00*/                   ISETP.NE.U32.AND P1, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d10*/                   IMAD.X R13, RZ, RZ, R15, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d20*/                   SEL R15, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d30*/                   IADD3 R14, P0, PT, R3, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d40*/                   SEL R17, R15, RZ, !P2 ;
        /*2d50*/                   LDGSTS.E.BYPASS.128 [R54+0x1000], desc[UR6][R12.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d60*/                   IADD3 R16, P6, PT, R3, R22, RZ ;
        /*2d70*/                   IMAD.X R15, RZ, RZ, R19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d80*/                   ISETP.NE.U32.AND P0, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2d90*/                   LOP3.LUT R11, R59, 0x1c, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2da0*/                   IMAD.X R17, RZ, RZ, R23, P6 ;
        /*2db0*/                   IADD3 R10, P6, PT, R3, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2dc0*/                   LDGSTS.E.BYPASS.128 [R54+0x1400], desc[UR6][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2dd0*/                   ISETP.GE.U32.AND P4, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2de0*/                   LOP3.LUT R21, R59, 0xc, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2df0*/                   IMAD.X R11, RZ, RZ, R39, P6 ;
        /*2e00*/                   IADD3 R12, P6, PT, R3, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e10*/                   LDGSTS.E.BYPASS.128 [R54+0x1800], desc[UR6][R16.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e20*/                   ISETP.GE.U32.AND P3, PT, R21, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2e30*/                   LOP3.LUT R19, R59, 0x14, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e40*/                   IMAD.X R13, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e50*/                   IADD3 R45, P1, PT, R45, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e60*/                   LDGSTS.E.BYPASS.128 [R54+0x1c00], desc[UR6][R10.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e70*/                   IADD3 R14, P6, PT, R3, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e80*/                   ISETP.GE.U32.AND.EX P3, PT, R58, RZ, PT, P3 ;
        /*2e90*/                   IMAD.X R44, RZ, RZ, R44, P1 ;
        /*2ea0*/                   ISETP.GE.U32.AND P5, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2eb0*/                   IMAD.X R15, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2ec0*/                   LOP3.LUT R17, R59, 0x2c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ed0*/                   IADD3 R16, P6, PT, R3, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ee0*/                   ISETP.GE.U32.AND P1, PT, R45, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ef0*/                   SEL R18, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f00*/                   ISETP.GE.U32.AND P3, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2f10*/                   IMAD.X R17, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f20*/                   ISETP.GE.U32.AND.EX P5, PT, R58, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2f30*/                   LOP3.LUT R19, R59, 0x24, R2, 0xfe, !PT ;
        /*2f40*/                   LOP3.LUT R11, R59, 0x3c, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2f50*/                   IADD3 R10, P6, PT, R3, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f60*/                   ISETP.GE.U32.AND.EX P1, PT, R44, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f70*/                   SEL R22, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f80*/                   ISETP.GE.U32.AND P0, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2f90*/                   LOP3.LUT R21, R59, 0x34, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2fa0*/                   ISETP.GE.U32.AND P5, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2fb0*/                   IMAD.X R11, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2fc0*/                   SEL R19, RZ, 0x10, P1 ;
        /*2fd0*/                   SEL R20, R18, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2fe0*/                   ISETP.GE.U32.AND.EX P4, PT, R58, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ff0*/                   IADD3 R18, P6, PT, R3, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3000*/                   ISETP.GE.U32.AND P1, PT, R21, R52, PT ;
        /*3010*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3020*/                   SEL R21, R19, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3030*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3040*/                   SEL R24, RZ, 0x10, P4 ;
        /*3050*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
        /*3060*/                   SEL R25, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3070*/                   IADD3 R20, P6, PT, R3, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3080*/                   ISETP.NE.U32.AND P0, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3090*/                   ISETP.GE.U32.AND.EX P3, PT, R58, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30a0*/                   IMAD.X R21, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30b0*/                   SEL R23, R22, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30c0*/                   IADD3 R22, P6, PT, R3, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30d0*/                   SEL R26, RZ, 0x10, P3 ;
        /*30e0*/                   SEL R24, R24, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*30f0*/                   ISETP.GE.U32.AND.EX P1, PT, R58, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3100*/                   LDGSTS.E.BYPASS.128 [R55], desc[UR6][R12.64], P0 ;
        /*3110*/                   ISETP.NE.U32.AND P3, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3120*/                   IMAD.X R23, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3130*/                   SEL R25, R25, RZ, !P2 ;
        /*3140*/                   LDGSTS.E.BYPASS.128 [R55+0x400], desc[UR6][R14.64], P4 ;
        /*3150*/                   SEL R26, R26, RZ, !P2 ;
        /*3160*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*3170*/                   SEL R24, RZ, 0x10, P1 ;
        /*3180*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
        /*3190*/                   ISETP.NE.U32.AND P0, PT, R26, RZ, PT ;
        /*31a0*/                   LDGSTS.E.BYPASS.128 [R55+0x800], desc[UR6][R16.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31b0*/                   ISETP.GE.U32.AND.EX P5, PT, R58, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*31c0*/                   SEL R25, R24, RZ, !P2 ;
        /*31d0*/                   SEL R27, RZ, 0x10, P5 ;
        /*31e0*/                   LDGSTS.E.BYPASS.128 [R55+0xc00], desc[UR6][R10.64], P6 ;
        /*31f0*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
        /*3200*/                   SEL R27, R27, RZ, !P2 ;
        /*3210*/                   LDGSTS.E.BYPASS.128 [R55+0x1000], desc[UR6][R18.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3220*/                   IADD3 R24, P2, PT, R3, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3230*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
        /*3240*/                   LDGSTS.E.BYPASS.128 [R55+0x1400], desc[UR6][R20.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3250*/                   IADD3 R57, P0, PT, R57, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3260*/                   IMAD.X R25, RZ, RZ, R43, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3270*/                   IADD3 R59, P1, PT, R59, 0x40, RZ ;
        /*3280*/                   IADD3 R82, P2, PT, R82, 0x100, RZ ;
        /*3290*/                   IMAD.X R56, RZ, RZ, R56, P0 ;
        /*32a0*/                   ISETP.NE.U32.AND P0, PT, R4, R57, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32b0*/                   LDGSTS.E.BYPASS.128 [R55+0x1800], desc[UR6][R22.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*32c0*/                   IMAD.X R58, RZ, RZ, R58, P1 ;
        /*32d0*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R56, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32e0*/                   LDGSTS.E.BYPASS.128 [R55+0x1c00], desc[UR6][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*32f0*/                   IMAD.X R79, RZ, RZ, R83, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3300*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3310*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3320*/                   DEPBAR.LE SB0, 0x0 ;
        /*3330*/                   WARPSYNC.ALL ;
        /*3340*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3350*/                   EXIT ;
.L_x_2:
        /*3360*/                   BRA `(.L_x_2);
        /*3370*/                   NOP;
        /*3380*/                   NOP;
        /*3390*/                   NOP;
        /*33a0*/                   NOP;
        /*33b0*/                   NOP;
        /*33c0*/                   NOP;
        /*33d0*/                   NOP;
        /*33e0*/                   NOP;
        /*33f0*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
