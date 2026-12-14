// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/bf210397.ptx
// PTX SHA-256 3d69d1938624e01b02ce16f9baf4d7d2353d361e8c9fc4598abd9850a7a3f5e1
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
        /*0010*/                   S2R R15, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0020*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0030*/                   S2R R0, SR_TID.X ;
        /*0040*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0050*/                   IMAD.SHL.U32 R11, R15, 0x2, RZ ;
        /*0060*/                   LOP3.LUT R3, R11, 0x1, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0070*/                   LEA R2, P0, R3, UR4, 0x2 ;
        /*0080*/                   LEA.HI.X.SX32 R3, R3, UR5, 0x2, P0 ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0090*/                   LDG.E R2, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00a0*/                   SHF.R.U32.HI R44, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00b0*/                   S2R R10, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00c0*/                   SGXT.U32 R44, R44, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*00d0*/                   LOP3.LUT R4, R44, R11, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*00e0*/                   LEA R16, P1, R4, UR4, 0x2 ;
        /*00f0*/                   LEA.HI.X.SX32 R17, R4, UR5, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0100*/                   IMAD.SHL.U32 R45, R10, 0x80, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0110*/                   SHFL.BFLY PT, R5, R2, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0120*/                   IMNMX R52, R2, R5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0130*/                   ISETP.GE.AND P0, PT, R45, R52, PT ;
        /*0140*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0150*/                   LDC.64 R60, c[0x0][0x3b0] ;
        /*0160*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0170*/                   SHF.R.U32.HI R2, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0180*/                   IMAD.SHL.U32 R8, R0, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0190*/                   IADD3 R3, PT, PT, R52, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01a0*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01b0*/                   SGXT.U32 R2, R2, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*01c0*/                   IMAD.SHL.U32 R47, R10, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01d0*/                   SHF.R.S32.HI R4, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*01e0*/                   LDC.64 R18, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*01f0*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0200*/                   LOP3.LUT R27, R45, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0210*/                   LDC.64 R6, c[0x0][0x390] ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0220*/                   IMAD.HI.U32 R14, R27, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0230*/                   LDG.E R53, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0240*/                   SHF.R.U32.HI R30, RZ, 0x8, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0250*/                   IMAD R5, R11, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0260*/                   IMAD R12, R2, R19, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0270*/                   SHF.R.S32.HI R9, RZ, 0x1f, R5.reuse ;
        /*0280*/                   IADD3 R20, P0, P1, R12, UR4, R5 ;
        /*0290*/                   SHF.R.S32.HI R12, RZ, 0x1f, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02a0*/                   LEA.HI R5, R4, R3, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*02b0*/                   LOP3.LUT R3, R8, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*02c0*/                   IMAD R8, R15, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02d0*/                   IADD3.X R12, PT, PT, R12, UR5, R9, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*02e0*/                   IMAD.MOV.U32 R33, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*02f0*/                   LOP3.LUT R9, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0300*/                   IMAD.MOV.U32 R35, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0310*/                   IADD3 R4, PT, PT, R47, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0320*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0330*/                   SHF.R.S32.HI R5, RZ, 0x6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0340*/                   IADD3 R20, P0, PT, R3, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0350*/                   LOP3.LUT R29, R45, 0x20, R9, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0360*/                   IMNMX R4, R4, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0370*/                   IMAD.X R21, RZ, RZ, R12, P0 ;
        /*0380*/                   IADD3 R12, P0, PT, R20, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0390*/                   IMAD.HI.U32 R5, R29, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*03a0*/                   IMNMX R4, R4, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03b0*/                   LEA.HI.X.SX32 R13, R18, R21, 0x1, P0 ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*03c0*/                   ISETP.GE.AND P0, PT, R47, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03d0*/                   LDG.E.128 R20, desc[UR6][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*03e0*/                   SHF.R.U32.HI R28, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03f0*/                   LEA R5, P3, R8, R6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0400*/                   IMNMX.U32 R14, R30, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0410*/                   ISETP.LT.U32.AND P1, PT, R27, R52, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0420*/                   IMNMX.U32 R15, R28, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0430*/                   ISETP.LT.U32.AND P2, PT, R29, R52, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0440*/                   LEA.HI.X.SX32 R6, R8, R7, 0x2, P3 ;
        /*0450*/                   LEA R18, P3, R14.reuse, R5.reuse, 0x2 ;
        /*0460*/                   LEA R24, P4, R15.reuse, R5, 0x2 ;
        /*0470*/                   LEA.HI.X R19, R14, R6.reuse, RZ, 0x2, P3 ;
        /*0480*/                   LEA.HI.X R25, R15, R6, RZ, 0x2, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0490*/                   LDG.E.128 R12, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*04a0*/               @P1 LDG.E R33, desc[UR6][R18.64] ;
        /*04b0*/               @P2 LDG.E R35, desc[UR6][R24.64] ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04c0*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*04d0*/                   LOP3.LUT R8, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04e0*/                   IMAD.SHL.U32 R7, R9, 0x20, RZ ;
        /*04f0*/                   IMAD.SHL.U32 R26, R8, 0x4, RZ ;
        /*0500*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0510*/                   IMAD R24, R28, -0x110, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0520*/                   LOP3.LUT R34, R7, R26, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0530*/                   IMAD R26, R30, -0x110, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0540*/                   IMAD R7, R26, R61.reuse, RZ ;
        /*0550*/                   IMAD R61, R24, R61, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0560*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0570*/                   SHF.R.S32.HI R37, RZ, 0x1f, R7 ;
        /*0580*/                   SHF.R.S32.HI R39, RZ, 0x1f, R61 ;
        /*0590*/                   IMAD.SHL.U32 R8, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*05a0*/                   SEL R46, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*05b0*/                   LOP3.LUT R51, R45, 0x38, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05c0*/                   F2FP.F16.E4M3.UNPACK_B R16, R20.reuse ;
        /*05d0*/                   F2FP.F16.E4M3.UNPACK_B R17, R20.H1 ;
        /*05e0*/                   F2FP.F16.E4M3.UNPACK_B R18, R21.reuse ;
        /*05f0*/                   F2FP.F16.E4M3.UNPACK_B R19, R21.H1 ;
        /*0600*/                   F2FP.F16.E4M3.UNPACK_B R28, R22.reuse ;
        /*0610*/                   F2FP.F16.E4M3.UNPACK_B R29, R22.H1 ;
        /*0620*/                   F2FP.F16.E4M3.UNPACK_B R30, R23.reuse ;
        /*0630*/                   F2FP.F16.E4M3.UNPACK_B R31, R23.H1 ;
        /*0640*/                   F2FP.F16.E4M3.UNPACK_B R20, R12.reuse ;
        /*0650*/                   F2FP.F16.E4M3.UNPACK_B R21, R12.H1 ;
        /*0660*/                   F2FP.F16.E4M3.UNPACK_B R22, R13.reuse ;
        /*0670*/                   F2FP.F16.E4M3.UNPACK_B R23, R13.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0680*/                   IMAD.WIDE R12, R33, R60, RZ ;
        /*0690*/                   IMAD.WIDE R32, R35, R60, RZ ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*06a0*/                   STS.128 [R34+UR4+0x2010], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*06b0*/                   F2FP.F16.E4M3.UNPACK_B R24, R14.reuse ;
        /*06c0*/                   F2FP.F16.E4M3.UNPACK_B R25, R14.H1 ;
        /*06d0*/                   F2FP.F16.E4M3.UNPACK_B R26, R15.reuse ;
        /*06e0*/                   F2FP.F16.E4M3.UNPACK_B R27, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*06f0*/                   STS.128 [R34+UR4+0x2000], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0700*/                   IADD3 R28, P1, P2, R7, UR8, R12 ;
        /*0710*/                   IADD3 R30, P3, P4, R61, UR8, R32 ;
        /*0720*/                   IMAD.SHL.U32 R7, R9, 0x10, RZ ;
        /*0730*/                   IADD3.X R29, PT, PT, R37, UR9, R13, P1, P2 ;
        /*0740*/                   IADD3.X R31, PT, PT, R39, UR9, R33, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0750*/                   STS.128 [R34+UR4+0x2400], R20 ;
        /*0760*/                   STS.128 [R34+UR4+0x2410], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0770*/                   STS.128 [R7+UR4+0x2800], R28 ;
        /*0780*/                   NOP ;
        /*0790*/                   LDS.128 R12, [R8+UR4+0x2800] ;
        /*07a0*/                   LDS.128 R16, [R8+UR4+0x2880] ;
        /*07b0*/                   LDS.128 R20, [R8+UR4+0x2900] ;
        /*07c0*/                   LDS.128 R24, [R8+UR4+0x2980] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*07d0*/                   LOP3.LUT R33, R2, R45, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*07e0*/                   LOP3.LUT R29, R45, 0x20, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07f0*/                   LDS.128 R40, [R8+UR4+0x29c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0800*/                   ISETP.GE.U32.AND P1, PT, R33, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0810*/                   LOP3.LUT R35, R45.reuse, 0x8, R2.reuse, 0xfe, !PT ;
        /*0820*/                   LOP3.LUT R37, R45, 0x10, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0830*/                   SEL R28, R46, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0840*/                   ISETP.GE.U32.AND P2, PT, R29, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0850*/                   LOP3.LUT R29, R45, 0x28, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0860*/                   ISETP.GE.U32.AND P4, PT, R35, R52.reuse, PT ;
        /*0870*/                   ISETP.GE.U32.AND P5, PT, R37, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0880*/                   ISETP.NE.U32.AND P1, PT, R28, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0890*/                   LDS.128 R36, [R8+UR4+0x2940] ;
        /*08a0*/                   IADD3 R12, P0, PT, R3.reuse, R12, RZ ;
        /*08b0*/                   IADD3 R16, P6, PT, R3, R16, RZ ;
        /*08c0*/                   IMAD.X R13, RZ, RZ, R13, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*08d0*/                   ISETP.GE.U32.AND P0, PT, R29, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08e0*/                   SEL R28, R46.reuse, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08f0*/                   IMAD.X R17, RZ, RZ, R17, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0900*/                   SEL R29, R46, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0910*/                   IADD3 R48, P6, PT, R3, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0920*/                   LOP3.LUT R54, R7, R8, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0930*/                   LOP3.LUT R33, R45, 0x18, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0940*/                   IMAD.X R49, RZ, RZ, R21, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0950*/                   ISETP.NE.U32.AND P5, PT, R28, RZ, PT ;
        /*0960*/                   ISETP.NE.U32.AND P4, PT, R29, RZ, PT ;
        /*0970*/                   IADD3 R54, PT, PT, R54, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0980*/                   LDS.128 R28, [R8+UR4+0x2840] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0990*/                   LOP3.LUT R21, R45, 0x30, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*09a0*/                   ISETP.GE.U32.AND P3, PT, R33, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09b0*/                   LDS.128 R32, [R8+UR4+0x28c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*09c0*/                   ISETP.GE.U32.AND P6, PT, R21, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*09d0*/                   LOP3.LUT R21, R2, 0x4, R45, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09e0*/              @!PT LDS RZ, [RZ] ;
        /*09f0*/              @!PT LDS RZ, [RZ] ;
        /*0a00*/              @!PT LDS RZ, [RZ] ;
        /*0a10*/                   LDGSTS.E.BYPASS.128 [R54], desc[UR6][R12.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a20*/                   IADD3 R20, P1, PT, R3, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a30*/                   SEL R24, R46, RZ, !P3 ;
        /*0a40*/                   LDGSTS.E.BYPASS.128 [R54+0x400], desc[UR6][R16.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a50*/                   ISETP.GE.U32.AND P3, PT, R21, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a60*/                   IMAD.X R21, RZ, RZ, R25, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a70*/                   ISETP.NE.U32.AND P1, PT, R24, RZ, PT ;
        /*0a80*/                   LDGSTS.E.BYPASS.128 [R54+0x800], desc[UR6][R48.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a90*/                   IADD3 R14, P4, PT, R3.reuse, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0aa0*/                   SEL R12, R46, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ab0*/                   IADD3 R16, P2, PT, R3, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ac0*/                   SEL R18, R46, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ad0*/                   LOP3.LUT R13, R45, 0xc, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ae0*/                   LDGSTS.E.BYPASS.128 [R54+0xc00], desc[UR6][R20.64], P1 ;
        /*0af0*/                   ISETP.NE.U32.AND P0, PT, R12, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b00*/                   IMAD.X R17, RZ, RZ, R19, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b10*/                   ISETP.GE.U32.AND P5, PT, R51, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b20*/                   SEL R12, R46, RZ, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b30*/                   IMAD.X R15, RZ, RZ, R15, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b40*/                   ISETP.NE.U32.AND P2, PT, R18, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b50*/                   ISETP.GE.U32.AND P4, PT, R13, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b60*/                   SEL R13, R46, RZ, !P5 ;
        /*0b70*/                   ISETP.NE.U32.AND P1, PT, R12, RZ, PT ;
        /*0b80*/                   LDGSTS.E.BYPASS.128 [R54+0x1000], desc[UR6][R14.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b90*/                   IADD3 R18, P6, PT, R3, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ba0*/                   ISETP.NE.U32.AND P5, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0bb0*/                   LOP3.LUT R13, R45.reuse, 0x14, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bc0*/                   IMAD.X R19, RZ, RZ, R23, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0bd0*/                   LOP3.LUT R23, R45, 0x1c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0be0*/                   LDGSTS.E.BYPASS.128 [R54+0x1400], desc[UR6][R16.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bf0*/                   IADD3 R22, P6, PT, R3, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c00*/                   ISETP.GE.U32.AND P0, PT, R13, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c10*/                   LDGSTS.E.BYPASS.128 [R54+0x1800], desc[UR6][R18.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c20*/                   LOP3.LUT R13, R45, 0x24, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c30*/                   ISETP.GE.U32.AND P2, PT, R23, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c40*/                   IMAD.X R23, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c50*/                   ISETP.GE.U32.AND P1, PT, R13, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c60*/                   LOP3.LUT R13, R45, 0x2c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c70*/                   IADD3 R12, P6, PT, R3, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c80*/                   LDGSTS.E.BYPASS.128 [R54+0x1c00], desc[UR6][R22.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c90*/                   ISETP.GE.U32.AND P5, PT, R13, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ca0*/                   LOP3.LUT R15, R45, 0x3c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cb0*/                   IMAD.X R13, RZ, RZ, R29, P6 ;
        /*0cc0*/                   IADD3 R14, P6, PT, R3, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cd0*/                   SEL R17, R46.reuse, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ce0*/                   ISETP.GE.U32.AND P3, PT, R15, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cf0*/                   IMAD.X R15, RZ, RZ, R33, P6 ;
        /*0d00*/                   IADD3 R16, P6, PT, R3, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d10*/                   SEL R22, R46, RZ, !P0 ;
        /*0d20*/                   ISETP.NE.U32.AND P0, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d30*/                   IMAD.X R17, RZ, RZ, R37, P6 ;
        /*0d40*/                   IADD3 R18, P6, PT, R3.reuse, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d50*/                   SEL R23, R46.reuse, RZ, !P2 ;
        /*0d60*/                   SEL R21, R46, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d70*/                   IADD3 R20, P2, PT, R3, R30, RZ ;
        /*0d80*/                   IMAD.X R19, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d90*/                   LOP3.LUT R55, R7, 0x240, R8, 0x96, !PT ;
        /*0da0*/                   ISETP.NE.U32.AND P6, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0db0*/                   IMAD.X R21, RZ, RZ, R31, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0dc0*/                   LOP3.LUT R45, R45, 0x34, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0dd0*/                   ISETP.NE.U32.AND P2, PT, R22, RZ, PT ;
        /*0de0*/                   IADD3 R55, PT, PT, R55, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0df0*/                   ISETP.GE.U32.AND P4, PT, R45, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e00*/                   SEL R22, R46, RZ, !P1 ;
        /*0e10*/                   LDGSTS.E.BYPASS.128 [R55], desc[UR6][R12.64], P0 ;
        /*0e20*/                   ISETP.NE.U32.AND P0, PT, R23, RZ, PT ;
        /*0e30*/                   SEL R23, R46.reuse, RZ, !P5 ;
        /*0e40*/                   LDGSTS.E.BYPASS.128 [R55+0x400], desc[UR6][R14.64], P6 ;
        /*0e50*/                   SEL R24, R46.reuse, RZ, !P4 ;
        /*0e60*/                   SEL R46, R46, RZ, !P3 ;
        /*0e70*/                   LDGSTS.E.BYPASS.128 [R55+0x800], desc[UR6][R16.64], P2 ;
        /*0e80*/                   ISETP.NE.U32.AND P1, PT, R22, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e90*/                   IADD3 R22, P4, PT, R3.reuse, R34, RZ ;
        /*0ea0*/                   IADD3 R12, P3, PT, R3, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0eb0*/                   LDGSTS.E.BYPASS.128 [R55+0xc00], desc[UR6][R18.64], P0 ;
        /*0ec0*/                   ISETP.NE.U32.AND P6, PT, R23, RZ, PT ;
        /*0ed0*/                   ISETP.NE.U32.AND P5, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ee0*/                   IMAD.X R13, RZ, RZ, R39, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ef0*/                   ISETP.NE.U32.AND P2, PT, R46, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f00*/                   IMAD.X R23, RZ, RZ, R35, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f10*/                   ISETP.GE.AND P3, PT, R47, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f20*/                   LDGSTS.E.BYPASS.128 [R55+0x1000], desc[UR6][R20.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f30*/                   IADD3 R24, P4, PT, R3, R42, RZ ;
        /*0f40*/                   IMAD.X R25, RZ, RZ, R43, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f50*/                   LDGSTS.E.BYPASS.128 [R55+0x1400], desc[UR6][R22.64], P6 ;
        /*0f60*/                   LDGSTS.E.BYPASS.128 [R55+0x1800], desc[UR6][R12.64], P5 ;
        /*0f70*/                   LDGSTS.E.BYPASS.128 [R55+0x1c00], desc[UR6][R24.64], P2 ;
        /*0f80*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f90*/               @P3 BRA `(.L_x_0) ;
        /*0fa0*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0fb0*/                   LOP3.LUT R80, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fc0*/                   IMAD.WIDE.U32 R58, R10, 0x80, RZ ;
        /*0fd0*/                   LOP3.LUT R15, R0.reuse, 0x10, RZ, 0xc0, !PT ;
        /*0fe0*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0ff0*/                   LOP3.LUT R16, R0, 0xe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1000*/                   IMAD.WIDE.U32 R56, R10, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*1010*/                   LOP3.LUT R14, R0.reuse, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1020*/                   LOP3.LUT R69, R0, 0xc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1030*/                   IMAD.IADD R44, R44, 0x1, R11 ;
        /*1040*/                   LOP3.LUT R61, R58, 0x40, RZ, 0xfc, !PT ;
        /*1050*/                   IMAD.WIDE.U32 R10, R10, 0x200, RZ ;
        /*1060*/                   SHF.R.S32.HI R60, RZ, 0x1f, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1070*/                   IADD3 R78, PT, PT, R4, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1080*/                   IMAD.WIDE.U32 R12, R80, 0x10, RZ ;
        /*1090*/                   SHF.R.S32.HI R58, RZ, 0x1f, R53 ;
        /*10a0*/                   IMAD R44, R44, UR5, RZ ;
        /*10b0*/                   LOP3.LUT R19, R10, R12, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10c0*/                   IMAD R10, R16, 0x10, R15.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*10d0*/                   LOP3.LUT R13, R11, R13, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10e0*/                   IMAD R17, R14, 0x8, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*10f0*/                   IMAD.SHL.U32 R14, R44, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1100*/                   IMAD.SHL.U32 R11, R0, 0x40, RZ ;
        /*1110*/                   IMAD.U32 R69, R10, 0x2, R69 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1120*/                   IADD3 R14, P0, P1, R14, UR8, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1130*/                   IMAD.SHL.U32 R10, R80, 0x80, RZ ;
        /*1140*/                   LOP3.LUT R11, R11, 0x700, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1150*/                   IMAD.HI R44, R44, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1160*/                   LOP3.LUT R68, R69, 0x4, RZ, 0x3c, !PT ;
        /*1170*/                   LOP3.LUT R77, R10, R3, RZ, 0xfc, !PT ;
        /*1180*/                   IMAD R17, R17, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1190*/                   IADD3.X R44, PT, PT, R44, UR9, R13, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*11a0*/                   IMAD R73, R80, 0x8, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11b0*/                   IADD3 R82, P0, PT, R14, 0xc, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*11c0*/                   IMAD.SHL.U32 R65, R17, 0x2, RZ ;
        /*11d0*/                   LOP3.LUT R77, R77, 0x10, R0, 0x78, !PT ;
        /*11e0*/                   LOP3.LUT R72, R73.reuse, 0x20, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11f0*/                   IMAD.X R79, RZ, RZ, R44, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1200*/                   LOP3.LUT R71, R73, 0x40, RZ, 0x3c, !PT ;
        /*1210*/                   LOP3.LUT R70, R73, 0x60, RZ, 0x3c, !PT ;
        /*1220*/                   LOP3.LUT R67, R69.reuse, 0x8, RZ, 0x3c, !PT ;
        /*1230*/                   LOP3.LUT R66, R69, 0xc, RZ, 0x3c, !PT ;
        /*1240*/                   LOP3.LUT R76, R77.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1250*/                   LOP3.LUT R75, R77.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1260*/                   LOP3.LUT R74, R77, 0x60, RZ, 0x3c, !PT ;
        /*1270*/                   LOP3.LUT R64, R65.reuse, 0x84, RZ, 0x3c, !PT ;
        /*1280*/                   LOP3.LUT R63, R65.reuse, 0x108, RZ, 0x3c, !PT ;
        /*1290*/                   LOP3.LUT R62, R65, 0x18c, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*12a0*/                   DEPBAR.LE SB0, 0x0 ;
        /*12b0*/                   WARPSYNC.ALL ;
        /*12c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*12d0*/                   IMAD.MOV.U32 R83, RZ, RZ, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*12e0*/                   LDS.64 R44, [R73+UR4+0x2000] ;
        /*12f0*/                   LDS.64 R14, [R72+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1300*/                   LDSM.16.M88.4 R24, [R77+UR4] ;
        /*1310*/                   LDSM.16.M88.4 R16, [R77+UR4+0x800] ;
        /*1320*/                   LDSM.16.M88.4 R32, [R77+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1330*/                   LDS.64 R12, [R70+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1340*/                   LDSM.16.M88.4 R40, [R77+UR4+0x1800] ;
        /*1350*/                   IMAD.MOV.U32 R10, RZ, RZ, R44 ;
        /*1360*/                   IMAD.MOV.U32 R36, RZ, RZ, R44 ;
        /*1370*/                   IMAD.MOV.U32 R11, RZ, RZ, R14.reuse ;
        /*1380*/                   IMAD.MOV.U32 R37, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1390*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*13a0*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*13b0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*13c0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*13d0*/                   F2FP.F16.E4M3.UNPACK_B R20, R16 ;
        /*13e0*/                   F2FP.F16.E4M3.UNPACK_B R21, R17 ;
        /*13f0*/                   F2FP.F16.E4M3.UNPACK_B R22, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1400*/                   HMMA.16816.F32 R28, R28, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1410*/                   F2FP.F16.E4M3.UNPACK_B R23, R19 ;
        /*1420*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1430*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1440*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1450*/                   HMMA.16816.F32 R20, R20, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1460*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1470*/                   IMAD.MOV.U32 R10, RZ, RZ, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1480*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1490*/                   IMAD.MOV.U32 R11, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14a0*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*14b0*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
        /*14c0*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14d0*/                   HMMA.16816.F32 R28, R24, R10.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14e0*/                   F2FP.F16.E4M3.UNPACK_B R24, R32 ;
        /*14f0*/                   F2FP.F16.E4M3.UNPACK_B R25, R33 ;
        /*1500*/                   F2FP.F16.E4M3.UNPACK_B R26, R34 ;
        /*1510*/                   F2FP.F16.E4M3.UNPACK_B R27, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1520*/                   HMMA.16816.F32 R16, R16, R10, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1530*/                   LDS.64 R10, [R71+UR4+0x2000] ;
        /*1540*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1550*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1560*/                   LDSM.16.M88.4 R20, [R76+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1570*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1580*/                   HMMA.16816.F32 R24, R24, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1590*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*15a0*/                   IMAD.MOV.U32 R36, RZ, RZ, R45 ;
        /*15b0*/                   IMAD.MOV.U32 R37, RZ, RZ, R15 ;
        /*15c0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*15d0*/                   HMMA.16816.F32 R24, R32, R36, R24 ;
        /*15e0*/                   IMAD.MOV.U32 R37, RZ, RZ, R12 ;
        /*15f0*/                   IMAD.MOV.U32 R36, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1600*/                   F2FP.F16.E4M3.UNPACK_B R32, R20 ;
        /*1610*/                   F2FP.F16.E4M3.UNPACK_B R33, R21 ;
        /*1620*/                   F2FP.F16.E4M3.UNPACK_B R34, R22 ;
        /*1630*/                   F2FP.F16.E4M3.UNPACK_B R35, R23 ;
        /*1640*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1650*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1660*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1670*/                   HMMA.16816.F32 R28, R32, R36, R28 ;
        /*1680*/                   IMAD.MOV.U32 R36, RZ, RZ, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1690*/                   F2FP.F16.E4M3.UNPACK_B R32, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16a0*/                   IMAD.MOV.U32 R37, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16b0*/                   F2FP.F16.E4M3.UNPACK_B R33, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16c0*/                   IMAD.MOV.U32 R14, RZ, RZ, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16d0*/                   F2FP.F16.E4M3.UNPACK_B R34, R42 ;
        /*16e0*/                   F2FP.F16.E4M3.UNPACK_B R35, R43 ;
        /*16f0*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1700*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1710*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1720*/                   HMMA.16816.F32 R32, R32, R36, RZ ;
        /*1730*/                   LDSM.16.M88.4 R36, [R76+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1740*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
        /*1750*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1760*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1770*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
        /*1780*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*1790*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*17a0*/                   HMMA.16816.F32 R28, R20, R14, R28 ;
        /*17b0*/                   LDSM.16.M88.4 R20, [R76+UR4+0x1000] ;
        /*17c0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
        /*17d0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17e0*/                   F2FP.F16.E4M3.UNPACK_B R40, R36 ;
        /*17f0*/                   F2FP.F16.E4M3.UNPACK_B R41, R37 ;
        /*1800*/                   F2FP.F16.E4M3.UNPACK_B R42, R38 ;
        /*1810*/                   F2FP.F16.E4M3.UNPACK_B R43, R39 ;
        /*1820*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1830*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1840*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1850*/                   HMMA.16816.F32 R40, R40, R14, R16 ;
        /*1860*/                   LDSM.16.M88.4 R16, [R76+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1870*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1880*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*1890*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*18a0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*18b0*/                   HMMA.16816.F32 R36, R36, R14, R40 ;
        /*18c0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R40, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18e0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R41, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1900*/                   IMAD.MOV.U32 R12, RZ, RZ, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R42, R22 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R43, R23 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1960*/                   HMMA.16816.F32 R24, R40, R14, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R40, R16 ;
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R41, R17 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R42, R18 ;
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R43, R19 ;
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19f0*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a00*/                   LDS.64 R14, [R73+UR4+0x2080] ;
        /*1a10*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a20*/                   HMMA.16816.F32 R40, R20, R12.reuse, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a30*/                   LDS.64 R20, [R72+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a40*/                   LDSM.16.M88.4 R24, [R75+UR4] ;
        /*1a50*/                   HMMA.16816.F32 R32, R16, R12, R32 ;
        /*1a60*/                   LDSM.16.M88.4 R16, [R75+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a70*/                   LDS.64 R12, [R70+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a80*/                   IMAD.MOV.U32 R10, RZ, RZ, R14 ;
        /*1a90*/                   IMAD.MOV.U32 R11, RZ, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1aa0*/                   F2FP.F16.E4M3.UNPACK_B R44, R24 ;
        /*1ab0*/                   F2FP.F16.E4M3.UNPACK_B R45, R25 ;
        /*1ac0*/                   F2FP.F16.E4M3.UNPACK_B R46, R26 ;
        /*1ad0*/                   F2FP.F16.E4M3.UNPACK_B R47, R27 ;
        /*1ae0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1af0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1b00*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b10*/                   HMMA.16816.F32 R44, R44, R10, R28 ;
        /*1b20*/                   LDSM.16.M88.4 R28, [R75+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b30*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b40*/                   IMAD.MOV.U32 R10, RZ, RZ, R15 ;
        /*1b50*/                   IMAD.MOV.U32 R11, RZ, RZ, R21 ;
        /*1b60*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1b70*/                   HMMA.16816.F32 R24, R24, R10, R44 ;
        /*1b80*/                   IMAD.MOV.U32 R10, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b90*/                   F2FP.F16.E4M3.UNPACK_B R44, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ba0*/                   IMAD.MOV.U32 R11, RZ, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R45, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bc0*/                   IMAD.MOV.U32 R20, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R46, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1be0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R47, R19 ;
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c30*/                   HMMA.16816.F32 R36, R44, R10, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R44, R28 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R45, R29 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R46, R30 ;
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R47, R31 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
        /*1ca0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cc0*/                   HMMA.16816.F32 R44, R44, R10, R40 ;
        /*1cd0*/                   LDSM.16.M88.4 R40, [R75+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ce0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cf0*/                   HMMA.16816.F32 R36, R16, R20.reuse, R36 ;
        /*1d00*/                   LDSM.16.M88.4 R16, [R74+UR4] ;
        /*1d10*/                   HMMA.16816.F32 R44, R28, R20, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d20*/                   F2FP.F16.E4M3.UNPACK_B R48, R40 ;
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R49, R41 ;
        /*1d40*/                   F2FP.F16.E4M3.UNPACK_B R50, R42 ;
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R51, R43 ;
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1d70*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1d80*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d90*/                   HMMA.16816.F32 R32, R48, R10, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1da0*/                   LDS.64 R10, [R71+UR4+0x2080] ;
        /*1db0*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R28, R16 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R29, R17 ;
        /*1de0*/                   F2FP.F16.E4M3.UNPACK_B R30, R18 ;
        /*1df0*/                   F2FP.F16.E4M3.UNPACK_B R31, R19 ;
        /*1e00*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*1e10*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*1e20*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
        /*1e30*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e40*/                   HMMA.16816.F32 R32, R40, R20, R32 ;
        /*1e50*/                   LDSM.16.M88.4 R20, [R74+UR4+0x800] ;
        /*1e60*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
        /*1e70*/                   HMMA.16816.F32 R28, R28, R14, R24 ;
        /*1e80*/                   LDSM.16.M88.4 R24, [R74+UR4+0x1000] ;
        /*1e90*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*1ea0*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*1eb0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1ec0*/                   HMMA.16816.F32 R16, R16, R14, R28 ;
        /*1ed0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ee0*/                   F2FP.F16.E4M3.UNPACK_B R28, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ef0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f00*/                   F2FP.F16.E4M3.UNPACK_B R29, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f10*/                   IMAD.MOV.U32 R12, RZ, RZ, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f20*/                   F2FP.F16.E4M3.UNPACK_B R30, R22 ;
        /*1f30*/                   F2FP.F16.E4M3.UNPACK_B R31, R23 ;
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1f50*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1f60*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f70*/                   HMMA.16816.F32 R36, R28, R14, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f80*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1f90*/                   FMNMX R16, RZ, R16, !PT ;
        /*1fa0*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*1fb0*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*1fc0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*1fd0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*1fe0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1ff0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*2000*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2010*/                   HMMA.16816.F32 R44, R28, R14, R44 ;
        /*2020*/                   LDSM.16.M88.4 R28, [R74+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2030*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*2040*/                   FMNMX R17, RZ, R17, !PT ;
        /*2050*/                   FMNMX R18, RZ, R18, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2060*/                   HMMA.16816.F32 R20, R20, R12, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2070*/                   FMNMX R19, RZ, R19, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2080*/                   FADD R16, R16, R17 ;
        /*2090*/                   FADD R18, R18, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*20a0*/                   SHFL.BFLY PT, R11, R16, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20b0*/                   HMMA.16816.F32 R24, R24, R12, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20c0*/                   FMNMX R20, RZ, R20, !PT ;
        /*20d0*/                   FMNMX R21, RZ, R21, !PT ;
        /*20e0*/                   FMNMX R22, RZ, R22, !PT ;
        /*20f0*/                   FMNMX R23, RZ, R23, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2100*/                   FADD R20, R20, R21 ;
        /*2110*/                   FADD R22, R22, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2120*/                   FMNMX R24, RZ, R24, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2130*/                   FADD R10, R16, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2140*/                   F2FP.F16.E4M3.UNPACK_B R40, R28 ;
        /*2150*/                   F2FP.F16.E4M3.UNPACK_B R41, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2160*/                   SHFL.BFLY PT, R17, R22, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2170*/                   F2FP.F16.E4M3.UNPACK_B R42, R30 ;
        /*2180*/                   F2FP.F16.E4M3.UNPACK_B R43, R31 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2190*/                   STS [R69+UR4+0x2800], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21a0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
        /*21b0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*21c0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21d0*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21e0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*21f0*/                   SHFL.BFLY PT, R15, R20, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2200*/                   FMNMX R25, RZ, R25, !PT ;
        /*2210*/                   FMNMX R26, RZ, R26, !PT ;
        /*2220*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2230*/                   FADD R24, R24, R25 ;
        /*2240*/                   FADD R26, R26, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2250*/                   SHFL.BFLY PT, R19, R24, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2260*/                   FADD R17, R22, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2270*/                   LOP3.LUT R27, R61.reuse, 0x20, R9, 0xfe, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2280*/                   SHFL.BFLY PT, R21, R26, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2290*/                   HMMA.16816.F32 R28, R28, R12, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*22a0*/                   SHFL.BFLY PT, R13, R18, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*22b0*/                   FADD R12, R20, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*22c0*/                   LEA R15, P1, R80, R61, 0x2 ;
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
        /*2380*/                   IADD3 R18, P0, PT, R61.reuse, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2390*/                   FADD R30, R30, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23a0*/                   LOP3.LUT R29, R61, 0x1f, R0, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*23b0*/                   SHFL.BFLY PT, R23, R28, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*23c0*/                   ISETP.GE.U32.AND P2, PT, R18, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23d0*/                   IMAD.X R14, RZ, RZ, R59, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*23e0*/                   IADD3.X R10, PT, PT, R59, -0x1, RZ, P0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*23f0*/                   SHFL.BFLY PT, R25, R30, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2400*/                   ISETP.GE.U32.AND.EX P2, PT, R10, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2410*/                   STS [R68+UR4+0x2800], R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2420*/                   IADD3 R10, P3, PT, R15, -0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2430*/                   STS [R67+UR4+0x2800], R12 ;
        /*2440*/                   ISETP.LT.U32.AND P1, PT, R10, R53.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2450*/                   IADD3 R10, P5, PT, R15.reuse, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2460*/                   IADD3 R12, P4, PT, R15, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2470*/                   FADD R16, R28, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2480*/                   IADD3.X R23, PT, PT, R14, -0x1, RZ, P3, !PT ;
        /*2490*/                   ISETP.LT.U32.AND P0, PT, R12, R53, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*24a0*/                   FADD R25, R30, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*24b0*/                   STS [R67+UR4+0x2810], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*24c0*/                   IADD3.X R13, PT, PT, R14, -0x1, RZ, P4, !PT ;
        /*24d0*/                   IADD3 R12, P6, PT, R15, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*24e0*/                   STS [R66+UR4+0x2800], R17 ;
        /*24f0*/                   ISETP.LT.AND.EX P0, PT, R13, R58, !P2, P0 ;
        /*2500*/                   ISETP.LT.U32.AND P4, PT, R12, R53, PT ;
        /*2510*/                   STS [R66+UR4+0x2810], R25 ;
        /*2520*/                   NOP ;
        /*2530*/                   LDS R11, [R65+UR4+0x2800] ;
        /*2540*/                   ISETP.LT.U32.AND P3, PT, R10, R53, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2550*/                   IMAD.HI.U32 R12, R29, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2560*/                   IADD3.X R15, PT, PT, R14.reuse, -0x1, RZ, P6, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2570*/                   LDS R19, [R64+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2580*/                   IADD3.X R13, PT, PT, R14, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2590*/                   IMAD.HI.U32 R10, R27, -0xf0f0f0f, RZ ;
        /*25a0*/                   ISETP.LT.AND.EX P1, PT, R23, R58.reuse, !P2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*25b0*/                   LDS R21, [R63+UR4+0x2800] ;
        /*25c0*/                   ISETP.LT.AND.EX P4, PT, R15, R58.reuse, !P2, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*25d0*/                   IMAD.MOV.U32 R23, RZ, RZ, RZ ;
        /*25e0*/                   ISETP.LT.AND.EX P3, PT, R13, R58, !P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*25f0*/                   LDS R17, [R62+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2600*/                   ISETP.GE.U32.AND P2, PT, R56, R78, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2610*/                   IMAD.MOV.U32 R25, RZ, RZ, RZ ;
        /*2620*/                   ISETP.LT.U32.AND P5, PT, R29, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2630*/                   ISETP.GE.U32.AND.EX P2, PT, R57, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2640*/                   SHF.R.U32.HI R18, RZ, 0x8, R12 ;
        /*2650*/                   SHF.R.U32.HI R16, RZ, 0x8, R10 ;
        /*2660*/                   ISETP.LT.U32.AND.EX P5, PT, R59, RZ, !P2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2670*/                   IMNMX.U32 R10, R18, 0x3c3, PT ;
        /*2680*/                   IMNMX.U32 R13, R16, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2690*/                   LEA R14, P6, R10, R5, 0x2 ;
        /*26a0*/                   LEA.HI.X R15, R10, R6, RZ, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*26b0*/               @P0 STG.E desc[UR6][R82.64+-0xc], R11 ;
        /*26c0*/                   ISETP.LT.U32.AND P0, PT, R27, R52, PT ;
        /*26d0*/               @P1 STG.E desc[UR6][R82.64+-0x8], R19 ;
        /*26e0*/                   ISETP.LT.U32.AND.EX P0, PT, R59, RZ, !P2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*26f0*/                   LEA R12, P1, R13.reuse, R5, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2700*/               @P4 STG.E desc[UR6][R82.64+-0x4], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2710*/                   LEA.HI.X R13, R13, R6, RZ, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2720*/               @P3 STG.E desc[UR6][R82.64], R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2730*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2740*/               @P5 LDG.E R23, desc[UR6][R14.64] ;
        /*2750*/               @P0 LDG.E R25, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*2760*/                   IMAD R29, R18, -0x110, R29 ;
        /*2770*/                   IMAD R27, R16, -0x110, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2780*/                   IMAD R17, R29, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2790*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*27a0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*27b0*/                   SHF.R.S32.HI R19, RZ, 0x1f, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27c0*/                   IMAD.WIDE.U32 R12, R23, UR10, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*27d0*/                   SHF.R.S32.HI R16, RZ, 0x1f, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27e0*/                   IMAD R18, R19, UR10, RZ ;
        /*27f0*/                   IADD3 R20, P0, PT, R17, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2800*/                   IMAD R19, R27, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2810*/                   IMAD R16, R16, UR10, RZ ;
        /*2820*/                   IMAD R18, R23, R60, R18 ;
        /*2830*/                   SHF.R.S32.HI R21, RZ, 0x1f, R19 ;
        /*2840*/                   IMAD.WIDE.U32 R10, R25, UR10, R10 ;
        /*2850*/                   IADD3.X R15, PT, PT, R15, R13, R18, P0, !PT ;
        /*2860*/                   IMAD R16, R25, R60, R16 ;
        /*2870*/                   IADD3 R22, P1, PT, R19, R10, RZ ;
        /*2880*/                   IADD3.X R23, PT, PT, R21, R11, R16, P1, !PT ;
        /*2890*/                   IMAD.MOV.U32 R21, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*28a0*/                   IADD3 R45, P1, PT, R2, R61, RZ ;
        /*28b0*/                   LOP3.LUT R11, R61, 0x8, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*28c0*/                   STS.128 [R7+UR4+0x2800], R20 ;
        /*28d0*/                   NOP ;
        /*28e0*/                   LDS.128 R12, [R8+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*28f0*/                   IMAD.X R44, RZ, RZ, R59, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2900*/                   ISETP.GE.U32.AND P0, PT, R45, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2910*/                   LDS.128 R16, [R8+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2920*/                   ISETP.GE.U32.AND.EX P1, PT, R44, RZ, PT, P0 ;
        /*2930*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2940*/                   LDS.128 R20, [R8+UR4+0x2900] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2950*/                   SEL R10, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2960*/                   ISETP.GE.U32.AND.EX P0, PT, R59, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2970*/                   LDS.128 R24, [R8+UR4+0x2840] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2980*/                   SEL R10, R10, RZ, !P2 ;
        /*2990*/                   SEL R11, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29a0*/                   LDS.128 R28, [R8+UR4+0x28c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29b0*/                   ISETP.NE.U32.AND P0, PT, R10, RZ, PT ;
        /*29c0*/                   SEL R11, R11, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29d0*/                   LDS.128 R32, [R8+UR4+0x2940] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29e0*/                   ISETP.NE.U32.AND P1, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29f0*/                   LDS.128 R36, [R8+UR4+0x2980] ;
        /*2a00*/                   LDS.128 R40, [R8+UR4+0x29c0] ;
        /*2a10*/                   IADD3 R10, P3, PT, R3, R12, RZ ;
        /*2a20*/                   IADD3 R12, P4, PT, R3, R16, RZ ;
        /*2a30*/                   IMAD.X R11, RZ, RZ, R13, P3 ;
        /*2a40*/                   IMAD.X R13, RZ, RZ, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a50*/                   LOP3.LUT R17, R61, 0x10, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a60*/              @!PT LDS RZ, [RZ] ;
        /*2a70*/              @!PT LDS RZ, [RZ] ;
        /*2a80*/              @!PT LDS RZ, [RZ] ;
        /*2a90*/                   LDGSTS.E.BYPASS.128 [R54], desc[UR6][R10.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2aa0*/                   ISETP.GE.U32.AND P0, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ab0*/                   LDGSTS.E.BYPASS.128 [R54+0x400], desc[UR6][R12.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ac0*/                   ISETP.GE.U32.AND.EX P0, PT, R59, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ad0*/                   SEL R16, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2ae0*/                   LOP3.LUT R11, R61, 0x20, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2af0*/                   SEL R16, R16, RZ, !P2 ;
        /*2b00*/                   ISETP.NE.U32.AND P0, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b10*/                   IADD3 R16, P3, PT, R3, R20, RZ ;
        /*2b20*/                   IMAD.X R17, RZ, RZ, R21, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b30*/                   LOP3.LUT R21, R61, 0x18, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b40*/                   ISETP.GE.U32.AND P1, PT, R21, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2b50*/                   LDGSTS.E.BYPASS.128 [R54+0x800], desc[UR6][R16.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b60*/                   ISETP.GE.U32.AND P0, PT, R11, R52.reuse, PT ;
        /*2b70*/                   ISETP.GE.U32.AND.EX P3, PT, R59, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b80*/                   LOP3.LUT R11, R61, 0x28, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b90*/                   ISETP.GE.U32.AND.EX P1, PT, R59, RZ, PT, P0 ;
        /*2ba0*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2bb0*/                   SEL R11, RZ, 0x10, P1 ;
        /*2bc0*/                   SEL R10, RZ, 0x10, P3 ;
        /*2bd0*/                   SEL R11, R11, RZ, !P2 ;
        /*2be0*/                   SEL R10, R10, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2bf0*/                   ISETP.GE.U32.AND.EX P0, PT, R59, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c00*/                   ISETP.NE.U32.AND P5, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c10*/                   LOP3.LUT R11, R61, 0x30, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c20*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*2c30*/                   SEL R10, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c40*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c50*/                   SEL R10, R10, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c60*/                   ISETP.GE.U32.AND.EX P1, PT, R59, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c70*/                   ISETP.NE.U32.AND P4, PT, R10, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c80*/                   LOP3.LUT R11, R61, 0x38, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c90*/                   IADD3 R10, P6, PT, R3, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ca0*/                   SEL R12, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2cb0*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2cc0*/                   IMAD.X R11, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cd0*/                   SEL R13, R12, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ce0*/                   IADD3 R12, P6, PT, R3, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2cf0*/                   ISETP.GE.U32.AND.EX P0, PT, R59, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d00*/                   LDGSTS.E.BYPASS.128 [R54+0xc00], desc[UR6][R10.64], P3 ;
        /*2d10*/                   ISETP.NE.U32.AND P1, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d20*/                   IMAD.X R13, RZ, RZ, R15, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d30*/                   SEL R15, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d40*/                   IADD3 R14, P0, PT, R3, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d50*/                   SEL R17, R15, RZ, !P2 ;
        /*2d60*/                   LDGSTS.E.BYPASS.128 [R54+0x1000], desc[UR6][R12.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d70*/                   IADD3 R16, P6, PT, R3, R22, RZ ;
        /*2d80*/                   IMAD.X R15, RZ, RZ, R19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d90*/                   ISETP.NE.U32.AND P0, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2da0*/                   LOP3.LUT R11, R61, 0x1c, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2db0*/                   IMAD.X R17, RZ, RZ, R23, P6 ;
        /*2dc0*/                   IADD3 R10, P6, PT, R3, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2dd0*/                   LDGSTS.E.BYPASS.128 [R54+0x1400], desc[UR6][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2de0*/                   ISETP.GE.U32.AND P4, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2df0*/                   LOP3.LUT R21, R61, 0xc, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e00*/                   IMAD.X R11, RZ, RZ, R39, P6 ;
        /*2e10*/                   IADD3 R12, P6, PT, R3, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e20*/                   LDGSTS.E.BYPASS.128 [R54+0x1800], desc[UR6][R16.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e30*/                   ISETP.GE.U32.AND P3, PT, R21, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2e40*/                   LOP3.LUT R19, R61, 0x14, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e50*/                   IMAD.X R13, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e60*/                   IADD3 R45, P1, PT, R45, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e70*/                   LDGSTS.E.BYPASS.128 [R54+0x1c00], desc[UR6][R10.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e80*/                   IADD3 R14, P6, PT, R3, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e90*/                   ISETP.GE.U32.AND.EX P3, PT, R59, RZ, PT, P3 ;
        /*2ea0*/                   IMAD.X R44, RZ, RZ, R44, P1 ;
        /*2eb0*/                   ISETP.GE.U32.AND P5, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ec0*/                   IMAD.X R15, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2ed0*/                   LOP3.LUT R17, R61, 0x2c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ee0*/                   IADD3 R16, P6, PT, R3, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ef0*/                   ISETP.GE.U32.AND P1, PT, R45, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f00*/                   SEL R18, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f10*/                   ISETP.GE.U32.AND P3, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2f20*/                   IMAD.X R17, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f30*/                   ISETP.GE.U32.AND.EX P5, PT, R59, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2f40*/                   LOP3.LUT R19, R61, 0x24, R2, 0xfe, !PT ;
        /*2f50*/                   LOP3.LUT R11, R61, 0x3c, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2f60*/                   IADD3 R10, P6, PT, R3, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f70*/                   ISETP.GE.U32.AND.EX P1, PT, R44, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f80*/                   SEL R22, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f90*/                   ISETP.GE.U32.AND P0, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2fa0*/                   LOP3.LUT R21, R61, 0x34, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2fb0*/                   ISETP.GE.U32.AND P5, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2fc0*/                   IMAD.X R11, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2fd0*/                   SEL R19, RZ, 0x10, P1 ;
        /*2fe0*/                   SEL R20, R18, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ff0*/                   ISETP.GE.U32.AND.EX P4, PT, R59, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3000*/                   IADD3 R18, P6, PT, R3, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3010*/                   ISETP.GE.U32.AND P1, PT, R21, R52, PT ;
        /*3020*/                   ISETP.GE.U32.AND.EX P0, PT, R59, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3030*/                   SEL R21, R19, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3040*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3050*/                   SEL R24, RZ, 0x10, P4 ;
        /*3060*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
        /*3070*/                   SEL R25, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3080*/                   IADD3 R20, P6, PT, R3, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3090*/                   ISETP.NE.U32.AND P0, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*30a0*/                   ISETP.GE.U32.AND.EX P3, PT, R59, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30b0*/                   IMAD.X R21, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30c0*/                   SEL R23, R22, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30d0*/                   IADD3 R22, P6, PT, R3, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30e0*/                   SEL R26, RZ, 0x10, P3 ;
        /*30f0*/                   SEL R24, R24, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3100*/                   ISETP.GE.U32.AND.EX P1, PT, R59, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3110*/                   LDGSTS.E.BYPASS.128 [R55], desc[UR6][R12.64], P0 ;
        /*3120*/                   ISETP.NE.U32.AND P3, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3130*/                   IMAD.X R23, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3140*/                   SEL R25, R25, RZ, !P2 ;
        /*3150*/                   LDGSTS.E.BYPASS.128 [R55+0x400], desc[UR6][R14.64], P4 ;
        /*3160*/                   SEL R26, R26, RZ, !P2 ;
        /*3170*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*3180*/                   SEL R24, RZ, 0x10, P1 ;
        /*3190*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
        /*31a0*/                   ISETP.NE.U32.AND P0, PT, R26, RZ, PT ;
        /*31b0*/                   LDGSTS.E.BYPASS.128 [R55+0x800], desc[UR6][R16.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31c0*/                   ISETP.GE.U32.AND.EX P5, PT, R59, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*31d0*/                   SEL R25, R24, RZ, !P2 ;
        /*31e0*/                   SEL R27, RZ, 0x10, P5 ;
        /*31f0*/                   LDGSTS.E.BYPASS.128 [R55+0xc00], desc[UR6][R10.64], P6 ;
        /*3200*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
        /*3210*/                   SEL R27, R27, RZ, !P2 ;
        /*3220*/                   LDGSTS.E.BYPASS.128 [R55+0x1000], desc[UR6][R18.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3230*/                   IADD3 R24, P2, PT, R3, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3240*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
        /*3250*/                   LDGSTS.E.BYPASS.128 [R55+0x1400], desc[UR6][R20.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3260*/                   IADD3 R56, P0, PT, R56, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3270*/                   IMAD.X R25, RZ, RZ, R43, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3280*/                   IADD3 R61, P1, PT, R61, 0x40, RZ ;
        /*3290*/                   IADD3 R82, P2, PT, R82, 0x100, RZ ;
        /*32a0*/                   IMAD.X R57, RZ, RZ, R57, P0 ;
        /*32b0*/                   ISETP.NE.U32.AND P0, PT, R4, R56, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32c0*/                   LDGSTS.E.BYPASS.128 [R55+0x1800], desc[UR6][R22.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*32d0*/                   IMAD.X R59, RZ, RZ, R59, P1 ;
        /*32e0*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R57, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32f0*/                   LDGSTS.E.BYPASS.128 [R55+0x1c00], desc[UR6][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3300*/                   IMAD.X R79, RZ, RZ, R83, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3310*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3320*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3330*/                   DEPBAR.LE SB0, 0x0 ;
        /*3340*/                   WARPSYNC.ALL ;
        /*3350*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3360*/                   EXIT ;
.L_x_2:
        /*3370*/                   BRA `(.L_x_2);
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
