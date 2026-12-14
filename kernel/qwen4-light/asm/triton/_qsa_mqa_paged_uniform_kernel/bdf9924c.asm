// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/bdf9924c.ptx
// PTX SHA-256 c26faa65ac8162d126a34e58d652759a16e29bb52e565902cfed280e30d17eab
// Resources are 137 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 13312 dynamic shared bytes/CTA at launch.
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
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 50
        /*0020*/                   S2UR UR5, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0030*/                   LDCU.64 UR6, c[0x0][0x398] ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0040*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
        /*0050*/                   LDCU.64 UR10, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0060*/                   UIMAD UR4, UR5, 0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0070*/                   LOP3.LUT R2, R0, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 53
        /*0080*/                   ISETP.NE.U32.AND P0, PT, R2.reuse, 0x3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0090*/                   IADD3 R2, PT, PT, R2, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*00a0*/                   LEA R4, P1, R2, UR6, 0x2 ;
        /*00b0*/                   LEA.HI.X.SX32 R5, R2, UR7, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*00c0*/               @P0 LDG.E R3, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00d0*/                   SHF.R.U32.HI R123, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*00e0*/                   IMAD.MOV.U32 R131, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 53
        /*00f0*/                   LOP3.LUT P2, RZ, R0, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0100*/                   S2R R110, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0110*/                   SGXT.U32 R123, R123, 0x1 ;
        /*0120*/                   P2R R134, PR, RZ, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0130*/                   IADD3 R123, PT, PT, R123, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0140*/                   LEA R4, P1, R123, UR6, 0x2 ;
        /*0150*/                   LEA.HI.X.SX32 R5, R123, UR7, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0160*/              @!P2 LDG.E R131, desc[UR10][R4.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0170*/                   IMAD.SHL.U32 R13, R110, 0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0180*/                   SHFL.BFLY PT, R2, R3, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0190*/                   IMNMX R6, R2, R3, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*01a0*/                   SHFL.BFLY PT, R7, R6, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*01b0*/                   IMNMX R2, R6, R7, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*01c0*/                   ISETP.GE.AND P0, PT, R13, R2, PT ;
        /*01d0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01e0*/                   LOP3.LUT R125, R0.reuse, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*01f0*/                   LDCU.64 UR14, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0200*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0210*/                   SHF.R.U32.HI R130, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0220*/                   IMAD.SHL.U32 R129, R0, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0230*/                   IADD3 R3, PT, PT, R2, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0240*/                   LDCU UR6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0250*/                   SGXT.U32 R130, R130, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0260*/                   LOP3.LUT R132, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0270*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0280*/                   SHF.R.S32.HI R6, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0290*/                   LOP3.LUT R29, R13, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*02a0*/                   IMAD.MOV.U32 R39, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02b0*/                   LEA.HI R6, R6, R3, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*02c0*/                   IMAD.MOV.U32 R37, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*02d0*/                   LOP3.LUT R129, R129, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*02e0*/                   LDG.E R133, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*02f0*/                   UIMAD UR4, UR4, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0300*/                   IMAD R7, R130, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0310*/                   IADD3 R3, PT, PT, R110, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0320*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0330*/                   LOP3.LUT R31, R13, 0x20, R132, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0340*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
        /*0350*/                   SHF.R.S32.HI R10, RZ, 0x1f, R7 ;
        /*0360*/                   IADD3 R12, P0, P1, R7, UR4, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0370*/                   UIMAD UR4, UR5, UR6, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0380*/                   SHF.R.S32.HI R8, RZ, 0x6, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0390*/                   IADD3.X R10, PT, PT, R10, UR7, R9, P0, P1 ;
        /*03a0*/                   IADD3 R6, P0, PT, R129, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03b0*/                   IMNMX R3, R3, R8, PT ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*03c0*/                   IMAD.HI.U32 R9, R31, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03d0*/                   IMAD.X R7, RZ, RZ, R10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03e0*/                   IMNMX R3, R3, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*03f0*/                   IMAD.HI.U32 R10, R29, -0xf0f0f0f, RZ ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0400*/                   ISETP.GE.AND P1, PT, R110, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0410*/                   ULEA UR6, UP0, UR4, UR8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0420*/                   SHF.R.U32.HI R30, RZ, 0x8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0430*/                   LDG.E.128 R16, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0440*/                   IADD3 R8, P0, PT, R6, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0450*/                   ULEA.HI.X.SX32 UR7, UR4, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0460*/                   SHF.R.U32.HI R28, RZ, 0x8, R9 ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0470*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0480*/                   IADD3.X R9, PT, PT, R7, UR12, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0490*/                   IMNMX.U32 R11, R30, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*04a0*/                   ISETP.LT.U32.AND P5, PT, R31, R2.reuse, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*04b0*/                   LDG.E.128 R20, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04c0*/                   IMNMX.U32 R7, R28, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*04d0*/                   IADD3 R10, P2, PT, R8, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04e0*/                   UMOV UR4, 0x400 ;
        /*04f0*/                   ISETP.LT.U32.AND P0, PT, R29, R2, !P1 ;
        /*0500*/                   IMAD.SHL.U32 R12, R132, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0510*/                   LEA R6, P4, R7, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0520*/                   IMAD.SHL.U32 R25, R125, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0530*/                   LEA R14, P3, R11, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0540*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0550*/                   LEA.HI.X R7, R7, UR7, RZ, 0x2, P4 ;
        /*0560*/                   LEA.HI.X R15, R11, UR7, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0570*/                   IADD3.X R11, PT, PT, R9, UR12, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0580*/               @P5 LDG.E R39, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0590*/                   F2FP.F16.E4M3.UNPACK_B R32, RZ ;
        /*05a0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*05b0*/               @P0 LDG.E R37, desc[UR10][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05c0*/                   LOP3.LUT R12, R12, R25, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*05d0*/                   IMAD R4, R28, -0x110, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05e0*/                   LDCU.64 UR12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*05f0*/                   LDG.E.128 R8, desc[UR10][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0600*/                   LDC.64 R6, c[0x0][0x3b0] ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0610*/                   IMAD.MOV.U32 R33, RZ, RZ, R32 ;
        /*0620*/                   IMAD.MOV.U32 R34, RZ, RZ, R32.reuse ;
        /*0630*/                   IMAD.MOV.U32 R35, RZ, RZ, R32.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0640*/                   IMAD R14, R30, -0x110, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0650*/                   IMAD.MOV.U32 R40, RZ, RZ, R32.reuse ;
        /*0660*/                   STS.128 [R12+UR4+0x2c00], R32 ;
        /*0670*/                   IMAD.MOV.U32 R41, RZ, RZ, R32.reuse ;
        /*0680*/                   IMAD.MOV.U32 R42, RZ, RZ, R32 ;
        /*0690*/                   IMAD.MOV.U32 R43, RZ, RZ, R32 ;
        /*06a0*/                   STS.128 [R12+UR4+0x2c10], R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*06b0*/                   IMAD R33, R14, R7.reuse, RZ ;
        /*06c0*/                   IMAD R7, R4, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*06d0*/                   SHF.R.S32.HI R35, RZ, 0x1f, R33 ;
        /*06e0*/                   SHF.R.S32.HI R41, RZ, 0x1f, R7 ;
        /*06f0*/                   IMAD.SHL.U32 R128, R132, 0x10, RZ ;
        /*0700*/                   IMAD.SHL.U32 R125, R125, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0710*/                   LOP3.LUT R124, R128, R125, RZ, 0x3c, !PT ;
        /*0720*/                   IADD3 R124, PT, PT, R124, UR4, RZ ;
        /*0730*/                   LOP3.LUT R122, R128, 0x240, R125, 0x96, !PT ;
        /*0740*/                   IADD3 R122, PT, PT, R122, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0750*/                   F2FP.F16.E4M3.UNPACK_B R24, R16.reuse ;
        /*0760*/                   F2FP.F16.E4M3.UNPACK_B R25, R16.H1 ;
        /*0770*/                   F2FP.F16.E4M3.UNPACK_B R26, R17.reuse ;
        /*0780*/                   F2FP.F16.E4M3.UNPACK_B R27, R17.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0790*/                   STS.128 [R12+UR4+0x2000], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07a0*/                   F2FP.F16.E4M3.UNPACK_B R28, R20.reuse ;
        /*07b0*/                   F2FP.F16.E4M3.UNPACK_B R29, R20.H1 ;
        /*07c0*/                   F2FP.F16.E4M3.UNPACK_B R30, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07d0*/                   IMAD.WIDE R14, R39, R6, RZ ;
        /*07e0*/                   IMAD.WIDE R4, R37, R6, RZ ;
        /*07f0*/                   IADD3 R7, P3, P4, R7, UR8, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0800*/                   F2FP.F16.E4M3.UNPACK_B R24, R8.reuse ;
        /*0810*/                   F2FP.F16.E4M3.UNPACK_B R25, R8.H1 ;
        /*0820*/                   F2FP.F16.E4M3.UNPACK_B R26, R9.reuse ;
        /*0830*/                   F2FP.F16.E4M3.UNPACK_B R27, R9.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0840*/                   IADD3 R33, P0, P2, R33, UR8, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0850*/                   F2FP.F16.E4M3.UNPACK_B R8, R10.reuse ;
        /*0860*/                   F2FP.F16.E4M3.UNPACK_B R9, R10.H1 ;
        /*0870*/                   F2FP.F16.E4M3.UNPACK_B R10, R11.reuse ;
        /*0880*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0890*/                   IADD3.X R4, PT, PT, R35, UR9, R5, P0, P2 ;
        /*08a0*/                   IADD3.X R14, PT, PT, R41, UR9, R15, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*08b0*/                   F2FP.F16.E4M3.UNPACK_B R31, R21.H1 ;
        /*08c0*/                   F2FP.F16.E4M3.UNPACK_B R16, R18.reuse ;
        /*08d0*/                   F2FP.F16.E4M3.UNPACK_B R17, R18.H1 ;
        /*08e0*/                   F2FP.F16.E4M3.UNPACK_B R20, R22.reuse ;
        /*08f0*/                   F2FP.F16.E4M3.UNPACK_B R21, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0900*/                   STS.128 [R12+UR4+0x2810], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0910*/                   F2FP.F16.E4M3.UNPACK_B R18, R19 ;
        /*0920*/                   F2FP.F16.E4M3.UNPACK_B R22, R23 ;
        /*0930*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
        /*0940*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0950*/                   STS.128 [R12+UR4+0x2400], R28 ;
        /*0960*/                   STS.128 [R12+UR4+0x2010], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0970*/                   IMAD.MOV.U32 R8, RZ, RZ, R33 ;
        /*0980*/                   IMAD.MOV.U32 R9, RZ, RZ, R4 ;
        /*0990*/                   IMAD.MOV.U32 R10, RZ, RZ, R7 ;
        /*09a0*/                   IMAD.MOV.U32 R11, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*09b0*/                   STS.128 [R12+UR4+0x2410], R20 ;
        /*09c0*/                   STS.128 [R12+UR4+0x2800], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09d0*/                   STS.128 [R128+UR4+0x3000], R8 ;
        /*09e0*/                   NOP ;
        /*09f0*/                   LDS.128 R40, [R125+UR4+0x3000] ;
        /*0a00*/                   LDS.128 R36, [R125+UR4+0x3080] ;
        /*0a10*/                   LDS.128 R32, [R125+UR4+0x3100] ;
        /*0a20*/                   LDS.128 R28, [R125+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0a30*/                   LOP3.LUT R5, R130, R13, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a40*/                   LOP3.LUT R7, R13, 0x8, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a50*/                   LDS.128 R24, [R125+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a60*/                   ISETP.GE.U32.AND P5, PT, R5, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a70*/                   SEL R12, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a80*/                   LDS.128 R20, [R125+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a90*/                   LOP3.LUT R5, R13, 0x20, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0aa0*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ab0*/                   LOP3.LUT R7, R13, 0x28, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ac0*/                   ISETP.GE.U32.AND P3, PT, R5, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ad0*/                   LOP3.LUT R15, R13, 0x10, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ae0*/                   SEL R8, R12, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0af0*/                   IADD3 R4, P1, PT, R129, R40, RZ ;
        /*0b00*/                   IMAD.X R5, RZ, RZ, R41, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b10*/                   ISETP.GE.U32.AND P1, PT, R7, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b20*/                   SEL R7, R12, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b30*/                   ISETP.GE.U32.AND P4, PT, R15, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b40*/                   LOP3.LUT R17, R13, 0x18, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b50*/                   ISETP.NE.U32.AND P0, PT, R8, RZ, PT ;
        /*0b60*/                   ISETP.NE.U32.AND P5, PT, R7, RZ, PT ;
        /*0b70*/                   SEL R8, R12.reuse, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b80*/                   ISETP.GE.U32.AND P2, PT, R17, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b90*/                   IADD3 R14, P4, PT, R129, R36, RZ ;
        /*0ba0*/                   LDS.128 R16, [R125+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bb0*/                   SEL R7, R12, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bc0*/                   IMAD.X R15, RZ, RZ, R37, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bd0*/                   ISETP.NE.U32.AND P2, PT, R8, RZ, PT ;
        /*0be0*/                   ISETP.NE.U32.AND P4, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bf0*/                   LDS.128 R8, [R125+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c00*/                   LOP3.LUT R7, R13, 0x30, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c10*/              @!PT LDS RZ, [RZ] ;
        /*0c20*/              @!PT LDS RZ, [RZ] ;
        /*0c30*/              @!PT LDS RZ, [RZ] ;
        /*0c40*/                   LDGSTS.E.BYPASS.128 [R124], desc[UR10][R4.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c50*/                   IADD3 R32, P0, PT, R129, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c60*/                   LDGSTS.E.BYPASS.128 [R124+0x400], desc[UR10][R14.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c70*/                   IADD3 R28, P5, PT, R129, R28, RZ ;
        /*0c80*/                   IMAD.X R33, RZ, RZ, R33, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c90*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ca0*/                   SEL R7, R12, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cb0*/                   IMAD.X R29, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cc0*/                   LDGSTS.E.BYPASS.128 [R124+0x800], desc[UR10][R32.64], P2 ;
        /*0cd0*/                   ISETP.NE.U32.AND P2, PT, R7, RZ, PT ;
        /*0ce0*/                   LDGSTS.E.BYPASS.128 [R124+0xc00], desc[UR10][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cf0*/                   IADD3 R14, P4, PT, R129, R38, RZ ;
        /*0d00*/                   IADD3 R4, P3, PT, R129.reuse, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d10*/                   LOP3.LUT R7, R130, 0x4, R13, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d20*/                   IMAD.X R15, RZ, RZ, R39, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d30*/                   SEL R36, R12.reuse, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d40*/                   IMAD.X R5, RZ, RZ, R43, P3 ;
        /*0d50*/                   IADD3 R32, P4, PT, R129, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d60*/                   ISETP.GE.U32.AND P3, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d70*/                   SEL R34, R12, RZ, !P0 ;
        /*0d80*/                   LDGSTS.E.BYPASS.128 [R124+0x1000], desc[UR10][R4.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d90*/                   LOP3.LUT R37, R13, 0x38, R130, 0xfe, !PT ;
        /*0da0*/                   LOP3.LUT R7, R13, 0xc, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0db0*/                   ISETP.NE.U32.AND P0, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0dc0*/                   ISETP.GE.U32.AND P5, PT, R37, R2.reuse, PT ;
        /*0dd0*/                   ISETP.GE.U32.AND P1, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0de0*/                   IMAD.X R33, RZ, RZ, R35, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0df0*/                   LOP3.LUT R7, R13, 0x14, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e00*/                   ISETP.NE.U32.AND P2, PT, R34, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e10*/                   IADD3 R28, P4, PT, R129, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e20*/                   SEL R30, R12.reuse, RZ, !P5 ;
        /*0e30*/                   LDGSTS.E.BYPASS.128 [R124+0x1400], desc[UR10][R14.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0e40*/                   ISETP.GE.U32.AND P5, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e50*/                   SEL R7, R12.reuse, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e60*/                   IMAD.X R29, RZ, RZ, R31, P4 ;
        /*0e70*/                   IADD3 R24, P3, PT, R129, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e80*/                   ISETP.NE.U32.AND P0, PT, R7, RZ, PT ;
        /*0e90*/                   LDGSTS.E.BYPASS.128 [R124+0x1800], desc[UR10][R32.64], P2 ;
        /*0ea0*/                   SEL R7, R12, RZ, !P1 ;
        /*0eb0*/                   ISETP.NE.U32.AND P4, PT, R30, RZ, PT ;
        /*0ec0*/                   ISETP.NE.U32.AND P2, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ed0*/                   IMAD.X R25, RZ, RZ, R25, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ee0*/                   LOP3.LUT R5, R13, 0x1c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ef0*/                   IADD3 R4, P3, PT, R129, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f00*/                   ISETP.GE.U32.AND P1, PT, R5, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f10*/                   IMAD.X R5, RZ, RZ, R21, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f20*/                   LOP3.LUT R15, R13, 0x2c, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f30*/                   LDGSTS.E.BYPASS.128 [R124+0x1c00], desc[UR10][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f40*/                   IADD3 R14, P3, PT, R129, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f50*/                   LOP3.LUT R7, R13, 0x24, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f60*/                   LDGSTS.E.BYPASS.128 [R122], desc[UR10][R24.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f70*/                   ISETP.GE.U32.AND P4, PT, R15, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f80*/                   IMAD.X R15, RZ, RZ, R17, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f90*/                   LDGSTS.E.BYPASS.128 [R122+0x400], desc[UR10][R4.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fa0*/                   IADD3 R8, P2, PT, R129, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0fb0*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fc0*/                   SEL R17, R12.reuse, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fd0*/                   IADD3 R16, P5, PT, R129, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fe0*/                   SEL R20, R12, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ff0*/                   IMAD.X R9, RZ, RZ, R9, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1000*/                   LOP3.LUT R7, R13, 0x34, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1010*/                   IADD3 R4, P1, PT, R129, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1020*/                   ISETP.NE.U32.AND P2, PT, R17, RZ, PT ;
        /*1030*/                   SEL R21, R12, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1040*/                   IMAD.X R17, RZ, RZ, R27, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1050*/                   ISETP.GE.U32.AND P3, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1060*/                   IMAD.X R5, RZ, RZ, R23, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1070*/                   ISETP.NE.U32.AND P5, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1080*/                   LOP3.LUT R7, R13, 0x3c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1090*/                   ISETP.NE.U32.AND P1, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*10a0*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10b0*/                   LDGSTS.E.BYPASS.128 [R122+0x800], desc[UR10][R14.64], P2 ;
        /*10c0*/                   SEL R7, R12.reuse, RZ, !P4 ;
        /*10d0*/                   SEL R20, R12.reuse, RZ, !P3 ;
        /*10e0*/                   SEL R12, R12, RZ, !P0 ;
        /*10f0*/                   LDGSTS.E.BYPASS.128 [R122+0xc00], desc[UR10][R8.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1100*/                   IADD3 R18, P3, PT, R129, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1110*/                   ISETP.NE.U32.AND P2, PT, R7, RZ, PT ;
        /*1120*/                   LDGSTS.E.BYPASS.128 [R122+0x1000], desc[UR10][R16.64], P1 ;
        /*1130*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
        /*1140*/                   ISETP.NE.U32.AND P0, PT, R12, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1150*/                   IMAD.X R19, RZ, RZ, R19, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1160*/                   ISETP.GE.AND P1, PT, R110, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1170*/                   IADD3 R10, P3, PT, R129, R10, RZ ;
        /*1180*/                   IMAD.X R11, RZ, RZ, R11, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1190*/                   LDGSTS.E.BYPASS.128 [R122+0x1400], desc[UR10][R4.64], P2 ;
        /*11a0*/                   LDGSTS.E.BYPASS.128 [R122+0x1800], desc[UR10][R18.64], P4 ;
        /*11b0*/                   LDGSTS.E.BYPASS.128 [R122+0x1c00], desc[UR10][R10.64], P0 ;
        /*11c0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11d0*/               @P1 BRA `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*11e0*/                   IMAD.SHL.U32 R7, R0.reuse, 0x20, RZ ;
        /*11f0*/                   LOP3.LUT R4, R0.reuse, 0x8, RZ, 0xc0, !PT ;
        /*1200*/                   LDCU UR5, c[0x0][0x3bc] ;
        /*1210*/                   SHF.R.S32.HI R11, RZ, 0x3, R0.reuse ;
        /*1220*/                   IMAD.SHL.U32 R14, R0, 0x4, RZ ;
        /*1230*/                   LOP3.LUT R5, R7, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1240*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1250*/                   SHF.R.S32.HI R10, RZ, 0x2, R0 ;
        /*1260*/                   SGXT R11, R11, 0x1 ;
        /*1270*/                   IMAD R16, R4, 0x2, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*1280*/                   LOP3.LUT R4, R0, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1290*/                   LOP3.LUT R120, R0, 0xf, RZ, 0xc0, !PT ;
        /*12a0*/                   SGXT R10, R10, 0x1 ;
        /*12b0*/                   IMAD.SHL.U32 R15, R4, 0x2, RZ ;
        /*12c0*/                   LOP3.LUT R12, R11, 0x108, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*12d0*/                   IMAD.WIDE.U32 R4, R110, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*12e0*/                   LOP3.LUT R11, R10, 0x240, RZ, 0xc0, !PT ;
        /*12f0*/                   LOP3.LUT R12, R12, 0x40, R7, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1300*/                   IMAD.WIDE.U32 R8, R120, 0x10, RZ ;
        /*1310*/                   IADD3 R121, PT, PT, R123, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1320*/                   LOP3.LUT R11, R11, 0x48, R14, 0x78, !PT ;
        /*1330*/                   IMAD.SHL.U32 R7, R0, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1340*/                   LOP3.LUT R8, R4, R8, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1350*/                   IMAD.SHL.U32 R14, R120, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1360*/                   LOP3.LUT R4, R5, R9, RZ, 0xfc, !PT ;
        /*1370*/                   IMAD R121, R121, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1380*/                   LOP3.LUT R115, R7, 0x700, RZ, 0xc0, !PT ;
        /*1390*/                   IMAD R123, R123, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13a0*/                   IADD3 R8, P0, PT, R8, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13b0*/                   IMAD.IADD R5, R16, 0x1, R11 ;
        /*13c0*/                   LOP3.LUT R15, R15, 0xa0, R10, 0x78, !PT ;
        /*13d0*/                   IMAD R115, R120, 0x8, R115 ;
        /*13e0*/                   LOP3.LUT R119, R14, R129, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13f0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
        /*1400*/                   IADD3.X R4, PT, PT, R4, UR9, RZ, P0, !PT ;
        /*1410*/                   SHF.R.S32.HI R16, RZ, 0x1f, R121 ;
        /*1420*/                   SHF.R.S32.HI R14, RZ, 0x1f, R123 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1430*/                   LOP3.LUT R111, R12, R15, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1440*/                   IADD3 R13, P0, PT, R13, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1450*/                   LOP3.LUT R119, R119, 0x10, R0, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1460*/                   SHF.L.U64.HI R15, R121, 0x2, R16 ;
        /*1470*/                   SHF.L.U64.HI R17, R123, 0x2, R14 ;
        /*1480*/                   SHF.R.S32.HI R6, RZ, 0x1f, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1490*/                   IADD3 R10, PT, PT, R3, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*14a0*/                   SHF.R.S32.HI R11, RZ, 0x1f, R131 ;
        /*14b0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R133 ;
        /*14c0*/                   LEA.HI.X R7, R110, RZ, RZ, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*14d0*/                   LOP3.LUT R114, R115.reuse, 0x20, RZ, 0x3c, !PT ;
        /*14e0*/                   LOP3.LUT R113, R115.reuse, 0x40, RZ, 0x3c, !PT ;
        /*14f0*/                   LOP3.LUT R112, R115, 0x60, RZ, 0x3c, !PT ;
        /*1500*/                   LOP3.LUT R118, R119.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1510*/                   LOP3.LUT R117, R119.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1520*/                   LOP3.LUT R116, R119, 0x60, RZ, 0x3c, !PT ;
        /*1530*/                   LOP3.LUT R14, R111.reuse, 0x8, RZ, 0x3c, !PT ;
        /*1540*/                   LOP3.LUT R16, R111.reuse, 0x240, RZ, 0x3c, !PT ;
        /*1550*/                   LOP3.LUT R18, R111, 0x248, RZ, 0x3c, !PT ;
        /*1560*/                   LOP3.LUT R19, R5.reuse, 0xa0, RZ, 0x3c, !PT ;
        /*1570*/                   LOP3.LUT R20, R5.reuse, 0x108, RZ, 0x3c, !PT ;
        /*1580*/                   LOP3.LUT R21, R5, 0x1a8, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1590*/                   DEPBAR.LE SB0, 0x0 ;
        /*15a0*/                   WARPSYNC.ALL ;
        /*15b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*15c0*/                   ISETP.NE.AND P1, PT, R134, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15d0*/                   LDS.64 R22, [R115+UR4+0x2000] ;
        /*15e0*/                   LDS.64 R52, [R114+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*15f0*/                   LDSM.16.M88.4 R28, [R119+UR4] ;
        /*1600*/                   LDSM.16.M88.4 R64, [R119+UR4+0x800] ;
        /*1610*/                   LDSM.16.M88.4 R60, [R119+UR4+0x1000] ;
        /*1620*/                   LDSM.16.M88.4 R56, [R119+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1630*/                   LDS.64 R72, [R115+UR4+0x2800] ;
        /*1640*/                   LDS.64 R74, [R114+UR4+0x2800] ;
        /*1650*/                   LDS.64 R84, [R112+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1660*/                   LDSM.16.M88.4 R96, [R118+UR4+0x1800] ;
        /*1670*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1680*/                   LDS.64 R104, [R114+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1690*/                   IMAD.MOV.U32 R26, RZ, RZ, R22 ;
        /*16a0*/                   IMAD.MOV.U32 R25, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16b0*/                   LDS.64 R106, [R113+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16c0*/                   IMAD.MOV.U32 R27, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16d0*/                   F2FP.F16.E4M3.UNPACK_B R48, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16e0*/                   IMAD.MOV.U32 R93, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16f0*/                   F2FP.F16.E4M3.UNPACK_B R49, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1700*/                   IMAD.MOV.U32 R41, RZ, RZ, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1710*/                   F2FP.F16.E4M3.UNPACK_B R50, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1720*/                   IMAD.MOV.U32 R92, RZ, RZ, R22.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1730*/                   F2FP.F16.E4M3.UNPACK_B R51, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1740*/                   IMAD.MOV.U32 R40, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1750*/                   F2FP.F16.E4M3.UNPACK_B R32, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1760*/                   IMAD.MOV.U32 R52, RZ, RZ, R23.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1770*/                   F2FP.F16.E4M3.UNPACK_B R33, R65 ;
        /*1780*/                   LDS.64 R108, [R112+UR4+0x2880] ;
        /*1790*/                   F2FP.F16.E4M3.UNPACK_B R34, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17a0*/                   HMMA.16816.F32 R44, R48, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17b0*/                   F2FP.F16.E4M3.UNPACK_B R35, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17c0*/                   IMAD.MOV.U32 R24, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17d0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17e0*/                   IMAD.MOV.U32 R25, RZ, RZ, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17f0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1800*/                   IMAD.MOV.U32 R22, RZ, RZ, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1810*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1820*/                   HMMA.16816.F32 R68, R32, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1830*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1840*/                   IMAD.MOV.U32 R23, RZ, RZ, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1850*/                   F2FP.F16.E4M3.UNPACK_B R64, R64.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1860*/                   IMAD.MOV.U32 R74, RZ, RZ, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1870*/                   F2FP.F16.E4M3.UNPACK_B R65, R65.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1880*/                   LDSM.16.M88.4 R100, [R116+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R66, R66.H1 ;
        /*18a0*/                   F2FP.F16.E4M3.UNPACK_B R67, R67.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18b0*/                   HMMA.16816.F32 R48, R48, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R36, R60 ;
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R37, R61 ;
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R38, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18f0*/                   IMAD.MOV.U32 R126, RZ, RZ, R106 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R39, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1910*/                   HMMA.16816.F32 R44, R28, R24, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R26, R58 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R27, R59 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R60, R60.H1 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R61, R61.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1960*/                   HMMA.16816.F32 R68, R64, R24, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R24, R56 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R25, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1990*/                   IMAD.MOV.U32 R127, RZ, RZ, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R62, R62.H1 ;
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R63, R63.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19c0*/                   HMMA.16816.F32 R92, R36, R92, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
        /*19f0*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a10*/                   HMMA.16816.F32 R40, R24, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R72, R96 ;
        /*1a30*/                   F2FP.F16.E4M3.UNPACK_B R73, R97.reuse ;
        /*1a40*/                   F2FP.F16.E4M3.UNPACK_B R96, R96.H1 ;
        /*1a50*/                   F2FP.F16.E4M3.UNPACK_B R97, R97.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a60*/                   HMMA.16816.F32 R32, R32, R22, RZ ;
        /*1a70*/                   HMMA.16816.F32 R92, R60, R52.reuse, R92 ;
        /*1a80*/                   HMMA.16816.F32 R40, R56, R52, R40 ;
        /*1a90*/                   LDSM.16.M88.4 R52, [R118+UR4] ;
        /*1aa0*/                   HMMA.16816.F32 R36, R36, R22.reuse, RZ ;
        /*1ab0*/                   HMMA.16816.F32 R24, R24, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ac0*/                   LDS.64 R22, [R113+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ad0*/                   HMMA.16816.F32 R28, R28, R74.reuse, R48 ;
        /*1ae0*/                   LDSM.16.M88.4 R48, [R118+UR4+0x800] ;
        /*1af0*/                   HMMA.16816.F32 R64, R64, R74.reuse, R32 ;
        /*1b00*/                   LDSM.16.M88.4 R32, [R118+UR4+0x1000] ;
        /*1b10*/                   HMMA.16816.F32 R56, R56, R74, R24 ;
        /*1b20*/                   IMAD.MOV.U32 R25, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b30*/                   F2FP.F16.E4M3.UNPACK_B R80, R52 ;
        /*1b40*/                   F2FP.F16.E4M3.UNPACK_B R81, R53 ;
        /*1b50*/                   F2FP.F16.E4M3.UNPACK_B R82, R54 ;
        /*1b60*/                   F2FP.F16.E4M3.UNPACK_B R83, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b70*/                   HMMA.16816.F32 R60, R60, R74, R36 ;
        /*1b80*/                   IMAD.MOV.U32 R37, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b90*/                   F2FP.F16.E4M3.UNPACK_B R74, R98 ;
        /*1ba0*/                   LDS.64 R38, [R112+UR4+0x2800] ;
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R75, R99 ;
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bd0*/                   IMAD.MOV.U32 R24, RZ, RZ, R22.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bf0*/                   IMAD.MOV.U32 R36, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c10*/                   IMAD.MOV.U32 R84, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c30*/                   HMMA.16816.F32 R44, R80, R24, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R76, R48 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R77, R49 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R78, R50 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R79, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c80*/                   HMMA.16816.F32 R40, R72, R36, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R26, R34 ;
        /*1ca0*/                   F2FP.F16.E4M3.UNPACK_B R27, R35 ;
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
        /*1cc0*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cd0*/                   HMMA.16816.F32 R68, R76, R24, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ce0*/                   F2FP.F16.E4M3.UNPACK_B R24, R32.reuse ;
        /*1cf0*/                   F2FP.F16.E4M3.UNPACK_B R25, R33.reuse ;
        /*1d00*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1d10*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d20*/                   HMMA.16816.F32 R44, R52, R84, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R48, R48.H1 ;
        /*1d40*/                   F2FP.F16.E4M3.UNPACK_B R49, R49.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d50*/                   IMAD.MOV.U32 R23, RZ, RZ, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R50, R50.H1 ;
        /*1d70*/                   F2FP.F16.E4M3.UNPACK_B R51, R51.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d80*/                   HMMA.16816.F32 R92, R24, R36, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d90*/                   LDS.64 R36, [R113+UR4+0x2800] ;
        /*1da0*/                   F2FP.F16.E4M3.UNPACK_B R98, R98.H1 ;
        /*1db0*/                   F2FP.F16.E4M3.UNPACK_B R99, R99.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1dc0*/                   HMMA.16816.F32 R68, R48, R84.reuse, R68 ;
        /*1dd0*/                   HMMA.16816.F32 R40, R96, R84.reuse, R40 ;
        /*1de0*/                   HMMA.16816.F32 R92, R32, R84, R92 ;
        /*1df0*/                   LDSM.16.M88.4 R84, [R117+UR4+0x1000] ;
        /*1e00*/                   IMAD.MOV.U32 R22, RZ, RZ, R36 ;
        /*1e10*/                   HMMA.16816.F32 R28, R80, R22.reuse, R28 ;
        /*1e20*/                   HMMA.16816.F32 R64, R76, R22, R64 ;
        /*1e30*/                   IMAD.MOV.U32 R77, RZ, RZ, R38 ;
        /*1e40*/                   IMAD.MOV.U32 R38, RZ, RZ, R37 ;
        /*1e50*/                   IMAD.MOV.U32 R76, RZ, RZ, R36 ;
        /*1e60*/                   IMAD.MOV.U32 R37, RZ, RZ, R104 ;
        /*1e70*/                   HMMA.16816.F32 R60, R24, R22, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e80*/                   LDS.64 R22, [R115+UR4+0x2080] ;
        /*1e90*/                   F2FP.F16.E4M3.UNPACK_B R88, R84 ;
        /*1ea0*/                   F2FP.F16.E4M3.UNPACK_B R89, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1eb0*/                   LDSM.16.M88.4 R24, [R117+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ec0*/                   F2FP.F16.E4M3.UNPACK_B R90, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ed0*/                   HMMA.16816.F32 R52, R52, R38, R28 ;
        /*1ee0*/                   LDSM.16.M88.4 R28, [R117+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ef0*/                   F2FP.F16.E4M3.UNPACK_B R91, R87 ;
        /*1f00*/                   F2FP.F16.E4M3.UNPACK_B R84, R84.H1 ;
        /*1f10*/                   F2FP.F16.E4M3.UNPACK_B R85, R85.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f20*/                   HMMA.16816.F32 R56, R72, R76, R56 ;
        /*1f30*/                   LDSM.16.M88.4 R76, [R117+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R86, R86.H1 ;
        /*1f50*/                   F2FP.F16.E4M3.UNPACK_B R87, R87.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f60*/                   HMMA.16816.F32 R32, R32, R38.reuse, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f70*/                   LDS.64 R60, [R115+UR4+0x2880] ;
        /*1f80*/                   LDS.64 R62, [R114+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f90*/                   HMMA.16816.F32 R48, R48, R38.reuse, R64 ;
        /*1fa0*/                   HMMA.16816.F32 R96, R96, R38, R56 ;
        /*1fb0*/                   IMAD.MOV.U32 R36, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fc0*/                   F2FP.F16.E4M3.UNPACK_B R64, R24 ;
        /*1fd0*/                   F2FP.F16.E4M3.UNPACK_B R65, R25 ;
        /*1fe0*/                   F2FP.F16.E4M3.UNPACK_B R66, R26 ;
        /*1ff0*/                   F2FP.F16.E4M3.UNPACK_B R67, R27 ;
        /*2000*/                   F2FP.F16.E4M3.UNPACK_B R56, R28 ;
        /*2010*/                   F2FP.F16.E4M3.UNPACK_B R57, R29 ;
        /*2020*/                   F2FP.F16.E4M3.UNPACK_B R58, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2030*/                   HMMA.16816.F32 R44, R64, R36, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2040*/                   F2FP.F16.E4M3.UNPACK_B R59, R31 ;
        /*2050*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*2060*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*2070*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2080*/                   HMMA.16816.F32 R36, R56, R36, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2090*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20a0*/                   IMAD.MOV.U32 R68, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20b0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20c0*/                   IMAD.MOV.U32 R69, RZ, RZ, R105 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20d0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*20e0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
        /*20f0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
        /*2100*/                   F2FP.F16.E4M3.UNPACK_B R80, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2110*/                   HMMA.16816.F32 R44, R24, R68, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2120*/                   F2FP.F16.E4M3.UNPACK_B R81, R77 ;
        /*2130*/                   F2FP.F16.E4M3.UNPACK_B R82, R78 ;
        /*2140*/                   F2FP.F16.E4M3.UNPACK_B R83, R79 ;
        /*2150*/                   F2FP.F16.E4M3.UNPACK_B R76, R76.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2160*/                   HMMA.16816.F32 R36, R28, R68, R36 ;
        /*2170*/                   IMAD.MOV.U32 R68, RZ, RZ, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2180*/                   F2FP.F16.E4M3.UNPACK_B R77, R77.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2190*/                   IMAD.MOV.U32 R69, RZ, RZ, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21a0*/                   F2FP.F16.E4M3.UNPACK_B R78, R78.H1 ;
        /*21b0*/                   F2FP.F16.E4M3.UNPACK_B R79, R79.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21c0*/                   HMMA.16816.F32 R52, R64, R68, R52 ;
        /*21d0*/                   IMAD.MOV.U32 R64, RZ, RZ, R60 ;
        /*21e0*/                   IMAD.MOV.U32 R65, RZ, RZ, R62 ;
        /*21f0*/                   HMMA.16816.F32 R48, R56, R64, R48 ;
        /*2200*/                   IMAD.MOV.U32 R56, RZ, RZ, R60 ;
        /*2210*/                   IMAD.MOV.U32 R57, RZ, RZ, R62 ;
        /*2220*/                   HMMA.16816.F32 R32, R88, R56, R32 ;
        /*2230*/                   IMAD.MOV.U32 R56, RZ, RZ, R61 ;
        /*2240*/                   IMAD.MOV.U32 R57, RZ, RZ, R63 ;
        /*2250*/                   HMMA.16816.F32 R24, R24, R56, R52 ;
        /*2260*/                   IMAD.MOV.U32 R52, RZ, RZ, R60 ;
        /*2270*/                   LDSM.16.M88.4 R56, [R116+UR4] ;
        /*2280*/                   IMAD.MOV.U32 R53, RZ, RZ, R62 ;
        /*2290*/                   IMAD.MOV.U32 R62, RZ, RZ, R61 ;
        /*22a0*/                   IMAD.MOV.U32 R60, RZ, RZ, R107 ;
        /*22b0*/                   IMAD.MOV.U32 R61, RZ, RZ, R109 ;
        /*22c0*/                   HMMA.16816.F32 R96, R80, R52, R96 ;
        /*22d0*/                   LDSM.16.M88.4 R52, [R116+UR4+0x800] ;
        /*22e0*/                   HMMA.16816.F32 R28, R28, R62, R48 ;
        /*22f0*/                   IMAD.MOV.U32 R48, RZ, RZ, R106 ;
        /*2300*/                   IMAD.MOV.U32 R49, RZ, RZ, R108 ;
        /*2310*/                   HMMA.16816.F32 R32, R84, R62.reuse, R32 ;
        /*2320*/                   HMMA.16816.F32 R96, R76, R62, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2330*/                   F2FP.F16.E4M3.UNPACK_B R62, R102 ;
        /*2340*/                   F2FP.F16.E4M3.UNPACK_B R63, R103 ;
        /*2350*/                   F2FP.F16.E4M3.UNPACK_B R102, R102.H1 ;
        /*2360*/                   F2FP.F16.E4M3.UNPACK_B R103, R103.H1 ;
        /*2370*/                   F2FP.F16.E4M3.UNPACK_B R72, R56 ;
        /*2380*/                   F2FP.F16.E4M3.UNPACK_B R73, R57 ;
        /*2390*/                   F2FP.F16.E4M3.UNPACK_B R74, R58 ;
        /*23a0*/                   F2FP.F16.E4M3.UNPACK_B R75, R59 ;
        /*23b0*/                   F2FP.F16.E4M3.UNPACK_B R68, R52 ;
        /*23c0*/                   F2FP.F16.E4M3.UNPACK_B R69, R53 ;
        /*23d0*/                   F2FP.F16.E4M3.UNPACK_B R70, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*23e0*/                   HMMA.16816.F32 R24, R72, R48, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*23f0*/                   F2FP.F16.E4M3.UNPACK_B R71, R55 ;
        /*2400*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*2410*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
        /*2420*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2430*/                   HMMA.16816.F32 R28, R68, R48, R28 ;
        /*2440*/                   LDSM.16.M88.4 R48, [R116+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2450*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
        /*2460*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
        /*2470*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
        /*2480*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
        /*2490*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*24a0*/                   HMMA.16816.F32 R24, R56, R60.reuse, R24 ;
        /*24b0*/                   HMMA.16816.F32 R28, R52, R60, R28 ;
        /*24c0*/                   IMAD.MOV.U32 R60, RZ, RZ, R106 ;
        /*24d0*/                   IMAD.MOV.U32 R61, RZ, RZ, R108 ;
        /*24e0*/                   IMAD.MOV.U32 R108, RZ, RZ, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*24f0*/                   FMNMX R24, RZ, R24, !PT ;
        /*2500*/                   FMNMX R25, RZ, R25, !PT ;
        /*2510*/                   FMNMX R26, RZ, R26, !PT ;
        /*2520*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2530*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2540*/                   FMNMX R30, RZ, R30, !PT ;
        /*2550*/                   F2FP.F16.E4M3.UNPACK_B R64, R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2560*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2570*/                   F2FP.F16.E4M3.UNPACK_B R65, R49 ;
        /*2580*/                   F2FP.F16.E4M3.UNPACK_B R66, R50 ;
        /*2590*/                   F2FP.F16.E4M3.UNPACK_B R67, R51 ;
        /*25a0*/                   F2FP.F16.E4M3.UNPACK_B R48, R48.H1 ;
        /*25b0*/                   F2FP.F16.E4M3.UNPACK_B R49, R49.H1 ;
        /*25c0*/                   F2FP.F16.E4M3.UNPACK_B R50, R50.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25d0*/                   HMMA.16816.F32 R32, R64, R60, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*25e0*/                   F2FP.F16.E4M3.UNPACK_B R51, R51.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25f0*/                   IMAD.MOV.U32 R60, RZ, RZ, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2600*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2610*/                   IMAD.MOV.U32 R61, RZ, RZ, R109 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2620*/                   FMNMX R28, RZ, R28, !PT ;
        /*2630*/                   FMNMX R29, RZ, R29, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2640*/                   FADD R30, R30, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2650*/                   IADD3 R25, P0, PT, R13, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2660*/                   FADD R29, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2670*/                   ISETP.GE.U32.AND P5, PT, R25.reuse, 0x40040, PT ;
        /*2680*/                   ISETP.LT.U32.AND P4, PT, R25, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2690*/                   IADD3.X R25, PT, PT, R7, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*26a0*/                   HMMA.16816.F32 R32, R48, R60, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26b0*/                   F2FP.F16.E4M3.UNPACK_B R60, R100.reuse ;
        /*26c0*/                   F2FP.F16.E4M3.UNPACK_B R61, R101.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*26d0*/                   ISETP.GE.U32.AND.EX P5, PT, R25.reuse, RZ, PT, P5 ;
        /*26e0*/                   ISETP.LT.U32.AND.EX P4, PT, R25, RZ, !P1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26f0*/                   F2FP.F16.E4M3.UNPACK_B R100, R100.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2700*/                   HMMA.16816.F32 R96, R60, R126, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2710*/                   F2FP.F16.E4M3.UNPACK_B R101, R101.H1 ;
        /*2720*/                   FMNMX R34, RZ, R34, !PT ;
        /*2730*/                   FMNMX R35, RZ, R35, !PT ;
        /*2740*/                   FMNMX R32, RZ, R32, !PT ;
        /*2750*/                   FMNMX R33, RZ, R33, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2760*/                   FADD R31, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2770*/                   LEA R34, P2, R120, R13, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2780*/                   HMMA.16816.F32 R96, R100, R108, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2790*/                   IADD3 R28, P3, PT, R34, -0x40, RZ ;
        /*27a0*/                   IMAD.X R35, RZ, RZ, R7, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27b0*/                   FADD R32, R32, R33 ;
        /*27c0*/                   ISETP.LT.U32.AND P1, PT, R28.reuse, R133, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*27d0*/                   IADD3.X R25, PT, PT, R35, -0x1, RZ, P3, !PT ;
        /*27e0*/                   ISETP.LT.U32.AND P0, PT, R28, R131, PT ;
        /*27f0*/                   ISETP.LT.AND.EX P1, PT, R25, R12, !P5, P1 ;
        /*2800*/                   ISETP.LT.AND.EX P0, PT, R25, R11, P4, P0 ;
        /*2810*/                   P2R R107, PR, RZ, 0x2 ;
        /*2820*/                   IADD3 R108, P1, PT, R34.reuse, -0x3f, RZ ;
        /*2830*/                   P2R R28, PR, RZ, 0x1 ;
        /*2840*/                   IADD3.X R33, PT, PT, R35, -0x1, RZ, P1, !PT ;
        /*2850*/                   IADD3 R106, P1, PT, R34, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2860*/                   IADD3 R34, P2, PT, R34, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2870*/                   IADD3.X R27, PT, PT, R35.reuse, -0x1, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2880*/                   IADD3.X R25, PT, PT, R35, -0x1, RZ, P2, !PT ;
        /*2890*/                   ISETP.LT.U32.AND P2, PT, R108, R133.reuse, PT ;
        /*28a0*/                   ISETP.LT.U32.AND P3, PT, R106, R133, PT ;
        /*28b0*/                   ISETP.LT.AND.EX P2, PT, R33, R12, !P5, P2 ;
        /*28c0*/                   ISETP.LT.U32.AND P6, PT, R34, R133, PT ;
        /*28d0*/                   ISETP.NE.AND P0, PT, R107, RZ, PT ;
        /*28e0*/                   P2R R107, PR, RZ, 0x4 ;
        /*28f0*/                   ISETP.LT.AND.EX P3, PT, R27, R12.reuse, !P5, P3 ;
        /*2900*/                   ISETP.LT.AND.EX P6, PT, R25, R12, !P5, P6 ;
        /*2910*/                   ISETP.LT.U32.AND P1, PT, R108, R131, PT ;
        /*2920*/                   ISETP.LT.U32.AND P2, PT, R106, R131.reuse, PT ;
        /*2930*/                   ISETP.LT.U32.AND P5, PT, R34, R131, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2940*/                   FMNMX R96, RZ, R96, !PT ;
        /*2950*/                   FMNMX R97, RZ, R97, !PT ;
        /*2960*/                   ISETP.LT.AND.EX P1, PT, R33, R11.reuse, P4, P1 ;
        /*2970*/                   ISETP.LT.AND.EX P2, PT, R27, R11.reuse, P4, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2980*/                   FADD R97, R96, R97 ;
        /*2990*/                   ISETP.LT.AND.EX P5, PT, R25, R11, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29a0*/                   IMAD.MOV.U32 R25, RZ, RZ, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 70
        /*29b0*/                   LOP3.LUT P4, RZ, R0, 0x2, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*29c0*/                   FMNMX R98, RZ, R98, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29d0*/                   FSEL R96, R24, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29e0*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29f0*/                   FSEL R35, R26, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a00*/                   LDS.64 R26, [R112+UR4+0x2080] ;
        /*2a10*/                   FMNMX R99, RZ, R99, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a20*/                   FSEL R32, R32, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a30*/                   HMMA.16816.F32 R92, R88, R24, R92 ;
        /*2a40*/                   IMAD.MOV.U32 R24, RZ, RZ, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a50*/                   FADD R98, R98, R99 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a60*/                   IMAD.MOV.U32 R25, RZ, RZ, R105 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a70*/                   FSEL R33, R30, RZ, !P4 ;
        /*2a80*/                   FSEL R31, R31, RZ, !P4 ;
        /*2a90*/                   FSEL R34, R29, RZ, !P4 ;
        /*2aa0*/                   FSEL R30, R97, RZ, !P4 ;
        /*2ab0*/                   FSEL R29, R98, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2ac0*/                   LEA R88, P4, R123, R8, 0x2 ;
        /*2ad0*/                   IMAD.X R89, R4, 0x1, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2ae0*/                   HMMA.16816.F32 R92, R84, R24, R92 ;
        /*2af0*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
        /*2b00*/                   ISETP.NE.AND P4, PT, R107, RZ, PT ;
        /*2b10*/                   IMAD.MOV.U32 R25, RZ, RZ, R104 ;
        /*2b20*/                   IMAD.MOV.U32 R104, RZ, RZ, R23 ;
        /*2b30*/                   HMMA.16816.F32 R40, R80, R24, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b40*/                   LDS.64 R24, [R113+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2b50*/                   IMAD.MOV.U32 R23, RZ, RZ, R26 ;
        /*2b60*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*2b70*/                   HMMA.16816.F32 R40, R76, R104, R40 ;
        /*2b80*/                   IMAD.MOV.U32 R22, RZ, RZ, R24 ;
        /*2b90*/                   IMAD.MOV.U32 R26, RZ, RZ, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ba0*/                   SHFL.BFLY PT, R24, R33, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2bb0*/                   HMMA.16816.F32 R44, R72, R22.reuse, R44 ;
        /*2bc0*/                   HMMA.16816.F32 R92, R64, R22.reuse, R92 ;
        /*2bd0*/                   HMMA.16816.F32 R36, R68, R22, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2be0*/                   FADD R33, R33, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2bf0*/                   HMMA.16816.F32 R40, R60, R22, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c00*/                   SHFL.BFLY PT, R22, R35, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c10*/                   HMMA.16816.F32 R44, R56, R26.reuse, R44 ;
        /*2c20*/                   HMMA.16816.F32 R92, R48, R26.reuse, R92 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c30*/                   SHFL.BFLY PT, R51, R30, 0x1, 0x1f ;
        /*2c40*/                   SHFL.BFLY PT, R48, R29, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c50*/                   HMMA.16816.F32 R36, R52, R26, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2c60*/                   FMNMX R44, RZ, R44, !PT ;
        /*2c70*/                   FMNMX R45, RZ, R45, !PT ;
        /*2c80*/                   FMNMX R46, RZ, R46, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c90*/                   HMMA.16816.F32 R40, R100, R26, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ca0*/                   FMNMX R47, RZ, R47, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cb0*/                   FADD R44, R44, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2cc0*/                   FMNMX R92, RZ, R92, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2cd0*/                   SHFL.BFLY PT, R45, R96, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ce0*/                   FMNMX R93, RZ, R93, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cf0*/                   FADD R46, R46, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d00*/                   FMNMX R94, RZ, R94, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d10*/                   SHFL.BFLY PT, R23, R44, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d20*/                   FMNMX R95, RZ, R95, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d30*/                   FADD R92, R92, R93 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d40*/                   FMNMX R38, RZ, R38, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d50*/                   SHFL.BFLY PT, R93, R32, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d60*/                   FMNMX R39, RZ, R39, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d70*/                   FADD R94, R94, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d80*/                   FMNMX R36, RZ, R36, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d90*/                   SHFL.BFLY PT, R47, R92, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2da0*/                   FMNMX R37, RZ, R37, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2db0*/                   FADD R38, R38, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2dc0*/                   FMNMX R40, RZ, R40, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2dd0*/                   SHFL.BFLY PT, R25, R46, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2de0*/                   FMNMX R41, RZ, R41, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2df0*/                   FADD R36, R36, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2e00*/                   FMNMX R42, RZ, R42, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e10*/                   SHFL.BFLY PT, R37, R38, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2e20*/                   FMNMX R43, RZ, R43, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e30*/                   FADD R40, R40, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e40*/                   SHFL.BFLY PT, R41, R94, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e50*/                   FADD R45, R96, R45 ;
        /*2e60*/                   FADD R42, R42, R43 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e70*/                   SHFL.BFLY PT, R26, R31, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e80*/                   FADD R44, R44, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e90*/                   SHFL.BFLY PT, R27, R36, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ea0*/                   FADD R93, R32, R93 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2eb0*/                   SHFL.BFLY PT, R43, R40, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ec0*/                   FADD R92, R92, R47 ;
        /*2ed0*/                   FADD R47, R35, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ee0*/                   SHFL.BFLY PT, R39, R34, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ef0*/                   FADD R46, R46, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2f00*/                   SHFL.BFLY PT, R49, R42, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f10*/                   FADD R32, R38, R37 ;
        /*2f20*/                   FADD R94, R94, R41 ;
        /*2f30*/                   FADD R41, R30, R51 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f40*/                   STS.64 [R111+UR4+0x3000], R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f50*/                   FADD R95, R31, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f60*/                   STS.64 [R111+UR4+0x3010], R92 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f70*/                   FADD R36, R36, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f80*/                   STS.64 [R14+UR4+0x3000], R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f90*/                   FADD R40, R40, R43 ;
        /*2fa0*/                   FADD R43, R29, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fb0*/                   STS.64 [R14+UR4+0x3010], R94 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fc0*/                   FADD R37, R34, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2fd0*/                   LOP3.LUT R39, R13, 0x20, R132, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fe0*/                   STS.64 [R16+UR4+0x3010], R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ff0*/                   FADD R42, R42, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3000*/                   STS.64 [R16+UR4+0x3000], R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*3010*/                   IMAD.HI.U32 R22, R39, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3020*/                   STS.64 [R18+UR4+0x3000], R32 ;
        /*3030*/                   STS.64 [R18+UR4+0x3010], R42 ;
        /*3040*/                   NOP ;
        /*3050*/                   LDS.64 R24, [R5+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3060*/                   LOP3.LUT R41, R13, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3070*/                   IMAD.MOV.U32 R33, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3080*/                   LDS.64 R26, [R19+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3090*/                   IMAD.MOV.U32 R37, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*30a0*/                   IMAD.HI.U32 R23, R41, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*30b0*/                   LDS.64 R30, [R20+UR4+0x3000] ;
        /*30c0*/                   LDS.64 R34, [R21+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*30d0*/                   SHF.R.U32.HI R32, RZ, 0x8, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30e0*/                   IMNMX.U32 R23, R32, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*30f0*/               @P0 STG.E desc[UR10][R88.64], R24 ;
        /*3100*/                   ISETP.NE.AND P0, PT, R28, RZ, PT ;
        /*3110*/               @P4 STG.E desc[UR10][R88.64+0x4], R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*3120*/                   LEA R28, P4, R121, R8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3130*/               @P3 STG.E desc[UR10][R88.64+0x8], R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3140*/                   ISETP.GE.U32.AND P3, PT, R110, R10, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*3150*/                   IMAD.X R29, R4, 0x1, R15, P4 ;
        /*3160*/                   ISETP.LT.U32.AND P4, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3170*/               @P6 STG.E desc[UR10][R88.64+0xc], R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3180*/                   ISETP.GE.U32.AND.EX P3, PT, R9, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3190*/               @P0 STG.E desc[UR10][R28.64], R25 ;
        /*31a0*/                   ISETP.LT.U32.AND P0, PT, R39, R2, PT ;
        /*31b0*/                   ISETP.LT.U32.AND.EX P4, PT, R7.reuse, RZ, !P3, P4 ;
        /*31c0*/               @P1 STG.E desc[UR10][R28.64+0x4], R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*31d0*/                   SHF.R.U32.HI R30, RZ, 0x8, R22 ;
        /*31e0*/                   ISETP.LT.U32.AND.EX P0, PT, R7, RZ, !P3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*31f0*/               @P2 STG.E desc[UR10][R28.64+0x8], R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3200*/                   IMNMX.U32 R26, R30, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*3210*/                   LEA R22, P1, R23, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3220*/               @P5 STG.E desc[UR10][R28.64+0xc], R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*3230*/                   LEA R24, P2, R26, UR6, 0x2 ;
        /*3240*/                   LEA.HI.X R23, R23, UR7, RZ, 0x2, P1 ;
        /*3250*/                   LEA.HI.X R25, R26, UR7, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3260*/                   LDC.64 R26, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3270*/               @P4 LDG.E R33, desc[UR10][R22.64] ;
        /*3280*/               @P0 LDG.E R37, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*3290*/                   IMAD R31, R30, -0x110, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*32a0*/                   LOP3.LUT R45, R13.reuse, 0x8, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*32b0*/                   IMAD R32, R32, -0x110, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*32c0*/                   LOP3.LUT R57, R13, 0x28, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*32d0*/                   IMAD R31, R31, UR13, RZ ;
        /*32e0*/                   IMAD R29, R32, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*32f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3300*/                   SHF.R.S32.HI R34, RZ, 0x1f, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3310*/                   IMAD.WIDE.U32 R22, R33, UR12, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3320*/                   SHF.R.S32.HI R30, RZ, 0x1f, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3330*/                   IMAD R34, R34, UR12, RZ ;
        /*3340*/                   IADD3 R40, P0, PT, R29, R22, RZ ;
        /*3350*/                   IMAD.WIDE.U32 R24, R37, UR12, R26 ;
        /*3360*/                   SHF.R.S32.HI R27, RZ, 0x1f, R29 ;
        /*3370*/                   IMAD R30, R30, UR12, RZ ;
        /*3380*/                   IADD3 R42, P1, PT, R31, R24, RZ ;
        /*3390*/                   IMAD R34, R33, R6.reuse, R34 ;
        /*33a0*/                   SHF.R.S32.HI R33, RZ, 0x1f, R31 ;
        /*33b0*/                   IMAD R30, R37, R6, R30 ;
        /*33c0*/                   IADD3.X R41, PT, PT, R27, R23, R34, P0, !PT ;
        /*33d0*/                   IADD3.X R43, PT, PT, R33, R25, R30, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*33e0*/                   IADD3 R59, P1, PT, R130, R13, RZ ;
        /*33f0*/                   LOP3.LUT R23, R13, 0x10, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3400*/                   STS.128 [R128+UR4+0x3000], R40 ;
        /*3410*/                   NOP ;
        /*3420*/                   LDS.128 R24, [R125+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3430*/                   IMAD.X R56, RZ, RZ, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3440*/                   ISETP.GE.U32.AND P0, PT, R59, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3450*/                   LDS.128 R28, [R125+UR4+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3460*/                   ISETP.GE.U32.AND P1, PT, R45, R2.reuse, PT ;
        /*3470*/                   ISETP.GE.U32.AND.EX P0, PT, R56, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3480*/                   LDS.128 R32, [R125+UR4+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3490*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34a0*/                   SEL R22, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34b0*/                   LDS.128 R36, [R125+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*34c0*/                   ISETP.GE.U32.AND P0, PT, R23, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34d0*/                   SEL R23, R22, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34e0*/                   LDS.128 R44, [R125+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*34f0*/                   LOP3.LUT R41, R13, 0x18, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3500*/                   ISETP.NE.U32.AND P5, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3510*/                   LDS.128 R48, [R125+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3520*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
        /*3530*/                   ISETP.GE.U32.AND P1, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3540*/                   LDS.128 R52, [R125+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3550*/                   LOP3.LUT R41, R13, 0x20, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3560*/                   IADD3 R22, P4, PT, R129, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3570*/                   SEL R24, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3580*/                   IMAD.X R23, RZ, RZ, R25, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3590*/                   SEL R25, R24, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35a0*/                   IADD3 R24, P4, PT, R129, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35b0*/                   SEL R28, RZ, 0x10, P0 ;
        /*35c0*/                   ISETP.NE.U32.AND P2, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35d0*/                   IMAD.X R25, RZ, RZ, R29, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35e0*/                   SEL R29, R28, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35f0*/                   IADD3 R28, P4, PT, R129, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3600*/                   ISETP.GE.U32.AND P0, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3610*/                   LDS.128 R40, [R125+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3620*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3630*/              @!PT LDS RZ, [RZ] ;
        /*3640*/              @!PT LDS RZ, [RZ] ;
        /*3650*/              @!PT LDS RZ, [RZ] ;
        /*3660*/                   LDGSTS.E.BYPASS.128 [R124], desc[UR10][R22.64], P5 ;
        /*3670*/                   ISETP.NE.U32.AND P5, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3680*/                   IMAD.X R29, RZ, RZ, R33, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3690*/                   ISETP.GE.U32.AND.EX P4, PT, R7, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36a0*/                   LDGSTS.E.BYPASS.128 [R124+0x400], desc[UR10][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*36b0*/                   LOP3.LUT R33, R13, 0x30, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36c0*/                   IADD3 R32, P1, PT, R129, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36d0*/                   SEL R36, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36e0*/                   ISETP.GE.U32.AND P4, PT, R33, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36f0*/                   IMAD.X R33, RZ, RZ, R37, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3700*/                   IADD3 R37, P1, PT, R59, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3710*/                   LDGSTS.E.BYPASS.128 [R124+0x800], desc[UR10][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3720*/                   LOP3.LUT R23, R13, 0x38, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3730*/                   SEL R36, R36, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3740*/                   IMAD.X R25, RZ, RZ, R56, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3750*/                   IADD3 R22, P1, PT, R129, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3760*/                   ISETP.GE.U32.AND P2, PT, R57, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3770*/                   SEL R24, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3780*/                   ISETP.GE.U32.AND P0, PT, R23, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3790*/                   IMAD.X R23, RZ, RZ, R27, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37a0*/                   ISETP.NE.U32.AND P5, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37b0*/                   ISETP.GE.U32.AND P1, PT, R37, R2, PT ;
        /*37c0*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
        /*37d0*/                   ISETP.GE.U32.AND.EX P4, PT, R7, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37e0*/                   SEL R24, R24, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37f0*/                   ISETP.GE.U32.AND.EX P1, PT, R25, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3800*/                   SEL R25, RZ, 0x10, P2 ;
        /*3810*/                   LDGSTS.E.BYPASS.128 [R124+0xc00], desc[UR10][R32.64], P5 ;
        /*3820*/                   SEL R26, RZ, 0x10, P4 ;
        /*3830*/                   ISETP.NE.U32.AND P2, PT, R24, RZ, PT ;
        /*3840*/                   SEL R25, R25, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3850*/                   IADD3 R24, P4, PT, R129, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3860*/                   SEL R26, R26, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3870*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3880*/                   ISETP.NE.U32.AND P5, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3890*/                   IMAD.X R25, RZ, RZ, R31, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38a0*/                   ISETP.NE.U32.AND P4, PT, R26, RZ, PT ;
        /*38b0*/                   LDGSTS.E.BYPASS.128 [R124+0x1000], desc[UR10][R22.64], P2 ;
        /*38c0*/                   SEL R26, RZ, 0x10, P0 ;
        /*38d0*/                   SEL R28, RZ, 0x10, P1 ;
        /*38e0*/                   SEL R27, R26, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38f0*/                   IADD3 R26, P0, PT, R129, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3900*/                   SEL R29, R28, RZ, !P3 ;
        /*3910*/                   LDGSTS.E.BYPASS.128 [R124+0x1400], desc[UR10][R24.64], P5 ;
        /*3920*/                   ISETP.NE.U32.AND P1, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3930*/                   IMAD.X R27, RZ, RZ, R35, P0 ;
        /*3940*/                   IADD3 R28, P2, PT, R129, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3950*/                   LOP3.LUT R31, R13, 0xc, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3960*/                   ISETP.NE.U32.AND P0, PT, R29, RZ, PT ;
        /*3970*/                   LDGSTS.E.BYPASS.128 [R124+0x1800], desc[UR10][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3980*/                   LOP3.LUT R23, R13, 0x14, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3990*/                   IMAD.X R29, RZ, RZ, R39, P2 ;
        /*39a0*/                   IADD3 R22, P4, PT, R129, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39b0*/                   ISETP.GE.U32.AND P5, PT, R31, R2.reuse, PT ;
        /*39c0*/                   ISETP.GE.U32.AND P2, PT, R23, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*39d0*/                   IMAD.X R23, RZ, RZ, R41, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39e0*/                   ISETP.GE.U32.AND.EX P5, PT, R7, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39f0*/                   LDGSTS.E.BYPASS.128 [R124+0x1c00], desc[UR10][R28.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a00*/                   LOP3.LUT R25, R13, 0x24, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a10*/                   IADD3 R24, P1, PT, R129, R44, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3a20*/                   LDGSTS.E.BYPASS.128 [R122], desc[UR10][R22.64], P0 ;
        /*3a30*/                   SEL R32, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a40*/                   LOP3.LUT R27, R13, 0x2c, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a50*/                   IADD3 R26, P5, PT, R129, R48, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a60*/                   LOP3.LUT R31, R13, 0x1c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3a70*/                   ISETP.GE.U32.AND P0, PT, R25, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a80*/                   IMAD.X R25, RZ, RZ, R45, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3a90*/                   ISETP.GE.U32.AND P1, PT, R27, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3aa0*/                   IMAD.X R27, RZ, RZ, R49, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3ab0*/                   ISETP.GE.U32.AND P4, PT, R31, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ac0*/                   IADD3 R22, P5, PT, R129, R52, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3ad0*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3ae0*/                   LOP3.LUT R29, R13, 0x34, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3af0*/                   IMAD.X R23, RZ, RZ, R53, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3b00*/                   ISETP.GE.U32.AND.EX P4, PT, R7.reuse, RZ, PT, P4 ;
        /*3b10*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b20*/                   SEL R33, R32, RZ, !P3 ;
        /*3b30*/                   SEL R34, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b40*/                   IADD3 R28, P5, PT, R129, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3b50*/                   ISETP.GE.U32.AND P2, PT, R29, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b60*/                   SEL R35, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b70*/                   IMAD.X R29, RZ, RZ, R43, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3b80*/                   LOP3.LUT R31, R13, 0x3c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b90*/                   IADD3 R30, P4, PT, R129, R46, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3ba0*/                   SEL R36, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3bb0*/                   ISETP.GE.U32.AND.EX P1, PT, R7, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3bc0*/                   ISETP.NE.U32.AND P0, PT, R33, RZ, PT ;
        /*3bd0*/                   SEL R34, R34, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3be0*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
        /*3bf0*/                   ISETP.GE.U32.AND P5, PT, R31, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c00*/                   IMAD.X R31, RZ, RZ, R47, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c10*/                   SEL R37, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c20*/                   IADD3 R32, P4, PT, R129, R50, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c30*/                   ISETP.NE.U32.AND P1, PT, R34, RZ, PT ;
        /*3c40*/                   LDGSTS.E.BYPASS.128 [R122+0x400], desc[UR10][R24.64], P0 ;
        /*3c50*/                   SEL R34, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c60*/                   IMAD.X R33, RZ, RZ, R51, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c70*/                   SEL R35, R35, RZ, !P3 ;
        /*3c80*/                   SEL R36, R36, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3c90*/                   ISETP.GE.U32.AND.EX P5, PT, R7, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3ca0*/                   SEL R37, R37, RZ, !P3 ;
        /*3cb0*/                   SEL R34, R34, RZ, !P3 ;
        /*3cc0*/                   LDGSTS.E.BYPASS.128 [R122+0x800], desc[UR10][R26.64], P1 ;
        /*3cd0*/                   ISETP.NE.U32.AND P4, PT, R35, RZ, PT ;
        /*3ce0*/                   ISETP.NE.U32.AND P2, PT, R36, RZ, PT ;
        /*3cf0*/                   SEL R35, RZ, 0x10, P5 ;
        /*3d00*/                   ISETP.NE.U32.AND P5, PT, R37, RZ, PT ;
        /*3d10*/                   ISETP.NE.U32.AND P0, PT, R34, RZ, PT ;
        /*3d20*/                   SEL R35, R35, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3d30*/                   IADD3 R34, P3, PT, R129, R54, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3d40*/                   LDGSTS.E.BYPASS.128 [R122+0xc00], desc[UR10][R22.64], P4 ;
        /*3d50*/                   ISETP.NE.U32.AND P1, PT, R35, RZ, PT ;
        /*3d60*/                   LDGSTS.E.BYPASS.128 [R122+0x1000], desc[UR10][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3d70*/                   IMAD.X R35, RZ, RZ, R55, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3d80*/                   IADD3 R8, P2, PT, R8, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3d90*/                   LDGSTS.E.BYPASS.128 [R122+0x1400], desc[UR10][R30.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3da0*/                   IMAD.X R4, RZ, RZ, R4, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3db0*/                   LDGSTS.E.BYPASS.128 [R122+0x1800], desc[UR10][R32.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3dc0*/                   IADD3 R110, P0, PT, R110, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3dd0*/                   LDGSTS.E.BYPASS.128 [R122+0x1c00], desc[UR10][R34.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3de0*/                   IADD3 R13, P1, PT, R13, 0x40, RZ ;
        /*3df0*/                   IMAD.X R9, RZ, RZ, R9, P0 ;
        /*3e00*/                   ISETP.NE.U32.AND P0, PT, R3, R110, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3e10*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3e20*/                   IMAD.X R7, RZ, RZ, R7, P1 ;
        /*3e30*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R9, PT, P0 ;
        /*3e40*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3e50*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3e60*/                   DEPBAR.LE SB0, 0x0 ;
        /*3e70*/                   WARPSYNC.ALL ;
        /*3e80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3e90*/                   EXIT ;
.L_x_2:
        /*3ea0*/                   BRA `(.L_x_2);
        /*3eb0*/                   NOP;
        /*3ec0*/                   NOP;
        /*3ed0*/                   NOP;
        /*3ee0*/                   NOP;
        /*3ef0*/                   NOP;
        /*3f00*/                   NOP;
        /*3f10*/                   NOP;
        /*3f20*/                   NOP;
        /*3f30*/                   NOP;
        /*3f40*/                   NOP;
        /*3f50*/                   NOP;
        /*3f60*/                   NOP;
        /*3f70*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
