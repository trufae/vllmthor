// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/bc64707a.ptx
// PTX SHA-256 6cf41609bc4b4a88c0ce55cd9667a666eb40c280ebf8f9cb98e3954a9580c387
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
        /*0100*/                   S2R R8, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0110*/                   SGXT.U32 R123, R123, 0x1 ;
        /*0120*/                   P2R R134, PR, RZ, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0130*/                   IADD3 R123, PT, PT, R123, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0140*/                   LEA R20, P1, R123, UR6, 0x2 ;
        /*0150*/                   LEA.HI.X.SX32 R21, R123, UR7, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0160*/              @!P2 LDG.E R131, desc[UR10][R20.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0170*/                   IMAD.SHL.U32 R9, R8, 0x80, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0180*/                   SHFL.BFLY PT, R2, R3, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0190*/                   IMNMX R6, R2, R3, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*01a0*/                   SHFL.BFLY PT, R7, R6, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*01b0*/                   IMNMX R2, R6, R7, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*01c0*/                   ISETP.GE.AND P0, PT, R9, R2, PT ;
        /*01d0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01e0*/                   LOP3.LUT R125, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*01f0*/                   LDCU.64 UR14, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0200*/                   LDC.64 R10, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0210*/                   IADD3 R3, PT, PT, R2, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0220*/                   IMAD.SHL.U32 R28, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0230*/                   SHF.R.U32.HI R130, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0240*/                   LDCU UR6, c[0x0][0x3b8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0250*/                   SHF.R.S32.HI R4, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0260*/                   IMAD.SHL.U32 R129, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0270*/                   SGXT.U32 R130, R130, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0280*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0290*/                   LEA.HI R4, R4, R3, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*02a0*/                   LOP3.LUT R132, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*02b0*/                   LOP3.LUT R27, R9, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*02c0*/                   IMAD.MOV.U32 R43, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02d0*/                   SHF.R.S32.HI R4, RZ, 0x6, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*02e0*/                   IMAD.MOV.U32 R41, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*02f0*/                   UIMAD UR4, UR4, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0300*/                   IMAD R3, R130, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0310*/                   LOP3.LUT R129, R129, 0x70, RZ, 0xc0, !PT ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0320*/                   IMAD.HI.U32 R14, R27, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0330*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0340*/                   LOP3.LUT R31, R9, 0x20, R132, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0350*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR14 ;
        /*0360*/                   IADD3 R10, P0, P1, R3, UR4, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0370*/                   UIMAD UR4, UR5, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0380*/                   SHF.R.S32.HI R6, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0390*/                   LDG.E R133, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*03a0*/                   IADD3 R3, PT, PT, R28, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03b0*/                   IADD3.X R6, PT, PT, R6, UR7, R11, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03c0*/                   IMNMX R3, R3, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03d0*/                   IADD3 R10, P0, PT, R129, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*03e0*/                   IMAD.HI.U32 R13, R31, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03f0*/                   IMNMX R3, R3, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0400*/                   IADD3 R12, P1, PT, R10, UR14, RZ ;
        /*0410*/                   IMAD.X R11, RZ, RZ, R6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0420*/                   SHF.R.U32.HI R30, RZ, 0x8, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0430*/                   IMNMX.U32 R15, R30, 0x3c3, PT ;
        /*0440*/                   ULEA UR6, UP0, UR4, UR8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0450*/                   SHF.R.U32.HI R26, RZ, 0x8, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0460*/                   LDG.E.128 R4, desc[UR10][R10.64] ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0470*/                   ISETP.GE.AND P0, PT, R28, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0480*/                   ULEA.HI.X.SX32 UR7, UR4, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0490*/                   IADD3.X R13, PT, PT, R11, UR12, RZ, P1, !PT ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04a0*/                   S2UR UR5, SR_CgaCtaId ;
        /*04b0*/                   ISETP.LT.U32.AND P5, PT, R31, R2.reuse, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04c0*/                   LDCU.64 UR8, c[0x0][0x388] ;
        /*04d0*/                   ISETP.LT.U32.AND P1, PT, R27, R2, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*04e0*/                   LDG.E.128 R16, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04f0*/                   IMNMX.U32 R11, R26, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0500*/                   LEA R22, P3, R15, UR6, 0x2 ;
        /*0510*/                   LEA R10, P4, R11.reuse, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0520*/                   IADD3 R14, P2, PT, R12, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0530*/                   LEA.HI.X R11, R11, UR7, RZ, 0x2, P4 ;
        /*0540*/                   LEA.HI.X R23, R15, UR7, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0550*/                   IADD3.X R15, PT, PT, R13, UR12, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0560*/               @P5 LDG.E R43, desc[UR10][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0570*/                   IMAD.SHL.U32 R24, R132, 0x20, RZ ;
        /*0580*/                   UMOV UR4, 0x400 ;
        /*0590*/                   IMAD.SHL.U32 R25, R125, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*05a0*/               @P1 LDG.E R41, desc[UR10][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05b0*/                   F2FP.F16.E4M3.UNPACK_B R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*05c0*/                   IMAD R30, R30, -0x110, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05d0*/                   LDCU.64 UR12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*05e0*/                   LDG.E.128 R12, desc[UR10][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05f0*/                   LDC.64 R10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0600*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0610*/                   LOP3.LUT R29, R24, R25, RZ, 0x3c, !PT ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0620*/                   IMAD.MOV.U32 R37, RZ, RZ, R36 ;
        /*0630*/                   IMAD.MOV.U32 R38, RZ, RZ, R36.reuse ;
        /*0640*/                   IMAD.MOV.U32 R39, RZ, RZ, R36 ;
        /*0650*/                   STS.128 [R29+UR4+0x2c00], R36 ;
        /*0660*/                   IMAD.MOV.U32 R44, RZ, RZ, R36.reuse ;
        /*0670*/                   IMAD.MOV.U32 R45, RZ, RZ, R36.reuse ;
        /*0680*/                   IMAD.MOV.U32 R46, RZ, RZ, R36.reuse ;
        /*0690*/                   IMAD.MOV.U32 R47, RZ, RZ, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*06a0*/                   IMAD.SHL.U32 R128, R132, 0x10, RZ ;
        /*06b0*/                   IMAD.SHL.U32 R125, R125, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*06c0*/                   STS.128 [R29+UR4+0x2c10], R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*06d0*/                   SEL R44, RZ, 0x10, P0 ;
        /*06e0*/                   LOP3.LUT R124, R128, R125, RZ, 0x3c, !PT ;
        /*06f0*/                   IADD3 R124, PT, PT, R124, UR4, RZ ;
        /*0700*/                   LOP3.LUT R122, R128, 0x240, R125, 0x96, !PT ;
        /*0710*/                   IADD3 R122, PT, PT, R122, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0720*/                   F2FP.F16.E4M3.UNPACK_B R20, R4.reuse ;
        /*0730*/                   F2FP.F16.E4M3.UNPACK_B R21, R4.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0740*/                   IMAD R4, R26, -0x110, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0750*/                   F2FP.F16.E4M3.UNPACK_B R22, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0760*/                   IMAD R31, R30, R11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0770*/                   F2FP.F16.E4M3.UNPACK_B R23, R5.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0780*/                   IMAD R11, R4, R11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0790*/                   F2FP.F16.E4M3.UNPACK_B R24, R6 ;
        /*07a0*/                   F2FP.F16.E4M3.UNPACK_B R25, R6.H1 ;
        /*07b0*/                   F2FP.F16.E4M3.UNPACK_B R26, R7.reuse ;
        /*07c0*/                   F2FP.F16.E4M3.UNPACK_B R27, R7.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*07d0*/                   STS.128 [R29+UR4+0x2000], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07e0*/                   F2FP.F16.E4M3.UNPACK_B R32, R16.reuse ;
        /*07f0*/                   F2FP.F16.E4M3.UNPACK_B R33, R16.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0800*/                   IMAD.WIDE R6, R43, R10, RZ ;
        /*0810*/                   IMAD.WIDE R4, R41, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0820*/                   F2FP.F16.E4M3.UNPACK_B R34, R17.reuse ;
        /*0830*/                   F2FP.F16.E4M3.UNPACK_B R35, R17.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0840*/                   SHF.R.S32.HI R37, RZ, 0x1f, R31 ;
        /*0850*/                   SHF.R.S32.HI R39, RZ, 0x1f, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0860*/                   F2FP.F16.E4M3.UNPACK_B R20, R12.reuse ;
        /*0870*/                   F2FP.F16.E4M3.UNPACK_B R21, R12.H1 ;
        /*0880*/                   F2FP.F16.E4M3.UNPACK_B R22, R13.reuse ;
        /*0890*/                   F2FP.F16.E4M3.UNPACK_B R23, R13.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08a0*/                   IADD3 R4, P1, P2, R31, UR8, R4 ;
        /*08b0*/                   IADD3 R6, P3, P4, R11, UR8, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*08c0*/                   F2FP.F16.E4M3.UNPACK_B R16, R18.reuse ;
        /*08d0*/                   F2FP.F16.E4M3.UNPACK_B R17, R18.H1 ;
        /*08e0*/                   F2FP.F16.E4M3.UNPACK_B R12, R14.reuse ;
        /*08f0*/                   F2FP.F16.E4M3.UNPACK_B R13, R14.H1 ;
        /*0900*/                   F2FP.F16.E4M3.UNPACK_B R18, R19 ;
        /*0910*/                   F2FP.F16.E4M3.UNPACK_B R14, R15 ;
        /*0920*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
        /*0930*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0940*/                   IADD3.X R5, PT, PT, R37, UR9, R5, P1, P2 ;
        /*0950*/                   IADD3.X R7, PT, PT, R39, UR9, R7, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0960*/                   STS.128 [R29+UR4+0x2010], R24 ;
        /*0970*/                   STS.128 [R29+UR4+0x2400], R32 ;
        /*0980*/                   STS.128 [R29+UR4+0x2410], R16 ;
        /*0990*/                   STS.128 [R29+UR4+0x2800], R20 ;
        /*09a0*/                   STS.128 [R29+UR4+0x2810], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09b0*/                   STS.128 [R128+UR4+0x3000], R4 ;
        /*09c0*/                   NOP ;
        /*09d0*/                   LDS.128 R40, [R125+UR4+0x3000] ;
        /*09e0*/                   LDS.128 R36, [R125+UR4+0x3080] ;
        /*09f0*/                   LDS.128 R32, [R125+UR4+0x3100] ;
        /*0a00*/                   LDS.128 R24, [R125+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0a10*/                   LOP3.LUT R11, R130, R9, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a20*/                   LOP3.LUT R5, R9, 0x18, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a30*/                   LDS.128 R20, [R125+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a40*/                   ISETP.GE.U32.AND P1, PT, R11, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a50*/                   LOP3.LUT R17, R9.reuse, 0x8, R130.reuse, 0xfe, !PT ;
        /*0a60*/                   LOP3.LUT R13, R9, 0x10, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a70*/                   ISETP.GE.U32.AND P3, PT, R5, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a80*/                   SEL R4, R44, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a90*/                   ISETP.GE.U32.AND P4, PT, R17, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0aa0*/                   LOP3.LUT R5, R9, 0x20, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ab0*/                   LDS.128 R16, [R125+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ac0*/                   ISETP.GE.U32.AND P2, PT, R13, R2.reuse, PT ;
        /*0ad0*/                   ISETP.GE.U32.AND P1, PT, R5, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ae0*/                   LDS.128 R12, [R125+UR4+0x3140] ;
        /*0af0*/                   IADD3 R30, P0, PT, R129, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b00*/                   SEL R5, R44, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b10*/                   IMAD.X R31, RZ, RZ, R41, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b20*/                   ISETP.NE.U32.AND P0, PT, R4, RZ, PT ;
        /*0b30*/                   SEL R4, R44, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b40*/                   IADD3 R36, P5, PT, R129, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b50*/                   ISETP.NE.U32.AND P4, PT, R4, RZ, PT ;
        /*0b60*/                   ISETP.NE.U32.AND P2, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b70*/                   IMAD.X R37, RZ, RZ, R37, P5 ;
        /*0b80*/                   IADD3 R32, P5, PT, R129, R32, RZ ;
        /*0b90*/                   LDS.128 R4, [R125+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ba0*/                   LOP3.LUT R29, R9, 0x30, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bb0*/                   IMAD.X R33, RZ, RZ, R33, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bc0*/              @!PT LDS RZ, [RZ] ;
        /*0bd0*/              @!PT LDS RZ, [RZ] ;
        /*0be0*/              @!PT LDS RZ, [RZ] ;
        /*0bf0*/                   LDGSTS.E.BYPASS.128 [R124], desc[UR10][R30.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c00*/                   LOP3.LUT R11, R9, 0x28, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c10*/                   LDGSTS.E.BYPASS.128 [R124+0x400], desc[UR10][R36.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c20*/                   ISETP.GE.U32.AND P5, PT, R29, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c30*/                   LDGSTS.E.BYPASS.128 [R124+0x800], desc[UR10][R32.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c40*/                   IADD3 R24, P2, PT, R129, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c50*/                   SEL R29, R44, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c60*/                   ISETP.GE.U32.AND P0, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c70*/                   IMAD.X R25, RZ, RZ, R25, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c80*/                   LOP3.LUT R11, R9, 0x38, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c90*/                   ISETP.NE.U32.AND P2, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ca0*/                   IADD3 R40, P3, PT, R129, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0cb0*/                   ISETP.GE.U32.AND P4, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cc0*/                   SEL R29, R44, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0cd0*/                   LOP3.LUT R11, R130, 0x4, R9, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ce0*/                   IMAD.X R41, RZ, RZ, R43, P3 ;
        /*0cf0*/                   IADD3 R30, P1, PT, R129, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d00*/                   SEL R32, R44, RZ, !P0 ;
        /*0d10*/                   LDGSTS.E.BYPASS.128 [R124+0xc00], desc[UR10][R24.64], P2 ;
        /*0d20*/                   ISETP.NE.U32.AND P0, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d30*/                   ISETP.GE.U32.AND P3, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d40*/                   SEL R11, R44, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d50*/                   IMAD.X R31, RZ, RZ, R39, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d60*/                   ISETP.NE.U32.AND P1, PT, R32, RZ, PT ;
        /*0d70*/                   ISETP.NE.U32.AND P2, PT, R11, RZ, PT ;
        /*0d80*/                   SEL R29, R44, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d90*/                   IADD3 R32, P5, PT, R129, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0da0*/                   LDGSTS.E.BYPASS.128 [R124+0x1000], desc[UR10][R40.64], P0 ;
        /*0db0*/                   ISETP.NE.U32.AND P4, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0dc0*/                   LOP3.LUT R11, R9, 0xc, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0dd0*/                   IMAD.X R33, RZ, RZ, R35, P5 ;
        /*0de0*/                   IADD3 R26, P5, PT, R129, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0df0*/                   LDGSTS.E.BYPASS.128 [R124+0x1400], desc[UR10][R30.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0e00*/                   ISETP.GE.U32.AND P0, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0e10*/                   LOP3.LUT R11, R9, 0x1c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e20*/                   SEL R24, R44, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e30*/                   IMAD.X R27, RZ, RZ, R27, P5 ;
        /*0e40*/                   IADD3 R20, P3, PT, R129, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e50*/                   LDGSTS.E.BYPASS.128 [R124+0x1800], desc[UR10][R32.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0e60*/                   ISETP.GE.U32.AND P2, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0e70*/                   LOP3.LUT R11, R9.reuse, 0x24, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e80*/                   IMAD.X R21, RZ, RZ, R21, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0e90*/                   LOP3.LUT R29, R9, 0x14, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ea0*/                   LDGSTS.E.BYPASS.128 [R124+0x1c00], desc[UR10][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0eb0*/                   IADD3 R16, P3, PT, R129, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ec0*/                   ISETP.GE.U32.AND P4, PT, R11, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ed0*/                   LOP3.LUT R11, R9, 0x2c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ee0*/                   IMAD.X R17, RZ, RZ, R17, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ef0*/                   ISETP.GE.U32.AND P1, PT, R29, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f00*/                   ISETP.NE.U32.AND P5, PT, R24, RZ, PT ;
        /*0f10*/                   SEL R24, R44.reuse, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f20*/                   IADD3 R12, P3, PT, R129, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f30*/                   ISETP.GE.U32.AND P0, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f40*/                   SEL R11, R44, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f50*/                   IMAD.X R13, RZ, RZ, R13, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f60*/                   ISETP.NE.U32.AND P1, PT, R24, RZ, PT ;
        /*0f70*/                   ISETP.NE.U32.AND P3, PT, R11, RZ, PT ;
        /*0f80*/                   LDGSTS.E.BYPASS.128 [R122], desc[UR10][R20.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f90*/                   LOP3.LUT R11, R9.reuse, 0x3c, R130.reuse, 0xfe, !PT ;
        /*0fa0*/                   LOP3.LUT R9, R9, 0x34, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fb0*/                   SEL R24, R44.reuse, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0fc0*/                   ISETP.GE.U32.AND P2, PT, R9, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fd0*/                   SEL R9, R44, RZ, !P4 ;
        /*0fe0*/                   LDGSTS.E.BYPASS.128 [R122+0x400], desc[UR10][R16.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ff0*/                   IADD3 R4, P5, PT, R129, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1000*/                   ISETP.NE.U32.AND P4, PT, R24, RZ, PT ;
        /*1010*/                   LDGSTS.E.BYPASS.128 [R122+0x800], desc[UR10][R12.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1020*/                   IADD3 R20, P3, PT, R129, R22, RZ ;
        /*1030*/                   IMAD.X R5, RZ, RZ, R5, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1040*/                   ISETP.GE.U32.AND P5, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1050*/                   SEL R11, R44.reuse, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1060*/                   IMAD.X R21, RZ, RZ, R23, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1070*/                   ISETP.NE.U32.AND P0, PT, R9, RZ, PT ;
        /*1080*/                   SEL R9, R44, RZ, !P2 ;
        /*1090*/                   SEL R44, R44, RZ, !P5 ;
        /*10a0*/                   LDGSTS.E.BYPASS.128 [R122+0xc00], desc[UR10][R4.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*10b0*/                   IADD3 R14, P3, PT, R129.reuse, R14, RZ ;
        /*10c0*/                   IADD3 R18, P5, PT, R129, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10d0*/                   ISETP.NE.U32.AND P1, PT, R11, RZ, PT ;
        /*10e0*/                   ISETP.NE.U32.AND P2, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*10f0*/                   IMAD.X R15, RZ, RZ, R15, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1100*/                   ISETP.NE.U32.AND P4, PT, R44, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1110*/                   IMAD.X R19, RZ, RZ, R19, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1120*/                   ISETP.GE.AND P3, PT, R28, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1130*/                   LDGSTS.E.BYPASS.128 [R122+0x1000], desc[UR10][R20.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1140*/                   IADD3 R6, P5, PT, R129, R6, RZ ;
        /*1150*/                   IMAD.X R7, RZ, RZ, R7, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1160*/                   LDGSTS.E.BYPASS.128 [R122+0x1400], desc[UR10][R18.64], P1 ;
        /*1170*/                   LDGSTS.E.BYPASS.128 [R122+0x1800], desc[UR10][R14.64], P2 ;
        /*1180*/                   LDGSTS.E.BYPASS.128 [R122+0x1c00], desc[UR10][R6.64], P4 ;
        /*1190*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11a0*/               @P3 BRA `(.L_x_0) ;
        /*11b0*/                   IMAD.WIDE.U32 R4, R8, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*11c0*/                   SHF.R.S32.HI R15, RZ, 0x3, R0.reuse ;
        /*11d0*/                   LDCU UR5, c[0x0][0x3bc] ;
        /*11e0*/                   SHF.R.S32.HI R14, RZ, 0x2, R0 ;
        /*11f0*/                   IMAD.SHL.U32 R6, R0, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1200*/                   LOP3.LUT R7, R4, 0x40, RZ, 0xfc, !PT ;
        /*1210*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1220*/                   LOP3.LUT R4, R0, 0x8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1230*/                   IMAD.WIDE.U32 R110, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1240*/                   LOP3.LUT R9, R6, 0x20, RZ, 0xc0, !PT ;
        /*1250*/                   SGXT R15, R15, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1260*/                   IMAD.MOV.U32 R11, RZ, RZ, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1270*/                   SGXT R14, R14, 0x1 ;
        /*1280*/                   IMAD R16, R4, 0x2, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*1290*/                   LOP3.LUT R4, R0, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*12a0*/                   IMAD.MOV.U32 R5, RZ, RZ, R111 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*12b0*/                   LOP3.LUT R15, R15, 0x108, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*12c0*/                   IMAD.WIDE.U32 R8, R8, 0x200, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*12d0*/                   LOP3.LUT R19, R14, 0x240, RZ, 0xc0, !PT ;
        /*12e0*/                   LOP3.LUT R15, R15, 0x40, R6, 0xf8, !PT ;
        /*12f0*/                   IMAD.SHL.U32 R17, R4, 0x2, RZ ;
        /*1300*/                   LOP3.LUT R120, R0.reuse, 0xf, RZ, 0xc0, !PT ;
        /*1310*/                   IMAD.SHL.U32 R4, R0, 0x4, RZ ;
        /*1320*/                   IADD3 R121, PT, PT, R123.reuse, 0x2, RZ ;
        /*1330*/                   IMAD R123, R123, UR5, RZ ;
        /*1340*/                   LOP3.LUT R14, R17, 0xa0, R14, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1350*/                   IMAD.WIDE.U32 R12, R120, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1360*/                   LOP3.LUT R19, R19, 0x48, R4, 0x78, !PT ;
        /*1370*/                   LOP3.LUT R111, R15, R14, RZ, 0xfc, !PT ;
        /*1380*/                   IMAD.SHL.U32 R15, R0, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1390*/                   LOP3.LUT R6, R8, R12, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13a0*/                   IMAD.SHL.U32 R14, R120, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13b0*/                   LOP3.LUT R12, R9, R13, RZ, 0xfc, !PT ;
        /*13c0*/                   IMAD R121, R121, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13d0*/                   LOP3.LUT R15, R15, 0x700, RZ, 0xc0, !PT ;
        /*13e0*/                   IMAD.IADD R8, R16, 0x1, R19 ;
        /*13f0*/                   LOP3.LUT R119, R14, R129, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1400*/                   IADD3 R4, P0, PT, R6, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1410*/                   IMAD R115, R120, 0x8, R15 ;
        /*1420*/                   SHF.R.S32.HI R16, RZ, 0x1f, R121 ;
        /*1430*/                   SHF.R.S32.HI R14, RZ, 0x1f, R123 ;
        /*1440*/                   LOP3.LUT R119, R119, 0x10, R0, 0x78, !PT ;
        /*1450*/                   SHF.R.S32.HI R9, RZ, 0x1f, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1460*/                   IADD3.X R6, PT, PT, R12, UR9, RZ, P0, !PT ;
        /*1470*/                   SHF.L.U64.HI R15, R121, 0x2, R16 ;
        /*1480*/                   SHF.L.U64.HI R17, R123, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1490*/                   IADD3 R10, PT, PT, R3, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*14a0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R131 ;
        /*14b0*/                   SHF.R.S32.HI R13, RZ, 0x1f, R133 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*14c0*/                   LOP3.LUT R114, R115, 0x20, RZ, 0x3c, !PT ;
        /*14d0*/                   LOP3.LUT R113, R115.reuse, 0x40, RZ, 0x3c, !PT ;
        /*14e0*/                   LOP3.LUT R112, R115, 0x60, RZ, 0x3c, !PT ;
        /*14f0*/                   LOP3.LUT R118, R119.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1500*/                   LOP3.LUT R117, R119.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1510*/                   LOP3.LUT R116, R119, 0x60, RZ, 0x3c, !PT ;
        /*1520*/                   LOP3.LUT R14, R111, 0x8, RZ, 0x3c, !PT ;
        /*1530*/                   LOP3.LUT R16, R111.reuse, 0x240, RZ, 0x3c, !PT ;
        /*1540*/                   LOP3.LUT R18, R111, 0x248, RZ, 0x3c, !PT ;
        /*1550*/                   LOP3.LUT R19, R8.reuse, 0xa0, RZ, 0x3c, !PT ;
        /*1560*/                   LOP3.LUT R20, R8.reuse, 0x108, RZ, 0x3c, !PT ;
        /*1570*/                   LOP3.LUT R21, R8, 0x1a8, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1580*/                   DEPBAR.LE SB0, 0x0 ;
        /*1590*/                   WARPSYNC.ALL ;
        /*15a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*15b0*/                   ISETP.NE.AND P1, PT, R134, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15c0*/                   LDS.64 R22, [R115+UR4+0x2000] ;
        /*15d0*/                   LDS.64 R52, [R114+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*15e0*/                   LDSM.16.M88.4 R28, [R119+UR4] ;
        /*15f0*/                   LDSM.16.M88.4 R64, [R119+UR4+0x800] ;
        /*1600*/                   LDSM.16.M88.4 R60, [R119+UR4+0x1000] ;
        /*1610*/                   LDSM.16.M88.4 R56, [R119+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1620*/                   LDS.64 R72, [R115+UR4+0x2800] ;
        /*1630*/                   LDS.64 R74, [R114+UR4+0x2800] ;
        /*1640*/                   LDS.64 R84, [R112+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1650*/                   LDSM.16.M88.4 R96, [R118+UR4+0x1800] ;
        /*1660*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1670*/                   LDS.64 R104, [R114+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1680*/                   IMAD.MOV.U32 R26, RZ, RZ, R22 ;
        /*1690*/                   IMAD.MOV.U32 R25, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16a0*/                   LDS.64 R106, [R113+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16b0*/                   IMAD.MOV.U32 R27, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16c0*/                   F2FP.F16.E4M3.UNPACK_B R48, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16d0*/                   IMAD.MOV.U32 R93, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16e0*/                   F2FP.F16.E4M3.UNPACK_B R49, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16f0*/                   IMAD.MOV.U32 R41, RZ, RZ, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1700*/                   F2FP.F16.E4M3.UNPACK_B R50, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1710*/                   IMAD.MOV.U32 R92, RZ, RZ, R22.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1720*/                   F2FP.F16.E4M3.UNPACK_B R51, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1730*/                   IMAD.MOV.U32 R40, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1740*/                   F2FP.F16.E4M3.UNPACK_B R32, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1750*/                   IMAD.MOV.U32 R52, RZ, RZ, R23.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1760*/                   F2FP.F16.E4M3.UNPACK_B R33, R65 ;
        /*1770*/                   LDS.64 R108, [R112+UR4+0x2880] ;
        /*1780*/                   F2FP.F16.E4M3.UNPACK_B R34, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1790*/                   HMMA.16816.F32 R44, R48, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17a0*/                   F2FP.F16.E4M3.UNPACK_B R35, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17b0*/                   IMAD.MOV.U32 R24, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17c0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17d0*/                   IMAD.MOV.U32 R25, RZ, RZ, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17e0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17f0*/                   IMAD.MOV.U32 R22, RZ, RZ, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1800*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1810*/                   HMMA.16816.F32 R68, R32, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1820*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1830*/                   IMAD.MOV.U32 R23, RZ, RZ, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1840*/                   F2FP.F16.E4M3.UNPACK_B R64, R64.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1850*/                   IMAD.MOV.U32 R74, RZ, RZ, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1860*/                   F2FP.F16.E4M3.UNPACK_B R65, R65.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1870*/                   LDSM.16.M88.4 R100, [R116+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1880*/                   F2FP.F16.E4M3.UNPACK_B R66, R66.H1 ;
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R67, R67.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18a0*/                   HMMA.16816.F32 R48, R48, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R36, R60 ;
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R37, R61 ;
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R38, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18e0*/                   IMAD.MOV.U32 R126, RZ, RZ, R106 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R39, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1900*/                   HMMA.16816.F32 R44, R28, R24, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R26, R58 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R27, R59 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R60, R60.H1 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R61, R61.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1950*/                   HMMA.16816.F32 R68, R64, R24, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R24, R56 ;
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R25, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1980*/                   IMAD.MOV.U32 R127, RZ, RZ, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R62, R62.H1 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R63, R63.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19b0*/                   HMMA.16816.F32 R92, R36, R92, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
        /*19f0*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a00*/                   HMMA.16816.F32 R40, R24, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a10*/                   F2FP.F16.E4M3.UNPACK_B R72, R96 ;
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R73, R97.reuse ;
        /*1a30*/                   F2FP.F16.E4M3.UNPACK_B R96, R96.H1 ;
        /*1a40*/                   F2FP.F16.E4M3.UNPACK_B R97, R97.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a50*/                   HMMA.16816.F32 R32, R32, R22, RZ ;
        /*1a60*/                   HMMA.16816.F32 R92, R60, R52.reuse, R92 ;
        /*1a70*/                   HMMA.16816.F32 R40, R56, R52, R40 ;
        /*1a80*/                   LDSM.16.M88.4 R52, [R118+UR4] ;
        /*1a90*/                   HMMA.16816.F32 R36, R36, R22.reuse, RZ ;
        /*1aa0*/                   HMMA.16816.F32 R24, R24, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ab0*/                   LDS.64 R22, [R113+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ac0*/                   HMMA.16816.F32 R28, R28, R74.reuse, R48 ;
        /*1ad0*/                   LDSM.16.M88.4 R48, [R118+UR4+0x800] ;
        /*1ae0*/                   HMMA.16816.F32 R64, R64, R74.reuse, R32 ;
        /*1af0*/                   LDSM.16.M88.4 R32, [R118+UR4+0x1000] ;
        /*1b00*/                   HMMA.16816.F32 R56, R56, R74, R24 ;
        /*1b10*/                   IMAD.MOV.U32 R25, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b20*/                   F2FP.F16.E4M3.UNPACK_B R80, R52 ;
        /*1b30*/                   F2FP.F16.E4M3.UNPACK_B R81, R53 ;
        /*1b40*/                   F2FP.F16.E4M3.UNPACK_B R82, R54 ;
        /*1b50*/                   F2FP.F16.E4M3.UNPACK_B R83, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b60*/                   HMMA.16816.F32 R60, R60, R74, R36 ;
        /*1b70*/                   IMAD.MOV.U32 R37, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b80*/                   F2FP.F16.E4M3.UNPACK_B R74, R98 ;
        /*1b90*/                   LDS.64 R38, [R112+UR4+0x2800] ;
        /*1ba0*/                   F2FP.F16.E4M3.UNPACK_B R75, R99 ;
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bc0*/                   IMAD.MOV.U32 R24, RZ, RZ, R22.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1be0*/                   IMAD.MOV.U32 R36, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c00*/                   IMAD.MOV.U32 R84, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c20*/                   HMMA.16816.F32 R44, R80, R24, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R76, R48 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R77, R49 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R78, R50 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R79, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c70*/                   HMMA.16816.F32 R40, R72, R36, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R26, R34 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R27, R35 ;
        /*1ca0*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cc0*/                   HMMA.16816.F32 R68, R76, R24, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cd0*/                   F2FP.F16.E4M3.UNPACK_B R24, R32.reuse ;
        /*1ce0*/                   F2FP.F16.E4M3.UNPACK_B R25, R33.reuse ;
        /*1cf0*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1d00*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d10*/                   HMMA.16816.F32 R44, R52, R84, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d20*/                   F2FP.F16.E4M3.UNPACK_B R48, R48.H1 ;
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R49, R49.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d40*/                   IMAD.MOV.U32 R23, RZ, RZ, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R50, R50.H1 ;
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R51, R51.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d70*/                   HMMA.16816.F32 R92, R24, R36, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d80*/                   LDS.64 R36, [R113+UR4+0x2800] ;
        /*1d90*/                   F2FP.F16.E4M3.UNPACK_B R98, R98.H1 ;
        /*1da0*/                   F2FP.F16.E4M3.UNPACK_B R99, R99.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1db0*/                   HMMA.16816.F32 R68, R48, R84.reuse, R68 ;
        /*1dc0*/                   HMMA.16816.F32 R40, R96, R84.reuse, R40 ;
        /*1dd0*/                   HMMA.16816.F32 R92, R32, R84, R92 ;
        /*1de0*/                   LDSM.16.M88.4 R84, [R117+UR4+0x1000] ;
        /*1df0*/                   IMAD.MOV.U32 R22, RZ, RZ, R36 ;
        /*1e00*/                   HMMA.16816.F32 R28, R80, R22.reuse, R28 ;
        /*1e10*/                   HMMA.16816.F32 R64, R76, R22, R64 ;
        /*1e20*/                   IMAD.MOV.U32 R77, RZ, RZ, R38 ;
        /*1e30*/                   IMAD.MOV.U32 R38, RZ, RZ, R37 ;
        /*1e40*/                   IMAD.MOV.U32 R76, RZ, RZ, R36 ;
        /*1e50*/                   IMAD.MOV.U32 R37, RZ, RZ, R104 ;
        /*1e60*/                   HMMA.16816.F32 R60, R24, R22, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e70*/                   LDS.64 R22, [R115+UR4+0x2080] ;
        /*1e80*/                   F2FP.F16.E4M3.UNPACK_B R88, R84 ;
        /*1e90*/                   F2FP.F16.E4M3.UNPACK_B R89, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ea0*/                   LDSM.16.M88.4 R24, [R117+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1eb0*/                   F2FP.F16.E4M3.UNPACK_B R90, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ec0*/                   HMMA.16816.F32 R52, R52, R38, R28 ;
        /*1ed0*/                   LDSM.16.M88.4 R28, [R117+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ee0*/                   F2FP.F16.E4M3.UNPACK_B R91, R87 ;
        /*1ef0*/                   F2FP.F16.E4M3.UNPACK_B R84, R84.H1 ;
        /*1f00*/                   F2FP.F16.E4M3.UNPACK_B R85, R85.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f10*/                   HMMA.16816.F32 R56, R72, R76, R56 ;
        /*1f20*/                   LDSM.16.M88.4 R76, [R117+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f30*/                   F2FP.F16.E4M3.UNPACK_B R86, R86.H1 ;
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R87, R87.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f50*/                   HMMA.16816.F32 R32, R32, R38.reuse, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f60*/                   LDS.64 R60, [R115+UR4+0x2880] ;
        /*1f70*/                   LDS.64 R62, [R114+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f80*/                   HMMA.16816.F32 R48, R48, R38.reuse, R64 ;
        /*1f90*/                   HMMA.16816.F32 R96, R96, R38, R56 ;
        /*1fa0*/                   IMAD.MOV.U32 R36, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fb0*/                   F2FP.F16.E4M3.UNPACK_B R64, R24 ;
        /*1fc0*/                   F2FP.F16.E4M3.UNPACK_B R65, R25 ;
        /*1fd0*/                   F2FP.F16.E4M3.UNPACK_B R66, R26 ;
        /*1fe0*/                   F2FP.F16.E4M3.UNPACK_B R67, R27 ;
        /*1ff0*/                   F2FP.F16.E4M3.UNPACK_B R56, R28 ;
        /*2000*/                   F2FP.F16.E4M3.UNPACK_B R57, R29 ;
        /*2010*/                   F2FP.F16.E4M3.UNPACK_B R58, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2020*/                   HMMA.16816.F32 R44, R64, R36, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2030*/                   F2FP.F16.E4M3.UNPACK_B R59, R31 ;
        /*2040*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*2050*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*2060*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2070*/                   HMMA.16816.F32 R36, R56, R36, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2080*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2090*/                   IMAD.MOV.U32 R68, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20a0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20b0*/                   IMAD.MOV.U32 R69, RZ, RZ, R105 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20c0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*20d0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
        /*20e0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
        /*20f0*/                   F2FP.F16.E4M3.UNPACK_B R80, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2100*/                   HMMA.16816.F32 R44, R24, R68, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2110*/                   F2FP.F16.E4M3.UNPACK_B R81, R77 ;
        /*2120*/                   F2FP.F16.E4M3.UNPACK_B R82, R78 ;
        /*2130*/                   F2FP.F16.E4M3.UNPACK_B R83, R79 ;
        /*2140*/                   F2FP.F16.E4M3.UNPACK_B R76, R76.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2150*/                   HMMA.16816.F32 R36, R28, R68, R36 ;
        /*2160*/                   IMAD.MOV.U32 R68, RZ, RZ, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2170*/                   F2FP.F16.E4M3.UNPACK_B R77, R77.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2180*/                   IMAD.MOV.U32 R69, RZ, RZ, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2190*/                   F2FP.F16.E4M3.UNPACK_B R78, R78.H1 ;
        /*21a0*/                   F2FP.F16.E4M3.UNPACK_B R79, R79.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21b0*/                   HMMA.16816.F32 R52, R64, R68, R52 ;
        /*21c0*/                   IMAD.MOV.U32 R64, RZ, RZ, R60 ;
        /*21d0*/                   IMAD.MOV.U32 R65, RZ, RZ, R62 ;
        /*21e0*/                   HMMA.16816.F32 R48, R56, R64, R48 ;
        /*21f0*/                   IMAD.MOV.U32 R56, RZ, RZ, R60 ;
        /*2200*/                   IMAD.MOV.U32 R57, RZ, RZ, R62 ;
        /*2210*/                   HMMA.16816.F32 R32, R88, R56, R32 ;
        /*2220*/                   IMAD.MOV.U32 R56, RZ, RZ, R61 ;
        /*2230*/                   IMAD.MOV.U32 R57, RZ, RZ, R63 ;
        /*2240*/                   HMMA.16816.F32 R24, R24, R56, R52 ;
        /*2250*/                   IMAD.MOV.U32 R52, RZ, RZ, R60 ;
        /*2260*/                   LDSM.16.M88.4 R56, [R116+UR4] ;
        /*2270*/                   IMAD.MOV.U32 R53, RZ, RZ, R62 ;
        /*2280*/                   IMAD.MOV.U32 R62, RZ, RZ, R61 ;
        /*2290*/                   IMAD.MOV.U32 R60, RZ, RZ, R107 ;
        /*22a0*/                   IMAD.MOV.U32 R61, RZ, RZ, R109 ;
        /*22b0*/                   HMMA.16816.F32 R96, R80, R52, R96 ;
        /*22c0*/                   LDSM.16.M88.4 R52, [R116+UR4+0x800] ;
        /*22d0*/                   HMMA.16816.F32 R28, R28, R62, R48 ;
        /*22e0*/                   IMAD.MOV.U32 R48, RZ, RZ, R106 ;
        /*22f0*/                   IMAD.MOV.U32 R49, RZ, RZ, R108 ;
        /*2300*/                   HMMA.16816.F32 R32, R84, R62.reuse, R32 ;
        /*2310*/                   HMMA.16816.F32 R96, R76, R62, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2320*/                   F2FP.F16.E4M3.UNPACK_B R62, R102 ;
        /*2330*/                   F2FP.F16.E4M3.UNPACK_B R63, R103 ;
        /*2340*/                   F2FP.F16.E4M3.UNPACK_B R102, R102.H1 ;
        /*2350*/                   F2FP.F16.E4M3.UNPACK_B R103, R103.H1 ;
        /*2360*/                   F2FP.F16.E4M3.UNPACK_B R72, R56 ;
        /*2370*/                   F2FP.F16.E4M3.UNPACK_B R73, R57 ;
        /*2380*/                   F2FP.F16.E4M3.UNPACK_B R74, R58 ;
        /*2390*/                   F2FP.F16.E4M3.UNPACK_B R75, R59 ;
        /*23a0*/                   F2FP.F16.E4M3.UNPACK_B R68, R52 ;
        /*23b0*/                   F2FP.F16.E4M3.UNPACK_B R69, R53 ;
        /*23c0*/                   F2FP.F16.E4M3.UNPACK_B R70, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*23d0*/                   HMMA.16816.F32 R24, R72, R48, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*23e0*/                   F2FP.F16.E4M3.UNPACK_B R71, R55 ;
        /*23f0*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*2400*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
        /*2410*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2420*/                   HMMA.16816.F32 R28, R68, R48, R28 ;
        /*2430*/                   LDSM.16.M88.4 R48, [R116+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2440*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
        /*2450*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
        /*2460*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
        /*2470*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
        /*2480*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2490*/                   HMMA.16816.F32 R24, R56, R60.reuse, R24 ;
        /*24a0*/                   HMMA.16816.F32 R28, R52, R60, R28 ;
        /*24b0*/                   IMAD.MOV.U32 R60, RZ, RZ, R106 ;
        /*24c0*/                   IMAD.MOV.U32 R61, RZ, RZ, R108 ;
        /*24d0*/                   IMAD.MOV.U32 R108, RZ, RZ, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*24e0*/                   FMNMX R24, RZ, R24, !PT ;
        /*24f0*/                   FMNMX R25, RZ, R25, !PT ;
        /*2500*/                   FMNMX R26, RZ, R26, !PT ;
        /*2510*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2520*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2530*/                   FMNMX R30, RZ, R30, !PT ;
        /*2540*/                   F2FP.F16.E4M3.UNPACK_B R64, R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2550*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2560*/                   F2FP.F16.E4M3.UNPACK_B R65, R49 ;
        /*2570*/                   F2FP.F16.E4M3.UNPACK_B R66, R50 ;
        /*2580*/                   F2FP.F16.E4M3.UNPACK_B R67, R51 ;
        /*2590*/                   F2FP.F16.E4M3.UNPACK_B R48, R48.H1 ;
        /*25a0*/                   F2FP.F16.E4M3.UNPACK_B R49, R49.H1 ;
        /*25b0*/                   F2FP.F16.E4M3.UNPACK_B R50, R50.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25c0*/                   HMMA.16816.F32 R32, R64, R60, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*25d0*/                   F2FP.F16.E4M3.UNPACK_B R51, R51.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25e0*/                   IMAD.MOV.U32 R60, RZ, RZ, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*25f0*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2600*/                   IMAD.MOV.U32 R61, RZ, RZ, R109 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2610*/                   FMNMX R28, RZ, R28, !PT ;
        /*2620*/                   FMNMX R29, RZ, R29, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2630*/                   FADD R30, R30, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2640*/                   IADD3 R25, P0, PT, R7, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2650*/                   FADD R29, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2660*/                   ISETP.GE.U32.AND P5, PT, R25.reuse, 0x40040, PT ;
        /*2670*/                   ISETP.LT.U32.AND P4, PT, R25, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2680*/                   IADD3.X R25, PT, PT, R11, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2690*/                   HMMA.16816.F32 R32, R48, R60, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26a0*/                   F2FP.F16.E4M3.UNPACK_B R60, R100.reuse ;
        /*26b0*/                   F2FP.F16.E4M3.UNPACK_B R61, R101.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*26c0*/                   ISETP.GE.U32.AND.EX P5, PT, R25.reuse, RZ, PT, P5 ;
        /*26d0*/                   ISETP.LT.U32.AND.EX P4, PT, R25, RZ, !P1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26e0*/                   F2FP.F16.E4M3.UNPACK_B R100, R100.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*26f0*/                   HMMA.16816.F32 R96, R60, R126, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2700*/                   F2FP.F16.E4M3.UNPACK_B R101, R101.H1 ;
        /*2710*/                   FMNMX R34, RZ, R34, !PT ;
        /*2720*/                   FMNMX R35, RZ, R35, !PT ;
        /*2730*/                   FMNMX R32, RZ, R32, !PT ;
        /*2740*/                   FMNMX R33, RZ, R33, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2750*/                   FADD R31, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2760*/                   LEA R34, P2, R120, R7, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2770*/                   HMMA.16816.F32 R96, R100, R108, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2780*/                   IADD3 R28, P3, PT, R34, -0x40, RZ ;
        /*2790*/                   IMAD.X R35, RZ, RZ, R11, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27a0*/                   FADD R32, R32, R33 ;
        /*27b0*/                   ISETP.LT.U32.AND P1, PT, R28.reuse, R133, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*27c0*/                   IADD3.X R25, PT, PT, R35, -0x1, RZ, P3, !PT ;
        /*27d0*/                   ISETP.LT.U32.AND P0, PT, R28, R131, PT ;
        /*27e0*/                   ISETP.LT.AND.EX P1, PT, R25, R13, !P5, P1 ;
        /*27f0*/                   ISETP.LT.AND.EX P0, PT, R25, R12, P4, P0 ;
        /*2800*/                   P2R R107, PR, RZ, 0x2 ;
        /*2810*/                   IADD3 R108, P1, PT, R34.reuse, -0x3f, RZ ;
        /*2820*/                   P2R R28, PR, RZ, 0x1 ;
        /*2830*/                   IADD3.X R33, PT, PT, R35, -0x1, RZ, P1, !PT ;
        /*2840*/                   IADD3 R106, P1, PT, R34, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2850*/                   IADD3 R34, P2, PT, R34, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2860*/                   IADD3.X R27, PT, PT, R35.reuse, -0x1, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2870*/                   IADD3.X R25, PT, PT, R35, -0x1, RZ, P2, !PT ;
        /*2880*/                   ISETP.LT.U32.AND P2, PT, R108, R133.reuse, PT ;
        /*2890*/                   ISETP.LT.U32.AND P3, PT, R106, R133, PT ;
        /*28a0*/                   ISETP.LT.AND.EX P2, PT, R33, R13, !P5, P2 ;
        /*28b0*/                   ISETP.LT.U32.AND P6, PT, R34, R133, PT ;
        /*28c0*/                   ISETP.NE.AND P0, PT, R107, RZ, PT ;
        /*28d0*/                   P2R R107, PR, RZ, 0x4 ;
        /*28e0*/                   ISETP.LT.AND.EX P3, PT, R27, R13.reuse, !P5, P3 ;
        /*28f0*/                   ISETP.LT.AND.EX P6, PT, R25, R13, !P5, P6 ;
        /*2900*/                   ISETP.LT.U32.AND P1, PT, R108, R131, PT ;
        /*2910*/                   ISETP.LT.U32.AND P2, PT, R106, R131.reuse, PT ;
        /*2920*/                   ISETP.LT.U32.AND P5, PT, R34, R131, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2930*/                   FMNMX R96, RZ, R96, !PT ;
        /*2940*/                   FMNMX R97, RZ, R97, !PT ;
        /*2950*/                   ISETP.LT.AND.EX P1, PT, R33, R12.reuse, P4, P1 ;
        /*2960*/                   ISETP.LT.AND.EX P2, PT, R27, R12.reuse, P4, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2970*/                   FADD R97, R96, R97 ;
        /*2980*/                   ISETP.LT.AND.EX P5, PT, R25, R12, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2990*/                   IMAD.MOV.U32 R25, RZ, RZ, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 70
        /*29a0*/                   LOP3.LUT P4, RZ, R0, 0x2, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*29b0*/                   FMNMX R98, RZ, R98, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29c0*/                   FSEL R96, R24, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29d0*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29e0*/                   FSEL R35, R26, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*29f0*/                   LDS.64 R26, [R112+UR4+0x2080] ;
        /*2a00*/                   FMNMX R99, RZ, R99, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a10*/                   FSEL R32, R32, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a20*/                   HMMA.16816.F32 R92, R88, R24, R92 ;
        /*2a30*/                   IMAD.MOV.U32 R24, RZ, RZ, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a40*/                   FADD R98, R98, R99 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a50*/                   IMAD.MOV.U32 R25, RZ, RZ, R105 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a60*/                   FSEL R33, R30, RZ, !P4 ;
        /*2a70*/                   FSEL R31, R31, RZ, !P4 ;
        /*2a80*/                   FSEL R34, R29, RZ, !P4 ;
        /*2a90*/                   FSEL R30, R97, RZ, !P4 ;
        /*2aa0*/                   FSEL R29, R98, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2ab0*/                   LEA R88, P4, R123, R4, 0x2 ;
        /*2ac0*/                   IMAD.X R89, R6, 0x1, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2ad0*/                   HMMA.16816.F32 R92, R84, R24, R92 ;
        /*2ae0*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
        /*2af0*/                   ISETP.NE.AND P4, PT, R107, RZ, PT ;
        /*2b00*/                   IMAD.MOV.U32 R25, RZ, RZ, R104 ;
        /*2b10*/                   IMAD.MOV.U32 R104, RZ, RZ, R23 ;
        /*2b20*/                   HMMA.16816.F32 R40, R80, R24, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b30*/                   LDS.64 R24, [R113+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2b40*/                   IMAD.MOV.U32 R23, RZ, RZ, R26 ;
        /*2b50*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*2b60*/                   HMMA.16816.F32 R40, R76, R104, R40 ;
        /*2b70*/                   IMAD.MOV.U32 R22, RZ, RZ, R24 ;
        /*2b80*/                   IMAD.MOV.U32 R26, RZ, RZ, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b90*/                   SHFL.BFLY PT, R24, R33, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2ba0*/                   HMMA.16816.F32 R44, R72, R22.reuse, R44 ;
        /*2bb0*/                   HMMA.16816.F32 R92, R64, R22.reuse, R92 ;
        /*2bc0*/                   HMMA.16816.F32 R36, R68, R22, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2bd0*/                   FADD R33, R33, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2be0*/                   HMMA.16816.F32 R40, R60, R22, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2bf0*/                   SHFL.BFLY PT, R22, R35, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c00*/                   HMMA.16816.F32 R44, R56, R26.reuse, R44 ;
        /*2c10*/                   HMMA.16816.F32 R92, R48, R26.reuse, R92 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c20*/                   SHFL.BFLY PT, R51, R30, 0x1, 0x1f ;
        /*2c30*/                   SHFL.BFLY PT, R48, R29, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c40*/                   HMMA.16816.F32 R36, R52, R26, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2c50*/                   FMNMX R44, RZ, R44, !PT ;
        /*2c60*/                   FMNMX R45, RZ, R45, !PT ;
        /*2c70*/                   FMNMX R46, RZ, R46, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c80*/                   HMMA.16816.F32 R40, R100, R26, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2c90*/                   FMNMX R47, RZ, R47, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ca0*/                   FADD R44, R44, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2cb0*/                   FMNMX R92, RZ, R92, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2cc0*/                   SHFL.BFLY PT, R45, R96, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2cd0*/                   FMNMX R93, RZ, R93, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ce0*/                   FADD R46, R46, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2cf0*/                   FMNMX R94, RZ, R94, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d00*/                   SHFL.BFLY PT, R23, R44, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d10*/                   FMNMX R95, RZ, R95, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d20*/                   FADD R92, R92, R93 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d30*/                   FMNMX R38, RZ, R38, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d40*/                   SHFL.BFLY PT, R93, R32, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d50*/                   FMNMX R39, RZ, R39, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d60*/                   FADD R94, R94, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d70*/                   FMNMX R36, RZ, R36, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d80*/                   SHFL.BFLY PT, R47, R92, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d90*/                   FMNMX R37, RZ, R37, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2da0*/                   FADD R38, R38, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2db0*/                   FMNMX R40, RZ, R40, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2dc0*/                   SHFL.BFLY PT, R25, R46, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2dd0*/                   FMNMX R41, RZ, R41, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2de0*/                   FADD R36, R36, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2df0*/                   FMNMX R42, RZ, R42, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e00*/                   SHFL.BFLY PT, R37, R38, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2e10*/                   FMNMX R43, RZ, R43, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e20*/                   FADD R40, R40, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e30*/                   SHFL.BFLY PT, R41, R94, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e40*/                   FADD R45, R96, R45 ;
        /*2e50*/                   FADD R42, R42, R43 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e60*/                   SHFL.BFLY PT, R26, R31, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e70*/                   FADD R44, R44, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e80*/                   SHFL.BFLY PT, R27, R36, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e90*/                   FADD R93, R32, R93 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ea0*/                   SHFL.BFLY PT, R43, R40, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2eb0*/                   FADD R92, R92, R47 ;
        /*2ec0*/                   FADD R47, R35, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ed0*/                   SHFL.BFLY PT, R39, R34, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ee0*/                   FADD R46, R46, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ef0*/                   SHFL.BFLY PT, R49, R42, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f00*/                   FADD R32, R38, R37 ;
        /*2f10*/                   FADD R94, R94, R41 ;
        /*2f20*/                   FADD R41, R30, R51 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f30*/                   STS.64 [R111+UR4+0x3000], R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f40*/                   FADD R95, R31, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f50*/                   STS.64 [R111+UR4+0x3010], R92 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f60*/                   FADD R36, R36, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f70*/                   STS.64 [R14+UR4+0x3000], R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f80*/                   FADD R40, R40, R43 ;
        /*2f90*/                   FADD R43, R29, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fa0*/                   STS.64 [R14+UR4+0x3010], R94 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fb0*/                   FADD R37, R34, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2fc0*/                   LOP3.LUT R39, R7, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fd0*/                   STS.64 [R16+UR4+0x3010], R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fe0*/                   FADD R42, R42, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2ff0*/                   STS.64 [R16+UR4+0x3000], R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*3000*/                   IMAD.HI.U32 R23, R39, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3010*/                   STS.64 [R18+UR4+0x3000], R32 ;
        /*3020*/                   STS.64 [R18+UR4+0x3010], R42 ;
        /*3030*/                   NOP ;
        /*3040*/                   LDS.64 R24, [R8+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3050*/                   LOP3.LUT R37, R7, 0x20, R132, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3060*/                   IMAD.MOV.U32 R33, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*3070*/                   SHF.R.U32.HI R32, RZ, 0x8, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3080*/                   LDS.64 R26, [R19+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*3090*/                   IMAD.HI.U32 R22, R37, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30a0*/                   IMNMX.U32 R23, R32, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*30b0*/                   LDS.64 R30, [R20+UR4+0x3000] ;
        /*30c0*/                   LDS.64 R34, [R21+UR4+0x3000] ;
        /*30d0*/               @P0 STG.E desc[UR10][R88.64], R24 ;
        /*30e0*/                   ISETP.NE.AND P0, PT, R28, RZ, PT ;
        /*30f0*/               @P4 STG.E desc[UR10][R88.64+0x4], R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*3100*/                   LEA R28, P4, R121, R4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3110*/               @P3 STG.E desc[UR10][R88.64+0x8], R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3120*/                   ISETP.GE.U32.AND P3, PT, R110, R10, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*3130*/                   IMAD.X R29, R6, 0x1, R15, P4 ;
        /*3140*/                   ISETP.LT.U32.AND P4, PT, R39, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3150*/               @P6 STG.E desc[UR10][R88.64+0xc], R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3160*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3170*/               @P0 STG.E desc[UR10][R28.64], R25 ;
        /*3180*/                   ISETP.LT.U32.AND P0, PT, R37, R2, PT ;
        /*3190*/                   ISETP.LT.U32.AND.EX P4, PT, R11.reuse, RZ, !P3, P4 ;
        /*31a0*/               @P1 STG.E desc[UR10][R28.64+0x4], R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*31b0*/                   SHF.R.U32.HI R30, RZ, 0x8, R22 ;
        /*31c0*/                   ISETP.LT.U32.AND.EX P0, PT, R11, RZ, !P3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*31d0*/               @P2 STG.E desc[UR10][R28.64+0x8], R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*31e0*/                   IMNMX.U32 R26, R30, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*31f0*/                   IMAD.MOV.U32 R34, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*3200*/                   LEA R22, P1, R23, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3210*/               @P5 STG.E desc[UR10][R28.64+0xc], R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*3220*/                   LEA R24, P2, R26, UR6, 0x2 ;
        /*3230*/                   LEA.HI.X R23, R23, UR7, RZ, 0x2, P1 ;
        /*3240*/                   LEA.HI.X R25, R26, UR7, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3250*/                   LDC.64 R26, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3260*/               @P4 LDG.E R33, desc[UR10][R22.64] ;
        /*3270*/               @P0 LDG.E R34, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*3280*/                   IMAD R31, R30, -0x110, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3290*/                   LOP3.LUT R45, R7.reuse, 0x8, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*32a0*/                   IMAD R32, R32, -0x110, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*32b0*/                   LOP3.LUT R57, R7, 0x28, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*32c0*/                   IMAD R31, R31, UR13, RZ ;
        /*32d0*/                   IMAD R29, R32, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*32e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*32f0*/                   SHF.R.S32.HI R36, RZ, 0x1f, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3300*/                   IMAD.WIDE.U32 R22, R33, UR12, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3310*/                   SHF.R.S32.HI R30, RZ, 0x1f, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3320*/                   IMAD R36, R36, UR12, RZ ;
        /*3330*/                   IADD3 R40, P0, PT, R29, R22, RZ ;
        /*3340*/                   IMAD.WIDE.U32 R24, R34, UR12, R26 ;
        /*3350*/                   SHF.R.S32.HI R27, RZ, 0x1f, R29 ;
        /*3360*/                   IMAD R30, R30, UR12, RZ ;
        /*3370*/                   IADD3 R42, P1, PT, R31, R24, RZ ;
        /*3380*/                   IMAD R36, R33, R9.reuse, R36 ;
        /*3390*/                   SHF.R.S32.HI R33, RZ, 0x1f, R31 ;
        /*33a0*/                   IMAD R30, R34, R9, R30 ;
        /*33b0*/                   IADD3.X R41, PT, PT, R27, R23, R36, P0, !PT ;
        /*33c0*/                   IADD3.X R43, PT, PT, R33, R25, R30, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*33d0*/                   IADD3 R59, P1, PT, R130, R7, RZ ;
        /*33e0*/                   LOP3.LUT R23, R7, 0x10, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*33f0*/                   STS.128 [R128+UR4+0x3000], R40 ;
        /*3400*/                   NOP ;
        /*3410*/                   LDS.128 R24, [R125+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3420*/                   IMAD.X R56, RZ, RZ, R11, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3430*/                   ISETP.GE.U32.AND P0, PT, R59, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3440*/                   LDS.128 R28, [R125+UR4+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3450*/                   ISETP.GE.U32.AND P1, PT, R45, R2.reuse, PT ;
        /*3460*/                   ISETP.GE.U32.AND.EX P0, PT, R56, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3470*/                   LDS.128 R32, [R125+UR4+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3480*/                   ISETP.GE.U32.AND.EX P2, PT, R11, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3490*/                   SEL R22, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34a0*/                   LDS.128 R36, [R125+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*34b0*/                   ISETP.GE.U32.AND P0, PT, R23, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34c0*/                   SEL R23, R22, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34d0*/                   LDS.128 R44, [R125+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*34e0*/                   LOP3.LUT R41, R7, 0x18, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34f0*/                   ISETP.NE.U32.AND P5, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3500*/                   LDS.128 R48, [R125+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3510*/                   ISETP.GE.U32.AND.EX P0, PT, R11, RZ, PT, P0 ;
        /*3520*/                   ISETP.GE.U32.AND P1, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3530*/                   LDS.128 R52, [R125+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3540*/                   LOP3.LUT R41, R7, 0x20, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3550*/                   IADD3 R22, P4, PT, R129, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3560*/                   SEL R24, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3570*/                   IMAD.X R23, RZ, RZ, R25, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3580*/                   SEL R25, R24, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3590*/                   IADD3 R24, P4, PT, R129, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35a0*/                   SEL R28, RZ, 0x10, P0 ;
        /*35b0*/                   ISETP.NE.U32.AND P2, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35c0*/                   IMAD.X R25, RZ, RZ, R29, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35d0*/                   SEL R29, R28, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35e0*/                   IADD3 R28, P4, PT, R129, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*35f0*/                   ISETP.GE.U32.AND P0, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3600*/                   LDS.128 R40, [R125+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3610*/                   ISETP.GE.U32.AND.EX P0, PT, R11, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3620*/              @!PT LDS RZ, [RZ] ;
        /*3630*/              @!PT LDS RZ, [RZ] ;
        /*3640*/              @!PT LDS RZ, [RZ] ;
        /*3650*/                   LDGSTS.E.BYPASS.128 [R124], desc[UR10][R22.64], P5 ;
        /*3660*/                   ISETP.NE.U32.AND P5, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3670*/                   IMAD.X R29, RZ, RZ, R33, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3680*/                   ISETP.GE.U32.AND.EX P4, PT, R11, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3690*/                   LDGSTS.E.BYPASS.128 [R124+0x400], desc[UR10][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*36a0*/                   LOP3.LUT R33, R7, 0x30, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36b0*/                   IADD3 R32, P1, PT, R129, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36c0*/                   SEL R36, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36d0*/                   ISETP.GE.U32.AND P4, PT, R33, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36e0*/                   IMAD.X R33, RZ, RZ, R37, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36f0*/                   IADD3 R37, P1, PT, R59, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3700*/                   LDGSTS.E.BYPASS.128 [R124+0x800], desc[UR10][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3710*/                   LOP3.LUT R23, R7, 0x38, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3720*/                   SEL R36, R36, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3730*/                   IMAD.X R25, RZ, RZ, R56, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3740*/                   IADD3 R22, P1, PT, R129, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3750*/                   ISETP.GE.U32.AND P2, PT, R57, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3760*/                   SEL R24, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3770*/                   ISETP.GE.U32.AND P0, PT, R23, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3780*/                   IMAD.X R23, RZ, RZ, R27, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3790*/                   ISETP.NE.U32.AND P5, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37a0*/                   ISETP.GE.U32.AND P1, PT, R37, R2, PT ;
        /*37b0*/                   ISETP.GE.U32.AND.EX P2, PT, R11, RZ, PT, P2 ;
        /*37c0*/                   ISETP.GE.U32.AND.EX P4, PT, R11, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37d0*/                   SEL R24, R24, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37e0*/                   ISETP.GE.U32.AND.EX P1, PT, R25, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37f0*/                   SEL R25, RZ, 0x10, P2 ;
        /*3800*/                   LDGSTS.E.BYPASS.128 [R124+0xc00], desc[UR10][R32.64], P5 ;
        /*3810*/                   SEL R26, RZ, 0x10, P4 ;
        /*3820*/                   ISETP.NE.U32.AND P2, PT, R24, RZ, PT ;
        /*3830*/                   SEL R25, R25, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3840*/                   IADD3 R24, P4, PT, R129, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3850*/                   SEL R26, R26, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3860*/                   ISETP.GE.U32.AND.EX P0, PT, R11, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3870*/                   ISETP.NE.U32.AND P5, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3880*/                   IMAD.X R25, RZ, RZ, R31, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3890*/                   ISETP.NE.U32.AND P4, PT, R26, RZ, PT ;
        /*38a0*/                   LDGSTS.E.BYPASS.128 [R124+0x1000], desc[UR10][R22.64], P2 ;
        /*38b0*/                   SEL R26, RZ, 0x10, P0 ;
        /*38c0*/                   SEL R28, RZ, 0x10, P1 ;
        /*38d0*/                   SEL R27, R26, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38e0*/                   IADD3 R26, P0, PT, R129, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38f0*/                   SEL R29, R28, RZ, !P3 ;
        /*3900*/                   LDGSTS.E.BYPASS.128 [R124+0x1400], desc[UR10][R24.64], P5 ;
        /*3910*/                   ISETP.NE.U32.AND P1, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3920*/                   IMAD.X R27, RZ, RZ, R35, P0 ;
        /*3930*/                   IADD3 R28, P2, PT, R129, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3940*/                   LOP3.LUT R31, R7, 0xc, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3950*/                   ISETP.NE.U32.AND P0, PT, R29, RZ, PT ;
        /*3960*/                   LDGSTS.E.BYPASS.128 [R124+0x1800], desc[UR10][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3970*/                   LOP3.LUT R23, R7, 0x14, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3980*/                   IMAD.X R29, RZ, RZ, R39, P2 ;
        /*3990*/                   IADD3 R22, P4, PT, R129, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39a0*/                   ISETP.GE.U32.AND P5, PT, R31, R2.reuse, PT ;
        /*39b0*/                   ISETP.GE.U32.AND P2, PT, R23, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*39c0*/                   IMAD.X R23, RZ, RZ, R41, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39d0*/                   ISETP.GE.U32.AND.EX P5, PT, R11, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39e0*/                   LDGSTS.E.BYPASS.128 [R124+0x1c00], desc[UR10][R28.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*39f0*/                   LOP3.LUT R25, R7, 0x24, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a00*/                   IADD3 R24, P1, PT, R129, R44, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3a10*/                   LDGSTS.E.BYPASS.128 [R122], desc[UR10][R22.64], P0 ;
        /*3a20*/                   SEL R32, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a30*/                   LOP3.LUT R27, R7, 0x2c, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a40*/                   IADD3 R26, P5, PT, R129, R48, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a50*/                   LOP3.LUT R31, R7, 0x1c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3a60*/                   ISETP.GE.U32.AND P0, PT, R25, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a70*/                   IMAD.X R25, RZ, RZ, R45, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3a80*/                   ISETP.GE.U32.AND P1, PT, R27, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a90*/                   IMAD.X R27, RZ, RZ, R49, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3aa0*/                   ISETP.GE.U32.AND P4, PT, R31, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ab0*/                   IADD3 R22, P5, PT, R129, R52, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3ac0*/                   ISETP.GE.U32.AND.EX P2, PT, R11, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3ad0*/                   LOP3.LUT R29, R7, 0x34, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ae0*/                   IMAD.X R23, RZ, RZ, R53, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3af0*/                   ISETP.GE.U32.AND.EX P4, PT, R11.reuse, RZ, PT, P4 ;
        /*3b00*/                   ISETP.GE.U32.AND.EX P0, PT, R11, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b10*/                   SEL R33, R32, RZ, !P3 ;
        /*3b20*/                   SEL R34, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b30*/                   IADD3 R28, P5, PT, R129, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3b40*/                   ISETP.GE.U32.AND P2, PT, R29, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b50*/                   SEL R35, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b60*/                   IMAD.X R29, RZ, RZ, R43, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3b70*/                   LOP3.LUT R31, R7, 0x3c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b80*/                   IADD3 R30, P4, PT, R129, R46, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b90*/                   SEL R36, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3ba0*/                   ISETP.GE.U32.AND.EX P1, PT, R11, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3bb0*/                   ISETP.NE.U32.AND P0, PT, R33, RZ, PT ;
        /*3bc0*/                   SEL R34, R34, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3bd0*/                   ISETP.GE.U32.AND.EX P2, PT, R11, RZ, PT, P2 ;
        /*3be0*/                   ISETP.GE.U32.AND P5, PT, R31, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3bf0*/                   IMAD.X R31, RZ, RZ, R47, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c00*/                   SEL R37, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c10*/                   IADD3 R32, P4, PT, R129, R50, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c20*/                   ISETP.NE.U32.AND P1, PT, R34, RZ, PT ;
        /*3c30*/                   LDGSTS.E.BYPASS.128 [R122+0x400], desc[UR10][R24.64], P0 ;
        /*3c40*/                   SEL R34, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c50*/                   IMAD.X R33, RZ, RZ, R51, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c60*/                   SEL R35, R35, RZ, !P3 ;
        /*3c70*/                   SEL R36, R36, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3c80*/                   ISETP.GE.U32.AND.EX P5, PT, R11, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c90*/                   SEL R37, R37, RZ, !P3 ;
        /*3ca0*/                   SEL R34, R34, RZ, !P3 ;
        /*3cb0*/                   LDGSTS.E.BYPASS.128 [R122+0x800], desc[UR10][R26.64], P1 ;
        /*3cc0*/                   ISETP.NE.U32.AND P4, PT, R35, RZ, PT ;
        /*3cd0*/                   ISETP.NE.U32.AND P2, PT, R36, RZ, PT ;
        /*3ce0*/                   SEL R35, RZ, 0x10, P5 ;
        /*3cf0*/                   ISETP.NE.U32.AND P5, PT, R37, RZ, PT ;
        /*3d00*/                   ISETP.NE.U32.AND P0, PT, R34, RZ, PT ;
        /*3d10*/                   SEL R35, R35, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3d20*/                   IADD3 R34, P3, PT, R129, R54, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3d30*/                   LDGSTS.E.BYPASS.128 [R122+0xc00], desc[UR10][R22.64], P4 ;
        /*3d40*/                   ISETP.NE.U32.AND P1, PT, R35, RZ, PT ;
        /*3d50*/                   LDGSTS.E.BYPASS.128 [R122+0x1000], desc[UR10][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3d60*/                   IMAD.X R35, RZ, RZ, R55, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3d70*/                   IADD3 R4, P2, PT, R4, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3d80*/                   LDGSTS.E.BYPASS.128 [R122+0x1400], desc[UR10][R30.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3d90*/                   IMAD.X R6, RZ, RZ, R6, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3da0*/                   LDGSTS.E.BYPASS.128 [R122+0x1800], desc[UR10][R32.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3db0*/                   IADD3 R110, P0, PT, R110, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3dc0*/                   LDGSTS.E.BYPASS.128 [R122+0x1c00], desc[UR10][R34.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3dd0*/                   IADD3 R7, P1, PT, R7, 0x40, RZ ;
        /*3de0*/                   IMAD.X R5, RZ, RZ, R5, P0 ;
        /*3df0*/                   ISETP.NE.U32.AND P0, PT, R3, R110, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3e00*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3e10*/                   IMAD.X R11, RZ, RZ, R11, P1 ;
        /*3e20*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R5, PT, P0 ;
        /*3e30*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3e40*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3e50*/                   DEPBAR.LE SB0, 0x0 ;
        /*3e60*/                   WARPSYNC.ALL ;
        /*3e70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3e80*/                   EXIT ;
.L_x_2:
        /*3e90*/                   BRA `(.L_x_2);
        /*3ea0*/                   NOP;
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
