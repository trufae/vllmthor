// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/e2bf17db.ptx
// PTX SHA-256 a953b4366b99b540ce6d8d5c7ab0ccaf07d012dbb6a0dfe64025c86c96b9330b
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
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   LDCU.64 UR10, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0020*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 50
        /*0030*/                   S2UR UR5, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0040*/                   LDCU.64 UR6, c[0x0][0x398] ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0050*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0060*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0070*/                   UIMAD UR4, UR5, 0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0080*/                   LOP3.LUT R2, R0, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 53
        /*0090*/                   ISETP.NE.U32.AND P0, PT, R2.reuse, 0x3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*00a0*/                   IADD3 R2, PT, PT, R2, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*00b0*/                   LEA R4, P1, R2, UR6, 0x2 ;
        /*00c0*/                   LEA.HI.X.SX32 R5, R2, UR7, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*00d0*/               @P0 LDG.E R3, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00e0*/                   SHF.R.U32.HI R123, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*00f0*/                   IMAD.MOV.U32 R131, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 53
        /*0100*/                   LOP3.LUT P2, RZ, R0, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0110*/                   S2R R110, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0120*/                   SGXT.U32 R123, R123, 0x1 ;
        /*0130*/                   P2R R134, PR, RZ, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0140*/                   IADD3 R123, PT, PT, R123, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0150*/                   LEA R4, P1, R123, UR6, 0x2 ;
        /*0160*/                   LEA.HI.X.SX32 R5, R123, UR7, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0170*/              @!P2 LDG.E R131, desc[UR10][R4.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0180*/                   IMAD.SHL.U32 R13, R110, 0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0190*/                   SHFL.BFLY PT, R2, R3, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*01a0*/                   IMNMX R6, R2, R3, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*01b0*/                   SHFL.BFLY PT, R7, R6, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*01c0*/                   IMNMX R2, R6, R7, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*01d0*/                   ISETP.GE.AND P0, PT, R13, R2, PT ;
        /*01e0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*01f0*/                   LOP3.LUT R132, R0.reuse, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0200*/                   LDCU.64 UR14, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0210*/                   LOP3.LUT R29, R13.reuse, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0220*/                   LDC.64 R10, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0230*/                   LOP3.LUT R31, R13, 0x20, R132, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0240*/                   LDCU UR6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0250*/                   SHF.R.U32.HI R130, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0260*/                   IMAD.SHL.U32 R129, R0, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0270*/                   IADD3 R3, PT, PT, R2, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0280*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0290*/                   SGXT.U32 R130, R130, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*02a0*/                   LDG.E R133, desc[UR10][R4.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02b0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*02c0*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*02d0*/                   LOP3.LUT R129, R129, 0x70, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02e0*/                   LEA.HI R6, R6, R3, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*02f0*/                   IADD3 R3, PT, PT, R110, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0300*/                   UIMAD UR4, UR4, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0310*/                   IMAD R7, R130, UR15, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0320*/                   SHF.R.S32.HI R6, RZ, 0x6, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0330*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
        /*0340*/                   SHF.R.S32.HI R8, RZ, 0x1f, R7 ;
        /*0350*/                   IADD3 R10, P0, P1, R7, UR4, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0360*/                   IMNMX R3, R3, R6, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0370*/                   IADD3.X R8, PT, PT, R8, UR7, R11, P0, P1 ;
        /*0380*/                   IADD3 R6, P0, PT, R129, R10, RZ ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0390*/                   IMAD.HI.U32 R5, R31, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*03a0*/                   IMNMX R3, R3, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03b0*/                   IMAD.X R7, RZ, RZ, R8, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*03c0*/                   IMAD.HI.U32 R8, R29, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03d0*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR14 ;
        /*03e0*/                   IADD3 R4, P0, PT, R6, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03f0*/                   UIMAD UR4, UR5, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0400*/                   SHF.R.U32.HI R28, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0410*/                   LDG.E.128 R16, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0420*/                   SHF.R.U32.HI R30, RZ, 0x8, R8 ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0430*/                   ISETP.GE.AND P1, PT, R110, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0440*/                   ULEA UR6, UP0, UR4, UR8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0450*/                   IADD3.X R5, PT, PT, R7, UR12, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0460*/                   IMNMX.U32 R9, R30, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0470*/                   ISETP.LT.U32.AND P5, PT, R31, R2.reuse, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0480*/                   IMNMX.U32 R6, R28, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0490*/                   ULEA.HI.X.SX32 UR7, UR4, UR9, 0x2, UP0 ;
        /*04a0*/                   LEA R14, P3, R9, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04b0*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*04c0*/                   LEA R20, P4, R6.reuse, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*04d0*/                   IMAD.MOV.U32 R39, RZ, RZ, RZ ;
        /*04e0*/                   ISETP.LT.U32.AND P0, PT, R29, R2, !P1 ;
        /*04f0*/                   IMAD.MOV.U32 R37, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0500*/                   LEA.HI.X R21, R6, UR7, RZ, 0x2, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0510*/                   LDG.E.128 R24, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0520*/                   IADD3 R8, P2, PT, R4, UR14, RZ ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0530*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0540*/                   LEA.HI.X R15, R9, UR7, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0550*/               @P5 LDG.E R39, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0560*/                   IADD3.X R9, PT, PT, R5, UR12, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0570*/                   LOP3.LUT R125, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0580*/                   UMOV UR4, 0x400 ;
        /*0590*/                   F2FP.F16.E4M3.UNPACK_B R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*05a0*/               @P0 LDG.E R37, desc[UR10][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05b0*/                   LDC.64 R6, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05c0*/                   IMAD.SHL.U32 R5, R125, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05d0*/                   LDCU.64 UR12, c[0x0][0x3b0] ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*05e0*/                   IMAD.MOV.U32 R33, RZ, RZ, R32.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*05f0*/                   LDG.E.128 R8, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0600*/                   IMAD.SHL.U32 R4, R132, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0610*/                   IMAD.MOV.U32 R34, RZ, RZ, R32 ;
        /*0620*/                   IMAD.MOV.U32 R35, RZ, RZ, R32.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0630*/                   LOP3.LUT R12, R4, R5, RZ, 0x3c, !PT ;
        /*0640*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0650*/                   IMAD R14, R30, -0x110, R29 ;
        /*0660*/                   IMAD R4, R28, -0x110, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0670*/                   IMAD.MOV.U32 R40, RZ, RZ, R32.reuse ;
        /*0680*/                   IMAD.MOV.U32 R41, RZ, RZ, R32.reuse ;
        /*0690*/                   STS.128 [R12+UR4+0x2c00], R32 ;
        /*06a0*/                   IMAD.MOV.U32 R42, RZ, RZ, R32 ;
        /*06b0*/                   IMAD.MOV.U32 R43, RZ, RZ, R32 ;
        /*06c0*/                   STS.128 [R12+UR4+0x2c10], R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*06d0*/                   IMAD R33, R14, R7.reuse, RZ ;
        /*06e0*/                   IMAD R7, R4, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*06f0*/                   SHF.R.S32.HI R35, RZ, 0x1f, R33 ;
        /*0700*/                   SHF.R.S32.HI R41, RZ, 0x1f, R7 ;
        /*0710*/                   IMAD.SHL.U32 R128, R132, 0x10, RZ ;
        /*0720*/                   IMAD.SHL.U32 R125, R125, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0730*/                   LOP3.LUT R124, R128, R125, RZ, 0x3c, !PT ;
        /*0740*/                   IADD3 R124, PT, PT, R124, UR4, RZ ;
        /*0750*/                   LOP3.LUT R122, R128, 0x240, R125, 0x96, !PT ;
        /*0760*/                   IADD3 R122, PT, PT, R122, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0770*/                   F2FP.F16.E4M3.UNPACK_B R20, R16.reuse ;
        /*0780*/                   F2FP.F16.E4M3.UNPACK_B R21, R16.H1 ;
        /*0790*/                   F2FP.F16.E4M3.UNPACK_B R22, R17.reuse ;
        /*07a0*/                   F2FP.F16.E4M3.UNPACK_B R23, R17.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*07b0*/                   STS.128 [R12+UR4+0x2000], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07c0*/                   F2FP.F16.E4M3.UNPACK_B R16, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07d0*/                   IMAD.WIDE R14, R39, R6, RZ ;
        /*07e0*/                   IMAD.WIDE R4, R37, R6, RZ ;
        /*07f0*/                   IADD3 R7, P3, P4, R7, UR8, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0800*/                   F2FP.F16.E4M3.UNPACK_B R20, R8.reuse ;
        /*0810*/                   F2FP.F16.E4M3.UNPACK_B R21, R8.H1 ;
        /*0820*/                   F2FP.F16.E4M3.UNPACK_B R22, R9.reuse ;
        /*0830*/                   F2FP.F16.E4M3.UNPACK_B R23, R9.H1 ;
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
        /*08b0*/                   F2FP.F16.E4M3.UNPACK_B R28, R24.reuse ;
        /*08c0*/                   F2FP.F16.E4M3.UNPACK_B R29, R24.H1 ;
        /*08d0*/                   F2FP.F16.E4M3.UNPACK_B R30, R25.reuse ;
        /*08e0*/                   F2FP.F16.E4M3.UNPACK_B R31, R25.H1 ;
        /*08f0*/                   F2FP.F16.E4M3.UNPACK_B R17, R18.H1 ;
        /*0900*/                   F2FP.F16.E4M3.UNPACK_B R24, R26 ;
        /*0910*/                   F2FP.F16.E4M3.UNPACK_B R25, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0920*/                   STS.128 [R12+UR4+0x2810], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0930*/                   F2FP.F16.E4M3.UNPACK_B R18, R19 ;
        /*0940*/                   F2FP.F16.E4M3.UNPACK_B R26, R27 ;
        /*0950*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
        /*0960*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0970*/                   STS.128 [R12+UR4+0x2400], R28 ;
        /*0980*/                   STS.128 [R12+UR4+0x2010], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0990*/                   IMAD.MOV.U32 R8, RZ, RZ, R33 ;
        /*09a0*/                   IMAD.MOV.U32 R9, RZ, RZ, R4 ;
        /*09b0*/                   IMAD.MOV.U32 R10, RZ, RZ, R7 ;
        /*09c0*/                   IMAD.MOV.U32 R11, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*09d0*/                   STS.128 [R12+UR4+0x2410], R24 ;
        /*09e0*/                   STS.128 [R12+UR4+0x2800], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09f0*/                   STS.128 [R128+UR4+0x3000], R8 ;
        /*0a00*/                   NOP ;
        /*0a10*/                   LDS.128 R40, [R125+UR4+0x3000] ;
        /*0a20*/                   LDS.128 R36, [R125+UR4+0x3080] ;
        /*0a30*/                   LDS.128 R32, [R125+UR4+0x3100] ;
        /*0a40*/                   LDS.128 R28, [R125+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0a50*/                   LOP3.LUT R5, R130, R13, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a60*/                   LOP3.LUT R7, R13, 0x8, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a70*/                   LDS.128 R24, [R125+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a80*/                   ISETP.GE.U32.AND P5, PT, R5, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a90*/                   SEL R12, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0aa0*/                   LDS.128 R20, [R125+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ab0*/                   LOP3.LUT R5, R13, 0x20, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ac0*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ad0*/                   LOP3.LUT R7, R13, 0x28, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ae0*/                   ISETP.GE.U32.AND P3, PT, R5, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0af0*/                   LOP3.LUT R15, R13, 0x10, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b00*/                   SEL R8, R12, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b10*/                   IADD3 R4, P1, PT, R129, R40, RZ ;
        /*0b20*/                   IMAD.X R5, RZ, RZ, R41, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b30*/                   ISETP.GE.U32.AND P1, PT, R7, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b40*/                   SEL R7, R12, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b50*/                   ISETP.GE.U32.AND P4, PT, R15, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b60*/                   LOP3.LUT R17, R13, 0x18, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b70*/                   ISETP.NE.U32.AND P0, PT, R8, RZ, PT ;
        /*0b80*/                   ISETP.NE.U32.AND P5, PT, R7, RZ, PT ;
        /*0b90*/                   SEL R8, R12.reuse, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ba0*/                   ISETP.GE.U32.AND P2, PT, R17, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bb0*/                   IADD3 R14, P4, PT, R129, R36, RZ ;
        /*0bc0*/                   LDS.128 R16, [R125+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bd0*/                   SEL R7, R12, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0be0*/                   IMAD.X R15, RZ, RZ, R37, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bf0*/                   ISETP.NE.U32.AND P2, PT, R8, RZ, PT ;
        /*0c00*/                   ISETP.NE.U32.AND P4, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c10*/                   LDS.128 R8, [R125+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c20*/                   LOP3.LUT R7, R13, 0x30, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c30*/              @!PT LDS RZ, [RZ] ;
        /*0c40*/              @!PT LDS RZ, [RZ] ;
        /*0c50*/              @!PT LDS RZ, [RZ] ;
        /*0c60*/                   LDGSTS.E.BYPASS.128 [R124], desc[UR10][R4.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c70*/                   IADD3 R32, P0, PT, R129, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c80*/                   LDGSTS.E.BYPASS.128 [R124+0x400], desc[UR10][R14.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c90*/                   IADD3 R28, P5, PT, R129, R28, RZ ;
        /*0ca0*/                   IMAD.X R33, RZ, RZ, R33, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0cb0*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cc0*/                   SEL R7, R12, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cd0*/                   IMAD.X R29, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ce0*/                   LDGSTS.E.BYPASS.128 [R124+0x800], desc[UR10][R32.64], P2 ;
        /*0cf0*/                   ISETP.NE.U32.AND P2, PT, R7, RZ, PT ;
        /*0d00*/                   LDGSTS.E.BYPASS.128 [R124+0xc00], desc[UR10][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d10*/                   IADD3 R14, P4, PT, R129, R38, RZ ;
        /*0d20*/                   IADD3 R4, P3, PT, R129.reuse, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d30*/                   LOP3.LUT R7, R130, 0x4, R13, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d40*/                   IMAD.X R15, RZ, RZ, R39, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d50*/                   SEL R36, R12.reuse, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d60*/                   IMAD.X R5, RZ, RZ, R43, P3 ;
        /*0d70*/                   IADD3 R32, P4, PT, R129, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d80*/                   ISETP.GE.U32.AND P3, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d90*/                   SEL R34, R12, RZ, !P0 ;
        /*0da0*/                   LDGSTS.E.BYPASS.128 [R124+0x1000], desc[UR10][R4.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0db0*/                   LOP3.LUT R37, R13, 0x38, R130, 0xfe, !PT ;
        /*0dc0*/                   LOP3.LUT R7, R13, 0xc, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0dd0*/                   ISETP.NE.U32.AND P0, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0de0*/                   ISETP.GE.U32.AND P5, PT, R37, R2.reuse, PT ;
        /*0df0*/                   ISETP.GE.U32.AND P1, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e00*/                   IMAD.X R33, RZ, RZ, R35, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0e10*/                   LOP3.LUT R7, R13, 0x14, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e20*/                   ISETP.NE.U32.AND P2, PT, R34, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e30*/                   IADD3 R28, P4, PT, R129, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e40*/                   SEL R30, R12.reuse, RZ, !P5 ;
        /*0e50*/                   LDGSTS.E.BYPASS.128 [R124+0x1400], desc[UR10][R14.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0e60*/                   ISETP.GE.U32.AND P5, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e70*/                   SEL R7, R12.reuse, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e80*/                   IMAD.X R29, RZ, RZ, R31, P4 ;
        /*0e90*/                   IADD3 R24, P3, PT, R129, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ea0*/                   ISETP.NE.U32.AND P0, PT, R7, RZ, PT ;
        /*0eb0*/                   LDGSTS.E.BYPASS.128 [R124+0x1800], desc[UR10][R32.64], P2 ;
        /*0ec0*/                   SEL R7, R12, RZ, !P1 ;
        /*0ed0*/                   ISETP.NE.U32.AND P4, PT, R30, RZ, PT ;
        /*0ee0*/                   ISETP.NE.U32.AND P2, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ef0*/                   IMAD.X R25, RZ, RZ, R25, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f00*/                   LOP3.LUT R5, R13, 0x1c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f10*/                   IADD3 R4, P3, PT, R129, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f20*/                   ISETP.GE.U32.AND P1, PT, R5, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f30*/                   IMAD.X R5, RZ, RZ, R21, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f40*/                   LOP3.LUT R15, R13, 0x2c, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f50*/                   LDGSTS.E.BYPASS.128 [R124+0x1c00], desc[UR10][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f60*/                   IADD3 R14, P3, PT, R129, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f70*/                   LOP3.LUT R7, R13, 0x24, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f80*/                   LDGSTS.E.BYPASS.128 [R122], desc[UR10][R24.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f90*/                   ISETP.GE.U32.AND P4, PT, R15, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fa0*/                   IMAD.X R15, RZ, RZ, R17, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fb0*/                   LDGSTS.E.BYPASS.128 [R122+0x400], desc[UR10][R4.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fc0*/                   IADD3 R8, P2, PT, R129, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0fd0*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fe0*/                   SEL R17, R12.reuse, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ff0*/                   IADD3 R16, P5, PT, R129, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1000*/                   SEL R20, R12, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1010*/                   IMAD.X R9, RZ, RZ, R9, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1020*/                   LOP3.LUT R7, R13, 0x34, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1030*/                   IADD3 R4, P1, PT, R129, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1040*/                   ISETP.NE.U32.AND P2, PT, R17, RZ, PT ;
        /*1050*/                   SEL R21, R12, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1060*/                   IMAD.X R17, RZ, RZ, R27, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1070*/                   ISETP.GE.U32.AND P3, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1080*/                   IMAD.X R5, RZ, RZ, R23, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1090*/                   ISETP.NE.U32.AND P5, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*10a0*/                   LOP3.LUT R7, R13, 0x3c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10b0*/                   ISETP.NE.U32.AND P1, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*10c0*/                   ISETP.GE.U32.AND P0, PT, R7, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10d0*/                   LDGSTS.E.BYPASS.128 [R122+0x800], desc[UR10][R14.64], P2 ;
        /*10e0*/                   SEL R7, R12.reuse, RZ, !P4 ;
        /*10f0*/                   SEL R20, R12.reuse, RZ, !P3 ;
        /*1100*/                   SEL R12, R12, RZ, !P0 ;
        /*1110*/                   LDGSTS.E.BYPASS.128 [R122+0xc00], desc[UR10][R8.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1120*/                   IADD3 R18, P3, PT, R129, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1130*/                   ISETP.NE.U32.AND P2, PT, R7, RZ, PT ;
        /*1140*/                   LDGSTS.E.BYPASS.128 [R122+0x1000], desc[UR10][R16.64], P1 ;
        /*1150*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
        /*1160*/                   ISETP.NE.U32.AND P0, PT, R12, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1170*/                   IMAD.X R19, RZ, RZ, R19, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1180*/                   ISETP.GE.AND P1, PT, R110, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1190*/                   IADD3 R10, P3, PT, R129, R10, RZ ;
        /*11a0*/                   IMAD.X R11, RZ, RZ, R11, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*11b0*/                   LDGSTS.E.BYPASS.128 [R122+0x1400], desc[UR10][R4.64], P2 ;
        /*11c0*/                   LDGSTS.E.BYPASS.128 [R122+0x1800], desc[UR10][R18.64], P4 ;
        /*11d0*/                   LDGSTS.E.BYPASS.128 [R122+0x1c00], desc[UR10][R10.64], P0 ;
        /*11e0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11f0*/               @P1 BRA `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1200*/                   IMAD.SHL.U32 R7, R0.reuse, 0x20, RZ ;
        /*1210*/                   LOP3.LUT R4, R0.reuse, 0x8, RZ, 0xc0, !PT ;
        /*1220*/                   LDCU UR5, c[0x0][0x3bc] ;
        /*1230*/                   SHF.R.S32.HI R11, RZ, 0x3, R0.reuse ;
        /*1240*/                   IMAD.SHL.U32 R14, R0, 0x4, RZ ;
        /*1250*/                   LOP3.LUT R5, R7, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1260*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1270*/                   SHF.R.S32.HI R10, RZ, 0x2, R0 ;
        /*1280*/                   SGXT R11, R11, 0x1 ;
        /*1290*/                   IMAD R16, R4, 0x2, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*12a0*/                   LOP3.LUT R4, R0, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*12b0*/                   LOP3.LUT R120, R0, 0xf, RZ, 0xc0, !PT ;
        /*12c0*/                   SGXT R10, R10, 0x1 ;
        /*12d0*/                   IMAD.SHL.U32 R15, R4, 0x2, RZ ;
        /*12e0*/                   LOP3.LUT R12, R11, 0x108, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*12f0*/                   IMAD.WIDE.U32 R4, R110, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1300*/                   LOP3.LUT R11, R10, 0x240, RZ, 0xc0, !PT ;
        /*1310*/                   LOP3.LUT R12, R12, 0x40, R7, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1320*/                   IMAD.WIDE.U32 R8, R120, 0x10, RZ ;
        /*1330*/                   IADD3 R121, PT, PT, R123, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1340*/                   LOP3.LUT R11, R11, 0x48, R14, 0x78, !PT ;
        /*1350*/                   IMAD.SHL.U32 R7, R0, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1360*/                   LOP3.LUT R8, R4, R8, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1370*/                   IMAD.SHL.U32 R14, R120, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1380*/                   LOP3.LUT R4, R5, R9, RZ, 0xfc, !PT ;
        /*1390*/                   IMAD R121, R121, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13a0*/                   LOP3.LUT R115, R7, 0x700, RZ, 0xc0, !PT ;
        /*13b0*/                   IMAD R123, R123, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13c0*/                   IADD3 R8, P0, PT, R8, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13d0*/                   IMAD.IADD R5, R16, 0x1, R11 ;
        /*13e0*/                   LOP3.LUT R15, R15, 0xa0, R10, 0x78, !PT ;
        /*13f0*/                   IMAD R115, R120, 0x8, R115 ;
        /*1400*/                   LOP3.LUT R119, R14, R129, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1410*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
        /*1420*/                   IADD3.X R4, PT, PT, R4, UR9, RZ, P0, !PT ;
        /*1430*/                   SHF.R.S32.HI R16, RZ, 0x1f, R121 ;
        /*1440*/                   SHF.R.S32.HI R14, RZ, 0x1f, R123 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1450*/                   LOP3.LUT R111, R12, R15, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1460*/                   IADD3 R13, P0, PT, R13, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1470*/                   LOP3.LUT R119, R119, 0x10, R0, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1480*/                   SHF.L.U64.HI R15, R121, 0x2, R16 ;
        /*1490*/                   SHF.L.U64.HI R17, R123, 0x2, R14 ;
        /*14a0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*14b0*/                   IADD3 R10, PT, PT, R3, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*14c0*/                   SHF.R.S32.HI R11, RZ, 0x1f, R131 ;
        /*14d0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R133 ;
        /*14e0*/                   LEA.HI.X R7, R110, RZ, RZ, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*14f0*/                   LOP3.LUT R114, R115.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1500*/                   LOP3.LUT R113, R115.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1510*/                   LOP3.LUT R112, R115, 0x60, RZ, 0x3c, !PT ;
        /*1520*/                   LOP3.LUT R118, R119.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1530*/                   LOP3.LUT R117, R119.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1540*/                   LOP3.LUT R116, R119, 0x60, RZ, 0x3c, !PT ;
        /*1550*/                   LOP3.LUT R14, R111.reuse, 0x8, RZ, 0x3c, !PT ;
        /*1560*/                   LOP3.LUT R16, R111.reuse, 0x240, RZ, 0x3c, !PT ;
        /*1570*/                   LOP3.LUT R18, R111, 0x248, RZ, 0x3c, !PT ;
        /*1580*/                   LOP3.LUT R19, R5.reuse, 0xa0, RZ, 0x3c, !PT ;
        /*1590*/                   LOP3.LUT R20, R5.reuse, 0x108, RZ, 0x3c, !PT ;
        /*15a0*/                   LOP3.LUT R21, R5, 0x1a8, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*15b0*/                   DEPBAR.LE SB0, 0x0 ;
        /*15c0*/                   WARPSYNC.ALL ;
        /*15d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*15e0*/                   ISETP.NE.AND P1, PT, R134, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15f0*/                   LDS.64 R22, [R115+UR4+0x2000] ;
        /*1600*/                   LDS.64 R52, [R114+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1610*/                   LDSM.16.M88.4 R28, [R119+UR4] ;
        /*1620*/                   LDSM.16.M88.4 R64, [R119+UR4+0x800] ;
        /*1630*/                   LDSM.16.M88.4 R60, [R119+UR4+0x1000] ;
        /*1640*/                   LDSM.16.M88.4 R56, [R119+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1650*/                   LDS.64 R72, [R115+UR4+0x2800] ;
        /*1660*/                   LDS.64 R74, [R114+UR4+0x2800] ;
        /*1670*/                   LDS.64 R84, [R112+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1680*/                   LDSM.16.M88.4 R96, [R118+UR4+0x1800] ;
        /*1690*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16a0*/                   LDS.64 R104, [R114+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16b0*/                   IMAD.MOV.U32 R26, RZ, RZ, R22 ;
        /*16c0*/                   IMAD.MOV.U32 R25, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16d0*/                   LDS.64 R106, [R113+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16e0*/                   IMAD.MOV.U32 R27, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16f0*/                   F2FP.F16.E4M3.UNPACK_B R48, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1700*/                   IMAD.MOV.U32 R93, RZ, RZ, R52.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1710*/                   F2FP.F16.E4M3.UNPACK_B R49, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1720*/                   IMAD.MOV.U32 R41, RZ, RZ, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1730*/                   F2FP.F16.E4M3.UNPACK_B R50, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1740*/                   IMAD.MOV.U32 R92, RZ, RZ, R22.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1750*/                   F2FP.F16.E4M3.UNPACK_B R51, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1760*/                   IMAD.MOV.U32 R40, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1770*/                   F2FP.F16.E4M3.UNPACK_B R32, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1780*/                   IMAD.MOV.U32 R52, RZ, RZ, R23.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1790*/                   F2FP.F16.E4M3.UNPACK_B R33, R65 ;
        /*17a0*/                   LDS.64 R108, [R112+UR4+0x2880] ;
        /*17b0*/                   F2FP.F16.E4M3.UNPACK_B R34, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17c0*/                   HMMA.16816.F32 R44, R48, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17d0*/                   F2FP.F16.E4M3.UNPACK_B R35, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17e0*/                   IMAD.MOV.U32 R24, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17f0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1800*/                   IMAD.MOV.U32 R25, RZ, RZ, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1810*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1820*/                   IMAD.MOV.U32 R22, RZ, RZ, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1830*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1840*/                   HMMA.16816.F32 R68, R32, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1850*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1860*/                   IMAD.MOV.U32 R23, RZ, RZ, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1870*/                   F2FP.F16.E4M3.UNPACK_B R64, R64.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1880*/                   IMAD.MOV.U32 R74, RZ, RZ, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R65, R65.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18a0*/                   LDSM.16.M88.4 R100, [R116+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R66, R66.H1 ;
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R67, R67.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18d0*/                   HMMA.16816.F32 R48, R48, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R36, R60 ;
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R37, R61 ;
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R38, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1910*/                   IMAD.MOV.U32 R126, RZ, RZ, R106 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R39, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1930*/                   HMMA.16816.F32 R44, R28, R24, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R26, R58 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R27, R59 ;
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R60, R60.H1 ;
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R61, R61.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1980*/                   HMMA.16816.F32 R68, R64, R24, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R24, R56 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R25, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19b0*/                   IMAD.MOV.U32 R127, RZ, RZ, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R62, R62.H1 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R63, R63.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19e0*/                   HMMA.16816.F32 R92, R36, R92, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19f0*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
        /*1a10*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a30*/                   HMMA.16816.F32 R40, R24, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a40*/                   F2FP.F16.E4M3.UNPACK_B R72, R96 ;
        /*1a50*/                   F2FP.F16.E4M3.UNPACK_B R73, R97.reuse ;
        /*1a60*/                   F2FP.F16.E4M3.UNPACK_B R96, R96.H1 ;
        /*1a70*/                   F2FP.F16.E4M3.UNPACK_B R97, R97.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a80*/                   HMMA.16816.F32 R32, R32, R22, RZ ;
        /*1a90*/                   HMMA.16816.F32 R92, R60, R52.reuse, R92 ;
        /*1aa0*/                   HMMA.16816.F32 R40, R56, R52, R40 ;
        /*1ab0*/                   LDSM.16.M88.4 R52, [R118+UR4] ;
        /*1ac0*/                   HMMA.16816.F32 R36, R36, R22.reuse, RZ ;
        /*1ad0*/                   HMMA.16816.F32 R24, R24, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ae0*/                   LDS.64 R22, [R113+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1af0*/                   HMMA.16816.F32 R28, R28, R74.reuse, R48 ;
        /*1b00*/                   LDSM.16.M88.4 R48, [R118+UR4+0x800] ;
        /*1b10*/                   HMMA.16816.F32 R64, R64, R74.reuse, R32 ;
        /*1b20*/                   LDSM.16.M88.4 R32, [R118+UR4+0x1000] ;
        /*1b30*/                   HMMA.16816.F32 R56, R56, R74, R24 ;
        /*1b40*/                   IMAD.MOV.U32 R25, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b50*/                   F2FP.F16.E4M3.UNPACK_B R80, R52 ;
        /*1b60*/                   F2FP.F16.E4M3.UNPACK_B R81, R53 ;
        /*1b70*/                   F2FP.F16.E4M3.UNPACK_B R82, R54 ;
        /*1b80*/                   F2FP.F16.E4M3.UNPACK_B R83, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b90*/                   HMMA.16816.F32 R60, R60, R74, R36 ;
        /*1ba0*/                   IMAD.MOV.U32 R37, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R74, R98 ;
        /*1bc0*/                   LDS.64 R38, [R112+UR4+0x2800] ;
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R75, R99 ;
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bf0*/                   IMAD.MOV.U32 R24, RZ, RZ, R22.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c10*/                   IMAD.MOV.U32 R36, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c30*/                   IMAD.MOV.U32 R84, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c50*/                   HMMA.16816.F32 R44, R80, R24, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R76, R48 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R77, R49 ;
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R78, R50 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R79, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ca0*/                   HMMA.16816.F32 R40, R72, R36, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R26, R34 ;
        /*1cc0*/                   F2FP.F16.E4M3.UNPACK_B R27, R35 ;
        /*1cd0*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
        /*1ce0*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cf0*/                   HMMA.16816.F32 R68, R76, R24, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d00*/                   F2FP.F16.E4M3.UNPACK_B R24, R32.reuse ;
        /*1d10*/                   F2FP.F16.E4M3.UNPACK_B R25, R33.reuse ;
        /*1d20*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d40*/                   HMMA.16816.F32 R44, R52, R84, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R48, R48.H1 ;
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R49, R49.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d70*/                   IMAD.MOV.U32 R23, RZ, RZ, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d80*/                   F2FP.F16.E4M3.UNPACK_B R50, R50.H1 ;
        /*1d90*/                   F2FP.F16.E4M3.UNPACK_B R51, R51.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1da0*/                   HMMA.16816.F32 R92, R24, R36, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1db0*/                   LDS.64 R36, [R113+UR4+0x2800] ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R98, R98.H1 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R99, R99.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1de0*/                   HMMA.16816.F32 R68, R48, R84.reuse, R68 ;
        /*1df0*/                   HMMA.16816.F32 R40, R96, R84.reuse, R40 ;
        /*1e00*/                   HMMA.16816.F32 R92, R32, R84, R92 ;
        /*1e10*/                   LDSM.16.M88.4 R84, [R117+UR4+0x1000] ;
        /*1e20*/                   IMAD.MOV.U32 R22, RZ, RZ, R36 ;
        /*1e30*/                   HMMA.16816.F32 R28, R80, R22.reuse, R28 ;
        /*1e40*/                   HMMA.16816.F32 R64, R76, R22, R64 ;
        /*1e50*/                   IMAD.MOV.U32 R77, RZ, RZ, R38 ;
        /*1e60*/                   IMAD.MOV.U32 R38, RZ, RZ, R37 ;
        /*1e70*/                   IMAD.MOV.U32 R76, RZ, RZ, R36 ;
        /*1e80*/                   IMAD.MOV.U32 R37, RZ, RZ, R104 ;
        /*1e90*/                   HMMA.16816.F32 R60, R24, R22, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ea0*/                   LDS.64 R22, [R115+UR4+0x2080] ;
        /*1eb0*/                   F2FP.F16.E4M3.UNPACK_B R88, R84 ;
        /*1ec0*/                   F2FP.F16.E4M3.UNPACK_B R89, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ed0*/                   LDSM.16.M88.4 R24, [R117+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ee0*/                   F2FP.F16.E4M3.UNPACK_B R90, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ef0*/                   HMMA.16816.F32 R52, R52, R38, R28 ;
        /*1f00*/                   LDSM.16.M88.4 R28, [R117+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f10*/                   F2FP.F16.E4M3.UNPACK_B R91, R87 ;
        /*1f20*/                   F2FP.F16.E4M3.UNPACK_B R84, R84.H1 ;
        /*1f30*/                   F2FP.F16.E4M3.UNPACK_B R85, R85.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f40*/                   HMMA.16816.F32 R56, R72, R76, R56 ;
        /*1f50*/                   LDSM.16.M88.4 R76, [R117+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f60*/                   F2FP.F16.E4M3.UNPACK_B R86, R86.H1 ;
        /*1f70*/                   F2FP.F16.E4M3.UNPACK_B R87, R87.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f80*/                   HMMA.16816.F32 R32, R32, R38.reuse, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f90*/                   LDS.64 R60, [R115+UR4+0x2880] ;
        /*1fa0*/                   LDS.64 R62, [R114+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1fb0*/                   HMMA.16816.F32 R48, R48, R38.reuse, R64 ;
        /*1fc0*/                   HMMA.16816.F32 R96, R96, R38, R56 ;
        /*1fd0*/                   IMAD.MOV.U32 R36, RZ, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fe0*/                   F2FP.F16.E4M3.UNPACK_B R64, R24 ;
        /*1ff0*/                   F2FP.F16.E4M3.UNPACK_B R65, R25 ;
        /*2000*/                   F2FP.F16.E4M3.UNPACK_B R66, R26 ;
        /*2010*/                   F2FP.F16.E4M3.UNPACK_B R67, R27 ;
        /*2020*/                   F2FP.F16.E4M3.UNPACK_B R56, R28 ;
        /*2030*/                   F2FP.F16.E4M3.UNPACK_B R57, R29 ;
        /*2040*/                   F2FP.F16.E4M3.UNPACK_B R58, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2050*/                   HMMA.16816.F32 R44, R64, R36, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2060*/                   F2FP.F16.E4M3.UNPACK_B R59, R31 ;
        /*2070*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*2080*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*2090*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20a0*/                   HMMA.16816.F32 R36, R56, R36, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20b0*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20c0*/                   IMAD.MOV.U32 R68, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20d0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20e0*/                   IMAD.MOV.U32 R69, RZ, RZ, R105 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20f0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*2100*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
        /*2110*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
        /*2120*/                   F2FP.F16.E4M3.UNPACK_B R80, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2130*/                   HMMA.16816.F32 R44, R24, R68, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2140*/                   F2FP.F16.E4M3.UNPACK_B R81, R77 ;
        /*2150*/                   F2FP.F16.E4M3.UNPACK_B R82, R78 ;
        /*2160*/                   F2FP.F16.E4M3.UNPACK_B R83, R79 ;
        /*2170*/                   F2FP.F16.E4M3.UNPACK_B R76, R76.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2180*/                   HMMA.16816.F32 R36, R28, R68, R36 ;
        /*2190*/                   IMAD.MOV.U32 R68, RZ, RZ, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21a0*/                   F2FP.F16.E4M3.UNPACK_B R77, R77.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21b0*/                   IMAD.MOV.U32 R69, RZ, RZ, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21c0*/                   F2FP.F16.E4M3.UNPACK_B R78, R78.H1 ;
        /*21d0*/                   F2FP.F16.E4M3.UNPACK_B R79, R79.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21e0*/                   HMMA.16816.F32 R52, R64, R68, R52 ;
        /*21f0*/                   IMAD.MOV.U32 R64, RZ, RZ, R60 ;
        /*2200*/                   IMAD.MOV.U32 R65, RZ, RZ, R62 ;
        /*2210*/                   HMMA.16816.F32 R48, R56, R64, R48 ;
        /*2220*/                   IMAD.MOV.U32 R56, RZ, RZ, R60 ;
        /*2230*/                   IMAD.MOV.U32 R57, RZ, RZ, R62 ;
        /*2240*/                   HMMA.16816.F32 R32, R88, R56, R32 ;
        /*2250*/                   IMAD.MOV.U32 R56, RZ, RZ, R61 ;
        /*2260*/                   IMAD.MOV.U32 R57, RZ, RZ, R63 ;
        /*2270*/                   HMMA.16816.F32 R24, R24, R56, R52 ;
        /*2280*/                   IMAD.MOV.U32 R52, RZ, RZ, R60 ;
        /*2290*/                   LDSM.16.M88.4 R56, [R116+UR4] ;
        /*22a0*/                   IMAD.MOV.U32 R53, RZ, RZ, R62 ;
        /*22b0*/                   IMAD.MOV.U32 R62, RZ, RZ, R61 ;
        /*22c0*/                   IMAD.MOV.U32 R60, RZ, RZ, R107 ;
        /*22d0*/                   IMAD.MOV.U32 R61, RZ, RZ, R109 ;
        /*22e0*/                   HMMA.16816.F32 R96, R80, R52, R96 ;
        /*22f0*/                   LDSM.16.M88.4 R52, [R116+UR4+0x800] ;
        /*2300*/                   HMMA.16816.F32 R28, R28, R62, R48 ;
        /*2310*/                   IMAD.MOV.U32 R48, RZ, RZ, R106 ;
        /*2320*/                   IMAD.MOV.U32 R49, RZ, RZ, R108 ;
        /*2330*/                   HMMA.16816.F32 R32, R84, R62.reuse, R32 ;
        /*2340*/                   HMMA.16816.F32 R96, R76, R62, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2350*/                   F2FP.F16.E4M3.UNPACK_B R62, R102 ;
        /*2360*/                   F2FP.F16.E4M3.UNPACK_B R63, R103 ;
        /*2370*/                   F2FP.F16.E4M3.UNPACK_B R102, R102.H1 ;
        /*2380*/                   F2FP.F16.E4M3.UNPACK_B R103, R103.H1 ;
        /*2390*/                   F2FP.F16.E4M3.UNPACK_B R72, R56 ;
        /*23a0*/                   F2FP.F16.E4M3.UNPACK_B R73, R57 ;
        /*23b0*/                   F2FP.F16.E4M3.UNPACK_B R74, R58 ;
        /*23c0*/                   F2FP.F16.E4M3.UNPACK_B R75, R59 ;
        /*23d0*/                   F2FP.F16.E4M3.UNPACK_B R68, R52 ;
        /*23e0*/                   F2FP.F16.E4M3.UNPACK_B R69, R53 ;
        /*23f0*/                   F2FP.F16.E4M3.UNPACK_B R70, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2400*/                   HMMA.16816.F32 R24, R72, R48, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2410*/                   F2FP.F16.E4M3.UNPACK_B R71, R55 ;
        /*2420*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*2430*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
        /*2440*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2450*/                   HMMA.16816.F32 R28, R68, R48, R28 ;
        /*2460*/                   LDSM.16.M88.4 R48, [R116+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2470*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
        /*2480*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
        /*2490*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
        /*24a0*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
        /*24b0*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*24c0*/                   HMMA.16816.F32 R24, R56, R60.reuse, R24 ;
        /*24d0*/                   HMMA.16816.F32 R28, R52, R60, R28 ;
        /*24e0*/                   IMAD.MOV.U32 R60, RZ, RZ, R106 ;
        /*24f0*/                   IMAD.MOV.U32 R61, RZ, RZ, R108 ;
        /*2500*/                   IMAD.MOV.U32 R108, RZ, RZ, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2510*/                   FMNMX R24, RZ, R24, !PT ;
        /*2520*/                   FMNMX R25, RZ, R25, !PT ;
        /*2530*/                   FMNMX R26, RZ, R26, !PT ;
        /*2540*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2550*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2560*/                   FMNMX R30, RZ, R30, !PT ;
        /*2570*/                   F2FP.F16.E4M3.UNPACK_B R64, R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2580*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2590*/                   F2FP.F16.E4M3.UNPACK_B R65, R49 ;
        /*25a0*/                   F2FP.F16.E4M3.UNPACK_B R66, R50 ;
        /*25b0*/                   F2FP.F16.E4M3.UNPACK_B R67, R51 ;
        /*25c0*/                   F2FP.F16.E4M3.UNPACK_B R48, R48.H1 ;
        /*25d0*/                   F2FP.F16.E4M3.UNPACK_B R49, R49.H1 ;
        /*25e0*/                   F2FP.F16.E4M3.UNPACK_B R50, R50.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25f0*/                   HMMA.16816.F32 R32, R64, R60, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2600*/                   F2FP.F16.E4M3.UNPACK_B R51, R51.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2610*/                   IMAD.MOV.U32 R60, RZ, RZ, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2620*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2630*/                   IMAD.MOV.U32 R61, RZ, RZ, R109 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2640*/                   FMNMX R28, RZ, R28, !PT ;
        /*2650*/                   FMNMX R29, RZ, R29, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2660*/                   FADD R30, R30, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2670*/                   IADD3 R25, P0, PT, R13, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2680*/                   FADD R29, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2690*/                   ISETP.GE.U32.AND P5, PT, R25.reuse, 0x40040, PT ;
        /*26a0*/                   ISETP.LT.U32.AND P4, PT, R25, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*26b0*/                   IADD3.X R25, PT, PT, R7, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*26c0*/                   HMMA.16816.F32 R32, R48, R60, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26d0*/                   F2FP.F16.E4M3.UNPACK_B R60, R100.reuse ;
        /*26e0*/                   F2FP.F16.E4M3.UNPACK_B R61, R101.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*26f0*/                   ISETP.GE.U32.AND.EX P5, PT, R25.reuse, RZ, PT, P5 ;
        /*2700*/                   ISETP.LT.U32.AND.EX P4, PT, R25, RZ, !P1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2710*/                   F2FP.F16.E4M3.UNPACK_B R100, R100.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2720*/                   HMMA.16816.F32 R96, R60, R126, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2730*/                   F2FP.F16.E4M3.UNPACK_B R101, R101.H1 ;
        /*2740*/                   FMNMX R34, RZ, R34, !PT ;
        /*2750*/                   FMNMX R35, RZ, R35, !PT ;
        /*2760*/                   FMNMX R32, RZ, R32, !PT ;
        /*2770*/                   FMNMX R33, RZ, R33, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2780*/                   FADD R31, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2790*/                   LEA R34, P2, R120, R13, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*27a0*/                   HMMA.16816.F32 R96, R100, R108, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*27b0*/                   IADD3 R28, P3, PT, R34, -0x40, RZ ;
        /*27c0*/                   IMAD.X R35, RZ, RZ, R7, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27d0*/                   FADD R32, R32, R33 ;
        /*27e0*/                   ISETP.LT.U32.AND P1, PT, R28.reuse, R133, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*27f0*/                   IADD3.X R25, PT, PT, R35, -0x1, RZ, P3, !PT ;
        /*2800*/                   ISETP.LT.U32.AND P0, PT, R28, R131, PT ;
        /*2810*/                   ISETP.LT.AND.EX P1, PT, R25, R12, !P5, P1 ;
        /*2820*/                   ISETP.LT.AND.EX P0, PT, R25, R11, P4, P0 ;
        /*2830*/                   P2R R107, PR, RZ, 0x2 ;
        /*2840*/                   IADD3 R108, P1, PT, R34.reuse, -0x3f, RZ ;
        /*2850*/                   P2R R28, PR, RZ, 0x1 ;
        /*2860*/                   IADD3.X R33, PT, PT, R35, -0x1, RZ, P1, !PT ;
        /*2870*/                   IADD3 R106, P1, PT, R34, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2880*/                   IADD3 R34, P2, PT, R34, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2890*/                   IADD3.X R27, PT, PT, R35.reuse, -0x1, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*28a0*/                   IADD3.X R25, PT, PT, R35, -0x1, RZ, P2, !PT ;
        /*28b0*/                   ISETP.LT.U32.AND P2, PT, R108, R133.reuse, PT ;
        /*28c0*/                   ISETP.LT.U32.AND P3, PT, R106, R133, PT ;
        /*28d0*/                   ISETP.LT.AND.EX P2, PT, R33, R12, !P5, P2 ;
        /*28e0*/                   ISETP.LT.U32.AND P6, PT, R34, R133, PT ;
        /*28f0*/                   ISETP.NE.AND P0, PT, R107, RZ, PT ;
        /*2900*/                   P2R R107, PR, RZ, 0x4 ;
        /*2910*/                   ISETP.LT.AND.EX P3, PT, R27, R12.reuse, !P5, P3 ;
        /*2920*/                   ISETP.LT.AND.EX P6, PT, R25, R12, !P5, P6 ;
        /*2930*/                   ISETP.LT.U32.AND P1, PT, R108, R131, PT ;
        /*2940*/                   ISETP.LT.U32.AND P2, PT, R106, R131.reuse, PT ;
        /*2950*/                   ISETP.LT.U32.AND P5, PT, R34, R131, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2960*/                   FMNMX R96, RZ, R96, !PT ;
        /*2970*/                   FMNMX R97, RZ, R97, !PT ;
        /*2980*/                   ISETP.LT.AND.EX P1, PT, R33, R11.reuse, P4, P1 ;
        /*2990*/                   ISETP.LT.AND.EX P2, PT, R27, R11.reuse, P4, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29a0*/                   FADD R97, R96, R97 ;
        /*29b0*/                   ISETP.LT.AND.EX P5, PT, R25, R11, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29c0*/                   IMAD.MOV.U32 R25, RZ, RZ, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 70
        /*29d0*/                   LOP3.LUT P4, RZ, R0, 0x2, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*29e0*/                   FMNMX R98, RZ, R98, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29f0*/                   FSEL R96, R24, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a00*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a10*/                   FSEL R35, R26, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a20*/                   LDS.64 R26, [R112+UR4+0x2080] ;
        /*2a30*/                   FMNMX R99, RZ, R99, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a40*/                   FSEL R32, R32, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a50*/                   HMMA.16816.F32 R92, R88, R24, R92 ;
        /*2a60*/                   IMAD.MOV.U32 R24, RZ, RZ, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a70*/                   FADD R98, R98, R99 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a80*/                   IMAD.MOV.U32 R25, RZ, RZ, R105 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a90*/                   FSEL R33, R30, RZ, !P4 ;
        /*2aa0*/                   FSEL R31, R31, RZ, !P4 ;
        /*2ab0*/                   FSEL R34, R29, RZ, !P4 ;
        /*2ac0*/                   FSEL R30, R97, RZ, !P4 ;
        /*2ad0*/                   FSEL R29, R98, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2ae0*/                   LEA R88, P4, R123, R8, 0x2 ;
        /*2af0*/                   IMAD.X R89, R4, 0x1, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2b00*/                   HMMA.16816.F32 R92, R84, R24, R92 ;
        /*2b10*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
        /*2b20*/                   ISETP.NE.AND P4, PT, R107, RZ, PT ;
        /*2b30*/                   IMAD.MOV.U32 R25, RZ, RZ, R104 ;
        /*2b40*/                   IMAD.MOV.U32 R104, RZ, RZ, R23 ;
        /*2b50*/                   HMMA.16816.F32 R40, R80, R24, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b60*/                   LDS.64 R24, [R113+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2b70*/                   IMAD.MOV.U32 R23, RZ, RZ, R26 ;
        /*2b80*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*2b90*/                   HMMA.16816.F32 R40, R76, R104, R40 ;
        /*2ba0*/                   IMAD.MOV.U32 R22, RZ, RZ, R24 ;
        /*2bb0*/                   IMAD.MOV.U32 R26, RZ, RZ, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2bc0*/                   SHFL.BFLY PT, R24, R33, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2bd0*/                   HMMA.16816.F32 R44, R72, R22.reuse, R44 ;
        /*2be0*/                   HMMA.16816.F32 R92, R64, R22.reuse, R92 ;
        /*2bf0*/                   HMMA.16816.F32 R36, R68, R22, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c00*/                   FADD R33, R33, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c10*/                   HMMA.16816.F32 R40, R60, R22, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c20*/                   SHFL.BFLY PT, R22, R35, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c30*/                   HMMA.16816.F32 R44, R56, R26.reuse, R44 ;
        /*2c40*/                   HMMA.16816.F32 R92, R48, R26.reuse, R92 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c50*/                   SHFL.BFLY PT, R51, R30, 0x1, 0x1f ;
        /*2c60*/                   SHFL.BFLY PT, R48, R29, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2c70*/                   HMMA.16816.F32 R36, R52, R26, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2c80*/                   FMNMX R44, RZ, R44, !PT ;
        /*2c90*/                   FMNMX R45, RZ, R45, !PT ;
        /*2ca0*/                   FMNMX R46, RZ, R46, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2cb0*/                   HMMA.16816.F32 R40, R100, R26, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2cc0*/                   FMNMX R47, RZ, R47, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cd0*/                   FADD R44, R44, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ce0*/                   FMNMX R92, RZ, R92, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2cf0*/                   SHFL.BFLY PT, R45, R96, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d00*/                   FMNMX R93, RZ, R93, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d10*/                   FADD R46, R46, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d20*/                   FMNMX R94, RZ, R94, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d30*/                   SHFL.BFLY PT, R23, R44, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d40*/                   FMNMX R95, RZ, R95, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d50*/                   FADD R92, R92, R93 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d60*/                   FMNMX R38, RZ, R38, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2d70*/                   SHFL.BFLY PT, R93, R32, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2d80*/                   FMNMX R39, RZ, R39, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d90*/                   FADD R94, R94, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2da0*/                   FMNMX R36, RZ, R36, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2db0*/                   SHFL.BFLY PT, R47, R92, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2dc0*/                   FMNMX R37, RZ, R37, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2dd0*/                   FADD R38, R38, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2de0*/                   FMNMX R40, RZ, R40, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2df0*/                   SHFL.BFLY PT, R25, R46, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2e00*/                   FMNMX R41, RZ, R41, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e10*/                   FADD R36, R36, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2e20*/                   FMNMX R42, RZ, R42, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e30*/                   SHFL.BFLY PT, R37, R38, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2e40*/                   FMNMX R43, RZ, R43, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e50*/                   FADD R40, R40, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e60*/                   SHFL.BFLY PT, R41, R94, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2e70*/                   FADD R45, R96, R45 ;
        /*2e80*/                   FADD R42, R42, R43 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e90*/                   SHFL.BFLY PT, R26, R31, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ea0*/                   FADD R44, R44, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2eb0*/                   SHFL.BFLY PT, R27, R36, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ec0*/                   FADD R93, R32, R93 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ed0*/                   SHFL.BFLY PT, R43, R40, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ee0*/                   FADD R92, R92, R47 ;
        /*2ef0*/                   FADD R47, R35, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2f00*/                   SHFL.BFLY PT, R39, R34, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f10*/                   FADD R46, R46, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2f20*/                   SHFL.BFLY PT, R49, R42, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f30*/                   FADD R32, R38, R37 ;
        /*2f40*/                   FADD R94, R94, R41 ;
        /*2f50*/                   FADD R41, R30, R51 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f60*/                   STS.64 [R111+UR4+0x3000], R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f70*/                   FADD R95, R31, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f80*/                   STS.64 [R111+UR4+0x3010], R92 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2f90*/                   FADD R36, R36, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fa0*/                   STS.64 [R14+UR4+0x3000], R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fb0*/                   FADD R40, R40, R43 ;
        /*2fc0*/                   FADD R43, R29, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fd0*/                   STS.64 [R14+UR4+0x3010], R94 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fe0*/                   FADD R37, R34, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2ff0*/                   LOP3.LUT R39, R13, 0x20, R132, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3000*/                   STS.64 [R16+UR4+0x3010], R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3010*/                   FADD R42, R42, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3020*/                   STS.64 [R16+UR4+0x3000], R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*3030*/                   IMAD.HI.U32 R22, R39, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3040*/                   STS.64 [R18+UR4+0x3000], R32 ;
        /*3050*/                   STS.64 [R18+UR4+0x3010], R42 ;
        /*3060*/                   NOP ;
        /*3070*/                   LDS.64 R24, [R5+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3080*/                   LOP3.LUT R41, R13, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3090*/                   IMAD.MOV.U32 R33, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*30a0*/                   LDS.64 R26, [R19+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*30b0*/                   IMAD.MOV.U32 R37, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*30c0*/                   IMAD.HI.U32 R23, R41, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*30d0*/                   LDS.64 R30, [R20+UR4+0x3000] ;
        /*30e0*/                   LDS.64 R34, [R21+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*30f0*/                   SHF.R.U32.HI R32, RZ, 0x8, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3100*/                   IMNMX.U32 R23, R32, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3110*/               @P0 STG.E desc[UR10][R88.64], R24 ;
        /*3120*/                   ISETP.NE.AND P0, PT, R28, RZ, PT ;
        /*3130*/               @P4 STG.E desc[UR10][R88.64+0x4], R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*3140*/                   LEA R28, P4, R121, R8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3150*/               @P3 STG.E desc[UR10][R88.64+0x8], R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3160*/                   ISETP.GE.U32.AND P3, PT, R110, R10, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*3170*/                   IMAD.X R29, R4, 0x1, R15, P4 ;
        /*3180*/                   ISETP.LT.U32.AND P4, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3190*/               @P6 STG.E desc[UR10][R88.64+0xc], R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*31a0*/                   ISETP.GE.U32.AND.EX P3, PT, R9, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*31b0*/               @P0 STG.E desc[UR10][R28.64], R25 ;
        /*31c0*/                   ISETP.LT.U32.AND P0, PT, R39, R2, PT ;
        /*31d0*/                   ISETP.LT.U32.AND.EX P4, PT, R7.reuse, RZ, !P3, P4 ;
        /*31e0*/               @P1 STG.E desc[UR10][R28.64+0x4], R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*31f0*/                   SHF.R.U32.HI R30, RZ, 0x8, R22 ;
        /*3200*/                   ISETP.LT.U32.AND.EX P0, PT, R7, RZ, !P3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3210*/               @P2 STG.E desc[UR10][R28.64+0x8], R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3220*/                   IMNMX.U32 R26, R30, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*3230*/                   LEA R22, P1, R23, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*3240*/               @P5 STG.E desc[UR10][R28.64+0xc], R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*3250*/                   LEA R24, P2, R26, UR6, 0x2 ;
        /*3260*/                   LEA.HI.X R23, R23, UR7, RZ, 0x2, P1 ;
        /*3270*/                   LEA.HI.X R25, R26, UR7, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3280*/                   LDC.64 R26, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3290*/               @P4 LDG.E R33, desc[UR10][R22.64] ;
        /*32a0*/               @P0 LDG.E R37, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*32b0*/                   IMAD R31, R30, -0x110, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*32c0*/                   LOP3.LUT R45, R13.reuse, 0x8, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*32d0*/                   IMAD R32, R32, -0x110, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*32e0*/                   LOP3.LUT R57, R13, 0x28, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*32f0*/                   IMAD R31, R31, UR13, RZ ;
        /*3300*/                   IMAD R29, R32, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3310*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3320*/                   SHF.R.S32.HI R34, RZ, 0x1f, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3330*/                   IMAD.WIDE.U32 R22, R33, UR12, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3340*/                   SHF.R.S32.HI R30, RZ, 0x1f, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3350*/                   IMAD R34, R34, UR12, RZ ;
        /*3360*/                   IADD3 R40, P0, PT, R29, R22, RZ ;
        /*3370*/                   IMAD.WIDE.U32 R24, R37, UR12, R26 ;
        /*3380*/                   SHF.R.S32.HI R27, RZ, 0x1f, R29 ;
        /*3390*/                   IMAD R30, R30, UR12, RZ ;
        /*33a0*/                   IADD3 R42, P1, PT, R31, R24, RZ ;
        /*33b0*/                   IMAD R34, R33, R6.reuse, R34 ;
        /*33c0*/                   SHF.R.S32.HI R33, RZ, 0x1f, R31 ;
        /*33d0*/                   IMAD R30, R37, R6, R30 ;
        /*33e0*/                   IADD3.X R41, PT, PT, R27, R23, R34, P0, !PT ;
        /*33f0*/                   IADD3.X R43, PT, PT, R33, R25, R30, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3400*/                   IADD3 R59, P1, PT, R130, R13, RZ ;
        /*3410*/                   LOP3.LUT R23, R13, 0x10, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3420*/                   STS.128 [R128+UR4+0x3000], R40 ;
        /*3430*/                   NOP ;
        /*3440*/                   LDS.128 R24, [R125+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3450*/                   IMAD.X R56, RZ, RZ, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3460*/                   ISETP.GE.U32.AND P0, PT, R59, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3470*/                   LDS.128 R28, [R125+UR4+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3480*/                   ISETP.GE.U32.AND P1, PT, R45, R2.reuse, PT ;
        /*3490*/                   ISETP.GE.U32.AND.EX P0, PT, R56, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34a0*/                   LDS.128 R32, [R125+UR4+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*34b0*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34c0*/                   SEL R22, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34d0*/                   LDS.128 R36, [R125+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*34e0*/                   ISETP.GE.U32.AND P0, PT, R23, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34f0*/                   SEL R23, R22, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3500*/                   LDS.128 R44, [R125+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3510*/                   LOP3.LUT R41, R13, 0x18, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3520*/                   ISETP.NE.U32.AND P5, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3530*/                   LDS.128 R48, [R125+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3540*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
        /*3550*/                   ISETP.GE.U32.AND P1, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3560*/                   LDS.128 R52, [R125+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3570*/                   LOP3.LUT R41, R13, 0x20, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3580*/                   IADD3 R22, P4, PT, R129, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3590*/                   SEL R24, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35a0*/                   IMAD.X R23, RZ, RZ, R25, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35b0*/                   SEL R25, R24, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35c0*/                   IADD3 R24, P4, PT, R129, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35d0*/                   SEL R28, RZ, 0x10, P0 ;
        /*35e0*/                   ISETP.NE.U32.AND P2, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35f0*/                   IMAD.X R25, RZ, RZ, R29, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3600*/                   SEL R29, R28, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3610*/                   IADD3 R28, P4, PT, R129, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3620*/                   ISETP.GE.U32.AND P0, PT, R41, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3630*/                   LDS.128 R40, [R125+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3640*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3650*/              @!PT LDS RZ, [RZ] ;
        /*3660*/              @!PT LDS RZ, [RZ] ;
        /*3670*/              @!PT LDS RZ, [RZ] ;
        /*3680*/                   LDGSTS.E.BYPASS.128 [R124], desc[UR10][R22.64], P5 ;
        /*3690*/                   ISETP.NE.U32.AND P5, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36a0*/                   IMAD.X R29, RZ, RZ, R33, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36b0*/                   ISETP.GE.U32.AND.EX P4, PT, R7, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36c0*/                   LDGSTS.E.BYPASS.128 [R124+0x400], desc[UR10][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*36d0*/                   LOP3.LUT R33, R13, 0x30, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36e0*/                   IADD3 R32, P1, PT, R129, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36f0*/                   SEL R36, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3700*/                   ISETP.GE.U32.AND P4, PT, R33, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3710*/                   IMAD.X R33, RZ, RZ, R37, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3720*/                   IADD3 R37, P1, PT, R59, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3730*/                   LDGSTS.E.BYPASS.128 [R124+0x800], desc[UR10][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3740*/                   LOP3.LUT R23, R13, 0x38, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3750*/                   SEL R36, R36, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3760*/                   IMAD.X R25, RZ, RZ, R56, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3770*/                   IADD3 R22, P1, PT, R129, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3780*/                   ISETP.GE.U32.AND P2, PT, R57, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3790*/                   SEL R24, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37a0*/                   ISETP.GE.U32.AND P0, PT, R23, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*37b0*/                   IMAD.X R23, RZ, RZ, R27, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37c0*/                   ISETP.NE.U32.AND P5, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37d0*/                   ISETP.GE.U32.AND P1, PT, R37, R2, PT ;
        /*37e0*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
        /*37f0*/                   ISETP.GE.U32.AND.EX P4, PT, R7, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3800*/                   SEL R24, R24, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3810*/                   ISETP.GE.U32.AND.EX P1, PT, R25, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3820*/                   SEL R25, RZ, 0x10, P2 ;
        /*3830*/                   LDGSTS.E.BYPASS.128 [R124+0xc00], desc[UR10][R32.64], P5 ;
        /*3840*/                   SEL R26, RZ, 0x10, P4 ;
        /*3850*/                   ISETP.NE.U32.AND P2, PT, R24, RZ, PT ;
        /*3860*/                   SEL R25, R25, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3870*/                   IADD3 R24, P4, PT, R129, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3880*/                   SEL R26, R26, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3890*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38a0*/                   ISETP.NE.U32.AND P5, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38b0*/                   IMAD.X R25, RZ, RZ, R31, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38c0*/                   ISETP.NE.U32.AND P4, PT, R26, RZ, PT ;
        /*38d0*/                   LDGSTS.E.BYPASS.128 [R124+0x1000], desc[UR10][R22.64], P2 ;
        /*38e0*/                   SEL R26, RZ, 0x10, P0 ;
        /*38f0*/                   SEL R28, RZ, 0x10, P1 ;
        /*3900*/                   SEL R27, R26, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3910*/                   IADD3 R26, P0, PT, R129, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3920*/                   SEL R29, R28, RZ, !P3 ;
        /*3930*/                   LDGSTS.E.BYPASS.128 [R124+0x1400], desc[UR10][R24.64], P5 ;
        /*3940*/                   ISETP.NE.U32.AND P1, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3950*/                   IMAD.X R27, RZ, RZ, R35, P0 ;
        /*3960*/                   IADD3 R28, P2, PT, R129, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3970*/                   LOP3.LUT R31, R13, 0xc, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3980*/                   ISETP.NE.U32.AND P0, PT, R29, RZ, PT ;
        /*3990*/                   LDGSTS.E.BYPASS.128 [R124+0x1800], desc[UR10][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*39a0*/                   LOP3.LUT R23, R13, 0x14, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*39b0*/                   IMAD.X R29, RZ, RZ, R39, P2 ;
        /*39c0*/                   IADD3 R22, P4, PT, R129, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39d0*/                   ISETP.GE.U32.AND P5, PT, R31, R2.reuse, PT ;
        /*39e0*/                   ISETP.GE.U32.AND P2, PT, R23, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*39f0*/                   IMAD.X R23, RZ, RZ, R41, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3a00*/                   ISETP.GE.U32.AND.EX P5, PT, R7, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3a10*/                   LDGSTS.E.BYPASS.128 [R124+0x1c00], desc[UR10][R28.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a20*/                   LOP3.LUT R25, R13, 0x24, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a30*/                   IADD3 R24, P1, PT, R129, R44, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3a40*/                   LDGSTS.E.BYPASS.128 [R122], desc[UR10][R22.64], P0 ;
        /*3a50*/                   SEL R32, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a60*/                   LOP3.LUT R27, R13, 0x2c, R130.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a70*/                   IADD3 R26, P5, PT, R129, R48, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3a80*/                   LOP3.LUT R31, R13, 0x1c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3a90*/                   ISETP.GE.U32.AND P0, PT, R25, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3aa0*/                   IMAD.X R25, RZ, RZ, R45, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3ab0*/                   ISETP.GE.U32.AND P1, PT, R27, R2.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ac0*/                   IMAD.X R27, RZ, RZ, R49, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3ad0*/                   ISETP.GE.U32.AND P4, PT, R31, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ae0*/                   IADD3 R22, P5, PT, R129, R52, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3af0*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3b00*/                   LOP3.LUT R29, R13, 0x34, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b10*/                   IMAD.X R23, RZ, RZ, R53, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3b20*/                   ISETP.GE.U32.AND.EX P4, PT, R7.reuse, RZ, PT, P4 ;
        /*3b30*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b40*/                   SEL R33, R32, RZ, !P3 ;
        /*3b50*/                   SEL R34, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b60*/                   IADD3 R28, P5, PT, R129, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3b70*/                   ISETP.GE.U32.AND P2, PT, R29, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b80*/                   SEL R35, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3b90*/                   IMAD.X R29, RZ, RZ, R43, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3ba0*/                   LOP3.LUT R31, R13, 0x3c, R130, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3bb0*/                   IADD3 R30, P4, PT, R129, R46, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3bc0*/                   SEL R36, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3bd0*/                   ISETP.GE.U32.AND.EX P1, PT, R7, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3be0*/                   ISETP.NE.U32.AND P0, PT, R33, RZ, PT ;
        /*3bf0*/                   SEL R34, R34, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3c00*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
        /*3c10*/                   ISETP.GE.U32.AND P5, PT, R31, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c20*/                   IMAD.X R31, RZ, RZ, R47, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c30*/                   SEL R37, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c40*/                   IADD3 R32, P4, PT, R129, R50, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c50*/                   ISETP.NE.U32.AND P1, PT, R34, RZ, PT ;
        /*3c60*/                   LDGSTS.E.BYPASS.128 [R122+0x400], desc[UR10][R24.64], P0 ;
        /*3c70*/                   SEL R34, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3c80*/                   IMAD.X R33, RZ, RZ, R51, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3c90*/                   SEL R35, R35, RZ, !P3 ;
        /*3ca0*/                   SEL R36, R36, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3cb0*/                   ISETP.GE.U32.AND.EX P5, PT, R7, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3cc0*/                   SEL R37, R37, RZ, !P3 ;
        /*3cd0*/                   SEL R34, R34, RZ, !P3 ;
        /*3ce0*/                   LDGSTS.E.BYPASS.128 [R122+0x800], desc[UR10][R26.64], P1 ;
        /*3cf0*/                   ISETP.NE.U32.AND P4, PT, R35, RZ, PT ;
        /*3d00*/                   ISETP.NE.U32.AND P2, PT, R36, RZ, PT ;
        /*3d10*/                   SEL R35, RZ, 0x10, P5 ;
        /*3d20*/                   ISETP.NE.U32.AND P5, PT, R37, RZ, PT ;
        /*3d30*/                   ISETP.NE.U32.AND P0, PT, R34, RZ, PT ;
        /*3d40*/                   SEL R35, R35, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3d50*/                   IADD3 R34, P3, PT, R129, R54, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3d60*/                   LDGSTS.E.BYPASS.128 [R122+0xc00], desc[UR10][R22.64], P4 ;
        /*3d70*/                   ISETP.NE.U32.AND P1, PT, R35, RZ, PT ;
        /*3d80*/                   LDGSTS.E.BYPASS.128 [R122+0x1000], desc[UR10][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3d90*/                   IMAD.X R35, RZ, RZ, R55, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3da0*/                   IADD3 R8, P2, PT, R8, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3db0*/                   LDGSTS.E.BYPASS.128 [R122+0x1400], desc[UR10][R30.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3dc0*/                   IMAD.X R4, RZ, RZ, R4, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3dd0*/                   LDGSTS.E.BYPASS.128 [R122+0x1800], desc[UR10][R32.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3de0*/                   IADD3 R110, P0, PT, R110, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3df0*/                   LDGSTS.E.BYPASS.128 [R122+0x1c00], desc[UR10][R34.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3e00*/                   IADD3 R13, P1, PT, R13, 0x40, RZ ;
        /*3e10*/                   IMAD.X R9, RZ, RZ, R9, P0 ;
        /*3e20*/                   ISETP.NE.U32.AND P0, PT, R3, R110, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3e30*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3e40*/                   IMAD.X R7, RZ, RZ, R7, P1 ;
        /*3e50*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R9, PT, P0 ;
        /*3e60*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3e70*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3e80*/                   DEPBAR.LE SB0, 0x0 ;
        /*3e90*/                   WARPSYNC.ALL ;
        /*3ea0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3eb0*/                   EXIT ;
.L_x_2:
        /*3ec0*/                   BRA `(.L_x_2);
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
