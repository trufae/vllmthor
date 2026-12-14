// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/aba74c97.ptx
// PTX SHA-256 63fed20c4751146dc11132cf6ff4567d7675da9568b6b4d7e044e892c1e21af8
// Resources are 121 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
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
        /*0010*/                   S2R R16, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0020*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0030*/                   S2R R0, SR_TID.X ;
        /*0040*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0050*/                   IMAD.SHL.U32 R7, R16, 0x4, RZ ;
        /*0060*/                   LOP3.LUT R3, R7, 0x3, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0070*/                   LEA R2, P0, R3, UR4, 0x2 ;
        /*0080*/                   LEA.HI.X.SX32 R3, R3, UR5, 0x2, P0 ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0090*/                   LDG.E R2, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00a0*/                   SHF.R.U32.HI R40, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00b0*/                   S2R R6, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00c0*/                   SGXT.U32 R40, R40, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*00d0*/                   IMAD.SHL.U32 R41, R6, 0x80, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*00e0*/                   SHFL.BFLY PT, R5, R2, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00f0*/                   IMNMX R5, R2, R5, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0100*/                   SHFL.BFLY PT, R4, R5, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0110*/                   IMNMX R113, R5, R4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0120*/                   LOP3.LUT R4, R40, R7, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0130*/                   ISETP.GE.AND P0, PT, R41, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0140*/                   LEA R26, P1, R4, UR4, 0x2 ;
        /*0150*/                   LEA.HI.X.SX32 R27, R4, UR5, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0160*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0170*/                   LOP3.LUT R107, R0.reuse, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0180*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0190*/                   LDC.64 R14, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01a0*/                   SHF.R.U32.HI R110, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*01b0*/                   IMAD.SHL.U32 R109, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01c0*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01d0*/                   IADD3 R2, PT, PT, R113, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*01e0*/                   IMAD.SHL.U32 R42, R6, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01f0*/                   SGXT.U32 R110, R110, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0200*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0210*/                   SHF.R.S32.HI R3, RZ, 0x1f, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0220*/                   LDC.64 R24, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0230*/                   LOP3.LUT R109, R109, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0240*/                   LOP3.LUT R112, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0250*/                   LOP3.LUT R32, R41, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0260*/                   IMAD.MOV.U32 R47, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0270*/                   LEA.HI R3, R3, R2, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0280*/                   IMAD.MOV.U32 R45, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0290*/                   IADD3 R2, PT, PT, R42, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*02a0*/                   LDG.E R115, desc[UR6][R26.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02b0*/                   SHF.R.S32.HI R3, RZ, 0x6, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*02c0*/                   LDG.E R114, desc[UR6][R26.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*02d0*/                   IMAD R5, R7, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*02e0*/                   IMNMX R2, R2, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*02f0*/                   IMAD R4, R110, R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0300*/                   IMAD R3, R14, 0x2, R5.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0310*/                   SHF.R.S32.HI R8, RZ, 0x1f, R5.reuse ;
        /*0320*/                   SHF.R.S32.HI R17, RZ, 0x1f, R4 ;
        /*0330*/                   IADD3 R10, P0, P1, R4, UR4, R5.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0340*/                   IMAD R5, R14, 0x3, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0350*/                   IADD3.X R9, PT, PT, R17, UR5, R8, P0, P1 ;
        /*0360*/                   IADD3 R8, P0, PT, R109, R10, RZ ;
        /*0370*/                   IMAD.X R9, RZ, RZ, R9, P0 ;
        /*0380*/                   IADD3 R12, P0, PT, R8, R14, RZ ;
        /*0390*/                   LEA.HI.X.SX32 R13, R14, R9, 0x1, P0 ;
        /*03a0*/                   IADD3 R20, P0, P1, R4.reuse, UR4, R3.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03b0*/                   LDG.E.128 R8, desc[UR6][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03c0*/                   SHF.R.S32.HI R14, RZ, 0x1f, R3 ;
        /*03d0*/                   IADD3 R18, P2, P3, R4, UR4, R5.reuse ;
        /*03e0*/                   SHF.R.S32.HI R5, RZ, 0x1f, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*03f0*/                   LOP3.LUT R34, R41, 0x20, R112, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0400*/                   IADD3.X R3, PT, PT, R17, UR5, R14, P0, P1 ;
        /*0410*/                   IADD3 R20, P0, PT, R109, R20, RZ ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0420*/                   IMAD.HI.U32 R4, R34, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0430*/                   IADD3.X R17, PT, PT, R17, UR5, R5, P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0440*/                   LDG.E.128 R12, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0450*/                   IMNMX R111, R2, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0460*/                   IMAD.HI.U32 R5, R32, -0xf0f0f0f, RZ ;
        /*0470*/                   SHF.R.U32.HI R33, RZ, 0x8, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0480*/                   IMAD.X R21, RZ, RZ, R3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0490*/                   IMAD R3, R16, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*04a0*/                   IADD3 R16, P3, PT, R109, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04b0*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*04c0*/                   SHF.R.U32.HI R35, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*04d0*/                   LDG.E.128 R20, desc[UR6][R20.64] ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*04e0*/                   ISETP.GE.AND P1, PT, R42, R111, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*04f0*/                   LEA R2, P4, R3, R24, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0500*/                   IMNMX.U32 R4, R35, 0x3c3, PT ;
        /*0510*/                   IMNMX.U32 R5, R33, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0520*/                   ISETP.LT.U32.AND P0, PT, R32, R113.reuse, !P1 ;
        /*0530*/                   ISETP.LT.U32.AND P2, PT, R34, R113, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0540*/                   IMAD.X R17, RZ, RZ, R17, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0550*/                   LEA.HI.X.SX32 R3, R3, R25, 0x2, P4 ;
        /*0560*/                   LEA R24, P4, R4.reuse, R2.reuse, 0x2 ;
        /*0570*/                   LEA R28, P3, R5, R2, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0580*/                   LDG.E.128 R16, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0590*/                   LEA.HI.X R25, R4, R3, RZ, 0x2, P4 ;
        /*05a0*/                   LEA.HI.X R29, R5, R3, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*05b0*/               @P0 LDG.E R45, desc[UR6][R24.64] ;
        /*05c0*/               @P2 LDG.E R47, desc[UR6][R28.64] ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05d0*/                   S2UR UR5, SR_CgaCtaId ;
        /*05e0*/                   IMAD.SHL.U32 R4, R112, 0x20, RZ ;
        /*05f0*/                   IMAD.SHL.U32 R5, R107, 0x4, RZ ;
        /*0600*/                   LOP3.LUT R43, R4, R5, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0610*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0620*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0630*/                   IMAD R44, R35, -0x110, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0640*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0650*/                   IMAD.SHL.U32 R108, R112, 0x10, RZ ;
        /*0660*/                   IMAD.SHL.U32 R107, R107, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0670*/                   LOP3.LUT R106, R108, R107, RZ, 0x3c, !PT ;
        /*0680*/                   IADD3 R106, PT, PT, R106, UR4, RZ ;
        /*0690*/                   LOP3.LUT R105, R108, 0x240, R107, 0x96, !PT ;
        /*06a0*/                   IADD3 R105, PT, PT, R105, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*06b0*/                   F2FP.F16.E4M3.UNPACK_B R24, R8.reuse ;
        /*06c0*/                   F2FP.F16.E4M3.UNPACK_B R25, R8.H1 ;
        /*06d0*/                   F2FP.F16.E4M3.UNPACK_B R26, R9.reuse ;
        /*06e0*/                   F2FP.F16.E4M3.UNPACK_B R27, R9.H1 ;
        /*06f0*/                   F2FP.F16.E4M3.UNPACK_B R8, R10 ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0700*/                   STS.128 [R43+UR4+0x2000], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0710*/                   F2FP.F16.E4M3.UNPACK_B R28, R12.reuse ;
        /*0720*/                   F2FP.F16.E4M3.UNPACK_B R29, R12.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0730*/                   IMAD R12, R33, -0x110, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0740*/                   F2FP.F16.E4M3.UNPACK_B R30, R13.reuse ;
        /*0750*/                   F2FP.F16.E4M3.UNPACK_B R31, R13.H1 ;
        /*0760*/                   F2FP.F16.E4M3.UNPACK_B R32, R14.reuse ;
        /*0770*/                   F2FP.F16.E4M3.UNPACK_B R33, R14.H1 ;
        /*0780*/                   F2FP.F16.E4M3.UNPACK_B R34, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0790*/                   IMAD R25, R44, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07a0*/                   F2FP.F16.E4M3.UNPACK_B R35, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*07b0*/                   IMAD R5, R12, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07c0*/                   F2FP.F16.E4M3.UNPACK_B R9, R10.H1 ;
        /*07d0*/                   F2FP.F16.E4M3.UNPACK_B R10, R11.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*07e0*/                   STS.128 [R43+UR4+0x2400], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07f0*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0800*/                   SHF.R.S32.HI R27, RZ, 0x1f, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0810*/                   STS.128 [R43+UR4+0x2010], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0820*/                   F2FP.F16.E4M3.UNPACK_B R36, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0830*/                   IMAD.WIDE R12, R45, R4, RZ ;
        /*0840*/                   IMAD.WIDE R14, R47, R4, RZ ;
        /*0850*/                   SHF.R.S32.HI R29, RZ, 0x1f, R5 ;
        /*0860*/                   IADD3 R25, P0, P2, R25, UR8, R12 ;
        /*0870*/                   IADD3 R5, P3, P4, R5, UR8, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0880*/                   F2FP.F16.E4M3.UNPACK_B R8, R16.reuse ;
        /*0890*/                   F2FP.F16.E4M3.UNPACK_B R9, R16.H1 ;
        /*08a0*/                   F2FP.F16.E4M3.UNPACK_B R10, R17 ;
        /*08b0*/                   F2FP.F16.E4M3.UNPACK_B R11, R17.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08c0*/                   IADD3.X R12, PT, PT, R27, UR9, R13, P0, P2 ;
        /*08d0*/                   IADD3.X R14, PT, PT, R29, UR9, R15, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*08e0*/                   F2FP.F16.E4M3.UNPACK_B R37, R20.H1 ;
        /*08f0*/                   F2FP.F16.E4M3.UNPACK_B R38, R21.reuse ;
        /*0900*/                   F2FP.F16.E4M3.UNPACK_B R39, R21.H1 ;
        /*0910*/                   F2FP.F16.E4M3.UNPACK_B R20, R22.reuse ;
        /*0920*/                   F2FP.F16.E4M3.UNPACK_B R21, R22.H1 ;
        /*0930*/                   F2FP.F16.E4M3.UNPACK_B R16, R18.reuse ;
        /*0940*/                   F2FP.F16.E4M3.UNPACK_B R17, R18.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0950*/                   STS.128 [R43+UR4+0x2c00], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0960*/                   F2FP.F16.E4M3.UNPACK_B R22, R23 ;
        /*0970*/                   F2FP.F16.E4M3.UNPACK_B R18, R19 ;
        /*0980*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*0990*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*09a0*/                   STS.128 [R43+UR4+0x2410], R32 ;
        /*09b0*/                   STS.128 [R43+UR4+0x2800], R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09c0*/                   IMAD.MOV.U32 R8, RZ, RZ, R25 ;
        /*09d0*/                   IMAD.MOV.U32 R9, RZ, RZ, R12 ;
        /*09e0*/                   IMAD.MOV.U32 R10, RZ, RZ, R5 ;
        /*09f0*/                   IMAD.MOV.U32 R11, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0a00*/                   STS.128 [R43+UR4+0x2810], R20 ;
        /*0a10*/                   STS.128 [R43+UR4+0x2c10], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a20*/                   STS.128 [R108+UR4+0x3000], R8 ;
        /*0a30*/                   NOP ;
        /*0a40*/                   LDS.128 R36, [R107+UR4+0x3000] ;
        /*0a50*/                   LDS.128 R32, [R107+UR4+0x3080] ;
        /*0a60*/                   LDS.128 R24, [R107+UR4+0x3180] ;
        /*0a70*/                   LDS.128 R28, [R107+UR4+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0a80*/                   LOP3.LUT R12, R110, R41, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a90*/                   LOP3.LUT R14, R41.reuse, 0x8, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0aa0*/                   LDS.128 R20, [R107+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ab0*/                   ISETP.GE.U32.AND P4, PT, R12, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ac0*/                   LOP3.LUT R10, R41.reuse, 0x20, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ad0*/                   LDS.128 R16, [R107+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ae0*/                   SEL R5, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0af0*/                   ISETP.GE.U32.AND P5, PT, R14, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b00*/                   LOP3.LUT R8, R41, 0x18, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b10*/                   ISETP.GE.U32.AND P2, PT, R10, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b20*/                   SEL R9, R5.reuse, RZ, !P4 ;
        /*0b30*/                   SEL R10, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b40*/                   LOP3.LUT R12, R41, 0x10, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b50*/                   ISETP.GE.U32.AND P3, PT, R8, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b60*/                   ISETP.NE.U32.AND P4, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b70*/                   IADD3 R36, P5, PT, R109, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b80*/                   LOP3.LUT R8, R41, 0x28, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b90*/                   ISETP.NE.U32.AND P6, PT, R10, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ba0*/                   IMAD.X R37, RZ, RZ, R37, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0bb0*/                   ISETP.GE.U32.AND P0, PT, R12, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bc0*/                   IADD3 R32, P5, PT, R109, R32, RZ ;
        /*0bd0*/                   LDS.128 R12, [R107+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0be0*/                   ISETP.GE.U32.AND P1, PT, R8, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0bf0*/                   LOP3.LUT R8, R41, 0x30, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c00*/                   SEL R9, R5, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c10*/                   IMAD.X R33, RZ, RZ, R33, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c20*/                   ISETP.GE.U32.AND P5, PT, R8, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c30*/                   ISETP.NE.U32.AND P0, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c40*/                   LDS.128 R8, [R107+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c50*/              @!PT LDS RZ, [RZ] ;
        /*0c60*/              @!PT LDS RZ, [RZ] ;
        /*0c70*/              @!PT LDS RZ, [RZ] ;
        /*0c80*/                   LDGSTS.E.BYPASS.128 [R106], desc[UR6][R36.64], P4 ;
        /*0c90*/                   LDGSTS.E.BYPASS.128 [R106+0x400], desc[UR6][R32.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ca0*/                   IADD3 R24, P6, PT, R109, R24, RZ ;
        /*0cb0*/                   IADD3 R28, P4, PT, R109, R28, RZ ;
        /*0cc0*/                   IMAD.X R25, RZ, RZ, R25, P6 ;
        /*0cd0*/                   IADD3 R38, P6, PT, R109, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ce0*/                   LOP3.LUT R44, R41, 0x38, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cf0*/                   IMAD.X R29, RZ, RZ, R29, P4 ;
        /*0d00*/                   IMAD.X R39, RZ, RZ, R39, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d10*/                   SEL R33, R5, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d20*/                   IADD3 R32, P6, PT, R109, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d30*/                   LDGSTS.E.BYPASS.128 [R106+0x800], desc[UR6][R28.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d40*/                   ISETP.GE.U32.AND P4, PT, R44, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d50*/                   SEL R43, R5.reuse, RZ, !P3 ;
        /*0d60*/                   SEL R36, R5, RZ, !P2 ;
        /*0d70*/                   ISETP.NE.U32.AND P1, PT, R33, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d80*/                   IMAD.X R33, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d90*/                   SEL R35, R5, RZ, !P5 ;
        /*0da0*/                   ISETP.NE.U32.AND P2, PT, R43, RZ, PT ;
        /*0db0*/                   SEL R29, R5, RZ, !P4 ;
        /*0dc0*/                   ISETP.NE.U32.AND P0, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0dd0*/                   IADD3 R30, P6, PT, R109, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0de0*/                   ISETP.NE.U32.AND P5, PT, R35, RZ, PT ;
        /*0df0*/                   ISETP.NE.U32.AND P4, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e00*/                   IMAD.X R31, RZ, RZ, R31, P6 ;
        /*0e10*/                   IADD3 R26, P6, PT, R109, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e20*/                   LDGSTS.E.BYPASS.128 [R106+0xc00], desc[UR6][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e30*/                   IMAD.X R27, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e40*/                   LDGSTS.E.BYPASS.128 [R106+0x1000], desc[UR6][R38.64], P0 ;
        /*0e50*/                   LDGSTS.E.BYPASS.128 [R106+0x1400], desc[UR6][R32.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0e60*/                   LOP3.LUT R44, R110, 0x4, R41, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e70*/                   LDGSTS.E.BYPASS.128 [R106+0x1800], desc[UR6][R30.64], P5 ;
        /*0e80*/                   LDGSTS.E.BYPASS.128 [R106+0x1c00], desc[UR6][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e90*/                   IADD3 R8, P4, PT, R109, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ea0*/                   LOP3.LUT R24, R41.reuse, 0x1c, R110.reuse, 0xfe, !PT ;
        /*0eb0*/                   LOP3.LUT R34, R41, 0xc, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ec0*/                   IMAD.X R9, RZ, RZ, R9, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ed0*/                   ISETP.GE.U32.AND P3, PT, R44, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ee0*/                   LOP3.LUT R28, R41, 0x14, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ef0*/                   IADD3 R12, P4, PT, R109, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f00*/                   ISETP.GE.U32.AND P6, PT, R24, R113.reuse, PT ;
        /*0f10*/                   ISETP.GE.U32.AND P2, PT, R34, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f20*/                   LOP3.LUT R24, R41, 0x2c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f30*/                   SEL R25, R5, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f40*/                   IMAD.X R13, RZ, RZ, R13, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f50*/                   ISETP.GE.U32.AND P0, PT, R28, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f60*/                   LOP3.LUT R28, R41, 0x24, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f70*/                   ISETP.GE.U32.AND P3, PT, R24, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f80*/                   SEL R26, R5, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f90*/                   IADD3 R22, P4, PT, R109, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0fa0*/                   LOP3.LUT R24, R41, 0x34, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fb0*/                   ISETP.NE.U32.AND P2, PT, R25, RZ, PT ;
        /*0fc0*/                   SEL R25, R5, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fd0*/                   IADD3 R20, P1, PT, R109, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0fe0*/                   ISETP.GE.U32.AND P5, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ff0*/                   IMAD.X R23, RZ, RZ, R23, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1000*/                   ISETP.GE.U32.AND P0, PT, R24, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1010*/                   SEL R24, R5, RZ, !P6 ;
        /*1020*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1030*/                   IMAD.X R21, RZ, RZ, R21, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1040*/                   ISETP.NE.U32.AND P6, PT, R26, RZ, PT ;
        /*1050*/                   SEL R25, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1060*/                   IADD3 R16, P1, PT, R109, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1070*/                   LDGSTS.E.BYPASS.128 [R105], desc[UR6][R20.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1080*/                   LOP3.LUT R28, R41, 0x3c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1090*/                   ISETP.NE.U32.AND P5, PT, R25, RZ, PT ;
        /*10a0*/                   SEL R25, R5, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*10b0*/                   IMAD.X R17, RZ, RZ, R17, P1 ;
        /*10c0*/                   IADD3 R18, P0, PT, R109, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*10d0*/                   ISETP.GE.U32.AND P1, PT, R28, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10e0*/                   ISETP.NE.U32.AND P2, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*10f0*/                   IMAD.X R19, RZ, RZ, R19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1100*/                   SEL R24, R5.reuse, RZ, !P3 ;
        /*1110*/                   LDGSTS.E.BYPASS.128 [R105+0x400], desc[UR6][R16.64], P6 ;
        /*1120*/                   SEL R5, R5, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1130*/                   IADD3 R10, P0, PT, R109, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1140*/                   LDGSTS.E.BYPASS.128 [R105+0x800], desc[UR6][R8.64], P4 ;
        /*1150*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*1160*/                   ISETP.NE.U32.AND P3, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1170*/                   IMAD.X R11, RZ, RZ, R11, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1180*/                   ISETP.NE.U32.AND P1, PT, R5, RZ, PT ;
        /*1190*/                   LDGSTS.E.BYPASS.128 [R105+0xc00], desc[UR6][R12.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11a0*/                   ISETP.GE.AND P0, PT, R42, R111, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*11b0*/                   IADD3 R14, P4, PT, R109, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*11c0*/                   LDGSTS.E.BYPASS.128 [R105+0x1000], desc[UR6][R22.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*11d0*/                   IMAD.X R15, RZ, RZ, R15, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*11e0*/                   LDGSTS.E.BYPASS.128 [R105+0x1400], desc[UR6][R18.64], P6 ;
        /*11f0*/                   LDGSTS.E.BYPASS.128 [R105+0x1800], desc[UR6][R10.64], P3 ;
        /*1200*/                   LDGSTS.E.BYPASS.128 [R105+0x1c00], desc[UR6][R14.64], P1 ;
        /*1210*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1220*/               @P0 BRA `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1230*/                   IMAD.SHL.U32 R16, R0, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1240*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
        /*1250*/                   IMAD.WIDE.U32 R8, R6, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1260*/                   LOP3.LUT R10, R0, 0x8, RZ, 0xc0, !PT ;
        /*1270*/                   LOP3.LUT R11, R16, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1280*/                   IMAD.WIDE.U32 R12, R6, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1290*/                   SHF.R.S32.HI R17, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*12a0*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*12b0*/                   LOP3.LUT R104, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*12c0*/                   IMAD.IADD R40, R40, 0x1, R7 ;
        /*12d0*/                   LOP3.LUT R7, R8, 0x40, RZ, 0xfc, !PT ;
        /*12e0*/                   IMAD.MOV.U32 R5, RZ, RZ, R13 ;
        /*12f0*/                   LOP3.LUT R8, R0, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1300*/                   IMAD R90, R10, 0x2, R11 ;
        /*1310*/                   SHF.R.S32.HI R13, RZ, 0x2, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1320*/                   IMAD.WIDE.U32 R10, R6, 0x200, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1330*/                   SGXT R17, R17, 0x1 ;
        /*1340*/                   SGXT R13, R13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1350*/                   IMAD.WIDE.U32 R14, R104, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1360*/                   LOP3.LUT R17, R17, 0x108, RZ, 0xc0, !PT ;
        /*1370*/                   SHF.R.S32.HI R4, RZ, 0x1f, R4 ;
        /*1380*/                   IMAD.SHL.U32 R8, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1390*/                   LOP3.LUT R116, R10, R14, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13a0*/                   IMAD.SHL.U32 R18, R0, 0x4, RZ ;
        /*13b0*/                   LOP3.LUT R17, R17, 0x40, R16, 0xf8, !PT ;
        /*13c0*/                   LOP3.LUT R8, R8, 0xa0, R13, 0x78, !PT ;
        /*13d0*/                   LOP3.LUT R13, R13, 0x240, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13e0*/                   LOP3.LUT R10, R11, R15, RZ, 0xfc, !PT ;
        /*13f0*/                   IADD3 R116, P0, PT, R116, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1400*/                   LOP3.LUT R94, R17, R8, RZ, 0xfc, !PT ;
        /*1410*/                   IMAD.SHL.U32 R8, R0, 0x40, RZ ;
        /*1420*/                   LOP3.LUT R13, R13, 0x48, R18, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1430*/                   IADD3.X R117, PT, PT, R10, UR9, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1440*/                   IMAD.SHL.U32 R10, R104, 0x80, RZ ;
        /*1450*/                   LOP3.LUT R11, R8, 0x700, RZ, 0xc0, !PT ;
        /*1460*/                   IMAD.IADD R90, R90, 0x1, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1470*/                   IADD3 R14, PT, PT, R40, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1480*/                   LOP3.LUT R13, R10, R109, RZ, 0xfc, !PT ;
        /*1490*/                   IMAD R98, R104, 0x8, R11 ;
        /*14a0*/                   IADD3 R103, PT, PT, R111, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*14b0*/                   IMAD R10, R40, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*14c0*/                   LOP3.LUT R102, R13, 0x10, R0, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*14d0*/                   IMAD R11, R14, UR5, RZ ;
        /*14e0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R114 ;
        /*14f0*/                   SHF.R.S32.HI R8, RZ, 0x1f, R115 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1500*/                   LOP3.LUT R97, R98, 0x20, RZ, 0x3c, !PT ;
        /*1510*/                   LOP3.LUT R96, R98.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1520*/                   LOP3.LUT R95, R98, 0x60, RZ, 0x3c, !PT ;
        /*1530*/                   LOP3.LUT R101, R102.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1540*/                   LOP3.LUT R100, R102.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1550*/                   LOP3.LUT R99, R102, 0x60, RZ, 0x3c, !PT ;
        /*1560*/                   LOP3.LUT R93, R94, 0x8, RZ, 0x3c, !PT ;
        /*1570*/                   LOP3.LUT R92, R94.reuse, 0x240, RZ, 0x3c, !PT ;
        /*1580*/                   LOP3.LUT R91, R94, 0x248, RZ, 0x3c, !PT ;
        /*1590*/                   LOP3.LUT R89, R90.reuse, 0xa0, RZ, 0x3c, !PT ;
        /*15a0*/                   LOP3.LUT R88, R90.reuse, 0x108, RZ, 0x3c, !PT ;
        /*15b0*/                   LOP3.LUT R13, R90, 0x1a8, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*15c0*/                   LEA R17, P1, R104, R7, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*15d0*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*15e0*/                   IADD3 R14, P0, PT, R7, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*15f0*/                   WARPSYNC.ALL ;
        /*1600*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*1610*/                   ISETP.GE.U32.AND P6, PT, R14, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1620*/                   IMAD.X R18, RZ, RZ, R9, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1630*/                   IADD3.X R15, PT, PT, R9, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1640*/                   IADD3 R14, P5, PT, R17, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*1650*/                   ISETP.GE.U32.AND.EX P6, PT, R15, RZ, PT, P6 ;
        /*1660*/                   ISETP.LT.U32.AND P0, PT, R14, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1670*/                   IADD3 R15, P3, PT, R17.reuse, -0x3f, RZ ;
        /*1680*/                   IADD3.X R21, PT, PT, R18, -0x1, RZ, P5, !PT ;
        /*1690*/                   ISETP.LT.U32.AND P2, PT, R14, R114, PT ;
        /*16a0*/                   IADD3 R16, P1, PT, R17, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*16b0*/                   IADD3 R14, P4, PT, R17, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*16c0*/                   IADD3.X R19, PT, PT, R18, -0x1, RZ, P3, !PT ;
        /*16d0*/                   ISETP.LT.AND.EX P0, PT, R21, R8, !P6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16e0*/                   LDSM.16.M88.4 R68, [R102+UR4+0x800] ;
        /*16f0*/                   ISETP.LT.U32.AND P5, PT, R15.reuse, R115, PT ;
        /*1700*/                   ISETP.LT.U32.AND P3, PT, R15, R114, PT ;
        /*1710*/                   LDSM.16.M88.4 R36, [R102+UR4] ;
        /*1720*/                   ISETP.LT.AND.EX P2, PT, R21, R6, !P6, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1730*/                   IADD3.X R17, PT, PT, R18.reuse, -0x1, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1740*/                   LDSM.16.M88.4 R64, [R102+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1750*/                   IADD3.X R15, PT, PT, R18, -0x1, RZ, P4, !PT ;
        /*1760*/                   ISETP.LT.U32.AND P4, PT, R16.reuse, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1770*/                   LDSM.16.M88.4 R60, [R102+UR4+0x1800] ;
        /*1780*/                   ISETP.LT.U32.AND P1, PT, R16, R114, PT ;
        /*1790*/                   P2R R16, PR, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17a0*/                   LDS.64 R76, [R97+UR4+0x2800] ;
        /*17b0*/                   P2R R118, PR, RZ, 0x4 ;
        /*17c0*/                   ISETP.LT.U32.AND P0, PT, R14.reuse, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17d0*/                   LDSM.16.M88.4 R32, [R101+UR4] ;
        /*17e0*/                   ISETP.LT.U32.AND P2, PT, R14, R114, PT ;
        /*17f0*/                   ISETP.LT.AND.EX P5, PT, R19.reuse, R8, !P6, P5 ;
        /*1800*/                   LDSM.16.M88.4 R52, [R101+UR4+0x1000] ;
        /*1810*/                   ISETP.LT.AND.EX P3, PT, R19, R6, !P6, P3 ;
        /*1820*/                   ISETP.LT.AND.EX P4, PT, R17.reuse, R8, !P6, P4 ;
        /*1830*/                   ISETP.LT.AND.EX P1, PT, R17, R6, !P6, P1 ;
        /*1840*/                   ISETP.LT.AND.EX P0, PT, R15.reuse, R8, !P6, P0 ;
        /*1850*/                   ISETP.LT.AND.EX P6, PT, R15, R6, !P6, P2 ;
        /*1860*/                   ISETP.NE.AND P2, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1870*/                   LDS.64 R14, [R98+UR4+0x2000] ;
        /*1880*/                   LDS.64 R16, [R97+UR4+0x2000] ;
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R44, R68 ;
        /*18a0*/                   F2FP.F16.E4M3.UNPACK_B R45, R69 ;
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R46, R70 ;
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R47, R71 ;
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R68, R68.H1 ;
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R69, R69.H1 ;
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R70, R70.H1 ;
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R71, R71.H1 ;
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R20, R36 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R21, R37 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R22, R38 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R23, R39 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R40, R64 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R41, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19b0*/                   IMAD.MOV.U32 R18, RZ, RZ, R14.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R42, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19d0*/                   IMAD.MOV.U32 R24, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R43, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19f0*/                   IMAD.MOV.U32 R19, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R26, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a10*/                   IMAD.MOV.U32 R25, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R27, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a30*/                   IMAD.MOV.U32 R73, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a40*/                   F2FP.F16.E4M3.UNPACK_B R64, R64.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a50*/                   IMAD.MOV.U32 R49, RZ, RZ, R16 ;
        /*1a60*/                   HMMA.16816.F32 R56, R44, R18, RZ ;
        /*1a70*/                   IMAD.MOV.U32 R18, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a80*/                   F2FP.F16.E4M3.UNPACK_B R65, R65.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a90*/                   IMAD.MOV.U32 R19, RZ, RZ, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1aa0*/                   F2FP.F16.E4M3.UNPACK_B R66, R66.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ab0*/                   IMAD.MOV.U32 R72, RZ, RZ, R14.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ac0*/                   F2FP.F16.E4M3.UNPACK_B R67, R67.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ad0*/                   IMAD.MOV.U32 R48, RZ, RZ, R14 ;
        /*1ae0*/                   HMMA.16816.F32 R28, R20, R24, RZ ;
        /*1af0*/                   IMAD.MOV.U32 R24, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b00*/                   F2FP.F16.E4M3.UNPACK_B R62, R62.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b10*/                   IMAD.MOV.U32 R25, RZ, RZ, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b20*/                   F2FP.F16.E4M3.UNPACK_B R63, R63.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b30*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b40*/                   F2FP.F16.E4M3.UNPACK_B R84, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b50*/                   IMAD.MOV.U32 R15, RZ, RZ, R76 ;
        /*1b60*/                   HMMA.16816.F32 R72, R40, R72, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b70*/                   F2FP.F16.E4M3.UNPACK_B R85, R33 ;
        /*1b80*/                   F2FP.F16.E4M3.UNPACK_B R86, R34 ;
        /*1b90*/                   F2FP.F16.E4M3.UNPACK_B R87, R35 ;
        /*1ba0*/                   F2FP.F16.E4M3.UNPACK_B R78, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bb0*/                   HMMA.16816.F32 R56, R68, R18, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bc0*/                   LDS.64 R18, [R98+UR4+0x2800] ;
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R79, R55 ;
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c00*/                   HMMA.16816.F32 R28, R36, R24, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R24, R60.reuse ;
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R25, R61.reuse ;
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R60, R60.H1 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R61, R61.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c50*/                   HMMA.16816.F32 R72, R64, R16, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ca0*/                   HMMA.16816.F32 R48, R24, R48, RZ ;
        /*1cb0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*1cc0*/                   IMAD.MOV.U32 R76, RZ, RZ, R19 ;
        /*1cd0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1ce0*/                   HMMA.16816.F32 R48, R60, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cf0*/                   LDS.64 R16, [R95+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d00*/                   HMMA.16816.F32 R20, R20, R14.reuse, RZ ;
        /*1d10*/                   HMMA.16816.F32 R40, R40, R14.reuse, RZ ;
        /*1d20*/                   HMMA.16816.F32 R44, R44, R14.reuse, RZ ;
        /*1d30*/                   HMMA.16816.F32 R24, R24, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d40*/                   LDS.64 R14, [R96+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d50*/                   HMMA.16816.F32 R36, R36, R76, R20 ;
        /*1d60*/                   LDSM.16.M88.4 R20, [R101+UR4+0x800] ;
        /*1d70*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*1d80*/                   HMMA.16816.F32 R64, R64, R76.reuse, R40 ;
        /*1d90*/                   LDSM.16.M88.4 R40, [R101+UR4+0x1800] ;
        /*1da0*/                   HMMA.16816.F32 R68, R68, R76.reuse, R44 ;
        /*1db0*/                   HMMA.16816.F32 R60, R60, R76, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R76, R52 ;
        /*1dd0*/                   LDS.64 R24, [R95+UR4+0x2800] ;
        /*1de0*/                   F2FP.F16.E4M3.UNPACK_B R77, R53 ;
        /*1df0*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
        /*1e00*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e10*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
        /*1e20*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
        /*1e30*/                   HMMA.16816.F32 R28, R84, R18.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e40*/                   F2FP.F16.E4M3.UNPACK_B R80, R20 ;
        /*1e50*/                   F2FP.F16.E4M3.UNPACK_B R81, R21 ;
        /*1e60*/                   F2FP.F16.E4M3.UNPACK_B R82, R22 ;
        /*1e70*/                   F2FP.F16.E4M3.UNPACK_B R83, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e80*/                   HMMA.16816.F32 R72, R76, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e90*/                   F2FP.F16.E4M3.UNPACK_B R44, R40 ;
        /*1ea0*/                   F2FP.F16.E4M3.UNPACK_B R45, R41 ;
        /*1eb0*/                   F2FP.F16.E4M3.UNPACK_B R46, R42 ;
        /*1ec0*/                   F2FP.F16.E4M3.UNPACK_B R47, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ed0*/                   HMMA.16816.F32 R56, R80, R18.reuse, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ee0*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1ef0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1f00*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1f10*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f20*/                   HMMA.16816.F32 R48, R44, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f30*/                   LDS.64 R18, [R96+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f40*/                   IMAD.MOV.U32 R15, RZ, RZ, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f50*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1f60*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1f70*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f80*/                   HMMA.16816.F32 R28, R32, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f90*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1fa0*/                   HMMA.16816.F32 R56, R20, R16.reuse, R56 ;
        /*1fb0*/                   HMMA.16816.F32 R72, R52, R16.reuse, R72 ;
        /*1fc0*/                   HMMA.16816.F32 R48, R40, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fd0*/                   LDS.64 R16, [R97+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1fe0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*1ff0*/                   IMAD.MOV.U32 R24, RZ, RZ, R19 ;
        /*2000*/                   HMMA.16816.F32 R36, R84, R14.reuse, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2010*/                   LDS.64 R84, [R97+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2020*/                   HMMA.16816.F32 R68, R80, R14.reuse, R68 ;
        /*2030*/                   LDSM.16.M88.4 R80, [R100+UR4+0x1000] ;
        /*2040*/                   HMMA.16816.F32 R64, R76, R14.reuse, R64 ;
        /*2050*/                   LDSM.16.M88.4 R76, [R100+UR4+0x1800] ;
        /*2060*/                   HMMA.16816.F32 R60, R44, R14, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2070*/                   LDS.64 R14, [R98+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2080*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*2090*/                   LDSM.16.M88.4 R44, [R100+UR4] ;
        /*20a0*/                   HMMA.16816.F32 R32, R32, R24.reuse, R36 ;
        /*20b0*/                   LDSM.16.M88.4 R36, [R100+UR4+0x800] ;
        /*20c0*/                   HMMA.16816.F32 R52, R52, R24.reuse, R64 ;
        /*20d0*/                   HMMA.16816.F32 R20, R20, R24.reuse, R68 ;
        /*20e0*/                   HMMA.16816.F32 R40, R40, R24, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20f0*/                   F2FP.F16.E4M3.UNPACK_B R60, R80 ;
        /*2100*/                   F2FP.F16.E4M3.UNPACK_B R61, R81 ;
        /*2110*/                   F2FP.F16.E4M3.UNPACK_B R62, R82 ;
        /*2120*/                   F2FP.F16.E4M3.UNPACK_B R63, R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2130*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2140*/                   F2FP.F16.E4M3.UNPACK_B R80, R80.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2150*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2160*/                   F2FP.F16.E4M3.UNPACK_B R81, R81.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2170*/                   IMAD.MOV.U32 R15, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2180*/                   F2FP.F16.E4M3.UNPACK_B R68, R44 ;
        /*2190*/                   F2FP.F16.E4M3.UNPACK_B R69, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21a0*/                   HMMA.16816.F32 R72, R60, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21b0*/                   F2FP.F16.E4M3.UNPACK_B R64, R36 ;
        /*21c0*/                   F2FP.F16.E4M3.UNPACK_B R65, R37 ;
        /*21d0*/                   F2FP.F16.E4M3.UNPACK_B R66, R38 ;
        /*21e0*/                   F2FP.F16.E4M3.UNPACK_B R67, R39 ;
        /*21f0*/                   F2FP.F16.E4M3.UNPACK_B R70, R46 ;
        /*2200*/                   F2FP.F16.E4M3.UNPACK_B R71, R47 ;
        /*2210*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2220*/                   HMMA.16816.F32 R24, R64, R18.reuse, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2230*/                   F2FP.F16.E4M3.UNPACK_B R56, R76 ;
        /*2240*/                   F2FP.F16.E4M3.UNPACK_B R57, R77 ;
        /*2250*/                   F2FP.F16.E4M3.UNPACK_B R58, R78 ;
        /*2260*/                   F2FP.F16.E4M3.UNPACK_B R59, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2270*/                   HMMA.16816.F32 R28, R68, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2280*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*2290*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*22a0*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*22b0*/                   F2FP.F16.E4M3.UNPACK_B R76, R76.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*22c0*/                   HMMA.16816.F32 R48, R56, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*22d0*/                   LDS.64 R18, [R98+UR4+0x2880] ;
        /*22e0*/                   F2FP.F16.E4M3.UNPACK_B R77, R77.H1 ;
        /*22f0*/                   F2FP.F16.E4M3.UNPACK_B R78, R78.H1 ;
        /*2300*/                   F2FP.F16.E4M3.UNPACK_B R79, R79.H1 ;
        /*2310*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2320*/                   HMMA.16816.F32 R24, R36, R16, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2330*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
        /*2340*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*2350*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*2360*/                   F2FP.F16.E4M3.UNPACK_B R82, R82.H1 ;
        /*2370*/                   F2FP.F16.E4M3.UNPACK_B R83, R83.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2380*/                   HMMA.16816.F32 R48, R76, R16.reuse, R48 ;
        /*2390*/                   HMMA.16816.F32 R28, R44, R16.reuse, R28 ;
        /*23a0*/                   HMMA.16816.F32 R72, R80, R16, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*23b0*/                   LDS.64 R16, [R95+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*23c0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*23d0*/                   IMAD.MOV.U32 R84, RZ, RZ, R19 ;
        /*23e0*/                   HMMA.16816.F32 R32, R68, R14.reuse, R32 ;
        /*23f0*/                   HMMA.16816.F32 R20, R64, R14.reuse, R20 ;
        /*2400*/                   HMMA.16816.F32 R56, R56, R14.reuse, R40 ;
        /*2410*/                   LDSM.16.M88.4 R40, [R99+UR4] ;
        /*2420*/                   HMMA.16816.F32 R52, R60, R14, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2430*/                   LDS.64 R14, [R96+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2440*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*2450*/                   HMMA.16816.F32 R32, R44, R84.reuse, R32 ;
        /*2460*/                   LDSM.16.M88.4 R44, [R99+UR4+0x800] ;
        /*2470*/                   HMMA.16816.F32 R36, R36, R84.reuse, R20 ;
        /*2480*/                   LDSM.16.M88.4 R20, [R99+UR4+0x1000] ;
        /*2490*/                   HMMA.16816.F32 R76, R76, R84.reuse, R56 ;
        /*24a0*/                   LDSM.16.M88.4 R56, [R99+UR4+0x1800] ;
        /*24b0*/                   HMMA.16816.F32 R52, R80, R84, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*24c0*/                   F2FP.F16.E4M3.UNPACK_B R60, R40 ;
        /*24d0*/                   LDS.64 R84, [R95+UR4+0x2880] ;
        /*24e0*/                   F2FP.F16.E4M3.UNPACK_B R61, R41 ;
        /*24f0*/                   F2FP.F16.E4M3.UNPACK_B R62, R42 ;
        /*2500*/                   F2FP.F16.E4M3.UNPACK_B R63, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2510*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2520*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2530*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2540*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*2550*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2560*/                   HMMA.16816.F32 R28, R60, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2570*/                   F2FP.F16.E4M3.UNPACK_B R64, R44 ;
        /*2580*/                   F2FP.F16.E4M3.UNPACK_B R65, R45 ;
        /*2590*/                   F2FP.F16.E4M3.UNPACK_B R66, R46 ;
        /*25a0*/                   F2FP.F16.E4M3.UNPACK_B R67, R47 ;
        /*25b0*/                   F2FP.F16.E4M3.UNPACK_B R68, R20 ;
        /*25c0*/                   F2FP.F16.E4M3.UNPACK_B R69, R21 ;
        /*25d0*/                   F2FP.F16.E4M3.UNPACK_B R70, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25e0*/                   HMMA.16816.F32 R24, R64, R18, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*25f0*/                   F2FP.F16.E4M3.UNPACK_B R71, R23 ;
        /*2600*/                   F2FP.F16.E4M3.UNPACK_B R80, R56 ;
        /*2610*/                   F2FP.F16.E4M3.UNPACK_B R81, R57 ;
        /*2620*/                   F2FP.F16.E4M3.UNPACK_B R82, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2630*/                   HMMA.16816.F32 R72, R68, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2640*/                   F2FP.F16.E4M3.UNPACK_B R83, R59 ;
        /*2650*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2660*/                   IMAD.MOV.U32 R15, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2670*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*2680*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2690*/                   HMMA.16816.F32 R48, R80, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26a0*/                   LDS.64 R18, [R96+UR4+0x2880] ;
        /*26b0*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*26c0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*26d0*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*26e0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*26f0*/                   HMMA.16816.F32 R28, R40, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2700*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*2710*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*2720*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*2730*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2740*/                   HMMA.16816.F32 R24, R44, R16, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2750*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
        /*2760*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2770*/                   HMMA.16816.F32 R72, R20, R16.reuse, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2780*/                   FMNMX R28, RZ, R28, !PT ;
        /*2790*/                   FMNMX R29, RZ, R29, !PT ;
        /*27a0*/                   FMNMX R30, RZ, R30, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*27b0*/                   HMMA.16816.F32 R48, R56, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*27c0*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27d0*/                   FADD R28, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*27e0*/                   FMNMX R24, RZ, R24, !PT ;
        /*27f0*/                   FMNMX R25, RZ, R25, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2800*/                   FADD R30, R30, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2810*/                   FMNMX R26, RZ, R26, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2820*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2830*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2840*/                   IMAD.MOV.U32 R84, RZ, RZ, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2850*/                   FMNMX R72, RZ, R72, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2860*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2870*/                   FMNMX R73, RZ, R73, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2880*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2890*/                   HMMA.16816.F32 R32, R60, R14.reuse, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28a0*/                   FMNMX R74, RZ, R74, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*28b0*/                   SHFL.BFLY PT, R17, R28, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28c0*/                   FMNMX R75, RZ, R75, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*28d0*/                   FADD R72, R72, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28e0*/                   FMNMX R49, RZ, R49, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*28f0*/                   SHFL.BFLY PT, R19, R30, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2900*/                   FMNMX R16, RZ, R51, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2910*/                   HMMA.16816.F32 R52, R68, R14.reuse, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2920*/                   FADD R74, R74, R75 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2930*/                   SHFL.BFLY PT, R25, R24, 0x1, 0x1f ;
        /*2940*/                   SHFL.BFLY PT, R27, R26, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2950*/                   HMMA.16816.F32 R36, R64, R14.reuse, R36 ;
        /*2960*/                   HMMA.16816.F32 R76, R80, R14, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2970*/                   FMNMX R14, RZ, R48, !PT ;
        /*2980*/                   FMNMX R15, RZ, R50, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2990*/                   FADD R14, R14, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29a0*/                   HMMA.16816.F32 R32, R40, R84, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29b0*/                   FADD R15, R15, R16 ;
        /*29c0*/                   FADD R16, R28, R17 ;
        /*29d0*/                   FADD R24, R24, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*29e0*/                   SHFL.BFLY PT, R40, R15, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29f0*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a00*/                   HMMA.16816.F32 R52, R20, R84, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a10*/                   FADD R20, R30, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a20*/                   HMMA.16816.F32 R36, R44, R84.reuse, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a30*/                   FMNMX R32, RZ, R32, !PT ;
        /*2a40*/                   FMNMX R33, RZ, R33, !PT ;
        /*2a50*/                   FMNMX R34, RZ, R34, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a60*/                   HMMA.16816.F32 R76, R56, R84, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a70*/                   FMNMX R35, RZ, R35, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a80*/                   FADD R32, R32, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a90*/                   FMNMX R52, RZ, R52, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2aa0*/                   SHFL.BFLY PT, R33, R72, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ab0*/                   FMNMX R53, RZ, R53, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ac0*/                   FADD R34, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ad0*/                   FMNMX R54, RZ, R54, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ae0*/                   SHFL.BFLY PT, R21, R32, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2af0*/                   FMNMX R55, RZ, R55, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b00*/                   FADD R52, R52, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b10*/                   FMNMX R36, RZ, R36, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b20*/                   SHFL.BFLY PT, R23, R34, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b30*/                   FMNMX R37, RZ, R37, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b40*/                   FADD R54, R54, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b50*/                   FMNMX R38, RZ, R38, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b60*/                   SHFL.BFLY PT, R41, R52, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b70*/                   FMNMX R39, RZ, R39, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b80*/                   FADD R36, R36, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b90*/                   FMNMX R76, RZ, R76, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ba0*/                   SHFL.BFLY PT, R35, R74, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2bb0*/                   FMNMX R77, RZ, R77, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2bc0*/                   FADD R38, R38, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2bd0*/                   FMNMX R78, RZ, R78, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2be0*/                   SHFL.BFLY PT, R37, R54, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2bf0*/                   FMNMX R79, RZ, R79, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c00*/                   FADD R76, R76, R77 ;
        /*2c10*/                   FADD R40, R15, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c20*/                   SHFL.BFLY PT, R29, R36, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c30*/                   FADD R18, R72, R33 ;
        /*2c40*/                   FADD R78, R78, R79 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c50*/                   SHFL.BFLY PT, R39, R14, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c60*/                   FADD R17, R32, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c70*/                   LOP3.LUT R32, R7, 0x1f, R0, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c80*/                   SHFL.BFLY PT, R43, R76, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c90*/                   FADD R21, R34, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ca0*/                   SHFL.BFLY PT, R31, R38, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cb0*/                   FADD R19, R52, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2cc0*/                   SHFL.BFLY PT, R45, R78, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cd0*/                   FADD R22, R74, R35 ;
        /*2ce0*/                   FADD R23, R54, R37 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2cf0*/                   STS.64 [R94+UR4+0x3000], R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d00*/                   FADD R25, R36, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d10*/                   STS.64 [R94+UR4+0x3010], R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d20*/                   FADD R28, R14, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d30*/                   STS.64 [R93+UR4+0x3000], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2d40*/                   IMAD.WIDE R14, R10, 0x4, R116 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d50*/                   FADD R29, R76, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d60*/                   STS.64 [R93+UR4+0x3010], R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2d70*/                   IMAD.HI.U32 R17, R32, -0xf0f0f0f, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d80*/                   FADD R27, R38, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d90*/                   STS.64 [R92+UR4+0x3000], R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2da0*/                   FADD R41, R78, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2db0*/                   STS.64 [R92+UR4+0x3010], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2dc0*/                   IMAD.WIDE R20, R11, 0x4, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2dd0*/                   STS.64 [R91+UR4+0x3000], R26 ;
        /*2de0*/                   STS.64 [R91+UR4+0x3010], R40 ;
        /*2df0*/                   NOP ;
        /*2e00*/                   LDS.64 R18, [R90+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2e10*/                   LOP3.LUT R28, R7, 0x20, R112, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2e20*/                   IMAD.MOV.U32 R27, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2e30*/                   SHF.R.U32.HI R26, RZ, 0x8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e40*/                   LDS.64 R22, [R88+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2e50*/                   IMAD.MOV.U32 R29, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2e60*/                   IMAD.HI.U32 R16, R28, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e70*/                   LDS.64 R24, [R13+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e80*/                   IMNMX.U32 R17, R26, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e90*/                   LDS.64 R30, [R89+UR4+0x3000] ;
        /*2ea0*/               @P2 STG.E desc[UR6][R14.64], R18 ;
        /*2eb0*/                   ISETP.NE.AND P2, PT, R118, RZ, PT ;
        /*2ec0*/               @P4 STG.E desc[UR6][R14.64+0x8], R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ed0*/                   ISETP.GE.U32.AND P4, PT, R12, R103, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2ee0*/               @P0 STG.E desc[UR6][R14.64+0xc], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ef0*/                   ISETP.GE.U32.AND.EX P0, PT, R5, RZ, PT, P4 ;
        /*2f00*/                   ISETP.LT.U32.AND P4, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f10*/               @P5 STG.E desc[UR6][R14.64+0x4], R30 ;
        /*2f20*/                   ISETP.LT.U32.AND P5, PT, R32, R113, PT ;
        /*2f30*/                   ISETP.LT.U32.AND.EX P4, PT, R9.reuse, RZ, !P0, P4 ;
        /*2f40*/               @P2 STG.E desc[UR6][R20.64], R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2f50*/                   SHF.R.U32.HI R22, RZ, 0x8, R16 ;
        /*2f60*/                   ISETP.LT.U32.AND.EX P5, PT, R9, RZ, !P0, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f70*/               @P1 STG.E desc[UR6][R20.64+0x8], R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f80*/                   IMNMX.U32 R18, R22, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2f90*/                   LEA R14, P2, R17.reuse, R2.reuse, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fa0*/               @P3 STG.E desc[UR6][R20.64+0x4], R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2fb0*/                   LEA R16, P1, R18.reuse, R2, 0x2 ;
        /*2fc0*/                   LEA.HI.X R15, R17, R3.reuse, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fd0*/               @P6 STG.E desc[UR6][R20.64+0xc], R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2fe0*/                   LEA.HI.X R17, R18, R3, RZ, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ff0*/                   LDC.64 R18, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*3000*/               @P5 LDG.E R27, desc[UR6][R14.64] ;
        /*3010*/               @P4 LDG.E R29, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*3020*/                   IMAD R23, R22, -0x110, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3030*/                   LOP3.LUT R36, R7.reuse, 0x8, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*3040*/                   IMAD R26, R26, -0x110, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3050*/                   LOP3.LUT R50, R7, 0x38, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*3060*/                   IMAD R23, R23, UR11, RZ ;
        /*3070*/                   IMAD R21, R26, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3080*/                   SHF.R.S32.HI R25, RZ, 0x1f, R23 ;
        /*3090*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*30a0*/                   SHF.R.S32.HI R24, RZ, 0x1f, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30b0*/                   IMAD.WIDE.U32 R14, R27, UR10, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*30c0*/                   SHF.R.S32.HI R22, RZ, 0x1f, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30d0*/                   IMAD R24, R24, UR10, RZ ;
        /*30e0*/                   IADD3 R32, P1, PT, R21, R14, RZ ;
        /*30f0*/                   IMAD.WIDE.U32 R16, R29, UR10, R18 ;
        /*3100*/                   SHF.R.S32.HI R19, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3110*/                   LOP3.LUT R14, R7, 0x10, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3120*/                   IMAD R22, R22, UR10, RZ ;
        /*3130*/                   IADD3 R34, P2, PT, R23, R16, RZ ;
        /*3140*/                   IMAD R24, R27, R4.reuse, R24 ;
        /*3150*/                   IMAD R22, R29, R4, R22 ;
        /*3160*/                   IADD3.X R33, PT, PT, R19, R15, R24, P1, !PT ;
        /*3170*/                   IADD3.X R35, PT, PT, R25, R17, R22, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3180*/                   IADD3 R52, P2, PT, R110, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3190*/                   STS.128 [R108+UR4+0x3000], R32 ;
        /*31a0*/                   NOP ;
        /*31b0*/                   LDS.128 R16, [R107+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*31c0*/                   IMAD.X R51, RZ, RZ, R9, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31d0*/                   ISETP.GE.U32.AND P1, PT, R52, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*31e0*/                   LDS.128 R20, [R107+UR4+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31f0*/                   ISETP.GE.U32.AND P2, PT, R36, R113.reuse, PT ;
        /*3200*/                   ISETP.GE.U32.AND.EX P3, PT, R51, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3210*/                   LDS.128 R24, [R107+UR4+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3220*/                   ISETP.GE.U32.AND P1, PT, R14, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3230*/                   LOP3.LUT R32, R7, 0x18, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3240*/                   LDS.128 R28, [R107+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3250*/                   SEL R14, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3260*/                   ISETP.GE.U32.AND.EX P3, PT, R9, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3270*/                   LDS.128 R36, [R107+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3280*/                   ISETP.GE.U32.AND P2, PT, R32, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3290*/                   SEL R32, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*32a0*/                   LDS.128 R40, [R107+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32b0*/                   SEL R15, R14, RZ, !P0 ;
        /*32c0*/                   SEL R32, R32, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*32d0*/                   LDS.128 R44, [R107+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32e0*/                   ISETP.NE.U32.AND P6, PT, R15, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*32f0*/                   ISETP.GE.U32.AND.EX P1, PT, R9, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3300*/                   LOP3.LUT R34, R7, 0x20, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3310*/                   ISETP.GE.U32.AND.EX P2, PT, R9, RZ, PT, P2 ;
        /*3320*/                   ISETP.GE.U32.AND P3, PT, R34, R113, PT ;
        /*3330*/                   ISETP.GE.U32.AND.EX P3, PT, R9, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3340*/                   IADD3 R14, P4, PT, R109, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3350*/                   LOP3.LUT R16, R7, 0x28, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3360*/                   IADD3 R48, P5, PT, R109, R20, RZ ;
        /*3370*/                   IMAD.X R15, RZ, RZ, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3380*/                   ISETP.NE.U32.AND P4, PT, R32, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3390*/                   LDS.128 R32, [R107+UR4+0x3040] ;
        /*33a0*/                   IMAD.X R49, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*33b0*/                   ISETP.GE.U32.AND P5, PT, R16, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*33c0*/                   SEL R16, RZ, 0x10, P1 ;
        /*33d0*/              @!PT LDS RZ, [RZ] ;
        /*33e0*/              @!PT LDS RZ, [RZ] ;
        /*33f0*/              @!PT LDS RZ, [RZ] ;
        /*3400*/                   LDGSTS.E.BYPASS.128 [R106], desc[UR6][R14.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3410*/                   LOP3.LUT R20, R7, 0x30, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3420*/                   SEL R17, R16, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3430*/                   IADD3 R16, P6, PT, R109, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3440*/                   LDGSTS.E.BYPASS.128 [R106+0x400], desc[UR6][R48.64], P4 ;
        /*3450*/                   ISETP.NE.U32.AND P4, PT, R17, RZ, PT ;
        /*3460*/                   SEL R24, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3470*/                   IMAD.X R17, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3480*/                   ISETP.GE.U32.AND P1, PT, R20, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3490*/                   SEL R14, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34a0*/                   IADD3 R20, P6, PT, R109, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*34b0*/                   ISETP.GE.U32.AND.EX P3, PT, R9, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34c0*/                   SEL R24, R24, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34d0*/                   IMAD.X R21, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34e0*/                   SEL R14, R14, RZ, !P0 ;
        /*34f0*/                   LDGSTS.E.BYPASS.128 [R106+0x800], desc[UR6][R16.64], P4 ;
        /*3500*/                   SEL R15, RZ, 0x10, P3 ;
        /*3510*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*3520*/                   ISETP.NE.U32.AND P4, PT, R14, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3530*/                   IADD3 R14, P3, PT, R109, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3540*/                   ISETP.GE.U32.AND P2, PT, R50, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3550*/                   SEL R18, R15, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3560*/                   IMAD.X R15, RZ, RZ, R19, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3570*/                   ISETP.GE.U32.AND.EX P1, PT, R9, RZ, PT, P1 ;
        /*3580*/                   ISETP.GE.U32.AND.EX P2, PT, R9, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3590*/                   LDGSTS.E.BYPASS.128 [R106+0xc00], desc[UR6][R20.64], P6 ;
        /*35a0*/                   ISETP.NE.U32.AND P3, PT, R18, RZ, PT ;
        /*35b0*/                   SEL R18, RZ, 0x10, P1 ;
        /*35c0*/                   LDGSTS.E.BYPASS.128 [R106+0x1000], desc[UR6][R14.64], P4 ;
        /*35d0*/                   SEL R19, RZ, 0x10, P2 ;
        /*35e0*/                   SEL R17, R18, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35f0*/                   IADD3 R16, P1, PT, R109, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3600*/                   SEL R19, R19, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3610*/                   IADD3 R18, P6, PT, R109, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3620*/                   ISETP.NE.U32.AND P2, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3630*/                   IMAD.X R17, RZ, RZ, R23, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3640*/                   ISETP.NE.U32.AND P1, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3650*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
        /*3660*/                   IADD3 R20, P6, PT, R109, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3670*/                   LOP3.LUT R24, R7.reuse, 0x14, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3680*/                   LDGSTS.E.BYPASS.128 [R106+0x1400], desc[UR6][R16.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3690*/                   LOP3.LUT R28, R7, 0xc, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36a0*/                   IMAD.X R21, RZ, RZ, R31, P6 ;
        /*36b0*/                   IADD3 R14, P6, PT, R109, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36c0*/                   ISETP.GE.U32.AND P4, PT, R24, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36d0*/                   LDGSTS.E.BYPASS.128 [R106+0x1800], desc[UR6][R18.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36e0*/                   IADD3 R24, P2, PT, R52, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36f0*/                   IMAD.X R15, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3700*/                   LOP3.LUT R22, R7, 0x1c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3710*/                   LDGSTS.E.BYPASS.128 [R106+0x1c00], desc[UR6][R20.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3720*/                   ISETP.GE.U32.AND P5, PT, R28, R113.reuse, PT ;
        /*3730*/                   IMAD.X R23, RZ, RZ, R51, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3740*/                   IADD3 R16, P6, PT, R109, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3750*/                   ISETP.GE.U32.AND P3, PT, R22, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3760*/                   LOP3.LUT R22, R7, 0x24, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3770*/                   IMAD.X R17, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3780*/                   ISETP.GE.U32.AND P2, PT, R24, R113.reuse, PT ;
        /*3790*/                   ISETP.GE.U32.AND.EX P5, PT, R9, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*37a0*/                   IADD3 R18, P6, PT, R109, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*37b0*/                   LOP3.LUT R24, R7, 0x2c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37c0*/                   ISETP.GE.U32.AND P1, PT, R22, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*37d0*/                   IMAD.X R19, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37e0*/                   ISETP.GE.U32.AND.EX P2, PT, R23, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37f0*/                   SEL R22, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3800*/                   LOP3.LUT R26, R7, 0x34, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3810*/                   ISETP.GE.U32.AND P5, PT, R24, R113, PT ;
        /*3820*/                   ISETP.GE.U32.AND.EX P4, PT, R9, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3830*/                   LOP3.LUT R24, R7, 0x3c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3840*/                   IADD3 R20, P6, PT, R109, R44, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3850*/                   SEL R23, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3860*/                   ISETP.GE.U32.AND P2, PT, R26, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3870*/                   IMAD.X R21, RZ, RZ, R45, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3880*/                   SEL R26, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3890*/                   ISETP.GE.U32.AND P4, PT, R24, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38a0*/                   SEL R24, R22, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*38b0*/                   ISETP.GE.U32.AND.EX P3, PT, R9, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38c0*/                   IADD3 R22, P6, PT, R109, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38d0*/                   SEL R28, RZ, 0x10, P3 ;
        /*38e0*/                   SEL R25, R23, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38f0*/                   IMAD.X R23, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3900*/                   ISETP.GE.U32.AND.EX P1, PT, R9, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3910*/                   ISETP.NE.U32.AND P3, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3920*/                   IADD3 R24, P6, PT, R109, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3930*/                   SEL R29, RZ, 0x10, P1 ;
        /*3940*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3950*/                   IMAD.X R25, RZ, RZ, R39, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3960*/                   ISETP.GE.U32.AND.EX P5, PT, R9, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3970*/                   SEL R27, R26, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3980*/                   IADD3 R26, P6, PT, R109, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3990*/                   SEL R28, R28, RZ, !P0 ;
        /*39a0*/                   SEL R30, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39b0*/                   ISETP.GE.U32.AND.EX P2, PT, R9.reuse, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39c0*/                   LDGSTS.E.BYPASS.128 [R105], desc[UR6][R14.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39d0*/                   ISETP.GE.U32.AND.EX P4, PT, R9, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39e0*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*39f0*/                   IMAD.X R27, RZ, RZ, R43, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3a00*/                   SEL R29, R29, RZ, !P0 ;
        /*3a10*/                   LDGSTS.E.BYPASS.128 [R105+0x400], desc[UR6][R16.64], P3 ;
        /*3a20*/                   ISETP.NE.U32.AND P6, PT, R28, RZ, PT ;
        /*3a30*/                   SEL R28, RZ, 0x10, P2 ;
        /*3a40*/                   SEL R31, RZ, 0x10, P4 ;
        /*3a50*/                   ISETP.NE.U32.AND P2, PT, R29, RZ, PT ;
        /*3a60*/                   SEL R30, R30, RZ, !P0 ;
        /*3a70*/                   LDGSTS.E.BYPASS.128 [R105+0x800], desc[UR6][R18.64], P5 ;
        /*3a80*/                   SEL R29, R28, RZ, !P0 ;
        /*3a90*/                   SEL R31, R31, RZ, !P0 ;
        /*3aa0*/                   LDGSTS.E.BYPASS.128 [R105+0xc00], desc[UR6][R20.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ab0*/                   IADD3 R28, P0, PT, R109, R46, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3ac0*/                   ISETP.NE.U32.AND P3, PT, R29, RZ, PT ;
        /*3ad0*/                   ISETP.NE.U32.AND P1, PT, R30, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ae0*/                   IMAD.X R29, RZ, RZ, R47, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3af0*/                   IADD3 R12, P0, PT, R12, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b00*/                   LDGSTS.E.BYPASS.128 [R105+0x1000], desc[UR6][R22.64], P2 ;
        /*3b10*/                   ISETP.NE.U32.AND P4, PT, R31, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3b20*/                   IADD3 R116, P2, PT, R116, 0x100, RZ ;
        /*3b30*/                   IMAD.X R5, RZ, RZ, R5, P0 ;
        /*3b40*/                   ISETP.NE.U32.AND P0, PT, R111, R12, PT ;
        /*3b50*/                   IMAD.X R117, RZ, RZ, R117, P2 ;
        /*3b60*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R5, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b70*/                   LDGSTS.E.BYPASS.128 [R105+0x1400], desc[UR6][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3b80*/                   IADD3 R7, P1, PT, R7, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b90*/                   LDGSTS.E.BYPASS.128 [R105+0x1800], desc[UR6][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3ba0*/                   IMAD.X R9, RZ, RZ, R9, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3bb0*/                   LDGSTS.E.BYPASS.128 [R105+0x1c00], desc[UR6][R28.64], P4 ;
        /*3bc0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3bd0*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3be0*/                   DEPBAR.LE SB0, 0x0 ;
        /*3bf0*/                   WARPSYNC.ALL ;
        /*3c00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3c10*/                   EXIT ;
.L_x_2:
        /*3c20*/                   BRA `(.L_x_2);
        /*3c30*/                   NOP;
        /*3c40*/                   NOP;
        /*3c50*/                   NOP;
        /*3c60*/                   NOP;
        /*3c70*/                   NOP;
        /*3c80*/                   NOP;
        /*3c90*/                   NOP;
        /*3ca0*/                   NOP;
        /*3cb0*/                   NOP;
        /*3cc0*/                   NOP;
        /*3cd0*/                   NOP;
        /*3ce0*/                   NOP;
        /*3cf0*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
