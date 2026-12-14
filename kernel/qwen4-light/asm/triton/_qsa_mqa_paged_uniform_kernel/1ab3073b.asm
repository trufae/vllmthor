// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/1ab3073b.ptx
// PTX SHA-256 8a5a2a6b297ab1db31ab17c784f24ea4ee87a70f77bea1122b882ddc31504f85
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
        /*0010*/                   S2R R20, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0020*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0030*/                   S2R R0, SR_TID.X ;
        /*0040*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0050*/                   IMAD.SHL.U32 R13, R20, 0x4, RZ ;
        /*0060*/                   LOP3.LUT R3, R13, 0x3, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0070*/                   LEA R2, P0, R3, UR4, 0x2 ;
        /*0080*/                   LEA.HI.X.SX32 R3, R3, UR5, 0x2, P0 ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0090*/                   LDG.E R2, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00a0*/                   SHF.R.U32.HI R6, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00b0*/                   S2R R12, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00c0*/                   SGXT.U32 R6, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*00d0*/                   IMAD.SHL.U32 R7, R12, 0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*00e0*/                   SHFL.BFLY PT, R5, R2, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00f0*/                   IMNMX R5, R2, R5, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0100*/                   SHFL.BFLY PT, R4, R5, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0110*/                   IMNMX R113, R5, R4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0120*/                   LOP3.LUT R4, R6, R13, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0130*/                   ISETP.GE.AND P0, PT, R7, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0140*/                   LEA R14, P1, R4, UR4, 0x2 ;
        /*0150*/                   LEA.HI.X.SX32 R15, R4, UR5, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0160*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0170*/                   LOP3.LUT R107, R0.reuse, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0180*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0190*/                   LDC.64 R18, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01a0*/                   SHF.R.U32.HI R110, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*01b0*/                   IMAD.SHL.U32 R109, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01c0*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01d0*/                   IADD3 R2, PT, PT, R113, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*01e0*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01f0*/                   SGXT.U32 R110, R110, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0200*/                   LDC.64 R28, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0210*/                   SHF.R.S32.HI R3, RZ, 0x1f, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0220*/                   LOP3.LUT R112, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0230*/                   LOP3.LUT R36, R7, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0240*/                   IMAD.MOV.U32 R47, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0250*/                   LOP3.LUT R109, R109, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0260*/                   IMAD.MOV.U32 R45, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0270*/                   LEA.HI R3, R3, R2, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0280*/                   LDG.E R115, desc[UR6][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0290*/                   IADD3 R2, PT, PT, R12, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02a0*/                   SHF.R.S32.HI R3, RZ, 0x6, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*02b0*/                   LDG.E R114, desc[UR6][R14.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*02c0*/                   IMAD R5, R13, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*02d0*/                   IMAD R4, R110, R19, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*02e0*/                   IMNMX R2, R2, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*02f0*/                   IMAD R3, R18, 0x2, R5.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0300*/                   SHF.R.S32.HI R8, RZ, 0x1f, R5.reuse ;
        /*0310*/                   SHF.R.S32.HI R21, RZ, 0x1f, R4 ;
        /*0320*/                   IADD3 R10, P0, P1, R4, UR4, R5.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0330*/                   IMAD R5, R18, 0x3, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0340*/                   IADD3.X R9, PT, PT, R21, UR5, R8, P0, P1 ;
        /*0350*/                   IADD3 R8, P0, PT, R109, R10, RZ ;
        /*0360*/                   IMAD.X R9, RZ, RZ, R9, P0 ;
        /*0370*/                   IADD3 R16, P0, PT, R8, R18, RZ ;
        /*0380*/                   LEA.HI.X.SX32 R17, R18, R9, 0x1, P0 ;
        /*0390*/                   IADD3 R24, P0, P1, R4.reuse, UR4, R3.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03a0*/                   LDG.E.128 R8, desc[UR6][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03b0*/                   SHF.R.S32.HI R18, RZ, 0x1f, R3 ;
        /*03c0*/                   IADD3 R22, P2, P3, R4, UR4, R5.reuse ;
        /*03d0*/                   SHF.R.S32.HI R5, RZ, 0x1f, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*03e0*/                   LOP3.LUT R38, R7, 0x20, R112, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03f0*/                   IADD3.X R3, PT, PT, R21, UR5, R18, P0, P1 ;
        /*0400*/                   IADD3 R24, P0, PT, R109, R24, RZ ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0410*/                   IMAD.HI.U32 R4, R38, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0420*/                   IADD3.X R21, PT, PT, R21, UR5, R5, P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0430*/                   LDG.E.128 R16, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0440*/                   IMNMX R111, R2, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0450*/                   IMAD.HI.U32 R5, R36, -0xf0f0f0f, RZ ;
        /*0460*/                   SHF.R.U32.HI R37, RZ, 0x8, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0470*/                   IMAD.X R25, RZ, RZ, R3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0480*/                   IMAD R3, R20, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0490*/                   IADD3 R20, P3, PT, R109, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04a0*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*04b0*/                   SHF.R.U32.HI R39, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*04c0*/                   LDG.E.128 R24, desc[UR6][R24.64] ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*04d0*/                   ISETP.GE.AND P0, PT, R12, R111, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*04e0*/                   LEA R2, P4, R3, R28, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04f0*/                   IMNMX.U32 R4, R39, 0x3c3, PT ;
        /*0500*/                   IMNMX.U32 R5, R37, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0510*/                   ISETP.LT.U32.AND P1, PT, R36, R113.reuse, !P0 ;
        /*0520*/                   ISETP.LT.U32.AND P2, PT, R38, R113, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0530*/                   IMAD.X R21, RZ, RZ, R21, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0540*/                   LEA.HI.X.SX32 R3, R3, R29, 0x2, P4 ;
        /*0550*/                   LEA R28, P4, R4.reuse, R2.reuse, 0x2 ;
        /*0560*/                   LEA R30, P3, R5, R2, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0570*/                   LDG.E.128 R20, desc[UR6][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0580*/                   LEA.HI.X R29, R4, R3, RZ, 0x2, P4 ;
        /*0590*/                   LEA.HI.X R31, R5, R3, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*05a0*/               @P1 LDG.E R45, desc[UR6][R28.64] ;
        /*05b0*/               @P2 LDG.E R47, desc[UR6][R30.64] ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05c0*/                   IMAD.SHL.U32 R4, R112, 0x20, RZ ;
        /*05d0*/                   IMAD.SHL.U32 R5, R107, 0x4, RZ ;
        /*05e0*/                   S2UR UR5, SR_CgaCtaId ;
        /*05f0*/                   LOP3.LUT R44, R4, R5, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0600*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0610*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0620*/                   IMAD R14, R37, -0x110, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0630*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0640*/                   IMAD.SHL.U32 R108, R112, 0x10, RZ ;
        /*0650*/                   IMAD.SHL.U32 R107, R107, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0660*/                   LOP3.LUT R106, R108, R107, RZ, 0x3c, !PT ;
        /*0670*/                   IADD3 R106, PT, PT, R106, UR4, RZ ;
        /*0680*/                   LOP3.LUT R105, R108, 0x240, R107, 0x96, !PT ;
        /*0690*/                   IADD3 R105, PT, PT, R105, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*06a0*/                   F2FP.F16.E4M3.UNPACK_B R28, R8.reuse ;
        /*06b0*/                   F2FP.F16.E4M3.UNPACK_B R29, R8.H1 ;
        /*06c0*/                   F2FP.F16.E4M3.UNPACK_B R30, R9.reuse ;
        /*06d0*/                   F2FP.F16.E4M3.UNPACK_B R31, R9.H1 ;
        /*06e0*/                   F2FP.F16.E4M3.UNPACK_B R32, R16 ;
        /*06f0*/                   F2FP.F16.E4M3.UNPACK_B R33, R16.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0700*/                   IMAD R16, R39, -0x110, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0710*/                   F2FP.F16.E4M3.UNPACK_B R38, R19.reuse ;
        /*0720*/                   F2FP.F16.E4M3.UNPACK_B R39, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0730*/                   IMAD R19, R16, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0740*/                   F2FP.F16.E4M3.UNPACK_B R34, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0750*/                   IMAD R5, R14, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0760*/                   F2FP.F16.E4M3.UNPACK_B R35, R17.H1 ;
        /*0770*/                   F2FP.F16.E4M3.UNPACK_B R8, R10 ;
        /*0780*/                   F2FP.F16.E4M3.UNPACK_B R9, R10.H1 ;
        /*0790*/                   F2FP.F16.E4M3.UNPACK_B R10, R11.reuse ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*07a0*/                   STS.128 [R44+UR4+0x2000], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07b0*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
        /*07c0*/                   F2FP.F16.E4M3.UNPACK_B R40, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*07d0*/                   STS.128 [R44+UR4+0x2010], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07e0*/                   F2FP.F16.E4M3.UNPACK_B R41, R24.H1 ;
        /*07f0*/                   F2FP.F16.E4M3.UNPACK_B R42, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0800*/                   IMAD.WIDE R14, R45, R4, RZ ;
        /*0810*/                   IMAD.WIDE R16, R47, R4, RZ ;
        /*0820*/                   SHF.R.S32.HI R29, RZ, 0x1f, R19 ;
        /*0830*/                   SHF.R.S32.HI R31, RZ, 0x1f, R5 ;
        /*0840*/                   IADD3 R19, P1, P2, R19, UR8, R14 ;
        /*0850*/                   IADD3 R5, P3, P4, R5, UR8, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0860*/                   F2FP.F16.E4M3.UNPACK_B R8, R20.reuse ;
        /*0870*/                   F2FP.F16.E4M3.UNPACK_B R9, R20.H1 ;
        /*0880*/                   F2FP.F16.E4M3.UNPACK_B R10, R21.reuse ;
        /*0890*/                   F2FP.F16.E4M3.UNPACK_B R11, R21.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08a0*/                   IADD3.X R14, PT, PT, R29, UR9, R15, P1, P2 ;
        /*08b0*/                   IADD3.X R16, PT, PT, R31, UR9, R17, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*08c0*/                   F2FP.F16.E4M3.UNPACK_B R43, R25.H1 ;
        /*08d0*/                   F2FP.F16.E4M3.UNPACK_B R24, R26 ;
        /*08e0*/                   F2FP.F16.E4M3.UNPACK_B R25, R26.H1 ;
        /*08f0*/                   F2FP.F16.E4M3.UNPACK_B R20, R22.reuse ;
        /*0900*/                   F2FP.F16.E4M3.UNPACK_B R21, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0910*/                   STS.128 [R44+UR4+0x2c00], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0920*/                   F2FP.F16.E4M3.UNPACK_B R26, R27 ;
        /*0930*/                   F2FP.F16.E4M3.UNPACK_B R22, R23 ;
        /*0940*/                   F2FP.F16.E4M3.UNPACK_B R36, R18 ;
        /*0950*/                   F2FP.F16.E4M3.UNPACK_B R37, R18.H1 ;
        /*0960*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*0970*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0980*/                   STS.128 [R44+UR4+0x2400], R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0990*/                   IMAD.MOV.U32 R8, RZ, RZ, R19 ;
        /*09a0*/                   IMAD.MOV.U32 R9, RZ, RZ, R14 ;
        /*09b0*/                   IMAD.MOV.U32 R10, RZ, RZ, R5 ;
        /*09c0*/                   IMAD.MOV.U32 R11, RZ, RZ, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*09d0*/                   STS.128 [R44+UR4+0x2410], R36 ;
        /*09e0*/                   STS.128 [R44+UR4+0x2800], R40 ;
        /*09f0*/                   STS.128 [R44+UR4+0x2810], R24 ;
        /*0a00*/                   STS.128 [R44+UR4+0x2c10], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a10*/                   STS.128 [R108+UR4+0x3000], R8 ;
        /*0a20*/                   NOP ;
        /*0a30*/                   LDS.128 R40, [R107+UR4+0x3000] ;
        /*0a40*/                   LDS.128 R36, [R107+UR4+0x3080] ;
        /*0a50*/                   LDS.128 R32, [R107+UR4+0x3100] ;
        /*0a60*/                   LDS.128 R28, [R107+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0a70*/                   LOP3.LUT R14, R110, R7, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a80*/                   LOP3.LUT R8, R7.reuse, 0x18, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a90*/                   LDS.128 R24, [R107+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0aa0*/                   LOP3.LUT R16, R7.reuse, 0x8, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ab0*/                   ISETP.GE.U32.AND P2, PT, R14, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ac0*/                   LDS.128 R20, [R107+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ad0*/                   SEL R5, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ae0*/                   LOP3.LUT R18, R7, 0x10, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0af0*/                   ISETP.GE.U32.AND P3, PT, R8, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b00*/                   LOP3.LUT R8, R7, 0x28, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b10*/                   ISETP.GE.U32.AND P1, PT, R16, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b20*/                   SEL R9, R5, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b30*/                   ISETP.GE.U32.AND P5, PT, R18, R113.reuse, PT ;
        /*0b40*/                   ISETP.GE.U32.AND P2, PT, R8, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b50*/                   LDS.128 R16, [R107+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b60*/                   ISETP.NE.U32.AND P4, PT, R9, RZ, PT ;
        /*0b70*/                   SEL R8, R5, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b80*/                   IADD3 R14, P6, PT, R109, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b90*/                   SEL R9, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ba0*/                   IADD3 R36, P5, PT, R109, R36, RZ ;
        /*0bb0*/                   IMAD.X R15, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bc0*/                   ISETP.NE.U32.AND P1, PT, R8, RZ, PT ;
        /*0bd0*/                   ISETP.NE.U32.AND P6, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0be0*/                   IMAD.X R37, RZ, RZ, R37, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0bf0*/                   LOP3.LUT R10, R7, 0x20, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c00*/                   IADD3 R32, P5, PT, R109, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c10*/                   LOP3.LUT R40, R7, 0x30, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c20*/                   ISETP.GE.U32.AND P0, PT, R10, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c30*/                   IMAD.X R33, RZ, RZ, R33, P5 ;
        /*0c40*/                   LDS.128 R8, [R107+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c50*/              @!PT LDS RZ, [RZ] ;
        /*0c60*/              @!PT LDS RZ, [RZ] ;
        /*0c70*/              @!PT LDS RZ, [RZ] ;
        /*0c80*/                   LDGSTS.E.BYPASS.128 [R106], desc[UR6][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c90*/                   ISETP.GE.U32.AND P4, PT, R40, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ca0*/                   SEL R40, R5, RZ, !P3 ;
        /*0cb0*/                   LDGSTS.E.BYPASS.128 [R106+0x400], desc[UR6][R36.64], P1 ;
        /*0cc0*/                   LDGSTS.E.BYPASS.128 [R106+0x800], desc[UR6][R32.64], P6 ;
        /*0cd0*/                   ISETP.NE.U32.AND P1, PT, R40, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ce0*/                   IADD3 R14, P6, PT, R109.reuse, R42, RZ ;
        /*0cf0*/                   IADD3 R28, P5, PT, R109, R28, RZ ;
        /*0d00*/                   IMAD.X R15, RZ, RZ, R43, P6 ;
        /*0d10*/                   IADD3 R36, P6, PT, R109, R38, RZ ;
        /*0d20*/                   IMAD.X R29, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d30*/                   LOP3.LUT R44, R7, 0x38, R110, 0xfe, !PT ;
        /*0d40*/                   LOP3.LUT R40, R110, 0x4, R7, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d50*/                   IMAD.X R37, RZ, RZ, R39, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d60*/                   SEL R33, R5, RZ, !P4 ;
        /*0d70*/                   LDGSTS.E.BYPASS.128 [R106+0xc00], desc[UR6][R28.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d80*/                   IADD3 R32, P6, PT, R109, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d90*/                   SEL R41, R5, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0da0*/                   ISETP.GE.U32.AND P3, PT, R44, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0db0*/                   SEL R38, R5, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0dc0*/                   ISETP.GE.U32.AND P5, PT, R40, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0dd0*/                   ISETP.NE.U32.AND P1, PT, R33, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0de0*/                   IMAD.X R33, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0df0*/                   ISETP.NE.U32.AND P2, PT, R41, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e00*/                   IADD3 R30, P6, PT, R109, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e10*/                   ISETP.NE.U32.AND P4, PT, R38, RZ, PT ;
        /*0e20*/                   SEL R35, R5.reuse, RZ, !P3 ;
        /*0e30*/                   SEL R29, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e40*/                   IMAD.X R31, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e50*/                   ISETP.NE.U32.AND P3, PT, R35, RZ, PT ;
        /*0e60*/                   ISETP.NE.U32.AND P6, PT, R29, RZ, PT ;
        /*0e70*/                   LDGSTS.E.BYPASS.128 [R106+0x1000], desc[UR6][R14.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e80*/                   IADD3 R24, P5, PT, R109, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0e90*/                   LOP3.LUT R28, R7.reuse, 0x1c, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ea0*/                   LDGSTS.E.BYPASS.128 [R106+0x1400], desc[UR6][R36.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0eb0*/                   LOP3.LUT R40, R7.reuse, 0xc, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ec0*/                   IMAD.X R25, RZ, RZ, R25, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ed0*/                   ISETP.GE.U32.AND P4, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ee0*/                   LDGSTS.E.BYPASS.128 [R106+0x1800], desc[UR6][R32.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ef0*/                   ISETP.GE.U32.AND P0, PT, R40, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f00*/                   LOP3.LUT R28, R7.reuse, 0x24, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f10*/                   LDGSTS.E.BYPASS.128 [R106+0x1c00], desc[UR6][R30.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f20*/                   LOP3.LUT R34, R7, 0x14, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f30*/                   IADD3 R14, P5, PT, R109, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f40*/                   LDGSTS.E.BYPASS.128 [R105], desc[UR6][R24.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f50*/                   ISETP.GE.U32.AND P1, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f60*/                   SEL R29, R5, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f70*/                   IADD3 R16, P6, PT, R109, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f80*/                   LOP3.LUT R28, R7.reuse, 0x34, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f90*/                   IMAD.X R15, RZ, RZ, R17, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0fa0*/                   ISETP.GE.U32.AND P2, PT, R34, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fb0*/                   IMAD.X R17, RZ, RZ, R21, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0fc0*/                   LOP3.LUT R34, R7, 0x2c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fd0*/                   SEL R24, R5, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fe0*/                   IADD3 R8, P5, PT, R109, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ff0*/                   ISETP.NE.U32.AND P4, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1000*/                   ISETP.GE.U32.AND P0, PT, R28, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1010*/                   LOP3.LUT R30, R7, 0x3c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1020*/                   SEL R28, R5, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1030*/                   IADD3 R18, P6, PT, R109.reuse, R18, RZ ;
        /*1040*/                   IADD3 R20, P2, PT, R109, R26, RZ ;
        /*1050*/                   IMAD.X R9, RZ, RZ, R9, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1060*/                   ISETP.GE.U32.AND P3, PT, R34, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1070*/                   SEL R25, R5, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1080*/                   IMAD.X R19, RZ, RZ, R19, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1090*/                   ISETP.GE.U32.AND P5, PT, R30, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10a0*/                   LDGSTS.E.BYPASS.128 [R105+0x400], desc[UR6][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*10b0*/                   IADD3 R10, P1, PT, R109, R10, RZ ;
        /*10c0*/                   IMAD.X R21, RZ, RZ, R27, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10d0*/                   SEL R26, R5, RZ, !P3 ;
        /*10e0*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*10f0*/                   ISETP.NE.U32.AND P2, PT, R28, RZ, PT ;
        /*1100*/                   SEL R24, R5.reuse, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1110*/                   IMAD.X R11, RZ, RZ, R11, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1120*/                   SEL R5, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1130*/                   IADD3 R22, P0, PT, R109, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1140*/                   ISETP.NE.U32.AND P3, PT, R25, RZ, PT ;
        /*1150*/                   ISETP.NE.U32.AND P1, PT, R26, RZ, PT ;
        /*1160*/                   ISETP.NE.U32.AND P5, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1170*/                   IMAD.X R23, RZ, RZ, R23, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1180*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
        /*1190*/                   LDGSTS.E.BYPASS.128 [R105+0x800], desc[UR6][R8.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11a0*/                   ISETP.GE.AND P0, PT, R12, R111, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*11b0*/                   LDGSTS.E.BYPASS.128 [R105+0xc00], desc[UR6][R16.64], P6 ;
        /*11c0*/                   LDGSTS.E.BYPASS.128 [R105+0x1000], desc[UR6][R20.64], P3 ;
        /*11d0*/                   LDGSTS.E.BYPASS.128 [R105+0x1400], desc[UR6][R18.64], P1 ;
        /*11e0*/                   LDGSTS.E.BYPASS.128 [R105+0x1800], desc[UR6][R10.64], P5 ;
        /*11f0*/                   LDGSTS.E.BYPASS.128 [R105+0x1c00], desc[UR6][R22.64], P4 ;
        /*1200*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1210*/               @P0 BRA `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1220*/                   LOP3.LUT R104, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1230*/                   IMAD.WIDE.U32 R8, R12, 0x100, RZ ;
        /*1240*/                   LOP3.LUT R5, R0, 0x10, RZ, 0xc0, !PT ;
        /*1250*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
        /*1260*/                   SHF.R.S32.HI R4, RZ, 0x1f, R4 ;
        /*1270*/                   IMAD.WIDE.U32 R10, R104, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1280*/                   IADD3 R103, PT, PT, R111, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1290*/                   LDCU UR5, c[0x0][0x3bc] ;
        /*12a0*/                   IMAD.IADD R15, R6, 0x1, R13 ;
        /*12b0*/                   LOP3.LUT R116, R8, R10, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*12c0*/                   IMAD.SHL.U32 R6, R0.reuse, 0x20, RZ ;
        /*12d0*/                   SHF.R.S32.HI R10, RZ, 0x3, R0.reuse ;
        /*12e0*/                   IMAD.SHL.U32 R13, R0, 0x4, RZ ;
        /*12f0*/                   SHF.R.S32.HI R8, RZ, 0x2, R0 ;
        /*1300*/                   SGXT R10, R10, 0x1 ;
        /*1310*/                   SGXT R8, R8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1320*/                   LOP3.LUT R117, R9, R11, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1330*/                   IMAD.SHL.U32 R11, R5, 0x2, RZ ;
        /*1340*/                   LOP3.LUT R5, R10, 0x108, RZ, 0xc0, !PT ;
        /*1350*/                   LOP3.LUT R9, R0, 0x8, RZ, 0xc0, !PT ;
        /*1360*/                   LOP3.LUT R14, R6, 0x20, RZ, 0xc0, !PT ;
        /*1370*/                   LOP3.LUT R10, R8, 0x240, RZ, 0xc0, !PT ;
        /*1380*/                   LOP3.LUT R94, R11, 0xa0, R8, 0x78, !PT ;
        /*1390*/                   IMAD R9, R9, 0x2, R14 ;
        /*13a0*/                   LOP3.LUT R5, R5, 0x40, R6, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13b0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13c0*/                   LOP3.LUT R10, R10, 0x48, R13, 0x78, !PT ;
        /*13d0*/                   LOP3.LUT R94, R5, R94, RZ, 0xfc, !PT ;
        /*13e0*/                   IMAD.SHL.U32 R5, R0, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13f0*/                   IADD3 R116, P0, PT, R116, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1400*/                   IMAD.IADD R90, R9, 0x1, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1410*/                   IADD3 R14, PT, PT, R15, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1420*/                   IMAD.SHL.U32 R10, R104, 0x80, RZ ;
        /*1430*/                   LOP3.LUT R11, R5, 0x700, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1440*/                   IADD3.X R117, PT, PT, R117, UR9, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1450*/                   LOP3.LUT R13, R10, R109, RZ, 0xfc, !PT ;
        /*1460*/                   IMAD R98, R104, 0x8, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1470*/                   IADD3 R9, P0, PT, R7, 0x40, RZ ;
        /*1480*/                   IMAD R10, R15, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1490*/                   LOP3.LUT R102, R13, 0x10, R0, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*14a0*/                   IMAD R11, R14, UR5, RZ ;
        /*14b0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R114 ;
        /*14c0*/                   SHF.R.S32.HI R8, RZ, 0x1f, R115 ;
        /*14d0*/                   LEA.HI.X R5, R12, RZ, RZ, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*14e0*/                   LOP3.LUT R97, R98.reuse, 0x20, RZ, 0x3c, !PT ;
        /*14f0*/                   LOP3.LUT R96, R98.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1500*/                   LOP3.LUT R95, R98, 0x60, RZ, 0x3c, !PT ;
        /*1510*/                   LOP3.LUT R101, R102.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1520*/                   LOP3.LUT R100, R102, 0x40, RZ, 0x3c, !PT ;
        /*1530*/                   LOP3.LUT R99, R102, 0x60, RZ, 0x3c, !PT ;
        /*1540*/                   LOP3.LUT R93, R94.reuse, 0x8, RZ, 0x3c, !PT ;
        /*1550*/                   LOP3.LUT R92, R94.reuse, 0x240, RZ, 0x3c, !PT ;
        /*1560*/                   LOP3.LUT R91, R94, 0x248, RZ, 0x3c, !PT ;
        /*1570*/                   LOP3.LUT R89, R90.reuse, 0xa0, RZ, 0x3c, !PT ;
        /*1580*/                   LOP3.LUT R88, R90, 0x108, RZ, 0x3c, !PT ;
        /*1590*/                   LOP3.LUT R13, R90, 0x1a8, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*15a0*/                   LEA R17, P1, R104, R9, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*15b0*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*15c0*/                   IADD3 R14, P0, PT, R9, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*15d0*/                   WARPSYNC.ALL ;
        /*15e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*15f0*/                   ISETP.GE.U32.AND P6, PT, R14, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1600*/                   IMAD.X R20, RZ, RZ, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1610*/                   IADD3.X R15, PT, PT, R5, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1620*/                   IADD3 R14, P5, PT, R17, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*1630*/                   ISETP.GE.U32.AND.EX P6, PT, R15, RZ, PT, P6 ;
        /*1640*/                   ISETP.LT.U32.AND P0, PT, R14, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1650*/                   IADD3 R15, P3, PT, R17.reuse, -0x3f, RZ ;
        /*1660*/                   IADD3.X R19, PT, PT, R20, -0x1, RZ, P5, !PT ;
        /*1670*/                   ISETP.LT.U32.AND P2, PT, R14, R114, PT ;
        /*1680*/                   IADD3 R16, P1, PT, R17, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1690*/                   IADD3 R14, P4, PT, R17, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*16a0*/                   IADD3.X R18, PT, PT, R20, -0x1, RZ, P3, !PT ;
        /*16b0*/                   ISETP.LT.AND.EX P0, PT, R19, R8, !P6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16c0*/                   LDSM.16.M88.4 R68, [R102+UR4+0x800] ;
        /*16d0*/                   ISETP.LT.U32.AND P5, PT, R15.reuse, R115, PT ;
        /*16e0*/                   ISETP.LT.U32.AND P3, PT, R15, R114, PT ;
        /*16f0*/                   LDSM.16.M88.4 R36, [R102+UR4] ;
        /*1700*/                   ISETP.LT.AND.EX P2, PT, R19, R7, !P6, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1710*/                   IADD3.X R17, PT, PT, R20.reuse, -0x1, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1720*/                   LDSM.16.M88.4 R64, [R102+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1730*/                   IADD3.X R15, PT, PT, R20, -0x1, RZ, P4, !PT ;
        /*1740*/                   ISETP.LT.U32.AND P4, PT, R16.reuse, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1750*/                   LDSM.16.M88.4 R60, [R102+UR4+0x1800] ;
        /*1760*/                   ISETP.LT.U32.AND P1, PT, R16, R114, PT ;
        /*1770*/                   P2R R16, PR, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1780*/                   LDS.64 R76, [R97+UR4+0x2800] ;
        /*1790*/                   P2R R118, PR, RZ, 0x4 ;
        /*17a0*/                   ISETP.LT.U32.AND P0, PT, R14.reuse, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17b0*/                   LDSM.16.M88.4 R32, [R101+UR4] ;
        /*17c0*/                   ISETP.LT.U32.AND P2, PT, R14, R114, PT ;
        /*17d0*/                   ISETP.LT.AND.EX P5, PT, R18.reuse, R8.reuse, !P6, P5 ;
        /*17e0*/                   LDSM.16.M88.4 R52, [R101+UR4+0x1000] ;
        /*17f0*/                   ISETP.LT.AND.EX P3, PT, R18, R7.reuse, !P6, P3 ;
        /*1800*/                   ISETP.LT.AND.EX P4, PT, R17.reuse, R8, !P6, P4 ;
        /*1810*/                   ISETP.LT.AND.EX P1, PT, R17, R7, !P6, P1 ;
        /*1820*/                   ISETP.LT.AND.EX P0, PT, R15.reuse, R8, !P6, P0 ;
        /*1830*/                   ISETP.LT.AND.EX P6, PT, R15, R7, !P6, P2 ;
        /*1840*/                   ISETP.NE.AND P2, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1850*/                   LDS.64 R14, [R98+UR4+0x2000] ;
        /*1860*/                   LDS.64 R16, [R97+UR4+0x2000] ;
        /*1870*/                   F2FP.F16.E4M3.UNPACK_B R44, R68 ;
        /*1880*/                   F2FP.F16.E4M3.UNPACK_B R45, R69 ;
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R46, R70 ;
        /*18a0*/                   F2FP.F16.E4M3.UNPACK_B R47, R71 ;
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R68, R68.H1 ;
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R69, R69.H1 ;
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R70, R70.H1 ;
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R71, R71.H1 ;
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R20, R36 ;
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R21, R37 ;
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R22, R38 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R23, R39 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R40, R64 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R41, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1990*/                   IMAD.MOV.U32 R18, RZ, RZ, R14.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R42, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19b0*/                   IMAD.MOV.U32 R24, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R43, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19d0*/                   IMAD.MOV.U32 R19, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R26, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19f0*/                   IMAD.MOV.U32 R25, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R27, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a10*/                   IMAD.MOV.U32 R73, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R64, R64.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a30*/                   IMAD.MOV.U32 R49, RZ, RZ, R16 ;
        /*1a40*/                   HMMA.16816.F32 R56, R44, R18, RZ ;
        /*1a50*/                   IMAD.MOV.U32 R18, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a60*/                   F2FP.F16.E4M3.UNPACK_B R65, R65.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a70*/                   IMAD.MOV.U32 R19, RZ, RZ, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a80*/                   F2FP.F16.E4M3.UNPACK_B R66, R66.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a90*/                   IMAD.MOV.U32 R72, RZ, RZ, R14.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1aa0*/                   F2FP.F16.E4M3.UNPACK_B R67, R67.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ab0*/                   IMAD.MOV.U32 R48, RZ, RZ, R14 ;
        /*1ac0*/                   HMMA.16816.F32 R28, R20, R24, RZ ;
        /*1ad0*/                   IMAD.MOV.U32 R24, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ae0*/                   F2FP.F16.E4M3.UNPACK_B R62, R62.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1af0*/                   IMAD.MOV.U32 R25, RZ, RZ, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b00*/                   F2FP.F16.E4M3.UNPACK_B R63, R63.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b10*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b20*/                   F2FP.F16.E4M3.UNPACK_B R84, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b30*/                   IMAD.MOV.U32 R15, RZ, RZ, R76 ;
        /*1b40*/                   HMMA.16816.F32 R72, R40, R72, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b50*/                   F2FP.F16.E4M3.UNPACK_B R85, R33 ;
        /*1b60*/                   F2FP.F16.E4M3.UNPACK_B R86, R34 ;
        /*1b70*/                   F2FP.F16.E4M3.UNPACK_B R87, R35 ;
        /*1b80*/                   F2FP.F16.E4M3.UNPACK_B R78, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b90*/                   HMMA.16816.F32 R56, R68, R18, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ba0*/                   LDS.64 R18, [R98+UR4+0x2800] ;
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R79, R55 ;
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1be0*/                   HMMA.16816.F32 R28, R36, R24, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R24, R60.reuse ;
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R25, R61.reuse ;
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R60, R60.H1 ;
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R61, R61.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c30*/                   HMMA.16816.F32 R72, R64, R16, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c80*/                   HMMA.16816.F32 R48, R24, R48, RZ ;
        /*1c90*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*1ca0*/                   IMAD.MOV.U32 R76, RZ, RZ, R19 ;
        /*1cb0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1cc0*/                   HMMA.16816.F32 R48, R60, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cd0*/                   LDS.64 R16, [R95+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ce0*/                   HMMA.16816.F32 R20, R20, R14.reuse, RZ ;
        /*1cf0*/                   HMMA.16816.F32 R40, R40, R14.reuse, RZ ;
        /*1d00*/                   HMMA.16816.F32 R44, R44, R14.reuse, RZ ;
        /*1d10*/                   HMMA.16816.F32 R24, R24, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d20*/                   LDS.64 R14, [R96+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d30*/                   HMMA.16816.F32 R36, R36, R76, R20 ;
        /*1d40*/                   LDSM.16.M88.4 R20, [R101+UR4+0x800] ;
        /*1d50*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*1d60*/                   HMMA.16816.F32 R64, R64, R76.reuse, R40 ;
        /*1d70*/                   LDSM.16.M88.4 R40, [R101+UR4+0x1800] ;
        /*1d80*/                   HMMA.16816.F32 R68, R68, R76.reuse, R44 ;
        /*1d90*/                   HMMA.16816.F32 R60, R60, R76, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1da0*/                   F2FP.F16.E4M3.UNPACK_B R76, R52 ;
        /*1db0*/                   LDS.64 R24, [R95+UR4+0x2800] ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R77, R53 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
        /*1de0*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1df0*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
        /*1e00*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
        /*1e10*/                   HMMA.16816.F32 R28, R84, R18.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e20*/                   F2FP.F16.E4M3.UNPACK_B R80, R20 ;
        /*1e30*/                   F2FP.F16.E4M3.UNPACK_B R81, R21 ;
        /*1e40*/                   F2FP.F16.E4M3.UNPACK_B R82, R22 ;
        /*1e50*/                   F2FP.F16.E4M3.UNPACK_B R83, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e60*/                   HMMA.16816.F32 R72, R76, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e70*/                   F2FP.F16.E4M3.UNPACK_B R44, R40 ;
        /*1e80*/                   F2FP.F16.E4M3.UNPACK_B R45, R41 ;
        /*1e90*/                   F2FP.F16.E4M3.UNPACK_B R46, R42 ;
        /*1ea0*/                   F2FP.F16.E4M3.UNPACK_B R47, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1eb0*/                   HMMA.16816.F32 R56, R80, R18.reuse, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ec0*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1ed0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1ee0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1ef0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f00*/                   HMMA.16816.F32 R48, R44, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f10*/                   LDS.64 R18, [R96+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f20*/                   IMAD.MOV.U32 R15, RZ, RZ, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f30*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1f50*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f60*/                   HMMA.16816.F32 R28, R32, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f70*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f80*/                   HMMA.16816.F32 R56, R20, R16.reuse, R56 ;
        /*1f90*/                   HMMA.16816.F32 R72, R52, R16.reuse, R72 ;
        /*1fa0*/                   HMMA.16816.F32 R48, R40, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fb0*/                   LDS.64 R16, [R97+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1fc0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*1fd0*/                   IMAD.MOV.U32 R24, RZ, RZ, R19 ;
        /*1fe0*/                   HMMA.16816.F32 R36, R84, R14.reuse, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ff0*/                   LDS.64 R84, [R97+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2000*/                   HMMA.16816.F32 R68, R80, R14.reuse, R68 ;
        /*2010*/                   LDSM.16.M88.4 R80, [R100+UR4+0x1000] ;
        /*2020*/                   HMMA.16816.F32 R64, R76, R14.reuse, R64 ;
        /*2030*/                   LDSM.16.M88.4 R76, [R100+UR4+0x1800] ;
        /*2040*/                   HMMA.16816.F32 R60, R44, R14, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2050*/                   LDS.64 R14, [R98+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2060*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*2070*/                   LDSM.16.M88.4 R44, [R100+UR4] ;
        /*2080*/                   HMMA.16816.F32 R32, R32, R24.reuse, R36 ;
        /*2090*/                   LDSM.16.M88.4 R36, [R100+UR4+0x800] ;
        /*20a0*/                   HMMA.16816.F32 R52, R52, R24.reuse, R64 ;
        /*20b0*/                   HMMA.16816.F32 R20, R20, R24.reuse, R68 ;
        /*20c0*/                   HMMA.16816.F32 R40, R40, R24, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20d0*/                   F2FP.F16.E4M3.UNPACK_B R60, R80 ;
        /*20e0*/                   F2FP.F16.E4M3.UNPACK_B R61, R81 ;
        /*20f0*/                   F2FP.F16.E4M3.UNPACK_B R62, R82 ;
        /*2100*/                   F2FP.F16.E4M3.UNPACK_B R63, R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2110*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2120*/                   F2FP.F16.E4M3.UNPACK_B R80, R80.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2130*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2140*/                   F2FP.F16.E4M3.UNPACK_B R81, R81.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2150*/                   IMAD.MOV.U32 R15, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2160*/                   F2FP.F16.E4M3.UNPACK_B R68, R44 ;
        /*2170*/                   F2FP.F16.E4M3.UNPACK_B R69, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2180*/                   HMMA.16816.F32 R72, R60, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2190*/                   F2FP.F16.E4M3.UNPACK_B R64, R36 ;
        /*21a0*/                   F2FP.F16.E4M3.UNPACK_B R65, R37 ;
        /*21b0*/                   F2FP.F16.E4M3.UNPACK_B R66, R38 ;
        /*21c0*/                   F2FP.F16.E4M3.UNPACK_B R67, R39 ;
        /*21d0*/                   F2FP.F16.E4M3.UNPACK_B R70, R46 ;
        /*21e0*/                   F2FP.F16.E4M3.UNPACK_B R71, R47 ;
        /*21f0*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2200*/                   HMMA.16816.F32 R24, R64, R18.reuse, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2210*/                   F2FP.F16.E4M3.UNPACK_B R56, R76 ;
        /*2220*/                   F2FP.F16.E4M3.UNPACK_B R57, R77 ;
        /*2230*/                   F2FP.F16.E4M3.UNPACK_B R58, R78 ;
        /*2240*/                   F2FP.F16.E4M3.UNPACK_B R59, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2250*/                   HMMA.16816.F32 R28, R68, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2260*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*2270*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*2280*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*2290*/                   F2FP.F16.E4M3.UNPACK_B R76, R76.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*22a0*/                   HMMA.16816.F32 R48, R56, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*22b0*/                   LDS.64 R18, [R98+UR4+0x2880] ;
        /*22c0*/                   F2FP.F16.E4M3.UNPACK_B R77, R77.H1 ;
        /*22d0*/                   F2FP.F16.E4M3.UNPACK_B R78, R78.H1 ;
        /*22e0*/                   F2FP.F16.E4M3.UNPACK_B R79, R79.H1 ;
        /*22f0*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2300*/                   HMMA.16816.F32 R24, R36, R16, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2310*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
        /*2320*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*2330*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*2340*/                   F2FP.F16.E4M3.UNPACK_B R82, R82.H1 ;
        /*2350*/                   F2FP.F16.E4M3.UNPACK_B R83, R83.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2360*/                   HMMA.16816.F32 R48, R76, R16.reuse, R48 ;
        /*2370*/                   HMMA.16816.F32 R28, R44, R16.reuse, R28 ;
        /*2380*/                   HMMA.16816.F32 R72, R80, R16, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2390*/                   LDS.64 R16, [R95+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*23a0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*23b0*/                   IMAD.MOV.U32 R84, RZ, RZ, R19 ;
        /*23c0*/                   HMMA.16816.F32 R32, R68, R14.reuse, R32 ;
        /*23d0*/                   HMMA.16816.F32 R20, R64, R14.reuse, R20 ;
        /*23e0*/                   HMMA.16816.F32 R56, R56, R14.reuse, R40 ;
        /*23f0*/                   LDSM.16.M88.4 R40, [R99+UR4] ;
        /*2400*/                   HMMA.16816.F32 R52, R60, R14, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2410*/                   LDS.64 R14, [R96+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2420*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*2430*/                   HMMA.16816.F32 R32, R44, R84.reuse, R32 ;
        /*2440*/                   LDSM.16.M88.4 R44, [R99+UR4+0x800] ;
        /*2450*/                   HMMA.16816.F32 R36, R36, R84.reuse, R20 ;
        /*2460*/                   LDSM.16.M88.4 R20, [R99+UR4+0x1000] ;
        /*2470*/                   HMMA.16816.F32 R76, R76, R84.reuse, R56 ;
        /*2480*/                   LDSM.16.M88.4 R56, [R99+UR4+0x1800] ;
        /*2490*/                   HMMA.16816.F32 R52, R80, R84, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*24a0*/                   F2FP.F16.E4M3.UNPACK_B R60, R40 ;
        /*24b0*/                   LDS.64 R84, [R95+UR4+0x2880] ;
        /*24c0*/                   F2FP.F16.E4M3.UNPACK_B R61, R41 ;
        /*24d0*/                   F2FP.F16.E4M3.UNPACK_B R62, R42 ;
        /*24e0*/                   F2FP.F16.E4M3.UNPACK_B R63, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*24f0*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2500*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2510*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2520*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*2530*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2540*/                   HMMA.16816.F32 R28, R60, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2550*/                   F2FP.F16.E4M3.UNPACK_B R64, R44 ;
        /*2560*/                   F2FP.F16.E4M3.UNPACK_B R65, R45 ;
        /*2570*/                   F2FP.F16.E4M3.UNPACK_B R66, R46 ;
        /*2580*/                   F2FP.F16.E4M3.UNPACK_B R67, R47 ;
        /*2590*/                   F2FP.F16.E4M3.UNPACK_B R68, R20 ;
        /*25a0*/                   F2FP.F16.E4M3.UNPACK_B R69, R21 ;
        /*25b0*/                   F2FP.F16.E4M3.UNPACK_B R70, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25c0*/                   HMMA.16816.F32 R24, R64, R18, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*25d0*/                   F2FP.F16.E4M3.UNPACK_B R71, R23 ;
        /*25e0*/                   F2FP.F16.E4M3.UNPACK_B R80, R56 ;
        /*25f0*/                   F2FP.F16.E4M3.UNPACK_B R81, R57 ;
        /*2600*/                   F2FP.F16.E4M3.UNPACK_B R82, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2610*/                   HMMA.16816.F32 R72, R68, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2620*/                   F2FP.F16.E4M3.UNPACK_B R83, R59 ;
        /*2630*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2640*/                   IMAD.MOV.U32 R15, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2650*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*2660*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2670*/                   HMMA.16816.F32 R48, R80, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2680*/                   LDS.64 R18, [R96+UR4+0x2880] ;
        /*2690*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*26a0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*26b0*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*26c0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*26d0*/                   HMMA.16816.F32 R28, R40, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26e0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*26f0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*2700*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*2710*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2720*/                   HMMA.16816.F32 R24, R44, R16, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2730*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
        /*2740*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2750*/                   HMMA.16816.F32 R72, R20, R16.reuse, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2760*/                   FMNMX R28, RZ, R28, !PT ;
        /*2770*/                   FMNMX R29, RZ, R29, !PT ;
        /*2780*/                   FMNMX R30, RZ, R30, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2790*/                   HMMA.16816.F32 R48, R56, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*27a0*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27b0*/                   FADD R28, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*27c0*/                   FMNMX R24, RZ, R24, !PT ;
        /*27d0*/                   FMNMX R25, RZ, R25, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27e0*/                   FADD R30, R30, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*27f0*/                   FMNMX R26, RZ, R26, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2800*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2810*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2820*/                   IMAD.MOV.U32 R84, RZ, RZ, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2830*/                   FMNMX R72, RZ, R72, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2840*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2850*/                   FMNMX R73, RZ, R73, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2860*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2870*/                   HMMA.16816.F32 R32, R60, R14.reuse, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2880*/                   FMNMX R74, RZ, R74, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2890*/                   SHFL.BFLY PT, R17, R28, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28a0*/                   FMNMX R75, RZ, R75, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*28b0*/                   FADD R72, R72, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28c0*/                   FMNMX R49, RZ, R49, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*28d0*/                   SHFL.BFLY PT, R19, R30, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28e0*/                   FMNMX R16, RZ, R51, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*28f0*/                   HMMA.16816.F32 R52, R68, R14.reuse, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2900*/                   FADD R74, R74, R75 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2910*/                   SHFL.BFLY PT, R25, R24, 0x1, 0x1f ;
        /*2920*/                   SHFL.BFLY PT, R27, R26, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2930*/                   HMMA.16816.F32 R36, R64, R14.reuse, R36 ;
        /*2940*/                   HMMA.16816.F32 R76, R80, R14, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2950*/                   FMNMX R14, RZ, R48, !PT ;
        /*2960*/                   FMNMX R15, RZ, R50, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2970*/                   FADD R14, R14, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2980*/                   HMMA.16816.F32 R32, R40, R84, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2990*/                   FADD R15, R15, R16 ;
        /*29a0*/                   FADD R16, R28, R17 ;
        /*29b0*/                   FADD R24, R24, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*29c0*/                   SHFL.BFLY PT, R40, R15, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29d0*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29e0*/                   HMMA.16816.F32 R52, R20, R84, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29f0*/                   FADD R20, R30, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a00*/                   HMMA.16816.F32 R36, R44, R84.reuse, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a10*/                   FMNMX R32, RZ, R32, !PT ;
        /*2a20*/                   FMNMX R33, RZ, R33, !PT ;
        /*2a30*/                   FMNMX R34, RZ, R34, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a40*/                   HMMA.16816.F32 R76, R56, R84, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a50*/                   FMNMX R35, RZ, R35, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a60*/                   FADD R32, R32, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a70*/                   FMNMX R52, RZ, R52, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a80*/                   SHFL.BFLY PT, R33, R72, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a90*/                   FMNMX R53, RZ, R53, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2aa0*/                   FADD R34, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ab0*/                   FMNMX R54, RZ, R54, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ac0*/                   SHFL.BFLY PT, R21, R32, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ad0*/                   FMNMX R55, RZ, R55, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ae0*/                   FADD R52, R52, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2af0*/                   FMNMX R36, RZ, R36, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b00*/                   SHFL.BFLY PT, R23, R34, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b10*/                   FMNMX R37, RZ, R37, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b20*/                   FADD R54, R54, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b30*/                   FMNMX R38, RZ, R38, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b40*/                   SHFL.BFLY PT, R41, R52, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b50*/                   FMNMX R39, RZ, R39, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b60*/                   FADD R36, R36, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b70*/                   FMNMX R76, RZ, R76, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b80*/                   SHFL.BFLY PT, R35, R74, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b90*/                   FMNMX R77, RZ, R77, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ba0*/                   FADD R38, R38, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2bb0*/                   FMNMX R78, RZ, R78, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2bc0*/                   SHFL.BFLY PT, R37, R54, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2bd0*/                   FMNMX R79, RZ, R79, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2be0*/                   FADD R76, R76, R77 ;
        /*2bf0*/                   FADD R40, R15, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c00*/                   SHFL.BFLY PT, R29, R36, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c10*/                   FADD R18, R72, R33 ;
        /*2c20*/                   FADD R78, R78, R79 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c30*/                   SHFL.BFLY PT, R39, R14, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c40*/                   FADD R17, R32, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c50*/                   LOP3.LUT R32, R9, 0x1f, R0, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c60*/                   SHFL.BFLY PT, R43, R76, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c70*/                   FADD R21, R34, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c80*/                   SHFL.BFLY PT, R31, R38, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c90*/                   FADD R19, R52, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ca0*/                   SHFL.BFLY PT, R45, R78, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cb0*/                   FADD R22, R74, R35 ;
        /*2cc0*/                   FADD R23, R54, R37 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2cd0*/                   STS.64 [R94+UR4+0x3000], R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ce0*/                   FADD R25, R36, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2cf0*/                   STS.64 [R94+UR4+0x3010], R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d00*/                   FADD R28, R14, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d10*/                   STS.64 [R93+UR4+0x3000], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2d20*/                   IMAD.WIDE R14, R10, 0x4, R116 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d30*/                   FADD R29, R76, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d40*/                   STS.64 [R93+UR4+0x3010], R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2d50*/                   IMAD.HI.U32 R17, R32, -0xf0f0f0f, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d60*/                   FADD R27, R38, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d70*/                   STS.64 [R92+UR4+0x3000], R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d80*/                   FADD R41, R78, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d90*/                   STS.64 [R92+UR4+0x3010], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2da0*/                   IMAD.WIDE R20, R11, 0x4, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2db0*/                   STS.64 [R91+UR4+0x3000], R26 ;
        /*2dc0*/                   STS.64 [R91+UR4+0x3010], R40 ;
        /*2dd0*/                   NOP ;
        /*2de0*/                   LDS.64 R18, [R90+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2df0*/                   LOP3.LUT R28, R9, 0x20, R112, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2e00*/                   IMAD.MOV.U32 R27, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2e10*/                   SHF.R.U32.HI R26, RZ, 0x8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e20*/                   LDS.64 R22, [R88+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2e30*/                   IMAD.MOV.U32 R29, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2e40*/                   IMAD.HI.U32 R16, R28, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e50*/                   LDS.64 R24, [R13+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e60*/                   IMNMX.U32 R17, R26, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e70*/                   LDS.64 R30, [R89+UR4+0x3000] ;
        /*2e80*/               @P2 STG.E desc[UR6][R14.64], R18 ;
        /*2e90*/                   ISETP.NE.AND P2, PT, R118, RZ, PT ;
        /*2ea0*/               @P4 STG.E desc[UR6][R14.64+0x8], R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2eb0*/                   ISETP.GE.U32.AND P4, PT, R12, R103, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2ec0*/               @P0 STG.E desc[UR6][R14.64+0xc], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ed0*/                   ISETP.GE.U32.AND.EX P0, PT, R6, RZ, PT, P4 ;
        /*2ee0*/                   ISETP.LT.U32.AND P4, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2ef0*/               @P5 STG.E desc[UR6][R14.64+0x4], R30 ;
        /*2f00*/                   ISETP.LT.U32.AND P5, PT, R32, R113, PT ;
        /*2f10*/                   ISETP.LT.U32.AND.EX P4, PT, R5.reuse, RZ, !P0, P4 ;
        /*2f20*/               @P2 STG.E desc[UR6][R20.64], R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2f30*/                   SHF.R.U32.HI R22, RZ, 0x8, R16 ;
        /*2f40*/                   ISETP.LT.U32.AND.EX P5, PT, R5, RZ, !P0, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f50*/               @P1 STG.E desc[UR6][R20.64+0x8], R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f60*/                   IMNMX.U32 R18, R22, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2f70*/                   LEA R14, P2, R17.reuse, R2.reuse, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f80*/               @P3 STG.E desc[UR6][R20.64+0x4], R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2f90*/                   LEA R16, P1, R18.reuse, R2, 0x2 ;
        /*2fa0*/                   LEA.HI.X R15, R17, R3.reuse, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fb0*/               @P6 STG.E desc[UR6][R20.64+0xc], R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2fc0*/                   LEA.HI.X R17, R18, R3, RZ, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2fd0*/                   LDC.64 R18, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2fe0*/               @P5 LDG.E R27, desc[UR6][R14.64] ;
        /*2ff0*/               @P4 LDG.E R29, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*3000*/                   IMAD R23, R22, -0x110, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3010*/                   LOP3.LUT R36, R9.reuse, 0x8, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*3020*/                   IMAD R26, R26, -0x110, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3030*/                   LOP3.LUT R50, R9, 0x38, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*3040*/                   IMAD R23, R23, UR11, RZ ;
        /*3050*/                   IMAD R21, R26, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3060*/                   SHF.R.S32.HI R25, RZ, 0x1f, R23 ;
        /*3070*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3080*/                   SHF.R.S32.HI R24, RZ, 0x1f, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3090*/                   IMAD.WIDE.U32 R14, R27, UR10, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*30a0*/                   SHF.R.S32.HI R22, RZ, 0x1f, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30b0*/                   IMAD R24, R24, UR10, RZ ;
        /*30c0*/                   IADD3 R32, P1, PT, R21, R14, RZ ;
        /*30d0*/                   IMAD.WIDE.U32 R16, R29, UR10, R18 ;
        /*30e0*/                   SHF.R.S32.HI R19, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*30f0*/                   LOP3.LUT R14, R9, 0x10, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3100*/                   IMAD R22, R22, UR10, RZ ;
        /*3110*/                   IADD3 R34, P2, PT, R23, R16, RZ ;
        /*3120*/                   IMAD R24, R27, R4.reuse, R24 ;
        /*3130*/                   IMAD R22, R29, R4, R22 ;
        /*3140*/                   IADD3.X R33, PT, PT, R19, R15, R24, P1, !PT ;
        /*3150*/                   IADD3.X R35, PT, PT, R25, R17, R22, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3160*/                   IADD3 R52, P2, PT, R110, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3170*/                   STS.128 [R108+UR4+0x3000], R32 ;
        /*3180*/                   NOP ;
        /*3190*/                   LDS.128 R16, [R107+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*31a0*/                   IMAD.X R51, RZ, RZ, R5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31b0*/                   ISETP.GE.U32.AND P1, PT, R52, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*31c0*/                   LDS.128 R20, [R107+UR4+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31d0*/                   ISETP.GE.U32.AND P2, PT, R36, R113.reuse, PT ;
        /*31e0*/                   ISETP.GE.U32.AND.EX P3, PT, R51, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*31f0*/                   LDS.128 R24, [R107+UR4+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3200*/                   ISETP.GE.U32.AND P1, PT, R14, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3210*/                   LOP3.LUT R32, R9, 0x18, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3220*/                   LDS.128 R28, [R107+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3230*/                   SEL R14, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3240*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3250*/                   LDS.128 R36, [R107+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3260*/                   ISETP.GE.U32.AND P2, PT, R32, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3270*/                   SEL R32, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3280*/                   LDS.128 R40, [R107+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3290*/                   SEL R15, R14, RZ, !P0 ;
        /*32a0*/                   SEL R32, R32, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*32b0*/                   LDS.128 R44, [R107+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32c0*/                   ISETP.NE.U32.AND P6, PT, R15, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*32d0*/                   ISETP.GE.U32.AND.EX P1, PT, R5, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*32e0*/                   LOP3.LUT R34, R9, 0x20, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*32f0*/                   ISETP.GE.U32.AND.EX P2, PT, R5, RZ, PT, P2 ;
        /*3300*/                   ISETP.GE.U32.AND P3, PT, R34, R113, PT ;
        /*3310*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3320*/                   IADD3 R14, P4, PT, R109, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3330*/                   LOP3.LUT R16, R9, 0x28, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3340*/                   IADD3 R48, P5, PT, R109, R20, RZ ;
        /*3350*/                   IMAD.X R15, RZ, RZ, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3360*/                   ISETP.NE.U32.AND P4, PT, R32, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3370*/                   LDS.128 R32, [R107+UR4+0x3040] ;
        /*3380*/                   IMAD.X R49, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3390*/                   ISETP.GE.U32.AND P5, PT, R16, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*33a0*/                   SEL R16, RZ, 0x10, P1 ;
        /*33b0*/              @!PT LDS RZ, [RZ] ;
        /*33c0*/              @!PT LDS RZ, [RZ] ;
        /*33d0*/              @!PT LDS RZ, [RZ] ;
        /*33e0*/                   LDGSTS.E.BYPASS.128 [R106], desc[UR6][R14.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*33f0*/                   LOP3.LUT R20, R9, 0x30, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3400*/                   SEL R17, R16, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3410*/                   IADD3 R16, P6, PT, R109, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3420*/                   LDGSTS.E.BYPASS.128 [R106+0x400], desc[UR6][R48.64], P4 ;
        /*3430*/                   ISETP.NE.U32.AND P4, PT, R17, RZ, PT ;
        /*3440*/                   SEL R24, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3450*/                   IMAD.X R17, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3460*/                   ISETP.GE.U32.AND P1, PT, R20, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3470*/                   SEL R14, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3480*/                   IADD3 R20, P6, PT, R109, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3490*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34a0*/                   SEL R24, R24, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34b0*/                   IMAD.X R21, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34c0*/                   SEL R14, R14, RZ, !P0 ;
        /*34d0*/                   LDGSTS.E.BYPASS.128 [R106+0x800], desc[UR6][R16.64], P4 ;
        /*34e0*/                   SEL R15, RZ, 0x10, P3 ;
        /*34f0*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*3500*/                   ISETP.NE.U32.AND P4, PT, R14, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3510*/                   IADD3 R14, P3, PT, R109, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3520*/                   ISETP.GE.U32.AND P2, PT, R50, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3530*/                   SEL R18, R15, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3540*/                   IMAD.X R15, RZ, RZ, R19, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3550*/                   ISETP.GE.U32.AND.EX P1, PT, R5, RZ, PT, P1 ;
        /*3560*/                   ISETP.GE.U32.AND.EX P2, PT, R5, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3570*/                   LDGSTS.E.BYPASS.128 [R106+0xc00], desc[UR6][R20.64], P6 ;
        /*3580*/                   ISETP.NE.U32.AND P3, PT, R18, RZ, PT ;
        /*3590*/                   SEL R18, RZ, 0x10, P1 ;
        /*35a0*/                   LDGSTS.E.BYPASS.128 [R106+0x1000], desc[UR6][R14.64], P4 ;
        /*35b0*/                   SEL R19, RZ, 0x10, P2 ;
        /*35c0*/                   SEL R17, R18, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35d0*/                   IADD3 R16, P1, PT, R109, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35e0*/                   SEL R19, R19, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35f0*/                   IADD3 R18, P6, PT, R109, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3600*/                   ISETP.NE.U32.AND P2, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3610*/                   IMAD.X R17, RZ, RZ, R23, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3620*/                   ISETP.NE.U32.AND P1, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3630*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
        /*3640*/                   IADD3 R20, P6, PT, R109, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3650*/                   LOP3.LUT R24, R9.reuse, 0x14, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3660*/                   LDGSTS.E.BYPASS.128 [R106+0x1400], desc[UR6][R16.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3670*/                   LOP3.LUT R28, R9, 0xc, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3680*/                   IMAD.X R21, RZ, RZ, R31, P6 ;
        /*3690*/                   IADD3 R14, P6, PT, R109, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36a0*/                   ISETP.GE.U32.AND P4, PT, R24, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36b0*/                   LDGSTS.E.BYPASS.128 [R106+0x1800], desc[UR6][R18.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36c0*/                   IADD3 R24, P2, PT, R52, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36d0*/                   IMAD.X R15, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*36e0*/                   LOP3.LUT R22, R9, 0x1c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36f0*/                   LDGSTS.E.BYPASS.128 [R106+0x1c00], desc[UR6][R20.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3700*/                   ISETP.GE.U32.AND P5, PT, R28, R113.reuse, PT ;
        /*3710*/                   IMAD.X R23, RZ, RZ, R51, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3720*/                   IADD3 R16, P6, PT, R109, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3730*/                   ISETP.GE.U32.AND P3, PT, R22, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3740*/                   LOP3.LUT R22, R9, 0x24, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3750*/                   IMAD.X R17, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3760*/                   ISETP.GE.U32.AND P2, PT, R24, R113.reuse, PT ;
        /*3770*/                   ISETP.GE.U32.AND.EX P5, PT, R5, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3780*/                   IADD3 R18, P6, PT, R109, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3790*/                   LOP3.LUT R24, R9, 0x2c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37a0*/                   ISETP.GE.U32.AND P1, PT, R22, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*37b0*/                   IMAD.X R19, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37c0*/                   ISETP.GE.U32.AND.EX P2, PT, R23, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37d0*/                   SEL R22, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*37e0*/                   LOP3.LUT R26, R9, 0x34, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37f0*/                   ISETP.GE.U32.AND P5, PT, R24, R113, PT ;
        /*3800*/                   ISETP.GE.U32.AND.EX P4, PT, R5, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3810*/                   LOP3.LUT R24, R9, 0x3c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3820*/                   IADD3 R20, P6, PT, R109, R44, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3830*/                   SEL R23, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3840*/                   ISETP.GE.U32.AND P2, PT, R26, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3850*/                   IMAD.X R21, RZ, RZ, R45, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3860*/                   SEL R26, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3870*/                   ISETP.GE.U32.AND P4, PT, R24, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3880*/                   SEL R24, R22, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3890*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38a0*/                   IADD3 R22, P6, PT, R109, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38b0*/                   SEL R28, RZ, 0x10, P3 ;
        /*38c0*/                   SEL R25, R23, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38d0*/                   IMAD.X R23, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*38e0*/                   ISETP.GE.U32.AND.EX P1, PT, R5, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38f0*/                   ISETP.NE.U32.AND P3, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3900*/                   IADD3 R24, P6, PT, R109, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3910*/                   SEL R29, RZ, 0x10, P1 ;
        /*3920*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3930*/                   IMAD.X R25, RZ, RZ, R39, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3940*/                   ISETP.GE.U32.AND.EX P5, PT, R5, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3950*/                   SEL R27, R26, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3960*/                   IADD3 R26, P6, PT, R109, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3970*/                   SEL R28, R28, RZ, !P0 ;
        /*3980*/                   SEL R30, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3990*/                   ISETP.GE.U32.AND.EX P2, PT, R5.reuse, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39a0*/                   LDGSTS.E.BYPASS.128 [R105], desc[UR6][R14.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39b0*/                   ISETP.GE.U32.AND.EX P4, PT, R5, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39c0*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*39d0*/                   IMAD.X R27, RZ, RZ, R43, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39e0*/                   SEL R29, R29, RZ, !P0 ;
        /*39f0*/                   LDGSTS.E.BYPASS.128 [R105+0x400], desc[UR6][R16.64], P3 ;
        /*3a00*/                   ISETP.NE.U32.AND P6, PT, R28, RZ, PT ;
        /*3a10*/                   SEL R28, RZ, 0x10, P2 ;
        /*3a20*/                   SEL R31, RZ, 0x10, P4 ;
        /*3a30*/                   ISETP.NE.U32.AND P2, PT, R29, RZ, PT ;
        /*3a40*/                   SEL R30, R30, RZ, !P0 ;
        /*3a50*/                   LDGSTS.E.BYPASS.128 [R105+0x800], desc[UR6][R18.64], P5 ;
        /*3a60*/                   SEL R29, R28, RZ, !P0 ;
        /*3a70*/                   SEL R31, R31, RZ, !P0 ;
        /*3a80*/                   LDGSTS.E.BYPASS.128 [R105+0xc00], desc[UR6][R20.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a90*/                   IADD3 R28, P0, PT, R109, R46, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3aa0*/                   ISETP.NE.U32.AND P3, PT, R29, RZ, PT ;
        /*3ab0*/                   ISETP.NE.U32.AND P1, PT, R30, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ac0*/                   IMAD.X R29, RZ, RZ, R47, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3ad0*/                   IADD3 R12, P0, PT, R12, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3ae0*/                   LDGSTS.E.BYPASS.128 [R105+0x1000], desc[UR6][R22.64], P2 ;
        /*3af0*/                   ISETP.NE.U32.AND P4, PT, R31, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3b00*/                   IADD3 R116, P2, PT, R116, 0x100, RZ ;
        /*3b10*/                   IMAD.X R6, RZ, RZ, R6, P0 ;
        /*3b20*/                   ISETP.NE.U32.AND P0, PT, R111, R12, PT ;
        /*3b30*/                   IMAD.X R117, RZ, RZ, R117, P2 ;
        /*3b40*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R6, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b50*/                   LDGSTS.E.BYPASS.128 [R105+0x1400], desc[UR6][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3b60*/                   IADD3 R9, P1, PT, R9, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b70*/                   LDGSTS.E.BYPASS.128 [R105+0x1800], desc[UR6][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3b80*/                   IMAD.X R5, RZ, RZ, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b90*/                   LDGSTS.E.BYPASS.128 [R105+0x1c00], desc[UR6][R28.64], P4 ;
        /*3ba0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3bb0*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3bc0*/                   DEPBAR.LE SB0, 0x0 ;
        /*3bd0*/                   WARPSYNC.ALL ;
        /*3be0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3bf0*/                   EXIT ;
.L_x_2:
        /*3c00*/                   BRA `(.L_x_2);
        /*3c10*/                   NOP;
        /*3c20*/                   NOP;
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
