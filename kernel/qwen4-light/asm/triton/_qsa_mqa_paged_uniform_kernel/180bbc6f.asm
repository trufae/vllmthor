// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/180bbc6f.ptx
// PTX SHA-256 f1227cb91f920ccdd076881596fb1e3e9c37479c76c0836695f385c1cd8e52e4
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
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 50
        /*0020*/                   S2R R11, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0030*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0040*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0050*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0060*/                   IMAD.SHL.U32 R45, R11, 0x2, RZ ;
        /*0070*/                   LOP3.LUT R3, R45, 0x1, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0080*/                   LEA R2, P0, R3, UR4, 0x2 ;
        /*0090*/                   LEA.HI.X.SX32 R3, R3, UR5, 0x2, P0 ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*00a0*/                   LDG.E R2, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00b0*/                   SHF.R.U32.HI R44, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00c0*/                   S2R R57, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00d0*/                   SGXT.U32 R44, R44, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*00e0*/                   LOP3.LUT R4, R44, R45, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*00f0*/                   LEA R6, P1, R4, UR4, 0x2 ;
        /*0100*/                   LEA.HI.X.SX32 R7, R4, UR5, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0110*/                   IMAD.SHL.U32 R59, R57, 0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0120*/                   SHFL.BFLY PT, R5, R2, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0130*/                   IMNMX R52, R2, R5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0140*/                   ISETP.GE.AND P0, PT, R59, R52, PT ;
        /*0150*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0160*/                   IMAD.MOV.U32 R33, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0170*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0180*/                   IMAD.MOV.U32 R35, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0190*/                   LDC.64 R14, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01a0*/                   SHF.R.U32.HI R2, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01b0*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01c0*/                   IADD3 R3, PT, PT, R52, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*01d0*/                   IMAD.SHL.U32 R8, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01e0*/                   SGXT.U32 R2, R2, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*01f0*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0200*/                   SHF.R.S32.HI R4, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0210*/                   LDC.64 R20, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0220*/                   LOP3.LUT R25, R59, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0230*/                   LDG.E R53, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0240*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0250*/                   IMAD R5, R45, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0260*/                   IMAD R10, R2, R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0270*/                   SHF.R.S32.HI R9, RZ, 0x1f, R5.reuse ;
        /*0280*/                   IADD3 R16, P0, P1, R10, UR4, R5 ;
        /*0290*/                   SHF.R.S32.HI R10, RZ, 0x1f, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02a0*/                   LEA.HI R5, R4, R3, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*02b0*/                   LOP3.LUT R3, R8, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02c0*/                   IADD3.X R10, PT, PT, R10, UR5, R9, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*02d0*/                   LOP3.LUT R9, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*02e0*/                   IADD3 R4, PT, PT, R57, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02f0*/                   SHF.R.S32.HI R5, RZ, 0x6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0300*/                   IADD3 R16, P0, PT, R3, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0310*/                   LOP3.LUT R27, R59, 0x20, R9, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0320*/                   IMNMX R4, R4, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0330*/                   IMAD.X R17, RZ, RZ, R10, P0 ;
        /*0340*/                   IADD3 R12, P0, PT, R16, R14, RZ ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0350*/                   IMAD.HI.U32 R10, R25, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0360*/                   IMNMX R4, R4, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0370*/                   IMAD.HI.U32 R5, R27, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0380*/                   LEA.HI.X.SX32 R13, R14, R17, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0390*/                   IMAD R8, R11, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*03a0*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*03b0*/                   SHF.R.U32.HI R28, RZ, 0x8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03c0*/                   LDG.E.128 R16, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*03d0*/                   IMNMX.U32 R7, R28, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03e0*/                   LDG.E.128 R12, desc[UR6][R12.64] ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*03f0*/                   ISETP.GE.AND P0, PT, R57, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0400*/                   SHF.R.U32.HI R26, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0410*/                   LEA R5, P3, R8, R20, 0x2 ;
        /*0420*/                   ISETP.LT.U32.AND P1, PT, R25, R52.reuse, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0430*/                   IMNMX.U32 R10, R26, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0440*/                   ISETP.LT.U32.AND P2, PT, R27, R52, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0450*/                   LEA.HI.X.SX32 R6, R8, R21, 0x2, P3 ;
        /*0460*/                   LEA R20, P3, R7, R5, 0x2 ;
        /*0470*/                   LEA R22, P4, R10.reuse, R5, 0x2 ;
        /*0480*/                   LEA.HI.X R21, R7, R6.reuse, RZ, 0x2, P3 ;
        /*0490*/                   LEA.HI.X R23, R10, R6, RZ, 0x2, P4 ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04a0*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*04b0*/               @P1 LDG.E R33, desc[UR6][R20.64] ;
        /*04c0*/               @P2 LDG.E R35, desc[UR6][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04d0*/                   LDC.64 R10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*04e0*/                   LOP3.LUT R8, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04f0*/                   IMAD.SHL.U32 R7, R9, 0x20, RZ ;
        /*0500*/                   IMAD.SHL.U32 R24, R8, 0x4, RZ ;
        /*0510*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0520*/                   IMAD R26, R26, -0x110, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0530*/                   LOP3.LUT R34, R7, R24, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0540*/                   IMAD R24, R28, -0x110, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0550*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0560*/                   IMAD R7, R24, R11.reuse, RZ ;
        /*0570*/                   IMAD R11, R26, R11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0580*/                   SHF.R.S32.HI R37, RZ, 0x1f, R7 ;
        /*0590*/                   SHF.R.S32.HI R39, RZ, 0x1f, R11 ;
        /*05a0*/                   IMAD.SHL.U32 R8, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*05b0*/                   LOP3.LUT R49, R59, 0x38, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05c0*/                   F2FP.F16.E4M3.UNPACK_B R20, R16.reuse ;
        /*05d0*/                   F2FP.F16.E4M3.UNPACK_B R21, R16.H1 ;
        /*05e0*/                   F2FP.F16.E4M3.UNPACK_B R22, R17 ;
        /*05f0*/                   F2FP.F16.E4M3.UNPACK_B R23, R17.H1 ;
        /*0600*/                   F2FP.F16.E4M3.UNPACK_B R28, R18.reuse ;
        /*0610*/                   F2FP.F16.E4M3.UNPACK_B R29, R18.H1 ;
        /*0620*/                   F2FP.F16.E4M3.UNPACK_B R30, R19.reuse ;
        /*0630*/                   F2FP.F16.E4M3.UNPACK_B R31, R19.H1 ;
        /*0640*/                   F2FP.F16.E4M3.UNPACK_B R16, R12 ;
        /*0650*/                   F2FP.F16.E4M3.UNPACK_B R17, R12.H1 ;
        /*0660*/                   F2FP.F16.E4M3.UNPACK_B R18, R13.reuse ;
        /*0670*/                   F2FP.F16.E4M3.UNPACK_B R19, R13.H1 ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0680*/                   STS.128 [R34+UR4+0x2010], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0690*/                   IMAD.WIDE R12, R33, R10, RZ ;
        /*06a0*/                   IMAD.WIDE R32, R35, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*06b0*/                   F2FP.F16.E4M3.UNPACK_B R24, R14.reuse ;
        /*06c0*/                   F2FP.F16.E4M3.UNPACK_B R25, R14.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*06d0*/                   IADD3 R28, P1, P2, R7, UR8, R12 ;
        /*06e0*/                   IADD3 R30, P3, P4, R11, UR8, R32 ;
        /*06f0*/                   IMAD.SHL.U32 R7, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0700*/                   F2FP.F16.E4M3.UNPACK_B R26, R15.reuse ;
        /*0710*/                   F2FP.F16.E4M3.UNPACK_B R27, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0720*/                   IADD3.X R29, PT, PT, R37, UR9, R13, P1, P2 ;
        /*0730*/                   IADD3.X R31, PT, PT, R39, UR9, R33, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0740*/                   STS.128 [R34+UR4+0x2000], R20 ;
        /*0750*/                   STS.128 [R34+UR4+0x2400], R16 ;
        /*0760*/                   STS.128 [R34+UR4+0x2410], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0770*/                   STS.128 [R7+UR4+0x2800], R28 ;
        /*0780*/                   NOP ;
        /*0790*/                   LDS.128 R12, [R8+UR4+0x2800] ;
        /*07a0*/                   LDS.128 R16, [R8+UR4+0x2880] ;
        /*07b0*/                   LDS.128 R20, [R8+UR4+0x2900] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*07c0*/                   LOP3.LUT R11, R2, R59, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07d0*/                   LDS.128 R24, [R8+UR4+0x2980] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*07e0*/                   ISETP.GE.U32.AND P2, PT, R11, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*07f0*/                   LOP3.LUT R29, R59.reuse, 0x18, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0800*/                   LDS.128 R36, [R8+UR4+0x2940] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0810*/                   SEL R11, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0820*/                   LOP3.LUT R33, R59.reuse, 0x8, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0830*/                   LDS.128 R40, [R8+UR4+0x29c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0840*/                   LOP3.LUT R35, R59, 0x10, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0850*/                   ISETP.GE.U32.AND P3, PT, R29, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0860*/                   LOP3.LUT R29, R59, 0x28, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0870*/                   SEL R28, R11, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0880*/                   ISETP.GE.U32.AND P1, PT, R33, R52.reuse, PT ;
        /*0890*/                   ISETP.GE.U32.AND P5, PT, R35, R52.reuse, PT ;
        /*08a0*/                   ISETP.GE.U32.AND P2, PT, R29, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08b0*/                   LDS.128 R32, [R8+UR4+0x28c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08c0*/                   ISETP.NE.U32.AND P4, PT, R28, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*08d0*/                   LOP3.LUT R31, R59, 0x20, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08e0*/                   SEL R28, R11, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08f0*/                   IADD3 R12, P6, PT, R3, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0900*/                   SEL R29, R11, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0910*/                   ISETP.GE.U32.AND P0, PT, R31, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0920*/                   IMAD.X R13, RZ, RZ, R13, P6 ;
        /*0930*/                   IADD3 R46, P5, PT, R3, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0940*/                   ISETP.NE.U32.AND P1, PT, R28, RZ, PT ;
        /*0950*/                   LOP3.LUT R54, R7, R8, RZ, 0x3c, !PT ;
        /*0960*/                   ISETP.NE.U32.AND P6, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0970*/                   LDS.128 R28, [R8+UR4+0x2840] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0980*/                   IADD3 R54, PT, PT, R54, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0990*/                   IMAD.X R47, RZ, RZ, R17, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*09a0*/                   LOP3.LUT R17, R59, 0x30, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09b0*/                   IADD3 R16, P5, PT, R3, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09c0*/              @!PT LDS RZ, [RZ] ;
        /*09d0*/              @!PT LDS RZ, [RZ] ;
        /*09e0*/              @!PT LDS RZ, [RZ] ;
        /*09f0*/                   LDGSTS.E.BYPASS.128 [R54], desc[UR6][R12.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a00*/                   ISETP.GE.U32.AND P4, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a10*/                   IMAD.X R17, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a20*/                   SEL R20, R11, RZ, !P3 ;
        /*0a30*/                   LDGSTS.E.BYPASS.128 [R54+0x400], desc[UR6][R46.64], P1 ;
        /*0a40*/                   LDGSTS.E.BYPASS.128 [R54+0x800], desc[UR6][R16.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a50*/                   IADD3 R14, P6, PT, R3.reuse, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a60*/                   ISETP.NE.U32.AND P1, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a70*/                   IADD3 R20, P5, PT, R3, R24, RZ ;
        /*0a80*/                   IMAD.X R15, RZ, RZ, R15, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a90*/                   SEL R24, R11, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0aa0*/                   LOP3.LUT R13, R59, 0xc, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ab0*/                   IADD3 R12, P6, PT, R3, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ac0*/                   SEL R18, R11, RZ, !P2 ;
        /*0ad0*/                   ISETP.NE.U32.AND P2, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ae0*/                   IMAD.X R21, RZ, RZ, R25, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0af0*/                   ISETP.GE.U32.AND P0, PT, R13, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b00*/                   IMAD.X R13, RZ, RZ, R19, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b10*/                   ISETP.GE.U32.AND P3, PT, R49, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b20*/                   LOP3.LUT R49, R2, 0x4, R59, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b30*/                   LDGSTS.E.BYPASS.128 [R54+0xc00], desc[UR6][R20.64], P1 ;
        /*0b40*/                   SEL R17, R11, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b50*/                   IADD3 R16, P6, PT, R3, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b60*/                   ISETP.NE.U32.AND P4, PT, R18, RZ, PT ;
        /*0b70*/                   LDGSTS.E.BYPASS.128 [R54+0x1000], desc[UR6][R14.64], P2 ;
        /*0b80*/                   SEL R22, R11, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b90*/                   ISETP.GE.U32.AND P5, PT, R49, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ba0*/                   ISETP.NE.U32.AND P1, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bb0*/                   IMAD.X R17, RZ, RZ, R23, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0bc0*/                   LOP3.LUT R19, R59, 0x14, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bd0*/                   IADD3 R18, P6, PT, R3, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0be0*/                   ISETP.NE.U32.AND P3, PT, R22, RZ, PT ;
        /*0bf0*/                   LDGSTS.E.BYPASS.128 [R54+0x1400], desc[UR6][R12.64], P4 ;
        /*0c00*/                   SEL R22, R11, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c10*/                   ISETP.GE.U32.AND P2, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c20*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c30*/                   LOP3.LUT R21, R59, 0x1c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c40*/                   LDGSTS.E.BYPASS.128 [R54+0x1800], desc[UR6][R16.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c50*/                   IADD3 R20, P5, PT, R3, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c60*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c70*/                   ISETP.GE.U32.AND P4, PT, R21, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c80*/                   IMAD.X R21, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c90*/                   LOP3.LUT R55, R7, 0x240, R8, 0x96, !PT ;
        /*0ca0*/                   LDGSTS.E.BYPASS.128 [R54+0x1c00], desc[UR6][R18.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0cb0*/                   LOP3.LUT R15, R59, 0x24, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cc0*/                   IADD3 R14, P5, PT, R3, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cd0*/                   IADD3 R55, PT, PT, R55, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ce0*/                   ISETP.GE.U32.AND P1, PT, R15, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cf0*/                   IMAD.X R15, RZ, RZ, R33, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d00*/                   LOP3.LUT R13, R59, 0x34, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d10*/                   LDGSTS.E.BYPASS.128 [R55], desc[UR6][R20.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d20*/                   IADD3 R12, P5, PT, R3, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d30*/                   LOP3.LUT R23, R59.reuse, 0x2c, R2.reuse, 0xfe, !PT ;
        /*0d40*/                   LOP3.LUT R17, R59, 0x3c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d50*/                   IADD3 R16, P6, PT, R3, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d60*/                   SEL R22, R11.reuse, RZ, !P2 ;
        /*0d70*/                   SEL R19, R11, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d80*/                   IADD3 R18, P2, PT, R3, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d90*/                   ISETP.GE.U32.AND P0, PT, R13, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0da0*/                   IMAD.X R13, RZ, RZ, R37, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0db0*/                   ISETP.GE.U32.AND P3, PT, R23, R52.reuse, PT ;
        /*0dc0*/                   ISETP.GE.U32.AND P5, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0dd0*/                   IMAD.X R17, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0de0*/                   SEL R23, R11, RZ, !P4 ;
        /*0df0*/                   ISETP.NE.U32.AND P4, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e00*/                   IMAD.X R19, RZ, RZ, R31, P2 ;
        /*0e10*/                   IADD3 R20, P6, PT, R3, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e20*/                   ISETP.NE.U32.AND P2, PT, R22, RZ, PT ;
        /*0e30*/                   SEL R24, R11, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e40*/                   IADD3 R22, P1, PT, R3, R38, RZ ;
        /*0e50*/                   IMAD.X R21, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e60*/                   SEL R25, R11, RZ, !P3 ;
        /*0e70*/                   ISETP.NE.U32.AND P6, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e80*/                   IMAD.X R23, RZ, RZ, R39, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e90*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
        /*0ea0*/                   LDGSTS.E.BYPASS.128 [R55+0x400], desc[UR6][R14.64], P4 ;
        /*0eb0*/                   ISETP.NE.U32.AND P3, PT, R24, RZ, PT ;
        /*0ec0*/                   SEL R25, R11.reuse, RZ, !P0 ;
        /*0ed0*/                   LDGSTS.E.BYPASS.128 [R55+0x800], desc[UR6][R12.64], P2 ;
        /*0ee0*/                   SEL R11, R11, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ef0*/                   IADD3 R24, P0, PT, R3, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f00*/                   ISETP.NE.U32.AND P5, PT, R25, RZ, PT ;
        /*0f10*/                   LDGSTS.E.BYPASS.128 [R55+0xc00], desc[UR6][R16.64], P6 ;
        /*0f20*/                   ISETP.NE.U32.AND P4, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f30*/                   IMAD.X R25, RZ, RZ, R43, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f40*/                   ISETP.GE.AND P0, PT, R57, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f50*/                   LDGSTS.E.BYPASS.128 [R55+0x1000], desc[UR6][R18.64], P3 ;
        /*0f60*/                   LDGSTS.E.BYPASS.128 [R55+0x1400], desc[UR6][R20.64], P1 ;
        /*0f70*/                   LDGSTS.E.BYPASS.128 [R55+0x1800], desc[UR6][R22.64], P5 ;
        /*0f80*/                   LDGSTS.E.BYPASS.128 [R55+0x1c00], desc[UR6][R24.64], P4 ;
        /*0f90*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fa0*/               @P0 BRA `(.L_x_0) ;
        /*0fb0*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0fc0*/                   LOP3.LUT R80, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fd0*/                   IMAD.IADD R44, R44, 0x1, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0fe0*/                   LOP3.LUT R11, R0.reuse, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0ff0*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
        /*1000*/                   IMAD.WIDE.U32 R12, R57, 0x100, RZ ;
        /*1010*/                   SHF.R.S32.HI R61, RZ, 0x1f, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1020*/                   LOP3.LUT R69, R0, 0xc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1030*/                   IMAD.WIDE.U32 R14, R80, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1040*/                   IADD3 R78, PT, PT, R4, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1050*/                   SHF.R.S32.HI R60, RZ, 0x1f, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1060*/                   IMAD.SHL.U32 R10, R80, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1070*/                   LOP3.LUT R17, R12, R14, RZ, 0xfc, !PT ;
        /*1080*/                   IMAD.MOV.U32 R56, RZ, RZ, RZ ;
        /*1090*/                   LOP3.LUT R12, R0, 0x10, RZ, 0xc0, !PT ;
        /*10a0*/                   IMAD R44, R44, UR5, RZ ;
        /*10b0*/                   LOP3.LUT R15, R13, R15, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10c0*/                   IMAD R16, R11, 0x8, R12 ;
        /*10d0*/                   LOP3.LUT R13, R0, 0xe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*10e0*/                   IMAD.SHL.U32 R14, R44, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10f0*/                   LOP3.LUT R77, R10, R3, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1100*/                   IMAD.HI R44, R44, 0x4, RZ ;
        /*1110*/                   IADD3 R14, P0, P1, R14, UR8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1120*/                   IMAD.SHL.U32 R11, R0, 0x40, RZ ;
        /*1130*/                   LOP3.LUT R77, R77, 0x10, R0, 0x78, !PT ;
        /*1140*/                   IMAD R12, R13, 0x10, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1150*/                   IADD3.X R44, PT, PT, R44, UR9, R15, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1160*/                   IMAD R16, R16, 0x2, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1170*/                   IADD3 R59, P0, PT, R59, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1180*/                   IMAD.U32 R69, R12, 0x2, R69 ;
        /*1190*/                   LOP3.LUT R11, R11, 0x700, RZ, 0xc0, !PT ;
        /*11a0*/                   IMAD.SHL.U32 R65, R16, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11b0*/                   LEA.HI.X R58, R57, RZ, RZ, 0x6, P0 ;
        /*11c0*/                   IADD3 R82, P0, PT, R14, 0xc, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*11d0*/                   IMAD R73, R80, 0x8, R11 ;
        /*11e0*/                   LOP3.LUT R68, R69.reuse, 0x4, RZ, 0x3c, !PT ;
        /*11f0*/                   LOP3.LUT R67, R69, 0x8, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1200*/                   IMAD.X R79, RZ, RZ, R44, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1210*/                   LOP3.LUT R72, R73.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1220*/                   LOP3.LUT R71, R73.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1230*/                   LOP3.LUT R70, R73, 0x60, RZ, 0x3c, !PT ;
        /*1240*/                   LOP3.LUT R66, R69, 0xc, RZ, 0x3c, !PT ;
        /*1250*/                   LOP3.LUT R76, R77.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1260*/                   LOP3.LUT R75, R77.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1270*/                   LOP3.LUT R74, R77, 0x60, RZ, 0x3c, !PT ;
        /*1280*/                   LOP3.LUT R64, R65.reuse, 0x84, RZ, 0x3c, !PT ;
        /*1290*/                   LOP3.LUT R63, R65, 0x108, RZ, 0x3c, !PT ;
        /*12a0*/                   LOP3.LUT R62, R65, 0x18c, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*12b0*/                   DEPBAR.LE SB0, 0x0 ;
        /*12c0*/                   WARPSYNC.ALL ;
        /*12d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*12e0*/                   IMAD.MOV.U32 R83, RZ, RZ, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*12f0*/                   LDS.64 R44, [R73+UR4+0x2000] ;
        /*1300*/                   LDS.64 R14, [R72+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1310*/                   LDSM.16.M88.4 R24, [R77+UR4] ;
        /*1320*/                   LDSM.16.M88.4 R16, [R77+UR4+0x800] ;
        /*1330*/                   LDSM.16.M88.4 R32, [R77+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1340*/                   LDS.64 R12, [R70+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1350*/                   LDSM.16.M88.4 R40, [R77+UR4+0x1800] ;
        /*1360*/                   IMAD.MOV.U32 R10, RZ, RZ, R44 ;
        /*1370*/                   IMAD.MOV.U32 R36, RZ, RZ, R44 ;
        /*1380*/                   IMAD.MOV.U32 R11, RZ, RZ, R14.reuse ;
        /*1390*/                   IMAD.MOV.U32 R37, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*13a0*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*13b0*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*13c0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*13d0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*13e0*/                   F2FP.F16.E4M3.UNPACK_B R20, R16 ;
        /*13f0*/                   F2FP.F16.E4M3.UNPACK_B R21, R17 ;
        /*1400*/                   F2FP.F16.E4M3.UNPACK_B R22, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1410*/                   HMMA.16816.F32 R28, R28, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1420*/                   F2FP.F16.E4M3.UNPACK_B R23, R19 ;
        /*1430*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1440*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1450*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1460*/                   HMMA.16816.F32 R20, R20, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1470*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1480*/                   IMAD.MOV.U32 R10, RZ, RZ, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1490*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14a0*/                   IMAD.MOV.U32 R11, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14b0*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*14c0*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
        /*14d0*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14e0*/                   HMMA.16816.F32 R28, R24, R10.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14f0*/                   F2FP.F16.E4M3.UNPACK_B R24, R32 ;
        /*1500*/                   F2FP.F16.E4M3.UNPACK_B R25, R33 ;
        /*1510*/                   F2FP.F16.E4M3.UNPACK_B R26, R34 ;
        /*1520*/                   F2FP.F16.E4M3.UNPACK_B R27, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1530*/                   HMMA.16816.F32 R16, R16, R10, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1540*/                   LDS.64 R10, [R71+UR4+0x2000] ;
        /*1550*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1560*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1570*/                   LDSM.16.M88.4 R20, [R76+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1580*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1590*/                   HMMA.16816.F32 R24, R24, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15a0*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*15b0*/                   IMAD.MOV.U32 R36, RZ, RZ, R45 ;
        /*15c0*/                   IMAD.MOV.U32 R37, RZ, RZ, R15 ;
        /*15d0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*15e0*/                   HMMA.16816.F32 R24, R32, R36, R24 ;
        /*15f0*/                   IMAD.MOV.U32 R37, RZ, RZ, R12 ;
        /*1600*/                   IMAD.MOV.U32 R36, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1610*/                   F2FP.F16.E4M3.UNPACK_B R32, R20 ;
        /*1620*/                   F2FP.F16.E4M3.UNPACK_B R33, R21 ;
        /*1630*/                   F2FP.F16.E4M3.UNPACK_B R34, R22 ;
        /*1640*/                   F2FP.F16.E4M3.UNPACK_B R35, R23 ;
        /*1650*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1660*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1670*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1680*/                   HMMA.16816.F32 R28, R32, R36, R28 ;
        /*1690*/                   IMAD.MOV.U32 R36, RZ, RZ, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16a0*/                   F2FP.F16.E4M3.UNPACK_B R32, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16b0*/                   IMAD.MOV.U32 R37, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16c0*/                   F2FP.F16.E4M3.UNPACK_B R33, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16d0*/                   IMAD.MOV.U32 R14, RZ, RZ, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16e0*/                   F2FP.F16.E4M3.UNPACK_B R34, R42 ;
        /*16f0*/                   F2FP.F16.E4M3.UNPACK_B R35, R43 ;
        /*1700*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1710*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1720*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1730*/                   HMMA.16816.F32 R32, R32, R36, RZ ;
        /*1740*/                   LDSM.16.M88.4 R36, [R76+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1750*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
        /*1760*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1770*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1780*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
        /*1790*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*17a0*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*17b0*/                   HMMA.16816.F32 R28, R20, R14, R28 ;
        /*17c0*/                   LDSM.16.M88.4 R20, [R76+UR4+0x1000] ;
        /*17d0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
        /*17e0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17f0*/                   F2FP.F16.E4M3.UNPACK_B R40, R36 ;
        /*1800*/                   F2FP.F16.E4M3.UNPACK_B R41, R37 ;
        /*1810*/                   F2FP.F16.E4M3.UNPACK_B R42, R38 ;
        /*1820*/                   F2FP.F16.E4M3.UNPACK_B R43, R39 ;
        /*1830*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1840*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1850*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1860*/                   HMMA.16816.F32 R40, R40, R14, R16 ;
        /*1870*/                   LDSM.16.M88.4 R16, [R76+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1880*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1890*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*18a0*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*18b0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*18c0*/                   HMMA.16816.F32 R36, R36, R14, R40 ;
        /*18d0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R40, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18f0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R41, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1910*/                   IMAD.MOV.U32 R12, RZ, RZ, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R42, R22 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R43, R23 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1970*/                   HMMA.16816.F32 R24, R40, R14, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R40, R16 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R41, R17 ;
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R42, R18 ;
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R43, R19 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*19f0*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a00*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a10*/                   LDS.64 R14, [R73+UR4+0x2080] ;
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a30*/                   HMMA.16816.F32 R40, R20, R12.reuse, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a40*/                   LDS.64 R20, [R72+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a50*/                   LDSM.16.M88.4 R24, [R75+UR4] ;
        /*1a60*/                   HMMA.16816.F32 R32, R16, R12, R32 ;
        /*1a70*/                   LDSM.16.M88.4 R16, [R75+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a80*/                   LDS.64 R12, [R70+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a90*/                   IMAD.MOV.U32 R10, RZ, RZ, R14 ;
        /*1aa0*/                   IMAD.MOV.U32 R11, RZ, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ab0*/                   F2FP.F16.E4M3.UNPACK_B R44, R24 ;
        /*1ac0*/                   F2FP.F16.E4M3.UNPACK_B R45, R25 ;
        /*1ad0*/                   F2FP.F16.E4M3.UNPACK_B R46, R26 ;
        /*1ae0*/                   F2FP.F16.E4M3.UNPACK_B R47, R27 ;
        /*1af0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1b00*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1b10*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b20*/                   HMMA.16816.F32 R44, R44, R10, R28 ;
        /*1b30*/                   LDSM.16.M88.4 R28, [R75+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b40*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b50*/                   IMAD.MOV.U32 R10, RZ, RZ, R15 ;
        /*1b60*/                   IMAD.MOV.U32 R11, RZ, RZ, R21 ;
        /*1b70*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1b80*/                   HMMA.16816.F32 R24, R24, R10, R44 ;
        /*1b90*/                   IMAD.MOV.U32 R10, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ba0*/                   F2FP.F16.E4M3.UNPACK_B R44, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bb0*/                   IMAD.MOV.U32 R11, RZ, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R45, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bd0*/                   IMAD.MOV.U32 R20, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R46, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bf0*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R47, R19 ;
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c40*/                   HMMA.16816.F32 R36, R44, R10, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R44, R28 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R45, R29 ;
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R46, R30 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R47, R31 ;
        /*1ca0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*1cc0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cd0*/                   HMMA.16816.F32 R44, R44, R10, R40 ;
        /*1ce0*/                   LDSM.16.M88.4 R40, [R75+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cf0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d00*/                   HMMA.16816.F32 R36, R16, R20.reuse, R36 ;
        /*1d10*/                   LDSM.16.M88.4 R16, [R74+UR4] ;
        /*1d20*/                   HMMA.16816.F32 R44, R28, R20, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R48, R40 ;
        /*1d40*/                   F2FP.F16.E4M3.UNPACK_B R49, R41 ;
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R50, R42 ;
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R51, R43 ;
        /*1d70*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1d80*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1d90*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1da0*/                   HMMA.16816.F32 R32, R48, R10, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1db0*/                   LDS.64 R10, [R71+UR4+0x2080] ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R28, R16 ;
        /*1de0*/                   F2FP.F16.E4M3.UNPACK_B R29, R17 ;
        /*1df0*/                   F2FP.F16.E4M3.UNPACK_B R30, R18 ;
        /*1e00*/                   F2FP.F16.E4M3.UNPACK_B R31, R19 ;
        /*1e10*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*1e20*/                   F2FP.F16.E4M3.UNPACK_B R17, R17.H1 ;
        /*1e30*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
        /*1e40*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e50*/                   HMMA.16816.F32 R32, R40, R20, R32 ;
        /*1e60*/                   LDSM.16.M88.4 R20, [R74+UR4+0x800] ;
        /*1e70*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
        /*1e80*/                   HMMA.16816.F32 R28, R28, R14, R24 ;
        /*1e90*/                   LDSM.16.M88.4 R24, [R74+UR4+0x1000] ;
        /*1ea0*/                   IMAD.MOV.U32 R14, RZ, RZ, R11 ;
        /*1eb0*/                   IMAD.MOV.U32 R15, RZ, RZ, R13 ;
        /*1ec0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1ed0*/                   HMMA.16816.F32 R16, R16, R14, R28 ;
        /*1ee0*/                   IMAD.MOV.U32 R14, RZ, RZ, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ef0*/                   F2FP.F16.E4M3.UNPACK_B R28, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f00*/                   IMAD.MOV.U32 R15, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f10*/                   F2FP.F16.E4M3.UNPACK_B R29, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f20*/                   IMAD.MOV.U32 R12, RZ, RZ, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f30*/                   F2FP.F16.E4M3.UNPACK_B R30, R22 ;
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R31, R23 ;
        /*1f50*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1f60*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1f70*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f80*/                   HMMA.16816.F32 R36, R28, R14, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f90*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*1fa0*/                   FMNMX R16, RZ, R16, !PT ;
        /*1fb0*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*1fc0*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*1fd0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*1fe0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*1ff0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*2000*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*2010*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2020*/                   HMMA.16816.F32 R44, R28, R14, R44 ;
        /*2030*/                   LDSM.16.M88.4 R28, [R74+UR4+0x1800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2040*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*2050*/                   FMNMX R17, RZ, R17, !PT ;
        /*2060*/                   FMNMX R18, RZ, R18, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2070*/                   HMMA.16816.F32 R20, R20, R12, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2080*/                   FMNMX R19, RZ, R19, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2090*/                   FADD R16, R16, R17 ;
        /*20a0*/                   FADD R18, R18, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*20b0*/                   SHFL.BFLY PT, R11, R16, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*20c0*/                   HMMA.16816.F32 R24, R24, R12, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20d0*/                   FMNMX R20, RZ, R20, !PT ;
        /*20e0*/                   FMNMX R21, RZ, R21, !PT ;
        /*20f0*/                   FMNMX R22, RZ, R22, !PT ;
        /*2100*/                   FMNMX R23, RZ, R23, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2110*/                   FADD R20, R20, R21 ;
        /*2120*/                   FADD R22, R22, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2130*/                   FMNMX R24, RZ, R24, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2140*/                   FADD R10, R16, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2150*/                   F2FP.F16.E4M3.UNPACK_B R40, R28 ;
        /*2160*/                   F2FP.F16.E4M3.UNPACK_B R41, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2170*/                   SHFL.BFLY PT, R17, R22, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2180*/                   F2FP.F16.E4M3.UNPACK_B R42, R30 ;
        /*2190*/                   F2FP.F16.E4M3.UNPACK_B R43, R31 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*21a0*/                   STS [R69+UR4+0x2800], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21b0*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
        /*21c0*/                   F2FP.F16.E4M3.UNPACK_B R29, R29.H1 ;
        /*21d0*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21e0*/                   HMMA.16816.F32 R32, R40, R14, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*21f0*/                   F2FP.F16.E4M3.UNPACK_B R31, R31.H1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2200*/                   SHFL.BFLY PT, R15, R20, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2210*/                   FMNMX R25, RZ, R25, !PT ;
        /*2220*/                   FMNMX R26, RZ, R26, !PT ;
        /*2230*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2240*/                   FADD R24, R24, R25 ;
        /*2250*/                   FADD R26, R26, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2260*/                   SHFL.BFLY PT, R19, R24, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2270*/                   FADD R17, R22, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2280*/                   IMAD.MOV.U32 R22, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2290*/                   SHFL.BFLY PT, R21, R26, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*22a0*/                   HMMA.16816.F32 R28, R28, R12, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*22b0*/                   SHFL.BFLY PT, R13, R18, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*22c0*/                   FADD R12, R20, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*22d0*/                   LEA R15, P1, R80, R59, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*22e0*/                   IMAD.MOV.U32 R20, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*22f0*/                   FADD R14, R24, R19 ;
        /*2300*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2310*/                   FMNMX R28, RZ, R28, !PT ;
        /*2320*/                   FMNMX R29, RZ, R29, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2330*/                   FADD R21, R26, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2340*/                   FMNMX R30, RZ, R30, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2350*/                   STS [R69+UR4+0x2810], R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2360*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2370*/                   FADD R28, R28, R29 ;
        /*2380*/                   FADD R13, R18, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2390*/                   STS [R68+UR4+0x2810], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*23a0*/                   IADD3 R18, P0, PT, R59, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*23b0*/                   FADD R30, R30, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*23c0*/                   SHFL.BFLY PT, R23, R28, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*23d0*/                   ISETP.GE.U32.AND P2, PT, R18, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23e0*/                   IMAD.X R14, RZ, RZ, R58, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*23f0*/                   IADD3.X R10, PT, PT, R58, -0x1, RZ, P0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2400*/                   SHFL.BFLY PT, R25, R30, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2410*/                   ISETP.GE.U32.AND.EX P2, PT, R10, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2420*/                   STS [R68+UR4+0x2800], R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2430*/                   IADD3 R10, P3, PT, R15, -0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2440*/                   STS [R67+UR4+0x2800], R12 ;
        /*2450*/                   ISETP.LT.U32.AND P1, PT, R10, R53.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2460*/                   IADD3 R10, P5, PT, R15.reuse, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2470*/                   IADD3 R12, P4, PT, R15, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2480*/                   FADD R16, R28, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2490*/                   IADD3.X R23, PT, PT, R14, -0x1, RZ, P3, !PT ;
        /*24a0*/                   ISETP.LT.U32.AND P0, PT, R12, R53, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*24b0*/                   FADD R25, R30, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*24c0*/                   STS [R67+UR4+0x2810], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*24d0*/                   IADD3.X R13, PT, PT, R14, -0x1, RZ, P4, !PT ;
        /*24e0*/                   IADD3 R12, P6, PT, R15, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*24f0*/                   STS [R66+UR4+0x2800], R17 ;
        /*2500*/                   ISETP.LT.AND.EX P0, PT, R13, R60, !P2, P0 ;
        /*2510*/                   ISETP.LT.U32.AND P4, PT, R12, R53, PT ;
        /*2520*/                   STS [R66+UR4+0x2810], R25 ;
        /*2530*/                   NOP ;
        /*2540*/                   LDS R11, [R65+UR4+0x2800] ;
        /*2550*/                   ISETP.LT.U32.AND P3, PT, R10, R53, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2560*/                   LOP3.LUT R25, R59, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2570*/                   LDS R19, [R64+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2580*/                   IADD3.X R15, PT, PT, R14.reuse, -0x1, RZ, P6, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2590*/                   IADD3.X R13, PT, PT, R14, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*25a0*/                   LDS R21, [R63+UR4+0x2800] ;
        /*25b0*/                   ISETP.LT.AND.EX P1, PT, R23, R60.reuse, !P2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*25c0*/                   IMAD.HI.U32 R12, R25, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*25d0*/                   LOP3.LUT R23, R59, 0x20, R9, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*25e0*/                   LDS R17, [R62+UR4+0x2800] ;
        /*25f0*/                   ISETP.LT.AND.EX P4, PT, R15, R60, !P2, P4 ;
        /*2600*/                   ISETP.LT.AND.EX P3, PT, R13, R60, !P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2610*/                   IMAD.HI.U32 R10, R23, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2620*/                   ISETP.GE.U32.AND P2, PT, R57, R78, PT ;
        /*2630*/                   ISETP.LT.U32.AND P5, PT, R25, R52, PT ;
        /*2640*/                   ISETP.GE.U32.AND.EX P2, PT, R56, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2650*/                   SHF.R.U32.HI R18, RZ, 0x8, R12 ;
        /*2660*/                   SHF.R.U32.HI R16, RZ, 0x8, R10 ;
        /*2670*/                   ISETP.LT.U32.AND.EX P5, PT, R58, RZ, !P2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2680*/                   IMNMX.U32 R10, R18, 0x3c3, PT ;
        /*2690*/                   IMNMX.U32 R13, R16, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*26a0*/                   LEA R14, P6, R10, R5, 0x2 ;
        /*26b0*/                   LEA.HI.X R15, R10, R6, RZ, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*26c0*/               @P0 STG.E desc[UR6][R82.64+-0xc], R11 ;
        /*26d0*/                   ISETP.LT.U32.AND P0, PT, R23, R52, PT ;
        /*26e0*/               @P1 STG.E desc[UR6][R82.64+-0x8], R19 ;
        /*26f0*/                   ISETP.LT.U32.AND.EX P0, PT, R58, RZ, !P2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2700*/                   LEA R12, P1, R13.reuse, R5, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2710*/               @P4 STG.E desc[UR6][R82.64+-0x4], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2720*/                   LEA.HI.X R13, R13, R6, RZ, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2730*/               @P3 STG.E desc[UR6][R82.64], R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2740*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2750*/               @P5 LDG.E R20, desc[UR6][R14.64] ;
        /*2760*/               @P0 LDG.E R22, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*2770*/                   IMAD R25, R18, -0x110, R25 ;
        /*2780*/                   IMAD R23, R16, -0x110, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2790*/                   IMAD R17, R25, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*27b0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*27c0*/                   SHF.R.S32.HI R19, RZ, 0x1f, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27d0*/                   IMAD.WIDE.U32 R12, R20, UR10, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*27e0*/                   SHF.R.S32.HI R16, RZ, 0x1f, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27f0*/                   IMAD R18, R19, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2800*/                   IMAD R19, R23, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2810*/                   IMAD R16, R16, UR10, RZ ;
        /*2820*/                   IMAD R18, R20, R61, R18 ;
        /*2830*/                   IADD3 R20, P0, PT, R17, R12, RZ ;
        /*2840*/                   IMAD.WIDE.U32 R10, R22.reuse, UR10, R10 ;
        /*2850*/                   SHF.R.S32.HI R21, RZ, 0x1f, R19 ;
        /*2860*/                   IADD3.X R15, PT, PT, R15, R13, R18, P0, !PT ;
        /*2870*/                   IMAD R16, R22, R61, R16 ;
        /*2880*/                   IADD3 R22, P1, PT, R19, R10, RZ ;
        /*2890*/                   IADD3.X R23, PT, PT, R21, R11, R16, P1, !PT ;
        /*28a0*/                   IMAD.MOV.U32 R21, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*28b0*/                   IADD3 R45, P1, PT, R2, R59, RZ ;
        /*28c0*/                   LOP3.LUT R11, R59, 0x8, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*28d0*/                   STS.128 [R7+UR4+0x2800], R20 ;
        /*28e0*/                   NOP ;
        /*28f0*/                   LDS.128 R12, [R8+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2900*/                   IMAD.X R44, RZ, RZ, R58, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2910*/                   ISETP.GE.U32.AND P0, PT, R45, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2920*/                   LDS.128 R16, [R8+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2930*/                   ISETP.GE.U32.AND.EX P1, PT, R44, RZ, PT, P0 ;
        /*2940*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2950*/                   LDS.128 R20, [R8+UR4+0x2900] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2960*/                   SEL R10, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2970*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2980*/                   LDS.128 R24, [R8+UR4+0x2840] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2990*/                   SEL R10, R10, RZ, !P2 ;
        /*29a0*/                   SEL R11, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29b0*/                   LDS.128 R28, [R8+UR4+0x28c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29c0*/                   ISETP.NE.U32.AND P0, PT, R10, RZ, PT ;
        /*29d0*/                   SEL R11, R11, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29e0*/                   LDS.128 R32, [R8+UR4+0x2940] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29f0*/                   ISETP.NE.U32.AND P1, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a00*/                   LDS.128 R36, [R8+UR4+0x2980] ;
        /*2a10*/                   LDS.128 R40, [R8+UR4+0x29c0] ;
        /*2a20*/                   IADD3 R10, P3, PT, R3, R12, RZ ;
        /*2a30*/                   IADD3 R12, P4, PT, R3, R16, RZ ;
        /*2a40*/                   IMAD.X R11, RZ, RZ, R13, P3 ;
        /*2a50*/                   IMAD.X R13, RZ, RZ, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a60*/                   LOP3.LUT R17, R59, 0x10, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a70*/              @!PT LDS RZ, [RZ] ;
        /*2a80*/              @!PT LDS RZ, [RZ] ;
        /*2a90*/              @!PT LDS RZ, [RZ] ;
        /*2aa0*/                   LDGSTS.E.BYPASS.128 [R54], desc[UR6][R10.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ab0*/                   ISETP.GE.U32.AND P0, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ac0*/                   LDGSTS.E.BYPASS.128 [R54+0x400], desc[UR6][R12.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ad0*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ae0*/                   SEL R16, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2af0*/                   LOP3.LUT R11, R59, 0x20, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2b00*/                   SEL R16, R16, RZ, !P2 ;
        /*2b10*/                   ISETP.NE.U32.AND P0, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b20*/                   IADD3 R16, P3, PT, R3, R20, RZ ;
        /*2b30*/                   IMAD.X R17, RZ, RZ, R21, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b40*/                   LOP3.LUT R21, R59, 0x18, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b50*/                   ISETP.GE.U32.AND P1, PT, R21, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2b60*/                   LDGSTS.E.BYPASS.128 [R54+0x800], desc[UR6][R16.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b70*/                   ISETP.GE.U32.AND P0, PT, R11, R52.reuse, PT ;
        /*2b80*/                   ISETP.GE.U32.AND.EX P3, PT, R58.reuse, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b90*/                   LOP3.LUT R11, R59, 0x28, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ba0*/                   ISETP.GE.U32.AND.EX P1, PT, R58, RZ, PT, P0 ;
        /*2bb0*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2bc0*/                   SEL R11, RZ, 0x10, P1 ;
        /*2bd0*/                   SEL R10, RZ, 0x10, P3 ;
        /*2be0*/                   SEL R11, R11, RZ, !P2 ;
        /*2bf0*/                   SEL R10, R10, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c00*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c10*/                   ISETP.NE.U32.AND P5, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c20*/                   LOP3.LUT R11, R59, 0x30, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c30*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*2c40*/                   SEL R10, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c50*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c60*/                   SEL R10, R10, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c70*/                   ISETP.GE.U32.AND.EX P1, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c80*/                   ISETP.NE.U32.AND P4, PT, R10, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c90*/                   LOP3.LUT R11, R59, 0x38, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ca0*/                   IADD3 R10, P6, PT, R3, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cb0*/                   SEL R12, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2cc0*/                   ISETP.GE.U32.AND P0, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2cd0*/                   IMAD.X R11, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ce0*/                   SEL R13, R12, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2cf0*/                   IADD3 R12, P6, PT, R3, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2d00*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d10*/                   LDGSTS.E.BYPASS.128 [R54+0xc00], desc[UR6][R10.64], P3 ;
        /*2d20*/                   ISETP.NE.U32.AND P1, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d30*/                   IMAD.X R13, RZ, RZ, R15, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d40*/                   SEL R15, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d50*/                   IADD3 R14, P0, PT, R3, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d60*/                   SEL R17, R15, RZ, !P2 ;
        /*2d70*/                   LDGSTS.E.BYPASS.128 [R54+0x1000], desc[UR6][R12.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d80*/                   IADD3 R16, P6, PT, R3, R22, RZ ;
        /*2d90*/                   IMAD.X R15, RZ, RZ, R19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2da0*/                   ISETP.NE.U32.AND P0, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2db0*/                   LOP3.LUT R11, R59, 0x1c, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2dc0*/                   IMAD.X R17, RZ, RZ, R23, P6 ;
        /*2dd0*/                   IADD3 R10, P6, PT, R3, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2de0*/                   LDGSTS.E.BYPASS.128 [R54+0x1400], desc[UR6][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2df0*/                   ISETP.GE.U32.AND P4, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2e00*/                   LOP3.LUT R21, R59, 0xc, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e10*/                   IMAD.X R11, RZ, RZ, R39, P6 ;
        /*2e20*/                   IADD3 R12, P6, PT, R3, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e30*/                   LDGSTS.E.BYPASS.128 [R54+0x1800], desc[UR6][R16.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e40*/                   ISETP.GE.U32.AND P3, PT, R21, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2e50*/                   LOP3.LUT R19, R59, 0x14, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e60*/                   IMAD.X R13, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e70*/                   IADD3 R45, P1, PT, R45, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e80*/                   LDGSTS.E.BYPASS.128 [R54+0x1c00], desc[UR6][R10.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e90*/                   IADD3 R14, P6, PT, R3, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ea0*/                   ISETP.GE.U32.AND.EX P3, PT, R58, RZ, PT, P3 ;
        /*2eb0*/                   IMAD.X R44, RZ, RZ, R44, P1 ;
        /*2ec0*/                   ISETP.GE.U32.AND P5, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ed0*/                   IMAD.X R15, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2ee0*/                   LOP3.LUT R17, R59, 0x2c, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ef0*/                   IADD3 R16, P6, PT, R3, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f00*/                   ISETP.GE.U32.AND P1, PT, R45, R52.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f10*/                   SEL R18, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f20*/                   ISETP.GE.U32.AND P3, PT, R17, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2f30*/                   IMAD.X R17, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f40*/                   ISETP.GE.U32.AND.EX P5, PT, R58, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2f50*/                   LOP3.LUT R19, R59, 0x24, R2, 0xfe, !PT ;
        /*2f60*/                   LOP3.LUT R11, R59, 0x3c, R2.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2f70*/                   IADD3 R10, P6, PT, R3, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2f80*/                   ISETP.GE.U32.AND.EX P1, PT, R44, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f90*/                   SEL R22, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2fa0*/                   ISETP.GE.U32.AND P0, PT, R19, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2fb0*/                   LOP3.LUT R21, R59, 0x34, R2, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2fc0*/                   ISETP.GE.U32.AND P5, PT, R11, R52, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2fd0*/                   IMAD.X R11, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2fe0*/                   SEL R19, RZ, 0x10, P1 ;
        /*2ff0*/                   SEL R20, R18, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3000*/                   ISETP.GE.U32.AND.EX P4, PT, R58, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3010*/                   IADD3 R18, P6, PT, R3, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3020*/                   ISETP.GE.U32.AND P1, PT, R21, R52, PT ;
        /*3030*/                   ISETP.GE.U32.AND.EX P0, PT, R58, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3040*/                   SEL R21, R19, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3050*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3060*/                   SEL R24, RZ, 0x10, P4 ;
        /*3070*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
        /*3080*/                   SEL R25, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3090*/                   IADD3 R20, P6, PT, R3, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30a0*/                   ISETP.NE.U32.AND P0, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*30b0*/                   ISETP.GE.U32.AND.EX P3, PT, R58, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30c0*/                   IMAD.X R21, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30d0*/                   SEL R23, R22, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30e0*/                   IADD3 R22, P6, PT, R3, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*30f0*/                   SEL R26, RZ, 0x10, P3 ;
        /*3100*/                   SEL R24, R24, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3110*/                   ISETP.GE.U32.AND.EX P1, PT, R58, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3120*/                   LDGSTS.E.BYPASS.128 [R55], desc[UR6][R12.64], P0 ;
        /*3130*/                   ISETP.NE.U32.AND P3, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3140*/                   IMAD.X R23, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3150*/                   SEL R25, R25, RZ, !P2 ;
        /*3160*/                   LDGSTS.E.BYPASS.128 [R55+0x400], desc[UR6][R14.64], P4 ;
        /*3170*/                   SEL R26, R26, RZ, !P2 ;
        /*3180*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*3190*/                   SEL R24, RZ, 0x10, P1 ;
        /*31a0*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
        /*31b0*/                   ISETP.NE.U32.AND P0, PT, R26, RZ, PT ;
        /*31c0*/                   LDGSTS.E.BYPASS.128 [R55+0x800], desc[UR6][R16.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31d0*/                   ISETP.GE.U32.AND.EX P5, PT, R58, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*31e0*/                   SEL R25, R24, RZ, !P2 ;
        /*31f0*/                   SEL R27, RZ, 0x10, P5 ;
        /*3200*/                   LDGSTS.E.BYPASS.128 [R55+0xc00], desc[UR6][R10.64], P6 ;
        /*3210*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
        /*3220*/                   SEL R27, R27, RZ, !P2 ;
        /*3230*/                   LDGSTS.E.BYPASS.128 [R55+0x1000], desc[UR6][R18.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3240*/                   IADD3 R24, P2, PT, R3, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3250*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
        /*3260*/                   LDGSTS.E.BYPASS.128 [R55+0x1400], desc[UR6][R20.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3270*/                   IADD3 R57, P0, PT, R57, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3280*/                   IMAD.X R25, RZ, RZ, R43, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3290*/                   IADD3 R59, P1, PT, R59, 0x40, RZ ;
        /*32a0*/                   IADD3 R82, P2, PT, R82, 0x100, RZ ;
        /*32b0*/                   IMAD.X R56, RZ, RZ, R56, P0 ;
        /*32c0*/                   ISETP.NE.U32.AND P0, PT, R4, R57, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32d0*/                   LDGSTS.E.BYPASS.128 [R55+0x1800], desc[UR6][R22.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*32e0*/                   IMAD.X R58, RZ, RZ, R58, P1 ;
        /*32f0*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R56, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3300*/                   LDGSTS.E.BYPASS.128 [R55+0x1c00], desc[UR6][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3310*/                   IMAD.X R79, RZ, RZ, R83, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3320*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3330*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3340*/                   DEPBAR.LE SB0, 0x0 ;
        /*3350*/                   WARPSYNC.ALL ;
        /*3360*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3370*/                   EXIT ;
.L_x_2:
        /*3380*/                   BRA `(.L_x_2);
        /*3390*/                   NOP;
        /*33a0*/                   NOP;
        /*33b0*/                   NOP;
        /*33c0*/                   NOP;
        /*33d0*/                   NOP;
        /*33e0*/                   NOP;
        /*33f0*/                   NOP;
        /*3400*/                   NOP;
        /*3410*/                   NOP;
        /*3420*/                   NOP;
        /*3430*/                   NOP;
        /*3440*/                   NOP;
        /*3450*/                   NOP;
        /*3460*/                   NOP;
        /*3470*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
