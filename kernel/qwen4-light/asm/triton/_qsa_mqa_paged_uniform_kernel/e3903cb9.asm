// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/e3903cb9.ptx
// PTX SHA-256 9d412fc3849a92bfd9cc2c3374985f8a8997eb0cc2aa76b5bf8b540886f03b99
// Resources are 76 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 9728 dynamic shared bytes/CTA at launch.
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
        /*0010*/                   S2UR UR12, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0020*/                   LDCU.64 UR4, c[0x0][0x398] ;
        /*0030*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0040*/                   ULEA UR4, UP0, UR12, UR4, 0x2 ;
        /*0050*/                   ULEA.HI.X UR5, UR12, UR5, URZ, 0x2, UP0 ;
        /*0060*/                   IMAD.U32 R70, RZ, RZ, UR4 ;
        /*0070*/                   IMAD.U32 R71, RZ, RZ, UR5 ;
        /*0080*/                   LDG.E R70, desc[UR10][R70.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0090*/                   S2R R2, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*00a0*/                   IMAD.SHL.U32 R3, R2, 0x80, RZ ;
        /*00b0*/                   ISETP.GE.AND P0, PT, R3, R70, PT ;
        /*00c0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*00d0*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*00e0*/                   LDCU.64 UR4, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*00f0*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0100*/                   IADD3 R4, PT, PT, R70, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0110*/                   IMAD.SHL.U32 R36, R2, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0120*/                   LDCU UR6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0130*/                   IMAD.MOV.U32 R17, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0140*/                   SHF.R.S32.HI R5, RZ, 0x1f, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0150*/                   IMAD.MOV.U32 R18, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0160*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0170*/                   LEA.HI R5, R5, R4, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0180*/                   IADD3 R4, PT, PT, R36, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0190*/                   LDCU.64 UR14, c[0x0][0x388] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01a0*/                   SHF.R.S32.HI R5, RZ, 0x6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*01b0*/                   UIMAD UR4, UR12, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*01c0*/                   IMNMX R4, R4, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01d0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*01e0*/                   IMNMX R69, R4, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01f0*/                   SHF.R.U32.HI R68, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0200*/                   IMAD.SHL.U32 R67, R0.reuse, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0210*/                   LOP3.LUT R66, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0220*/                   SGXT.U32 R68, R68, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0230*/                   LOP3.LUT R13, R3.reuse, 0x1f, R0, 0xf8, !PT ;
        /*0240*/                   LOP3.LUT R15, R3, 0x20, R66, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0250*/                   IMAD R7, R68, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0260*/                   UIMAD UR5, UR12, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0270*/                   LOP3.LUT R67, R67, 0x70, RZ, 0xc0, !PT ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0280*/                   IMAD.HI.U32 R5, R15, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0290*/                   IADD3 R8, P0, P1, R7, UR4, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*02a0*/                   ULEA UR6, UP0, UR5, UR8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02b0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*02c0*/                   SHF.R.U32.HI R12, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02d0*/                   IADD3.X R7, PT, PT, R6, UR7, R9, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*02e0*/                   IMAD.HI.U32 R6, R13, -0xf0f0f0f, RZ ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*02f0*/                   ISETP.GE.AND P1, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0300*/                   ULEA.HI.X.SX32 UR7, UR5, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0310*/                   IMNMX.U32 R11, R12, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0320*/                   SHF.R.U32.HI R14, RZ, 0x8, R6 ;
        /*0330*/                   ISETP.LT.U32.AND P0, PT, R13, R70.reuse, !P1 ;
        /*0340*/                   ISETP.LT.U32.AND P2, PT, R15, R70, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0350*/                   IADD3 R4, P3, PT, R67, R8, RZ ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0360*/                   S2UR UR5, SR_CgaCtaId ;
        /*0370*/                   IMNMX.U32 R6, R14, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0380*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0390*/                   LEA R10, P5, R11, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03a0*/                   IMAD.X R5, RZ, RZ, R7, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03b0*/                   LEA R8, P4, R6, UR6, 0x2 ;
        /*03c0*/                   LEA.HI.X R11, R11, UR7, RZ, 0x2, P5 ;
        /*03d0*/                   LEA.HI.X R9, R6, UR7, RZ, 0x2, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03e0*/                   LDG.E.128 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*03f0*/               @P0 LDG.E R17, desc[UR10][R8.64] ;
        /*0400*/               @P2 LDG.E R18, desc[UR10][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0410*/                   LOP3.LUT R64, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0420*/                   IMAD R14, R14, -0x110, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0430*/                   UMOV UR4, 0x400 ;
        /*0440*/                   IMAD.SHL.U32 R13, R66, 0x20, RZ ;
        /*0450*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0460*/                   IMAD.SHL.U32 R50, R64, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0470*/                   SEL R37, RZ, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0480*/                   IMAD R12, R12, -0x110, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0490*/                   LOP3.LUT R39, R3, 0x30, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*04a0*/                   IMAD R19, R14, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04b0*/                   LOP3.LUT R16, R13, R50, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*04c0*/                   IMAD R21, R12, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*04d0*/                   LOP3.LUT R41, R3, 0x38, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04e0*/                   IMAD.SHL.U32 R65, R66, 0x10, RZ ;
        /*04f0*/                   SHF.R.S32.HI R23, RZ, 0x1f, R19 ;
        /*0500*/                   IMAD.SHL.U32 R64, R64, 0x2, RZ ;
        /*0510*/                   SHF.R.S32.HI R25, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0520*/                   LOP3.LUT R63, R65.reuse, R64, RZ, 0x3c, !PT ;
        /*0530*/                   LOP3.LUT R62, R65, 0x240, R64, 0x96, !PT ;
        /*0540*/                   IADD3 R63, PT, PT, R63, UR4, RZ ;
        /*0550*/                   IADD3 R62, PT, PT, R62, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0560*/                   F2FP.F16.E4M3.UNPACK_B R8, R4.reuse ;
        /*0570*/                   F2FP.F16.E4M3.UNPACK_B R9, R4.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0580*/                   IMAD.WIDE R12, R17, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0590*/                   F2FP.F16.E4M3.UNPACK_B R10, R5 ;
        /*05a0*/                   F2FP.F16.E4M3.UNPACK_B R11, R5.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05b0*/                   IMAD.WIDE R14, R18, UR8, RZ ;
        /*05c0*/                   IADD3 R19, P0, P2, R19, UR14, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05d0*/                   F2FP.F16.E4M3.UNPACK_B R4, R6.reuse ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*05e0*/                   STS.128 [R16+UR4+0x2000], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05f0*/                   IADD3 R21, P3, P4, R21, UR14, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0600*/                   F2FP.F16.E4M3.UNPACK_B R5, R6.H1 ;
        /*0610*/                   F2FP.F16.E4M3.UNPACK_B R6, R7 ;
        /*0620*/                   F2FP.F16.E4M3.UNPACK_B R7, R7.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0630*/                   IADD3.X R12, PT, PT, R23, UR15, R13, P0, P2 ;
        /*0640*/                   IADD3.X R14, PT, PT, R25, UR15, R15, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0650*/                   STS.128 [R16+UR4+0x2010], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0660*/                   LOP3.LUT R13, R3.reuse, 0x10, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0670*/                   LOP3.LUT R9, R68, R3, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0680*/                   LOP3.LUT R11, R3, 0x8, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0690*/                   ISETP.GE.U32.AND P2, PT, R9, R70.reuse, PT ;
        /*06a0*/                   ISETP.GE.U32.AND P4, PT, R11, R70.reuse, PT ;
        /*06b0*/                   ISETP.GE.U32.AND P5, PT, R13, R70.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*06c0*/                   LOP3.LUT R9, R3, 0x18, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*06d0*/                   IMAD.MOV.U32 R4, RZ, RZ, R19 ;
        /*06e0*/                   IMAD.MOV.U32 R5, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*06f0*/                   ISETP.GE.U32.AND P0, PT, R9, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0700*/                   IMAD.MOV.U32 R6, RZ, RZ, R21 ;
        /*0710*/                   IMAD.MOV.U32 R7, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0720*/                   SEL R38, R37, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0730*/                   STS.128 [R65+UR4+0x2400], R4 ;
        /*0740*/                   NOP ;
        /*0750*/                   LDS.128 R20, [R64+UR4+0x2400] ;
        /*0760*/                   LDS.128 R24, [R64+UR4+0x2480] ;
        /*0770*/                   LDS.128 R28, [R64+UR4+0x2500] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0780*/                   LOP3.LUT R5, R3, 0x20, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0790*/                   SEL R4, R37, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07a0*/                   LDS.128 R32, [R64+UR4+0x2580] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*07b0*/                   ISETP.GE.U32.AND P3, PT, R5, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*07c0*/                   LOP3.LUT R5, R3, 0x28, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07d0*/                   LDS.128 R8, [R64+UR4+0x24c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*07e0*/                   ISETP.GE.U32.AND P2, PT, R5, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07f0*/                   LDS.128 R12, [R64+UR4+0x2540] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0800*/                   SEL R5, R37, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0810*/                   LDS.128 R16, [R64+UR4+0x25c0] ;
        /*0820*/                   IADD3 R20, P1, PT, R67.reuse, R20, RZ ;
        /*0830*/                   IADD3 R24, P6, PT, R67, R24, RZ ;
        /*0840*/                   IMAD.X R21, RZ, RZ, R21, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0850*/                   ISETP.NE.U32.AND P1, PT, R4, RZ, PT ;
        /*0860*/                   SEL R4, R37, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0870*/                   IMAD.X R25, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0880*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
        /*0890*/                   ISETP.NE.U32.AND P5, PT, R4, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08a0*/                   LDS.128 R4, [R64+UR4+0x2440] ;
        /*08b0*/                   IADD3 R28, P6, PT, R67, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08c0*/              @!PT LDS RZ, [RZ] ;
        /*08d0*/              @!PT LDS RZ, [RZ] ;
        /*08e0*/              @!PT LDS RZ, [RZ] ;
        /*08f0*/                   LDGSTS.E.BYPASS.128 [R63], desc[UR10][R20.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0900*/                   IMAD.X R29, RZ, RZ, R29, P6 ;
        /*0910*/                   IADD3 R32, P1, PT, R67, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0920*/                   ISETP.GE.U32.AND P6, PT, R39, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0930*/                   LDGSTS.E.BYPASS.128 [R63+0x400], desc[UR10][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0940*/                   IMAD.X R33, RZ, RZ, R33, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0950*/                   ISETP.NE.U32.AND P1, PT, R38, RZ, PT ;
        /*0960*/                   LDGSTS.E.BYPASS.128 [R63+0x800], desc[UR10][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0970*/                   IADD3 R22, P4, PT, R67, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0980*/                   LOP3.LUT R21, R3, 0xc, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0990*/                   ISETP.GE.U32.AND P5, PT, R41, R70.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09a0*/                   IMAD.X R23, RZ, RZ, R23, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*09b0*/                   ISETP.GE.U32.AND P4, PT, R21, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09c0*/                   SEL R24, R37, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09d0*/                   IADD3 R20, P3, PT, R67, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09e0*/                   LDGSTS.E.BYPASS.128 [R63+0xc00], desc[UR10][R32.64], P1 ;
        /*09f0*/                   SEL R25, R37, RZ, !P2 ;
        /*0a00*/                   ISETP.NE.U32.AND P2, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a10*/                   IMAD.X R21, RZ, RZ, R27, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a20*/                   ISETP.NE.U32.AND P3, PT, R25, RZ, PT ;
        /*0a30*/                   SEL R25, R37, RZ, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a40*/                   IADD3 R24, P6, PT, R67, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a50*/                   SEL R26, R37, RZ, !P5 ;
        /*0a60*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a70*/                   IMAD.X R25, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a80*/                   ISETP.NE.U32.AND P5, PT, R26, RZ, PT ;
        /*0a90*/                   LDGSTS.E.BYPASS.128 [R63+0x1000], desc[UR10][R22.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0aa0*/                   LOP3.LUT R27, R3, 0x14, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ab0*/                   IADD3 R26, P6, PT, R67, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ac0*/                   LDGSTS.E.BYPASS.128 [R63+0x1400], desc[UR10][R20.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ad0*/                   ISETP.GE.U32.AND P3, PT, R27, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ae0*/                   LOP3.LUT R39, R68, 0x4, R3, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0af0*/                   IMAD.X R27, RZ, RZ, R35, P6 ;
        /*0b00*/                   IADD3 R4, P6, PT, R67, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b10*/                   LDGSTS.E.BYPASS.128 [R63+0x1800], desc[UR10][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b20*/                   LOP3.LUT R29, R3, 0x1c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b30*/                   ISETP.GE.U32.AND P0, PT, R39, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b40*/                   IMAD.X R5, RZ, RZ, R5, P6 ;
        /*0b50*/                   IADD3 R8, P6, PT, R67, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b60*/                   LDGSTS.E.BYPASS.128 [R63+0x1c00], desc[UR10][R26.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b70*/                   ISETP.GE.U32.AND P2, PT, R29, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b80*/                   LOP3.LUT R21, R3.reuse, 0x34, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b90*/                   IMAD.X R9, RZ, RZ, R9, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ba0*/                   LOP3.LUT R29, R3.reuse, 0x24, R68.reuse, 0xfe, !PT ;
        /*0bb0*/                   LOP3.LUT R23, R3.reuse, 0x2c, R68.reuse, 0xfe, !PT ;
        /*0bc0*/                   LOP3.LUT R3, R3, 0x3c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bd0*/                   IADD3 R12, P6, PT, R67, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0be0*/                   SEL R20, R37, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0bf0*/                   ISETP.GE.U32.AND P0, PT, R21, R70.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c00*/                   IMAD.X R13, RZ, RZ, R13, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c10*/                   SEL R21, R37, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c20*/                   ISETP.GE.U32.AND P4, PT, R3, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c30*/                   SEL R3, R37, RZ, !P3 ;
        /*0c40*/                   ISETP.NE.U32.AND P3, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c50*/                   IADD3 R16, P6, PT, R67, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c60*/                   SEL R20, R37, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c70*/                   IADD3 R6, P2, PT, R67, R6, RZ ;
        /*0c80*/                   IMAD.X R17, RZ, RZ, R17, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c90*/                   ISETP.GE.U32.AND P1, PT, R29, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ca0*/                   ISETP.NE.U32.AND P6, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cb0*/                   IMAD.X R7, RZ, RZ, R7, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cc0*/                   ISETP.NE.U32.AND P2, PT, R3, RZ, PT ;
        /*0cd0*/                   LDGSTS.E.BYPASS.128 [R62], desc[UR10][R4.64], P3 ;
        /*0ce0*/                   SEL R3, R37, RZ, !P1 ;
        /*0cf0*/                   ISETP.NE.U32.AND P1, PT, R20, RZ, PT ;
        /*0d00*/                   SEL R20, R37, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d10*/                   ISETP.GE.U32.AND P5, PT, R23, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d20*/                   IADD3 R10, P0, PT, R67, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d30*/                   LDGSTS.E.BYPASS.128 [R62+0x400], desc[UR10][R8.64], P6 ;
        /*0d40*/                   ISETP.NE.U32.AND P3, PT, R3, RZ, PT ;
        /*0d50*/                   SEL R3, R37.reuse, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d60*/                   IMAD.X R11, RZ, RZ, R11, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d70*/                   SEL R37, R37, RZ, !P4 ;
        /*0d80*/                   LDGSTS.E.BYPASS.128 [R62+0x800], desc[UR10][R12.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d90*/                   IADD3 R4, P0, PT, R67, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0da0*/                   ISETP.NE.U32.AND P6, PT, R3, RZ, PT ;
        /*0db0*/                   LDGSTS.E.BYPASS.128 [R62+0xc00], desc[UR10][R16.64], P1 ;
        /*0dc0*/                   ISETP.NE.U32.AND P5, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0dd0*/                   IMAD.X R5, RZ, RZ, R15, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0de0*/                   ISETP.NE.U32.AND P2, PT, R37, RZ, PT ;
        /*0df0*/                   LDGSTS.E.BYPASS.128 [R62+0x1000], desc[UR10][R6.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0e00*/                   ISETP.GE.AND P0, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e10*/                   IADD3 R14, P4, PT, R67, R18, RZ ;
        /*0e20*/                   IMAD.X R15, RZ, RZ, R19, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e30*/                   LDGSTS.E.BYPASS.128 [R62+0x1400], desc[UR10][R10.64], P6 ;
        /*0e40*/                   LDGSTS.E.BYPASS.128 [R62+0x1800], desc[UR10][R4.64], P5 ;
        /*0e50*/                   LDGSTS.E.BYPASS.128 [R62+0x1c00], desc[UR10][R14.64], P2 ;
        /*0e60*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0e70*/               @P0 BRA `(.L_x_0) ;
        /*0e80*/                   LDC R12, c[0x0][0x3bc] ;
        /*0e90*/                   IMAD.WIDE.U32 R4, R2, 0x200, RZ ;
        /*0ea0*/                   LDCU.64 UR14, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0eb0*/                   IADD3 R61, PT, PT, R69, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0ec0*/                   IMAD.WIDE.U32 R8, R66, 0x8, RZ ;
        /*0ed0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ee0*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0ef0*/                   IMAD.WIDE.U32 R6, R2, 0x80, RZ ;
        /*0f00*/                   LOP3.LUT R10, R5, R9, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0f10*/                   SHF.R.S32.HI R9, RZ, 0x2, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f20*/                   IMAD.WIDE.U32 R2, R2, 0x2, RZ ;
        /*0f30*/                   LOP3.LUT R11, R4, R8, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0f40*/                   SGXT R9, R9, 0x1 ;
        /*0f50*/                   IMAD.SHL.U32 R8, R0, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f60*/                   LOP3.LUT R5, R6, 0x40, RZ, 0xfc, !PT ;
        /*0f70*/                   IMAD.MOV.U32 R6, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0f80*/                   LOP3.LUT R50, R50, 0x84, R9, 0xf8, !PT ;
        /*0f90*/                   LOP3.LUT R2, R0, 0xf, RZ, 0xc0, !PT ;
        /*0fa0*/                   IMAD R4, R12, UR12, RZ ;
        /*0fb0*/                   LOP3.LUT R9, R8, 0x300, RZ, 0xc0, !PT ;
        /*0fc0*/                   LOP3.LUT R49, R50, 0x4, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fd0*/                   LEA R72, P0, R4, R11, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0fe0*/                   IMAD R54, R2.reuse, 0x8, R9 ;
        /*0ff0*/                   SHF.R.S32.HI R11, RZ, 0x1f, R4 ;
        /*1000*/                   IMAD.SHL.U32 R2, R2, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1010*/                   LEA.HI.X R11, R4, R10, R11, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1020*/                   IMAD.SHL.U32 R4, R0, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1030*/                   IADD3 R72, P0, PT, R72, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1040*/                   LOP3.LUT R9, R2, R67, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1050*/                   IADD3.X R71, PT, PT, R11, UR15, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1060*/                   LOP3.LUT R11, R4, 0x60, RZ, 0xc0, !PT ;
        /*1070*/                   LOP3.LUT R60, R9, 0x10, R0, 0x78, !PT ;
        /*1080*/                   LOP3.LUT R48, R11, 0x1c, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1090*/                   SHF.R.S32.HI R2, RZ, 0x1f, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10a0*/                   LOP3.LUT R53, R54.reuse, 0x20, RZ, 0x3c, !PT ;
        /*10b0*/                   LOP3.LUT R52, R54.reuse, 0x40, RZ, 0x3c, !PT ;
        /*10c0*/                   LOP3.LUT R51, R54, 0x60, RZ, 0x3c, !PT ;
        /*10d0*/                   LOP3.LUT R4, R48, 0x84, RZ, 0x3c, !PT ;
        /*10e0*/                   LOP3.LUT R57, R60.reuse, 0x20, RZ, 0x3c, !PT ;
        /*10f0*/                   LOP3.LUT R56, R60.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1100*/                   LOP3.LUT R55, R60, 0x60, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1110*/                   DEPBAR.LE SB0, 0x0 ;
        /*1120*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1130*/                   IMAD.MOV.U32 R73, RZ, RZ, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1140*/                   LDS.64 R40, [R54+UR4+0x2000] ;
        /*1150*/                   LDS.64 R42, [R53+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1160*/                   LDSM.16.M88.4 R12, [R60+UR4] ;
        /*1170*/                   LDSM.16.M88.4 R8, [R60+UR4+0x800] ;
        /*1180*/                   LDSM.16.M88.4 R36, [R60+UR4+0x1000] ;
        /*1190*/                   LDSM.16.M88.4 R24, [R60+UR4+0x1800] ;
        /*11a0*/                   IMAD.MOV.U32 R20, RZ, RZ, R40 ;
        /*11b0*/                   IMAD.MOV.U32 R44, RZ, RZ, R40 ;
        /*11c0*/                   IMAD.MOV.U32 R21, RZ, RZ, R42.reuse ;
        /*11d0*/                   IMAD.MOV.U32 R45, RZ, RZ, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*11e0*/                   F2FP.F16.E4M3.UNPACK_B R16, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*11f0*/                   IMAD.MOV.U32 R42, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1200*/                   F2FP.F16.E4M3.UNPACK_B R17, R13 ;
        /*1210*/                   F2FP.F16.E4M3.UNPACK_B R18, R14 ;
        /*1220*/                   F2FP.F16.E4M3.UNPACK_B R19, R15 ;
        /*1230*/                   F2FP.F16.E4M3.UNPACK_B R32, R8 ;
        /*1240*/                   F2FP.F16.E4M3.UNPACK_B R33, R9 ;
        /*1250*/                   F2FP.F16.E4M3.UNPACK_B R34, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1260*/                   HMMA.16816.F32 R16, R16, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1270*/                   F2FP.F16.E4M3.UNPACK_B R35, R11 ;
        /*1280*/                   F2FP.F16.E4M3.UNPACK_B R28, R36 ;
        /*1290*/                   F2FP.F16.E4M3.UNPACK_B R29, R37 ;
        /*12a0*/                   F2FP.F16.E4M3.UNPACK_B R30, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*12b0*/                   HMMA.16816.F32 R32, R32, R20.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*12c0*/                   F2FP.F16.E4M3.UNPACK_B R31, R39 ;
        /*12d0*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*12e0*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
        /*12f0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1300*/                   HMMA.16816.F32 R28, R28, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1310*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1320*/                   IMAD.MOV.U32 R20, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1330*/                   F2FP.F16.E4M3.UNPACK_B R8, R8.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1340*/                   IMAD.MOV.U32 R21, RZ, RZ, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1350*/                   F2FP.F16.E4M3.UNPACK_B R9, R9.H1 ;
        /*1360*/                   F2FP.F16.E4M3.UNPACK_B R10, R10.H1 ;
        /*1370*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1380*/                   HMMA.16816.F32 R16, R12, R20, R16 ;
        /*1390*/                   IMAD.MOV.U32 R12, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*13a0*/                   F2FP.F16.E4M3.UNPACK_B R20, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*13b0*/                   IMAD.MOV.U32 R13, RZ, RZ, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*13c0*/                   F2FP.F16.E4M3.UNPACK_B R21, R25 ;
        /*13d0*/                   F2FP.F16.E4M3.UNPACK_B R22, R26 ;
        /*13e0*/                   F2FP.F16.E4M3.UNPACK_B R23, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*13f0*/                   HMMA.16816.F32 R32, R8, R12, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1400*/                   LDS.64 R8, [R52+UR4+0x2000] ;
        /*1410*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1420*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1430*/                   LDS.64 R10, [R51+UR4+0x2000] ;
        /*1440*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1450*/                   HMMA.16816.F32 R20, R20, R44, RZ ;
        /*1460*/                   LDSM.16.M88.4 R12, [R57+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1470*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1480*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1490*/                   LDSM.16.M88.4 R44, [R57+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14a0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*14b0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14c0*/                   HMMA.16816.F32 R28, R36, R42.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14d0*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14e0*/                   LDSM.16.M88.4 R36, [R57+UR4+0x1000] ;
        /*14f0*/                   HMMA.16816.F32 R20, R24, R42, R20 ;
        /*1500*/                   LDSM.16.M88.4 R40, [R57+UR4+0x1800] ;
        /*1510*/                   IMAD.MOV.U32 R58, RZ, RZ, R8 ;
        /*1520*/                   IMAD.MOV.U32 R59, RZ, RZ, R10 ;
        /*1530*/                   IMAD.MOV.U32 R10, RZ, RZ, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1540*/                   F2FP.F16.E4M3.UNPACK_B R24, R12 ;
        /*1550*/                   F2FP.F16.E4M3.UNPACK_B R25, R13 ;
        /*1560*/                   F2FP.F16.E4M3.UNPACK_B R26, R14 ;
        /*1570*/                   F2FP.F16.E4M3.UNPACK_B R27, R15 ;
        /*1580*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*1590*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
        /*15a0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*15b0*/                   HMMA.16816.F32 R16, R24, R58, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15c0*/                   F2FP.F16.E4M3.UNPACK_B R24, R44 ;
        /*15d0*/                   F2FP.F16.E4M3.UNPACK_B R25, R45 ;
        /*15e0*/                   F2FP.F16.E4M3.UNPACK_B R26, R46 ;
        /*15f0*/                   F2FP.F16.E4M3.UNPACK_B R27, R47 ;
        /*1600*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
        /*1610*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1620*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1630*/                   HMMA.16816.F32 R32, R24, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1640*/                   F2FP.F16.E4M3.UNPACK_B R24, R36 ;
        /*1650*/                   F2FP.F16.E4M3.UNPACK_B R25, R37 ;
        /*1660*/                   F2FP.F16.E4M3.UNPACK_B R26, R38 ;
        /*1670*/                   F2FP.F16.E4M3.UNPACK_B R27, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1680*/                   HMMA.16816.F32 R16, R12, R10, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1690*/                   LDS.64 R14, [R54+UR4+0x2080] ;
        /*16a0*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*16b0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*16c0*/                   LDS.64 R12, [R53+UR4+0x2080] ;
        /*16d0*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16e0*/                   HMMA.16816.F32 R28, R24, R58, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16f0*/                   F2FP.F16.E4M3.UNPACK_B R24, R40 ;
        /*1700*/                   F2FP.F16.E4M3.UNPACK_B R25, R41 ;
        /*1710*/                   F2FP.F16.E4M3.UNPACK_B R26, R42 ;
        /*1720*/                   F2FP.F16.E4M3.UNPACK_B R27, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1730*/                   HMMA.16816.F32 R32, R44, R10, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1740*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1750*/                   LDSM.16.M88.4 R44, [R56+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1760*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*1770*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1780*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1790*/                   HMMA.16816.F32 R20, R24, R58, R20 ;
        /*17a0*/                   LDSM.16.M88.4 R24, [R56+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17b0*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*17c0*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
        /*17d0*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17e0*/                   HMMA.16816.F32 R28, R36, R10, R28 ;
        /*17f0*/                   IMAD.MOV.U32 R36, RZ, RZ, R9 ;
        /*1800*/                   IMAD.MOV.U32 R37, RZ, RZ, R11 ;
        /*1810*/                   LDSM.16.M88.4 R8, [R56+UR4+0x1000] ;
        /*1820*/                   IMAD.MOV.U32 R58, RZ, RZ, R14 ;
        /*1830*/                   HMMA.16816.F32 R40, R40, R36, R20 ;
        /*1840*/                   LDSM.16.M88.4 R20, [R56+UR4+0x1800] ;
        /*1850*/                   IMAD.MOV.U32 R59, RZ, RZ, R12 ;
        /*1860*/                   IMAD.MOV.U32 R12, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1870*/                   F2FP.F16.E4M3.UNPACK_B R36, R24 ;
        /*1880*/                   F2FP.F16.E4M3.UNPACK_B R37, R25 ;
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R38, R26 ;
        /*18a0*/                   F2FP.F16.E4M3.UNPACK_B R39, R27 ;
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18e0*/                   HMMA.16816.F32 R16, R36, R58, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R36, R44 ;
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R37, R45 ;
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R38, R46 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R39, R47 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1960*/                   HMMA.16816.F32 R32, R36, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R36, R8 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R37, R9 ;
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R38, R10 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R39, R11 ;
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R8, R8.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19e0*/                   HMMA.16816.F32 R28, R36, R58, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19f0*/                   F2FP.F16.E4M3.UNPACK_B R36, R20 ;
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R37, R21 ;
        /*1a10*/                   F2FP.F16.E4M3.UNPACK_B R38, R22 ;
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R39, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a30*/                   HMMA.16816.F32 R32, R44, R12, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a40*/                   F2FP.F16.E4M3.UNPACK_B R9, R9.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a50*/                   LDSM.16.M88.4 R44, [R55+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a60*/                   F2FP.F16.E4M3.UNPACK_B R10, R10.H1 ;
        /*1a70*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
        /*1a80*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a90*/                   HMMA.16816.F32 R40, R36, R58, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1aa0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1ab0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1ac0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ad0*/                   HMMA.16816.F32 R36, R24, R12.reuse, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ae0*/                   LDS.64 R18, [R52+UR4+0x2080] ;
        /*1af0*/                   LDS.64 R16, [R51+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b00*/                   HMMA.16816.F32 R8, R8, R12, R28 ;
        /*1b10*/                   LDSM.16.M88.4 R24, [R55+UR4] ;
        /*1b20*/                   IMAD.MOV.U32 R28, RZ, RZ, R15 ;
        /*1b30*/                   IMAD.MOV.U32 R29, RZ, RZ, R13 ;
        /*1b40*/                   LDSM.16.M88.4 R12, [R55+UR4+0x1000] ;
        /*1b50*/                   HMMA.16816.F32 R40, R20, R28, R40 ;
        /*1b60*/                   LDSM.16.M88.4 R20, [R55+UR4+0x1800] ;
        /*1b70*/                   IMAD.MOV.U32 R58, RZ, RZ, R18 ;
        /*1b80*/                   IMAD.MOV.U32 R59, RZ, RZ, R16 ;
        /*1b90*/                   IMAD.MOV.U32 R16, RZ, RZ, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ba0*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c10*/                   HMMA.16816.F32 R28, R28, R58, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R36, R44 ;
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R37, R45 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R38, R46 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R39, R47 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c90*/                   HMMA.16816.F32 R32, R36, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ca0*/                   F2FP.F16.E4M3.UNPACK_B R36, R12 ;
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R37, R13 ;
        /*1cc0*/                   F2FP.F16.E4M3.UNPACK_B R38, R14 ;
        /*1cd0*/                   F2FP.F16.E4M3.UNPACK_B R39, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ce0*/                   HMMA.16816.F32 R24, R24, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cf0*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*1d00*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*1d10*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*1d20*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d30*/                   HMMA.16816.F32 R8, R36, R58, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d40*/                   F2FP.F16.E4M3.UNPACK_B R36, R20 ;
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R37, R21 ;
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R38, R22 ;
        /*1d70*/                   F2FP.F16.E4M3.UNPACK_B R39, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d80*/                   HMMA.16816.F32 R32, R44, R16, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d90*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1da0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1db0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1dd0*/                   HMMA.16816.F32 R36, R36, R58, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1de0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
        /*1df0*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
        /*1e00*/                   FMNMX R24, RZ, R24, !PT ;
        /*1e10*/                   FMNMX R25, RZ, R25, !PT ;
        /*1e20*/                   FMNMX R26, RZ, R26, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e30*/                   HMMA.16816.F32 R8, R12, R16, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e40*/                   FMNMX R32, RZ, R32, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1e50*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e60*/                   FMNMX R33, RZ, R33, !PT ;
        /*1e70*/                   FMNMX R27, RZ, R27, !PT ;
        /*1e80*/                   FMNMX R34, RZ, R34, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1e90*/                   FADD R32, R32, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ea0*/                   FMNMX R35, RZ, R35, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1eb0*/                   HMMA.16816.F32 R20, R20, R16, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ec0*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1ed0*/                   LOP3.LUT R25, R5, 0x1f, R0, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1ee0*/                   SHFL.BFLY PT, R13, R32, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ef0*/                   FADD R34, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f00*/                   FMNMX R8, RZ, R8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1f10*/                   SHFL.BFLY PT, R15, R34, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f20*/                   FMNMX R9, RZ, R9, !PT ;
        /*1f30*/                   FMNMX R10, RZ, R10, !PT ;
        /*1f40*/                   FMNMX R11, RZ, R11, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1f50*/                   FADD R8, R8, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1f60*/                   SHFL.BFLY PT, R9, R24, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f70*/                   FMNMX R20, RZ, R20, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1f80*/                   FADD R10, R10, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f90*/                   FMNMX R21, RZ, R21, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1fa0*/                   SHFL.BFLY PT, R17, R8, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fb0*/                   FMNMX R22, RZ, R22, !PT ;
        /*1fc0*/                   FMNMX R23, RZ, R23, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1fd0*/                   FADD R20, R20, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1fe0*/                   SHFL.BFLY PT, R11, R26, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ff0*/                   FADD R13, R32, R13 ;
        /*2000*/                   FADD R22, R22, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2010*/                   SHFL.BFLY PT, R21, R20, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2020*/                   FADD R14, R34, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2030*/                   SHFL.BFLY PT, R19, R10, 0x1, 0x1f ;
        /*2040*/                   SHFL.BFLY PT, R23, R22, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2050*/                   FADD R9, R24, R9 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2060*/                   STS [R50+UR4+0x2408], R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2070*/                   FADD R17, R8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2080*/                   STS [R50+UR4+0x2400], R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2090*/                   FADD R12, R26, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*20a0*/                   STS [R50+UR4+0x2410], R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20b0*/                   FADD R21, R20, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*20c0*/                   IADD3 R9, P0, PT, R5, -0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20d0*/                   FADD R8, R10, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*20e0*/                   STS [R50+UR4+0x2418], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*20f0*/                   LEA R10, P1, R66, R5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2100*/                   IMAD.MOV.U32 R17, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2110*/                   FADD R16, R22, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2120*/                   STS [R49+UR4+0x2400], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2130*/                   ISETP.GE.U32.AND P3, PT, R9, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2140*/                   IADD3.X R11, PT, PT, R7, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2150*/                   STS [R49+UR4+0x2408], R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2160*/                   IADD3 R9, P2, PT, R10.reuse, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2170*/                   IMAD.MOV.U32 R21, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2180*/                   ISETP.GE.U32.AND.EX P3, PT, R11, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2190*/                   STS [R49+UR4+0x2410], R8 ;
        /*21a0*/                   ISETP.LT.U32.AND P0, PT, R9, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*21b0*/                   IMAD.X R12, RZ, RZ, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*21c0*/                   IADD3 R9, P5, PT, R10, -0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*21d0*/                   STS [R49+UR4+0x2418], R16 ;
        /*21e0*/                   NOP ;
        /*21f0*/                   LDS R15, [R48+UR4+0x2400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2200*/                   IADD3.X R11, PT, PT, R12.reuse, -0x1, RZ, P2, !PT ;
        /*2210*/                   LOP3.LUT R23, R5, 0x20, R66, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2220*/                   LDS R19, [R4+UR4+0x2400] ;
        /*2230*/                   ISETP.LT.U32.AND P4, PT, R9, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2240*/                   IMAD.HI.U32 R9, R25, -0xf0f0f0f, RZ ;
        /*2250*/                   ISETP.LT.AND.EX P0, PT, R11, R2, !P3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2260*/                   IADD3.X R11, PT, PT, R12, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2270*/                   IMAD.HI.U32 R8, R23, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2280*/                   ISETP.GE.U32.AND P1, PT, R6, R61, PT ;
        /*2290*/                   ISETP.LT.AND.EX P4, PT, R11, R2, !P3, P4 ;
        /*22a0*/                   ISETP.LT.U32.AND P2, PT, R25, R70.reuse, PT ;
        /*22b0*/                   ISETP.GE.U32.AND.EX P1, PT, R3, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*22c0*/                   SHF.R.U32.HI R16, RZ, 0x8, R9 ;
        /*22d0*/                   ISETP.LT.U32.AND P3, PT, R23, R70, PT ;
        /*22e0*/                   SHF.R.U32.HI R14, RZ, 0x8, R8 ;
        /*22f0*/                   ISETP.LT.U32.AND.EX P2, PT, R7.reuse, RZ, !P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2300*/                   IMNMX.U32 R9, R16, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2310*/                   ISETP.LT.U32.AND.EX P3, PT, R7, RZ, !P1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2320*/                   IMNMX.U32 R10, R14, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2330*/                   LEA R8, P5, R9, UR6, 0x2 ;
        /*2340*/                   LEA.HI.X R9, R9, UR7, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2350*/               @P0 STG.E desc[UR10][R72.64], R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2360*/                   LEA R12, P0, R10, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2370*/               @P4 STG.E desc[UR10][R72.64+0x4], R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2380*/                   LEA.HI.X R13, R10, UR7, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2390*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*23a0*/               @P2 LDG.E R17, desc[UR10][R8.64] ;
        /*23b0*/               @P3 LDG.E R21, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*23c0*/                   IMAD R23, R14, -0x110, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23d0*/                   LOP3.LUT R31, R5.reuse, 0x8, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*23e0*/                   IMAD R15, R16, -0x110, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23f0*/                   LOP3.LUT R29, R5, 0x10, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2400*/                   IMAD R19, R23, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2410*/                   LOP3.LUT R43, R5, 0x30, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2420*/                   IMAD R15, R15, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2430*/                   SHF.R.S32.HI R13, RZ, 0x1f, R15 ;
        /*2440*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*2450*/                   SHF.R.S32.HI R18, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2460*/                   IMAD.WIDE.U32 R8, R17, UR8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*2470*/                   SHF.R.S32.HI R14, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2480*/                   IMAD R18, R18, UR8, RZ ;
        /*2490*/                   IADD3 R24, P0, PT, R15, R8, RZ ;
        /*24a0*/                   IMAD.WIDE.U32 R10, R21, UR8, R10 ;
        /*24b0*/                   IMAD R14, R14, UR8, RZ ;
        /*24c0*/                   IADD3 R26, P2, PT, R19, R10, RZ ;
        /*24d0*/                   IMAD R18, R17, UR5, R18 ;
        /*24e0*/                   SHF.R.S32.HI R17, RZ, 0x1f, R19 ;
        /*24f0*/                   IMAD R14, R21, UR5, R14 ;
        /*2500*/                   IADD3.X R25, PT, PT, R13, R9, R18, P0, !PT ;
        /*2510*/                   IADD3.X R27, PT, PT, R17, R11, R14, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2520*/                   IADD3 R41, P2, PT, R68, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2530*/                   STS.128 [R65+UR4+0x2400], R24 ;
        /*2540*/                   NOP ;
        /*2550*/                   LDS.128 R8, [R64+UR4+0x2400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2560*/                   IMAD.X R40, RZ, RZ, R7, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2570*/                   ISETP.GE.U32.AND P0, PT, R41, R70.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2580*/                   LDS.128 R12, [R64+UR4+0x2480] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2590*/                   ISETP.GE.U32.AND P2, PT, R31, R70, PT ;
        /*25a0*/                   ISETP.GE.U32.AND.EX P3, PT, R40, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*25b0*/                   LDS.128 R16, [R64+UR4+0x2500] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*25c0*/                   LOP3.LUT R25, R5, 0x18, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*25d0*/                   SEL R24, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*25e0*/                   LDS.128 R20, [R64+UR4+0x2580] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*25f0*/                   ISETP.GE.U32.AND.EX P3, PT, R7, RZ, PT, P2 ;
        /*2600*/                   ISETP.GE.U32.AND P2, PT, R25, R70.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2610*/                   LDS.128 R32, [R64+UR4+0x2540] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2620*/                   SEL R25, RZ, 0x10, P3 ;
        /*2630*/                   SEL R24, R24, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2640*/                   LDS.128 R36, [R64+UR4+0x25c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2650*/                   SEL R25, R25, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2660*/                   ISETP.GE.U32.AND P0, PT, R29, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2670*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2680*/                   LDS.128 R28, [R64+UR4+0x24c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2690*/                   LOP3.LUT R27, R5, 0x20, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*26a0*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
        /*26b0*/                   ISETP.GE.U32.AND P3, PT, R27, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*26c0*/                   LOP3.LUT R27, R5, 0x28, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*26d0*/                   SEL R42, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*26e0*/                   ISETP.GE.U32.AND.EX P3, PT, R7, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*26f0*/                   SEL R42, R42, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2700*/                   IADD3 R8, P4, PT, R67, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2710*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2720*/                   IADD3 R12, P5, PT, R67, R12, RZ ;
        /*2730*/                   IMAD.X R9, RZ, RZ, R9, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2740*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2750*/                   ISETP.GE.U32.AND P0, PT, R43, R70.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2760*/                   IMAD.X R13, RZ, RZ, R13, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2770*/                   ISETP.GE.U32.AND P5, PT, R27, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2780*/                   LDS.128 R24, [R64+UR4+0x2440] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2790*/                   LOP3.LUT R43, R5, 0x38, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*27a0*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*27b0*/              @!PT LDS RZ, [RZ] ;
        /*27c0*/              @!PT LDS RZ, [RZ] ;
        /*27d0*/              @!PT LDS RZ, [RZ] ;
        /*27e0*/                   LDGSTS.E.BYPASS.128 [R63], desc[UR10][R8.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27f0*/                   IADD3 R16, P6, PT, R67, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2800*/                   LDGSTS.E.BYPASS.128 [R63+0x400], desc[UR10][R12.64], P4 ;
        /*2810*/                   ISETP.NE.U32.AND P4, PT, R42, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2820*/                   IMAD.X R17, RZ, RZ, R17, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2830*/                   SEL R42, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2840*/                   IADD3 R20, P6, PT, R67, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2850*/                   SEL R42, R42, RZ, !P1 ;
        /*2860*/                   SEL R8, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2870*/                   IMAD.X R21, RZ, RZ, R21, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2880*/                   LOP3.LUT R9, R5, 0xc, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2890*/                   ISETP.GE.U32.AND.EX P3, PT, R7, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*28a0*/                   LDGSTS.E.BYPASS.128 [R63+0x800], desc[UR10][R16.64], P4 ;
        /*28b0*/                   SEL R8, R8, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*28c0*/                   ISETP.GE.U32.AND P5, PT, R9, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*28d0*/                   SEL R9, RZ, 0x10, P3 ;
        /*28e0*/                   ISETP.NE.U32.AND P4, PT, R8, RZ, PT ;
        /*28f0*/                   ISETP.NE.U32.AND P6, PT, R42, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2900*/                   IADD3 R8, P3, PT, R67, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2910*/                   ISETP.GE.U32.AND P2, PT, R43, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2920*/                   SEL R10, R9, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2930*/                   IMAD.X R9, RZ, RZ, R11, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2940*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2950*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*2960*/                   SEL R10, RZ, 0x10, P0 ;
        /*2970*/                   LDGSTS.E.BYPASS.128 [R63+0xc00], desc[UR10][R20.64], P6 ;
        /*2980*/                   SEL R12, RZ, 0x10, P2 ;
        /*2990*/                   SEL R11, R10, RZ, !P1 ;
        /*29a0*/                   LDGSTS.E.BYPASS.128 [R63+0x1000], desc[UR10][R8.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29b0*/                   IADD3 R10, P0, PT, R67.reuse, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29c0*/                   SEL R13, R12, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29d0*/                   IADD3 R12, P6, PT, R67, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29e0*/                   ISETP.NE.U32.AND P2, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29f0*/                   IMAD.X R11, RZ, RZ, R15, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a00*/                   ISETP.NE.U32.AND P0, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a10*/                   IMAD.X R13, RZ, RZ, R19, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a20*/                   LOP3.LUT R15, R5, 0x1c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a30*/                   IADD3 R14, P6, PT, R67, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a40*/                   LDGSTS.E.BYPASS.128 [R63+0x1400], desc[UR10][R10.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2a50*/                   ISETP.GE.U32.AND P3, PT, R15, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a60*/                   LOP3.LUT R17, R5, 0x14, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a70*/                   IMAD.X R15, RZ, RZ, R23, P6 ;
        /*2a80*/                   IADD3 R8, P6, PT, R67, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a90*/                   LDGSTS.E.BYPASS.128 [R63+0x1800], desc[UR10][R12.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2aa0*/                   IADD3 R41, P2, PT, R41, 0x4, RZ ;
        /*2ab0*/                   ISETP.GE.U32.AND.EX P5, PT, R7, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ac0*/                   IMAD.X R9, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ad0*/                   ISETP.GE.U32.AND P4, PT, R17, R70, PT ;
        /*2ae0*/                   IMAD.X R40, RZ, RZ, R40, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2af0*/                   IADD3 R10, P6, PT, R67, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2b00*/                   LDGSTS.E.BYPASS.128 [R63+0x1c00], desc[UR10][R14.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b10*/                   ISETP.GE.U32.AND P2, PT, R41, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2b20*/                   SEL R16, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b30*/                   IMAD.X R11, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b40*/                   LOP3.LUT R13, R5, 0x2c, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b50*/                   IADD3 R12, P6, PT, R67, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b60*/                   ISETP.GE.U32.AND P5, PT, R13, R70, PT ;
        /*2b70*/                   ISETP.GE.U32.AND.EX P4, PT, R7, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b80*/                   IMAD.X R13, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b90*/                   LOP3.LUT R17, R5, 0x24, R68, 0xfe, !PT ;
        /*2ba0*/                   LOP3.LUT R15, R5, 0x3c, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2bb0*/                   IADD3 R14, P6, PT, R67, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2bc0*/                   ISETP.GE.U32.AND.EX P2, PT, R40, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2bd0*/                   SEL R20, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2be0*/                   ISETP.GE.U32.AND P0, PT, R17, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2bf0*/                   LOP3.LUT R19, R5, 0x34, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c00*/                   ISETP.GE.U32.AND P4, PT, R15, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c10*/                   IMAD.X R15, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c20*/                   SEL R17, RZ, 0x10, P2 ;
        /*2c30*/                   SEL R18, R16, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c40*/                   ISETP.GE.U32.AND.EX P3, PT, R7, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c50*/                   IADD3 R16, P6, PT, R67, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c60*/                   ISETP.GE.U32.AND P2, PT, R19, R70, PT ;
        /*2c70*/                   ISETP.GE.U32.AND.EX P0, PT, R7, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c80*/                   SEL R19, R17, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c90*/                   IMAD.X R17, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ca0*/                   SEL R22, RZ, 0x10, P3 ;
        /*2cb0*/                   ISETP.NE.U32.AND P3, PT, R18, RZ, PT ;
        /*2cc0*/                   SEL R23, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2cd0*/                   IADD3 R18, P6, PT, R67, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ce0*/                   ISETP.NE.U32.AND P0, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2cf0*/                   ISETP.GE.U32.AND.EX P5, PT, R7, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d00*/                   IMAD.X R19, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d10*/                   SEL R21, R20, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d20*/                   IADD3 R20, P6, PT, R67, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d30*/                   SEL R24, RZ, 0x10, P5 ;
        /*2d40*/                   SEL R22, R22, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2d50*/                   ISETP.GE.U32.AND.EX P2, PT, R7, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d60*/                   LDGSTS.E.BYPASS.128 [R62], desc[UR10][R8.64], P0 ;
        /*2d70*/                   ISETP.NE.U32.AND P5, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d80*/                   IMAD.X R21, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d90*/                   SEL R23, R23, RZ, !P1 ;
        /*2da0*/                   LDGSTS.E.BYPASS.128 [R62+0x400], desc[UR10][R10.64], P3 ;
        /*2db0*/                   SEL R24, R24, RZ, !P1 ;
        /*2dc0*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*2dd0*/                   SEL R22, RZ, 0x10, P2 ;
        /*2de0*/                   ISETP.NE.U32.AND P2, PT, R23, RZ, PT ;
        /*2df0*/                   ISETP.NE.U32.AND P0, PT, R24, RZ, PT ;
        /*2e00*/                   LDGSTS.E.BYPASS.128 [R62+0x800], desc[UR10][R12.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e10*/                   ISETP.GE.U32.AND.EX P4, PT, R7, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e20*/                   SEL R23, R22, RZ, !P1 ;
        /*2e30*/                   SEL R25, RZ, 0x10, P4 ;
        /*2e40*/                   LDGSTS.E.BYPASS.128 [R62+0xc00], desc[UR10][R14.64], P6 ;
        /*2e50*/                   ISETP.NE.U32.AND P3, PT, R23, RZ, PT ;
        /*2e60*/                   SEL R25, R25, RZ, !P1 ;
        /*2e70*/                   LDGSTS.E.BYPASS.128 [R62+0x1000], desc[UR10][R16.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e80*/                   IADD3 R22, P1, PT, R67, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e90*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
        /*2ea0*/                   LDGSTS.E.BYPASS.128 [R62+0x1400], desc[UR10][R18.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2eb0*/                   IADD3 R6, P0, PT, R6, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ec0*/                   IMAD.X R23, RZ, RZ, R39, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ed0*/                   IADD3 R5, P1, PT, R5, 0x40, RZ ;
        /*2ee0*/                   IADD3 R72, P2, PT, R72, 0x100, RZ ;
        /*2ef0*/                   IMAD.X R3, RZ, RZ, R3, P0 ;
        /*2f00*/                   ISETP.NE.U32.AND P0, PT, R69, R6, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f10*/                   LDGSTS.E.BYPASS.128 [R62+0x1800], desc[UR10][R20.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f20*/                   IMAD.X R7, RZ, RZ, R7, P1 ;
        /*2f30*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R3, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f40*/                   LDGSTS.E.BYPASS.128 [R62+0x1c00], desc[UR10][R22.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f50*/                   IMAD.X R71, RZ, RZ, R73, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f60*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f70*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*2f80*/                   DEPBAR.LE SB0, 0x0 ;
        /*2f90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2fa0*/                   EXIT ;
.L_x_2:
        /*2fb0*/                   BRA `(.L_x_2);
        /*2fc0*/                   NOP;
        /*2fd0*/                   NOP;
        /*2fe0*/                   NOP;
        /*2ff0*/                   NOP;
        /*3000*/                   NOP;
        /*3010*/                   NOP;
        /*3020*/                   NOP;
        /*3030*/                   NOP;
        /*3040*/                   NOP;
        /*3050*/                   NOP;
        /*3060*/                   NOP;
        /*3070*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
