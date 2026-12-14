// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/e4b9ee6c.ptx
// PTX SHA-256 5ba79ee9d12ff26a5a52167fc8751c3a5e968b91c5e2c0f5ecf5765181b40dba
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
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0020*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 50
        /*0030*/                   S2UR UR12, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0040*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0050*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0060*/                   ULEA UR4, UP0, UR12, UR4, 0x2 ;
        /*0070*/                   ULEA.HI.X UR5, UR12, UR5, URZ, 0x2, UP0 ;
        /*0080*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*0090*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
        /*00a0*/                   LDG.E R69, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00b0*/                   S2R R37, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*00c0*/                   IMAD.SHL.U32 R3, R37, 0x40, RZ ;
        /*00d0*/                   ISETP.GE.AND P0, PT, R3, R69, PT ;
        /*00e0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*00f0*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0100*/                   LDCU.64 UR4, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0110*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0120*/                   IADD3 R2, PT, PT, R69, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0130*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0140*/                   LDCU UR6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0150*/                   ACQBULK ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0160*/                   SHF.R.S32.HI R5, RZ, 0x1f, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0170*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0180*/                   LEA.HI R5, R5, R2, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0190*/                   IADD3 R2, PT, PT, R37, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*01a0*/                   LDCU.64 UR14, c[0x0][0x388] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*01b0*/                   SHF.R.S32.HI R5, RZ, 0x6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*01c0*/                   UIMAD UR4, UR12, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*01d0*/                   IMNMX R2, R2, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01e0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*01f0*/                   IMNMX R70, R2, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0200*/                   SHF.R.U32.HI R68, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0210*/                   IMAD.SHL.U32 R67, R0.reuse, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0220*/                   LOP3.LUT R66, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0230*/                   SGXT.U32 R68, R68, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0240*/                   LOP3.LUT R12, R3.reuse, 0x1f, R0, 0xf8, !PT ;
        /*0250*/                   LOP3.LUT R14, R3, 0x20, R66, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0260*/                   IMAD R7, R68, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0270*/                   UIMAD UR5, UR12, UR6, URZ ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0280*/                   IMAD.HI.U32 R5, R12, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0290*/                   LOP3.LUT R67, R67, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02a0*/                   IADD3 R6, P0, P1, R7, UR4, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*02b0*/                   ULEA UR6, UP0, UR5, UR8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02c0*/                   SHF.R.S32.HI R4, RZ, 0x1f, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*02d0*/                   SHF.R.U32.HI R15, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02e0*/                   IADD3.X R7, PT, PT, R4, UR7, R9, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*02f0*/                   IMAD.HI.U32 R4, R14, -0xf0f0f0f, RZ ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0300*/                   ISETP.GE.AND P0, PT, R37, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0310*/                   ULEA.HI.X.SX32 UR7, UR5, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0320*/                   IMNMX.U32 R2, R15, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0330*/                   SHF.R.U32.HI R13, RZ, 0x8, R4 ;
        /*0340*/                   ISETP.LT.U32.AND P1, PT, R12, R69.reuse, !P0 ;
        /*0350*/                   ISETP.LT.U32.AND P2, PT, R14, R69, !P0 ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0360*/                   S2UR UR5, SR_CgaCtaId ;
        /*0370*/                   IMNMX.U32 R11, R13, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0380*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0390*/                   LEA R8, P4, R2, UR6, 0x2 ;
        /*03a0*/                   LEA R10, P5, R11, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03b0*/                   IADD3 R4, P3, PT, R67, R6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03c0*/                   LEA.HI.X R9, R2, UR7, RZ, 0x2, P4 ;
        /*03d0*/                   LEA.HI.X R11, R11, UR7, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03e0*/                   IMAD.X R5, RZ, RZ, R7, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*03f0*/               @P1 LDG.E R16, desc[UR10][R8.64] ;
        /*0400*/               @P2 LDG.E R17, desc[UR10][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0410*/                   LDG.E.128 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0420*/                   LOP3.LUT R64, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0430*/                   IMAD R14, R13, -0x110, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0440*/                   IMAD.SHL.U32 R13, R66, 0x20, RZ ;
        /*0450*/                   IMAD.SHL.U32 R50, R64, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0460*/                   IMAD R12, R15, -0x110, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0470*/                   IMAD R21, R14, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0480*/                   LOP3.LUT R2, R13, R50, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0490*/                   IMAD R19, R12, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*04a0*/                   UMOV UR4, 0x400 ;
        /*04b0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04c0*/                   SHF.R.S32.HI R25, RZ, 0x1f, R21 ;
        /*04d0*/                   SHF.R.S32.HI R23, RZ, 0x1f, R19 ;
        /*04e0*/                   IMAD.SHL.U32 R65, R66, 0x10, RZ ;
        /*04f0*/                   IMAD.SHL.U32 R64, R64, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0500*/                   LOP3.LUT R63, R65, R64, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0510*/                   LOP3.LUT R36, R3, 0x30, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0520*/                   IADD3 R63, PT, PT, R63, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0530*/                   LOP3.LUT R38, R3, 0x38, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0540*/                   LOP3.LUT R61, R65, 0x240, R64, 0x96, !PT ;
        /*0550*/                   IADD3 R61, PT, PT, R61, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0560*/                   IMAD.WIDE R12, R16, UR8, RZ ;
        /*0570*/                   IMAD.WIDE R14, R17, UR8, RZ ;
        /*0580*/                   IADD3 R19, P1, P2, R19, UR14, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0590*/                   F2FP.F16.E4M3.UNPACK_B R8, R4.reuse ;
        /*05a0*/                   F2FP.F16.E4M3.UNPACK_B R9, R4.H1 ;
        /*05b0*/                   F2FP.F16.E4M3.UNPACK_B R10, R5.reuse ;
        /*05c0*/                   F2FP.F16.E4M3.UNPACK_B R11, R5.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05d0*/                   IADD3 R21, P3, P4, R21, UR14, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05e0*/                   F2FP.F16.E4M3.UNPACK_B R4, R6.reuse ;
        /*05f0*/                   F2FP.F16.E4M3.UNPACK_B R5, R6.H1 ;
        /*0600*/                   F2FP.F16.E4M3.UNPACK_B R6, R7.reuse ;
        /*0610*/                   F2FP.F16.E4M3.UNPACK_B R7, R7.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0620*/                   IADD3.X R12, PT, PT, R23, UR15, R13, P1, P2 ;
        /*0630*/                   IADD3.X R14, PT, PT, R25, UR15, R15, P3, P4 ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0640*/                   STS.128 [R2+UR4+0x2010], R4 ;
        /*0650*/                   STS.128 [R2+UR4+0x2000], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0660*/                   IMAD.MOV.U32 R4, RZ, RZ, R19 ;
        /*0670*/                   IMAD.MOV.U32 R5, RZ, RZ, R12 ;
        /*0680*/                   IMAD.MOV.U32 R6, RZ, RZ, R21 ;
        /*0690*/                   IMAD.MOV.U32 R7, RZ, RZ, R14 ;
        /*06a0*/                   STS.128 [R65+UR4+0x2400], R4 ;
        /*06b0*/                   NOP ;
        /*06c0*/                   LDS.128 R20, [R64+UR4+0x2400] ;
        /*06d0*/                   LDS.128 R24, [R64+UR4+0x2480] ;
        /*06e0*/                   LDS.128 R28, [R64+UR4+0x2500] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*06f0*/                   LOP3.LUT R2, R3.reuse, 0x10, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0700*/                   LOP3.LUT R8, R68, R3, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0710*/                   LDS.128 R32, [R64+UR4+0x2580] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0720*/                   LOP3.LUT R4, R3, 0x18, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0730*/                   ISETP.GE.U32.AND P5, PT, R2, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0740*/                   LDS.128 R12, [R64+UR4+0x2540] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0750*/                   ISETP.GE.U32.AND P2, PT, R8, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0760*/                   SEL R2, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0770*/                   LDS.128 R16, [R64+UR4+0x25c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0780*/                   LOP3.LUT R10, R3.reuse, 0x8, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0790*/                   ISETP.GE.U32.AND P3, PT, R4, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*07a0*/                   LOP3.LUT R4, R3, 0x28, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*07b0*/                   SEL R5, R2, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*07c0*/                   ISETP.GE.U32.AND P1, PT, R10, R69.reuse, PT ;
        /*07d0*/                   ISETP.GE.U32.AND P0, PT, R4, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07e0*/                   LDS.128 R8, [R64+UR4+0x24c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*07f0*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0800*/                   LOP3.LUT R6, R3, 0x20, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0810*/                   SEL R4, R2, RZ, !P1 ;
        /*0820*/                   SEL R5, R2, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0830*/                   IADD3 R20, P6, PT, R67.reuse, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0840*/                   ISETP.GE.U32.AND P2, PT, R6, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0850*/                   IADD3 R24, P5, PT, R67, R24, RZ ;
        /*0860*/                   IMAD.X R21, RZ, RZ, R21, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0870*/                   ISETP.NE.U32.AND P1, PT, R4, RZ, PT ;
        /*0880*/                   ISETP.NE.U32.AND P6, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0890*/                   LDS.128 R4, [R64+UR4+0x2440] ;
        /*08a0*/                   IMAD.X R25, RZ, RZ, R25, P5 ;
        /*08b0*/                   IADD3 R28, P5, PT, R67, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08c0*/              @!PT LDS RZ, [RZ] ;
        /*08d0*/              @!PT LDS RZ, [RZ] ;
        /*08e0*/              @!PT LDS RZ, [RZ] ;
        /*08f0*/                   LDGSTS.E.BYPASS.128 [R63], desc[UR10][R20.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0900*/                   IMAD.X R29, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0910*/                   ISETP.GE.U32.AND P4, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0920*/                   LDGSTS.E.BYPASS.128 [R63+0x400], desc[UR10][R24.64], P1 ;
        /*0930*/                   SEL R36, R2, RZ, !P3 ;
        /*0940*/                   LDGSTS.E.BYPASS.128 [R63+0x800], desc[UR10][R28.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0950*/                   IADD3 R20, P6, PT, R67.reuse, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0960*/                   ISETP.NE.U32.AND P1, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0970*/                   IADD3 R32, P5, PT, R67.reuse, R32, RZ ;
        /*0980*/                   IMAD.X R21, RZ, RZ, R23, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0990*/                   SEL R23, R2.reuse, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09a0*/                   IADD3 R22, P6, PT, R67, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09b0*/                   SEL R25, R2, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09c0*/                   IMAD.X R33, RZ, RZ, R33, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09d0*/                   ISETP.NE.U32.AND P0, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09e0*/                   IMAD.X R23, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*09f0*/                   LOP3.LUT R36, R68, 0x4, R3, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a00*/                   IADD3 R24, P6, PT, R67, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a10*/                   LDGSTS.E.BYPASS.128 [R63+0xc00], desc[UR10][R32.64], P1 ;
        /*0a20*/                   SEL R26, R2, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a30*/                   ISETP.GE.U32.AND P3, PT, R38, R69.reuse, PT ;
        /*0a40*/                   ISETP.GE.U32.AND P5, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a50*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a60*/                   IMAD.X R25, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a70*/                   ISETP.NE.U32.AND P1, PT, R26, RZ, PT ;
        /*0a80*/                   LDGSTS.E.BYPASS.128 [R63+0x1000], desc[UR10][R20.64], P0 ;
        /*0a90*/                   SEL R27, R2, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0aa0*/                   IADD3 R26, P6, PT, R67, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ab0*/                   LOP3.LUT R28, R3, 0x14, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ac0*/                   SEL R29, R2, RZ, !P5 ;
        /*0ad0*/                   ISETP.NE.U32.AND P3, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ae0*/                   IMAD.X R27, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0af0*/                   ISETP.GE.U32.AND P0, PT, R28, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b00*/                   LDGSTS.E.BYPASS.128 [R63+0x1400], desc[UR10][R22.64], P4 ;
        /*0b10*/                   ISETP.NE.U32.AND P6, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b20*/                   IADD3 R28, P5, PT, R67, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b30*/                   LDGSTS.E.BYPASS.128 [R63+0x1800], desc[UR10][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b40*/                   LOP3.LUT R36, R3, 0xc, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b50*/                   IMAD.X R29, RZ, RZ, R5, P5 ;
        /*0b60*/                   IADD3 R4, P5, PT, R67, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b70*/                   LDGSTS.E.BYPASS.128 [R63+0x1c00], desc[UR10][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b80*/                   LOP3.LUT R30, R3, 0x1c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b90*/                   ISETP.GE.U32.AND P2, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ba0*/                   IMAD.X R5, RZ, RZ, R9, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bb0*/                   LDGSTS.E.BYPASS.128 [R61], desc[UR10][R28.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bc0*/                   IADD3 R8, P5, PT, R67.reuse, R12, RZ ;
        /*0bd0*/                   IADD3 R12, P6, PT, R67, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0be0*/                   ISETP.GE.U32.AND P4, PT, R30, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bf0*/                   SEL R16, R2.reuse, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c00*/                   IMAD.X R9, RZ, RZ, R13, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c10*/                   LOP3.LUT R20, R3, 0x24, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c20*/                   SEL R21, R2.reuse, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c30*/                   IADD3 R6, P0, PT, R67, R6, RZ ;
        /*0c40*/                   IMAD.X R13, RZ, RZ, R17, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c50*/                   SEL R17, R2, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c60*/                   LOP3.LUT R30, R3, 0x2c, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c70*/                   IMAD.X R7, RZ, RZ, R7, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c80*/                   ISETP.GE.U32.AND P3, PT, R20, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c90*/                   ISETP.NE.U32.AND P4, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ca0*/                   LOP3.LUT R20, R3.reuse, 0x34, R68.reuse, 0xfe, !PT ;
        /*0cb0*/                   LOP3.LUT R22, R3, 0x3c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cc0*/                   IADD3 R10, P6, PT, R67, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cd0*/                   ISETP.NE.U32.AND P0, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ce0*/                   ISETP.GE.U32.AND P1, PT, R30, R69.reuse, PT ;
        /*0cf0*/                   ISETP.GE.U32.AND P2, PT, R20, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d00*/                   LDGSTS.E.BYPASS.128 [R61+0x400], desc[UR10][R4.64], P4 ;
        /*0d10*/                   SEL R16, R2, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d20*/                   IMAD.X R11, RZ, RZ, R11, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d30*/                   ISETP.GE.U32.AND P5, PT, R22, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d40*/                   IADD3 R14, P3, PT, R67, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d50*/                   SEL R20, R2.reuse, RZ, !P1 ;
        /*0d60*/                   LDGSTS.E.BYPASS.128 [R61+0x800], desc[UR10][R8.64], P0 ;
        /*0d70*/                   ISETP.NE.U32.AND P6, PT, R17, RZ, PT ;
        /*0d80*/                   SEL R17, R2.reuse, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d90*/                   IMAD.X R15, RZ, RZ, R15, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0da0*/                   SEL R2, R2, RZ, !P5 ;
        /*0db0*/                   ISETP.NE.U32.AND P1, PT, R16, RZ, PT ;
        /*0dc0*/                   ISETP.NE.U32.AND P3, PT, R20, RZ, PT ;
        /*0dd0*/                   ISETP.NE.U32.AND P5, PT, R17, RZ, PT ;
        /*0de0*/                   ISETP.NE.U32.AND P4, PT, R2, RZ, PT ;
        /*0df0*/                   LDGSTS.E.BYPASS.128 [R61+0xc00], desc[UR10][R12.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0e00*/                   ISETP.GE.AND P0, PT, R37, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e10*/                   IADD3 R16, P2, PT, R67, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e20*/                   LDGSTS.E.BYPASS.128 [R61+0x1000], desc[UR10][R6.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e30*/                   IMAD.X R17, RZ, RZ, R19, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e40*/                   LDGSTS.E.BYPASS.128 [R61+0x1400], desc[UR10][R10.64], P3 ;
        /*0e50*/                   LDGSTS.E.BYPASS.128 [R61+0x1800], desc[UR10][R14.64], P5 ;
        /*0e60*/                   LDGSTS.E.BYPASS.128 [R61+0x1c00], desc[UR10][R16.64], P4 ;
        /*0e70*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0e80*/               @P0 BRA `(.L_x_0) ;
        /*0e90*/                   LDC R2, c[0x0][0x3bc] ;
        /*0ea0*/                   LDCU.64 UR14, c[0x0][0x3a0] ;
        /*0eb0*/                   IMAD.WIDE.U32 R4, R37, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0ec0*/                   IADD3 R62, PT, PT, R70, -0x1, RZ ;
        /*0ed0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0ee0*/                   IMAD.WIDE.U32 R6, R66, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ef0*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f00*/                   LOP3.LUT R9, R4, R6, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0f10*/                   IMAD.SHL.U32 R6, R0, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f20*/                   LOP3.LUT R4, R5, R7, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0f30*/                   SHF.R.S32.HI R5, RZ, 0x2, R0.reuse ;
        /*0f40*/                   LOP3.LUT R11, R6, 0x60, RZ, 0xc0, !PT ;
        /*0f50*/                   SGXT R5, R5, 0x1 ;
        /*0f60*/                   LOP3.LUT R48, R11, 0x1c, R0, 0xf8, !PT ;
        /*0f70*/                   LOP3.LUT R50, R50, 0x84, R5, 0xf8, !PT ;
        /*0f80*/                   IMAD R2, R2, UR12, RZ ;
        /*0f90*/                   LOP3.LUT R6, R48, 0x84, RZ, 0x3c, !PT ;
        /*0fa0*/                   LOP3.LUT R49, R50, 0x4, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fb0*/                   LEA R72, P0, R2, R9, 0x2 ;
        /*0fc0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R2 ;
        /*0fd0*/                   LEA.HI.X R7, R2, R4, R7, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0fe0*/                   IMAD.SHL.U32 R4, R0, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0ff0*/                   IADD3 R72, P0, PT, R72, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1000*/                   LOP3.LUT R2, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1010*/                   IADD3.X R71, PT, PT, R7, UR15, RZ, P0, !PT ;
        /*1020*/                   IMAD.MOV.U32 R7, RZ, RZ, R37 ;
        /*1030*/                   IADD3 R5, P0, PT, R3, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1040*/                   LOP3.LUT R3, R4, 0x300, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1050*/                   SHF.R.S32.HI R4, RZ, 0x1f, R69 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1060*/                   IMAD R54, R2.reuse, 0x8, R3 ;
        /*1070*/                   IMAD.SHL.U32 R2, R2, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1080*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1090*/                   LOP3.LUT R53, R54, 0x20, RZ, 0x3c, !PT ;
        /*10a0*/                   LOP3.LUT R9, R2, R67, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*10b0*/                   LEA.HI.X R2, R37, RZ, RZ, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*10c0*/                   LOP3.LUT R60, R9, 0x10, R0, 0x78, !PT ;
        /*10d0*/                   LOP3.LUT R52, R54.reuse, 0x40, RZ, 0x3c, !PT ;
        /*10e0*/                   LOP3.LUT R51, R54, 0x60, RZ, 0x3c, !PT ;
        /*10f0*/                   LOP3.LUT R57, R60.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1100*/                   LOP3.LUT R56, R60.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1110*/                   LOP3.LUT R55, R60, 0x60, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1120*/                   DEPBAR.LE SB0, 0x0 ;
        /*1130*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1140*/                   IMAD.MOV.U32 R73, RZ, RZ, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1150*/                   LDS.64 R40, [R54+UR4+0x2000] ;
        /*1160*/                   LDS.64 R42, [R53+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1170*/                   LDSM.16.M88.4 R12, [R60+UR4] ;
        /*1180*/                   LDSM.16.M88.4 R8, [R60+UR4+0x800] ;
        /*1190*/                   LDSM.16.M88.4 R36, [R60+UR4+0x1000] ;
        /*11a0*/                   LDSM.16.M88.4 R24, [R60+UR4+0x1800] ;
        /*11b0*/                   IMAD.MOV.U32 R20, RZ, RZ, R40 ;
        /*11c0*/                   IMAD.MOV.U32 R44, RZ, RZ, R40 ;
        /*11d0*/                   IMAD.MOV.U32 R21, RZ, RZ, R42.reuse ;
        /*11e0*/                   IMAD.MOV.U32 R45, RZ, RZ, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*11f0*/                   F2FP.F16.E4M3.UNPACK_B R16, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1200*/                   IMAD.MOV.U32 R42, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1210*/                   F2FP.F16.E4M3.UNPACK_B R17, R13 ;
        /*1220*/                   F2FP.F16.E4M3.UNPACK_B R18, R14 ;
        /*1230*/                   F2FP.F16.E4M3.UNPACK_B R19, R15 ;
        /*1240*/                   F2FP.F16.E4M3.UNPACK_B R32, R8 ;
        /*1250*/                   F2FP.F16.E4M3.UNPACK_B R33, R9 ;
        /*1260*/                   F2FP.F16.E4M3.UNPACK_B R34, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1270*/                   HMMA.16816.F32 R16, R16, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1280*/                   F2FP.F16.E4M3.UNPACK_B R35, R11 ;
        /*1290*/                   F2FP.F16.E4M3.UNPACK_B R28, R36 ;
        /*12a0*/                   F2FP.F16.E4M3.UNPACK_B R29, R37 ;
        /*12b0*/                   F2FP.F16.E4M3.UNPACK_B R30, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*12c0*/                   HMMA.16816.F32 R32, R32, R20.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*12d0*/                   F2FP.F16.E4M3.UNPACK_B R31, R39 ;
        /*12e0*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*12f0*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
        /*1300*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1310*/                   HMMA.16816.F32 R28, R28, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1320*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1330*/                   IMAD.MOV.U32 R20, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1340*/                   F2FP.F16.E4M3.UNPACK_B R8, R8.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1350*/                   IMAD.MOV.U32 R21, RZ, RZ, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1360*/                   F2FP.F16.E4M3.UNPACK_B R9, R9.H1 ;
        /*1370*/                   F2FP.F16.E4M3.UNPACK_B R10, R10.H1 ;
        /*1380*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1390*/                   HMMA.16816.F32 R16, R12, R20, R16 ;
        /*13a0*/                   IMAD.MOV.U32 R12, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*13b0*/                   F2FP.F16.E4M3.UNPACK_B R20, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*13c0*/                   IMAD.MOV.U32 R13, RZ, RZ, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*13d0*/                   F2FP.F16.E4M3.UNPACK_B R21, R25 ;
        /*13e0*/                   F2FP.F16.E4M3.UNPACK_B R22, R26 ;
        /*13f0*/                   F2FP.F16.E4M3.UNPACK_B R23, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1400*/                   HMMA.16816.F32 R32, R8, R12, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1410*/                   LDS.64 R8, [R52+UR4+0x2000] ;
        /*1420*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1430*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1440*/                   LDS.64 R10, [R51+UR4+0x2000] ;
        /*1450*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1460*/                   HMMA.16816.F32 R20, R20, R44, RZ ;
        /*1470*/                   LDSM.16.M88.4 R12, [R57+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1480*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1490*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14a0*/                   LDSM.16.M88.4 R44, [R57+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14b0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*14c0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14d0*/                   HMMA.16816.F32 R28, R36, R42.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14e0*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14f0*/                   LDSM.16.M88.4 R36, [R57+UR4+0x1000] ;
        /*1500*/                   HMMA.16816.F32 R20, R24, R42, R20 ;
        /*1510*/                   LDSM.16.M88.4 R40, [R57+UR4+0x1800] ;
        /*1520*/                   IMAD.MOV.U32 R58, RZ, RZ, R8 ;
        /*1530*/                   IMAD.MOV.U32 R59, RZ, RZ, R10 ;
        /*1540*/                   IMAD.MOV.U32 R10, RZ, RZ, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1550*/                   F2FP.F16.E4M3.UNPACK_B R24, R12 ;
        /*1560*/                   F2FP.F16.E4M3.UNPACK_B R25, R13 ;
        /*1570*/                   F2FP.F16.E4M3.UNPACK_B R26, R14 ;
        /*1580*/                   F2FP.F16.E4M3.UNPACK_B R27, R15 ;
        /*1590*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*15a0*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
        /*15b0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*15c0*/                   HMMA.16816.F32 R16, R24, R58, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15d0*/                   F2FP.F16.E4M3.UNPACK_B R24, R44 ;
        /*15e0*/                   F2FP.F16.E4M3.UNPACK_B R25, R45 ;
        /*15f0*/                   F2FP.F16.E4M3.UNPACK_B R26, R46 ;
        /*1600*/                   F2FP.F16.E4M3.UNPACK_B R27, R47 ;
        /*1610*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
        /*1620*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1630*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1640*/                   HMMA.16816.F32 R32, R24, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1650*/                   F2FP.F16.E4M3.UNPACK_B R24, R36 ;
        /*1660*/                   F2FP.F16.E4M3.UNPACK_B R25, R37 ;
        /*1670*/                   F2FP.F16.E4M3.UNPACK_B R26, R38 ;
        /*1680*/                   F2FP.F16.E4M3.UNPACK_B R27, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1690*/                   HMMA.16816.F32 R16, R12, R10, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16a0*/                   LDS.64 R14, [R54+UR4+0x2080] ;
        /*16b0*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*16c0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*16d0*/                   LDS.64 R12, [R53+UR4+0x2080] ;
        /*16e0*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16f0*/                   HMMA.16816.F32 R28, R24, R58, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1700*/                   F2FP.F16.E4M3.UNPACK_B R24, R40 ;
        /*1710*/                   F2FP.F16.E4M3.UNPACK_B R25, R41 ;
        /*1720*/                   F2FP.F16.E4M3.UNPACK_B R26, R42 ;
        /*1730*/                   F2FP.F16.E4M3.UNPACK_B R27, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1740*/                   HMMA.16816.F32 R32, R44, R10, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1750*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1760*/                   LDSM.16.M88.4 R44, [R56+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1770*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*1780*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1790*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17a0*/                   HMMA.16816.F32 R20, R24, R58, R20 ;
        /*17b0*/                   LDSM.16.M88.4 R24, [R56+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*17c0*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*17d0*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
        /*17e0*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17f0*/                   HMMA.16816.F32 R28, R36, R10, R28 ;
        /*1800*/                   IMAD.MOV.U32 R36, RZ, RZ, R9 ;
        /*1810*/                   IMAD.MOV.U32 R37, RZ, RZ, R11 ;
        /*1820*/                   LDSM.16.M88.4 R8, [R56+UR4+0x1000] ;
        /*1830*/                   IMAD.MOV.U32 R58, RZ, RZ, R14 ;
        /*1840*/                   HMMA.16816.F32 R40, R40, R36, R20 ;
        /*1850*/                   LDSM.16.M88.4 R20, [R56+UR4+0x1800] ;
        /*1860*/                   IMAD.MOV.U32 R59, RZ, RZ, R12 ;
        /*1870*/                   IMAD.MOV.U32 R12, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1880*/                   F2FP.F16.E4M3.UNPACK_B R36, R24 ;
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R37, R25 ;
        /*18a0*/                   F2FP.F16.E4M3.UNPACK_B R38, R26 ;
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R39, R27 ;
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18f0*/                   HMMA.16816.F32 R16, R36, R58, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R36, R44 ;
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R37, R45 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R38, R46 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R39, R47 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1970*/                   HMMA.16816.F32 R32, R36, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R36, R8 ;
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R37, R9 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R38, R10 ;
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R39, R11 ;
        /*19c0*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R8, R8.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19f0*/                   HMMA.16816.F32 R28, R36, R58, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R36, R20 ;
        /*1a10*/                   F2FP.F16.E4M3.UNPACK_B R37, R21 ;
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R38, R22 ;
        /*1a30*/                   F2FP.F16.E4M3.UNPACK_B R39, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a40*/                   HMMA.16816.F32 R32, R44, R12, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a50*/                   F2FP.F16.E4M3.UNPACK_B R9, R9.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a60*/                   LDSM.16.M88.4 R44, [R55+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a70*/                   F2FP.F16.E4M3.UNPACK_B R10, R10.H1 ;
        /*1a80*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
        /*1a90*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1aa0*/                   HMMA.16816.F32 R40, R36, R58, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ab0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1ac0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1ad0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ae0*/                   HMMA.16816.F32 R36, R24, R12.reuse, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1af0*/                   LDS.64 R18, [R52+UR4+0x2080] ;
        /*1b00*/                   LDS.64 R16, [R51+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b10*/                   HMMA.16816.F32 R8, R8, R12, R28 ;
        /*1b20*/                   LDSM.16.M88.4 R24, [R55+UR4] ;
        /*1b30*/                   IMAD.MOV.U32 R28, RZ, RZ, R15 ;
        /*1b40*/                   IMAD.MOV.U32 R29, RZ, RZ, R13 ;
        /*1b50*/                   LDSM.16.M88.4 R12, [R55+UR4+0x1000] ;
        /*1b60*/                   HMMA.16816.F32 R40, R20, R28, R40 ;
        /*1b70*/                   LDSM.16.M88.4 R20, [R55+UR4+0x1800] ;
        /*1b80*/                   IMAD.MOV.U32 R58, RZ, RZ, R18 ;
        /*1b90*/                   IMAD.MOV.U32 R59, RZ, RZ, R16 ;
        /*1ba0*/                   IMAD.MOV.U32 R16, RZ, RZ, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c20*/                   HMMA.16816.F32 R28, R28, R58, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R36, R44 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R37, R45 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R38, R46 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R39, R47 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ca0*/                   HMMA.16816.F32 R32, R36, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R36, R12 ;
        /*1cc0*/                   F2FP.F16.E4M3.UNPACK_B R37, R13 ;
        /*1cd0*/                   F2FP.F16.E4M3.UNPACK_B R38, R14 ;
        /*1ce0*/                   F2FP.F16.E4M3.UNPACK_B R39, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cf0*/                   HMMA.16816.F32 R24, R24, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d00*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*1d10*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*1d20*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d40*/                   HMMA.16816.F32 R8, R36, R58, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R36, R20 ;
        /*1d60*/                   F2FP.F16.E4M3.UNPACK_B R37, R21 ;
        /*1d70*/                   F2FP.F16.E4M3.UNPACK_B R38, R22 ;
        /*1d80*/                   F2FP.F16.E4M3.UNPACK_B R39, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d90*/                   HMMA.16816.F32 R32, R44, R16, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1da0*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1db0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1de0*/                   HMMA.16816.F32 R36, R36, R58, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1df0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
        /*1e00*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
        /*1e10*/                   FMNMX R24, RZ, R24, !PT ;
        /*1e20*/                   FMNMX R25, RZ, R25, !PT ;
        /*1e30*/                   FMNMX R26, RZ, R26, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e40*/                   HMMA.16816.F32 R8, R12, R16, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e50*/                   FMNMX R32, RZ, R32, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1e60*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e70*/                   FMNMX R33, RZ, R33, !PT ;
        /*1e80*/                   FMNMX R27, RZ, R27, !PT ;
        /*1e90*/                   FMNMX R34, RZ, R34, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ea0*/                   FADD R32, R32, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1eb0*/                   FMNMX R35, RZ, R35, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ec0*/                   HMMA.16816.F32 R20, R20, R16, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ed0*/                   FADD R26, R26, R27 ;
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
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*20c0*/                   LOP3.LUT R20, R5.reuse, 0x20, R66, 0xfe, !PT ;
        /*20d0*/                   LEA R9, P1, R66, R5, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20e0*/                   FADD R8, R10, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*20f0*/                   STS [R50+UR4+0x2418], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2100*/                   IADD3 R10, P0, PT, R5, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2110*/                   IMAD.MOV.U32 R17, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2120*/                   FADD R16, R22, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2130*/                   STS [R49+UR4+0x2400], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2140*/                   ISETP.GE.U32.AND P3, PT, R10, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2150*/                   IMAD.X R11, RZ, RZ, R2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2160*/                   IADD3.X R13, PT, PT, R2, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2170*/                   STS [R49+UR4+0x2408], R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2180*/                   IADD3 R10, P2, PT, R9, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2190*/                   IMAD.MOV.U32 R21, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*21a0*/                   ISETP.GE.U32.AND.EX P3, PT, R13, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*21b0*/                   STS [R49+UR4+0x2410], R8 ;
        /*21c0*/                   ISETP.LT.U32.AND P0, PT, R10, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*21d0*/                   LOP3.LUT R22, R5, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*21e0*/                   STS [R49+UR4+0x2418], R16 ;
        /*21f0*/                   NOP ;
        /*2200*/                   LDS R15, [R48+UR4+0x2400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2210*/                   IADD3 R8, P5, PT, R9, -0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2220*/                   IADD3.X R9, PT, PT, R11, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2230*/                   LDS R19, [R6+UR4+0x2400] ;
        /*2240*/                   ISETP.LT.U32.AND P4, PT, R8, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2250*/                   IMAD.HI.U32 R8, R20, -0xf0f0f0f, RZ ;
        /*2260*/                   ISETP.LT.AND.EX P0, PT, R9, R4, !P3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2270*/                   IADD3.X R11, PT, PT, R11, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2280*/                   IMAD.HI.U32 R9, R22, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2290*/                   ISETP.GE.U32.AND P1, PT, R7, R62, PT ;
        /*22a0*/                   ISETP.LT.AND.EX P4, PT, R11, R4, !P3, P4 ;
        /*22b0*/                   ISETP.LT.U32.AND P2, PT, R22, R69.reuse, PT ;
        /*22c0*/                   ISETP.GE.U32.AND.EX P1, PT, R3, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*22d0*/                   SHF.R.U32.HI R16, RZ, 0x8, R9 ;
        /*22e0*/                   ISETP.LT.U32.AND P3, PT, R20, R69, PT ;
        /*22f0*/                   SHF.R.U32.HI R14, RZ, 0x8, R8 ;
        /*2300*/                   ISETP.LT.U32.AND.EX P2, PT, R2, RZ, !P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2310*/                   IMNMX.U32 R9, R16, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2320*/                   ISETP.LT.U32.AND.EX P3, PT, R2, RZ, !P1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2330*/                   IMNMX.U32 R10, R14, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2340*/                   LEA R8, P5, R9, UR6, 0x2 ;
        /*2350*/                   LEA.HI.X R9, R9, UR7, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2360*/               @P0 STG.E desc[UR10][R72.64], R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2370*/                   LEA R12, P0, R10, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2380*/               @P4 STG.E desc[UR10][R72.64+0x4], R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2390*/                   LEA.HI.X R13, R10, UR7, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*23a0*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*23b0*/               @P2 LDG.E R17, desc[UR10][R8.64] ;
        /*23c0*/               @P3 LDG.E R21, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*23d0*/                   IMAD R20, R14, -0x110, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23e0*/                   LOP3.LUT R30, R5.reuse, 0x8, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*23f0*/                   IMAD R15, R16, -0x110, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2400*/                   LOP3.LUT R28, R5.reuse, 0x10, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2410*/                   IMAD R19, R20, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2420*/                   LOP3.LUT R44, R5, 0x30, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2430*/                   IMAD R15, R15, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2440*/                   SHF.R.S32.HI R13, RZ, 0x1f, R15 ;
        /*2450*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*2460*/                   SHF.R.S32.HI R18, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2470*/                   IMAD.WIDE.U32 R8, R17, UR8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*2480*/                   SHF.R.S32.HI R14, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2490*/                   IMAD R18, R18, UR8, RZ ;
        /*24a0*/                   IADD3 R24, P0, PT, R15, R8, RZ ;
        /*24b0*/                   IMAD.WIDE.U32 R10, R21, UR8, R10 ;
        /*24c0*/                   IMAD R14, R14, UR8, RZ ;
        /*24d0*/                   IADD3 R26, P2, PT, R19, R10, RZ ;
        /*24e0*/                   IMAD R18, R17, UR5, R18 ;
        /*24f0*/                   SHF.R.S32.HI R17, RZ, 0x1f, R19 ;
        /*2500*/                   IMAD R14, R21, UR5, R14 ;
        /*2510*/                   IADD3.X R25, PT, PT, R13, R9, R18, P0, !PT ;
        /*2520*/                   IADD3.X R27, PT, PT, R17, R11, R14, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2530*/                   IADD3 R40, P2, PT, R68, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2540*/                   STS.128 [R65+UR4+0x2400], R24 ;
        /*2550*/                   NOP ;
        /*2560*/                   LDS.128 R8, [R64+UR4+0x2400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2570*/                   IMAD.X R41, RZ, RZ, R2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2580*/                   ISETP.GE.U32.AND P0, PT, R40, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2590*/                   LDS.128 R12, [R64+UR4+0x2480] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*25a0*/                   ISETP.GE.U32.AND P2, PT, R30, R69.reuse, PT ;
        /*25b0*/                   ISETP.GE.U32.AND.EX P3, PT, R41, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*25c0*/                   LDS.128 R16, [R64+UR4+0x2500] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*25d0*/                   ISETP.GE.U32.AND P0, PT, R28, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*25e0*/                   SEL R24, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*25f0*/                   LDS.128 R20, [R64+UR4+0x2580] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2600*/                   ISETP.GE.U32.AND.EX P3, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2610*/                   SEL R24, R24, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2620*/                   LDS.128 R28, [R64+UR4+0x24c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2630*/                   SEL R25, RZ, 0x10, P3 ;
        /*2640*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2650*/                   LDS.128 R32, [R64+UR4+0x2540] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2660*/                   SEL R25, R25, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2670*/                   LOP3.LUT R26, R5, 0x18, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2680*/                   LDS.128 R36, [R64+UR4+0x25c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2690*/                   ISETP.GE.U32.AND.EX P0, PT, R2, RZ, PT, P0 ;
        /*26a0*/                   ISETP.GE.U32.AND P2, PT, R26, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*26b0*/                   LOP3.LUT R26, R5.reuse, 0x20, R68.reuse, 0xfe, !PT ;
        /*26c0*/                   LOP3.LUT R24, R5, 0x28, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*26d0*/                   SEL R42, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*26e0*/                   ISETP.GE.U32.AND P3, PT, R26, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*26f0*/                   SEL R42, R42, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2700*/                   ISETP.GE.U32.AND.EX P3, PT, R2.reuse, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2710*/                   IADD3 R8, P4, PT, R67.reuse, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2720*/                   ISETP.GE.U32.AND.EX P2, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2730*/                   IADD3 R12, P5, PT, R67, R12, RZ ;
        /*2740*/                   IMAD.X R9, RZ, RZ, R9, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2750*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2760*/                   ISETP.GE.U32.AND P0, PT, R44, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2770*/                   IMAD.X R13, RZ, RZ, R13, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2780*/                   ISETP.GE.U32.AND P5, PT, R24, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2790*/                   LDS.128 R24, [R64+UR4+0x2440] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*27a0*/                   LOP3.LUT R44, R5, 0x38, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*27b0*/                   ISETP.GE.U32.AND.EX P0, PT, R2, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*27c0*/              @!PT LDS RZ, [RZ] ;
        /*27d0*/              @!PT LDS RZ, [RZ] ;
        /*27e0*/              @!PT LDS RZ, [RZ] ;
        /*27f0*/                   LDGSTS.E.BYPASS.128 [R63], desc[UR10][R8.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2800*/                   IADD3 R16, P6, PT, R67, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2810*/                   LDGSTS.E.BYPASS.128 [R63+0x400], desc[UR10][R12.64], P4 ;
        /*2820*/                   ISETP.NE.U32.AND P4, PT, R42, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2830*/                   IMAD.X R17, RZ, RZ, R17, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2840*/                   SEL R42, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2850*/                   IADD3 R20, P6, PT, R67, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2860*/                   SEL R42, R42, RZ, !P1 ;
        /*2870*/                   SEL R8, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2880*/                   IMAD.X R21, RZ, RZ, R21, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2890*/                   ISETP.GE.U32.AND.EX P3, PT, R2, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*28a0*/                   SEL R8, R8, RZ, !P1 ;
        /*28b0*/                   LDGSTS.E.BYPASS.128 [R63+0x800], desc[UR10][R16.64], P4 ;
        /*28c0*/                   SEL R9, RZ, 0x10, P3 ;
        /*28d0*/                   ISETP.NE.U32.AND P4, PT, R8, RZ, PT ;
        /*28e0*/                   ISETP.NE.U32.AND P6, PT, R42, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*28f0*/                   IADD3 R8, P3, PT, R67, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2900*/                   ISETP.GE.U32.AND P2, PT, R44, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2910*/                   SEL R10, R9, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2920*/                   IMAD.X R9, RZ, RZ, R11, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2930*/                   LOP3.LUT R12, R5, 0xc, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2940*/                   ISETP.GE.U32.AND.EX P2, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2950*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*2960*/                   LDGSTS.E.BYPASS.128 [R63+0xc00], desc[UR10][R20.64], P6 ;
        /*2970*/                   SEL R10, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2980*/                   ISETP.GE.U32.AND P5, PT, R12, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2990*/                   LDGSTS.E.BYPASS.128 [R63+0x1000], desc[UR10][R8.64], P4 ;
        /*29a0*/                   SEL R12, RZ, 0x10, P2 ;
        /*29b0*/                   SEL R11, R10, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29c0*/                   IADD3 R10, P0, PT, R67.reuse, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29d0*/                   SEL R13, R12, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29e0*/                   IADD3 R12, P6, PT, R67, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29f0*/                   ISETP.NE.U32.AND P2, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a00*/                   IMAD.X R11, RZ, RZ, R15, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a10*/                   ISETP.NE.U32.AND P0, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a20*/                   IMAD.X R13, RZ, RZ, R19, P6 ;
        /*2a30*/                   IADD3 R14, P6, PT, R67, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a40*/                   LDGSTS.E.BYPASS.128 [R63+0x1400], desc[UR10][R10.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a50*/                   LOP3.LUT R16, R5, 0x1c, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a60*/                   IMAD.X R15, RZ, RZ, R23, P6 ;
        /*2a70*/                   IADD3 R8, P6, PT, R67, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a80*/                   LOP3.LUT R18, R5, 0x14, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a90*/                   LDGSTS.E.BYPASS.128 [R63+0x1800], desc[UR10][R12.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2aa0*/                   IADD3 R40, P2, PT, R40, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ab0*/                   IMAD.X R9, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ac0*/                   ISETP.GE.U32.AND P3, PT, R16, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ad0*/                   LDGSTS.E.BYPASS.128 [R63+0x1c00], desc[UR10][R14.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ae0*/                   IADD3 R10, P6, PT, R67, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2af0*/                   IMAD.X R41, RZ, RZ, R41, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b00*/                   LOP3.LUT R16, R5, 0x24, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b10*/                   ISETP.GE.U32.AND P2, PT, R40, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b20*/                   IMAD.X R11, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b30*/                   ISETP.GE.U32.AND P4, PT, R18, R69.reuse, PT ;
        /*2b40*/                   ISETP.GE.U32.AND.EX P5, PT, R2, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b50*/                   IADD3 R12, P6, PT, R67, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b60*/                   LOP3.LUT R18, R5, 0x2c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b70*/                   ISETP.GE.U32.AND P0, PT, R16, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b80*/                   IMAD.X R13, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b90*/                   ISETP.GE.U32.AND.EX P2, PT, R41, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ba0*/                   SEL R16, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2bb0*/                   LOP3.LUT R20, R5.reuse, 0x34, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2bc0*/                   ISETP.GE.U32.AND P5, PT, R18, R69, PT ;
        /*2bd0*/                   ISETP.GE.U32.AND.EX P4, PT, R2, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2be0*/                   LOP3.LUT R18, R5, 0x3c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2bf0*/                   IADD3 R14, P6, PT, R67, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c00*/                   SEL R17, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c10*/                   ISETP.GE.U32.AND P2, PT, R20, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c20*/                   IMAD.X R15, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c30*/                   SEL R20, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c40*/                   ISETP.GE.U32.AND P4, PT, R18, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c50*/                   SEL R18, R16, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c60*/                   ISETP.GE.U32.AND.EX P3, PT, R2, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c70*/                   IADD3 R16, P6, PT, R67, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c80*/                   ISETP.GE.U32.AND.EX P0, PT, R2, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c90*/                   SEL R19, R17, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ca0*/                   IMAD.X R17, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cb0*/                   SEL R22, RZ, 0x10, P3 ;
        /*2cc0*/                   ISETP.NE.U32.AND P3, PT, R18, RZ, PT ;
        /*2cd0*/                   SEL R23, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ce0*/                   IADD3 R18, P6, PT, R67, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cf0*/                   ISETP.NE.U32.AND P0, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2d00*/                   ISETP.GE.U32.AND.EX P5, PT, R2, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d10*/                   IMAD.X R19, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d20*/                   SEL R21, R20, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d30*/                   IADD3 R20, P6, PT, R67, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d40*/                   SEL R24, RZ, 0x10, P5 ;
        /*2d50*/                   SEL R22, R22, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2d60*/                   ISETP.GE.U32.AND.EX P2, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d70*/                   LDGSTS.E.BYPASS.128 [R61], desc[UR10][R8.64], P0 ;
        /*2d80*/                   ISETP.NE.U32.AND P5, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d90*/                   IMAD.X R21, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2da0*/                   SEL R23, R23, RZ, !P1 ;
        /*2db0*/                   LDGSTS.E.BYPASS.128 [R61+0x400], desc[UR10][R10.64], P3 ;
        /*2dc0*/                   SEL R24, R24, RZ, !P1 ;
        /*2dd0*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*2de0*/                   SEL R22, RZ, 0x10, P2 ;
        /*2df0*/                   ISETP.NE.U32.AND P2, PT, R23, RZ, PT ;
        /*2e00*/                   ISETP.NE.U32.AND P0, PT, R24, RZ, PT ;
        /*2e10*/                   LDGSTS.E.BYPASS.128 [R61+0x800], desc[UR10][R12.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2e20*/                   ISETP.GE.U32.AND.EX P4, PT, R2, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e30*/                   SEL R23, R22, RZ, !P1 ;
        /*2e40*/                   SEL R25, RZ, 0x10, P4 ;
        /*2e50*/                   LDGSTS.E.BYPASS.128 [R61+0xc00], desc[UR10][R14.64], P6 ;
        /*2e60*/                   ISETP.NE.U32.AND P3, PT, R23, RZ, PT ;
        /*2e70*/                   SEL R25, R25, RZ, !P1 ;
        /*2e80*/                   LDGSTS.E.BYPASS.128 [R61+0x1000], desc[UR10][R16.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e90*/                   IADD3 R22, P1, PT, R67, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ea0*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
        /*2eb0*/                   LDGSTS.E.BYPASS.128 [R61+0x1400], desc[UR10][R18.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ec0*/                   IADD3 R7, P0, PT, R7, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ed0*/                   IMAD.X R23, RZ, RZ, R39, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ee0*/                   IADD3 R5, P1, PT, R5, 0x40, RZ ;
        /*2ef0*/                   IADD3 R72, P2, PT, R72, 0x100, RZ ;
        /*2f00*/                   IMAD.X R3, RZ, RZ, R3, P0 ;
        /*2f10*/                   ISETP.NE.U32.AND P0, PT, R70, R7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f20*/                   LDGSTS.E.BYPASS.128 [R61+0x1800], desc[UR10][R20.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f30*/                   IMAD.X R2, RZ, RZ, R2, P1 ;
        /*2f40*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R3, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f50*/                   LDGSTS.E.BYPASS.128 [R61+0x1c00], desc[UR10][R22.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f60*/                   IMAD.X R71, RZ, RZ, R73, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f70*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f80*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*2f90*/                   DEPBAR.LE SB0, 0x0 ;
        /*2fa0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2fb0*/                   EXIT ;
.L_x_2:
        /*2fc0*/                   BRA `(.L_x_2);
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
