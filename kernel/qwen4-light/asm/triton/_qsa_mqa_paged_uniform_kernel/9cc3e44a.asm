// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/9cc3e44a.ptx
// PTX SHA-256 495b90d8dc50e874d4e8dcb80a71c946987f0906611af273c767dd47431aafca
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
        /*0060*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*0070*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
        /*0080*/                   LDG.E R69, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0090*/                   S2R R37, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*00a0*/                   IMAD.SHL.U32 R3, R37, 0x40, RZ ;
        /*00b0*/                   ISETP.GE.AND P0, PT, R3, R69, PT ;
        /*00c0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*00d0*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*00e0*/                   LDCU.64 UR4, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*00f0*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0100*/                   IADD3 R2, PT, PT, R69, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0110*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0120*/                   LDCU UR6, c[0x0][0x3b8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0130*/                   SHF.R.S32.HI R5, RZ, 0x1f, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0140*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0150*/                   LEA.HI R5, R5, R2, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*0160*/                   IADD3 R2, PT, PT, R37, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0170*/                   LDCU.64 UR14, c[0x0][0x388] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0180*/                   SHF.R.S32.HI R5, RZ, 0x6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0190*/                   UIMAD UR4, UR12, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*01a0*/                   IMNMX R2, R2, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01b0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*01c0*/                   IMNMX R70, R2, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01d0*/                   SHF.R.U32.HI R68, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*01e0*/                   IMAD.SHL.U32 R67, R0.reuse, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01f0*/                   LOP3.LUT R66, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0200*/                   SGXT.U32 R68, R68, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0210*/                   LOP3.LUT R12, R3.reuse, 0x1f, R0, 0xf8, !PT ;
        /*0220*/                   LOP3.LUT R14, R3, 0x20, R66, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0230*/                   IMAD R7, R68, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0240*/                   UIMAD UR5, UR12, UR6, URZ ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0250*/                   IMAD.HI.U32 R5, R12, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0260*/                   LOP3.LUT R67, R67, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0270*/                   IADD3 R6, P0, P1, R7, UR4, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0280*/                   ULEA UR6, UP0, UR5, UR8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0290*/                   SHF.R.S32.HI R4, RZ, 0x1f, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*02a0*/                   SHF.R.U32.HI R15, RZ, 0x8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*02b0*/                   IADD3.X R7, PT, PT, R4, UR7, R9, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*02c0*/                   IMAD.HI.U32 R4, R14, -0xf0f0f0f, RZ ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*02d0*/                   ISETP.GE.AND P0, PT, R37, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*02e0*/                   ULEA.HI.X.SX32 UR7, UR5, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*02f0*/                   IMNMX.U32 R2, R15, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0300*/                   SHF.R.U32.HI R13, RZ, 0x8, R4 ;
        /*0310*/                   ISETP.LT.U32.AND P1, PT, R12, R69.reuse, !P0 ;
        /*0320*/                   ISETP.LT.U32.AND P2, PT, R14, R69, !P0 ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0330*/                   S2UR UR5, SR_CgaCtaId ;
        /*0340*/                   IMNMX.U32 R11, R13, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0350*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0360*/                   LEA R8, P4, R2, UR6, 0x2 ;
        /*0370*/                   LEA R10, P5, R11, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0380*/                   IADD3 R4, P3, PT, R67, R6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0390*/                   LEA.HI.X R9, R2, UR7, RZ, 0x2, P4 ;
        /*03a0*/                   LEA.HI.X R11, R11, UR7, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03b0*/                   IMAD.X R5, RZ, RZ, R7, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*03c0*/               @P1 LDG.E R16, desc[UR10][R8.64] ;
        /*03d0*/               @P2 LDG.E R17, desc[UR10][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*03e0*/                   LDG.E.128 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*03f0*/                   LOP3.LUT R64, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0400*/                   IMAD R14, R13, -0x110, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0410*/                   IMAD.SHL.U32 R13, R66, 0x20, RZ ;
        /*0420*/                   IMAD.SHL.U32 R50, R64, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0430*/                   IMAD R12, R15, -0x110, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0440*/                   IMAD R21, R14, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0450*/                   LOP3.LUT R2, R13, R50, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0460*/                   IMAD R19, R12, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0470*/                   UMOV UR4, 0x400 ;
        /*0480*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0490*/                   SHF.R.S32.HI R25, RZ, 0x1f, R21 ;
        /*04a0*/                   SHF.R.S32.HI R23, RZ, 0x1f, R19 ;
        /*04b0*/                   IMAD.SHL.U32 R65, R66, 0x10, RZ ;
        /*04c0*/                   IMAD.SHL.U32 R64, R64, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*04d0*/                   LOP3.LUT R63, R65, R64, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*04e0*/                   LOP3.LUT R36, R3, 0x30, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*04f0*/                   IADD3 R63, PT, PT, R63, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0500*/                   LOP3.LUT R38, R3, 0x38, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0510*/                   LOP3.LUT R61, R65, 0x240, R64, 0x96, !PT ;
        /*0520*/                   IADD3 R61, PT, PT, R61, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0530*/                   IMAD.WIDE R12, R16, UR8, RZ ;
        /*0540*/                   IMAD.WIDE R14, R17, UR8, RZ ;
        /*0550*/                   IADD3 R19, P1, P2, R19, UR14, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0560*/                   F2FP.F16.E4M3.UNPACK_B R8, R4.reuse ;
        /*0570*/                   F2FP.F16.E4M3.UNPACK_B R9, R4.H1 ;
        /*0580*/                   F2FP.F16.E4M3.UNPACK_B R10, R5.reuse ;
        /*0590*/                   F2FP.F16.E4M3.UNPACK_B R11, R5.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05a0*/                   IADD3 R21, P3, P4, R21, UR14, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05b0*/                   F2FP.F16.E4M3.UNPACK_B R4, R6.reuse ;
        /*05c0*/                   F2FP.F16.E4M3.UNPACK_B R5, R6.H1 ;
        /*05d0*/                   F2FP.F16.E4M3.UNPACK_B R6, R7.reuse ;
        /*05e0*/                   F2FP.F16.E4M3.UNPACK_B R7, R7.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*05f0*/                   IADD3.X R12, PT, PT, R23, UR15, R13, P1, P2 ;
        /*0600*/                   IADD3.X R14, PT, PT, R25, UR15, R15, P3, P4 ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0610*/                   STS.128 [R2+UR4+0x2010], R4 ;
        /*0620*/                   STS.128 [R2+UR4+0x2000], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0630*/                   IMAD.MOV.U32 R4, RZ, RZ, R19 ;
        /*0640*/                   IMAD.MOV.U32 R5, RZ, RZ, R12 ;
        /*0650*/                   IMAD.MOV.U32 R6, RZ, RZ, R21 ;
        /*0660*/                   IMAD.MOV.U32 R7, RZ, RZ, R14 ;
        /*0670*/                   STS.128 [R65+UR4+0x2400], R4 ;
        /*0680*/                   NOP ;
        /*0690*/                   LDS.128 R20, [R64+UR4+0x2400] ;
        /*06a0*/                   LDS.128 R24, [R64+UR4+0x2480] ;
        /*06b0*/                   LDS.128 R28, [R64+UR4+0x2500] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*06c0*/                   LOP3.LUT R2, R3.reuse, 0x10, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*06d0*/                   LOP3.LUT R8, R68, R3, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*06e0*/                   LDS.128 R32, [R64+UR4+0x2580] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*06f0*/                   LOP3.LUT R4, R3, 0x18, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0700*/                   ISETP.GE.U32.AND P5, PT, R2, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0710*/                   LDS.128 R12, [R64+UR4+0x2540] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0720*/                   ISETP.GE.U32.AND P2, PT, R8, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0730*/                   SEL R2, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0740*/                   LDS.128 R16, [R64+UR4+0x25c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0750*/                   LOP3.LUT R10, R3.reuse, 0x8, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0760*/                   ISETP.GE.U32.AND P3, PT, R4, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0770*/                   LOP3.LUT R4, R3, 0x28, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0780*/                   SEL R5, R2, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0790*/                   ISETP.GE.U32.AND P1, PT, R10, R69.reuse, PT ;
        /*07a0*/                   ISETP.GE.U32.AND P0, PT, R4, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*07b0*/                   LDS.128 R8, [R64+UR4+0x24c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*07c0*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*07d0*/                   LOP3.LUT R6, R3, 0x20, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*07e0*/                   SEL R4, R2, RZ, !P1 ;
        /*07f0*/                   SEL R5, R2, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0800*/                   IADD3 R20, P6, PT, R67.reuse, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0810*/                   ISETP.GE.U32.AND P2, PT, R6, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0820*/                   IADD3 R24, P5, PT, R67, R24, RZ ;
        /*0830*/                   IMAD.X R21, RZ, RZ, R21, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0840*/                   ISETP.NE.U32.AND P1, PT, R4, RZ, PT ;
        /*0850*/                   ISETP.NE.U32.AND P6, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0860*/                   LDS.128 R4, [R64+UR4+0x2440] ;
        /*0870*/                   IMAD.X R25, RZ, RZ, R25, P5 ;
        /*0880*/                   IADD3 R28, P5, PT, R67, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0890*/              @!PT LDS RZ, [RZ] ;
        /*08a0*/              @!PT LDS RZ, [RZ] ;
        /*08b0*/              @!PT LDS RZ, [RZ] ;
        /*08c0*/                   LDGSTS.E.BYPASS.128 [R63], desc[UR10][R20.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08d0*/                   IMAD.X R29, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*08e0*/                   ISETP.GE.U32.AND P4, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*08f0*/                   LDGSTS.E.BYPASS.128 [R63+0x400], desc[UR10][R24.64], P1 ;
        /*0900*/                   SEL R36, R2, RZ, !P3 ;
        /*0910*/                   LDGSTS.E.BYPASS.128 [R63+0x800], desc[UR10][R28.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0920*/                   IADD3 R20, P6, PT, R67.reuse, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0930*/                   ISETP.NE.U32.AND P1, PT, R36, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0940*/                   IADD3 R32, P5, PT, R67.reuse, R32, RZ ;
        /*0950*/                   IMAD.X R21, RZ, RZ, R23, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0960*/                   SEL R23, R2.reuse, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0970*/                   IADD3 R22, P6, PT, R67, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0980*/                   SEL R25, R2, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0990*/                   IMAD.X R33, RZ, RZ, R33, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09a0*/                   ISETP.NE.U32.AND P0, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09b0*/                   IMAD.X R23, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*09c0*/                   LOP3.LUT R36, R68, 0x4, R3, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09d0*/                   IADD3 R24, P6, PT, R67, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*09e0*/                   LDGSTS.E.BYPASS.128 [R63+0xc00], desc[UR10][R32.64], P1 ;
        /*09f0*/                   SEL R26, R2, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a00*/                   ISETP.GE.U32.AND P3, PT, R38, R69.reuse, PT ;
        /*0a10*/                   ISETP.GE.U32.AND P5, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a20*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a30*/                   IMAD.X R25, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a40*/                   ISETP.NE.U32.AND P1, PT, R26, RZ, PT ;
        /*0a50*/                   LDGSTS.E.BYPASS.128 [R63+0x1000], desc[UR10][R20.64], P0 ;
        /*0a60*/                   SEL R27, R2, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a70*/                   IADD3 R26, P6, PT, R67, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a80*/                   LOP3.LUT R28, R3, 0x14, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0a90*/                   SEL R29, R2, RZ, !P5 ;
        /*0aa0*/                   ISETP.NE.U32.AND P3, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ab0*/                   IMAD.X R27, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ac0*/                   ISETP.GE.U32.AND P0, PT, R28, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ad0*/                   LDGSTS.E.BYPASS.128 [R63+0x1400], desc[UR10][R22.64], P4 ;
        /*0ae0*/                   ISETP.NE.U32.AND P6, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0af0*/                   IADD3 R28, P5, PT, R67, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b00*/                   LDGSTS.E.BYPASS.128 [R63+0x1800], desc[UR10][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b10*/                   LOP3.LUT R36, R3, 0xc, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b20*/                   IMAD.X R29, RZ, RZ, R5, P5 ;
        /*0b30*/                   IADD3 R4, P5, PT, R67, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b40*/                   LDGSTS.E.BYPASS.128 [R63+0x1c00], desc[UR10][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0b50*/                   LOP3.LUT R30, R3, 0x1c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b60*/                   ISETP.GE.U32.AND P2, PT, R36, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b70*/                   IMAD.X R5, RZ, RZ, R9, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b80*/                   LDGSTS.E.BYPASS.128 [R61], desc[UR10][R28.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b90*/                   IADD3 R8, P5, PT, R67.reuse, R12, RZ ;
        /*0ba0*/                   IADD3 R12, P6, PT, R67, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0bb0*/                   ISETP.GE.U32.AND P4, PT, R30, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bc0*/                   SEL R16, R2.reuse, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bd0*/                   IMAD.X R9, RZ, RZ, R13, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0be0*/                   LOP3.LUT R20, R3, 0x24, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0bf0*/                   SEL R21, R2.reuse, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c00*/                   IADD3 R6, P0, PT, R67, R6, RZ ;
        /*0c10*/                   IMAD.X R13, RZ, RZ, R17, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c20*/                   SEL R17, R2, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c30*/                   LOP3.LUT R30, R3, 0x2c, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c40*/                   IMAD.X R7, RZ, RZ, R7, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c50*/                   ISETP.GE.U32.AND P3, PT, R20, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c60*/                   ISETP.NE.U32.AND P4, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0c70*/                   LOP3.LUT R20, R3.reuse, 0x34, R68.reuse, 0xfe, !PT ;
        /*0c80*/                   LOP3.LUT R22, R3, 0x3c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c90*/                   IADD3 R10, P6, PT, R67, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ca0*/                   ISETP.NE.U32.AND P0, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0cb0*/                   ISETP.GE.U32.AND P1, PT, R30, R69.reuse, PT ;
        /*0cc0*/                   ISETP.GE.U32.AND P2, PT, R20, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0cd0*/                   LDGSTS.E.BYPASS.128 [R61+0x400], desc[UR10][R4.64], P4 ;
        /*0ce0*/                   SEL R16, R2, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cf0*/                   IMAD.X R11, RZ, RZ, R11, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d00*/                   ISETP.GE.U32.AND P5, PT, R22, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d10*/                   IADD3 R14, P3, PT, R67, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d20*/                   SEL R20, R2.reuse, RZ, !P1 ;
        /*0d30*/                   LDGSTS.E.BYPASS.128 [R61+0x800], desc[UR10][R8.64], P0 ;
        /*0d40*/                   ISETP.NE.U32.AND P6, PT, R17, RZ, PT ;
        /*0d50*/                   SEL R17, R2.reuse, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d60*/                   IMAD.X R15, RZ, RZ, R15, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d70*/                   SEL R2, R2, RZ, !P5 ;
        /*0d80*/                   ISETP.NE.U32.AND P1, PT, R16, RZ, PT ;
        /*0d90*/                   ISETP.NE.U32.AND P3, PT, R20, RZ, PT ;
        /*0da0*/                   ISETP.NE.U32.AND P5, PT, R17, RZ, PT ;
        /*0db0*/                   ISETP.NE.U32.AND P4, PT, R2, RZ, PT ;
        /*0dc0*/                   LDGSTS.E.BYPASS.128 [R61+0xc00], desc[UR10][R12.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0dd0*/                   ISETP.GE.AND P0, PT, R37, R70, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0de0*/                   IADD3 R16, P2, PT, R67, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0df0*/                   LDGSTS.E.BYPASS.128 [R61+0x1000], desc[UR10][R6.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e00*/                   IMAD.X R17, RZ, RZ, R19, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e10*/                   LDGSTS.E.BYPASS.128 [R61+0x1400], desc[UR10][R10.64], P3 ;
        /*0e20*/                   LDGSTS.E.BYPASS.128 [R61+0x1800], desc[UR10][R14.64], P5 ;
        /*0e30*/                   LDGSTS.E.BYPASS.128 [R61+0x1c00], desc[UR10][R16.64], P4 ;
        /*0e40*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0e50*/               @P0 BRA `(.L_x_0) ;
        /*0e60*/                   LDC R2, c[0x0][0x3bc] ;
        /*0e70*/                   LDCU.64 UR14, c[0x0][0x3a0] ;
        /*0e80*/                   IMAD.WIDE.U32 R4, R37, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0e90*/                   IADD3 R62, PT, PT, R70, -0x1, RZ ;
        /*0ea0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0eb0*/                   IMAD.WIDE.U32 R6, R66, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ec0*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0ed0*/                   LOP3.LUT R9, R4, R6, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0ee0*/                   IMAD.SHL.U32 R6, R0, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0ef0*/                   LOP3.LUT R4, R5, R7, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0f00*/                   SHF.R.S32.HI R5, RZ, 0x2, R0.reuse ;
        /*0f10*/                   LOP3.LUT R11, R6, 0x60, RZ, 0xc0, !PT ;
        /*0f20*/                   SGXT R5, R5, 0x1 ;
        /*0f30*/                   LOP3.LUT R48, R11, 0x1c, R0, 0xf8, !PT ;
        /*0f40*/                   LOP3.LUT R50, R50, 0x84, R5, 0xf8, !PT ;
        /*0f50*/                   IMAD R2, R2, UR12, RZ ;
        /*0f60*/                   LOP3.LUT R6, R48, 0x84, RZ, 0x3c, !PT ;
        /*0f70*/                   LOP3.LUT R49, R50, 0x4, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0f80*/                   LEA R72, P0, R2, R9, 0x2 ;
        /*0f90*/                   SHF.R.S32.HI R7, RZ, 0x1f, R2 ;
        /*0fa0*/                   LEA.HI.X R7, R2, R4, R7, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0fb0*/                   IMAD.SHL.U32 R4, R0, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fc0*/                   IADD3 R72, P0, PT, R72, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*0fd0*/                   LOP3.LUT R2, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0fe0*/                   IADD3.X R71, PT, PT, R7, UR15, RZ, P0, !PT ;
        /*0ff0*/                   IMAD.MOV.U32 R7, RZ, RZ, R37 ;
        /*1000*/                   IADD3 R5, P0, PT, R3, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1010*/                   LOP3.LUT R3, R4, 0x300, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1020*/                   SHF.R.S32.HI R4, RZ, 0x1f, R69 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1030*/                   IMAD R54, R2.reuse, 0x8, R3 ;
        /*1040*/                   IMAD.SHL.U32 R2, R2, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1050*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1060*/                   LOP3.LUT R53, R54, 0x20, RZ, 0x3c, !PT ;
        /*1070*/                   LOP3.LUT R9, R2, R67, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1080*/                   LEA.HI.X R2, R37, RZ, RZ, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1090*/                   LOP3.LUT R60, R9, 0x10, R0, 0x78, !PT ;
        /*10a0*/                   LOP3.LUT R52, R54.reuse, 0x40, RZ, 0x3c, !PT ;
        /*10b0*/                   LOP3.LUT R51, R54, 0x60, RZ, 0x3c, !PT ;
        /*10c0*/                   LOP3.LUT R57, R60.reuse, 0x20, RZ, 0x3c, !PT ;
        /*10d0*/                   LOP3.LUT R56, R60.reuse, 0x40, RZ, 0x3c, !PT ;
        /*10e0*/                   LOP3.LUT R55, R60, 0x60, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10f0*/                   DEPBAR.LE SB0, 0x0 ;
        /*1100*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1110*/                   IMAD.MOV.U32 R73, RZ, RZ, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1120*/                   LDS.64 R40, [R54+UR4+0x2000] ;
        /*1130*/                   LDS.64 R42, [R53+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1140*/                   LDSM.16.M88.4 R12, [R60+UR4] ;
        /*1150*/                   LDSM.16.M88.4 R8, [R60+UR4+0x800] ;
        /*1160*/                   LDSM.16.M88.4 R36, [R60+UR4+0x1000] ;
        /*1170*/                   LDSM.16.M88.4 R24, [R60+UR4+0x1800] ;
        /*1180*/                   IMAD.MOV.U32 R20, RZ, RZ, R40 ;
        /*1190*/                   IMAD.MOV.U32 R44, RZ, RZ, R40 ;
        /*11a0*/                   IMAD.MOV.U32 R21, RZ, RZ, R42.reuse ;
        /*11b0*/                   IMAD.MOV.U32 R45, RZ, RZ, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*11c0*/                   F2FP.F16.E4M3.UNPACK_B R16, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*11d0*/                   IMAD.MOV.U32 R42, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*11e0*/                   F2FP.F16.E4M3.UNPACK_B R17, R13 ;
        /*11f0*/                   F2FP.F16.E4M3.UNPACK_B R18, R14 ;
        /*1200*/                   F2FP.F16.E4M3.UNPACK_B R19, R15 ;
        /*1210*/                   F2FP.F16.E4M3.UNPACK_B R32, R8 ;
        /*1220*/                   F2FP.F16.E4M3.UNPACK_B R33, R9 ;
        /*1230*/                   F2FP.F16.E4M3.UNPACK_B R34, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1240*/                   HMMA.16816.F32 R16, R16, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1250*/                   F2FP.F16.E4M3.UNPACK_B R35, R11 ;
        /*1260*/                   F2FP.F16.E4M3.UNPACK_B R28, R36 ;
        /*1270*/                   F2FP.F16.E4M3.UNPACK_B R29, R37 ;
        /*1280*/                   F2FP.F16.E4M3.UNPACK_B R30, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1290*/                   HMMA.16816.F32 R32, R32, R20.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*12a0*/                   F2FP.F16.E4M3.UNPACK_B R31, R39 ;
        /*12b0*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*12c0*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
        /*12d0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*12e0*/                   HMMA.16816.F32 R28, R28, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*12f0*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1300*/                   IMAD.MOV.U32 R20, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1310*/                   F2FP.F16.E4M3.UNPACK_B R8, R8.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1320*/                   IMAD.MOV.U32 R21, RZ, RZ, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1330*/                   F2FP.F16.E4M3.UNPACK_B R9, R9.H1 ;
        /*1340*/                   F2FP.F16.E4M3.UNPACK_B R10, R10.H1 ;
        /*1350*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1360*/                   HMMA.16816.F32 R16, R12, R20, R16 ;
        /*1370*/                   IMAD.MOV.U32 R12, RZ, RZ, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1380*/                   F2FP.F16.E4M3.UNPACK_B R20, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1390*/                   IMAD.MOV.U32 R13, RZ, RZ, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*13a0*/                   F2FP.F16.E4M3.UNPACK_B R21, R25 ;
        /*13b0*/                   F2FP.F16.E4M3.UNPACK_B R22, R26 ;
        /*13c0*/                   F2FP.F16.E4M3.UNPACK_B R23, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*13d0*/                   HMMA.16816.F32 R32, R8, R12, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*13e0*/                   LDS.64 R8, [R52+UR4+0x2000] ;
        /*13f0*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1400*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1410*/                   LDS.64 R10, [R51+UR4+0x2000] ;
        /*1420*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1430*/                   HMMA.16816.F32 R20, R20, R44, RZ ;
        /*1440*/                   LDSM.16.M88.4 R12, [R57+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1450*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1460*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1470*/                   LDSM.16.M88.4 R44, [R57+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1480*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1490*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14a0*/                   HMMA.16816.F32 R28, R36, R42.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*14b0*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*14c0*/                   LDSM.16.M88.4 R36, [R57+UR4+0x1000] ;
        /*14d0*/                   HMMA.16816.F32 R20, R24, R42, R20 ;
        /*14e0*/                   LDSM.16.M88.4 R40, [R57+UR4+0x1800] ;
        /*14f0*/                   IMAD.MOV.U32 R58, RZ, RZ, R8 ;
        /*1500*/                   IMAD.MOV.U32 R59, RZ, RZ, R10 ;
        /*1510*/                   IMAD.MOV.U32 R10, RZ, RZ, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1520*/                   F2FP.F16.E4M3.UNPACK_B R24, R12 ;
        /*1530*/                   F2FP.F16.E4M3.UNPACK_B R25, R13 ;
        /*1540*/                   F2FP.F16.E4M3.UNPACK_B R26, R14 ;
        /*1550*/                   F2FP.F16.E4M3.UNPACK_B R27, R15 ;
        /*1560*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*1570*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
        /*1580*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1590*/                   HMMA.16816.F32 R16, R24, R58, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*15a0*/                   F2FP.F16.E4M3.UNPACK_B R24, R44 ;
        /*15b0*/                   F2FP.F16.E4M3.UNPACK_B R25, R45 ;
        /*15c0*/                   F2FP.F16.E4M3.UNPACK_B R26, R46 ;
        /*15d0*/                   F2FP.F16.E4M3.UNPACK_B R27, R47 ;
        /*15e0*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
        /*15f0*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1600*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1610*/                   HMMA.16816.F32 R32, R24, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1620*/                   F2FP.F16.E4M3.UNPACK_B R24, R36 ;
        /*1630*/                   F2FP.F16.E4M3.UNPACK_B R25, R37 ;
        /*1640*/                   F2FP.F16.E4M3.UNPACK_B R26, R38 ;
        /*1650*/                   F2FP.F16.E4M3.UNPACK_B R27, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1660*/                   HMMA.16816.F32 R16, R12, R10, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1670*/                   LDS.64 R14, [R54+UR4+0x2080] ;
        /*1680*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*1690*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*16a0*/                   LDS.64 R12, [R53+UR4+0x2080] ;
        /*16b0*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16c0*/                   HMMA.16816.F32 R28, R24, R58, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*16d0*/                   F2FP.F16.E4M3.UNPACK_B R24, R40 ;
        /*16e0*/                   F2FP.F16.E4M3.UNPACK_B R25, R41 ;
        /*16f0*/                   F2FP.F16.E4M3.UNPACK_B R26, R42 ;
        /*1700*/                   F2FP.F16.E4M3.UNPACK_B R27, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1710*/                   HMMA.16816.F32 R32, R44, R10, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1720*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1730*/                   LDSM.16.M88.4 R44, [R56+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1740*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*1750*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1760*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1770*/                   HMMA.16816.F32 R20, R24, R58, R20 ;
        /*1780*/                   LDSM.16.M88.4 R24, [R56+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1790*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*17a0*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
        /*17b0*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17c0*/                   HMMA.16816.F32 R28, R36, R10, R28 ;
        /*17d0*/                   IMAD.MOV.U32 R36, RZ, RZ, R9 ;
        /*17e0*/                   IMAD.MOV.U32 R37, RZ, RZ, R11 ;
        /*17f0*/                   LDSM.16.M88.4 R8, [R56+UR4+0x1000] ;
        /*1800*/                   IMAD.MOV.U32 R58, RZ, RZ, R14 ;
        /*1810*/                   HMMA.16816.F32 R40, R40, R36, R20 ;
        /*1820*/                   LDSM.16.M88.4 R20, [R56+UR4+0x1800] ;
        /*1830*/                   IMAD.MOV.U32 R59, RZ, RZ, R12 ;
        /*1840*/                   IMAD.MOV.U32 R12, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1850*/                   F2FP.F16.E4M3.UNPACK_B R36, R24 ;
        /*1860*/                   F2FP.F16.E4M3.UNPACK_B R37, R25 ;
        /*1870*/                   F2FP.F16.E4M3.UNPACK_B R38, R26 ;
        /*1880*/                   F2FP.F16.E4M3.UNPACK_B R39, R27 ;
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*18a0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*18c0*/                   HMMA.16816.F32 R16, R36, R58, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R36, R44 ;
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R37, R45 ;
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R38, R46 ;
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R39, R47 ;
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1940*/                   HMMA.16816.F32 R32, R36, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R36, R8 ;
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R37, R9 ;
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R38, R10 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R39, R11 ;
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*19a0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R8, R8.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19c0*/                   HMMA.16816.F32 R28, R36, R58, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R36, R20 ;
        /*19e0*/                   F2FP.F16.E4M3.UNPACK_B R37, R21 ;
        /*19f0*/                   F2FP.F16.E4M3.UNPACK_B R38, R22 ;
        /*1a00*/                   F2FP.F16.E4M3.UNPACK_B R39, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a10*/                   HMMA.16816.F32 R32, R44, R12, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a20*/                   F2FP.F16.E4M3.UNPACK_B R9, R9.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a30*/                   LDSM.16.M88.4 R44, [R55+UR4+0x800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a40*/                   F2FP.F16.E4M3.UNPACK_B R10, R10.H1 ;
        /*1a50*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
        /*1a60*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a70*/                   HMMA.16816.F32 R40, R36, R58, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a80*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1a90*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1aa0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ab0*/                   HMMA.16816.F32 R36, R24, R12.reuse, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ac0*/                   LDS.64 R18, [R52+UR4+0x2080] ;
        /*1ad0*/                   LDS.64 R16, [R51+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ae0*/                   HMMA.16816.F32 R8, R8, R12, R28 ;
        /*1af0*/                   LDSM.16.M88.4 R24, [R55+UR4] ;
        /*1b00*/                   IMAD.MOV.U32 R28, RZ, RZ, R15 ;
        /*1b10*/                   IMAD.MOV.U32 R29, RZ, RZ, R13 ;
        /*1b20*/                   LDSM.16.M88.4 R12, [R55+UR4+0x1000] ;
        /*1b30*/                   HMMA.16816.F32 R40, R20, R28, R40 ;
        /*1b40*/                   LDSM.16.M88.4 R20, [R55+UR4+0x1800] ;
        /*1b50*/                   IMAD.MOV.U32 R58, RZ, RZ, R18 ;
        /*1b60*/                   IMAD.MOV.U32 R59, RZ, RZ, R16 ;
        /*1b70*/                   IMAD.MOV.U32 R16, RZ, RZ, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b80*/                   F2FP.F16.E4M3.UNPACK_B R28, R24 ;
        /*1b90*/                   F2FP.F16.E4M3.UNPACK_B R29, R25 ;
        /*1ba0*/                   F2FP.F16.E4M3.UNPACK_B R30, R26 ;
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R31, R27 ;
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R24, R24.H1 ;
        /*1bd0*/                   F2FP.F16.E4M3.UNPACK_B R25, R25.H1 ;
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R26, R26.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bf0*/                   HMMA.16816.F32 R28, R28, R58, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R36, R44 ;
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R37, R45 ;
        /*1c20*/                   F2FP.F16.E4M3.UNPACK_B R38, R46 ;
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R39, R47 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R27, R27.H1 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c70*/                   HMMA.16816.F32 R32, R36, R58, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c80*/                   F2FP.F16.E4M3.UNPACK_B R36, R12 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R37, R13 ;
        /*1ca0*/                   F2FP.F16.E4M3.UNPACK_B R38, R14 ;
        /*1cb0*/                   F2FP.F16.E4M3.UNPACK_B R39, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cc0*/                   HMMA.16816.F32 R24, R24, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cd0*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*1ce0*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*1cf0*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*1d00*/                   F2FP.F16.E4M3.UNPACK_B R13, R13.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d10*/                   HMMA.16816.F32 R8, R36, R58, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d20*/                   F2FP.F16.E4M3.UNPACK_B R36, R20 ;
        /*1d30*/                   F2FP.F16.E4M3.UNPACK_B R37, R21 ;
        /*1d40*/                   F2FP.F16.E4M3.UNPACK_B R38, R22 ;
        /*1d50*/                   F2FP.F16.E4M3.UNPACK_B R39, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d60*/                   HMMA.16816.F32 R32, R44, R16, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d70*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1d80*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1d90*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1da0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1db0*/                   HMMA.16816.F32 R36, R36, R58, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
        /*1de0*/                   FMNMX R24, RZ, R24, !PT ;
        /*1df0*/                   FMNMX R25, RZ, R25, !PT ;
        /*1e00*/                   FMNMX R26, RZ, R26, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e10*/                   HMMA.16816.F32 R8, R12, R16, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e20*/                   FMNMX R32, RZ, R32, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1e30*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e40*/                   FMNMX R33, RZ, R33, !PT ;
        /*1e50*/                   FMNMX R27, RZ, R27, !PT ;
        /*1e60*/                   FMNMX R34, RZ, R34, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1e70*/                   FADD R32, R32, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e80*/                   FMNMX R35, RZ, R35, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e90*/                   HMMA.16816.F32 R20, R20, R16, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ea0*/                   FADD R26, R26, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1eb0*/                   SHFL.BFLY PT, R13, R32, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ec0*/                   FADD R34, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ed0*/                   FMNMX R8, RZ, R8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1ee0*/                   SHFL.BFLY PT, R15, R34, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ef0*/                   FMNMX R9, RZ, R9, !PT ;
        /*1f00*/                   FMNMX R10, RZ, R10, !PT ;
        /*1f10*/                   FMNMX R11, RZ, R11, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1f20*/                   FADD R8, R8, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1f30*/                   SHFL.BFLY PT, R9, R24, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f40*/                   FMNMX R20, RZ, R20, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1f50*/                   FADD R10, R10, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f60*/                   FMNMX R21, RZ, R21, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1f70*/                   SHFL.BFLY PT, R17, R8, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f80*/                   FMNMX R22, RZ, R22, !PT ;
        /*1f90*/                   FMNMX R23, RZ, R23, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1fa0*/                   FADD R20, R20, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1fb0*/                   SHFL.BFLY PT, R11, R26, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1fc0*/                   FADD R13, R32, R13 ;
        /*1fd0*/                   FADD R22, R22, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1fe0*/                   SHFL.BFLY PT, R21, R20, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ff0*/                   FADD R14, R34, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2000*/                   SHFL.BFLY PT, R19, R10, 0x1, 0x1f ;
        /*2010*/                   SHFL.BFLY PT, R23, R22, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2020*/                   FADD R9, R24, R9 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2030*/                   STS [R50+UR4+0x2408], R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2040*/                   FADD R17, R8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2050*/                   STS [R50+UR4+0x2400], R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2060*/                   FADD R12, R26, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2070*/                   STS [R50+UR4+0x2410], R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2080*/                   FADD R21, R20, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2090*/                   LOP3.LUT R20, R5.reuse, 0x20, R66, 0xfe, !PT ;
        /*20a0*/                   LEA R9, P1, R66, R5, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20b0*/                   FADD R8, R10, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*20c0*/                   STS [R50+UR4+0x2418], R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*20d0*/                   IADD3 R10, P0, PT, R5, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*20e0*/                   IMAD.MOV.U32 R17, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20f0*/                   FADD R16, R22, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2100*/                   STS [R49+UR4+0x2400], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2110*/                   ISETP.GE.U32.AND P3, PT, R10, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2120*/                   IMAD.X R11, RZ, RZ, R2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2130*/                   IADD3.X R13, PT, PT, R2, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2140*/                   STS [R49+UR4+0x2408], R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2150*/                   IADD3 R10, P2, PT, R9, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2160*/                   IMAD.MOV.U32 R21, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*2170*/                   ISETP.GE.U32.AND.EX P3, PT, R13, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2180*/                   STS [R49+UR4+0x2410], R8 ;
        /*2190*/                   ISETP.LT.U32.AND P0, PT, R10, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*21a0*/                   LOP3.LUT R22, R5, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*21b0*/                   STS [R49+UR4+0x2418], R16 ;
        /*21c0*/                   NOP ;
        /*21d0*/                   LDS R15, [R48+UR4+0x2400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*21e0*/                   IADD3 R8, P5, PT, R9, -0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*21f0*/                   IADD3.X R9, PT, PT, R11, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2200*/                   LDS R19, [R6+UR4+0x2400] ;
        /*2210*/                   ISETP.LT.U32.AND P4, PT, R8, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2220*/                   IMAD.HI.U32 R8, R20, -0xf0f0f0f, RZ ;
        /*2230*/                   ISETP.LT.AND.EX P0, PT, R9, R4, !P3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2240*/                   IADD3.X R11, PT, PT, R11, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2250*/                   IMAD.HI.U32 R9, R22, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2260*/                   ISETP.GE.U32.AND P1, PT, R7, R62, PT ;
        /*2270*/                   ISETP.LT.AND.EX P4, PT, R11, R4, !P3, P4 ;
        /*2280*/                   ISETP.LT.U32.AND P2, PT, R22, R69.reuse, PT ;
        /*2290*/                   ISETP.GE.U32.AND.EX P1, PT, R3, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*22a0*/                   SHF.R.U32.HI R16, RZ, 0x8, R9 ;
        /*22b0*/                   ISETP.LT.U32.AND P3, PT, R20, R69, PT ;
        /*22c0*/                   SHF.R.U32.HI R14, RZ, 0x8, R8 ;
        /*22d0*/                   ISETP.LT.U32.AND.EX P2, PT, R2, RZ, !P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*22e0*/                   IMNMX.U32 R9, R16, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*22f0*/                   ISETP.LT.U32.AND.EX P3, PT, R2, RZ, !P1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2300*/                   IMNMX.U32 R10, R14, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2310*/                   LEA R8, P5, R9, UR6, 0x2 ;
        /*2320*/                   LEA.HI.X R9, R9, UR7, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2330*/               @P0 STG.E desc[UR10][R72.64], R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2340*/                   LEA R12, P0, R10, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2350*/               @P4 STG.E desc[UR10][R72.64+0x4], R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2360*/                   LEA.HI.X R13, R10, UR7, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2370*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2380*/               @P2 LDG.E R17, desc[UR10][R8.64] ;
        /*2390*/               @P3 LDG.E R21, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*23a0*/                   IMAD R20, R14, -0x110, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23b0*/                   LOP3.LUT R30, R5.reuse, 0x8, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*23c0*/                   IMAD R15, R16, -0x110, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23d0*/                   LOP3.LUT R28, R5.reuse, 0x10, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*23e0*/                   IMAD R19, R20, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*23f0*/                   LOP3.LUT R44, R5, 0x30, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*2400*/                   IMAD R15, R15, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2410*/                   SHF.R.S32.HI R13, RZ, 0x1f, R15 ;
        /*2420*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*2430*/                   SHF.R.S32.HI R18, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2440*/                   IMAD.WIDE.U32 R8, R17, UR8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*2450*/                   SHF.R.S32.HI R14, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2460*/                   IMAD R18, R18, UR8, RZ ;
        /*2470*/                   IADD3 R24, P0, PT, R15, R8, RZ ;
        /*2480*/                   IMAD.WIDE.U32 R10, R21, UR8, R10 ;
        /*2490*/                   IMAD R14, R14, UR8, RZ ;
        /*24a0*/                   IADD3 R26, P2, PT, R19, R10, RZ ;
        /*24b0*/                   IMAD R18, R17, UR5, R18 ;
        /*24c0*/                   SHF.R.S32.HI R17, RZ, 0x1f, R19 ;
        /*24d0*/                   IMAD R14, R21, UR5, R14 ;
        /*24e0*/                   IADD3.X R25, PT, PT, R13, R9, R18, P0, !PT ;
        /*24f0*/                   IADD3.X R27, PT, PT, R17, R11, R14, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2500*/                   IADD3 R40, P2, PT, R68, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2510*/                   STS.128 [R65+UR4+0x2400], R24 ;
        /*2520*/                   NOP ;
        /*2530*/                   LDS.128 R8, [R64+UR4+0x2400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2540*/                   IMAD.X R41, RZ, RZ, R2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2550*/                   ISETP.GE.U32.AND P0, PT, R40, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2560*/                   LDS.128 R12, [R64+UR4+0x2480] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2570*/                   ISETP.GE.U32.AND P2, PT, R30, R69.reuse, PT ;
        /*2580*/                   ISETP.GE.U32.AND.EX P3, PT, R41, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2590*/                   LDS.128 R16, [R64+UR4+0x2500] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*25a0*/                   ISETP.GE.U32.AND P0, PT, R28, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*25b0*/                   SEL R24, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*25c0*/                   LDS.128 R20, [R64+UR4+0x2580] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*25d0*/                   ISETP.GE.U32.AND.EX P3, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*25e0*/                   SEL R24, R24, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*25f0*/                   LDS.128 R28, [R64+UR4+0x24c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2600*/                   SEL R25, RZ, 0x10, P3 ;
        /*2610*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2620*/                   LDS.128 R32, [R64+UR4+0x2540] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2630*/                   SEL R25, R25, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2640*/                   LOP3.LUT R26, R5, 0x18, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2650*/                   LDS.128 R36, [R64+UR4+0x25c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2660*/                   ISETP.GE.U32.AND.EX P0, PT, R2, RZ, PT, P0 ;
        /*2670*/                   ISETP.GE.U32.AND P2, PT, R26, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2680*/                   LOP3.LUT R26, R5.reuse, 0x20, R68.reuse, 0xfe, !PT ;
        /*2690*/                   LOP3.LUT R24, R5, 0x28, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*26a0*/                   SEL R42, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*26b0*/                   ISETP.GE.U32.AND P3, PT, R26, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*26c0*/                   SEL R42, R42, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*26d0*/                   ISETP.GE.U32.AND.EX P3, PT, R2.reuse, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*26e0*/                   IADD3 R8, P4, PT, R67.reuse, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*26f0*/                   ISETP.GE.U32.AND.EX P2, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2700*/                   IADD3 R12, P5, PT, R67, R12, RZ ;
        /*2710*/                   IMAD.X R9, RZ, RZ, R9, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2720*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2730*/                   ISETP.GE.U32.AND P0, PT, R44, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2740*/                   IMAD.X R13, RZ, RZ, R13, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2750*/                   ISETP.GE.U32.AND P5, PT, R24, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2760*/                   LDS.128 R24, [R64+UR4+0x2440] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2770*/                   LOP3.LUT R44, R5, 0x38, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2780*/                   ISETP.GE.U32.AND.EX P0, PT, R2, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2790*/              @!PT LDS RZ, [RZ] ;
        /*27a0*/              @!PT LDS RZ, [RZ] ;
        /*27b0*/              @!PT LDS RZ, [RZ] ;
        /*27c0*/                   LDGSTS.E.BYPASS.128 [R63], desc[UR10][R8.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*27d0*/                   IADD3 R16, P6, PT, R67, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*27e0*/                   LDGSTS.E.BYPASS.128 [R63+0x400], desc[UR10][R12.64], P4 ;
        /*27f0*/                   ISETP.NE.U32.AND P4, PT, R42, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2800*/                   IMAD.X R17, RZ, RZ, R17, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2810*/                   SEL R42, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2820*/                   IADD3 R20, P6, PT, R67, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2830*/                   SEL R42, R42, RZ, !P1 ;
        /*2840*/                   SEL R8, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2850*/                   IMAD.X R21, RZ, RZ, R21, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2860*/                   ISETP.GE.U32.AND.EX P3, PT, R2, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2870*/                   SEL R8, R8, RZ, !P1 ;
        /*2880*/                   LDGSTS.E.BYPASS.128 [R63+0x800], desc[UR10][R16.64], P4 ;
        /*2890*/                   SEL R9, RZ, 0x10, P3 ;
        /*28a0*/                   ISETP.NE.U32.AND P4, PT, R8, RZ, PT ;
        /*28b0*/                   ISETP.NE.U32.AND P6, PT, R42, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*28c0*/                   IADD3 R8, P3, PT, R67, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*28d0*/                   ISETP.GE.U32.AND P2, PT, R44, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*28e0*/                   SEL R10, R9, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*28f0*/                   IMAD.X R9, RZ, RZ, R11, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2900*/                   LOP3.LUT R12, R5, 0xc, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2910*/                   ISETP.GE.U32.AND.EX P2, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2920*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*2930*/                   LDGSTS.E.BYPASS.128 [R63+0xc00], desc[UR10][R20.64], P6 ;
        /*2940*/                   SEL R10, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2950*/                   ISETP.GE.U32.AND P5, PT, R12, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2960*/                   LDGSTS.E.BYPASS.128 [R63+0x1000], desc[UR10][R8.64], P4 ;
        /*2970*/                   SEL R12, RZ, 0x10, P2 ;
        /*2980*/                   SEL R11, R10, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2990*/                   IADD3 R10, P0, PT, R67.reuse, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29a0*/                   SEL R13, R12, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29b0*/                   IADD3 R12, P6, PT, R67, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29c0*/                   ISETP.NE.U32.AND P2, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29d0*/                   IMAD.X R11, RZ, RZ, R15, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*29e0*/                   ISETP.NE.U32.AND P0, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*29f0*/                   IMAD.X R13, RZ, RZ, R19, P6 ;
        /*2a00*/                   IADD3 R14, P6, PT, R67, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a10*/                   LDGSTS.E.BYPASS.128 [R63+0x1400], desc[UR10][R10.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a20*/                   LOP3.LUT R16, R5, 0x1c, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a30*/                   IMAD.X R15, RZ, RZ, R23, P6 ;
        /*2a40*/                   IADD3 R8, P6, PT, R67, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2a50*/                   LOP3.LUT R18, R5, 0x14, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2a60*/                   LDGSTS.E.BYPASS.128 [R63+0x1800], desc[UR10][R12.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2a70*/                   IADD3 R40, P2, PT, R40, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2a80*/                   IMAD.X R9, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2a90*/                   ISETP.GE.U32.AND P3, PT, R16, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2aa0*/                   LDGSTS.E.BYPASS.128 [R63+0x1c00], desc[UR10][R14.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ab0*/                   IADD3 R10, P6, PT, R67, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ac0*/                   IMAD.X R41, RZ, RZ, R41, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2ad0*/                   LOP3.LUT R16, R5, 0x24, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2ae0*/                   ISETP.GE.U32.AND P2, PT, R40, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2af0*/                   IMAD.X R11, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b00*/                   ISETP.GE.U32.AND P4, PT, R18, R69.reuse, PT ;
        /*2b10*/                   ISETP.GE.U32.AND.EX P5, PT, R2, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b20*/                   IADD3 R12, P6, PT, R67, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b30*/                   LOP3.LUT R18, R5, 0x2c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b40*/                   ISETP.GE.U32.AND P0, PT, R16, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2b50*/                   IMAD.X R13, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b60*/                   ISETP.GE.U32.AND.EX P2, PT, R41, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2b70*/                   SEL R16, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2b80*/                   LOP3.LUT R20, R5.reuse, 0x34, R68.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2b90*/                   ISETP.GE.U32.AND P5, PT, R18, R69, PT ;
        /*2ba0*/                   ISETP.GE.U32.AND.EX P4, PT, R2, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2bb0*/                   LOP3.LUT R18, R5, 0x3c, R68, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2bc0*/                   IADD3 R14, P6, PT, R67, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2bd0*/                   SEL R17, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2be0*/                   ISETP.GE.U32.AND P2, PT, R20, R69.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2bf0*/                   IMAD.X R15, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c00*/                   SEL R20, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c10*/                   ISETP.GE.U32.AND P4, PT, R18, R69, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c20*/                   SEL R18, R16, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c30*/                   ISETP.GE.U32.AND.EX P3, PT, R2, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c40*/                   IADD3 R16, P6, PT, R67, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2c50*/                   ISETP.GE.U32.AND.EX P0, PT, R2, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c60*/                   SEL R19, R17, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2c70*/                   IMAD.X R17, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2c80*/                   SEL R22, RZ, 0x10, P3 ;
        /*2c90*/                   ISETP.NE.U32.AND P3, PT, R18, RZ, PT ;
        /*2ca0*/                   SEL R23, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2cb0*/                   IADD3 R18, P6, PT, R67, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cc0*/                   ISETP.NE.U32.AND P0, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2cd0*/                   ISETP.GE.U32.AND.EX P5, PT, R2, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ce0*/                   IMAD.X R19, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2cf0*/                   SEL R21, R20, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d00*/                   IADD3 R20, P6, PT, R67, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d10*/                   SEL R24, RZ, 0x10, P5 ;
        /*2d20*/                   SEL R22, R22, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2d30*/                   ISETP.GE.U32.AND.EX P2, PT, R2, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d40*/                   LDGSTS.E.BYPASS.128 [R61], desc[UR10][R8.64], P0 ;
        /*2d50*/                   ISETP.NE.U32.AND P5, PT, R21, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2d60*/                   IMAD.X R21, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2d70*/                   SEL R23, R23, RZ, !P1 ;
        /*2d80*/                   LDGSTS.E.BYPASS.128 [R61+0x400], desc[UR10][R10.64], P3 ;
        /*2d90*/                   SEL R24, R24, RZ, !P1 ;
        /*2da0*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*2db0*/                   SEL R22, RZ, 0x10, P2 ;
        /*2dc0*/                   ISETP.NE.U32.AND P2, PT, R23, RZ, PT ;
        /*2dd0*/                   ISETP.NE.U32.AND P0, PT, R24, RZ, PT ;
        /*2de0*/                   LDGSTS.E.BYPASS.128 [R61+0x800], desc[UR10][R12.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*2df0*/                   ISETP.GE.U32.AND.EX P4, PT, R2, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e00*/                   SEL R23, R22, RZ, !P1 ;
        /*2e10*/                   SEL R25, RZ, 0x10, P4 ;
        /*2e20*/                   LDGSTS.E.BYPASS.128 [R61+0xc00], desc[UR10][R14.64], P6 ;
        /*2e30*/                   ISETP.NE.U32.AND P3, PT, R23, RZ, PT ;
        /*2e40*/                   SEL R25, R25, RZ, !P1 ;
        /*2e50*/                   LDGSTS.E.BYPASS.128 [R61+0x1000], desc[UR10][R16.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2e60*/                   IADD3 R22, P1, PT, R67, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e70*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
        /*2e80*/                   LDGSTS.E.BYPASS.128 [R61+0x1400], desc[UR10][R18.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2e90*/                   IADD3 R7, P0, PT, R7, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2ea0*/                   IMAD.X R23, RZ, RZ, R39, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2eb0*/                   IADD3 R5, P1, PT, R5, 0x40, RZ ;
        /*2ec0*/                   IADD3 R72, P2, PT, R72, 0x100, RZ ;
        /*2ed0*/                   IMAD.X R3, RZ, RZ, R3, P0 ;
        /*2ee0*/                   ISETP.NE.U32.AND P0, PT, R70, R7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2ef0*/                   LDGSTS.E.BYPASS.128 [R61+0x1800], desc[UR10][R20.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f00*/                   IMAD.X R2, RZ, RZ, R2, P1 ;
        /*2f10*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R3, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f20*/                   LDGSTS.E.BYPASS.128 [R61+0x1c00], desc[UR10][R22.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f30*/                   IMAD.X R71, RZ, RZ, R73, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f40*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2f50*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*2f60*/                   DEPBAR.LE SB0, 0x0 ;
        /*2f70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2f80*/                   EXIT ;
.L_x_2:
        /*2f90*/                   BRA `(.L_x_2);
        /*2fa0*/                   NOP;
        /*2fb0*/                   NOP;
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
