// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_uniform_kernel/7cea1ad1.ptx
// PTX SHA-256 ad1b16ab010bb9ec6b73dd16cb1f5e0edd98176ec8037d4682eca7ac4a0c6984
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
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 50
        /*0020*/                   S2R R14, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0030*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 44
        /*0040*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*0050*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0060*/                   IMAD.SHL.U32 R25, R14, 0x4, RZ ;
        /*0070*/                   LOP3.LUT R3, R25, 0x3, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0080*/                   LEA R2, P0, R3, UR4, 0x2 ;
        /*0090*/                   LEA.HI.X.SX32 R3, R3, UR5, 0x2, P0 ;
	// Each rectangular-grid CTA reads query visibility and exits if its column tile starts beyond the live prefix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*00a0*/                   LDG.E R5, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00b0*/                   SHF.R.U32.HI R6, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*00c0*/                   S2R R24, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*00d0*/                   SGXT.U32 R6, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*00e0*/                   IMAD.SHL.U32 R7, R24, 0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*00f0*/                   SHFL.BFLY PT, R4, R5, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0100*/                   IMNMX R8, R5, R4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 54
        /*0110*/                   LOP3.LUT R4, R6, R25, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0120*/                   SHFL.BFLY PT, R113, R8, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 56
        /*0130*/                   LEA R2, P1, R4, UR4, 0x2 ;
        /*0140*/                   LEA.HI.X.SX32 R3, R4, UR5, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 51
        /*0150*/                   IMNMX R113, R8, R113, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 61
        /*0160*/                   ISETP.GE.AND P0, PT, R7, R113, PT ;
        /*0170*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*0180*/                   IMAD.SHL.U32 R109, R0.reuse, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0190*/                   LDC.64 R28, c[0x0][0x390] ;
        /*01a0*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01b0*/                   SHF.R.U32.HI R110, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*01c0*/                   LDG.E R115, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 52
        /*01d0*/                   LOP3.LUT R112, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*01e0*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*01f0*/                   SGXT.U32 R110, R110, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 55
        /*0200*/                   LDG.E R114, desc[UR6][R2.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0210*/                   LDC.64 R18, c[0x0][0x3a8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0220*/                   IADD3 R4, PT, PT, R113, 0x3f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 72
        /*0230*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0240*/                   LOP3.LUT R36, R7, 0x1f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0250*/                   IMAD.MOV.U32 R43, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0260*/                   SHF.R.S32.HI R5, RZ, 0x1f, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*0270*/                   IMAD.MOV.U32 R41, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0280*/                   LOP3.LUT R107, R0, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0290*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02a0*/                   LEA.HI R5, R5, R4, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 63
        /*02b0*/                   IADD3 R4, PT, PT, R24, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 78
        /*02c0*/                   LOP3.LUT R109, R109, 0x70, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02d0*/                   SHF.R.S32.HI R5, RZ, 0x6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*02e0*/                   IMAD R17, R25, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*02f0*/                   IMAD R16, R110, R19, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0300*/                   SHF.R.S32.HI R8, RZ, 0x1f, R17.reuse ;
        /*0310*/                   SHF.R.S32.HI R26, RZ, 0x1f, R16 ;
        /*0320*/                   IADD3 R10, P0, P1, R16, UR4, R17.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0330*/                   IMNMX R4, R4, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0340*/                   IADD3.X R8, PT, PT, R26, UR5, R8, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*0350*/                   IMAD R5, R18, 0x2, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0360*/                   IADD3 R2, P0, PT, R109, R10, RZ ;
        /*0370*/                   SHF.R.S32.HI R15, RZ, 0x1f, R5.reuse ;
        /*0380*/                   IMAD.X R3, RZ, RZ, R8, P0 ;
        /*0390*/                   IADD3 R20, P0, P1, R16, UR4, R5 ;
        /*03a0*/                   IADD3.X R21, PT, PT, R26, UR5, R15, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 75
        /*03b0*/                   IMAD R17, R18, 0x3, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03c0*/                   IADD3 R20, P0, PT, R109, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*03d0*/                   IMAD R5, R14, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*03e0*/                   LDCU.64 UR8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*03f0*/                   IADD3 R12, P2, PT, R2, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0400*/                   LOP3.LUT R38, R7, 0x20, R112, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0410*/                   IMAD.X R21, RZ, RZ, R21, P0 ;
        /*0420*/                   LEA.HI.X.SX32 R13, R18, R3, 0x1, P2 ;
	// Map columns through the logical page and physical page table before reading key rows.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0430*/                   IMAD.HI.U32 R19, R36, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0440*/                   IADD3 R16, P0, P1, R16, UR4, R17.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0450*/                   LDG.E.128 R8, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0460*/                   SHF.R.S32.HI R17, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0470*/                   SHF.R.U32.HI R39, RZ, 0x8, R19 ;
        /*0480*/                   IMAD.HI.U32 R18, R38, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0490*/                   IADD3.X R17, PT, PT, R26, UR5, R17, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*04a0*/                   LDG.E.128 R12, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*04b0*/                   IADD3 R16, P3, PT, R109, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*04c0*/                   SHF.R.U32.HI R37, RZ, 0x8, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*04d0*/                   LDG.E.128 R20, desc[UR6][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*04e0*/                   IMNMX R111, R4, 0x1001, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*04f0*/                   LEA R2, P2, R5, R28, 0x2 ;
	// Loop over one or more live key tiles, reusing Q within the CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*0500*/                   ISETP.GE.AND P0, PT, R24, R111, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0510*/                   LEA.HI.X.SX32 R3, R5, R29, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0520*/                   IMNMX.U32 R4, R39, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0530*/                   ISETP.LT.U32.AND P1, PT, R36, R113.reuse, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0540*/                   IMNMX.U32 R5, R37, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*0550*/                   ISETP.LT.U32.AND P2, PT, R38, R113, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 74
        /*0560*/                   IMAD.X R17, RZ, RZ, R17, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*0570*/                   LEA R26, P4, R4, R2, 0x2 ;
        /*0580*/                   LEA.HI.X R27, R4, R3, RZ, 0x2, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 76
        /*0590*/                   LDG.E.128 R16, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*05a0*/                   LEA R30, P3, R5, R2, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*05b0*/               @P1 LDG.E R41, desc[UR6][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*05c0*/                   LEA.HI.X R31, R5, R3, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*05d0*/               @P2 LDG.E R43, desc[UR6][R30.64] ;
	// Apply the scoring ReLU and reduce across indexer heads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*05e0*/                   S2UR UR5, SR_CgaCtaId ;
        /*05f0*/                   IMAD.SHL.U32 R4, R112, 0x20, RZ ;
        /*0600*/                   IMAD.SHL.U32 R5, R107, 0x4, RZ ;
        /*0610*/                   LOP3.LUT R44, R4, R5, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0620*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0630*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*0640*/                   IMAD R40, R39, -0x110, R36 ;
        /*0650*/                   IMAD R26, R37, -0x110, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0660*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*0670*/                   IMAD R27, R40, R5.reuse, RZ ;
        /*0680*/                   IMAD R5, R26, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0690*/                   IMAD.SHL.U32 R108, R112, 0x10, RZ ;
        /*06a0*/                   IMAD.SHL.U32 R107, R107, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*06b0*/                   LOP3.LUT R106, R108, R107, RZ, 0x3c, !PT ;
        /*06c0*/                   IADD3 R106, PT, PT, R106, UR4, RZ ;
        /*06d0*/                   LOP3.LUT R105, R108, 0x240, R107, 0x96, !PT ;
        /*06e0*/                   IADD3 R105, PT, PT, R105, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*06f0*/                   F2FP.F16.E4M3.UNPACK_B R28, R8.reuse ;
        /*0700*/                   F2FP.F16.E4M3.UNPACK_B R29, R8.H1 ;
        /*0710*/                   F2FP.F16.E4M3.UNPACK_B R30, R9.reuse ;
        /*0720*/                   F2FP.F16.E4M3.UNPACK_B R31, R9.H1 ;
        /*0730*/                   F2FP.F16.E4M3.UNPACK_B R8, R10 ;
        /*0740*/                   F2FP.F16.E4M3.UNPACK_B R9, R10.H1 ;
        /*0750*/                   F2FP.F16.E4M3.UNPACK_B R10, R11.reuse ;
        /*0760*/                   F2FP.F16.E4M3.UNPACK_B R11, R11.H1 ;
        /*0770*/                   F2FP.F16.E4M3.UNPACK_B R32, R12.reuse ;
        /*0780*/                   F2FP.F16.E4M3.UNPACK_B R33, R12.H1 ;
	// Tensor-core QK dot. The archived SM110 one-warp E4M3 path converts both operands to FP16 for HMMA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*0790*/                   STS.128 [R44+UR4+0x2010], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07a0*/                   F2FP.F16.E4M3.UNPACK_B R34, R13 ;
        /*07b0*/                   F2FP.F16.E4M3.UNPACK_B R35, R13.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*07c0*/                   STS.128 [R44+UR4+0x2000], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*07d0*/                   F2FP.F16.E4M3.UNPACK_B R36, R20.reuse ;
        /*07e0*/                   F2FP.F16.E4M3.UNPACK_B R37, R20.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*07f0*/                   STS.128 [R44+UR4+0x2400], R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0800*/                   F2FP.F16.E4M3.UNPACK_B R38, R21.reuse ;
        /*0810*/                   F2FP.F16.E4M3.UNPACK_B R39, R21.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0820*/                   IMAD.WIDE R8, R41, R4, RZ ;
        /*0830*/                   IMAD.WIDE R10, R43, R4, RZ ;
        /*0840*/                   SHF.R.S32.HI R33, RZ, 0x1f, R27 ;
        /*0850*/                   SHF.R.S32.HI R35, RZ, 0x1f, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*0860*/                   F2FP.F16.E4M3.UNPACK_B R28, R16.reuse ;
        /*0870*/                   F2FP.F16.E4M3.UNPACK_B R29, R16.H1 ;
        /*0880*/                   F2FP.F16.E4M3.UNPACK_B R30, R17.reuse ;
        /*0890*/                   F2FP.F16.E4M3.UNPACK_B R31, R17.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*08a0*/                   IADD3 R8, P1, P2, R27, UR8, R8 ;
        /*08b0*/                   IADD3 R10, P3, P4, R5, UR8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*08c0*/                   F2FP.F16.E4M3.UNPACK_B R20, R22.reuse ;
        /*08d0*/                   F2FP.F16.E4M3.UNPACK_B R21, R22.H1 ;
        /*08e0*/                   F2FP.F16.E4M3.UNPACK_B R12, R14.reuse ;
        /*08f0*/                   F2FP.F16.E4M3.UNPACK_B R13, R14.H1 ;
        /*0900*/                   F2FP.F16.E4M3.UNPACK_B R16, R18.reuse ;
        /*0910*/                   F2FP.F16.E4M3.UNPACK_B R17, R18.H1 ;
        /*0920*/                   F2FP.F16.E4M3.UNPACK_B R14, R15 ;
        /*0930*/                   F2FP.F16.E4M3.UNPACK_B R22, R23 ;
        /*0940*/                   F2FP.F16.E4M3.UNPACK_B R18, R19 ;
        /*0950*/                   F2FP.F16.E4M3.UNPACK_B R15, R15.H1 ;
        /*0960*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*0970*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0980*/                   IADD3.X R9, PT, PT, R33, UR9, R9, P1, P2 ;
        /*0990*/                   IADD3.X R11, PT, PT, R35, UR9, R11, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*09a0*/                   STS.128 [R44+UR4+0x2410], R12 ;
        /*09b0*/                   STS.128 [R44+UR4+0x2800], R36 ;
        /*09c0*/                   STS.128 [R44+UR4+0x2810], R20 ;
        /*09d0*/                   STS.128 [R44+UR4+0x2c00], R28 ;
        /*09e0*/                   STS.128 [R44+UR4+0x2c10], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*09f0*/                   STS.128 [R108+UR4+0x3000], R8 ;
        /*0a00*/                   NOP ;
        /*0a10*/                   LDS.128 R40, [R107+UR4+0x3000] ;
        /*0a20*/                   LDS.128 R36, [R107+UR4+0x3080] ;
        /*0a30*/                   LDS.128 R32, [R107+UR4+0x3100] ;
        /*0a40*/                   LDS.128 R28, [R107+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 67
        /*0a50*/                   LOP3.LUT R12, R110, R7, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a60*/                   LOP3.LUT R8, R7.reuse, 0x18, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0a70*/                   LDS.128 R20, [R107+UR4+0x3040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0a80*/                   LOP3.LUT R14, R7.reuse, 0x8, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0a90*/                   ISETP.GE.U32.AND P2, PT, R12, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0aa0*/                   SEL R5, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ab0*/                   LOP3.LUT R16, R7, 0x10, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ac0*/                   ISETP.GE.U32.AND P3, PT, R8, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ad0*/                   LOP3.LUT R8, R7, 0x28, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ae0*/                   ISETP.GE.U32.AND P1, PT, R14, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0af0*/                   SEL R9, R5, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b00*/                   LDS.128 R12, [R107+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0b10*/                   ISETP.GE.U32.AND P5, PT, R16, R113.reuse, PT ;
        /*0b20*/                   ISETP.GE.U32.AND P2, PT, R8, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b30*/                   LDS.128 R16, [R107+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b40*/                   ISETP.NE.U32.AND P4, PT, R9, RZ, PT ;
        /*0b50*/                   SEL R8, R5, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b60*/                   IADD3 R26, P6, PT, R109, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0b70*/                   SEL R9, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0b80*/                   IADD3 R36, P5, PT, R109, R36, RZ ;
        /*0b90*/                   IMAD.X R27, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ba0*/                   ISETP.NE.U32.AND P1, PT, R8, RZ, PT ;
        /*0bb0*/                   ISETP.NE.U32.AND P6, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0bc0*/                   IMAD.X R37, RZ, RZ, R37, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0bd0*/                   LOP3.LUT R10, R7, 0x20, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0be0*/                   IADD3 R32, P5, PT, R109, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0bf0*/                   LOP3.LUT R40, R7, 0x30, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c00*/                   ISETP.GE.U32.AND P0, PT, R10, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0c10*/                   IMAD.X R33, RZ, RZ, R33, P5 ;
        /*0c20*/                   LDS.128 R8, [R107+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c30*/              @!PT LDS RZ, [RZ] ;
        /*0c40*/              @!PT LDS RZ, [RZ] ;
        /*0c50*/              @!PT LDS RZ, [RZ] ;
        /*0c60*/                   LDGSTS.E.BYPASS.128 [R106], desc[UR6][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0c70*/                   ISETP.GE.U32.AND P4, PT, R40, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0c80*/                   SEL R40, R5, RZ, !P3 ;
        /*0c90*/                   LDGSTS.E.BYPASS.128 [R106+0x400], desc[UR6][R36.64], P1 ;
        /*0ca0*/                   LDGSTS.E.BYPASS.128 [R106+0x800], desc[UR6][R32.64], P6 ;
        /*0cb0*/                   ISETP.NE.U32.AND P1, PT, R40, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0cc0*/                   IADD3 R26, P6, PT, R109.reuse, R42, RZ ;
        /*0cd0*/                   IADD3 R28, P5, PT, R109, R28, RZ ;
        /*0ce0*/                   IMAD.X R27, RZ, RZ, R43, P6 ;
        /*0cf0*/                   IADD3 R36, P6, PT, R109, R38, RZ ;
        /*0d00*/                   IMAD.X R29, RZ, RZ, R29, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d10*/                   LOP3.LUT R44, R7, 0x38, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d20*/                   SEL R41, R5.reuse, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d30*/                   IMAD.X R37, RZ, RZ, R39, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0d40*/                   LOP3.LUT R40, R110, 0x4, R7, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d50*/                   LDGSTS.E.BYPASS.128 [R106+0xc00], desc[UR6][R28.64], P1 ;
        /*0d60*/                   SEL R33, R5, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0d70*/                   IADD3 R32, P6, PT, R109, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0d80*/                   SEL R38, R5, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0d90*/                   ISETP.GE.U32.AND P3, PT, R44, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0da0*/                   ISETP.NE.U32.AND P2, PT, R41, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0db0*/                   ISETP.GE.U32.AND P5, PT, R40, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0dc0*/                   ISETP.NE.U32.AND P1, PT, R33, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0dd0*/                   IMAD.X R33, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0de0*/                   ISETP.NE.U32.AND P4, PT, R38, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0df0*/                   IADD3 R30, P6, PT, R109, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e00*/                   SEL R35, R5.reuse, RZ, !P3 ;
        /*0e10*/                   SEL R29, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e20*/                   IMAD.X R31, RZ, RZ, R31, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e30*/                   ISETP.NE.U32.AND P3, PT, R35, RZ, PT ;
        /*0e40*/                   LDGSTS.E.BYPASS.128 [R106+0x1000], desc[UR6][R26.64], P2 ;
        /*0e50*/                   ISETP.NE.U32.AND P6, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0e60*/                   IADD3 R20, P5, PT, R109, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0e70*/                   LDGSTS.E.BYPASS.128 [R106+0x1400], desc[UR6][R36.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0e80*/                   LOP3.LUT R40, R7, 0xc, R110, 0xfe, !PT ;
        /*0e90*/                   LOP3.LUT R34, R7.reuse, 0x14, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0ea0*/                   IMAD.X R21, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0eb0*/                   LDGSTS.E.BYPASS.128 [R106+0x1800], desc[UR6][R32.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ec0*/                   LOP3.LUT R26, R7, 0x24, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0ed0*/                   LDGSTS.E.BYPASS.128 [R106+0x1c00], desc[UR6][R30.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0ee0*/                   ISETP.GE.U32.AND P0, PT, R40, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0ef0*/                   LOP3.LUT R28, R7.reuse, 0x1c, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f00*/                   LDGSTS.E.BYPASS.128 [R105], desc[UR6][R20.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f10*/                   ISETP.GE.U32.AND P1, PT, R26, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f20*/                   LOP3.LUT R26, R7, 0x34, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f30*/                   ISETP.GE.U32.AND P2, PT, R34, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f40*/                   IADD3 R12, P5, PT, R109, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f50*/                   ISETP.GE.U32.AND P4, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0f60*/                   SEL R27, R5, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0f70*/                   IADD3 R16, P6, PT, R109, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*0f80*/                   ISETP.GE.U32.AND P0, PT, R26, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*0f90*/                   LOP3.LUT R28, R7, 0x2c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fa0*/                   SEL R26, R5, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fb0*/                   IMAD.X R13, RZ, RZ, R13, P5 ;
        /*0fc0*/                   IADD3 R20, P2, PT, R109, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*0fd0*/                   SEL R22, R5, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*0fe0*/                   IMAD.X R17, RZ, RZ, R17, P6 ;
        /*0ff0*/                   IADD3 R8, P5, PT, R109, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1000*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1010*/                   ISETP.GE.U32.AND P3, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1020*/                   LOP3.LUT R28, R7, 0x3c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1030*/                   IADD3 R14, P6, PT, R109, R14, RZ ;
        /*1040*/                   IMAD.X R21, RZ, RZ, R23, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1050*/                   SEL R23, R5, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1060*/                   IMAD.X R9, RZ, RZ, R9, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*1070*/                   ISETP.GE.U32.AND P5, PT, R28, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1080*/                   IMAD.X R15, RZ, RZ, R15, P6 ;
        /*1090*/                   IADD3 R10, P1, PT, R109, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*10a0*/                   LDGSTS.E.BYPASS.128 [R105+0x400], desc[UR6][R12.64], P4 ;
        /*10b0*/                   ISETP.NE.U32.AND P2, PT, R26, RZ, PT ;
        /*10c0*/                   SEL R26, R5.reuse, RZ, !P3 ;
        /*10d0*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*10e0*/                   SEL R22, R5.reuse, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*10f0*/                   IMAD.X R11, RZ, RZ, R11, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1100*/                   SEL R5, R5, RZ, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1110*/                   IADD3 R18, P0, PT, R109, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1120*/                   ISETP.NE.U32.AND P3, PT, R23, RZ, PT ;
        /*1130*/                   LDGSTS.E.BYPASS.128 [R105+0x800], desc[UR6][R8.64], P2 ;
        /*1140*/                   ISETP.NE.U32.AND P1, PT, R26, RZ, PT ;
        /*1150*/                   ISETP.NE.U32.AND P5, PT, R22, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*1160*/                   IMAD.X R19, RZ, RZ, R19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1170*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
        /*1180*/                   LDGSTS.E.BYPASS.128 [R105+0xc00], desc[UR6][R16.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1190*/                   ISETP.GE.AND P0, PT, R24, R111, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*11a0*/                   LDGSTS.E.BYPASS.128 [R105+0x1000], desc[UR6][R20.64], P3 ;
        /*11b0*/                   LDGSTS.E.BYPASS.128 [R105+0x1400], desc[UR6][R14.64], P1 ;
        /*11c0*/                   LDGSTS.E.BYPASS.128 [R105+0x1800], desc[UR6][R10.64], P5 ;
        /*11d0*/                   LDGSTS.E.BYPASS.128 [R105+0x1c00], desc[UR6][R18.64], P4 ;
        /*11e0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*11f0*/               @P0 BRA `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1200*/                   LOP3.LUT R104, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1210*/                   IMAD.WIDE.U32 R8, R24, 0x100, RZ ;
        /*1220*/                   LOP3.LUT R5, R0, 0x10, RZ, 0xc0, !PT ;
        /*1230*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
        /*1240*/                   SHF.R.S32.HI R4, RZ, 0x1f, R4 ;
        /*1250*/                   IMAD.WIDE.U32 R10, R104, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1260*/                   IADD3 R103, PT, PT, R111, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1270*/                   LDCU UR5, c[0x0][0x3bc] ;
        /*1280*/                   IMAD.IADD R25, R6, 0x1, R25 ;
        /*1290*/                   LOP3.LUT R116, R8, R10, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*12a0*/                   IMAD.SHL.U32 R6, R0.reuse, 0x20, RZ ;
        /*12b0*/                   SHF.R.S32.HI R10, RZ, 0x3, R0.reuse ;
        /*12c0*/                   IMAD.SHL.U32 R12, R0, 0x4, RZ ;
        /*12d0*/                   SHF.R.S32.HI R8, RZ, 0x2, R0 ;
        /*12e0*/                   SGXT R10, R10, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*12f0*/                   LOP3.LUT R117, R9, R11, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1300*/                   IMAD.SHL.U32 R11, R5, 0x2, RZ ;
        /*1310*/                   SGXT R8, R8, 0x1 ;
        /*1320*/                   LOP3.LUT R5, R10, 0x108, RZ, 0xc0, !PT ;
        /*1330*/                   IMAD.SHL.U32 R10, R104, 0x80, RZ ;
        /*1340*/                   LOP3.LUT R94, R11, 0xa0, R8, 0x78, !PT ;
        /*1350*/                   LOP3.LUT R5, R5, 0x40, R6, 0xf8, !PT ;
        /*1360*/                   LOP3.LUT R9, R0.reuse, 0x8, RZ, 0xc0, !PT ;
        /*1370*/                   LOP3.LUT R94, R5, R94, RZ, 0xfc, !PT ;
        /*1380*/                   IMAD.SHL.U32 R5, R0, 0x40, RZ ;
        /*1390*/                   LOP3.LUT R14, R6, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13a0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*13b0*/                   LOP3.LUT R13, R8, 0x240, RZ, 0xc0, !PT ;
        /*13c0*/                   LOP3.LUT R11, R5, 0x700, RZ, 0xc0, !PT ;
        /*13d0*/                   IMAD R9, R9, 0x2, R14 ;
        /*13e0*/                   LOP3.LUT R12, R13, 0x48, R12, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*13f0*/                   IADD3 R116, P0, PT, R116, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1400*/                   IMAD R98, R104, 0x8, R11 ;
        /*1410*/                   LOP3.LUT R13, R10, R109, RZ, 0xfc, !PT ;
        /*1420*/                   IMAD.IADD R90, R9, 0x1, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1430*/                   IADD3.X R117, PT, PT, R117, UR9, RZ, P0, !PT ;
        /*1440*/                   IMAD.MOV.U32 R12, RZ, RZ, R24 ;
        /*1450*/                   IADD3 R14, PT, PT, R25.reuse, 0x2, RZ ;
        /*1460*/                   IMAD R10, R25, UR5, RZ ;
        /*1470*/                   IADD3 R9, P0, PT, R7, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*1480*/                   LOP3.LUT R102, R13, 0x10, R0, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1490*/                   IMAD R11, R14, UR5, RZ ;
        /*14a0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R114 ;
        /*14b0*/                   SHF.R.S32.HI R8, RZ, 0x1f, R115 ;
        /*14c0*/                   LEA.HI.X R5, R24, RZ, RZ, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 81
        /*14d0*/                   LOP3.LUT R97, R98.reuse, 0x20, RZ, 0x3c, !PT ;
        /*14e0*/                   LOP3.LUT R96, R98.reuse, 0x40, RZ, 0x3c, !PT ;
        /*14f0*/                   LOP3.LUT R95, R98, 0x60, RZ, 0x3c, !PT ;
        /*1500*/                   LOP3.LUT R101, R102, 0x20, RZ, 0x3c, !PT ;
        /*1510*/                   LOP3.LUT R100, R102.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1520*/                   LOP3.LUT R99, R102, 0x60, RZ, 0x3c, !PT ;
        /*1530*/                   LOP3.LUT R93, R94.reuse, 0x8, RZ, 0x3c, !PT ;
        /*1540*/                   LOP3.LUT R92, R94.reuse, 0x240, RZ, 0x3c, !PT ;
        /*1550*/                   LOP3.LUT R91, R94, 0x248, RZ, 0x3c, !PT ;
        /*1560*/                   LOP3.LUT R89, R90, 0xa0, RZ, 0x3c, !PT ;
        /*1570*/                   LOP3.LUT R88, R90.reuse, 0x108, RZ, 0x3c, !PT ;
        /*1580*/                   LOP3.LUT R13, R90, 0x1a8, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1590*/                   LEA R17, P1, R104, R9, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*15a0*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*15b0*/                   IADD3 R14, P0, PT, R9, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*15c0*/                   WARPSYNC.ALL ;
        /*15d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*15e0*/                   ISETP.GE.U32.AND P6, PT, R14, 0x40040, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*15f0*/                   IMAD.X R20, RZ, RZ, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*1600*/                   IADD3.X R15, PT, PT, R5, -0x1, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1610*/                   IADD3 R14, P5, PT, R17, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 112
        /*1620*/                   ISETP.GE.U32.AND.EX P6, PT, R15, RZ, PT, P6 ;
        /*1630*/                   ISETP.LT.U32.AND P0, PT, R14, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1640*/                   IADD3 R15, P3, PT, R17.reuse, -0x3f, RZ ;
        /*1650*/                   IADD3.X R19, PT, PT, R20, -0x1, RZ, P5, !PT ;
        /*1660*/                   ISETP.LT.U32.AND P2, PT, R14, R114, PT ;
        /*1670*/                   IADD3 R16, P1, PT, R17, -0x3e, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1680*/                   IADD3 R14, P4, PT, R17, -0x3d, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1690*/                   IADD3.X R18, PT, PT, R20, -0x1, RZ, P3, !PT ;
        /*16a0*/                   ISETP.LT.AND.EX P0, PT, R19, R8, !P6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*16b0*/                   LDSM.16.M88.4 R68, [R102+UR4+0x800] ;
        /*16c0*/                   ISETP.LT.U32.AND P5, PT, R15.reuse, R115, PT ;
        /*16d0*/                   ISETP.LT.U32.AND P3, PT, R15, R114, PT ;
        /*16e0*/                   LDSM.16.M88.4 R36, [R102+UR4] ;
        /*16f0*/                   ISETP.LT.AND.EX P2, PT, R19, R7, !P6, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*1700*/                   IADD3.X R17, PT, PT, R20.reuse, -0x1, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1710*/                   LDSM.16.M88.4 R64, [R102+UR4+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*1720*/                   IADD3.X R15, PT, PT, R20, -0x1, RZ, P4, !PT ;
        /*1730*/                   ISETP.LT.U32.AND P4, PT, R16.reuse, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1740*/                   LDSM.16.M88.4 R60, [R102+UR4+0x1800] ;
        /*1750*/                   ISETP.LT.U32.AND P1, PT, R16, R114, PT ;
        /*1760*/                   P2R R16, PR, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1770*/                   LDS.64 R76, [R97+UR4+0x2800] ;
        /*1780*/                   P2R R118, PR, RZ, 0x4 ;
        /*1790*/                   ISETP.LT.U32.AND P0, PT, R14.reuse, R115, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*17a0*/                   LDSM.16.M88.4 R32, [R101+UR4] ;
        /*17b0*/                   ISETP.LT.U32.AND P2, PT, R14, R114, PT ;
        /*17c0*/                   ISETP.LT.AND.EX P5, PT, R18.reuse, R8.reuse, !P6, P5 ;
        /*17d0*/                   LDSM.16.M88.4 R52, [R101+UR4+0x1000] ;
        /*17e0*/                   ISETP.LT.AND.EX P3, PT, R18, R7.reuse, !P6, P3 ;
        /*17f0*/                   ISETP.LT.AND.EX P4, PT, R17.reuse, R8, !P6, P4 ;
        /*1800*/                   ISETP.LT.AND.EX P1, PT, R17, R7, !P6, P1 ;
        /*1810*/                   ISETP.LT.AND.EX P0, PT, R15.reuse, R8, !P6, P0 ;
        /*1820*/                   ISETP.LT.AND.EX P6, PT, R15, R7, !P6, P2 ;
        /*1830*/                   ISETP.NE.AND P2, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1840*/                   LDS.64 R14, [R98+UR4+0x2000] ;
        /*1850*/                   LDS.64 R16, [R97+UR4+0x2000] ;
        /*1860*/                   F2FP.F16.E4M3.UNPACK_B R44, R68 ;
        /*1870*/                   F2FP.F16.E4M3.UNPACK_B R45, R69 ;
        /*1880*/                   F2FP.F16.E4M3.UNPACK_B R46, R70 ;
        /*1890*/                   F2FP.F16.E4M3.UNPACK_B R47, R71 ;
        /*18a0*/                   F2FP.F16.E4M3.UNPACK_B R68, R68.H1 ;
        /*18b0*/                   F2FP.F16.E4M3.UNPACK_B R69, R69.H1 ;
        /*18c0*/                   F2FP.F16.E4M3.UNPACK_B R70, R70.H1 ;
        /*18d0*/                   F2FP.F16.E4M3.UNPACK_B R71, R71.H1 ;
        /*18e0*/                   F2FP.F16.E4M3.UNPACK_B R20, R36 ;
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R21, R37 ;
        /*1900*/                   F2FP.F16.E4M3.UNPACK_B R22, R38 ;
        /*1910*/                   F2FP.F16.E4M3.UNPACK_B R23, R39 ;
        /*1920*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
        /*1930*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*1940*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*1950*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*1960*/                   F2FP.F16.E4M3.UNPACK_B R40, R64 ;
        /*1970*/                   F2FP.F16.E4M3.UNPACK_B R41, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1980*/                   IMAD.MOV.U32 R18, RZ, RZ, R14.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1990*/                   F2FP.F16.E4M3.UNPACK_B R42, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19a0*/                   IMAD.MOV.U32 R24, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19b0*/                   F2FP.F16.E4M3.UNPACK_B R43, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19c0*/                   IMAD.MOV.U32 R19, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R26, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*19e0*/                   IMAD.MOV.U32 R25, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*19f0*/                   F2FP.F16.E4M3.UNPACK_B R27, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a00*/                   IMAD.MOV.U32 R73, RZ, RZ, R16.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a10*/                   F2FP.F16.E4M3.UNPACK_B R64, R64.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a20*/                   IMAD.MOV.U32 R49, RZ, RZ, R16 ;
        /*1a30*/                   HMMA.16816.F32 R56, R44, R18, RZ ;
        /*1a40*/                   IMAD.MOV.U32 R18, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a50*/                   F2FP.F16.E4M3.UNPACK_B R65, R65.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a60*/                   IMAD.MOV.U32 R19, RZ, RZ, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a70*/                   F2FP.F16.E4M3.UNPACK_B R66, R66.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1a80*/                   IMAD.MOV.U32 R72, RZ, RZ, R14.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1a90*/                   F2FP.F16.E4M3.UNPACK_B R67, R67.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1aa0*/                   IMAD.MOV.U32 R48, RZ, RZ, R14 ;
        /*1ab0*/                   HMMA.16816.F32 R28, R20, R24, RZ ;
        /*1ac0*/                   IMAD.MOV.U32 R24, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1ad0*/                   F2FP.F16.E4M3.UNPACK_B R62, R62.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ae0*/                   IMAD.MOV.U32 R25, RZ, RZ, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1af0*/                   F2FP.F16.E4M3.UNPACK_B R63, R63.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b00*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b10*/                   F2FP.F16.E4M3.UNPACK_B R84, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b20*/                   IMAD.MOV.U32 R15, RZ, RZ, R76 ;
        /*1b30*/                   HMMA.16816.F32 R72, R40, R72, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b40*/                   F2FP.F16.E4M3.UNPACK_B R85, R33 ;
        /*1b50*/                   F2FP.F16.E4M3.UNPACK_B R86, R34 ;
        /*1b60*/                   F2FP.F16.E4M3.UNPACK_B R87, R35 ;
        /*1b70*/                   F2FP.F16.E4M3.UNPACK_B R78, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1b80*/                   HMMA.16816.F32 R56, R68, R18, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1b90*/                   LDS.64 R18, [R98+UR4+0x2800] ;
        /*1ba0*/                   F2FP.F16.E4M3.UNPACK_B R79, R55 ;
        /*1bb0*/                   F2FP.F16.E4M3.UNPACK_B R32, R32.H1 ;
        /*1bc0*/                   F2FP.F16.E4M3.UNPACK_B R33, R33.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1bd0*/                   HMMA.16816.F32 R28, R36, R24, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1be0*/                   F2FP.F16.E4M3.UNPACK_B R24, R60.reuse ;
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R25, R61.reuse ;
        /*1c00*/                   F2FP.F16.E4M3.UNPACK_B R60, R60.H1 ;
        /*1c10*/                   F2FP.F16.E4M3.UNPACK_B R61, R61.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c20*/                   HMMA.16816.F32 R72, R64, R16, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1c30*/                   F2FP.F16.E4M3.UNPACK_B R34, R34.H1 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R35, R35.H1 ;
        /*1c50*/                   F2FP.F16.E4M3.UNPACK_B R54, R54.H1 ;
        /*1c60*/                   F2FP.F16.E4M3.UNPACK_B R55, R55.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1c70*/                   HMMA.16816.F32 R48, R24, R48, RZ ;
        /*1c80*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*1c90*/                   IMAD.MOV.U32 R76, RZ, RZ, R19 ;
        /*1ca0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*1cb0*/                   HMMA.16816.F32 R48, R60, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1cc0*/                   LDS.64 R16, [R95+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1cd0*/                   HMMA.16816.F32 R20, R20, R14.reuse, RZ ;
        /*1ce0*/                   HMMA.16816.F32 R40, R40, R14.reuse, RZ ;
        /*1cf0*/                   HMMA.16816.F32 R44, R44, R14.reuse, RZ ;
        /*1d00*/                   HMMA.16816.F32 R24, R24, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d10*/                   LDS.64 R14, [R96+UR4+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1d20*/                   HMMA.16816.F32 R36, R36, R76, R20 ;
        /*1d30*/                   LDSM.16.M88.4 R20, [R101+UR4+0x800] ;
        /*1d40*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*1d50*/                   HMMA.16816.F32 R64, R64, R76.reuse, R40 ;
        /*1d60*/                   LDSM.16.M88.4 R40, [R101+UR4+0x1800] ;
        /*1d70*/                   HMMA.16816.F32 R68, R68, R76.reuse, R44 ;
        /*1d80*/                   HMMA.16816.F32 R60, R60, R76, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1d90*/                   F2FP.F16.E4M3.UNPACK_B R76, R52 ;
        /*1da0*/                   LDS.64 R24, [R95+UR4+0x2800] ;
        /*1db0*/                   F2FP.F16.E4M3.UNPACK_B R77, R53 ;
        /*1dc0*/                   F2FP.F16.E4M3.UNPACK_B R52, R52.H1 ;
        /*1dd0*/                   F2FP.F16.E4M3.UNPACK_B R53, R53.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1de0*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
        /*1df0*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
        /*1e00*/                   HMMA.16816.F32 R28, R84, R18.reuse, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e10*/                   F2FP.F16.E4M3.UNPACK_B R80, R20 ;
        /*1e20*/                   F2FP.F16.E4M3.UNPACK_B R81, R21 ;
        /*1e30*/                   F2FP.F16.E4M3.UNPACK_B R82, R22 ;
        /*1e40*/                   F2FP.F16.E4M3.UNPACK_B R83, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1e50*/                   HMMA.16816.F32 R72, R76, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1e60*/                   F2FP.F16.E4M3.UNPACK_B R44, R40 ;
        /*1e70*/                   F2FP.F16.E4M3.UNPACK_B R45, R41 ;
        /*1e80*/                   F2FP.F16.E4M3.UNPACK_B R46, R42 ;
        /*1e90*/                   F2FP.F16.E4M3.UNPACK_B R47, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ea0*/                   HMMA.16816.F32 R56, R80, R18.reuse, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1eb0*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*1ec0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
        /*1ed0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*1ee0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ef0*/                   HMMA.16816.F32 R48, R44, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f00*/                   LDS.64 R18, [R96+UR4+0x2800] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f10*/                   IMAD.MOV.U32 R15, RZ, RZ, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f20*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
        /*1f30*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f50*/                   HMMA.16816.F32 R28, R32, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1f60*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1f70*/                   HMMA.16816.F32 R56, R20, R16.reuse, R56 ;
        /*1f80*/                   HMMA.16816.F32 R72, R52, R16.reuse, R72 ;
        /*1f90*/                   HMMA.16816.F32 R48, R40, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fa0*/                   LDS.64 R16, [R97+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1fb0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*1fc0*/                   IMAD.MOV.U32 R24, RZ, RZ, R19 ;
        /*1fd0*/                   HMMA.16816.F32 R36, R84, R14.reuse, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*1fe0*/                   LDS.64 R84, [R97+UR4+0x2880] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*1ff0*/                   HMMA.16816.F32 R68, R80, R14.reuse, R68 ;
        /*2000*/                   LDSM.16.M88.4 R80, [R100+UR4+0x1000] ;
        /*2010*/                   HMMA.16816.F32 R64, R76, R14.reuse, R64 ;
        /*2020*/                   LDSM.16.M88.4 R76, [R100+UR4+0x1800] ;
        /*2030*/                   HMMA.16816.F32 R60, R44, R14, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2040*/                   LDS.64 R14, [R98+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2050*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*2060*/                   LDSM.16.M88.4 R44, [R100+UR4] ;
        /*2070*/                   HMMA.16816.F32 R32, R32, R24.reuse, R36 ;
        /*2080*/                   LDSM.16.M88.4 R36, [R100+UR4+0x800] ;
        /*2090*/                   HMMA.16816.F32 R52, R52, R24.reuse, R64 ;
        /*20a0*/                   HMMA.16816.F32 R20, R20, R24.reuse, R68 ;
        /*20b0*/                   HMMA.16816.F32 R40, R40, R24, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*20c0*/                   F2FP.F16.E4M3.UNPACK_B R60, R80 ;
        /*20d0*/                   F2FP.F16.E4M3.UNPACK_B R61, R81 ;
        /*20e0*/                   F2FP.F16.E4M3.UNPACK_B R62, R82 ;
        /*20f0*/                   F2FP.F16.E4M3.UNPACK_B R63, R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2100*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2110*/                   F2FP.F16.E4M3.UNPACK_B R80, R80.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2120*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2130*/                   F2FP.F16.E4M3.UNPACK_B R81, R81.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2140*/                   IMAD.MOV.U32 R15, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2150*/                   F2FP.F16.E4M3.UNPACK_B R68, R44 ;
        /*2160*/                   F2FP.F16.E4M3.UNPACK_B R69, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2170*/                   HMMA.16816.F32 R72, R60, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2180*/                   F2FP.F16.E4M3.UNPACK_B R64, R36 ;
        /*2190*/                   F2FP.F16.E4M3.UNPACK_B R65, R37 ;
        /*21a0*/                   F2FP.F16.E4M3.UNPACK_B R66, R38 ;
        /*21b0*/                   F2FP.F16.E4M3.UNPACK_B R67, R39 ;
        /*21c0*/                   F2FP.F16.E4M3.UNPACK_B R70, R46 ;
        /*21d0*/                   F2FP.F16.E4M3.UNPACK_B R71, R47 ;
        /*21e0*/                   F2FP.F16.E4M3.UNPACK_B R36, R36.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*21f0*/                   HMMA.16816.F32 R24, R64, R18.reuse, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2200*/                   F2FP.F16.E4M3.UNPACK_B R56, R76 ;
        /*2210*/                   F2FP.F16.E4M3.UNPACK_B R57, R77 ;
        /*2220*/                   F2FP.F16.E4M3.UNPACK_B R58, R78 ;
        /*2230*/                   F2FP.F16.E4M3.UNPACK_B R59, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2240*/                   HMMA.16816.F32 R28, R68, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2250*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*2260*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*2270*/                   F2FP.F16.E4M3.UNPACK_B R39, R39.H1 ;
        /*2280*/                   F2FP.F16.E4M3.UNPACK_B R76, R76.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2290*/                   HMMA.16816.F32 R48, R56, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*22a0*/                   LDS.64 R18, [R98+UR4+0x2880] ;
        /*22b0*/                   F2FP.F16.E4M3.UNPACK_B R77, R77.H1 ;
        /*22c0*/                   F2FP.F16.E4M3.UNPACK_B R78, R78.H1 ;
        /*22d0*/                   F2FP.F16.E4M3.UNPACK_B R79, R79.H1 ;
        /*22e0*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*22f0*/                   HMMA.16816.F32 R24, R36, R16, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2300*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
        /*2310*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*2320*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*2330*/                   F2FP.F16.E4M3.UNPACK_B R82, R82.H1 ;
        /*2340*/                   F2FP.F16.E4M3.UNPACK_B R83, R83.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2350*/                   HMMA.16816.F32 R48, R76, R16.reuse, R48 ;
        /*2360*/                   HMMA.16816.F32 R28, R44, R16.reuse, R28 ;
        /*2370*/                   HMMA.16816.F32 R72, R80, R16, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2380*/                   LDS.64 R16, [R95+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2390*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*23a0*/                   IMAD.MOV.U32 R84, RZ, RZ, R19 ;
        /*23b0*/                   HMMA.16816.F32 R32, R68, R14.reuse, R32 ;
        /*23c0*/                   HMMA.16816.F32 R20, R64, R14.reuse, R20 ;
        /*23d0*/                   HMMA.16816.F32 R56, R56, R14.reuse, R40 ;
        /*23e0*/                   LDSM.16.M88.4 R40, [R99+UR4] ;
        /*23f0*/                   HMMA.16816.F32 R52, R60, R14, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2400*/                   LDS.64 R14, [R96+UR4+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2410*/                   IMAD.MOV.U32 R19, RZ, RZ, R16 ;
        /*2420*/                   HMMA.16816.F32 R32, R44, R84.reuse, R32 ;
        /*2430*/                   LDSM.16.M88.4 R44, [R99+UR4+0x800] ;
        /*2440*/                   HMMA.16816.F32 R36, R36, R84.reuse, R20 ;
        /*2450*/                   LDSM.16.M88.4 R20, [R99+UR4+0x1000] ;
        /*2460*/                   HMMA.16816.F32 R76, R76, R84.reuse, R56 ;
        /*2470*/                   LDSM.16.M88.4 R56, [R99+UR4+0x1800] ;
        /*2480*/                   HMMA.16816.F32 R52, R80, R84, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2490*/                   F2FP.F16.E4M3.UNPACK_B R60, R40 ;
        /*24a0*/                   LDS.64 R84, [R95+UR4+0x2880] ;
        /*24b0*/                   F2FP.F16.E4M3.UNPACK_B R61, R41 ;
        /*24c0*/                   F2FP.F16.E4M3.UNPACK_B R62, R42 ;
        /*24d0*/                   F2FP.F16.E4M3.UNPACK_B R63, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*24e0*/                   IMAD.MOV.U32 R18, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*24f0*/                   F2FP.F16.E4M3.UNPACK_B R40, R40.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2500*/                   IMAD.MOV.U32 R16, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2510*/                   F2FP.F16.E4M3.UNPACK_B R41, R41.H1 ;
        /*2520*/                   F2FP.F16.E4M3.UNPACK_B R42, R42.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2530*/                   HMMA.16816.F32 R28, R60, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2540*/                   F2FP.F16.E4M3.UNPACK_B R64, R44 ;
        /*2550*/                   F2FP.F16.E4M3.UNPACK_B R65, R45 ;
        /*2560*/                   F2FP.F16.E4M3.UNPACK_B R66, R46 ;
        /*2570*/                   F2FP.F16.E4M3.UNPACK_B R67, R47 ;
        /*2580*/                   F2FP.F16.E4M3.UNPACK_B R68, R20 ;
        /*2590*/                   F2FP.F16.E4M3.UNPACK_B R69, R21 ;
        /*25a0*/                   F2FP.F16.E4M3.UNPACK_B R70, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*25b0*/                   HMMA.16816.F32 R24, R64, R18, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*25c0*/                   F2FP.F16.E4M3.UNPACK_B R71, R23 ;
        /*25d0*/                   F2FP.F16.E4M3.UNPACK_B R80, R56 ;
        /*25e0*/                   F2FP.F16.E4M3.UNPACK_B R81, R57 ;
        /*25f0*/                   F2FP.F16.E4M3.UNPACK_B R82, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2600*/                   HMMA.16816.F32 R72, R68, R18, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2610*/                   F2FP.F16.E4M3.UNPACK_B R83, R59 ;
        /*2620*/                   F2FP.F16.E4M3.UNPACK_B R43, R43.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2630*/                   IMAD.MOV.U32 R15, RZ, RZ, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2640*/                   F2FP.F16.E4M3.UNPACK_B R44, R44.H1 ;
        /*2650*/                   F2FP.F16.E4M3.UNPACK_B R45, R45.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2660*/                   HMMA.16816.F32 R48, R80, R18, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2670*/                   LDS.64 R18, [R96+UR4+0x2880] ;
        /*2680*/                   F2FP.F16.E4M3.UNPACK_B R46, R46.H1 ;
        /*2690*/                   F2FP.F16.E4M3.UNPACK_B R47, R47.H1 ;
        /*26a0*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*26b0*/                   F2FP.F16.E4M3.UNPACK_B R21, R21.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*26c0*/                   HMMA.16816.F32 R28, R40, R16, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*26d0*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*26e0*/                   F2FP.F16.E4M3.UNPACK_B R23, R23.H1 ;
        /*26f0*/                   F2FP.F16.E4M3.UNPACK_B R56, R56.H1 ;
        /*2700*/                   F2FP.F16.E4M3.UNPACK_B R57, R57.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2710*/                   HMMA.16816.F32 R24, R44, R16, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2720*/                   F2FP.F16.E4M3.UNPACK_B R58, R58.H1 ;
        /*2730*/                   F2FP.F16.E4M3.UNPACK_B R59, R59.H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2740*/                   HMMA.16816.F32 R72, R20, R16.reuse, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2750*/                   FMNMX R28, RZ, R28, !PT ;
        /*2760*/                   FMNMX R29, RZ, R29, !PT ;
        /*2770*/                   FMNMX R30, RZ, R30, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2780*/                   HMMA.16816.F32 R48, R56, R16, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2790*/                   FMNMX R31, RZ, R31, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27a0*/                   FADD R28, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*27b0*/                   FMNMX R24, RZ, R24, !PT ;
        /*27c0*/                   FMNMX R25, RZ, R25, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*27d0*/                   FADD R30, R30, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*27e0*/                   FMNMX R26, RZ, R26, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*27f0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2800*/                   FMNMX R27, RZ, R27, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2810*/                   IMAD.MOV.U32 R84, RZ, RZ, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2820*/                   FMNMX R72, RZ, R72, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2830*/                   FADD R24, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2840*/                   FMNMX R73, RZ, R73, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2850*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2860*/                   HMMA.16816.F32 R32, R60, R14.reuse, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2870*/                   FMNMX R74, RZ, R74, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2880*/                   SHFL.BFLY PT, R17, R28, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2890*/                   FMNMX R75, RZ, R75, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*28a0*/                   FADD R72, R72, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28b0*/                   FMNMX R49, RZ, R49, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*28c0*/                   SHFL.BFLY PT, R19, R30, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*28d0*/                   FMNMX R16, RZ, R51, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*28e0*/                   HMMA.16816.F32 R52, R68, R14.reuse, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*28f0*/                   FADD R74, R74, R75 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2900*/                   SHFL.BFLY PT, R25, R24, 0x1, 0x1f ;
        /*2910*/                   SHFL.BFLY PT, R27, R26, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2920*/                   HMMA.16816.F32 R36, R64, R14.reuse, R36 ;
        /*2930*/                   HMMA.16816.F32 R76, R80, R14, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2940*/                   FMNMX R14, RZ, R48, !PT ;
        /*2950*/                   FMNMX R15, RZ, R50, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2960*/                   FADD R14, R14, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2970*/                   HMMA.16816.F32 R32, R40, R84, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2980*/                   FADD R15, R15, R16 ;
        /*2990*/                   FADD R16, R28, R17 ;
        /*29a0*/                   FADD R24, R24, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*29b0*/                   SHFL.BFLY PT, R40, R15, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29c0*/                   FADD R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29d0*/                   HMMA.16816.F32 R52, R20, R84, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*29e0*/                   FADD R20, R30, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*29f0*/                   HMMA.16816.F32 R36, R44, R84.reuse, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a00*/                   FMNMX R32, RZ, R32, !PT ;
        /*2a10*/                   FMNMX R33, RZ, R33, !PT ;
        /*2a20*/                   FMNMX R34, RZ, R34, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 101
        /*2a30*/                   HMMA.16816.F32 R76, R56, R84, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a40*/                   FMNMX R35, RZ, R35, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a50*/                   FADD R32, R32, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a60*/                   FMNMX R52, RZ, R52, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a70*/                   SHFL.BFLY PT, R33, R72, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2a80*/                   FMNMX R53, RZ, R53, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a90*/                   FADD R34, R34, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2aa0*/                   FMNMX R54, RZ, R54, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ab0*/                   SHFL.BFLY PT, R21, R32, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ac0*/                   FMNMX R55, RZ, R55, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ad0*/                   FADD R52, R52, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ae0*/                   FMNMX R36, RZ, R36, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2af0*/                   SHFL.BFLY PT, R23, R34, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b00*/                   FMNMX R37, RZ, R37, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b10*/                   FADD R54, R54, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b20*/                   FMNMX R38, RZ, R38, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b30*/                   SHFL.BFLY PT, R41, R52, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b40*/                   FMNMX R39, RZ, R39, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b50*/                   FADD R36, R36, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b60*/                   FMNMX R76, RZ, R76, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b70*/                   SHFL.BFLY PT, R35, R74, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2b80*/                   FMNMX R77, RZ, R77, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b90*/                   FADD R38, R38, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2ba0*/                   FMNMX R78, RZ, R78, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2bb0*/                   SHFL.BFLY PT, R37, R54, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 102
        /*2bc0*/                   FMNMX R79, RZ, R79, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2bd0*/                   FADD R76, R76, R77 ;
        /*2be0*/                   FADD R40, R15, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2bf0*/                   SHFL.BFLY PT, R29, R36, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c00*/                   FADD R18, R72, R33 ;
        /*2c10*/                   FADD R78, R78, R79 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c20*/                   SHFL.BFLY PT, R39, R14, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c30*/                   FADD R17, R32, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2c40*/                   LOP3.LUT R32, R9, 0x1f, R0, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c50*/                   SHFL.BFLY PT, R43, R76, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c60*/                   FADD R21, R34, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c70*/                   SHFL.BFLY PT, R31, R38, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2c80*/                   FADD R19, R52, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2c90*/                   SHFL.BFLY PT, R45, R78, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ca0*/                   FADD R22, R74, R35 ;
        /*2cb0*/                   FADD R23, R54, R37 ;
	// Write visible FP32 logits to the workspace for top-k.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2cc0*/                   STS.64 [R94+UR4+0x3000], R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cd0*/                   FADD R25, R36, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2ce0*/                   STS.64 [R94+UR4+0x3010], R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2cf0*/                   FADD R28, R14, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d00*/                   STS.64 [R93+UR4+0x3000], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2d10*/                   IMAD.WIDE R14, R10, 0x4, R116 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d20*/                   FADD R29, R76, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d30*/                   STS.64 [R93+UR4+0x3010], R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2d40*/                   IMAD.HI.U32 R17, R32, -0xf0f0f0f, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d50*/                   FADD R27, R38, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d60*/                   STS.64 [R92+UR4+0x3000], R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2d70*/                   FADD R41, R78, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2d80*/                   STS.64 [R92+UR4+0x3010], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 109
        /*2d90*/                   IMAD.WIDE R20, R11, 0x4, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2da0*/                   STS.64 [R91+UR4+0x3000], R26 ;
        /*2db0*/                   STS.64 [R91+UR4+0x3010], R40 ;
        /*2dc0*/                   NOP ;
        /*2dd0*/                   LDS.64 R18, [R90+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*2de0*/                   LOP3.LUT R28, R9, 0x20, R112, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2df0*/                   IMAD.MOV.U32 R27, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2e00*/                   SHF.R.U32.HI R26, RZ, 0x8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e10*/                   LDS.64 R22, [R88+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2e20*/                   IMAD.MOV.U32 R29, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2e30*/                   IMAD.HI.U32 R16, R28, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e40*/                   LDS.64 R24, [R13+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2e50*/                   IMNMX.U32 R17, R26, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2e60*/                   LDS.64 R30, [R89+UR4+0x3000] ;
        /*2e70*/               @P2 STG.E desc[UR6][R14.64], R18 ;
        /*2e80*/                   ISETP.NE.AND P2, PT, R118, RZ, PT ;
        /*2e90*/               @P4 STG.E desc[UR6][R14.64+0x8], R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ea0*/                   ISETP.GE.U32.AND P4, PT, R12, R103, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2eb0*/               @P0 STG.E desc[UR6][R14.64+0xc], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*2ec0*/                   ISETP.GE.U32.AND.EX P0, PT, R6, RZ, PT, P4 ;
        /*2ed0*/                   ISETP.LT.U32.AND P4, PT, R28, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2ee0*/               @P5 STG.E desc[UR6][R14.64+0x4], R30 ;
        /*2ef0*/                   ISETP.LT.U32.AND P5, PT, R32, R113, PT ;
        /*2f00*/                   ISETP.LT.U32.AND.EX P4, PT, R5.reuse, RZ, !P0, P4 ;
        /*2f10*/               @P2 STG.E desc[UR6][R20.64], R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 85
        /*2f20*/                   SHF.R.U32.HI R22, RZ, 0x8, R16 ;
        /*2f30*/                   ISETP.LT.U32.AND.EX P5, PT, R5, RZ, !P0, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f40*/               @P1 STG.E desc[UR6][R20.64+0x8], R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*2f50*/                   IMNMX.U32 R18, R22, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2f60*/                   LEA R14, P2, R17.reuse, R2.reuse, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2f70*/               @P3 STG.E desc[UR6][R20.64+0x4], R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2f80*/                   LEA R16, P1, R18.reuse, R2, 0x2 ;
        /*2f90*/                   LEA.HI.X R15, R17, R3.reuse, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 108
        /*2fa0*/               @P6 STG.E desc[UR6][R20.64+0xc], R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 88
        /*2fb0*/                   LEA.HI.X R17, R18, R3, RZ, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*2fc0*/                   LDC.64 R18, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 87
        /*2fd0*/               @P5 LDG.E R27, desc[UR6][R14.64] ;
        /*2fe0*/               @P4 LDG.E R29, desc[UR6][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*2ff0*/                   IMAD R23, R22, -0x110, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3000*/                   LOP3.LUT R36, R9.reuse, 0x8, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 86
        /*3010*/                   IMAD R26, R26, -0x110, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3020*/                   LOP3.LUT R50, R9, 0x38, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 95
        /*3030*/                   IMAD R23, R23, UR11, RZ ;
        /*3040*/                   IMAD R21, R26, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3050*/                   SHF.R.S32.HI R25, RZ, 0x1f, R23 ;
        /*3060*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3070*/                   SHF.R.S32.HI R24, RZ, 0x1f, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3080*/                   IMAD.WIDE.U32 R14, R27, UR10, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 94
        /*3090*/                   SHF.R.S32.HI R22, RZ, 0x1f, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30a0*/                   IMAD R24, R24, UR10, RZ ;
        /*30b0*/                   IADD3 R32, P1, PT, R21, R14, RZ ;
        /*30c0*/                   IMAD.WIDE.U32 R16, R29, UR10, R18 ;
        /*30d0*/                   SHF.R.S32.HI R19, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*30e0*/                   LOP3.LUT R14, R9, 0x10, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*30f0*/                   IMAD R22, R22, UR10, RZ ;
        /*3100*/                   IADD3 R34, P2, PT, R23, R16, RZ ;
        /*3110*/                   IMAD R24, R27, R4.reuse, R24 ;
        /*3120*/                   IMAD R22, R29, R4, R22 ;
        /*3130*/                   IADD3.X R33, PT, PT, R19, R15, R24, P1, !PT ;
        /*3140*/                   IADD3.X R35, PT, PT, R25, R17, R22, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3150*/                   IADD3 R52, P2, PT, R110, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3160*/                   STS.128 [R108+UR4+0x3000], R32 ;
        /*3170*/                   NOP ;
        /*3180*/                   LDS.128 R16, [R107+UR4+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3190*/                   IMAD.X R51, RZ, RZ, R5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31a0*/                   ISETP.GE.U32.AND P1, PT, R52, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*31b0*/                   LDS.128 R20, [R107+UR4+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31c0*/                   ISETP.GE.U32.AND P2, PT, R36, R113.reuse, PT ;
        /*31d0*/                   ISETP.GE.U32.AND.EX P3, PT, R51, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*31e0*/                   LDS.128 R24, [R107+UR4+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*31f0*/                   ISETP.GE.U32.AND P1, PT, R14, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3200*/                   LOP3.LUT R32, R9, 0x18, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3210*/                   LDS.128 R28, [R107+UR4+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3220*/                   SEL R14, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3230*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3240*/                   LDS.128 R36, [R107+UR4+0x30c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3250*/                   ISETP.GE.U32.AND P2, PT, R32, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3260*/                   SEL R32, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3270*/                   LDS.128 R40, [R107+UR4+0x3140] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3280*/                   SEL R15, R14, RZ, !P0 ;
        /*3290*/                   SEL R32, R32, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*32a0*/                   LDS.128 R44, [R107+UR4+0x31c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*32b0*/                   ISETP.NE.U32.AND P6, PT, R15, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*32c0*/                   ISETP.GE.U32.AND.EX P1, PT, R5, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*32d0*/                   LOP3.LUT R34, R9, 0x20, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*32e0*/                   ISETP.GE.U32.AND.EX P2, PT, R5, RZ, PT, P2 ;
        /*32f0*/                   ISETP.GE.U32.AND P3, PT, R34, R113, PT ;
        /*3300*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3310*/                   IADD3 R14, P4, PT, R109, R16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3320*/                   LOP3.LUT R16, R9, 0x28, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3330*/                   IADD3 R48, P5, PT, R109, R20, RZ ;
        /*3340*/                   IMAD.X R15, RZ, RZ, R17, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3350*/                   ISETP.NE.U32.AND P4, PT, R32, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3360*/                   LDS.128 R32, [R107+UR4+0x3040] ;
        /*3370*/                   IMAD.X R49, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3380*/                   ISETP.GE.U32.AND P5, PT, R16, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3390*/                   SEL R16, RZ, 0x10, P1 ;
        /*33a0*/              @!PT LDS RZ, [RZ] ;
        /*33b0*/              @!PT LDS RZ, [RZ] ;
        /*33c0*/              @!PT LDS RZ, [RZ] ;
        /*33d0*/                   LDGSTS.E.BYPASS.128 [R106], desc[UR6][R14.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*33e0*/                   LOP3.LUT R20, R9, 0x30, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*33f0*/                   SEL R17, R16, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3400*/                   IADD3 R16, P6, PT, R109, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3410*/                   LDGSTS.E.BYPASS.128 [R106+0x400], desc[UR6][R48.64], P4 ;
        /*3420*/                   ISETP.NE.U32.AND P4, PT, R17, RZ, PT ;
        /*3430*/                   SEL R24, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3440*/                   IMAD.X R17, RZ, RZ, R25, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3450*/                   ISETP.GE.U32.AND P1, PT, R20, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3460*/                   SEL R14, RZ, 0x10, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3470*/                   IADD3 R20, P6, PT, R109, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3480*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3490*/                   SEL R24, R24, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*34a0*/                   IMAD.X R21, RZ, RZ, R29, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*34b0*/                   SEL R14, R14, RZ, !P0 ;
        /*34c0*/                   LDGSTS.E.BYPASS.128 [R106+0x800], desc[UR6][R16.64], P4 ;
        /*34d0*/                   SEL R15, RZ, 0x10, P3 ;
        /*34e0*/                   ISETP.NE.U32.AND P6, PT, R24, RZ, PT ;
        /*34f0*/                   ISETP.NE.U32.AND P4, PT, R14, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3500*/                   IADD3 R14, P3, PT, R109, R18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3510*/                   ISETP.GE.U32.AND P2, PT, R50, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3520*/                   SEL R18, R15, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3530*/                   IMAD.X R15, RZ, RZ, R19, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3540*/                   ISETP.GE.U32.AND.EX P1, PT, R5, RZ, PT, P1 ;
        /*3550*/                   ISETP.GE.U32.AND.EX P2, PT, R5, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3560*/                   LDGSTS.E.BYPASS.128 [R106+0xc00], desc[UR6][R20.64], P6 ;
        /*3570*/                   ISETP.NE.U32.AND P3, PT, R18, RZ, PT ;
        /*3580*/                   SEL R18, RZ, 0x10, P1 ;
        /*3590*/                   LDGSTS.E.BYPASS.128 [R106+0x1000], desc[UR6][R14.64], P4 ;
        /*35a0*/                   SEL R19, RZ, 0x10, P2 ;
        /*35b0*/                   SEL R17, R18, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35c0*/                   IADD3 R16, P1, PT, R109, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35d0*/                   SEL R19, R19, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*35e0*/                   IADD3 R18, P6, PT, R109, R26, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*35f0*/                   ISETP.NE.U32.AND P2, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3600*/                   IMAD.X R17, RZ, RZ, R23, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3610*/                   ISETP.NE.U32.AND P1, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3620*/                   IMAD.X R19, RZ, RZ, R27, P6 ;
        /*3630*/                   IADD3 R20, P6, PT, R109, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3640*/                   LOP3.LUT R24, R9.reuse, 0x14, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3650*/                   LDGSTS.E.BYPASS.128 [R106+0x1400], desc[UR6][R16.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3660*/                   LOP3.LUT R28, R9, 0xc, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3670*/                   IMAD.X R21, RZ, RZ, R31, P6 ;
        /*3680*/                   IADD3 R14, P6, PT, R109, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3690*/                   ISETP.GE.U32.AND P4, PT, R24, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36a0*/                   LDGSTS.E.BYPASS.128 [R106+0x1800], desc[UR6][R18.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36b0*/                   IADD3 R24, P2, PT, R52, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*36c0*/                   IMAD.X R15, RZ, RZ, R33, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*36d0*/                   LOP3.LUT R22, R9, 0x1c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*36e0*/                   LDGSTS.E.BYPASS.128 [R106+0x1c00], desc[UR6][R20.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*36f0*/                   ISETP.GE.U32.AND P5, PT, R28, R113.reuse, PT ;
        /*3700*/                   IMAD.X R23, RZ, RZ, R51, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3710*/                   IADD3 R16, P6, PT, R109, R36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3720*/                   ISETP.GE.U32.AND P3, PT, R22, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3730*/                   LOP3.LUT R22, R9, 0x24, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3740*/                   IMAD.X R17, RZ, RZ, R37, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3750*/                   ISETP.GE.U32.AND P2, PT, R24, R113.reuse, PT ;
        /*3760*/                   ISETP.GE.U32.AND.EX P5, PT, R5, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3770*/                   IADD3 R18, P6, PT, R109, R40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3780*/                   LOP3.LUT R24, R9, 0x2c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3790*/                   ISETP.GE.U32.AND P1, PT, R22, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*37a0*/                   IMAD.X R19, RZ, RZ, R41, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37b0*/                   ISETP.GE.U32.AND.EX P2, PT, R23, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*37c0*/                   SEL R22, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*37d0*/                   LOP3.LUT R26, R9, 0x34, R110.reuse, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*37e0*/                   ISETP.GE.U32.AND P5, PT, R24, R113, PT ;
        /*37f0*/                   ISETP.GE.U32.AND.EX P4, PT, R5, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 83
        /*3800*/                   LOP3.LUT R24, R9, 0x3c, R110, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3810*/                   IADD3 R20, P6, PT, R109, R44, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3820*/                   SEL R23, RZ, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3830*/                   ISETP.GE.U32.AND P2, PT, R26, R113.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3840*/                   IMAD.X R21, RZ, RZ, R45, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3850*/                   SEL R26, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3860*/                   ISETP.GE.U32.AND P4, PT, R24, R113, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3870*/                   SEL R24, R22, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3880*/                   ISETP.GE.U32.AND.EX P3, PT, R5, RZ, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3890*/                   IADD3 R22, P6, PT, R109, R34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38a0*/                   SEL R28, RZ, 0x10, P3 ;
        /*38b0*/                   SEL R25, R23, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38c0*/                   IMAD.X R23, RZ, RZ, R35, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*38d0*/                   ISETP.GE.U32.AND.EX P1, PT, R5, RZ, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*38e0*/                   ISETP.NE.U32.AND P3, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*38f0*/                   IADD3 R24, P6, PT, R109, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3900*/                   SEL R29, RZ, 0x10, P1 ;
        /*3910*/                   ISETP.NE.U32.AND P1, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3920*/                   IMAD.X R25, RZ, RZ, R39, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3930*/                   ISETP.GE.U32.AND.EX P5, PT, R5, RZ, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3940*/                   SEL R27, R26, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3950*/                   IADD3 R26, P6, PT, R109, R42, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3960*/                   SEL R28, R28, RZ, !P0 ;
        /*3970*/                   SEL R30, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*3980*/                   ISETP.GE.U32.AND.EX P2, PT, R5.reuse, RZ, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3990*/                   LDGSTS.E.BYPASS.128 [R105], desc[UR6][R14.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 84
        /*39a0*/                   ISETP.GE.U32.AND.EX P4, PT, R5, RZ, PT, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39b0*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*39c0*/                   IMAD.X R27, RZ, RZ, R43, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*39d0*/                   SEL R29, R29, RZ, !P0 ;
        /*39e0*/                   LDGSTS.E.BYPASS.128 [R105+0x400], desc[UR6][R16.64], P3 ;
        /*39f0*/                   ISETP.NE.U32.AND P6, PT, R28, RZ, PT ;
        /*3a00*/                   SEL R28, RZ, 0x10, P2 ;
        /*3a10*/                   SEL R31, RZ, 0x10, P4 ;
        /*3a20*/                   ISETP.NE.U32.AND P2, PT, R29, RZ, PT ;
        /*3a30*/                   SEL R30, R30, RZ, !P0 ;
        /*3a40*/                   LDGSTS.E.BYPASS.128 [R105+0x800], desc[UR6][R18.64], P5 ;
        /*3a50*/                   SEL R29, R28, RZ, !P0 ;
        /*3a60*/                   SEL R31, R31, RZ, !P0 ;
        /*3a70*/                   LDGSTS.E.BYPASS.128 [R105+0xc00], desc[UR6][R20.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3a80*/                   IADD3 R28, P0, PT, R109, R46, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3a90*/                   ISETP.NE.U32.AND P3, PT, R29, RZ, PT ;
        /*3aa0*/                   ISETP.NE.U32.AND P1, PT, R30, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 93
        /*3ab0*/                   IMAD.X R29, RZ, RZ, R47, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3ac0*/                   IADD3 R12, P0, PT, R12, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3ad0*/                   LDGSTS.E.BYPASS.128 [R105+0x1000], desc[UR6][R22.64], P2 ;
        /*3ae0*/                   ISETP.NE.U32.AND P4, PT, R31, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3af0*/                   IADD3 R116, P2, PT, R116, 0x100, RZ ;
        /*3b00*/                   IMAD.X R6, RZ, RZ, R6, P0 ;
        /*3b10*/                   ISETP.NE.U32.AND P0, PT, R111, R12, PT ;
        /*3b20*/                   IMAD.X R117, RZ, RZ, R117, P2 ;
        /*3b30*/                   ISETP.NE.U32.AND.EX P0, PT, RZ, R6, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b40*/                   LDGSTS.E.BYPASS.128 [R105+0x1400], desc[UR6][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3b50*/                   IADD3 R9, P1, PT, R9, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b60*/                   LDGSTS.E.BYPASS.128 [R105+0x1800], desc[UR6][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3b70*/                   IMAD.X R5, RZ, RZ, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 92
        /*3b80*/                   LDGSTS.E.BYPASS.128 [R105+0x1c00], desc[UR6][R28.64], P4 ;
        /*3b90*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 82
        /*3ba0*/               @P0 BRA `(.L_x_1) ;
.L_x_0:
        /*3bb0*/                   DEPBAR.LE SB0, 0x0 ;
        /*3bc0*/                   WARPSYNC.ALL ;
        /*3bd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3be0*/                   EXIT ;
.L_x_2:
        /*3bf0*/                   BRA `(.L_x_2);
        /*3c00*/                   NOP;
        /*3c10*/                   NOP;
        /*3c20*/                   NOP;
        /*3c30*/                   NOP;
        /*3c40*/                   NOP;
        /*3c50*/                   NOP;
        /*3c60*/                   NOP;
        /*3c70*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
