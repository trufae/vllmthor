// Triton AOT example for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_compress_qsa_groups_kernel/source-only.ptx
// PTX SHA-256 c8139a183a95287eacf8dd815e789f4e11546ad34b8e33562667bfde57bce7ea
// Resources are 24 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// The unfused QSA path pools a complete raw-key group across activations and the history ring and emits the first token's rotary position.
//
// Source phases
//   L455  Resolve request, current chunk, ring block and whether this row has a completed compressed slot.
//   L485  Loop serially over the compression ratio. Each member has separate masked raw and ring load sites followed by a select.
//   L515  Store pooled rows across the full launch, including rows that cannot write a compressed cache slot.
//   L521  Return the first member's three rotary coordinates from the current chunk or history ring.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._compress_qsa_groups_kernel --------------------------
	.section	.text._compress_qsa_groups_kernel,"ax",@progbits
	.align	128
        .global         _compress_qsa_groups_kernel
        .type           _compress_qsa_groups_kernel,@function
        .size           _compress_qsa_groups_kernel,(.L_x_1 - _compress_qsa_groups_kernel)
        .other          _compress_qsa_groups_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_compress_qsa_groups_kernel:
.text._compress_qsa_groups_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 417
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 453
        /*0010*/                   S2UR UR30, SR_CTAID.X ;
	// Resolve request, current chunk, ring block and whether this row has a completed compressed slot.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 455
        /*0020*/                   LDCU.64 UR4, c[0x0][0x3a8] ;
        /*0030*/                   LDCU.64 UR26, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0040*/                   LDC R5, c[0x0][0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 468
        /*0050*/                   LDC.64 R6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 467
        /*0060*/                   UMOV UR43, 0xffffffff ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0070*/                   LDCU.64 UR6, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 487
        /*0080*/                   LDCU.64 UR14, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 455
        /*0090*/                   ULEA UR4, UP0, UR30, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 473
        /*00a0*/                   LDCU.64 UR28, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 455
        /*00b0*/                   ULEA.HI.X UR5, UR30, UR5, URZ, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 456
        /*00c0*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
        /*00d0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        /*00e0*/                   LDG.E R2, desc[UR26][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 457
        /*00f0*/                   LDCU.64 UR4, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 456
        /*0100*/                   IMAD.U32 R3, RZ, RZ, UR30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 457
        /*0110*/                   UIMAD.WIDE.U32 UR4, UR30, 0x8, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0120*/                   IMAD.U32 R8, RZ, RZ, UR4 ;
        /*0130*/                   IMAD.U32 R9, RZ, RZ, UR5 ;
        /*0140*/                   LDG.E.64 R8, desc[UR26][R8.64] ;
        /*0150*/                   ISETP.GE.AND P0, PT, R2.reuse, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 459
        /*0160*/                   IADD3 R5, PT, PT, R5, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 457
        /*0170*/                   IMNMX R0, RZ, R2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 459
        /*0180*/                   ISETP.GT.AND P0, PT, R2, -0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 457
        /*0190*/                   IMNMX R11, R0, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 456
        /*01a0*/                   LDC.64 R4, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 468
        /*01b0*/                   IMAD.WIDE R6, R11, 0x4, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 467
        /*01c0*/               @P0 LDG.E R6, desc[UR26][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 456
        /*01d0*/                   IMAD.WIDE.U32 R2, R3, 0x8, R4 ;
        /*01e0*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 457
        /*01f0*/                   LDG.E.64 R2, desc[UR26][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 461
        /*0200*/                   IMAD.WIDE R4, R11, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 463
        /*0210*/               @P0 LDG.E R10, desc[UR26][R4.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 460
        /*0220*/               @P0 LDG.E R0, desc[UR26][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0230*/                   R2UR UR10, R8 ;
        /*0240*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 460
        /*0250*/                   UMOV UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 497
        /*0260*/                   USHF.R.S32.HI UR34, URZ, 0x1f, UR28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0270*/                   R2UR UR11, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 454
        /*0280*/                   S2R R16, SR_TID.X ;
        /*0290*/                   LOP3.LUT R5, R16, 0x7f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 467
        /*02a0*/               @P0 R2UR UR43, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 503
        /*02b0*/                   UISETP.LT.AND UP0, UPT, URZ, UR43, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 457
        /*02c0*/                   R2UR UR32, R2 ;
        /*02d0*/                   R2UR UR33, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 503
        /*02e0*/                   USEL UR8, URZ, UR43, !UP0 ;
        /*02f0*/                   UIMAD.WIDE.U32 UR16, UR8, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 488
        /*0300*/                   UIADD3 UR49, UP3, UPT, UR32, -0x2, URZ ;
        /*0310*/                   UIADD3 UR42, UP1, UPT, UR32, -0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 503
        /*0320*/                   UIMAD UR4, UR8, UR4, UR17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 488
        /*0330*/                   UIADD3 UR47, UP4, UPT, UR32, -0x1, URZ ;
        /*0340*/                   UIADD3.X UR48, UPT, UPT, UR33, -0x1, URZ, UP3, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 487
        /*0350*/                   ULEA UR14, UP0, UR16, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 488
        /*0360*/                   UIADD3.X UR51, UPT, UPT, UR33, -0x1, URZ, UP1, !UPT ;
        /*0370*/                   UIADD3.X UR46, UPT, UPT, UR33, -0x1, URZ, UP4, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0380*/                   USHF.R.S32.HI UR25, URZ, 0x1f, UR48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 487
        /*0390*/                   ULEA.HI.X UR16, UR16, UR15, UR4, 0x1, UP0 ;
        /*03a0*/                   UISETP.GT.U32.AND UP0, UPT, UR10, -0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 463
        /*03b0*/                   UMOV UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 488
        /*03c0*/                   UIADD3 UR45, UP5, UPT, UR32, -0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 463
        /*03d0*/               @P0 R2UR UR4, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*03e0*/                   USHF.R.S32.HI UR10, URZ, 0x1f, UR51 ;
        /*03f0*/                   USHF.R.S32.HI UR19, URZ, 0x1f, UR46 ;
        /*0400*/                   ULEA.HI UR25, UP3, UR25, UR49, URZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 488
        /*0410*/                   UIADD3.X UR50, UPT, UPT, UR33, -0x1, URZ, UP5, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0420*/                   ULEA.HI UR10, UP4, UR10, UR42, URZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 460
        /*0430*/               @P0 R2UR UR5, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0440*/                   ULEA.HI UR19, UP5, UR19, UR47, URZ, 0x3 ;
        /*0450*/                   UIADD3.X UR31, UPT, UPT, URZ, UR48, URZ, UP3, !UPT ;
        /*0460*/                   ULOP3.LUT UR25, UR25, 0xfffffff8, URZ, 0xc0, !UPT ;
        /*0470*/                   UIADD3.X UR13, UPT, UPT, URZ, UR51, URZ, UP4, !UPT ;
        /*0480*/                   UIADD3.X UR23, UPT, UPT, URZ, UR46, URZ, UP5, !UPT ;
        /*0490*/                   ULOP3.LUT UR19, UR19, 0xfffffff8, URZ, 0xc0, !UPT ;
        /*04a0*/                   ULOP3.LUT UR31, UR31, 0x7fffffff, URZ, 0xc0, !UPT ;
        /*04b0*/                   UIADD3 UR25, UP4, UPT, -UR25, UR49, URZ ;
        /*04c0*/                   ULOP3.LUT UR23, UR23, 0x7fffffff, URZ, 0xc0, !UPT ;
        /*04d0*/                   UIADD3 UR19, UP5, UPT, -UR19, UR47, URZ ;
        /*04e0*/                   UIADD3.X UR31, UPT, UPT, ~UR31, UR48, URZ, UP4, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 496
        /*04f0*/                   USHF.R.S32.HI UR36, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 493
        /*0500*/                   UISETP.LT.U32.AND UP4, UPT, UR4, UR28, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0510*/                   UIADD3.X UR23, UPT, UPT, ~UR23, UR46, URZ, UP5, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 493
        /*0520*/                   UISETP.LT.AND.EX UP5, UPT, UR36, UR34, UPT, UP4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 466
        /*0530*/                   UIADD3 UR6, UPT, UPT, UR30, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 493
        /*0540*/                   USEL UR54, UR4, UR28, UP5 ;
        /*0550*/                   USEL UR55, UR36, UR34, UP5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 466
        /*0560*/                   USHF.R.S32.HI UR9, URZ, 0x1f, UR6 ;
        /*0570*/                   UIADD3 UR38, UP5, UPT, UR32, -UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0580*/                   USHF.R.S32.HI UR37, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 466
        /*0590*/                   UIADD3.X UR40, UPT, UPT, UR33, ~UR9, URZ, UP5, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 503
        /*05a0*/                   UIADD3 UR15, UP5, UPT, UR5, -UR38, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 479
        /*05b0*/                   UISETP.GE.AND UP4, UPT, UR30, UR4, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 503
        /*05c0*/                   UIADD3.X UR35, UPT, UPT, UR37, ~UR40, URZ, UP5, !UPT ;
        /*05d0*/                   UISETP.GT.U32.AND UP2, UPT, UR32, 0x2, UPT ;
        /*05e0*/                   UISETP.GE.AND UP4, UPT, UR30, UR5, !UP4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 525
        /*05f0*/                   UIADD3 UR6, UP5, UP6, -UR38, UR45, UR5 ;
        /*0600*/                   UISETP.GT.AND.EX UP2, UPT, UR33, URZ, UP4, UP2 ;
        /*0610*/                   UIADD3.X UR9, UPT, UPT, ~UR40, UR50, UR37, UP5, UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0620*/                   UIADD3 UR22, UP5, UPT, UR49, UR15, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0630*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*0640*/                   UISETP.GE.U32.AND UP4, UPT, UR49, UR38, UPT ;
        /*0650*/                   UISETP.GT.AND.EX UP2, UPT, UR11, -0x1, UP2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0660*/                   UIADD3.X UR41, UPT, UPT, UR48, UR35, URZ, UP5, !UPT ;
        /*0670*/                   UIADD3 UR18, UP0, UPT, UR42, UR15, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0680*/                   ULEA.HI UR12, UP1, UR12, UR32, URZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*0690*/                   UISETP.GE.AND.EX UP4, UPT, UR48, UR40, UPT, UP4 ;
        /*06a0*/                   UISETP.GE.U32.AND UP5, UPT, UR22, UR5, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*06b0*/                   UIADD3.X UR20, UPT, UPT, UR51, UR35, URZ, UP0, !UPT ;
        /*06c0*/                   UISETP.GT.U32.AND UP0, UPT, UR54, UR22, UPT ;
        /*06d0*/                   UISETP.GE.AND.EX UP5, UPT, UR41, UR37, UP4, UP5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*06e0*/                   UIADD3.X UR17, UPT, UPT, URZ, UR33, URZ, UP1, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 476
        /*06f0*/                   VOTEU.ANY UP1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0700*/                   ULOP3.LUT UR10, UR10, 0xfffffff8, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 476
        /*0710*/                   UPLOP3.LUT UP1, UPT, UP1, UP2, UPT, 0x80, 0x8 ;
        /*0720*/                   UISETP.GT.AND.EX UP0, UPT, UR55, UR41, UP5, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0730*/                   UIADD3 UR21, UP6, UPT, UR47, UR15, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*0740*/                   UISETP.GE.U32.AND UP2, UPT, UR47, UR38, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0750*/                   UIADD3 UR10, UP5, UPT, -UR10, UR42, URZ ;
        /*0760*/                   UP2UR UR52, UPR, URZ, 0x1 ;
        /*0770*/                   ULOP3.LUT UR12, UR12, 0xfffffff8, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0780*/                   UIADD3.X UR24, UPT, UPT, UR46, UR35, URZ, UP6, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*0790*/                   UISETP.GE.AND.EX UP2, UPT, UR46, UR40, UPT, UP2 ;
        /*07a0*/                   UISETP.GE.U32.AND UP0, UPT, UR21, UR5, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*07b0*/                   UIADD3.X UR11, UPT, UPT, ~UR13, UR51, URZ, UP5, !UPT ;
        /*07c0*/                   ULOP3.LUT UR17, UR17, 0x7fffffff, URZ, 0xc0, !UPT ;
        /*07d0*/                   UIADD3 UR12, UP3, UPT, UR32, -UR12, URZ ;
        /*07e0*/                   UISETP.GT.U32.AND UP5, UPT, UR54, UR21, UPT ;
        /*07f0*/                   UISETP.GE.AND.EX UP0, UPT, UR24, UR37, UP2, UP0 ;
        /*0800*/                   UP2UR UR44, UPR, URZ, 0x4 ;
        /*0810*/                   UIADD3.X UR17, UPT, UPT, UR33, ~UR17, URZ, UP3, !UPT ;
        /*0820*/                   UISETP.GT.AND.EX UP2, UPT, UR55, UR24, UP0, UP5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*0830*/                   UISETP.GE.U32.AND UP0, UPT, UR42, UR38, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0840*/                   UIADD3 UR13, UP3, UPT, UR32, UR15, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 503
        /*0850*/                   UIADD3 UR42, UPT, UPT, UR5, -UR38, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0860*/                   UIADD3.X UR15, UPT, UPT, UR33, UR35, URZ, UP3, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*0870*/                   UISETP.GE.AND.EX UP0, UPT, UR51, UR40, UPT, UP0 ;
        /*0880*/                   UISETP.GE.U32.AND UP3, UPT, UR18, UR5, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 490
        /*0890*/                   UIADD3 UR42, UPT, UPT, UR45, UR42, URZ ;
        /*08a0*/                   UISETP.GE.AND.EX UP3, UPT, UR20, UR37, UP0, UP3 ;
        /*08b0*/                   UISETP.GT.U32.AND UP5, UPT, UR54, UR42, UPT ;
        /*08c0*/                   UP2UR UR53, UPR, URZ, 0x4 ;
        /*08d0*/                   UISETP.GT.AND.EX UP2, UPT, UR55, UR20, UP3, UP5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*08e0*/                   UISETP.GE.U32.AND UP3, UPT, UR32, UR38, UPT ;
        /*08f0*/                   UISETP.GE.U32.AND UP5, UPT, UR13, UR5, UPT ;
        /*0900*/                   UISETP.GE.AND.EX UP3, UPT, UR33, UR40, UPT, UP3 ;
        /*0910*/                   UISETP.GT.U32.AND UP6, UPT, UR54, UR13, UPT ;
        /*0920*/                   UISETP.GE.AND.EX UP5, UPT, UR15, UR37, UP3, UP5 ;
        /*0930*/                   UP2UR UR39, UPR, URZ, 0x10 ;
        /*0940*/                   UISETP.GT.AND.EX UP4, UPT, UR55, UR15, UP5, UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 473
        /*0950*/                   UISETP.GE.AND UP5, UPT, UR43, UR29, UPT ;
        /*0960*/                   UISETP.LT.U32.AND UP6, UPT, UR49, UR38, UPT ;
        /*0970*/                   UISETP.GT.AND UP5, UPT, UR43, -0x1, !UP5 ;
        /*0980*/                   UP2UR UR51, UPR, URZ, 0x1 ;
        /*0990*/                   UISETP.LT.AND.EX UP0, UPT, UR48, UR40, UP5, UP6 ;
        /*09a0*/                   UISETP.LT.U32.AND UP6, UPT, UR47, UR38, UPT ;
        /*09b0*/                   UP2UR UR42, UPR, URZ, 0x4 ;
        /*09c0*/                   UISETP.LT.AND.EX UP2, UPT, UR46, UR40, UP5, UP6 ;
        /*09d0*/                   UISETP.LT.AND UP1, UPT, UR30, UR28, UP1 ;
        /*09e0*/                   UISETP.LT.U32.AND UP6, UPT, UR45, UR38, UPT ;
        /*09f0*/                   UP2UR UR35, UPR, URZ, 0x8 ;
        /*0a00*/                   UISETP.LT.AND.EX UP3, UPT, UR50, UR40, UP1, UP6 ;
        /*0a10*/                   UISETP.LT.U32.AND UP6, UPT, UR32, UR38, UPT ;
        /*0a20*/                   UP2UR UR29, UPR, URZ, 0x1 ;
        /*0a30*/                   UISETP.LT.AND.EX UP0, UPT, UR33, UR40, UP5, UP6 ;
        /*0a40*/                   UISETP.NE.AND UP6, UPT, UR29, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 459
        /*0a50*/                   USHF.R.S32.HI UR29, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0a60*/                   UIMAD UR31, UR31, UR7, URZ ;
        /*0a70*/                   UIMAD.WIDE.U32 UR32, UR25, UR7, URZ ;
        /*0a80*/                   UIMAD UR31, UR29, UR25, UR31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 487
        /*0a90*/                   IMAD.U32 R8, RZ, RZ, UR14 ;
        /*0aa0*/                   IMAD.U32 R9, RZ, RZ, UR16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0ab0*/                   UIADD3 UR14, UPT, UPT, UR33, UR31, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0ac0*/                   IMAD.U32 R3, RZ, RZ, UR32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 487
        /*0ad0*/                   IMAD.WIDE.U32 R8, R5, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0ae0*/                   IMAD.U32 R7, RZ, RZ, UR32 ;
        /*0af0*/                   LEA R2, P2, R3, R8, 0x1 ;
        /*0b00*/                   IMAD.U32 R0, RZ, RZ, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0b10*/                   LDCU UR31, c[0x0][0x3d8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0b20*/                   LEA.HI.X R3, R7, R9, R0, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 487
        /*0b30*/                   LDC.64 R6, c[0x0][0x380] ;
        /*0b40*/                   UPLOP3.LUT UP6, UPT, UP6, UP1, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0b50*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*0b60*/                   PLOP3.LUT P3, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*0b70*/                   UPLOP3.LUT UP6, UPT, UP2, UP1, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0b80*/                   USHF.R.S32.HI UR25, URZ, 0x1f, UR31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0b90*/                   UIMAD UR14, UR41, UR31, URZ ;
        /*0ba0*/                   UIMAD.WIDE.U32 UR40, UR22, UR31, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0bb0*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0bc0*/                   UIMAD UR14, UR25, UR22, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0bd0*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*0be0*/                   UPLOP3.LUT UP6, UPT, UP0, UP1, UPT, 0x80, 0x8 ;
        /*0bf0*/                   PRMT R0, RZ, 0x7610, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0c00*/                   UIMAD UR24, UR24, UR31, URZ ;
        /*0c10*/                   UISETP.NE.AND UP2, UPT, UR42, URZ, UPT ;
        /*0c20*/                   UIADD3 UR14, UPT, UPT, UR41, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 487
        /*0c30*/                   IMAD.WIDE.U32 R6, R5, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0c40*/                   UIMAD.WIDE.U32 UR42, UR21, UR31, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0c50*/                   UIMAD UR23, UR23, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0c60*/                   IMAD.U32 R11, RZ, RZ, UR40 ;
        /*0c70*/                   UIMAD UR16, UR25, UR21, UR24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0c80*/                   PLOP3.LUT P1, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0c90*/                   UIMAD.WIDE.U32 UR32, UR19, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0ca0*/                   PLOP3.LUT P1, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0cb0*/                   UIMAD UR23, UR29, UR19, UR23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0cc0*/               @P3 LDG.E.U16 R0, desc[UR26][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0cd0*/                   IMAD.U32 R5, RZ, RZ, UR40 ;
        /*0ce0*/                   UISETP.NE.AND UP6, UPT, UR52, URZ, UPT ;
        /*0cf0*/                   IMAD.U32 R4, RZ, RZ, UR14 ;
        /*0d00*/                   LEA R10, P3, R11, R6, 0x1 ;
        /*0d10*/                   UIADD3 UR16, UPT, UPT, UR43, UR16, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0d20*/                   UIADD3 UR14, UPT, UPT, UR33, UR23, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0d30*/                   IMAD.U32 R15, RZ, RZ, UR32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 543
        /*0d40*/                   UPLOP3.LUT UP5, UPT, UP5, UP3, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0d50*/                   IMAD.U32 R3, RZ, RZ, UR42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 493
        /*0d60*/                   UPLOP3.LUT UP6, UPT, UP1, UP6, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0d70*/                   LEA.HI.X R11, R5, R7.reuse, R4, 0x1, P3 ;
        /*0d80*/                   IMAD.U32 R5, RZ, RZ, UR42 ;
        /*0d90*/                   UISETP.NE.AND UP0, UPT, UR51, URZ, UPT ;
        /*0da0*/                   LEA R2, P3, R3, R6, 0x1 ;
        /*0db0*/                   IMAD.U32 R3, RZ, RZ, UR16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*0dc0*/                   PLOP3.LUT P2, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0dd0*/                   IMAD.U32 R4, RZ, RZ, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0de0*/                   UIMAD UR14, UR20, UR31, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*0df0*/                   PLOP3.LUT P2, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0e00*/                   UIMAD.WIDE.U32 UR20, UR18, UR31, URZ ;
        /*0e10*/                   LEA.HI.X R3, R5, R7, R3, 0x1, P3 ;
        /*0e20*/                   UISETP.NE.AND UP6, UPT, UR53, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0e30*/                   IMAD.U32 R5, RZ, RZ, UR32 ;
        /*0e40*/                   LEA R14, P3, R15, R8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0e50*/                   UIMAD UR14, UR25, UR18, UR14 ;
        /*0e60*/                   IMAD.U32 R18, RZ, RZ, UR20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 493
        /*0e70*/                   UPLOP3.LUT UP6, UPT, UP1, UP6, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0e80*/                   LEA.HI.X R15, R5, R9, R4.reuse, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0e90*/                   UIADD3 UR20, UPT, UPT, UR21, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0ea0*/                   PRMT R4, RZ, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 539
        /*0eb0*/                   LDCU.64 UR22, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*0ec0*/                   PLOP3.LUT P3, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*0ed0*/                   PLOP3.LUT P3, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*0ee0*/               @P0 LDG.E.U16 R4, desc[UR26][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 493
        /*0ef0*/                   UPLOP3.LUT UP6, UPT, UP1, UP2, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0f00*/                   IMAD.U32 R5, RZ, RZ, UR20 ;
        /*0f10*/                   LEA R12, P0, R18.reuse, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0f20*/                   UIMAD UR14, UR11, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*0f30*/                   LDCU UR19, c[0x0][0x3dc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0f40*/                   LEA.HI.X R13, R18, R7, R5, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*0f50*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*0f60*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*0f70*/                   IMAD.U32 R19, RZ, RZ, UR21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0f80*/                   UIMAD.WIDE.U32 UR20, UR10, UR7, URZ ;
        /*0f90*/                   UIMAD UR14, UR29, UR10, UR14 ;
        /*0fa0*/                   UIMAD UR18, UR17, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*0fb0*/                   PRMT R5, RZ, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0fc0*/                   UIADD3 UR14, UPT, UPT, UR21, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*0fd0*/                   IMAD.U32 R18, RZ, RZ, UR20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*0fe0*/                   UIMAD.WIDE.U32 UR16, UR12, UR7, URZ ;
        /*0ff0*/                   UIMAD UR7, UR29, UR12, UR18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*1000*/               @P0 LDG.E.U16 R5, desc[UR26][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*1010*/                   IMAD.U32 R15, RZ, RZ, UR14 ;
        /*1020*/                   LEA R14, P0, R18.reuse, R8.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 505
        /*1030*/                   UIADD3 UR7, UPT, UPT, UR17, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*1040*/                   IMAD.U32 R17, RZ, RZ, UR16 ;
        /*1050*/                   IMAD.U32 R19, RZ, RZ, UR21 ;
        /*1060*/                   LEA.HI.X R15, R18, R9.reuse, R15, 0x1, P0 ;
        /*1070*/                   IMAD.U32 R19, RZ, RZ, UR16 ;
        /*1080*/                   LEA R8, P0, R17, R8, 0x1 ;
        /*1090*/                   IMAD.U32 R18, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*10a0*/                   PRMT R12, RZ, 0x7610, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 493
        /*10b0*/                   UPLOP3.LUT UP6, UPT, UP1, UP4, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*10c0*/                   PRMT R13, RZ, 0x7610, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 459
        /*10d0*/                   LDCU.64 UR20, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 502
        /*10e0*/                   LEA.HI.X R9, R19, R9, R18, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*10f0*/                   PLOP3.LUT P0, PT, PT, PT, UP5, 0x80, 0x8 ;
        /*1100*/                   PLOP3.LUT P0, PT, PT, PT, UP5, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*1110*/                   UIMAD UR7, UR15, UR31, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*1120*/               @P2 LDG.E.U16 R13, desc[UR26][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*1130*/                   UIMAD.WIDE.U32 UR14, UR13, UR31, URZ ;
        /*1140*/                   UIMAD UR7, UR25, UR13, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*1150*/                   PLOP3.LUT P2, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 516
        /*1160*/                   LDCU.64 UR12, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*1170*/                   IMAD.U32 R19, RZ, RZ, UR14 ;
        /*1180*/                   UIADD3 UR7, UPT, UPT, UR15, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*1190*/               @P0 LDG.E.U16 R12, desc[UR26][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*11a0*/                   PRMT R17, RZ, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*11b0*/                   IMAD.U32 R21, RZ, RZ, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*11c0*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*11d0*/                   IMAD.U32 R18, RZ, RZ, UR7 ;
        /*11e0*/                   LEA R6, P0, R19, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*11f0*/                   PRMT R10, RZ, 0x7610, R10 ;
        /*1200*/               @P3 LDG.E.U16 R17, desc[UR26][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 492
        /*1210*/                   LEA.HI.X R7, R21, R7, R18, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 516
        /*1220*/                   LDCU UR7, c[0x0][0x3f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*1230*/                   PRMT R15, RZ, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 491
        /*1240*/               @P2 LDG.E.U16 R10, desc[UR26][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 501
        /*1250*/               @P1 LDG.E.U16 R15, desc[UR26][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 532
        /*1260*/                   UISETP.GE.U32.AND UP6, UPT, UR6, UR5, UPT ;
        /*1270*/                   UISETP.GE.AND.EX UP6, UPT, UR9, UR37, UPT, UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 516
        /*1280*/                   UIMAD UR5, UR30, UR7, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 532
        /*1290*/                   USEL UR14, URZ, 0x1, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 516
        /*12a0*/                   ULEA UR7, UP6, UR5, UR12, 0x1 ;
        /*12b0*/                   ULEA.HI.X.SX32 UR18, UR5, UR13, 0x1, UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 532
        /*12c0*/                   UISETP.GE.U32.AND UP6, UPT, UR6, UR4, UPT ;
        /*12d0*/                   UISETP.GE.AND.EX UP6, UPT, UR9, UR36, UPT, UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 516
        /*12e0*/                   IMAD.U32 R2, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 513
        /*12f0*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*1300*/                   USEL UR7, URZ, 0x1fffe, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 532
        /*1310*/                   USEL UR15, URZ, 0x4, UP6 ;
        /*1320*/                   UISETP.GE.U32.AND UP6, UPT, UR6, UR28, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 459
        /*1330*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 540
        /*1340*/                   UIMAD.WIDE.U32 UR12, UR8, UR20, URZ ;
        /*1350*/                   UISETP.NE.AND UP4, UPT, UR39, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 532
        /*1360*/                   UISETP.GE.AND.EX UP6, UPT, UR9, UR34, UPT, UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 489
        /*1370*/                   UIADD3 UR7, UPT, UPT, UR7, UR14, URZ ;
        /*1380*/                   UISETP.NE.AND UP2, UPT, UR44, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 540
        /*1390*/                   UIMAD UR17, UR8, UR4, UR13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 459
        /*13a0*/                   USHF.R.S32.HI UR16, URZ, 0x1f, UR21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 541
        /*13b0*/                   UIMAD.WIDE.U32 UR4, UR10, UR21, URZ ;
        /*13c0*/                   UIMAD UR11, UR11, UR21, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 513
        /*13d0*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 527
        /*13e0*/                   LDCU.64 UR20, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 532
        /*13f0*/                   USEL UR8, URZ, 0x7fff8, UP6 ;
        /*1400*/                   ULOP3.LUT UR7, UR7, 0x3, URZ, 0xc0, !UPT ;
        /*1410*/                   UISETP.NE.AND UP3, UPT, UR35, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 539
        /*1420*/                   ULEA UR13, UP6, UR12, UR22, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 532
        /*1430*/                   UIADD3 UR7, UPT, UPT, UR7, UR8, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 539
        /*1440*/                   ULEA.HI.X UR17, UR12, UR23, UR17, 0x3, UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 530
        /*1450*/                   ULOP3.LUT UR7, UR7, 0xf, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 458
        /*1460*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 528
        /*1470*/                   UIMAD UR9, UR9, UR19, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 541
        /*1480*/                   UIMAD UR16, UR16, UR10, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 528
        /*1490*/                   UIMAD.WIDE.U32 UR10, UR6, UR19, URZ ;
        /*14a0*/                   UIMAD UR9, UR12, UR6, UR9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 476
        /*14b0*/                   UISETP.GE.AND UP4, UPT, UR30, UR28, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 541
        /*14c0*/                   UIADD3 UR8, UPT, UPT, UR5, UR16, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 454
        /*14d0*/                   LOP3.LUT R7, R16, 0x7f, RZ, 0xc0, !PT ;
	// Store pooled rows across the full launch, including rows that cannot write a compressed cache slot.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 515
        /*14e0*/                   PLOP3.LUT P2, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 516
        /*14f0*/                   IMAD.U32 R3, RZ, RZ, UR18 ;
        /*1500*/                   IMAD.WIDE.U32 R2, R7, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 538
        /*1510*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 513
        /*1520*/                   SEL R0, R13, R0, P1 ;
        /*1530*/                   SEL R5, R5, R12, P0 ;
        /*1540*/                   PLOP3.LUT P0, PT, PT, PT, UP2, 0x80, 0x8 ;
        /*1550*/                   IMAD.U32 R5, R5, 0x10000, RZ ;
        /*1560*/                   FADD R5, RZ, R5 ;
        /*1570*/                   SEL R4, R17, R4, P0 ;
        /*1580*/                   PLOP3.LUT P0, PT, PT, PT, UP3, 0x80, 0x8 ;
        /*1590*/                   FHADD.BF16 R5, R0, R5 ;
	// Return the first member's three rotary coordinates from the current chunk or history ring.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 521
        /*15a0*/                   LOP3.LUT R13, R16, 0x3, RZ, 0xc0, !PT ;
        /*15b0*/                   IMAD.U32 R0, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 513
        /*15c0*/                   FHADD.BF16 R5, R4, R5 ;
        /*15d0*/                   SEL R10, R10, R15, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 535
        /*15e0*/                   ISETP.NE.U32.AND P0, PT, R13, 0x3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 527
        /*15f0*/                   ULEA UR6, UP2, UR10, UR20, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 528
        /*1600*/                   UIADD3 UR7, UPT, UPT, UR11, UR9, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 513
        /*1610*/                   FHADD.BF16 R5, R10, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 539
        /*1620*/                   ULEA UR5, UP3, UR4, UR13, 0x3 ;
        /*1630*/                   ISETP.EQ.U32.AND P0, PT, R0, 0xf, P0 ;
        /*1640*/                   PLOP3.LUT P1, PT, PT, PT, UP5, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 527
        /*1650*/                   ULEA.HI.X UR10, UR10, UR21, UR7, 0x3, UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 517
        /*1660*/                   FMUL R5, R5, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 539
        /*1670*/                   ULEA.HI.X UR4, UR4, UR17, UR8, 0x3, UP3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 530
        /*1680*/                   PLOP3.LUT P0, PT, P0, PT, UP1, 0x80, 0x8 ;
        /*1690*/                   ISETP.NE.U32.AND P1, PT, R13, 0x3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 527
        /*16a0*/                   IMAD.U32 R8, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 515
        /*16b0*/                   F2FP.BF16.F32.PACK_AB R0, RZ, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 539
        /*16c0*/                   IMAD.U32 R10, RZ, RZ, UR5 ;
        /*16d0*/                   IMAD.U32 R11, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 527
        /*16e0*/                   IMAD.U32 R9, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 526
        /*16f0*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 515
        /*1700*/                   PRMT R12, R0, 0x7610, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 539
        /*1710*/                   IMAD.WIDE.U32 R10, R13.reuse, 0x8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 558
        /*1720*/                   LDCU UR4, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 527
        /*1730*/                   IMAD.WIDE.U32 R8, R13, 0x8, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 515
        /*1740*/              @!P2 STG.E.U16 desc[UR26][R2.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 557
        /*1750*/                   LDCU.64 UR6, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 526
        /*1760*/               @P0 LDG.E.64 R4, desc[UR26][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 538
        /*1770*/               @P1 LDG.E.64 R6, desc[UR26][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 556
        /*1780*/                   LOP3.LUT P0, RZ, R16, 0x7c, RZ, 0xc0, !PT ;
        /*1790*/                   IMAD.U32 R0, RZ, RZ, UR30 ;
        /*17a0*/                   ISETP.NE.U32.AND P0, PT, R13, 0x3, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 558
        /*17b0*/                   UIMAD UR4, UR30, UR4, URZ ;
        /*17c0*/                   ISETP.LT.AND P0, PT, R0, UR28, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 557
        /*17d0*/                   ULEA UR5, UP1, UR4, UR6, 0x3 ;
        /*17e0*/                   ULEA.HI.X.SX32 UR4, UR4, UR7, 0x3, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 549
        /*17f0*/                   PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 557
        /*1800*/                   IMAD.U32 R2, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 549
        /*1810*/                   PLOP3.LUT P2, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 557
        /*1820*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
        /*1830*/                   IMAD.WIDE.U32 R2, R13, 0x8, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 549
        /*1840*/                   SEL R4, R4, R6, P1 ;
        /*1850*/                   SEL R5, R5, R7, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 556
        /*1860*/              @!P0 EXIT ;
        /*1870*/                   STG.E.64 desc[UR26][R2.64], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 417
        /*1880*/                   EXIT ;
.L_x_0:
        /*1890*/                   BRA `(.L_x_0);
        /*18a0*/                   NOP;
        /*18b0*/                   NOP;
        /*18c0*/                   NOP;
        /*18d0*/                   NOP;
        /*18e0*/                   NOP;
        /*18f0*/                   NOP;
        /*1900*/                   NOP;
        /*1910*/                   NOP;
        /*1920*/                   NOP;
        /*1930*/                   NOP;
        /*1940*/                   NOP;
        /*1950*/                   NOP;
        /*1960*/                   NOP;
        /*1970*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
