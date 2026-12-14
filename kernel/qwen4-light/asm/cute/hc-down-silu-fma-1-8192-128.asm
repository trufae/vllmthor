// Rebuilt CuTe DSL capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py
// PTX ptx/cute/hc-down-silu-fma-1-8192-128.ptx
// PTX SHA-256 eb81f794b7d4e354405a73368959e6ceb21b20df407eb9ac2425660ab9aae19d
// Resources are 72 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// One 128-thread CTA per output column. LDG.E.128 fetches vector operands. M=1 has eight weight loads ahead of ACQBULK. FHFMA.BF16 forms per-token dot products. SHFL plus shared-memory/CTA barrier joins partials, then thread zero rounds the dot product, applies MUFU.EX2/RCP for low-rank columns and stores BF16. Injection columns bypass SiLU.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text.kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0 --------------------------
	.section	.text.kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,"ax",@progbits
	.align	128
        .global         kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0
        .type           kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,@function
        .size           kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,(.L_x_4 - kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0)
        .other          kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,@"STO_CUDA_ENTRY STV_DEFAULT"
kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0:
.text.kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o18192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0:
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   S2UR UR10, SR_CTAID.X ;
        /*0030*/                   LDCU.64 UR4, c[0x0][0x390] ;
        /*0040*/                   HFMA2 R5, -RZ, RZ, 0, 0 ;
        /*0050*/                   LDCU.64 UR8, c[0x0][0x358] ;
        /*0060*/                   LDC.64 R8, c[0x0][0x3a0] ;
        /*0070*/                   LDC.64 R6, c[0x0][0x380] ;
        /*0080*/                   SHF.L.U32 R4, R0, 0x3, RZ ;
        /*0090*/                   IMAD.WIDE.U32 R2, R8, UR10, R4 ;
        /*00a0*/                   IMAD R3, R9, UR10, R3 ;
        /*00b0*/                   LEA R68, P0, R2, UR4, 0x1 ;
        /*00c0*/                   LEA.HI.X R69, R2, UR5, R3, 0x1, P0 ;
        /*00d0*/                   IMAD.WIDE.U32 R2, R4, 0x2, R6 ;
	// Load a 16-byte vector of eight BF16 operand elements. M=1 fetches the complete static weight row contribution ahead of the PDL wait.
        /*00e0*/                   LDG.E.128 R4, desc[UR8][R68.64] ;
        /*00f0*/                   LDG.E.128 R8, desc[UR8][R68.64+0x800] ;
        /*0100*/                   LDG.E.128 R12, desc[UR8][R68.64+0x1000] ;
        /*0110*/                   LDG.E.128 R16, desc[UR8][R68.64+0x1800] ;
        /*0120*/                   LDG.E.128 R20, desc[UR8][R68.64+0x2000] ;
        /*0130*/                   LDG.E.128 R24, desc[UR8][R68.64+0x2800] ;
        /*0140*/                   LDG.E.128 R28, desc[UR8][R68.64+0x3000] ;
        /*0150*/                   LDG.E.128 R32, desc[UR8][R68.64+0x3800] ;
	// Wait for the upstream kernel before reading its activations.
        /*0160*/                   ACQBULK ;
        /*0170*/                   LDG.E.128 R36, desc[UR8][R2.64] ;
        /*0180*/                   LDG.E.128 R40, desc[UR8][R2.64+0x800] ;
        /*0190*/                   LDG.E.128 R44, desc[UR8][R2.64+0x1000] ;
        /*01a0*/                   LDG.E.128 R48, desc[UR8][R2.64+0x1800] ;
        /*01b0*/                   LDG.E.128 R52, desc[UR8][R2.64+0x2000] ;
        /*01c0*/                   LDG.E.128 R56, desc[UR8][R2.64+0x2800] ;
        /*01d0*/                   LDG.E.128 R60, desc[UR8][R2.64+0x3000] ;
        /*01e0*/                   LDG.E.128 R64, desc[UR8][R2.64+0x3800] ;
        /*01f0*/                   S2UR UR5, SR_CgaCtaId ;
        /*0200*/                   ELECT P0, URZ, PT ;
        /*0210*/                   BSSY.RECONVERGENT B0, `(.L_x_0) ;
        /*0220*/                   UMOV UR4, 0x400 ;
        /*0230*/                   ULEA UR4, UR5, UR4, 0x18 ;
	// Start scalar BF16-input products with FP32 accumulation. The K=8192 variant emits one 64-step chain per token and thread.
        /*0240*/                   FHFMA.BF16 R69, R4, R36, RZ ;
        /*0250*/                   FHFMA.BF16 R4, R4.H1, R36.H1, R69 ;
        /*0260*/                   FHFMA.BF16 R4, R5, R37, R4 ;
        /*0270*/                   FHFMA.BF16 R5, R5.H1, R37.H1, R4 ;
        /*0280*/                   FHFMA.BF16 R5, R6, R38, R5 ;
        /*0290*/                   FHFMA.BF16 R6, R6.H1, R38.H1, R5 ;
        /*02a0*/                   FHFMA.BF16 R6, R7, R39, R6 ;
        /*02b0*/                   FHFMA.BF16 R7, R7.H1, R39.H1, R6 ;
        /*02c0*/                   FHFMA.BF16 R7, R8, R40, R7 ;
        /*02d0*/                   FHFMA.BF16 R8, R8.H1, R40.H1, R7 ;
        /*02e0*/                   FHFMA.BF16 R8, R9, R41, R8 ;
        /*02f0*/                   FHFMA.BF16 R9, R9.H1, R41.H1, R8 ;
        /*0300*/                   FHFMA.BF16 R9, R10, R42, R9 ;
        /*0310*/                   FHFMA.BF16 R10, R10.H1, R42.H1, R9 ;
        /*0320*/                   FHFMA.BF16 R10, R11, R43, R10 ;
        /*0330*/                   FHFMA.BF16 R11, R11.H1, R43.H1, R10 ;
        /*0340*/                   FHFMA.BF16 R11, R12, R44, R11 ;
        /*0350*/                   FHFMA.BF16 R12, R12.H1, R44.H1, R11 ;
        /*0360*/                   FHFMA.BF16 R12, R13, R45, R12 ;
        /*0370*/                   FHFMA.BF16 R13, R13.H1, R45.H1, R12 ;
        /*0380*/                   FHFMA.BF16 R13, R14, R46, R13 ;
        /*0390*/                   FHFMA.BF16 R14, R14.H1, R46.H1, R13 ;
        /*03a0*/                   FHFMA.BF16 R14, R15, R47, R14 ;
        /*03b0*/                   FHFMA.BF16 R15, R15.H1, R47.H1, R14 ;
        /*03c0*/                   FHFMA.BF16 R15, R16, R48, R15 ;
        /*03d0*/                   FHFMA.BF16 R16, R16.H1, R48.H1, R15 ;
        /*03e0*/                   FHFMA.BF16 R16, R17, R49, R16 ;
        /*03f0*/                   FHFMA.BF16 R17, R17.H1, R49.H1, R16 ;
        /*0400*/                   FHFMA.BF16 R17, R18, R50, R17 ;
        /*0410*/                   FHFMA.BF16 R18, R18.H1, R50.H1, R17 ;
        /*0420*/                   FHFMA.BF16 R18, R19, R51, R18 ;
        /*0430*/                   FHFMA.BF16 R19, R19.H1, R51.H1, R18 ;
        /*0440*/                   FHFMA.BF16 R19, R20, R52, R19 ;
        /*0450*/                   FHFMA.BF16 R20, R20.H1, R52.H1, R19 ;
        /*0460*/                   FHFMA.BF16 R20, R21, R53, R20 ;
        /*0470*/                   FHFMA.BF16 R21, R21.H1, R53.H1, R20 ;
        /*0480*/                   FHFMA.BF16 R21, R22, R54, R21 ;
        /*0490*/                   FHFMA.BF16 R22, R22.H1, R54.H1, R21 ;
        /*04a0*/                   FHFMA.BF16 R22, R23, R55, R22 ;
        /*04b0*/                   FHFMA.BF16 R23, R23.H1, R55.H1, R22 ;
        /*04c0*/                   FHFMA.BF16 R23, R24, R56, R23 ;
        /*04d0*/                   FHFMA.BF16 R24, R24.H1, R56.H1, R23 ;
        /*04e0*/                   FHFMA.BF16 R24, R25, R57, R24 ;
        /*04f0*/                   FHFMA.BF16 R25, R25.H1, R57.H1, R24 ;
        /*0500*/                   FHFMA.BF16 R25, R26, R58, R25 ;
        /*0510*/                   FHFMA.BF16 R26, R26.H1, R58.H1, R25 ;
        /*0520*/                   FHFMA.BF16 R26, R27, R59, R26 ;
        /*0530*/                   FHFMA.BF16 R27, R27.H1, R59.H1, R26 ;
        /*0540*/                   FHFMA.BF16 R27, R28, R60, R27 ;
        /*0550*/                   FHFMA.BF16 R28, R28.H1, R60.H1, R27 ;
        /*0560*/                   FHFMA.BF16 R28, R29, R61, R28 ;
        /*0570*/                   FHFMA.BF16 R29, R29.H1, R61.H1, R28 ;
        /*0580*/                   FHFMA.BF16 R29, R30, R62, R29 ;
        /*0590*/                   FHFMA.BF16 R30, R30.H1, R62.H1, R29 ;
        /*05a0*/                   FHFMA.BF16 R30, R31, R63, R30 ;
        /*05b0*/                   FHFMA.BF16 R31, R31.H1, R63.H1, R30 ;
        /*05c0*/                   FHFMA.BF16 R31, R32, R64, R31 ;
        /*05d0*/                   FHFMA.BF16 R32, R32.H1, R64.H1, R31 ;
        /*05e0*/                   FHFMA.BF16 R32, R33, R65, R32 ;
        /*05f0*/                   FHFMA.BF16 R33, R33.H1, R65.H1, R32 ;
        /*0600*/                   FHFMA.BF16 R33, R34, R66, R33 ;
        /*0610*/                   FHFMA.BF16 R34, R34.H1, R66.H1, R33 ;
        /*0620*/                   FHFMA.BF16 R34, R35, R67, R34 ;
        /*0630*/                   FHFMA.BF16 R34, R35.H1, R67.H1, R34 ;
	// Combine lane-local partial sums through a warp shuffle tree.
        /*0640*/                   SHFL.BFLY PT, R3, R34, 0x10, 0x1f ;
        /*0650*/                   FADD R3, R34, R3 ;
        /*0660*/                   SHFL.BFLY PT, R2, R3, 0x8, 0x1f ;
        /*0670*/                   FADD R4, R3, R2 ;
        /*0680*/                   SHFL.BFLY PT, R5, R4, 0x4, 0x1f ;
        /*0690*/                   FADD R5, R4, R5 ;
        /*06a0*/                   SHFL.BFLY PT, R2, R5, 0x2, 0x1f ;
        /*06b0*/                   FADD R6, R5, R2 ;
        /*06c0*/                   SHF.R.U32.HI R2, RZ, 0x5, R0 ;
        /*06d0*/                   SHFL.BFLY PT, R7, R6, 0x1, 0x1f ;
        /*06e0*/               @P0 LEA R2, R2, UR4, 0x2 ;
        /*06f0*/                   FADD R7, R6, R7 ;
        /*0700*/               @P0 STS [R2], R7 ;
	// Synchronize the CTA so thread zero can read the four warp partials and run the output epilogue.
        /*0710*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0720*/                   ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;
        /*0730*/               @P0 BRA `(.L_x_1) ;
        /*0740*/                   LDS.128 R4, [UR4] ;
        /*0750*/                   UISETP.GT.U32.AND UP0, UPT, UR10, 0xff, UPT ;
        /*0760*/                   FADD R4, RZ, R4 ;
        /*0770*/                   FADD R5, R5, R4 ;
        /*0780*/                   FADD R6, R6, R5 ;
        /*0790*/                   FADD R6, R7, R6 ;
        /*07a0*/                   F2F.BF16.F32 R5, R6 ;
        /*07b0*/                   BRA.U UP0, `(.L_x_2) ;
        /*07c0*/                   SHF.L.U32 R5, R5, 0x10, RZ ;
        /*07d0*/                   HFMA2 R3, -RZ, RZ, 3.7421875, 0 ;
        /*07e0*/                   MOV R0, 0x3bbb989d ;
        /*07f0*/                   LDCU.64 UR6, c[0x0][0x3a8] ;
        /*0800*/                   FMUL R5, R5, 0.25 ;
        /*0810*/                   FFMA.SAT R0, R5, -R0, 0.5 ;
        /*0820*/                   FFMA.RM R0, R0, R3, 12582913 ;
        /*0830*/                   FADD R2, R0.reuse, -12583039 ;
        /*0840*/                   SHF.L.U32 R0, R0, 0x17, RZ ;
        /*0850*/                   FFMA R2, R5, -1.4426950216293334961, -R2 ;
        /*0860*/                   ULEA UR5, UP0, UR10, UR6, 0x1 ;
        /*0870*/                   FFMA R2, R5, -1.925963033500011079e-08, R2 ;
        /*0880*/                   ULEA.HI.X UR6, UR10, UR7, URZ, 0x1, UP0 ;
	// Evaluate the exponential for SiLU on rank columns. Injection-logit columns bypass this path.
        /*0890*/                   MUFU.EX2 R3, R2 ;
        /*08a0*/                   FFMA R0, R0, R3, 1 ;
        /*08b0*/                   MOV R3, 0x4b800000 ;
        /*08c0*/                   FSETP.GEU.AND P1, PT, |R0|.reuse, 1.175494350822287508e-38, PT ;
        /*08d0*/                   FSETP.GT.AND P0, PT, |R0|, 8.50705917302346158658e+37, PT ;
        /*08e0*/                   FSEL R3, R3, 1, !P1 ;
        /*08f0*/                   FSEL R3, R3, 0.25, !P0 ;
        /*0900*/                   FMUL R0, R0, R3 ;
        /*0910*/                   MUFU.RCP R0, R0 ;
        /*0920*/                   FMUL R2, R3, R0 ;
        /*0930*/                   MOV R3, UR6 ;
        /*0940*/                   FMUL R2, R5, R2 ;
        /*0950*/                   F2FP.BF16.F32.PACK_AB R4, RZ, R2 ;
        /*0960*/                   MOV R2, UR5 ;
	// Store the final BF16 output.
        /*0970*/                   STG.E.U16 desc[UR8][R2.64], R4 ;
        /*0980*/                   BRA `(.L_x_1) ;
.L_x_2:
        /*0990*/                   LDCU.64 UR6, c[0x0][0x3a8] ;
        /*09a0*/                   ULEA UR6, UP0, UR10, UR6, 0x1 ;
        /*09b0*/                   ULEA.HI.X UR7, UR10, UR7, URZ, 0x1, UP0 ;
        /*09c0*/                   MOV R2, UR6 ;
        /*09d0*/                   MOV R3, UR7 ;
        /*09e0*/                   STG.E.U16 desc[UR8][R2.64], R5 ;
.L_x_1:
        /*09f0*/                   NOP ;
        /*0a00*/                   BSYNC.RECONVERGENT B0 ;
.L_x_0:
        /*0a10*/                   PREEXIT ;
        /*0a20*/                   EXIT ;
.L_x_3:
        /*0a30*/                   BRA `(.L_x_3);
        /*0a40*/                   NOP;
        /*0a50*/                   NOP;
        /*0a60*/                   NOP;
        /*0a70*/                   NOP;
        /*0a80*/                   NOP;
        /*0a90*/                   NOP;
        /*0aa0*/                   NOP;
        /*0ab0*/                   NOP;
        /*0ac0*/                   NOP;
        /*0ad0*/                   NOP;
        /*0ae0*/                   NOP;
        /*0af0*/                   NOP;
.L_x_4:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
