// Rebuilt CuTe DSL capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py
// PTX ptx/cute/hc-down-silu-fma-2-8192-128.ptx
// PTX SHA-256 a61c19569b3c0a7d7670cc332ccf4518ec6a3464686b63d7d0b4d36d3ce2cbd7
// Resources are 110 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// One 128-thread CTA per output column. LDG.E.128 fetches vector operands. FHFMA.BF16 forms per-token dot products. SHFL plus shared-memory/CTA barrier joins partials, then thread zero rounds the dot product, applies MUFU.EX2/RCP for low-rank columns and stores BF16. Injection columns bypass SiLU.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text.kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0 --------------------------
	.section	.text.kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,"ax",@progbits
	.align	128
        .global         kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0
        .type           kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,@function
        .size           kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,(.L_x_6 - kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0)
        .other          kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0,@"STO_CUDA_ENTRY STV_DEFAULT"
kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0:
.text.kernel_cutlass_kernel_vllmmodelsqwen4_expnvidiaopscute_dsl_hc_down_silu_fmaHcDownSiluFma_object_at__tensorptrbf16gmemalign16o28192i64div81_tensorptrbf16gmemalign16o8192i64div81_tensorptrb_0:
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R104, SR_TID.X ;
        /*0020*/                   S2UR UR12, SR_CTAID.X ;
        /*0030*/                   LDCU.64 UR4, c[0x0][0x390] ;
        /*0040*/                   HFMA2 R3, -RZ, RZ, 0, 0 ;
	// Wait for the upstream kernel before reading its activations.
        /*0050*/                   ACQBULK ;
        /*0060*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0070*/                   LDC.64 R8, c[0x0][0x3a0] ;
        /*0080*/                   LDC.64 R6, c[0x0][0x380] ;
        /*0090*/                   LDC.64 R10, c[0x0][0x388] ;
        /*00a0*/                   SHF.L.U32 R2, R104, 0x3, RZ ;
        /*00b0*/                   IMAD.WIDE.U32 R4, R8, UR12, R2 ;
        /*00c0*/                   IMAD.WIDE.U32 R2, R2, 0x2, R6 ;
        /*00d0*/                   LEA R100, P0, R4, UR4, 0x1 ;
        /*00e0*/                   IMAD R5, R9, UR12, R5 ;
	// Load a vector of eight BF16 operand elements after the upstream dependency wait.
        /*00f0*/                   LDG.E.128 R84, desc[UR10][R2.64] ;
        /*0100*/                   LEA R102, P1, R10, R2, 0x1 ;
        /*0110*/                   LDG.E.128 R80, desc[UR10][R2.64+0x800] ;
        /*0120*/                   LEA.HI.X R101, R4, UR5, R5, 0x1, P0 ;
        /*0130*/                   LEA.HI.X R103, R10, R3, R11, 0x1, P1 ;
        /*0140*/                   LDG.E.128 R68, desc[UR10][R2.64+0x1000] ;
        /*0150*/                   LDG.E.128 R4, desc[UR10][R100.64] ;
        /*0160*/                   LDG.E.128 R8, desc[UR10][R102.64] ;
        /*0170*/                   LDG.E.128 R72, desc[UR10][R100.64+0x800] ;
        /*0180*/                   LDG.E.128 R76, desc[UR10][R102.64+0x800] ;
        /*0190*/                   LDG.E.128 R60, desc[UR10][R100.64+0x1000] ;
        /*01a0*/                   LDG.E.128 R64, desc[UR10][R102.64+0x1000] ;
        /*01b0*/                   LDG.E.128 R56, desc[UR10][R2.64+0x1800] ;
        /*01c0*/                   LDG.E.128 R48, desc[UR10][R100.64+0x1800] ;
        /*01d0*/                   LDG.E.128 R52, desc[UR10][R102.64+0x1800] ;
        /*01e0*/                   LDG.E.128 R44, desc[UR10][R2.64+0x2000] ;
        /*01f0*/                   LDG.E.128 R36, desc[UR10][R100.64+0x2000] ;
        /*0200*/                   LDG.E.128 R40, desc[UR10][R102.64+0x2000] ;
        /*0210*/                   LDG.E.128 R32, desc[UR10][R2.64+0x2800] ;
        /*0220*/                   LDG.E.128 R24, desc[UR10][R100.64+0x2800] ;
        /*0230*/                   LDG.E.128 R28, desc[UR10][R102.64+0x2800] ;
        /*0240*/                   LDG.E.128 R20, desc[UR10][R2.64+0x3000] ;
        /*0250*/                   LDG.E.128 R12, desc[UR10][R100.64+0x3000] ;
        /*0260*/                   LDG.E.128 R16, desc[UR10][R102.64+0x3000] ;
        /*0270*/                   LDG.E.128 R88, desc[UR10][R2.64+0x3800] ;
        /*0280*/                   LDG.E.128 R92, desc[UR10][R100.64+0x3800] ;
        /*0290*/                   LDG.E.128 R96, desc[UR10][R102.64+0x3800] ;
	// Start scalar BF16-input products with FP32 accumulation. The K=8192 variant emits one 64-step chain per token and thread.
        /*02a0*/                   FHFMA.BF16 R105, R4.reuse, R84, RZ ;
        /*02b0*/                   FHFMA.BF16 R107, R4, R8, RZ ;
        /*02c0*/                   FHFMA.BF16 R84, R4.reuse.H1, R84.H1, R105 ;
        /*02d0*/                   FHFMA.BF16 R4, R4.H1, R8.H1, R107 ;
        /*02e0*/                   FHFMA.BF16 R84, R5.reuse, R85, R84 ;
        /*02f0*/                   FHFMA.BF16 R4, R5, R9, R4 ;
        /*0300*/                   FHFMA.BF16 R85, R5.reuse.H1, R85.H1, R84 ;
        /*0310*/                   FHFMA.BF16 R5, R5.H1, R9.H1, R4 ;
        /*0320*/                   FHFMA.BF16 R85, R6.reuse, R86, R85 ;
        /*0330*/                   FHFMA.BF16 R5, R6, R10, R5 ;
        /*0340*/                   FHFMA.BF16 R86, R6.reuse.H1, R86.H1, R85 ;
        /*0350*/                   FHFMA.BF16 R6, R6.H1, R10.H1, R5 ;
        /*0360*/                   FHFMA.BF16 R86, R7.reuse, R87, R86 ;
        /*0370*/                   FHFMA.BF16 R6, R7, R11, R6 ;
        /*0380*/                   FHFMA.BF16 R87, R7.reuse.H1, R87.H1, R86 ;
        /*0390*/                   FHFMA.BF16 R7, R7.H1, R11.H1, R6 ;
        /*03a0*/                   FHFMA.BF16 R87, R72.reuse, R80, R87 ;
        /*03b0*/                   FHFMA.BF16 R7, R72, R76, R7 ;
        /*03c0*/                   FHFMA.BF16 R80, R72.reuse.H1, R80.H1, R87 ;
        /*03d0*/                   FHFMA.BF16 R72, R72.H1, R76.H1, R7 ;
        /*03e0*/                   FHFMA.BF16 R80, R73.reuse, R81, R80 ;
        /*03f0*/                   FHFMA.BF16 R72, R73, R77, R72 ;
        /*0400*/                   FHFMA.BF16 R81, R73.reuse.H1, R81.H1, R80 ;
        /*0410*/                   FHFMA.BF16 R73, R73.H1, R77.H1, R72 ;
        /*0420*/                   FHFMA.BF16 R81, R74.reuse, R82, R81 ;
        /*0430*/                   FHFMA.BF16 R73, R74, R78, R73 ;
        /*0440*/                   FHFMA.BF16 R82, R74.reuse.H1, R82.H1, R81 ;
        /*0450*/                   FHFMA.BF16 R74, R74.H1, R78.H1, R73 ;
        /*0460*/                   FHFMA.BF16 R82, R75.reuse, R83, R82 ;
        /*0470*/                   FHFMA.BF16 R74, R75, R79, R74 ;
        /*0480*/                   FHFMA.BF16 R83, R75.reuse.H1, R83.H1, R82 ;
        /*0490*/                   FHFMA.BF16 R75, R75.H1, R79.H1, R74 ;
        /*04a0*/                   FHFMA.BF16 R83, R60.reuse, R68, R83 ;
        /*04b0*/                   FHFMA.BF16 R75, R60, R64, R75 ;
        /*04c0*/                   FHFMA.BF16 R68, R60.reuse.H1, R68.H1, R83 ;
        /*04d0*/                   FHFMA.BF16 R60, R60.H1, R64.H1, R75 ;
        /*04e0*/                   FHFMA.BF16 R68, R61.reuse, R69, R68 ;
        /*04f0*/                   FHFMA.BF16 R60, R61, R65, R60 ;
        /*0500*/                   FHFMA.BF16 R69, R61.reuse.H1, R69.H1, R68 ;
        /*0510*/                   FHFMA.BF16 R61, R61.H1, R65.H1, R60 ;
        /*0520*/                   FHFMA.BF16 R69, R62.reuse, R70, R69 ;
        /*0530*/                   FHFMA.BF16 R61, R62, R66, R61 ;
        /*0540*/                   FHFMA.BF16 R70, R62.reuse.H1, R70.H1, R69 ;
        /*0550*/                   FHFMA.BF16 R62, R62.H1, R66.H1, R61 ;
        /*0560*/                   FHFMA.BF16 R70, R63.reuse, R71, R70 ;
        /*0570*/                   FHFMA.BF16 R62, R63, R67, R62 ;
        /*0580*/                   FHFMA.BF16 R71, R63.reuse.H1, R71.H1, R70 ;
        /*0590*/                   FHFMA.BF16 R63, R63.H1, R67.H1, R62 ;
        /*05a0*/                   FHFMA.BF16 R71, R48.reuse, R56, R71 ;
        /*05b0*/                   FHFMA.BF16 R63, R48, R52, R63 ;
        /*05c0*/                   FHFMA.BF16 R56, R48.reuse.H1, R56.H1, R71 ;
        /*05d0*/                   FHFMA.BF16 R48, R48.H1, R52.H1, R63 ;
        /*05e0*/                   FHFMA.BF16 R56, R49.reuse, R57, R56 ;
        /*05f0*/                   FHFMA.BF16 R48, R49, R53, R48 ;
        /*0600*/                   FHFMA.BF16 R57, R49.reuse.H1, R57.H1, R56 ;
        /*0610*/                   FHFMA.BF16 R49, R49.H1, R53.H1, R48 ;
        /*0620*/                   FHFMA.BF16 R57, R50.reuse, R58, R57 ;
        /*0630*/                   FHFMA.BF16 R49, R50, R54, R49 ;
        /*0640*/                   FHFMA.BF16 R58, R50.reuse.H1, R58.H1, R57 ;
        /*0650*/                   FHFMA.BF16 R50, R50.H1, R54.H1, R49 ;
        /*0660*/                   FHFMA.BF16 R58, R51.reuse, R59, R58 ;
        /*0670*/                   FHFMA.BF16 R50, R51, R55, R50 ;
        /*0680*/                   FHFMA.BF16 R59, R51.reuse.H1, R59.H1, R58 ;
        /*0690*/                   FHFMA.BF16 R51, R51.H1, R55.H1, R50 ;
        /*06a0*/                   FHFMA.BF16 R59, R36.reuse, R44, R59 ;
        /*06b0*/                   FHFMA.BF16 R51, R36, R40, R51 ;
        /*06c0*/                   FHFMA.BF16 R44, R36.reuse.H1, R44.H1, R59 ;
        /*06d0*/                   FHFMA.BF16 R36, R36.H1, R40.H1, R51 ;
        /*06e0*/                   FHFMA.BF16 R44, R37.reuse, R45, R44 ;
        /*06f0*/                   FHFMA.BF16 R36, R37, R41, R36 ;
        /*0700*/                   FHFMA.BF16 R45, R37.reuse.H1, R45.H1, R44 ;
        /*0710*/                   FHFMA.BF16 R37, R37.H1, R41.H1, R36 ;
        /*0720*/                   FHFMA.BF16 R45, R38.reuse, R46, R45 ;
        /*0730*/                   FHFMA.BF16 R37, R38, R42, R37 ;
        /*0740*/                   FHFMA.BF16 R46, R38.reuse.H1, R46.H1, R45 ;
        /*0750*/                   FHFMA.BF16 R38, R38.H1, R42.H1, R37 ;
        /*0760*/                   FHFMA.BF16 R46, R39.reuse, R47, R46 ;
        /*0770*/                   FHFMA.BF16 R38, R39, R43, R38 ;
        /*0780*/                   FHFMA.BF16 R47, R39.reuse.H1, R47.H1, R46 ;
        /*0790*/                   FHFMA.BF16 R39, R39.H1, R43.H1, R38 ;
        /*07a0*/                   FHFMA.BF16 R47, R24.reuse, R32, R47 ;
        /*07b0*/                   FHFMA.BF16 R39, R24, R28, R39 ;
        /*07c0*/                   FHFMA.BF16 R32, R24.reuse.H1, R32.H1, R47 ;
        /*07d0*/                   FHFMA.BF16 R24, R24.H1, R28.H1, R39 ;
        /*07e0*/                   FHFMA.BF16 R32, R25.reuse, R33, R32 ;
        /*07f0*/                   FHFMA.BF16 R24, R25, R29, R24 ;
        /*0800*/                   FHFMA.BF16 R33, R25.reuse.H1, R33.H1, R32 ;
        /*0810*/                   FHFMA.BF16 R25, R25.H1, R29.H1, R24 ;
        /*0820*/                   FHFMA.BF16 R33, R26.reuse, R34, R33 ;
        /*0830*/                   FHFMA.BF16 R25, R26, R30, R25 ;
        /*0840*/                   FHFMA.BF16 R34, R26.reuse.H1, R34.H1, R33 ;
        /*0850*/                   FHFMA.BF16 R26, R26.H1, R30.H1, R25 ;
        /*0860*/                   FHFMA.BF16 R34, R27.reuse, R35, R34 ;
        /*0870*/                   FHFMA.BF16 R26, R27, R31, R26 ;
        /*0880*/                   FHFMA.BF16 R35, R27.reuse.H1, R35.H1, R34 ;
        /*0890*/                   FHFMA.BF16 R27, R27.H1, R31.H1, R26 ;
        /*08a0*/                   FHFMA.BF16 R35, R12.reuse, R20, R35 ;
        /*08b0*/                   FHFMA.BF16 R27, R12, R16, R27 ;
        /*08c0*/                   FHFMA.BF16 R20, R12.reuse.H1, R20.H1, R35 ;
        /*08d0*/                   FHFMA.BF16 R12, R12.H1, R16.H1, R27 ;
        /*08e0*/                   FHFMA.BF16 R20, R13.reuse, R21, R20 ;
        /*08f0*/                   FHFMA.BF16 R12, R13, R17, R12 ;
        /*0900*/                   FHFMA.BF16 R21, R13.reuse.H1, R21.H1, R20 ;
        /*0910*/                   FHFMA.BF16 R13, R13.H1, R17.H1, R12 ;
        /*0920*/                   FHFMA.BF16 R21, R14.reuse, R22, R21 ;
        /*0930*/                   FHFMA.BF16 R13, R14, R18, R13 ;
        /*0940*/                   FHFMA.BF16 R22, R14.reuse.H1, R22.H1, R21 ;
        /*0950*/                   FHFMA.BF16 R14, R14.H1, R18.H1, R13 ;
        /*0960*/                   FHFMA.BF16 R22, R15.reuse, R23, R22 ;
        /*0970*/                   FHFMA.BF16 R14, R15, R19, R14 ;
        /*0980*/                   FHFMA.BF16 R23, R15.reuse.H1, R23.H1, R22 ;
        /*0990*/                   FHFMA.BF16 R15, R15.H1, R19.H1, R14 ;
        /*09a0*/                   FHFMA.BF16 R23, R92.reuse, R88, R23 ;
        /*09b0*/                   FHFMA.BF16 R15, R92, R96, R15 ;
        /*09c0*/                   FHFMA.BF16 R88, R92.reuse.H1, R88.H1, R23 ;
        /*09d0*/                   FHFMA.BF16 R92, R92.H1, R96.H1, R15 ;
        /*09e0*/                   FHFMA.BF16 R88, R93.reuse, R89, R88 ;
        /*09f0*/                   FHFMA.BF16 R92, R93, R97, R92 ;
        /*0a00*/                   FHFMA.BF16 R89, R93.reuse.H1, R89.H1, R88 ;
        /*0a10*/                   FHFMA.BF16 R93, R93.H1, R97.H1, R92 ;
        /*0a20*/                   FHFMA.BF16 R89, R94.reuse, R90, R89 ;
        /*0a30*/                   FHFMA.BF16 R93, R94, R98, R93 ;
        /*0a40*/                   FHFMA.BF16 R90, R94.reuse.H1, R90.H1, R89 ;
        /*0a50*/                   FHFMA.BF16 R94, R94.H1, R98.H1, R93 ;
        /*0a60*/                   FHFMA.BF16 R90, R95.reuse, R91, R90 ;
        /*0a70*/                   FHFMA.BF16 R94, R95, R99, R94 ;
        /*0a80*/                   FHFMA.BF16 R90, R95.reuse.H1, R91.H1, R90 ;
        /*0a90*/                   FHFMA.BF16 R94, R95.H1, R99.H1, R94 ;
	// Combine lane-local partial sums through a warp shuffle tree.
        /*0aa0*/                   SHFL.BFLY PT, R3, R90, 0x10, 0x1f ;
        /*0ab0*/                   SHFL.BFLY PT, R5, R94, 0x10, 0x1f ;
        /*0ac0*/                   FADD R3, R90, R3 ;
        /*0ad0*/                   FADD R4, R94, R5 ;
        /*0ae0*/                   SHFL.BFLY PT, R0, R3, 0x8, 0x1f ;
        /*0af0*/                   SHFL.BFLY PT, R5, R4, 0x8, 0x1f ;
        /*0b00*/                   FADD R0, R3, R0 ;
        /*0b10*/                   FADD R6, R4, R5 ;
        /*0b20*/                   SHFL.BFLY PT, R5, R0, 0x4, 0x1f ;
        /*0b30*/                   SHFL.BFLY PT, R7, R6, 0x4, 0x1f ;
        /*0b40*/                   FADD R5, R0, R5 ;
        /*0b50*/                   FADD R7, R6, R7 ;
        /*0b60*/                   SHFL.BFLY PT, R2, R5, 0x2, 0x1f ;
        /*0b70*/                   SHFL.BFLY PT, R8, R7, 0x2, 0x1f ;
        /*0b80*/                   S2UR UR5, SR_CgaCtaId ;
        /*0b90*/                   ELECT P0, URZ, PT ;
        /*0ba0*/                   FADD R2, R5, R2 ;
        /*0bb0*/                   FADD R8, R7, R8 ;
        /*0bc0*/                   SHFL.BFLY PT, R3, R2, 0x1, 0x1f ;
        /*0bd0*/                   SHFL.BFLY PT, R9, R8, 0x1, 0x1f ;
        /*0be0*/                   UMOV UR4, 0x400 ;
        /*0bf0*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0c00*/                   SHF.R.U32.HI R0, RZ, 0x5, R104 ;
        /*0c10*/               @P0 LEA R0, R0, UR4, 0x2 ;
        /*0c20*/                   FADD R3, R2, R3 ;
        /*0c30*/                   FADD R9, R8, R9 ;
        /*0c40*/               @P0 STS [R0], R3 ;
        /*0c50*/               @P0 STS [R0+0x10], R9 ;
	// Synchronize the CTA so thread zero can read the four warp partials and run the output epilogue.
        /*0c60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0c70*/                   ISETP.NE.U32.AND P0, PT, R104, RZ, PT ;
        /*0c80*/                   BSSY.RECONVERGENT B0, `(.L_x_0) ;
        /*0c90*/               @P0 BRA `(.L_x_1) ;
        /*0ca0*/                   LDS.128 R4, [UR4] ;
        /*0cb0*/                   UISETP.GT.U32.AND UP0, UPT, UR12, 0xff, UPT ;
        /*0cc0*/                   FADD R4, RZ, R4 ;
        /*0cd0*/                   FADD R5, R5, R4 ;
        /*0ce0*/                   FADD R6, R6, R5 ;
        /*0cf0*/                   FADD R6, R7, R6 ;
        /*0d00*/                   F2F.BF16.F32 R5, R6 ;
        /*0d10*/                   BRA.U UP0, `(.L_x_2) ;
        /*0d20*/                   SHF.L.U32 R5, R5, 0x10, RZ ;
        /*0d30*/                   HFMA2 R3, -RZ, RZ, 3.7421875, 0 ;
        /*0d40*/                   MOV R0, 0x3bbb989d ;
        /*0d50*/                   LDCU.64 UR8, c[0x0][0x3a8] ;
        /*0d60*/                   FMUL R5, R5, 0.25 ;
        /*0d70*/                   FFMA.SAT R0, R5, -R0, 0.5 ;
        /*0d80*/                   FFMA.RM R0, R0, R3, 12582913 ;
        /*0d90*/                   FADD R2, R0.reuse, -12583039 ;
        /*0da0*/                   SHF.L.U32 R0, R0, 0x17, RZ ;
        /*0db0*/                   FFMA R2, R5, -1.4426950216293334961, -R2 ;
        /*0dc0*/                   ULEA UR5, UP1, UR12, UR8, 0x1 ;
        /*0dd0*/                   FFMA R2, R5, -1.925963033500011079e-08, R2 ;
        /*0de0*/                   ULEA.HI.X UR6, UR12, UR9, URZ, 0x1, UP1 ;
	// Evaluate the exponential for SiLU on rank columns. Injection-logit columns bypass this path.
        /*0df0*/                   MUFU.EX2 R3, R2 ;
        /*0e00*/                   FFMA R0, R0, R3, 1 ;
        /*0e10*/                   MOV R3, 0x4b800000 ;
        /*0e20*/                   FSETP.GEU.AND P1, PT, |R0|.reuse, 1.175494350822287508e-38, PT ;
        /*0e30*/                   FSETP.GT.AND P0, PT, |R0|, 8.50705917302346158658e+37, PT ;
        /*0e40*/                   FSEL R3, R3, 1, !P1 ;
        /*0e50*/                   FSEL R3, R3, 0.25, !P0 ;
        /*0e60*/                   FMUL R0, R0, R3 ;
        /*0e70*/                   MUFU.RCP R0, R0 ;
        /*0e80*/                   FMUL R2, R3, R0 ;
        /*0e90*/                   MOV R3, UR6 ;
        /*0ea0*/                   FMUL R2, R5, R2 ;
        /*0eb0*/                   F2FP.BF16.F32.PACK_AB R4, RZ, R2 ;
        /*0ec0*/                   MOV R2, UR5 ;
	// Store the final BF16 output.
        /*0ed0*/                   STG.E.U16 desc[UR10][R2.64], R4 ;
        /*0ee0*/                   BRA `(.L_x_3) ;
.L_x_2:
        /*0ef0*/                   LDCU.64 UR8, c[0x0][0x3a8] ;
        /*0f00*/                   ULEA UR5, UP1, UR12, UR8, 0x1 ;
        /*0f10*/                   ULEA.HI.X UR6, UR12, UR9, URZ, 0x1, UP1 ;
        /*0f20*/                   MOV R2, UR5 ;
        /*0f30*/                   MOV R3, UR6 ;
        /*0f40*/                   STG.E.U16 desc[UR10][R2.64], R5 ;
.L_x_3:
        /*0f50*/                   LDS.128 R4, [UR4+0x10] ;
        /*0f60*/                   FADD R4, RZ, R4 ;
        /*0f70*/                   FADD R5, R5, R4 ;
        /*0f80*/                   FADD R6, R6, R5 ;
        /*0f90*/                   FADD R6, R7, R6 ;
        /*0fa0*/                   F2F.BF16.F32 R5, R6 ;
        /*0fb0*/                   BRA.U UP0, `(.L_x_4) ;
        /*0fc0*/                   HFMA2 R0, -RZ, RZ, 0.96630859375, -0.0022525787353515625 ;
        /*0fd0*/                   SHF.L.U32 R5, R5, 0x10, RZ ;
        /*0fe0*/                   LDCU.64 UR6, c[0x0][0x3b8] ;
        /*0ff0*/                   MOV R3, 0x437c0000 ;
        /*1000*/                   FMUL R5, R5, 0.25 ;
        /*1010*/                   FFMA.SAT R0, R5, -R0, 0.5 ;
        /*1020*/                   FFMA.RM R0, R0, R3, 12582913 ;
        /*1030*/                   FADD R2, R0.reuse, -12583039 ;
        /*1040*/                   SHF.L.U32 R0, R0, 0x17, RZ ;
        /*1050*/                   UIADD3 UR6, UP0, UPT, UR12, UR6, URZ ;
        /*1060*/                   FFMA R2, R5.reuse, -1.4426950216293334961, -R2 ;
        /*1070*/                   UIADD3.X UR7, UPT, UPT, URZ, UR7, URZ, UP0, !UPT ;
        /*1080*/                   FFMA R2, R5, -1.925963033500011079e-08, R2 ;
        /*1090*/                   ULEA UR5, UP0, UR6, UR8, 0x1 ;
        /*10a0*/                   MUFU.EX2 R3, R2 ;
        /*10b0*/                   ULEA.HI.X UR6, UR6, UR9, UR7, 0x1, UP0 ;
        /*10c0*/                   FFMA R0, R0, R3, 1 ;
        /*10d0*/                   HFMA2 R3, -RZ, RZ, 15, 0 ;
        /*10e0*/                   FSETP.GEU.AND P1, PT, |R0|.reuse, 1.175494350822287508e-38, PT ;
        /*10f0*/                   FSETP.GT.AND P0, PT, |R0|, 8.50705917302346158658e+37, PT ;
        /*1100*/                   FSEL R3, R3, 1, !P1 ;
        /*1110*/                   FSEL R3, R3, 0.25, !P0 ;
        /*1120*/                   FMUL R0, R0, R3 ;
        /*1130*/                   MUFU.RCP R0, R0 ;
        /*1140*/                   FMUL R2, R3, R0 ;
        /*1150*/                   MOV R3, UR6 ;
        /*1160*/                   FMUL R2, R5, R2 ;
        /*1170*/                   F2FP.BF16.F32.PACK_AB R4, RZ, R2 ;
        /*1180*/                   MOV R2, UR5 ;
        /*1190*/                   STG.E.U16 desc[UR10][R2.64], R4 ;
        /*11a0*/                   BRA `(.L_x_1) ;
.L_x_4:
        /*11b0*/                   LDCU.64 UR6, c[0x0][0x3b8] ;
        /*11c0*/                   UIADD3 UR6, UP0, UPT, UR12, UR6, URZ ;
        /*11d0*/                   UIADD3.X UR7, UPT, UPT, URZ, UR7, URZ, UP0, !UPT ;
        /*11e0*/                   ULEA UR8, UP0, UR6, UR8, 0x1 ;
        /*11f0*/                   ULEA.HI.X UR7, UR6, UR9, UR7, 0x1, UP0 ;
        /*1200*/                   MOV R2, UR8 ;
        /*1210*/                   MOV R3, UR7 ;
        /*1220*/                   STG.E.U16 desc[UR10][R2.64], R5 ;
.L_x_1:
        /*1230*/                   NOP ;
        /*1240*/                   BSYNC.RECONVERGENT B0 ;
.L_x_0:
        /*1250*/                   PREEXIT ;
        /*1260*/                   EXIT ;
.L_x_5:
        /*1270*/                   BRA `(.L_x_5);
        /*1280*/                   NOP;
        /*1290*/                   NOP;
        /*12a0*/                   NOP;
        /*12b0*/                   NOP;
        /*12c0*/                   NOP;
        /*12d0*/                   NOP;
        /*12e0*/                   NOP;
        /*12f0*/                   NOP;
.L_x_6:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
