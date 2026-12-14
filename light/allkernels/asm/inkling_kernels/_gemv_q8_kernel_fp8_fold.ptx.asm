// NVIDIA Thor native SASS (sm_110a)
// Source: py/inkling_kernels/gemv_q8.py  |  Entry: _gemv_q8_kernel
//
// Project a BF16 input through per-row quantized weights. Accumulate BF16 tensor-core products in
// FP32, then multiply by the weight row scale, optionally add bias and convert to the output dtype.
//
// Layout finding. S + cols and B + cols read adjacent elements. The public wrapper checks the inner
// weight stride but accepts strided scales and bias. Unit-stride copies restored the reference
// values on Thor.
//
// Possible improvement. Add constexpr scale and bias strides with a unit-stride fast path. Compare
// staging and tile widths separately for the seven-position base head and single-position folded
// head. Preserve FP32 accumulation, the placement of the scale and the final BF16 rounding.
// This folded-head specialization has one active row in the 16-row MMA tile and includes the bias
// path.
//
// 1 x 256 input, 32768 weight rows. Grid (512, 1).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): X=*bfloat16, W=*float8_e4m3fn, S=*float32,
// B=*bfloat16, Y=*bfloat16, M=1, N=32768, K=256, SX=256, SW=256, SY=32768, HAS_BIAS=True, BN=64,
// BK=256, MP=16
// Source SHA-256: 48c60000415fc7642d99b066ee4e0454b54004c9430d5924498c8229e94bb772
// Cubin SHA-256:  fee54480f27132f9e26dc6053a04f8fa42c50eddc3499b7b781f9a5b971d1438

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._gemv_q8_kernel     --------------------------
	.section	.text._gemv_q8_kernel,"ax",@progbits
	.align	128
        .global         _gemv_q8_kernel
        .type           _gemv_q8_kernel,@function
        .size           _gemv_q8_kernel,(.L_x_3 - _gemv_q8_kernel)
        .other          _gemv_q8_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_gemv_q8_kernel:
.text._gemv_q8_kernel:
	//## File "py/inkling_kernels/gemv_q8.py", line 64
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0010*/                   S2R R36, SR_TID.X ;
	//## File "py/inkling_kernels/gemv_q8.py", line 81
        /*0020*/                   S2UR UR5, SR_CTAID.X ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0030*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0040*/                   S2R R64, SR_CTAID.Y ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0050*/                   LDCU.128 UR12, c[0x0][0x380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0060*/                   LDC.64 R10, c[0x0][0x3a8] ;
        /*0070*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0080*/                   UMOV UR4, 0x400 ;
        /*0090*/                   S2UR UR6, SR_CgaCtaId ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*00a0*/                   USHF.L.U32 UR5, UR5, 0x6, URZ ;
        /*00b0*/                   SHF.R.U32.HI R0, RZ, 0x4, R36.reuse ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*00c0*/                   IMAD.SHL.U32 R37, R36, 0x8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*00d0*/                   SHF.R.U32.HI R29, RZ, 0x5, R36 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*00e0*/                   SGXT.U32 R0, R0, 0x3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*00f0*/                   IMAD.SHL.U32 R64, R64, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0100*/                   LOP3.LUT R58, R36, 0xf, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0110*/                   LOP3.LUT R23, R0, UR5, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0120*/                   ULEA UR6, UR6, UR4, 0x18 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0130*/                   SGXT.U32 R29, R29, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0140*/                   IMAD.SHL.U32 R53, R58, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0150*/                   LOP3.LUT R25, R23.reuse, 0x10, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0160*/                   IMAD.WIDE R4, R23.reuse, UR9, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0170*/                   LOP3.LUT R6, R23, 0x8, RZ, 0xfc, !PT ;
        /*0180*/                   LOP3.LUT R27, R23, 0x20, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0190*/                   IMAD.WIDE R8, R25, UR9, RZ ;
        /*01a0*/                   IADD3 R0, P0, PT, R4, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*01b0*/                   LOP3.LUT R14, R23.reuse, 0x28, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*01c0*/                   IMAD.WIDE R6, R6, UR9, RZ ;
        /*01d0*/                   IADD3 R3, P2, PT, R8, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*01e0*/                   LOP3.LUT R8, R23, 0x18, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*01f0*/                   IMAD.WIDE R12, R27, UR9, RZ ;
        /*0200*/                   IADD3 R2, P1, PT, R6, UR14, RZ ;
        /*0210*/                   IADD3.X R6, PT, PT, R9, UR15, RZ, P2, !PT ;
        /*0220*/                   IMAD.WIDE R8, R8, UR9, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0230*/                   LOP3.LUT R18, R23, 0x38, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0240*/                   IADD3.X R4, PT, PT, R5, UR15, RZ, P0, !PT ;
        /*0250*/                   IMAD.WIDE R14, R14, UR9, RZ ;
        /*0260*/                   IADD3.X R5, PT, PT, R7, UR15, RZ, P1, !PT ;
        /*0270*/                   IADD3 R7, P0, PT, R8, UR14, RZ ;
        /*0280*/                   IMAD.WIDE R18, R18, UR9, RZ ;
        /*0290*/                   IADD3 R44, P1, PT, R12, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*02a0*/                   LOP3.LUT R21, R23, 0x30, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*02b0*/                   IADD3.X R8, PT, PT, R9, UR15, RZ, P0, !PT ;
        /*02c0*/                   IADD3 R46, P0, PT, R14, UR14, RZ ;
        /*02d0*/                   IMAD.WIDE R16, R21, UR9, RZ ;
        /*02e0*/                   IADD3.X R9, PT, PT, R13, UR15, RZ, P1, !PT ;
        /*02f0*/                   IADD3 R50, P1, PT, R18, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0300*/                   LOP3.LUT R12, R29, R64, RZ, 0xfc, !PT ;
        /*0310*/                   LOP3.LUT R13, R29, 0x4, R64.reuse, 0xfe, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0320*/                   IADD3.X R45, PT, PT, R15, UR15, RZ, P0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0330*/                   IMAD R12, R12, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0340*/                   IADD3.X R49, PT, PT, R19, UR15, RZ, P1, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0350*/                   IMAD R13, R13, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0360*/                   LOP3.LUT R15, R29, 0xc, R64.reuse, 0xfe, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0370*/                   ISETP.GE.AND P1, PT, R53, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0380*/                   LOP3.LUT R14, R29, 0x8, R64, 0xfe, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0390*/                   IMAD R15, R15, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*03a0*/                   IADD3 R48, P2, PT, R16, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*03b0*/                   ISETP.GE.AND P0, PT, R23, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*03c0*/                   IMAD R14, R14, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*03d0*/                   SEL R23, RZ, 0x10, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*03e0*/                   LEA R72, P1, R12, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*03f0*/                   IADD3.X R47, PT, PT, R17, UR15, RZ, P2, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0400*/                   LEA R70, P2, R13, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0410*/                   ISETP.GT.AND P5, PT, R11, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0420*/                   LEA R66, P4, R15, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0430*/                   SEL R16, R23, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0440*/                   LEA.HI.X.SX32 R73, R12, UR13, 0x1, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0450*/                   ISETP.GE.AND P1, PT, R25, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0460*/                   LEA R68, P3, R14, UR12, 0x1 ;
        /*0470*/                   LEA.HI.X.SX32 R71, R13, UR13, 0x1, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0480*/                   IMAD.SHL.U32 R13, R36, 0x10, RZ ;
        /*0490*/                   SEL R16, R16, RZ, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*04a0*/                   LEA.HI.X.SX32 R67, R15, UR13, 0x1, P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*04b0*/                   SEL R15, R23, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*04c0*/                   IADD3 R12, P6, PT, R53.reuse, R0, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*04d0*/                   LEA.HI.X.SX32 R69, R14, UR13, 0x1, P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*04e0*/                   IADD3 R14, P3, PT, R53, R2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*04f0*/                   ISETP.NE.U32.AND P4, PT, R16, RZ, PT ;
        /*0500*/                   LOP3.LUT R31, R13, 0x7f0, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0510*/                   IMAD.X R13, RZ, RZ, R4, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0520*/                   SEL R17, R15, RZ, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0530*/                   IMAD.X R15, RZ, RZ, R5, P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0540*/                   ISETP.GE.AND P2, PT, R27, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0550*/                   IADD3 R16, P6, PT, R53, R3, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0560*/                   LOP3.LUT R63, R31, 0x70, R36, 0x78, !PT ;
        /*0570*/                   ISETP.NE.U32.AND P3, PT, R17, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0580*/                   IMAD.X R17, RZ, RZ, R6, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0590*/                   SEL R19, R23, RZ, !P2 ;
        /*05a0*/                   IADD3 R63, PT, PT, R63, UR6, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*05b0*/                   IADD3 R18, P6, PT, R53, R7, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*05c0*/                   SEL R20, R19, RZ, P5 ;
        /*05d0*/              @!PT LDS RZ, [RZ] ;
        /*05e0*/              @!PT LDS RZ, [RZ] ;
        /*05f0*/              @!PT LDS RZ, [RZ] ;
        // Stage quantized weight data for the K tile with predicated global-to-shared copies.
        /*0600*/                   LDGSTS.E.BYPASS.128 [R63], desc[UR10][R12.64], P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0610*/                   LOP3.LUT R37, R37, 0xf8, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0620*/                   IMAD.X R19, RZ, RZ, R8, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0630*/                   LOP3.LUT R62, R31, 0x60, R36, 0x78, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0640*/                   LDGSTS.E.BYPASS.128 [R63+0x800], desc[UR10][R14.64], P4 ;
        /*0650*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0660*/                   IMAD.WIDE.U32 R32, R37, 0x2, R68 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0670*/                   IADD3 R20, P6, PT, R53, R44, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0680*/                   LDGSTS.E.BYPASS.128 [R63+0x1000], desc[UR10][R16.64], P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0690*/                   IADD3 R62, PT, PT, R62, UR6, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*06a0*/                   IMAD.WIDE.U32 R34, R37, 0x2, R66 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*06b0*/                   IADD3 R30, PT, PT, R53, 0x100, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*06c0*/                   LDGSTS.E.BYPASS.128 [R63+0x1800], desc[UR10][R18.64], P3 ;
        /*06d0*/                   ISETP.GE.AND P3, PT, R21, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*06e0*/                   IMAD.X R21, RZ, RZ, R9, P6 ;
        /*06f0*/                   IADD3 R22, P6, PT, R53, R46, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0700*/                   SEL R25, R23, RZ, !P3 ;
        /*0710*/                   LDGSTS.E.BYPASS.128 [R63+0x2000], desc[UR10][R20.64], P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0720*/                   IMAD.X R23, RZ, RZ, R45, P6 ;
        /*0730*/                   IADD3 R24, P6, PT, R53, R48, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0740*/                   SEL R27, R25, RZ, P5 ;
        /*0750*/                   LDGSTS.E.BYPASS.128 [R63+0x2800], desc[UR10][R22.64], P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0760*/                   IADD3 R26, P4, PT, R53, R50, RZ ;
        /*0770*/                   IMAD.X R25, RZ, RZ, R47, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0780*/                   ISETP.NE.U32.AND P6, PT, R27, RZ, PT ;
        /*0790*/                   P2R R41, PR, RZ, 0x20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*07a0*/                   IMAD.X R27, RZ, RZ, R49, P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*07b0*/                   ISETP.GE.AND P4, PT, R37, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*07c0*/                   LOP3.LUT R60, R36, 0x7, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*07d0*/                   SEL R28, RZ, 0x10, P4 ;
        /*07e0*/                   LOP3.LUT P4, RZ, R29, R64, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*07f0*/                   LDGSTS.E.BYPASS.128 [R63+0x3000], desc[UR10][R24.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0800*/                   SEL R28, R28, RZ, !P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0810*/                   LDGSTS.E.BYPASS.128 [R63+0x3800], desc[UR10][R26.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0820*/                   ISETP.NE.U32.AND P6, PT, R28, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0830*/                   IMAD.WIDE.U32 R28, R37, 0x2, R72 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0840*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0850*/                   LDGSTS.E.BYPASS.128 [R62+0x8000], desc[UR10][R28.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0860*/                   ISETP.GE.AND P6, PT, R30, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0870*/                   LOP3.LUT R30, R37.reuse, 0x100, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0880*/                   SEL R38, RZ, 0x10, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0890*/                   ISETP.GE.AND P6, PT, R30, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*08a0*/                   IMAD.WIDE.U32 R30, R37, 0x2, R70 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*08b0*/                   SEL R39, R38, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*08c0*/                   SEL R40, RZ, 0x10, P6 ;
        /*08d0*/                   LDGSTS.E.BYPASS.128 [R62+0x8800], desc[UR10][R30.64], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*08e0*/                   ISETP.GT.AND P6, PT, R11, 0x100, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*08f0*/                   SEL R40, R40, RZ, !P4 ;
        /*0900*/                   LDGSTS.E.BYPASS.128 [R62+0x9000], desc[UR10][R32.64], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0910*/                   SEL R39, R39, RZ, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0920*/                   SEL R40, R40, RZ, P6 ;
        /*0930*/                   LDGSTS.E.BYPASS.128 [R62+0x9800], desc[UR10][R34.64], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0940*/                   ISETP.NE.U32.AND P5, PT, R39, RZ, PT ;
        /*0950*/                   SEL R39, R38, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0960*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0970*/                   SEL R39, R39, RZ, P6 ;
        /*0980*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0990*/              @!PT LDS RZ, [RZ] ;
        /*09a0*/              @!PT LDS RZ, [RZ] ;
        /*09b0*/              @!PT LDS RZ, [RZ] ;
        /*09c0*/                   LDGSTS.E.BYPASS.128 [R63+0x4000], desc[UR10][R12.64+0x100], P5 ;
        /*09d0*/                   LDGSTS.E.BYPASS.128 [R63+0x4800], desc[UR10][R14.64+0x100], P5 ;
        /*09e0*/                   ISETP.NE.U32.AND P5, PT, R39, RZ, PT ;
        /*09f0*/                   SEL R39, R38.reuse, RZ, !P2 ;
        /*0a00*/                   SEL R38, R38, RZ, !P3 ;
        /*0a10*/                   SEL R39, R39, RZ, P6 ;
        /*0a20*/                   SEL R38, R38, RZ, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0a30*/                   ISETP.NE.U32.AND P6, PT, R40, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0a40*/                   LOP3.LUT R12, R36, 0x60, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0a50*/                   LDGSTS.E.BYPASS.128 [R63+0x5000], desc[UR10][R16.64+0x100], P5 ;
        /*0a60*/                   LDGSTS.E.BYPASS.128 [R63+0x5800], desc[UR10][R18.64+0x100], P5 ;
        /*0a70*/                   ISETP.NE.U32.AND P5, PT, R39, RZ, PT ;
        /*0a80*/                   LDGSTS.E.BYPASS.128 [R63+0x6000], desc[UR10][R20.64+0x100], P5 ;
        /*0a90*/                   LDGSTS.E.BYPASS.128 [R63+0x6800], desc[UR10][R22.64+0x100], P5 ;
        /*0aa0*/                   ISETP.NE.U32.AND P5, PT, R38, RZ, PT ;
        /*0ab0*/                   LDGSTS.E.BYPASS.128 [R63+0x7000], desc[UR10][R24.64+0x100], P5 ;
        /*0ac0*/                   LDGSTS.E.BYPASS.128 [R63+0x7800], desc[UR10][R26.64+0x100], P5 ;
        /*0ad0*/                   ISETP.NE.AND P5, PT, R41, RZ, PT ;
        /*0ae0*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0af0*/                   LDGSTS.E.BYPASS.128 [R62+0xa000], desc[UR10][R28.64+0x200], P6 ;
        /*0b00*/                   LDGSTS.E.BYPASS.128 [R62+0xa800], desc[UR10][R30.64+0x200], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0b10*/              @!P5 IMAD.SHL.U32 R51, R36, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0b20*/                   LDGSTS.E.BYPASS.128 [R62+0xb000], desc[UR10][R32.64+0x200], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*0b30*/              @!P5 IMAD.SHL.U32 R52, R60, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0b40*/                   LDGSTS.E.BYPASS.128 [R62+0xb800], desc[UR10][R34.64+0x200], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*0b50*/              @!P5 CS2R R28, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0b60*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*0b70*/              @!P5 CS2R R30, SRZ ;
        /*0b80*/              @!P5 CS2R R32, SRZ ;
        /*0b90*/              @!P5 CS2R R34, SRZ ;
        /*0ba0*/              @!P5 BRA `(.L_x_0) ;
        /*0bb0*/                   IMAD.SHL.U32 R52, R60, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0bc0*/                   LOP3.LUT R54, R37, 0x200, RZ, 0xfc, !PT ;
        /*0bd0*/                   IMAD.SHL.U32 R51, R36.reuse, 0x2, RZ ;
        /*0be0*/                   IADD3 R53, PT, PT, R53, 0x200, RZ ;
        /*0bf0*/                   IMAD.SHL.U32 R36, R36, 0x80, RZ ;
        /*0c00*/                   IADD3 R61, PT, PT, R11, -0x200, RZ ;
        /*0c10*/                   IMAD.MOV.U32 R65, RZ, RZ, 0x1 ;
        /*0c20*/                   LOP3.LUT R13, R52, 0x30, R51, 0x78, !PT ;
        /*0c30*/                   CS2R R28, SRZ ;
        /*0c40*/                   LOP3.LUT R15, R36, 0xe00, RZ, 0xc0, !PT ;
        /*0c50*/                   CS2R R30, SRZ ;
        /*0c60*/                   CS2R R32, SRZ ;
        /*0c70*/                   IMAD R13, R12, 0x40, R13 ;
        /*0c80*/                   CS2R R34, SRZ ;
        /*0c90*/                   IMAD R58, R58, 0x8, R15 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0ca0*/                   UMOV UR4, URZ ;
        /*0cb0*/                   IMAD R60, R60, 0x100, R13 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0cc0*/                   UMOV UR7, 0xffffffff ;
        /*0cd0*/                   LOP3.LUT R57, R58.reuse, 0x20, RZ, 0x3c, !PT ;
        /*0ce0*/                   LOP3.LUT R56, R58.reuse, 0x40, RZ, 0x3c, !PT ;
        /*0cf0*/                   LOP3.LUT R55, R58, 0x60, RZ, 0x3c, !PT ;
        /*0d00*/                   LOP3.LUT R59, R60, 0x40, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0d10*/                   DEPBAR.LE SB0, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0d20*/                   UIADD3 UR7, UPT, UPT, UR7, 0x1, URZ ;
        /*0d30*/                   IADD3 R65, PT, PT, R65, 0x1, RZ ;
        /*0d40*/                   UISETP.GT.AND UP0, UPT, UR7, 0x1, UPT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0d50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0d60*/                   ISETP.GT.AND P6, PT, R65.reuse, 0x1, PT ;
        /*0d70*/                   USEL UR7, UR7, URZ, !UP0 ;
        /*0d80*/                   SEL R65, R65, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0d90*/                   ULEA UR8, UR7, UR6, 0xe ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0da0*/                   ULEA UR9, UR7, UR6, 0xd ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*0db0*/                   LDSM.16.M88.4 R20, [R60+UR8] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0dc0*/                   LDS.64 R36, [R58+UR9+0x8000] ;
        /*0dd0*/                   LDS.64 R42, [R58+UR9+0x9000] ;
        /*0de0*/                   LDS.64 R38, [R57+UR9+0x8000] ;
        /*0df0*/                   LDS.64 R40, [R57+UR9+0x9000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*0e00*/                   LDSM.16.M88.4 R16, [R60+UR8+0x2000] ;
        /*0e10*/                   F2FP.F16.E4M3.UNPACK_B R24, R20 ;
        /*0e20*/                   F2FP.F16.E4M3.UNPACK_B R27, R21.reuse ;
        /*0e30*/                   F2F.BF16.F16 R25, R24 ;
        /*0e40*/                   IMAD.MOV.U32 R12, RZ, RZ, R36 ;
        /*0e50*/                   F2FP.F16.E4M3.UNPACK_B R76, R21.H1 ;
        /*0e60*/                   IMAD.MOV.U32 R13, RZ, RZ, R42 ;
        /*0e70*/                   F2F.BF16.F16 R26, R24.H1 ;
        /*0e80*/                   IMAD.MOV.U32 R14, RZ, RZ, R38 ;
        /*0e90*/                   IMAD.MOV.U32 R38, RZ, RZ, R39 ;
        /*0ea0*/                   IMAD.MOV.U32 R15, RZ, RZ, R40 ;
        /*0eb0*/                   F2F.BF16.F16 R74, R27 ;
        /*0ec0*/                   F2FP.F16.E4M3.UNPACK_B R77, R17 ;
        /*0ed0*/                   PRMT R24, R25, 0x5410, R26 ;
        /*0ee0*/                   F2F.BF16.F16 R75, R27.H1 ;
        /*0ef0*/                   F2F.BF16.F16 R26, R76 ;
        /*0f00*/                   PRMT R25, R74, 0x5410, R75 ;
        /*0f10*/                   F2F.BF16.F16 R21, R76.H1 ;
        // Multiply BF16 fragments and accumulate into FP32. This is the inner projection.
        /*0f20*/                   HMMA.16816.F32.BF16 R28, R12, R24, R28 ;
        /*0f30*/                   F2FP.F16.E4M3.UNPACK_B R15, R16 ;
        /*0f40*/                   F2F.BF16.F16 R25, R77 ;
        /*0f50*/                   F2FP.F16.E4M3.UNPACK_B R12, R20.H1 ;
        /*0f60*/                   F2FP.F16.E4M3.UNPACK_B R16, R16.H1 ;
        /*0f70*/                   F2FP.F16.E4M3.UNPACK_B R76, R22 ;
        /*0f80*/                   PRMT R21, R26, 0x5410, R21 ;
        /*0f90*/                   F2F.BF16.F16 R27, R15 ;
        /*0fa0*/                   F2F.BF16.F16 R24, R15.H1 ;
        /*0fb0*/                   F2F.BF16.F16 R74, R77.H1 ;
        /*0fc0*/                   IMAD.MOV.U32 R15, RZ, RZ, R40 ;
        /*0fd0*/                   PRMT R24, R27, 0x5410, R24 ;
        /*0fe0*/                   F2F.BF16.F16 R20, R12 ;
        /*0ff0*/                   F2FP.F16.E4M3.UNPACK_B R77, R17.H1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1000*/                   LDS.64 R26, [R55+UR9+0x9000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1010*/                   PRMT R25, R25, 0x5410, R74 ;
        /*1020*/                   F2F.BF16.F16 R75, R12.H1 ;
        /*1030*/                   F2F.BF16.F16 R40, R16 ;
        /*1040*/                   IMAD.MOV.U32 R12, RZ, RZ, R36 ;
        /*1050*/                   IMAD.MOV.U32 R36, RZ, RZ, R37 ;
        /*1060*/                   PRMT R20, R20, 0x5410, R75 ;
        /*1070*/                   HMMA.16816.F32.BF16 R32, R12, R24, R32 ;
        /*1080*/                   IMAD.MOV.U32 R12, RZ, RZ, R37 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1090*/                   LDS.64 R24, [R56+UR9+0x9000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*10a0*/                   IMAD.MOV.U32 R13, RZ, RZ, R43 ;
        /*10b0*/                   F2F.BF16.F16 R75, R16.H1 ;
        /*10c0*/                   IMAD.MOV.U32 R14, RZ, RZ, R39 ;
        /*10d0*/                   IMAD.MOV.U32 R15, RZ, RZ, R41 ;
        /*10e0*/                   IMAD.MOV.U32 R37, RZ, RZ, R43 ;
        /*10f0*/                   F2FP.F16.E4M3.UNPACK_B R43, R23 ;
        /*1100*/                   IMAD.MOV.U32 R39, RZ, RZ, R41 ;
        /*1110*/                   F2F.BF16.F16 R17, R77 ;
        /*1120*/                   HMMA.16816.F32.BF16 R28, R12, R20, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1130*/                   LDS.64 R14, [R56+UR9+0x8000] ;
        /*1140*/                   LDS.64 R12, [R55+UR9+0x8000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1150*/                   F2F.BF16.F16 R74, R77.H1 ;
        /*1160*/                   PRMT R16, R40, 0x5410, R75 ;
        /*1170*/                   F2F.BF16.F16 R21, R76 ;
        /*1180*/                   PRMT R17, R17, 0x5410, R74 ;
        /*1190*/                   F2F.BF16.F16 R20, R76.H1 ;
        /*11a0*/                   HMMA.16816.F32.BF16 R32, R36, R16, R32 ;
        /*11b0*/                   F2FP.F16.E4M3.UNPACK_B R16, R22.H1 ;
        /*11c0*/                   F2F.BF16.F16 R42, R43 ;
        /*11d0*/                   IMAD.MOV.U32 R37, RZ, RZ, R24 ;
        /*11e0*/                   F2FP.F16.E4M3.UNPACK_B R22, R18.reuse ;
        /*11f0*/                   IMAD.MOV.U32 R39, RZ, RZ, R26 ;
        /*1200*/                   F2FP.F16.E4M3.UNPACK_B R18, R18.H1 ;
        /*1210*/                   F2F.BF16.F16 R17, R43.H1 ;
        /*1220*/                   IMAD.MOV.U32 R36, RZ, RZ, R14 ;
        /*1230*/                   IMAD.MOV.U32 R38, RZ, RZ, R12 ;
        /*1240*/                   F2F.BF16.F16 R41, R16 ;
        /*1250*/                   PRMT R17, R42, 0x5410, R17 ;
        /*1260*/                   F2F.BF16.F16 R40, R16.H1 ;
        /*1270*/                   F2F.BF16.F16 R74, R22 ;
        /*1280*/                   PRMT R16, R21, 0x5410, R20 ;
        /*1290*/                   IMAD.MOV.U32 R20, RZ, RZ, R14 ;
        /*12a0*/                   IMAD.MOV.U32 R21, RZ, RZ, R24 ;
        /*12b0*/                   IMAD.MOV.U32 R24, RZ, RZ, R15 ;
        /*12c0*/                   HMMA.16816.F32.BF16 R28, R36, R16, R28 ;
        /*12d0*/                   F2FP.F16.E4M3.UNPACK_B R36, R19 ;
        /*12e0*/                   F2F.BF16.F16 R17, R22.H1 ;
        /*12f0*/                   F2FP.F16.E4M3.UNPACK_B R16, R23.H1 ;
        /*1300*/                   IMAD.MOV.U32 R23, RZ, RZ, R26 ;
        /*1310*/                   IMAD.MOV.U32 R26, RZ, RZ, R13 ;
        /*1320*/                   F2F.BF16.F16 R37, R36 ;
        /*1330*/                   IMAD.MOV.U32 R22, RZ, RZ, R12 ;
        /*1340*/                   F2F.BF16.F16 R38, R36.H1 ;
        /*1350*/                   F2F.BF16.F16 R43, R16 ;
        /*1360*/                   F2F.BF16.F16 R42, R16.H1 ;
        /*1370*/                   F2F.BF16.F16 R12, R18 ;
        /*1380*/                   PRMT R16, R74, 0x5410, R17 ;
        /*1390*/                   PRMT R17, R37, 0x5410, R38 ;
        /*13a0*/                   LDSM.16.M88.4 R36, [R59+UR8] ;
        /*13b0*/                   HMMA.16816.F32.BF16 R20, R20, R16, R32 ;
        /*13c0*/                   F2FP.F16.E4M3.UNPACK_B R32, R19.H1 ;
        /*13d0*/                   F2F.BF16.F16 R33, R18.H1 ;
        /*13e0*/                   PRMT R16, R41, 0x5410, R40 ;
        /*13f0*/                   PRMT R17, R43, 0x5410, R42 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1400*/                   LDS.64 R40, [R57+UR9+0x9080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1410*/                   F2F.BF16.F16 R14, R32 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1420*/                   LDS.64 R42, [R58+UR9+0x9080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1430*/                   HMMA.16816.F32.BF16 R16, R24, R16, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1440*/                   LDS.64 R28, [R58+UR9+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1450*/                   PRMT R12, R12, 0x5410, R33 ;
        /*1460*/                   F2F.BF16.F16 R35, R32.H1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1470*/                   LDS.64 R30, [R57+UR9+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1480*/                   PRMT R13, R14, 0x5410, R35 ;
        /*1490*/                   F2FP.F16.E4M3.UNPACK_B R32, R36 ;
        /*14a0*/                   F2FP.F16.E4M3.UNPACK_B R35, R37.reuse ;
        /*14b0*/                   F2F.BF16.F16 R33, R32 ;
        /*14c0*/                   HMMA.16816.F32.BF16 R20, R24, R12, R20 ;
        /*14d0*/                   LDSM.16.M88.4 R12, [R59+UR8+0x2000] ;
        /*14e0*/                   F2FP.F16.E4M3.UNPACK_B R37, R37.H1 ;
        /*14f0*/                   IMAD.MOV.U32 R27, RZ, RZ, R40 ;
        /*1500*/                   F2F.BF16.F16 R34, R32.H1 ;
        /*1510*/                   IMAD.MOV.U32 R25, RZ, RZ, R42 ;
        /*1520*/                   F2F.BF16.F16 R74, R35 ;
        /*1530*/                   IMAD.MOV.U32 R24, RZ, RZ, R28 ;
        /*1540*/                   IMAD.MOV.U32 R26, RZ, RZ, R30 ;
        /*1550*/                   PRMT R32, R33, 0x5410, R34 ;
        /*1560*/                   F2F.BF16.F16 R75, R35.H1 ;
        /*1570*/                   PRMT R33, R74, 0x5410, R75 ;
        /*1580*/                   F2FP.F16.E4M3.UNPACK_B R76, R13 ;
        /*1590*/                   HMMA.16816.F32.BF16 R24, R24, R32, R16 ;
        /*15a0*/                   F2FP.F16.E4M3.UNPACK_B R19, R12 ;
        /*15b0*/                   F2F.BF16.F16 R35, R76 ;
        /*15c0*/                   F2FP.F16.E4M3.UNPACK_B R16, R36.H1 ;
        /*15d0*/                   IMAD.MOV.U32 R17, RZ, RZ, R42 ;
        /*15e0*/                   F2FP.F16.E4M3.UNPACK_B R12, R12.H1 ;
        /*15f0*/                   IMAD.MOV.U32 R18, RZ, RZ, R30 ;
        /*1600*/                   F2FP.F16.E4M3.UNPACK_B R42, R39 ;
        /*1610*/                   IMAD.MOV.U32 R30, RZ, RZ, R31 ;
        /*1620*/                   F2F.BF16.F16 R75, R19 ;
        /*1630*/                   F2F.BF16.F16 R34, R19.H1 ;
        /*1640*/                   F2F.BF16.F16 R74, R76.H1 ;
        /*1650*/                   IMAD.MOV.U32 R19, RZ, RZ, R40 ;
        /*1660*/                   PRMT R34, R75, 0x5410, R34 ;
        /*1670*/                   F2F.BF16.F16 R32, R16 ;
        /*1680*/                   F2FP.F16.E4M3.UNPACK_B R76, R38 ;
        /*1690*/                   F2FP.F16.E4M3.UNPACK_B R38, R38.H1 ;
        /*16a0*/                   PRMT R35, R35, 0x5410, R74 ;
        /*16b0*/                   F2F.BF16.F16 R77, R16.H1 ;
        /*16c0*/                   F2F.BF16.F16 R36, R37 ;
        /*16d0*/                   IMAD.MOV.U32 R16, RZ, RZ, R28 ;
        /*16e0*/                   IMAD.MOV.U32 R28, RZ, RZ, R29 ;
        /*16f0*/                   PRMT R32, R32, 0x5410, R77 ;
        /*1700*/                   F2F.BF16.F16 R33, R37.H1 ;
        /*1710*/                   HMMA.16816.F32.BF16 R16, R16, R34, R20 ;
        /*1720*/                   IMAD.MOV.U32 R20, RZ, RZ, R29 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1730*/                   LDS.64 R34, [R55+UR9+0x9080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1740*/                   IMAD.MOV.U32 R21, RZ, RZ, R43 ;
        /*1750*/                   F2FP.F16.E4M3.UNPACK_B R77, R13.H1 ;
        /*1760*/                   IMAD.MOV.U32 R22, RZ, RZ, R31 ;
        /*1770*/                   IMAD.MOV.U32 R23, RZ, RZ, R41.reuse ;
        /*1780*/                   F2F.BF16.F16 R13, R77 ;
        /*1790*/                   IMAD.MOV.U32 R31, RZ, RZ, R41 ;
        /*17a0*/                   IMAD.MOV.U32 R29, RZ, RZ, R43 ;
        /*17b0*/                   F2FP.F16.E4M3.UNPACK_B R43, R14.reuse ;
        /*17c0*/                   PRMT R33, R36, 0x5410, R33 ;
        /*17d0*/                   F2F.BF16.F16 R74, R77.H1 ;
        /*17e0*/                   F2FP.F16.E4M3.UNPACK_B R14, R14.H1 ;
        /*17f0*/                   HMMA.16816.F32.BF16 R24, R20, R32, R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1800*/                   LDS.64 R22, [R56+UR9+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1810*/                   F2F.BF16.F16 R36, R12 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1820*/                   LDS.64 R32, [R56+UR9+0x9080] ;
        /*1830*/                   LDS.64 R20, [R55+UR9+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1840*/                   PRMT R13, R13, 0x5410, R74 ;
        /*1850*/                   F2F.BF16.F16 R37, R12.H1 ;
        /*1860*/                   F2F.BF16.F16 R75, R76 ;
        /*1870*/                   PRMT R12, R36, 0x5410, R37 ;
        /*1880*/                   F2F.BF16.F16 R40, R76.H1 ;
        /*1890*/                   HMMA.16816.F32.BF16 R28, R28, R12, R16 ;
        /*18a0*/                   IMAD.MOV.U32 R19, RZ, RZ, R34 ;
        /*18b0*/                   F2F.BF16.F16 R41, R42 ;
        /*18c0*/                   IMAD.MOV.U32 R16, RZ, RZ, R22 ;
        /*18d0*/                   PRMT R12, R75, 0x5410, R40 ;
        /*18e0*/                   F2F.BF16.F16 R74, R42.H1 ;
        /*18f0*/                   F2FP.F16.E4M3.UNPACK_B R40, R15 ;
        /*1900*/                   IMAD.MOV.U32 R17, RZ, RZ, R32 ;
        /*1910*/                   IMAD.MOV.U32 R32, RZ, RZ, R23 ;
        /*1920*/                   IMAD.MOV.U32 R18, RZ, RZ, R20 ;
        /*1930*/                   F2F.BF16.F16 R42, R43 ;
        /*1940*/                   IMAD.MOV.U32 R34, RZ, RZ, R21 ;
        /*1950*/                   PRMT R13, R41, 0x5410, R74 ;
        /*1960*/                   F2F.BF16.F16 R37, R38 ;
        /*1970*/                   HMMA.16816.F32.BF16 R24, R16, R12, R24 ;
        /*1980*/                   F2FP.F16.E4M3.UNPACK_B R12, R39.H1 ;
        /*1990*/                   F2F.BF16.F16 R13, R43.H1 ;
        /*19a0*/                   F2F.BF16.F16 R41, R40 ;
        /*19b0*/                   F2F.BF16.F16 R74, R40.H1 ;
        /*19c0*/                   F2F.BF16.F16 R36, R38.H1 ;
        /*19d0*/                   F2FP.F16.E4M3.UNPACK_B R40, R15.H1 ;
        /*19e0*/                   F2F.BF16.F16 R39, R12 ;
        /*19f0*/                   F2F.BF16.F16 R38, R12.H1 ;
        /*1a00*/                   F2F.BF16.F16 R20, R14 ;
        /*1a10*/                   PRMT R12, R42, 0x5410, R13 ;
        /*1a20*/                   PRMT R13, R41, 0x5410, R74 ;
        /*1a30*/                   F2F.BF16.F16 R41, R14.H1 ;
        /*1a40*/                   HMMA.16816.F32.BF16 R28, R16, R12, R28 ;
        /*1a50*/                   LDSM.16.M88.4 R16, [R60+UR8+0x80] ;
        /*1a60*/                   PRMT R12, R37, 0x5410, R36 ;
        /*1a70*/                   PRMT R13, R39, 0x5410, R38 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1a80*/                   LDS.64 R36, [R58+UR9+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1a90*/                   F2F.BF16.F16 R22, R40 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1aa0*/                   LDS.64 R38, [R58+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1ab0*/                   HMMA.16816.F32.BF16 R24, R32, R12, R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1ac0*/                   LDS.64 R12, [R57+UR9+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1ad0*/                   F2F.BF16.F16 R43, R40.H1 ;
        /*1ae0*/                   PRMT R20, R20, 0x5410, R41 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1af0*/                   LDS.64 R14, [R57+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1b00*/                   PRMT R21, R22, 0x5410, R43 ;
        /*1b10*/                   HMMA.16816.F32.BF16 R32, R32, R20, R28 ;
        /*1b20*/                   LDSM.16.M88.4 R28, [R60+UR8+0x2080] ;
        /*1b30*/                   F2FP.F16.E4M3.UNPACK_B R40, R16 ;
        /*1b40*/                   F2FP.F16.E4M3.UNPACK_B R43, R17.reuse ;
        /*1b50*/                   F2F.BF16.F16 R41, R40 ;
        /*1b60*/                   IMAD.MOV.U32 R20, RZ, RZ, R36 ;
        /*1b70*/                   F2FP.F16.E4M3.UNPACK_B R76, R17.H1 ;
        /*1b80*/                   IMAD.MOV.U32 R21, RZ, RZ, R38 ;
        /*1b90*/                   F2F.BF16.F16 R42, R40.H1 ;
        /*1ba0*/                   IMAD.MOV.U32 R22, RZ, RZ, R12 ;
        /*1bb0*/                   IMAD.MOV.U32 R23, RZ, RZ, R14 ;
        /*1bc0*/                   F2F.BF16.F16 R74, R43 ;
        /*1bd0*/                   PRMT R40, R41, 0x5410, R42 ;
        /*1be0*/                   F2F.BF16.F16 R75, R43.H1 ;
        /*1bf0*/                   F2FP.F16.E4M3.UNPACK_B R77, R29 ;
        /*1c00*/                   F2F.BF16.F16 R42, R76 ;
        /*1c10*/                   PRMT R41, R74, 0x5410, R75 ;
        /*1c20*/                   F2F.BF16.F16 R74, R77.H1 ;
        /*1c30*/                   HMMA.16816.F32.BF16 R20, R20, R40, R24 ;
        /*1c40*/                   F2FP.F16.E4M3.UNPACK_B R27, R28 ;
        /*1c50*/                   IMAD.MOV.U32 R25, RZ, RZ, R38 ;
        /*1c60*/                   F2F.BF16.F16 R41, R77 ;
        /*1c70*/                   F2FP.F16.E4M3.UNPACK_B R24, R16.H1 ;
        /*1c80*/                   IMAD.MOV.U32 R26, RZ, RZ, R12 ;
        /*1c90*/                   F2FP.F16.E4M3.UNPACK_B R28, R28.H1 ;
        /*1ca0*/                   IMAD.MOV.U32 R38, RZ, RZ, R13 ;
        /*1cb0*/                   F2F.BF16.F16 R43, R27 ;
        /*1cc0*/                   PRMT R41, R41, 0x5410, R74 ;
        /*1cd0*/                   F2F.BF16.F16 R40, R27.H1 ;
        /*1ce0*/                   F2FP.F16.E4M3.UNPACK_B R74, R18 ;
        /*1cf0*/                   F2F.BF16.F16 R16, R24 ;
        /*1d00*/                   IMAD.MOV.U32 R27, RZ, RZ, R14 ;
        /*1d10*/                   PRMT R40, R43, 0x5410, R40 ;
        /*1d20*/                   F2F.BF16.F16 R75, R24.H1 ;
        /*1d30*/                   F2F.BF16.F16 R17, R76.H1 ;
        /*1d40*/                   IMAD.MOV.U32 R24, RZ, RZ, R36 ;
        /*1d50*/                   IMAD.MOV.U32 R36, RZ, RZ, R37 ;
        /*1d60*/                   PRMT R16, R16, 0x5410, R75 ;
        /*1d70*/                   HMMA.16816.F32.BF16 R24, R24, R40, R32 ;
        /*1d80*/                   IMAD.MOV.U32 R32, RZ, RZ, R37 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1d90*/                   LDS.64 R40, [R56+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1da0*/                   IMAD.MOV.U32 R33, RZ, RZ, R39 ;
        /*1db0*/                   F2FP.F16.E4M3.UNPACK_B R76, R29.H1 ;
        /*1dc0*/                   IMAD.MOV.U32 R34, RZ, RZ, R13 ;
        /*1dd0*/                   F2F.BF16.F16 R12, R28 ;
        /*1de0*/                   IMAD.MOV.U32 R35, RZ, RZ, R15 ;
        /*1df0*/                   PRMT R17, R42, 0x5410, R17 ;
        /*1e00*/                   IMAD.MOV.U32 R37, RZ, RZ, R39 ;
        /*1e10*/                   IMAD.MOV.U32 R39, RZ, RZ, R15 ;
        /*1e20*/                   F2F.BF16.F16 R77, R28.H1 ;
        /*1e30*/                   HMMA.16816.F32.BF16 R32, R32, R16, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1e40*/                   LDS.64 R22, [R56+UR9+0x8100] ;
        /*1e50*/                   LDS.64 R16, [R55+UR9+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1e60*/                   F2F.BF16.F16 R14, R76 ;
        /*1e70*/                   F2FP.F16.E4M3.UNPACK_B R28, R19 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1e80*/                   LDS.64 R20, [R55+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1e90*/                   F2FP.F16.E4M3.UNPACK_B R19, R19.H1 ;
        /*1ea0*/                   PRMT R12, R12, 0x5410, R77 ;
        /*1eb0*/                   F2F.BF16.F16 R75, R76.H1 ;
        /*1ec0*/                   F2F.BF16.F16 R42, R74 ;
        /*1ed0*/                   PRMT R13, R14, 0x5410, R75 ;
        /*1ee0*/                   F2F.BF16.F16 R29, R74.H1 ;
        /*1ef0*/                   HMMA.16816.F32.BF16 R12, R36, R12, R24 ;
        /*1f00*/                   IMAD.MOV.U32 R25, RZ, RZ, R40 ;
        /*1f10*/                   F2F.BF16.F16 R43, R28 ;
        /*1f20*/                   F2FP.F16.E4M3.UNPACK_B R39, R30 ;
        /*1f30*/                   IMAD.MOV.U32 R24, RZ, RZ, R22 ;
        /*1f40*/                   F2FP.F16.E4M3.UNPACK_B R38, R18.H1 ;
        /*1f50*/                   F2FP.F16.E4M3.UNPACK_B R30, R30.H1 ;
        /*1f60*/                   IMAD.MOV.U32 R26, RZ, RZ, R16 ;
        /*1f70*/                   F2F.BF16.F16 R76, R28.H1 ;
        /*1f80*/                   IMAD.MOV.U32 R27, RZ, RZ, R20 ;
        /*1f90*/                   F2F.BF16.F16 R18, R39 ;
        /*1fa0*/                   PRMT R28, R42, 0x5410, R29 ;
        /*1fb0*/                   PRMT R29, R43, 0x5410, R76 ;
        /*1fc0*/                   F2F.BF16.F16 R37, R38 ;
        /*1fd0*/                   HMMA.16816.F32.BF16 R24, R24, R28, R32 ;
        /*1fe0*/                   F2FP.F16.E4M3.UNPACK_B R28, R31.reuse ;
        /*1ff0*/                   F2F.BF16.F16 R43, R39.H1 ;
        /*2000*/                   IMAD.MOV.U32 R32, RZ, RZ, R22 ;
        /*2010*/                   F2FP.F16.E4M3.UNPACK_B R22, R31.H1 ;
        /*2020*/                   IMAD.MOV.U32 R33, RZ, RZ, R40 ;
        /*2030*/                   IMAD.MOV.U32 R34, RZ, RZ, R16 ;
        /*2040*/                   IMAD.MOV.U32 R35, RZ, RZ, R20 ;
        /*2050*/                   F2F.BF16.F16 R42, R28 ;
        /*2060*/                   IMAD.MOV.U32 R40, RZ, RZ, R23 ;
        /*2070*/                   PRMT R18, R18, 0x5410, R43 ;
        /*2080*/                   F2F.BF16.F16 R75, R28.H1 ;
        /*2090*/                   IMAD.MOV.U32 R43, RZ, RZ, R21 ;
        /*20a0*/                   F2F.BF16.F16 R36, R38.H1 ;
        /*20b0*/                   F2F.BF16.F16 R38, R19 ;
        /*20c0*/                   PRMT R28, R37, 0x5410, R36 ;
        /*20d0*/                   F2F.BF16.F16 R29, R19.H1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*20e0*/                   LDS.64 R36, [R57+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*20f0*/                   F2F.BF16.F16 R20, R22 ;
        /*2100*/                   PRMT R19, R42, 0x5410, R75 ;
        /*2110*/                   IMAD.MOV.U32 R42, RZ, RZ, R17 ;
        /*2120*/                   PRMT R29, R38, 0x5410, R29 ;
        /*2130*/                   HMMA.16816.F32.BF16 R12, R32, R18, R12 ;
        /*2140*/                   LDSM.16.M88.4 R32, [R59+UR8+0x80] ;
        /*2150*/                   F2F.BF16.F16 R75, R22.H1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2160*/                   LDS.64 R18, [R57+UR9+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2170*/                   F2F.BF16.F16 R16, R30 ;
        /*2180*/                   PRMT R17, R20, 0x5410, R75 ;
        /*2190*/                   F2F.BF16.F16 R39, R30.H1 ;
        /*21a0*/                   LDSM.16.M88.4 R20, [R59+UR8+0x2080] ;
        /*21b0*/                   HMMA.16816.F32.BF16 R28, R40, R28, R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*21c0*/                   LDS.64 R24, [R58+UR9+0x8180] ;
        /*21d0*/                   LDS.64 R26, [R58+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*21e0*/                   PRMT R16, R16, 0x5410, R39 ;
        /*21f0*/                   HMMA.16816.F32.BF16 R12, R40, R16, R12 ;
        /*2200*/                   F2FP.F16.E4M3.UNPACK_B R16, R32 ;
        /*2210*/                   IMAD.MOV.U32 R43, RZ, RZ, R36 ;
        /*2220*/                   F2FP.F16.E4M3.UNPACK_B R74, R33 ;
        /*2230*/                   F2F.BF16.F16 R17, R16 ;
        /*2240*/                   IMAD.MOV.U32 R42, RZ, RZ, R18 ;
        /*2250*/                   F2FP.F16.E4M3.UNPACK_B R36, R34.H1 ;
        /*2260*/                   F2F.BF16.F16 R38, R16.H1 ;
        /*2270*/                   F2FP.F16.E4M3.UNPACK_B R77, R21 ;
        /*2280*/                   F2F.BF16.F16 R39, R74 ;
        /*2290*/                   PRMT R16, R17, 0x5410, R38 ;
        /*22a0*/                   F2F.BF16.F16 R76, R74.H1 ;
        /*22b0*/                   IMAD.MOV.U32 R40, RZ, RZ, R24 ;
        /*22c0*/                   IMAD.MOV.U32 R41, RZ, RZ, R26 ;
        /*22d0*/                   F2F.BF16.F16 R74, R77.H1 ;
        /*22e0*/                   PRMT R17, R39, 0x5410, R76 ;
        /*22f0*/                   F2F.BF16.F16 R26, R36 ;
        /*2300*/                   F2FP.F16.E4M3.UNPACK_B R76, R33.H1 ;
        /*2310*/                   HMMA.16816.F32.BF16 R28, R40, R16, R28 ;
        /*2320*/                   F2FP.F16.E4M3.UNPACK_B R42, R20 ;
        /*2330*/                   F2F.BF16.F16 R17, R77 ;
        /*2340*/                   F2FP.F16.E4M3.UNPACK_B R40, R32.H1 ;
        /*2350*/                   F2FP.F16.E4M3.UNPACK_B R20, R20.H1 ;
        /*2360*/                   F2F.BF16.F16 R75, R42 ;
        /*2370*/                   PRMT R17, R17, 0x5410, R74 ;
        /*2380*/                   F2F.BF16.F16 R16, R42.H1 ;
        /*2390*/                   F2F.BF16.F16 R39, R40 ;
        /*23a0*/                   IMAD.MOV.U32 R42, RZ, RZ, R18 ;
        /*23b0*/                   F2FP.F16.E4M3.UNPACK_B R18, R21.H1 ;
        /*23c0*/                   PRMT R16, R75, 0x5410, R16 ;
        /*23d0*/                   F2F.BF16.F16 R38, R40.H1 ;
        /*23e0*/                   F2F.BF16.F16 R33, R76 ;
        /*23f0*/                   IMAD.MOV.U32 R40, RZ, RZ, R24 ;
        /*2400*/                   F2F.BF16.F16 R32, R76.H1 ;
        /*2410*/                   HMMA.16816.F32.BF16 R12, R40, R16, R12 ;
        /*2420*/                   PRMT R16, R39, 0x5410, R38 ;
        /*2430*/                   IMAD.MOV.U32 R40, RZ, RZ, R25 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2440*/                   LDS.64 R38, [R55+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2450*/                   IMAD.MOV.U32 R41, RZ, RZ, R27 ;
        /*2460*/                   IMAD.MOV.U32 R42, RZ, RZ, R19 ;
        /*2470*/                   F2F.BF16.F16 R24, R20 ;
        /*2480*/                   IMAD.MOV.U32 R43, RZ, RZ, R37 ;
        /*2490*/                   F2FP.F16.E4M3.UNPACK_B R76, R34 ;
        /*24a0*/                   PRMT R17, R33, 0x5410, R32 ;
        /*24b0*/                   F2F.BF16.F16 R77, R20.H1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*24c0*/                   LDS.64 R32, [R55+UR9+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*24d0*/                   HMMA.16816.F32.BF16 R28, R40, R16, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*24e0*/                   LDS.64 R40, [R56+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*24f0*/                   F2F.BF16.F16 R43, R18 ;
        /*2500*/                   IMAD.MOV.U32 R16, RZ, RZ, R25 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2510*/                   LDS.64 R20, [R56+UR9+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2520*/                   IMAD.MOV.U32 R17, RZ, RZ, R27 ;
        /*2530*/                   PRMT R24, R24, 0x5410, R77 ;
        /*2540*/                   F2F.BF16.F16 R74, R18.H1 ;
        /*2550*/                   F2F.BF16.F16 R75, R76 ;
        /*2560*/                   IMAD.MOV.U32 R18, RZ, RZ, R19 ;
        /*2570*/                   IMAD.MOV.U32 R19, RZ, RZ, R37 ;
        /*2580*/                   F2FP.F16.E4M3.UNPACK_B R37, R35.reuse.H1 ;
        /*2590*/                   PRMT R25, R43, 0x5410, R74 ;
        /*25a0*/                   F2F.BF16.F16 R42, R76.H1 ;
        /*25b0*/                   HMMA.16816.F32.BF16 R12, R16, R24, R12 ;
        /*25c0*/                   F2FP.F16.E4M3.UNPACK_B R24, R35 ;
        /*25d0*/                   F2F.BF16.F16 R43, R36.H1 ;
        /*25e0*/                   IMAD.MOV.U32 R18, RZ, RZ, R32 ;
        /*25f0*/                   IMAD.MOV.U32 R19, RZ, RZ, R38 ;
        /*2600*/                   IMAD.MOV.U32 R38, RZ, RZ, R33 ;
        /*2610*/                   IMAD.MOV.U32 R17, RZ, RZ, R40 ;
        /*2620*/                   F2F.BF16.F16 R25, R24 ;
        /*2630*/                   F2FP.F16.E4M3.UNPACK_B R36, R22.reuse ;
        /*2640*/                   IMAD.MOV.U32 R16, RZ, RZ, R20 ;
        /*2650*/                   F2FP.F16.E4M3.UNPACK_B R22, R22.H1 ;
        /*2660*/                   F2F.BF16.F16 R74, R24.H1 ;
        /*2670*/                   F2F.BF16.F16 R34, R37 ;
        /*2680*/                   PRMT R24, R75, 0x5410, R42 ;
        /*2690*/                   F2FP.F16.E4M3.UNPACK_B R75, R23.reuse ;
        /*26a0*/                   F2FP.F16.E4M3.UNPACK_B R42, R23.H1 ;
        /*26b0*/                   PRMT R25, R25, 0x5410, R74 ;
        /*26c0*/                   F2F.BF16.F16 R27, R37.H1 ;
        /*26d0*/                   HMMA.16816.F32.BF16 R28, R16, R24, R28 ;
        /*26e0*/                   F2F.BF16.F16 R35, R36 ;
        /*26f0*/                   F2F.BF16.F16 R74, R36.H1 ;
        /*2700*/                   F2F.BF16.F16 R37, R75 ;
        /*2710*/                   IMAD.MOV.U32 R36, RZ, RZ, R21 ;
        /*2720*/                   F2F.BF16.F16 R76, R75.H1 ;
        /*2730*/                   F2F.BF16.F16 R24, R22 ;
        /*2740*/                   PRMT R23, R37, 0x5410, R76 ;
        /*2750*/                   F2F.BF16.F16 R25, R22.H1 ;
        /*2760*/                   IMAD.MOV.U32 R37, RZ, RZ, R41 ;
        /*2770*/                   F2F.BF16.F16 R20, R42 ;
        /*2780*/                   PRMT R22, R35, 0x5410, R74 ;
        /*2790*/                   HMMA.16816.F32.BF16 R12, R16, R22, R12 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*27a0*/                   IADD3 R23, PT, PT, R53, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*27b0*/                   F2F.BF16.F16 R35, R42.H1 ;
        /*27c0*/                   PRMT R16, R26, 0x5410, R43 ;
        /*27d0*/                   PRMT R17, R34, 0x5410, R27 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*27e0*/                   SHF.R.S32.HI R22, RZ, 0x1f, R23 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*27f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2800*/                   IADD3 R18, P5, PT, R23.reuse, R0, RZ ;
        /*2810*/                   IADD3 R42, P6, PT, R23.reuse, R2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2820*/                   HMMA.16816.F32.BF16 R28, R36, R16, R28 ;
        /*2830*/                   PRMT R34, R24, 0x5410, R25 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2840*/                   IMAD.X R19, R22.reuse, 0x1, R4, P5 ;
        /*2850*/                   IADD3 R36, P5, PT, R23.reuse, R3, RZ ;
        /*2860*/                   IMAD.X R43, R22, 0x1, R5, P6 ;
        /*2870*/                   IADD3 R26, P6, PT, R23, R7, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2880*/                   PRMT R35, R20, 0x5410, R35 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2890*/                   IMAD.X R37, R22.reuse, 0x1, R6, P5 ;
        /*28a0*/                   IADD3 R16, P5, PT, R23.reuse, R44, RZ ;
        /*28b0*/                   IMAD.X R27, R22, 0x1, R8, P6 ;
        /*28c0*/                   IADD3 R24, P6, PT, R23.reuse, R46, RZ ;
        /*28d0*/                   IADD3 R38, PT, PT, R54, UR4, RZ ;
        /*28e0*/                   IMAD.X R17, R22.reuse, 0x1, R9, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*28f0*/                   ISETP.GE.AND P5, PT, R23, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2900*/                   IMAD.X R25, R22, 0x1, R45, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2910*/                   ISETP.LE.AND P6, PT, R61, UR4, PT ;
        /*2920*/                   UIADD3 UR4, UPT, UPT, UR4, 0x100, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2930*/                   SEL R32, RZ, 0x10, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2940*/                   IADD3 R74, P5, PT, R23, R48, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2950*/                   SEL R20, R32, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2960*/                   IMAD.X R75, R22, 0x1, R47, P5 ;
        /*2970*/                   IADD3 R76, P5, PT, R23, R50, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2980*/                   SEL R20, R20, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2990*/                   IMAD.X R77, R22, 0x1, R49, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*29a0*/                   ISETP.NE.U32.AND P5, PT, R20, RZ, PT ;
        /*29b0*/                   IMAD R20, R65, 0x4000, R63 ;
        /*29c0*/                   SEL R22, R32, RZ, !P1 ;
        /*29d0*/                   SEL R22, R22, RZ, !P6 ;
        /*29e0*/              @!PT LDS RZ, [RZ] ;
        /*29f0*/              @!PT LDS RZ, [RZ] ;
        /*2a00*/              @!PT LDS RZ, [RZ] ;
        /*2a10*/                   LDGSTS.E.BYPASS.128 [R20], desc[UR10][R18.64], P5 ;
        /*2a20*/                   LDGSTS.E.BYPASS.128 [R20+0x800], desc[UR10][R42.64], P5 ;
        /*2a30*/                   ISETP.NE.U32.AND P5, PT, R22, RZ, PT ;
        /*2a40*/                   SEL R22, R32.reuse, RZ, !P2 ;
        /*2a50*/                   SEL R32, R32, RZ, !P3 ;
        /*2a60*/                   SEL R22, R22, RZ, !P6 ;
        /*2a70*/                   SEL R32, R32, RZ, !P6 ;
        /*2a80*/                   LDGSTS.E.BYPASS.128 [R20+0x1000], desc[UR10][R36.64], P5 ;
        /*2a90*/                   LDGSTS.E.BYPASS.128 [R20+0x1800], desc[UR10][R26.64], P5 ;
        /*2aa0*/                   ISETP.NE.U32.AND P5, PT, R22, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2ab0*/                   IMAD.WIDE R22, R38, 0x2, R70 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2ac0*/                   IMAD.MOV.U32 R36, RZ, RZ, R21 ;
        /*2ad0*/                   IMAD.MOV.U32 R37, RZ, RZ, R41 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2ae0*/                   IMAD.WIDE R26, R38, 0x2, R72 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2af0*/                   LDGSTS.E.BYPASS.128 [R20+0x2000], desc[UR10][R16.64], P5 ;
        /*2b00*/                   LDGSTS.E.BYPASS.128 [R20+0x2800], desc[UR10][R24.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2b10*/                   ISETP.GE.AND P5, PT, R38, R11, PT ;
        /*2b20*/                   SEL R18, RZ, 0x10, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2b30*/                   ISETP.NE.U32.AND P5, PT, R32, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2b40*/                   IMAD.WIDE R16, R38, 0x2, R66 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2b50*/                   SEL R18, R18, RZ, !P4 ;
        /*2b60*/                   IMAD R25, R65, 0x2000, R62 ;
        /*2b70*/                   SEL R18, R18, RZ, !P6 ;
        /*2b80*/                   ISETP.NE.U32.AND P6, PT, R18, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2b90*/                   IMAD.WIDE R18, R38, 0x2, R68 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2ba0*/                   LDGSTS.E.BYPASS.128 [R20+0x3000], desc[UR10][R74.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2bb0*/                   IMAD.MOV.U32 R38, RZ, RZ, R33 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2bc0*/                   LDGSTS.E.BYPASS.128 [R20+0x3800], desc[UR10][R76.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2bd0*/                   ISETP.LE.AND P5, PT, R11, UR4, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2be0*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2bf0*/                   HMMA.16816.F32.BF16 R32, R36, R34, R12 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2c00*/                   LDGSTS.E.BYPASS.128 [R25+0x8000], desc[UR10][R26.64], P6 ;
        /*2c10*/                   LDGSTS.E.BYPASS.128 [R25+0x8800], desc[UR10][R22.64], !PT ;
        /*2c20*/                   LDGSTS.E.BYPASS.128 [R25+0x9000], desc[UR10][R18.64], !PT ;
        /*2c30*/                   LDGSTS.E.BYPASS.128 [R25+0x9800], desc[UR10][R16.64], !PT ;
        /*2c40*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2c50*/              @!P5 BRA `(.L_x_1) ;
.L_x_0:
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2c60*/                   S2R R18, SR_TID.X ;
        /*2c70*/                   LOP3.LUT R51, R51, 0x6, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2c80*/                   LDCU.64 UR12, c[0x0][0x398] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2c90*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2ca0*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2cb0*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2cc0*/                   CS2R R4, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2cd0*/                   IMAD.MOV.U32 R12, RZ, RZ, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2ce0*/                   LDCU UR4, c[0x0][0x3b8] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2cf0*/                   LOP3.LUT R14, R18, 0x60, RZ, 0xc0, !PT ;
        /*2d00*/                   LEA.HI R51, R14, R51, RZ, 0x1e ;
        /*2d10*/                   IADD3 R51, PT, PT, R51, UR5, RZ ;
        /*2d20*/                   IADD3 R3, PT, PT, R51.reuse, 0x20, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2d30*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2d40*/                   ISETP.GE.AND P2, PT, R51, R10.reuse, PT ;
        /*2d50*/                   ISETP.GE.AND P3, PT, R3, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2d60*/                   LEA R8, P1, R51.reuse, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2d70*/                   LEA R6, P0, R51.reuse, UR8, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2d80*/                   LEA.HI.X.SX32 R9, R51.reuse, UR13, 0x1, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2d90*/                   CS2R R2, SRZ ;
        /*2da0*/                   LEA.HI.X.SX32 R7, R51, UR9, 0x2, P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2db0*/                   IMAD.SHL.U32 R13, R18.reuse, 0x4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*2dc0*/                   SHF.R.U32.HI R11, RZ, 0x3, R18 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2dd0*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        // Load the optional contiguous row bias.
        /*2de0*/              @!P2 LDG.E R0, desc[UR10][R8.64] ;
        /*2df0*/              @!P3 LDG.E R12, desc[UR10][R8.64+0x40] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        // Load row scales as consecutive FP32 elements.
        /*2e00*/              @!P2 LDG.E.64 R4, desc[UR10][R6.64] ;
        /*2e10*/              @!P3 LDG.E.64 R2, desc[UR10][R6.64+0x80] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2e20*/                   LOP3.LUT R15, R18.reuse, 0x7, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2e30*/                   IMAD.SHL.U32 R9, R18.reuse, 0x20, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*2e40*/                   LOP3.LUT R8, R18, 0xf, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2e50*/                   LOP3.LUT R13, R13, 0x40, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*2e60*/                   SGXT.U32 R11, R11, 0x4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2e70*/                   LEA.HI R13, R14, R13, RZ, 0x1f ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*2e80*/                   IMAD.SHL.U32 R6, R8, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2e90*/                   LEA R7, R15, UR5, 0x3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*2ea0*/                   LOP3.LUT R11, R11, R64, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2eb0*/                   ISETP.GE.AND P0, PT, R7, R10, PT ;
        /*2ec0*/                   LOP3.LUT R13, R13, R6, RZ, 0x3c, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2ed0*/                   IMAD R8, R11, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2ee0*/                   LEA R10, R15, UR6, 0x8 ;
        /*2ef0*/                   ISETP.EQ.U32.AND P0, PT, R11, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2f00*/                   IMAD.SHL.U32 R6, R8, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2f10*/                   LOP3.LUT R17, R52, 0x700, R9, 0xf8, !PT ;
        /*2f20*/                   IMAD.IADD R16, R13, 0x1, R10 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2f30*/                   IMAD.SHL.U32 R9, R7.reuse, 0x2, RZ ;
        /*2f40*/                   IMAD.HI R7, R7, 0x2, RZ ;
        /*2f50*/                   IADD3 R6, P1, P2, R9, UR8, R6 ;
        /*2f60*/                   IMAD.HI R8, R8, 0x2, RZ ;
        /*2f70*/                   IADD3.X R7, PT, PT, R7, UR9, R8, P1, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2f80*/                   PRMT R10, R0.reuse, 0x7632, R10 ;
        /*2f90*/                   IMAD.U32 R11, R0, 0x10000, RZ ;
        /*2fa0*/                   PRMT R0, R12, 0x7632, R0 ;
        /*2fb0*/                   IMAD.U32 R10, R10, 0x10000, RZ ;
        /*2fc0*/                   IMAD.U32 R13, R12, 0x10000, RZ ;
        /*2fd0*/                   FFMA R9, R4, R30, R11.reuse ;
        /*2fe0*/                   IMAD.U32 R0, R0, 0x10000, RZ ;
        /*2ff0*/                   FFMA R30, R5.reuse, R31, R10.reuse ;
        /*3000*/                   FFMA R4, R4, R28, R11 ;
        /*3010*/                   FFMA R15, R2.reuse, R34, R13.reuse ;
        /*3020*/                   FFMA R5, R5, R29, R10 ;
        /*3030*/                   FFMA R14, R2, R32, R13 ;
        /*3040*/                   FFMA R33, R3.reuse, R33, R0.reuse ;
        /*3050*/                   FFMA R34, R3, R35, R0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 103
        // Pack the FP32 output into BF16 after scaling and bias.
        /*3060*/                   F2FP.BF16.F32.PACK_AB R13, R30, R9 ;
        /*3070*/                   F2FP.BF16.F32.PACK_AB R12, R5, R4 ;
        /*3080*/                   F2FP.BF16.F32.PACK_AB R14, R33, R14 ;
        /*3090*/                   F2FP.BF16.F32.PACK_AB R15, R34, R15 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*30a0*/                   LOP3.LUT R0, R18, 0x78, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*30b0*/                   STSM.16.M88.4 [R16], R12 ;
        /*30c0*/                   IMAD.SHL.U32 R0, R0, 0x2, RZ ;
        /*30d0*/                   LOP3.LUT R0, R17, R0, RZ, 0x3c, !PT ;
        /*30e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*30f0*/              @!P0 EXIT ;
        /*3100*/                   LDS.128 R8, [R0+UR6] ;
        // Commit valid rows and columns of the output tile.
        /*3110*/                   STG.E.128 desc[UR10][R6.64], R8 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 101
        /*3120*/                   EXIT ;
.L_x_2:
        /*3130*/                   BRA `(.L_x_2);
        /*3140*/                   NOP;
        /*3150*/                   NOP;
        /*3160*/                   NOP;
        /*3170*/                   NOP;
        /*3180*/                   NOP;
        /*3190*/                   NOP;
        /*31a0*/                   NOP;
        /*31b0*/                   NOP;
        /*31c0*/                   NOP;
        /*31d0*/                   NOP;
        /*31e0*/                   NOP;
        /*31f0*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
