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
// This base-head specialization has seven rows and omits the bias path.
//
// 7 x 2304 input, 32768 weight rows. Grid (1024, 1).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): X=*bfloat16, W=*int8, S=*float32, B=None,
// Y=*bfloat16, M=7, N=32768, K=2304, SX=2304, SW=2304, SY=32768, HAS_BIAS=False, BN=32, BK=512,
// MP=16
// Source SHA-256: 48c60000415fc7642d99b066ee4e0454b54004c9430d5924498c8229e94bb772
// Cubin SHA-256:  6ca30deb0ac3c116d1eeacd2cb07ceccb649198a1b0d54ee4af22911b6c02d2b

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
        /*0010*/                   S2R R54, SR_TID.X ;
	//## File "py/inkling_kernels/gemv_q8.py", line 81
        /*0020*/                   S2UR UR5, SR_CTAID.X ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0030*/                   LDCU UR4, c[0x0][0x3b0] ;
        /*0040*/                   LDCU.128 UR8, c[0x0][0x380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0050*/                   S2UR UR6, SR_CTAID.Y ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0060*/                   LDCU.128 UR12, c[0x0][0x3a0] ;
        /*0070*/                   LDCU.64 UR16, c[0x0][0x358] ;
        /*0080*/                   S2UR UR7, SR_CgaCtaId ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0090*/                   USHF.L.U32 UR5, UR5, 0x5, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*00a0*/                   UISETP.GT.AND UP0, UPT, UR14, 0x200, UPT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*00b0*/                   SHF.R.U32.HI R0, RZ, 0x5, R54.reuse ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*00c0*/                   IMAD.SHL.U32 R43, R54.reuse, 0x10, RZ ;
        /*00d0*/                   LOP3.LUT R55, R54.reuse, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*00e0*/                   USHF.L.U32 UR6, UR6, 0x4, URZ ;
        /*00f0*/                   SHF.R.S32.HI R40, RZ, 0x6, R54 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0100*/                   LOP3.LUT R58, R54, 0x60, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0110*/                   IMAD.SHL.U32 R3, R55.reuse, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0120*/                   SGXT.U32 R0, R0, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0130*/                   IMAD.SHL.U32 R55, R55, 0x8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0140*/                   SGXT R40, R40, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0150*/                   SHF.R.U32.HI R2, RZ, 0x1, R58 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0160*/                   LOP3.LUT R14, R0, UR5, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0170*/                   LOP3.LUT R56, R43, 0x1f0, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0180*/                   LOP3.LUT R40, R3, 0x420, R40, 0x78, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0190*/                   LOP3.LUT R43, R2, 0x7f0, R43, 0x78, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*01a0*/                   IMAD.WIDE R2, R14.reuse, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*01b0*/                   LOP3.LUT R6, R14, 0x4, RZ, 0xfc, !PT ;
        /*01c0*/                   LOP3.LUT R8, R14, 0x8, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*01d0*/                   IADD3 R0, P1, PT, R2, UR10, RZ ;
        /*01e0*/                   IMAD.WIDE R6, R6, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*01f0*/                   LOP3.LUT R4, R56, 0x200, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0200*/                   LOP3.LUT R10, R14, 0xc, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0210*/                   IMAD.WIDE R8, R8, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0220*/                   LOP3.LUT R12, R14, 0x10, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0230*/                   SHF.R.U32.HI R20, RZ, 0x6, R54 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0240*/                   IMAD.WIDE R10, R10, UR4, RZ ;
        /*0250*/                   IADD3.X R2, PT, PT, R3, UR11, RZ, P1, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0260*/                   ISETP.GE.AND P0, PT, R4, UR14, PT ;
        /*0270*/                   ISETP.GE.AND P5, PT, R12.reuse, UR13, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0280*/                   IMAD.WIDE R12, R12, UR4, RZ ;
        /*0290*/                   IADD3 R3, P1, PT, R6, UR10, RZ ;
        /*02a0*/                   IADD3 R4, P2, PT, R8, UR10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*02b0*/                   LOP3.LUT R18, R14, 0x1c, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*02c0*/                   SGXT.U32 R20, R20, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*02d0*/                   IADD3.X R6, PT, PT, R7, UR11, RZ, P1, !PT ;
        /*02e0*/                   IMAD.WIDE R18, R18, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*02f0*/                   LOP3.LUT R15, R14.reuse, 0x14, RZ, 0xfc, !PT ;
        /*0300*/                   LOP3.LUT R16, R14, 0x18, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0310*/                   IADD3.X R7, PT, PT, R9, UR11, RZ, P2, !PT ;
        /*0320*/                   IADD3 R5, P3, PT, R10, UR10, RZ ;
        /*0330*/                   IMAD.WIDE R16, R16, UR4, RZ ;
        /*0340*/                   IADD3 R9, P1, PT, R12, UR10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0350*/                   LOP3.LUT R20, R20, UR6, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0360*/                   ISETP.GE.AND P4, PT, R14, UR13, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0370*/                   IMAD.WIDE R14, R15, UR4, RZ ;
        /*0380*/                   IADD3.X R8, PT, PT, R11, UR11, RZ, P3, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0390*/                   UMOV UR4, 0x400 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*03a0*/                   IADD3.X R10, PT, PT, R13, UR11, RZ, P1, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*03b0*/                   ULEA UR7, UR7, UR4, 0x18 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*03c0*/                   LOP3.LUT R29, R20, 0x4, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*03d0*/                   IADD3 R13, P3, PT, R18, UR10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*03e0*/                   IMAD R18, R20.reuse, UR15, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*03f0*/                   LOP3.LUT R46, R20, 0x2, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0400*/                   IADD3 R11, P1, PT, R14, UR10, RZ ;
        /*0410*/                   IADD3 R12, P2, PT, R16, UR10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0420*/                   ISETP.GE.AND P6, PT, R20.reuse, UR12, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0430*/                   LOP3.LUT R37, R20.reuse, 0x6, RZ, 0xfc, !PT ;
        /*0440*/                   LOP3.LUT R30, R20.reuse, 0x8, RZ, 0xfc, !PT ;
        /*0450*/                   LOP3.LUT R39, R20.reuse, 0xa, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0460*/                   IMAD R21, R37, UR15, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0470*/                   LOP3.LUT R34, R20, 0xc, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0480*/                   IMAD R22, R30, UR15, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0490*/                   LOP3.LUT R38, R20, 0xe, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*04a0*/                   IMAD R20, R29, UR15, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*04b0*/                   IADD3.X R16, PT, PT, R19, UR11, RZ, P3, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*04c0*/                   IMAD R19, R46, UR15, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*04d0*/                   IADD3.X R14, PT, PT, R15, UR11, RZ, P1, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*04e0*/                   IMAD R23, R39, UR15, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*04f0*/                   IADD3.X R15, PT, PT, R17, UR11, RZ, P2, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0500*/                   IMAD R25, R38, UR15, RZ ;
        /*0510*/                   LEA R80, P2, R20, UR8, 0x1 ;
        /*0520*/                   IMAD R24, R34, UR15, RZ ;
        /*0530*/                   LEA R82, P3, R19, UR8, 0x1 ;
        /*0540*/                   LEA.HI.X.SX32 R81, R20, UR9, 0x1, P2 ;
        /*0550*/                   LEA.HI.X.SX32 R83, R19, UR9, 0x1, P3 ;
        /*0560*/                   LEA R74, P2, R23.reuse, UR8, 0x1 ;
        /*0570*/                   LEA R76, P3, R22.reuse, UR8, 0x1 ;
        /*0580*/                   LEA.HI.X.SX32 R75, R23, UR9, 0x1, P2 ;
        /*0590*/                   LEA.HI.X.SX32 R77, R22, UR9, 0x1, P3 ;
        /*05a0*/                   LEA R70, P2, R25.reuse, UR8, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*05b0*/                   ISETP.GE.AND P1, PT, R56, UR14, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*05c0*/                   LEA R72, P3, R24.reuse, UR8, 0x1 ;
        /*05d0*/                   LEA.HI.X.SX32 R71, R25, UR9, 0x1, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*05e0*/                   SEL R17, RZ, 0x10, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*05f0*/                   LEA.HI.X.SX32 R73, R24, UR9, 0x1, P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0600*/                   IADD3 R50, P2, PT, R56, R3, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0610*/                   LEA R84, P1, R18, UR8, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0620*/                   IADD3 R52, P3, PT, R56, R0, RZ ;
        /*0630*/                   IMAD.X R51, RZ, RZ, R6, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0640*/                   LEA.HI.X.SX32 R85, R18, UR9, 0x1, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0650*/                   IADD3 R18, P2, PT, R56.reuse, R5, RZ ;
        /*0660*/                   IMAD.X R53, RZ, RZ, R2, P3 ;
        /*0670*/                   IADD3 R48, P3, PT, R56, R4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0680*/                   LEA R78, P1, R21, UR8, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0690*/                   IMAD.X R19, RZ, RZ, R8, P2 ;
        /*06a0*/                   IADD3 R22, P2, PT, R56.reuse, R12, RZ ;
        /*06b0*/                   IMAD.X R49, RZ, RZ, R7, P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*06c0*/                   SEL R26, R17, RZ, !P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*06d0*/                   IADD3 R20, P3, PT, R56, R9, RZ ;
        /*06e0*/                   IMAD.X R23, RZ, RZ, R15, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*06f0*/                   LEA.HI.X.SX32 R79, R21, UR9, 0x1, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0700*/                   ISETP.NE.U32.AND P1, PT, R26, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0710*/                   IMAD.X R21, RZ, RZ, R10, P3 ;
        /*0720*/                   IADD3 R26, P2, PT, R56, R13, RZ ;
        /*0730*/                   IADD3 R24, P3, PT, R56, R11, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0740*/                   SEL R17, R17, RZ, !P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0750*/                   IMAD.X R27, RZ, RZ, R16, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0760*/                   LOP3.LUT R42, R43, 0x40, RZ, 0x3c, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0770*/                   IMAD.X R25, RZ, RZ, R14, P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0780*/                   ISETP.NE.U32.AND P2, PT, R17, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0790*/                   ISETP.GE.AND P3, PT, R55, UR14, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*07a0*/                   IADD3 R43, PT, PT, R43, UR7, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*07b0*/                   SEL R44, RZ, 0x10, P3 ;
        /*07c0*/                   P2R R63, PR, RZ, 0x20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*07d0*/              @!PT LDS RZ, [RZ] ;
        /*07e0*/              @!PT LDS RZ, [RZ] ;
        /*07f0*/              @!PT LDS RZ, [RZ] ;
        // Stage quantized weight data for the K tile with predicated global-to-shared copies.
        /*0800*/                   LDGSTS.E.BYPASS.128 [R43], desc[UR16][R52.64], P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0810*/                   ISETP.LT.AND P5, PT, RZ, UR14, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0820*/                   SEL R28, R44, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0830*/                   LDGSTS.E.BYPASS.128 [R43+0x1000], desc[UR16][R48.64], P1 ;
        /*0840*/                   IADD3 R57, PT, PT, R42, UR7, RZ ;
        /*0850*/                   SEL R17, RZ, 0x10, P0 ;
        /*0860*/                   LDGSTS.E.BYPASS.128 [R43+0x2000], desc[UR16][R20.64], P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0870*/                   SEL R28, R28, RZ, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0880*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0890*/                   LDGSTS.E.BYPASS.128 [R43+0x3000], desc[UR16][R22.64], P2 ;
        /*08a0*/                   SEL R45, R17, RZ, !P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*08b0*/                   ISETP.GE.AND P3, PT, R29, UR12, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*08c0*/                   LDGSTS.E.BYPASS.128 [R57+0x800], desc[UR16][R50.64], P1 ;
        /*08d0*/                   SEL R45, R45, RZ, P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*08e0*/                   ISETP.GE.AND P0, PT, R30, UR12, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*08f0*/                   LDGSTS.E.BYPASS.128 [R57+0x1800], desc[UR16][R18.64], P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0900*/                   ISETP.NE.U32.AND P1, PT, R28, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0910*/                   IMAD.WIDE.U32 R28, R55, 0x2, R84 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0920*/                   SEL R30, R44, RZ, !P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0930*/                   LDGSTS.E.BYPASS.128 [R57+0x2800], desc[UR16][R24.64], P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0940*/                   IADD3 R41, PT, PT, R40, UR7, RZ ;
        /*0950*/                   SEL R30, R30, RZ, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0960*/                   LDGSTS.E.BYPASS.128 [R57+0x3800], desc[UR16][R26.64], P2 ;
        /*0970*/                   P2R R60, PR, RZ, 0x8 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0980*/                   ISETP.GE.AND P3, PT, R46, UR12, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0990*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*09a0*/                   LOP3.LUT R40, R40, 0x40, RZ, 0x3c, !PT ;
        /*09b0*/                   P2R R61, PR, RZ, 0x8 ;
        /*09c0*/                   LDGSTS.E.BYPASS.128 [R41+0x8000], desc[UR16][R28.64], P1 ;
        /*09d0*/                   ISETP.NE.U32.AND P1, PT, R30, RZ, PT ;
        /*09e0*/                   SEL R30, R44, RZ, !P0 ;
        /*09f0*/                   IADD3 R59, PT, PT, R40, UR7, RZ ;
        /*0a00*/                   SEL R32, R30, RZ, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0a10*/                   IMAD.WIDE.U32 R30, R55.reuse, 0x2, R80 ;
        /*0a20*/                   P2R R62, PR, RZ, 0x40 ;
        /*0a30*/                   P2R R64, PR, RZ, 0x10 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0a40*/                   ISETP.GE.AND P4, PT, R38, UR12, PT ;
        /*0a50*/                   LDGSTS.E.BYPASS.128 [R41+0x9000], desc[UR16][R30.64], P1 ;
        /*0a60*/                   ISETP.NE.U32.AND P1, PT, R32, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0a70*/                   IMAD.WIDE.U32 R32, R55, 0x2, R76 ;
        /*0a80*/                   P2R R66, PR, RZ, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0a90*/                   ISETP.NE.U32.AND P0, PT, R45, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0aa0*/                   IADD3 R65, PT, PT, R55, 0x200, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0ab0*/                   LDGSTS.E.BYPASS.128 [R41+0xa000], desc[UR16][R32.64], P1 ;
        /*0ac0*/                   ISETP.GE.AND P1, PT, R34, UR12, PT ;
        /*0ad0*/                   SEL R34, R44, RZ, !P1 ;
        /*0ae0*/                   P2R R67, PR, RZ, 0x2 ;
        /*0af0*/                   SEL R36, R34, RZ, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0b00*/                   IMAD.WIDE.U32 R34, R55, 0x2, R72 ;
        /*0b10*/                   ISETP.NE.AND P1, PT, R60, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0b20*/                   ISETP.NE.U32.AND P2, PT, R36, RZ, PT ;
        /*0b30*/                   SEL R36, R44, RZ, !P3 ;
        /*0b40*/                   P2R R46, PR, RZ, 0x2 ;
        /*0b50*/                   SEL R36, R36, RZ, P5 ;
        /*0b60*/                   ISETP.NE.U32.AND P3, PT, R36, RZ, PT ;
        /*0b70*/                   LDGSTS.E.BYPASS.128 [R41+0xb000], desc[UR16][R34.64], P2 ;
        /*0b80*/                   ISETP.GE.AND P2, PT, R37, UR12, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0b90*/                   IMAD.WIDE.U32 R36, R55, 0x2, R82 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0ba0*/                   LDGSTS.E.BYPASS.128 [R59+0x8800], desc[UR16][R36.64], P3 ;
        /*0bb0*/                   ISETP.GE.AND P3, PT, R39, UR12, PT ;
        /*0bc0*/                   SEL R39, R44, RZ, !P2 ;
        /*0bd0*/                   SEL R39, R39, RZ, P5 ;
        /*0be0*/                   ISETP.NE.U32.AND P6, PT, R39, RZ, PT ;
        /*0bf0*/                   SEL R39, R44.reuse, RZ, !P3 ;
        /*0c00*/                   SEL R44, R44, RZ, !P4 ;
        /*0c10*/                   SEL R39, R39, RZ, P5 ;
        /*0c20*/                   SEL R44, R44, RZ, P5 ;
        /*0c30*/                   ISETP.NE.U32.AND P1, PT, R39, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0c40*/                   IMAD.WIDE.U32 R38, R55, 0x2, R78 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0c50*/                   LDGSTS.E.BYPASS.128 [R59+0x9800], desc[UR16][R38.64], P6 ;
        /*0c60*/                   ISETP.NE.U32.AND P6, PT, R44, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0c70*/                   IMAD.WIDE.U32 R44, R55, 0x2, R74 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0c80*/                   LDGSTS.E.BYPASS.128 [R59+0xa800], desc[UR16][R44.64], P1 ;
        /*0c90*/                   ISETP.NE.AND P1, PT, R46, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0ca0*/                   IMAD.WIDE.U32 R46, R55, 0x2, R70 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0cb0*/                   LDGSTS.E.BYPASS.128 [R59+0xb800], desc[UR16][R46.64], P6 ;
        /*0cc0*/                   ISETP.GE.AND P6, PT, R65, UR14, PT ;
        /*0cd0*/                   LDGDEPBAR ;
        /*0ce0*/                   SEL R65, RZ, 0x10, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0cf0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0d00*/                   ISETP.NE.AND P6, PT, R63, RZ, PT ;
        /*0d10*/                   SEL R17, R17, RZ, !P6 ;
        /*0d20*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0d30*/                   SEL R17, R17, RZ, P6 ;
        /*0d40*/                   ISETP.NE.AND P6, PT, R62, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0d50*/                   SEL R68, R65, RZ, !P6 ;
        /*0d60*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0d70*/                   SEL R68, R68, RZ, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0d80*/              @!PT LDS RZ, [RZ] ;
        /*0d90*/              @!PT LDS RZ, [RZ] ;
        /*0da0*/              @!PT LDS RZ, [RZ] ;
        /*0db0*/                   LDGSTS.E.BYPASS.128 [R43+0x4000], desc[UR16][R52.64+0x200], P0 ;
        /*0dc0*/                   ISETP.NE.U32.AND P6, PT, R17, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0dd0*/                   SEL R17, R65, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0de0*/                   LDGSTS.E.BYPASS.128 [R43+0x5000], desc[UR16][R48.64+0x200], P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0df0*/                   PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0e00*/                   SEL R17, R17, RZ, P1 ;
        /*0e10*/                   ISETP.NE.AND P1, PT, R67, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0e20*/                   LDGSTS.E.BYPASS.128 [R43+0x6000], desc[UR16][R20.64+0x200], P6 ;
        /*0e30*/                   LDGSTS.E.BYPASS.128 [R43+0x7000], desc[UR16][R22.64+0x200], P6 ;
        /*0e40*/                   LDGSTS.E.BYPASS.128 [R57+0x4800], desc[UR16][R50.64+0x200], P0 ;
        /*0e50*/                   LDGSTS.E.BYPASS.128 [R57+0x5800], desc[UR16][R18.64+0x200], P0 ;
        /*0e60*/                   ISETP.NE.AND P0, PT, R66, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0e70*/                   SEL R20, R65.reuse, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0e80*/                   LDGSTS.E.BYPASS.128 [R57+0x6800], desc[UR16][R24.64+0x200], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0e90*/                   SEL R48, R65, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*0ea0*/              @!P5 CS2R R22, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0eb0*/                   LDGSTS.E.BYPASS.128 [R57+0x7800], desc[UR16][R26.64+0x200], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0ec0*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0ed0*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0ee0*/                   SEL R48, R48, RZ, P6 ;
        /*0ef0*/                   ISETP.NE.U32.AND P6, PT, R68, RZ, PT ;
        /*0f00*/                   SEL R18, R65.reuse, RZ, !P2 ;
        /*0f10*/                   SEL R19, R65, RZ, !P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0f20*/                   LOP3.LUT R24, R54, 0x7, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0f30*/                   LDGSTS.E.BYPASS.128 [R41+0xc000], desc[UR16][R28.64+0x400], P6 ;
        /*0f40*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0f50*/                   SEL R20, R20, RZ, P6 ;
        /*0f60*/                   ISETP.NE.U32.AND P6, PT, R17, RZ, PT ;
        /*0f70*/                   LDGSTS.E.BYPASS.128 [R41+0xd000], desc[UR16][R30.64+0x400], P6 ;
        /*0f80*/                   ISETP.NE.AND P6, PT, R61, RZ, PT ;
        /*0f90*/                   SEL R17, R65.reuse, RZ, !P6 ;
        /*0fa0*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0fb0*/                   SEL R65, R65, RZ, !P4 ;
        /*0fc0*/                   SEL R17, R17, RZ, P6 ;
        /*0fd0*/                   ISETP.NE.U32.AND P6, PT, R48, RZ, PT ;
        /*0fe0*/                   LDGSTS.E.BYPASS.128 [R41+0xe000], desc[UR16][R32.64+0x400], P6 ;
        /*0ff0*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*1000*/                   SEL R18, R18, RZ, P6 ;
        /*1010*/                   ISETP.NE.U32.AND P6, PT, R20, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*1020*/              @!P5 CS2R R20, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1030*/                   LDGSTS.E.BYPASS.128 [R41+0xf000], desc[UR16][R34.64+0x400], P6 ;
        /*1040*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*1050*/                   SEL R19, R19, RZ, P6 ;
        /*1060*/                   ISETP.NE.U32.AND P6, PT, R17, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*1070*/              @!P5 IMAD.SHL.U32 R17, R54, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1080*/                   LDGSTS.E.BYPASS.128 [R59+0xc800], desc[UR16][R36.64+0x400], P6 ;
        /*1090*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*10a0*/                   SEL R65, R65, RZ, P6 ;
        /*10b0*/                   ISETP.NE.U32.AND P6, PT, R18, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*10c0*/              @!P5 IMAD.SHL.U32 R18, R54, 0x8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*10d0*/                   LDGSTS.E.BYPASS.128 [R59+0xd800], desc[UR16][R38.64+0x400], P6 ;
        /*10e0*/                   ISETP.NE.U32.AND P6, PT, R19, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*10f0*/              @!P5 IMAD.SHL.U32 R19, R24, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1100*/                   LDGSTS.E.BYPASS.128 [R59+0xe800], desc[UR16][R44.64+0x400], P6 ;
        /*1110*/                   ISETP.NE.U32.AND P6, PT, R65, RZ, PT ;
        /*1120*/                   LDGSTS.E.BYPASS.128 [R59+0xf800], desc[UR16][R46.64+0x400], P6 ;
        /*1130*/                   LDGDEPBAR ;
        /*1140*/              @!P5 BRA `(.L_x_0) ;
        /*1150*/                   IMAD.SHL.U32 R19, R24, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*1160*/                   IADD3 R33, PT, PT, R55, 0x400, RZ ;
        /*1170*/                   IMAD.SHL.U32 R17, R54, 0x2, RZ ;
        /*1180*/                   LOP3.LUT R32, R56, 0x400, RZ, 0xfc, !PT ;
        /*1190*/                   IMAD R58, R58, 0x80, R19 ;
        /*11a0*/                   CS2R R22, SRZ ;
        /*11b0*/                   IMAD.SHL.U32 R20, R54.reuse, 0x100, RZ ;
        /*11c0*/                   UIADD3 UR10, UPT, UPT, UR14, -0x400, URZ ;
        /*11d0*/                   IMAD.SHL.U32 R18, R54, 0x8, RZ ;
        /*11e0*/                   LOP3.LUT R39, R58, 0x30, R17, 0x78, !PT ;
        /*11f0*/                   UMOV UR4, URZ ;
        /*1200*/                   LOP3.LUT R37, R20, 0x1c00, RZ, 0xc0, !PT ;
        /*1210*/                   CS2R R20, SRZ ;
        /*1220*/                   UMOV UR8, 0x1 ;
        /*1230*/                   IMAD R39, R24, 0x200, R39 ;
        /*1240*/                   LOP3.LUT R37, R37, 0x78, R18, 0xf8, !PT ;
        /*1250*/                   UMOV UR9, 0xffffffff ;
        /*1260*/                   LOP3.LUT R36, R37.reuse, 0x20, RZ, 0x3c, !PT ;
        /*1270*/                   LOP3.LUT R35, R37.reuse, 0x40, RZ, 0x3c, !PT ;
        /*1280*/                   LOP3.LUT R34, R37, 0x60, RZ, 0x3c, !PT ;
        /*1290*/                   LOP3.LUT R38, R39, 0x40, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*12a0*/                   DEPBAR.LE SB0, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*12b0*/                   UIADD3 UR9, UPT, UPT, UR9, 0x1, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*12c0*/                   IMAD.MOV.U32 R65, RZ, RZ, 0x43 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*12d0*/                   IADD3 R68, PT, PT, R32, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*12e0*/                   UISETP.GE.AND UP0, UPT, UR4, UR10, UPT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*12f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*1300*/                   UISETP.GT.AND UP1, UPT, UR9, 0x1, UPT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*1310*/                   SHF.R.S32.HI R67, RZ, 0x1f, R68 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*1320*/                   UIADD3 UR8, UPT, UPT, UR8, 0x1, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*1330*/                   IADD3 R88, P5, PT, R68, R0, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*1340*/                   USEL UR9, UR9, URZ, !UP1 ;
        /*1350*/                   ISETP.NE.AND P6, PT, R64, RZ, PT ;
        /*1360*/                   UISETP.GT.AND UP1, UPT, UR8, 0x1, UPT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*1370*/                   ULEA UR11, UR9, UR7, 0xe ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*1380*/                   IMAD.X R89, R67, 0x1, R2, P5 ;
        /*1390*/                   IADD3 R86, P5, PT, R68, R4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*13a0*/                   USEL UR8, UR8, URZ, !UP1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*13b0*/                   IMAD.X R87, R67, 0x1, R7, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*13c0*/                   ISETP.GE.AND P5, PT, R68, UR14, PT ;
        /*13d0*/                   SEL R66, RZ, 0x10, P5 ;
        /*13e0*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*13f0*/                   LDSM.16.M88.4 R24, [R39+UR11] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*1400*/                   SEL R69, R66.reuse, RZ, !P6 ;
        /*1410*/                   ISETP.NE.AND P6, PT, R63, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1420*/                   LDS.64 R48, [R37+UR11+0x8000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*1430*/                   SEL R69, R69, RZ, P5 ;
        /*1440*/                   SEL R66, R66, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1450*/                   LDS.64 R50, [R37+UR11+0xa000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*1460*/                   PLOP3.LUT P6, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*1470*/                   ISETP.NE.U32.AND P5, PT, R69, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1480*/                   LDS.64 R44, [R36+UR11+0x8000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*1490*/                   SEL R66, R66, RZ, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*14a0*/                   LDS.64 R46, [R36+UR11+0xa000] ;
        /*14b0*/                   LDS.64 R56, [R37+UR11+0x8380] ;
        /*14c0*/                   LDS.64 R58, [R37+UR11+0xa380] ;
        /*14d0*/                   LDS.64 R54, [R36+UR11+0xa380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*14e0*/                   PRMT R30, R25, 0x4140, R65 ;
        /*14f0*/                   PRMT R28, R24, 0x4140, R65.reuse ;
        /*1500*/                   LOP3.LUT R53, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1510*/                   LOP3.LUT R52, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1520*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1530*/                   IMAD.MOV.U32 R28, RZ, RZ, R48 ;
        /*1540*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1550*/                   PRMT R25, R25, 0x4342, R65 ;
        /*1560*/                   HADD2.BF16_V2 R52, R52, -R29 ;
        /*1570*/                   IMAD.MOV.U32 R29, RZ, RZ, R50 ;
        /*1580*/                   HADD2.BF16_V2 R53, R53, -R30 ;
        /*1590*/                   IMAD.MOV.U32 R30, RZ, RZ, R44 ;
        /*15a0*/                   PRMT R24, R24, 0x4342, R65 ;
        /*15b0*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        // Multiply BF16 fragments and accumulate into FP32. This is the inner projection.
        /*15c0*/                   HMMA.16816.F32.BF16 R28, R28, R52, R20 ;
        /*15d0*/                   LOP3.LUT R22, R25.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*15e0*/                   IMAD.MOV.U32 R23, RZ, RZ, R47 ;
        /*15f0*/                   LOP3.LUT R20, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1600*/                   LDS.64 R46, [R34+UR11+0xa000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1610*/                   LOP3.LUT R21, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1620*/                   LOP3.LUT R25, R25, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1630*/                   HADD2.BF16_V2 R24, R20, -R21 ;
        /*1640*/                   IMAD.MOV.U32 R20, RZ, RZ, R49 ;
        /*1650*/                   HADD2.BF16_V2 R25, R22, -R25 ;
        /*1660*/                   IMAD.MOV.U32 R21, RZ, RZ, R51 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1670*/                   LDS.64 R48, [R35+UR11+0xa000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1680*/                   IMAD.MOV.U32 R22, RZ, RZ, R45 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1690*/                   LDS.64 R44, [R34+UR11+0x8000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*16a0*/                   HMMA.16816.F32.BF16 R28, R20, R24, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*16b0*/                   LDS.64 R24, [R35+UR11+0x8000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*16c0*/                   PRMT R20, R26.reuse, 0x4140, R65.reuse ;
        /*16d0*/                   PRMT R26, R26, 0x4342, R65 ;
        /*16e0*/                   LOP3.LUT R50, R20, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*16f0*/                   LOP3.LUT R21, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1700*/                   PRMT R20, R27, 0x4140, R65 ;
        /*1710*/                   HADD2.BF16_V2 R50, R50, -R21 ;
        /*1720*/                   LOP3.LUT R51, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1730*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1740*/                   HADD2.BF16_V2 R51, R51, -R20 ;
        /*1750*/                   IMAD.MOV.U32 R23, RZ, RZ, R46 ;
        /*1760*/                   IMAD.MOV.U32 R21, RZ, RZ, R48 ;
        /*1770*/                   IMAD.MOV.U32 R22, RZ, RZ, R44 ;
        /*1780*/                   IMAD.MOV.U32 R20, RZ, RZ, R24 ;
        /*1790*/                   PRMT R24, R27, 0x4342, R65 ;
        /*17a0*/                   LOP3.LUT R27, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*17b0*/                   HMMA.16816.F32.BF16 R28, R20, R50, R28 ;
        /*17c0*/                   LOP3.LUT R51, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*17d0*/                   LDSM.16.M88.4 R20, [R38+UR11] ;
        /*17e0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*17f0*/                   LOP3.LUT R50, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1800*/                   IMAD.MOV.U32 R26, RZ, RZ, R45 ;
        /*1810*/                   HADD2.BF16_V2 R51, R51, -R24 ;
        /*1820*/                   IMAD.MOV.U32 R24, RZ, RZ, R25 ;
        /*1830*/                   HADD2.BF16_V2 R50, R50, -R27 ;
        /*1840*/                   IMAD.MOV.U32 R25, RZ, RZ, R49 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1850*/                   LDS.64 R44, [R36+UR11+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1860*/                   IMAD.MOV.U32 R27, RZ, RZ, R47 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1870*/                   LDS.64 R48, [R37+UR11+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1880*/                   HMMA.16816.F32.BF16 R24, R24, R50, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1890*/                   LDS.64 R50, [R37+UR11+0xa080] ;
        /*18a0*/                   LDS.64 R46, [R36+UR11+0xa080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*18b0*/                   PRMT R30, R21, 0x4140, R65 ;
        /*18c0*/                   PRMT R28, R20, 0x4140, R65.reuse ;
        /*18d0*/                   LOP3.LUT R53, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*18e0*/                   LOP3.LUT R52, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*18f0*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1900*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1910*/                   PRMT R20, R20, 0x4342, R65 ;
        /*1920*/                   HADD2.BF16_V2 R52, R52, -R29 ;
        /*1930*/                   IMAD.MOV.U32 R28, RZ, RZ, R48 ;
        /*1940*/                   HADD2.BF16_V2 R53, R53, -R30 ;
        /*1950*/                   IMAD.MOV.U32 R30, RZ, RZ, R44 ;
        /*1960*/                   IMAD.MOV.U32 R29, RZ, RZ, R50 ;
        /*1970*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        /*1980*/                   HMMA.16816.F32.BF16 R24, R28, R52, R24 ;
        /*1990*/                   PRMT R28, R21, 0x4342, R65 ;
        /*19a0*/                   IMAD.MOV.U32 R30, RZ, RZ, R45 ;
        /*19b0*/                   LOP3.LUT R21, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*19c0*/                   IMAD.MOV.U32 R31, RZ, RZ, R47 ;
        /*19d0*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*19e0*/                   LDS.64 R44, [R34+UR11+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*19f0*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1a00*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1a10*/                   HADD2.BF16_V2 R20, R21, -R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1a20*/                   LDS.64 R46, [R34+UR11+0xa080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1a30*/                   HADD2.BF16_V2 R21, R29, -R28 ;
        /*1a40*/                   IMAD.MOV.U32 R28, RZ, RZ, R49 ;
        /*1a50*/                   IMAD.MOV.U32 R29, RZ, RZ, R51 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1a60*/                   LDS.64 R48, [R35+UR11+0xa080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1a70*/                   HMMA.16816.F32.BF16 R28, R28, R20, R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1a80*/                   LDS.64 R20, [R35+UR11+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1a90*/                   PRMT R24, R22, 0x4140, R65 ;
        /*1aa0*/                   PRMT R22, R22, 0x4342, R65.reuse ;
        /*1ab0*/                   LOP3.LUT R50, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1ac0*/                   LOP3.LUT R25, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ad0*/                   PRMT R24, R23, 0x4140, R65 ;
        /*1ae0*/                   HADD2.BF16_V2 R50, R50, -R25 ;
        /*1af0*/                   LOP3.LUT R51, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1b00*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b10*/                   HADD2.BF16_V2 R51, R51, -R24 ;
        /*1b20*/                   IMAD.MOV.U32 R26, RZ, RZ, R44 ;
        /*1b30*/                   IMAD.MOV.U32 R27, RZ, RZ, R46 ;
        /*1b40*/                   IMAD.MOV.U32 R25, RZ, RZ, R48 ;
        /*1b50*/                   IMAD.MOV.U32 R24, RZ, RZ, R20 ;
        /*1b60*/                   PRMT R20, R23, 0x4342, R65 ;
        /*1b70*/                   LOP3.LUT R23, R22, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b80*/                   HMMA.16816.F32.BF16 R28, R24, R50, R28 ;
        /*1b90*/                   LOP3.LUT R51, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1ba0*/                   LDSM.16.M88.4 R24, [R39+UR11+0x80] ;
        /*1bb0*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1bc0*/                   LOP3.LUT R50, R22, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1bd0*/                   IMAD.MOV.U32 R22, RZ, RZ, R45 ;
        /*1be0*/                   HADD2.BF16_V2 R51, R51, -R20 ;
        /*1bf0*/                   IMAD.MOV.U32 R20, RZ, RZ, R21 ;
        /*1c00*/                   HADD2.BF16_V2 R50, R50, -R23 ;
        /*1c10*/                   IMAD.MOV.U32 R21, RZ, RZ, R49 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1c20*/                   LDS.64 R44, [R36+UR11+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1c30*/                   IMAD.MOV.U32 R23, RZ, RZ, R47 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1c40*/                   LDS.64 R48, [R37+UR11+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1c50*/                   HMMA.16816.F32.BF16 R20, R20, R50, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1c60*/                   LDS.64 R50, [R37+UR11+0xa100] ;
        /*1c70*/                   LDS.64 R46, [R36+UR11+0xa100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1c80*/                   PRMT R30, R25, 0x4140, R65 ;
        /*1c90*/                   PRMT R28, R24, 0x4140, R65.reuse ;
        /*1ca0*/                   LOP3.LUT R53, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1cb0*/                   LOP3.LUT R52, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1cc0*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1cd0*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ce0*/                   PRMT R24, R24, 0x4342, R65 ;
        /*1cf0*/                   HADD2.BF16_V2 R52, R52, -R29 ;
        /*1d00*/                   IMAD.MOV.U32 R28, RZ, RZ, R48 ;
        /*1d10*/                   HADD2.BF16_V2 R53, R53, -R30 ;
        /*1d20*/                   IMAD.MOV.U32 R30, RZ, RZ, R44 ;
        /*1d30*/                   IMAD.MOV.U32 R29, RZ, RZ, R50 ;
        /*1d40*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        /*1d50*/                   HMMA.16816.F32.BF16 R20, R28, R52, R20 ;
        /*1d60*/                   PRMT R28, R25, 0x4342, R65 ;
        /*1d70*/                   IMAD.MOV.U32 R30, RZ, RZ, R45 ;
        /*1d80*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1d90*/                   IMAD.MOV.U32 R31, RZ, RZ, R47 ;
        /*1da0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1db0*/                   LDS.64 R44, [R34+UR11+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1dc0*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1dd0*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1de0*/                   HADD2.BF16_V2 R24, R25, -R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1df0*/                   LDS.64 R46, [R34+UR11+0xa100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1e00*/                   HADD2.BF16_V2 R25, R29, -R28 ;
        /*1e10*/                   IMAD.MOV.U32 R28, RZ, RZ, R49 ;
        /*1e20*/                   IMAD.MOV.U32 R29, RZ, RZ, R51 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1e30*/                   LDS.64 R48, [R35+UR11+0xa100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1e40*/                   HMMA.16816.F32.BF16 R28, R28, R24, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1e50*/                   LDS.64 R24, [R35+UR11+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1e60*/                   PRMT R20, R26, 0x4140, R65 ;
        /*1e70*/                   PRMT R26, R26, 0x4342, R65.reuse ;
        /*1e80*/                   LOP3.LUT R50, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1e90*/                   LOP3.LUT R21, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ea0*/                   PRMT R20, R27, 0x4140, R65 ;
        /*1eb0*/                   HADD2.BF16_V2 R50, R50, -R21 ;
        /*1ec0*/                   LOP3.LUT R51, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1ed0*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ee0*/                   HADD2.BF16_V2 R51, R51, -R20 ;
        /*1ef0*/                   IMAD.MOV.U32 R22, RZ, RZ, R44 ;
        /*1f00*/                   IMAD.MOV.U32 R23, RZ, RZ, R46 ;
        /*1f10*/                   IMAD.MOV.U32 R21, RZ, RZ, R48 ;
        /*1f20*/                   IMAD.MOV.U32 R20, RZ, RZ, R24 ;
        /*1f30*/                   PRMT R24, R27, 0x4342, R65 ;
        /*1f40*/                   LOP3.LUT R27, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1f50*/                   HMMA.16816.F32.BF16 R28, R20, R50, R28 ;
        /*1f60*/                   LOP3.LUT R51, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f70*/                   LDSM.16.M88.4 R20, [R38+UR11+0x80] ;
        /*1f80*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1f90*/                   LOP3.LUT R50, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1fa0*/                   IMAD.MOV.U32 R26, RZ, RZ, R45 ;
        /*1fb0*/                   HADD2.BF16_V2 R51, R51, -R24 ;
        /*1fc0*/                   IMAD.MOV.U32 R24, RZ, RZ, R25 ;
        /*1fd0*/                   HADD2.BF16_V2 R50, R50, -R27 ;
        /*1fe0*/                   IMAD.MOV.U32 R25, RZ, RZ, R49 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1ff0*/                   LDS.64 R44, [R36+UR11+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2000*/                   IMAD.MOV.U32 R27, RZ, RZ, R47 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2010*/                   LDS.64 R48, [R37+UR11+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2020*/                   HMMA.16816.F32.BF16 R24, R24, R50, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2030*/                   LDS.64 R50, [R37+UR11+0xa180] ;
        /*2040*/                   LDS.64 R46, [R36+UR11+0xa180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2050*/                   PRMT R30, R21, 0x4140, R65 ;
        /*2060*/                   PRMT R28, R20, 0x4140, R65.reuse ;
        /*2070*/                   LOP3.LUT R53, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2080*/                   LOP3.LUT R52, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2090*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*20a0*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*20b0*/                   PRMT R20, R20, 0x4342, R65 ;
        /*20c0*/                   HADD2.BF16_V2 R52, R52, -R29 ;
        /*20d0*/                   IMAD.MOV.U32 R28, RZ, RZ, R48 ;
        /*20e0*/                   HADD2.BF16_V2 R53, R53, -R30 ;
        /*20f0*/                   IMAD.MOV.U32 R30, RZ, RZ, R44 ;
        /*2100*/                   IMAD.MOV.U32 R29, RZ, RZ, R50 ;
        /*2110*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        /*2120*/                   HMMA.16816.F32.BF16 R24, R28, R52, R24 ;
        /*2130*/                   PRMT R28, R21, 0x4342, R65 ;
        /*2140*/                   IMAD.MOV.U32 R30, RZ, RZ, R45 ;
        /*2150*/                   LOP3.LUT R21, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2160*/                   IMAD.MOV.U32 R31, RZ, RZ, R47 ;
        /*2170*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2180*/                   LDS.64 R44, [R34+UR11+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2190*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*21a0*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*21b0*/                   HADD2.BF16_V2 R20, R21, -R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*21c0*/                   LDS.64 R46, [R34+UR11+0xa180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*21d0*/                   HADD2.BF16_V2 R21, R29, -R28 ;
        /*21e0*/                   IMAD.MOV.U32 R28, RZ, RZ, R49 ;
        /*21f0*/                   IMAD.MOV.U32 R29, RZ, RZ, R51 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2200*/                   LDS.64 R48, [R35+UR11+0xa180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2210*/                   HMMA.16816.F32.BF16 R28, R28, R20, R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2220*/                   LDS.64 R20, [R35+UR11+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2230*/                   PRMT R24, R22, 0x4140, R65 ;
        /*2240*/                   PRMT R22, R22, 0x4342, R65.reuse ;
        /*2250*/                   LOP3.LUT R50, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2260*/                   LOP3.LUT R25, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2270*/                   PRMT R24, R23, 0x4140, R65 ;
        /*2280*/                   HADD2.BF16_V2 R50, R50, -R25 ;
        /*2290*/                   LOP3.LUT R51, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*22a0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*22b0*/                   HADD2.BF16_V2 R51, R51, -R24 ;
        /*22c0*/                   IMAD.MOV.U32 R26, RZ, RZ, R44 ;
        /*22d0*/                   IMAD.MOV.U32 R27, RZ, RZ, R46 ;
        /*22e0*/                   IMAD.MOV.U32 R25, RZ, RZ, R48 ;
        /*22f0*/                   IMAD.MOV.U32 R24, RZ, RZ, R20 ;
        /*2300*/                   PRMT R20, R23, 0x4342, R65 ;
        /*2310*/                   LOP3.LUT R23, R22, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2320*/                   HMMA.16816.F32.BF16 R28, R24, R50, R28 ;
        /*2330*/                   LOP3.LUT R51, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2340*/                   LDSM.16.M88.4 R24, [R39+UR11+0x100] ;
        /*2350*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2360*/                   LOP3.LUT R50, R22, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2370*/                   IMAD.MOV.U32 R22, RZ, RZ, R45 ;
        /*2380*/                   HADD2.BF16_V2 R51, R51, -R20 ;
        /*2390*/                   IMAD.MOV.U32 R20, RZ, RZ, R21 ;
        /*23a0*/                   HADD2.BF16_V2 R50, R50, -R23 ;
        /*23b0*/                   IMAD.MOV.U32 R21, RZ, RZ, R49 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*23c0*/                   LDS.64 R44, [R36+UR11+0x8200] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*23d0*/                   IMAD.MOV.U32 R23, RZ, RZ, R47 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*23e0*/                   LDS.64 R48, [R37+UR11+0x8200] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*23f0*/                   HMMA.16816.F32.BF16 R20, R20, R50, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2400*/                   LDS.64 R50, [R37+UR11+0xa200] ;
        /*2410*/                   LDS.64 R46, [R36+UR11+0xa200] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2420*/                   PRMT R30, R25, 0x4140, R65 ;
        /*2430*/                   PRMT R28, R24, 0x4140, R65.reuse ;
        /*2440*/                   LOP3.LUT R53, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2450*/                   LOP3.LUT R52, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2460*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2470*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2480*/                   PRMT R24, R24, 0x4342, R65 ;
        /*2490*/                   HADD2.BF16_V2 R52, R52, -R29 ;
        /*24a0*/                   IMAD.MOV.U32 R28, RZ, RZ, R48 ;
        /*24b0*/                   HADD2.BF16_V2 R53, R53, -R30 ;
        /*24c0*/                   IMAD.MOV.U32 R30, RZ, RZ, R44 ;
        /*24d0*/                   IMAD.MOV.U32 R29, RZ, RZ, R50 ;
        /*24e0*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        /*24f0*/                   HMMA.16816.F32.BF16 R20, R28, R52, R20 ;
        /*2500*/                   PRMT R28, R25, 0x4342, R65 ;
        /*2510*/                   IMAD.MOV.U32 R30, RZ, RZ, R45 ;
        /*2520*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2530*/                   IMAD.MOV.U32 R31, RZ, RZ, R47 ;
        /*2540*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2550*/                   LDS.64 R44, [R34+UR11+0x8200] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2560*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2570*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2580*/                   HADD2.BF16_V2 R24, R25, -R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2590*/                   LDS.64 R46, [R34+UR11+0xa200] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*25a0*/                   HADD2.BF16_V2 R25, R29, -R28 ;
        /*25b0*/                   IMAD.MOV.U32 R28, RZ, RZ, R49 ;
        /*25c0*/                   IMAD.MOV.U32 R29, RZ, RZ, R51 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*25d0*/                   LDS.64 R48, [R35+UR11+0xa200] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*25e0*/                   HMMA.16816.F32.BF16 R28, R28, R24, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*25f0*/                   LDS.64 R24, [R35+UR11+0x8200] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2600*/                   PRMT R20, R26, 0x4140, R65 ;
        /*2610*/                   PRMT R26, R26, 0x4342, R65.reuse ;
        /*2620*/                   LOP3.LUT R50, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2630*/                   LOP3.LUT R21, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2640*/                   PRMT R20, R27, 0x4140, R65 ;
        /*2650*/                   HADD2.BF16_V2 R50, R50, -R21 ;
        /*2660*/                   LOP3.LUT R51, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2670*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2680*/                   HADD2.BF16_V2 R51, R51, -R20 ;
        /*2690*/                   IMAD.MOV.U32 R22, RZ, RZ, R44 ;
        /*26a0*/                   IMAD.MOV.U32 R23, RZ, RZ, R46 ;
        /*26b0*/                   IMAD.MOV.U32 R21, RZ, RZ, R48 ;
        /*26c0*/                   IMAD.MOV.U32 R20, RZ, RZ, R24 ;
        /*26d0*/                   PRMT R24, R27, 0x4342, R65 ;
        /*26e0*/                   LOP3.LUT R27, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*26f0*/                   HMMA.16816.F32.BF16 R28, R20, R50, R28 ;
        /*2700*/                   LOP3.LUT R51, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2710*/                   LDSM.16.M88.4 R20, [R38+UR11+0x100] ;
        /*2720*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2730*/                   LOP3.LUT R50, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2740*/                   IMAD.MOV.U32 R26, RZ, RZ, R45 ;
        /*2750*/                   HADD2.BF16_V2 R51, R51, -R24 ;
        /*2760*/                   IMAD.MOV.U32 R24, RZ, RZ, R25 ;
        /*2770*/                   HADD2.BF16_V2 R50, R50, -R27 ;
        /*2780*/                   IMAD.MOV.U32 R25, RZ, RZ, R49 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2790*/                   LDS.64 R44, [R36+UR11+0x8280] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*27a0*/                   IMAD.MOV.U32 R27, RZ, RZ, R47 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*27b0*/                   LDS.64 R48, [R37+UR11+0x8280] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*27c0*/                   HMMA.16816.F32.BF16 R24, R24, R50, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*27d0*/                   LDS.64 R50, [R37+UR11+0xa280] ;
        /*27e0*/                   LDS.64 R46, [R36+UR11+0xa280] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*27f0*/                   PRMT R30, R21, 0x4140, R65 ;
        /*2800*/                   PRMT R28, R20, 0x4140, R65.reuse ;
        /*2810*/                   LOP3.LUT R53, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2820*/                   LOP3.LUT R52, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2830*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2840*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2850*/                   PRMT R20, R20, 0x4342, R65 ;
        /*2860*/                   HADD2.BF16_V2 R52, R52, -R29 ;
        /*2870*/                   IMAD.MOV.U32 R28, RZ, RZ, R48 ;
        /*2880*/                   HADD2.BF16_V2 R53, R53, -R30 ;
        /*2890*/                   IMAD.MOV.U32 R30, RZ, RZ, R44 ;
        /*28a0*/                   IMAD.MOV.U32 R29, RZ, RZ, R50 ;
        /*28b0*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        /*28c0*/                   HMMA.16816.F32.BF16 R24, R28, R52, R24 ;
        /*28d0*/                   PRMT R28, R21, 0x4342, R65 ;
        /*28e0*/                   IMAD.MOV.U32 R30, RZ, RZ, R45 ;
        /*28f0*/                   LOP3.LUT R21, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2900*/                   IMAD.MOV.U32 R31, RZ, RZ, R47 ;
        /*2910*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2920*/                   LDS.64 R44, [R34+UR11+0x8280] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2930*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2940*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2950*/                   HADD2.BF16_V2 R20, R21, -R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2960*/                   LDS.64 R46, [R34+UR11+0xa280] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2970*/                   HADD2.BF16_V2 R21, R29, -R28 ;
        /*2980*/                   IMAD.MOV.U32 R28, RZ, RZ, R49 ;
        /*2990*/                   IMAD.MOV.U32 R29, RZ, RZ, R51 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*29a0*/                   LDS.64 R48, [R35+UR11+0xa280] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*29b0*/                   HMMA.16816.F32.BF16 R28, R28, R20, R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*29c0*/                   LDS.64 R20, [R35+UR11+0x8280] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*29d0*/                   PRMT R24, R22, 0x4140, R65 ;
        /*29e0*/                   PRMT R22, R22, 0x4342, R65.reuse ;
        /*29f0*/                   LOP3.LUT R50, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2a00*/                   LOP3.LUT R25, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2a10*/                   PRMT R24, R23, 0x4140, R65 ;
        /*2a20*/                   HADD2.BF16_V2 R50, R50, -R25 ;
        /*2a30*/                   LOP3.LUT R51, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2a40*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2a50*/                   HADD2.BF16_V2 R51, R51, -R24 ;
        /*2a60*/                   IMAD.MOV.U32 R26, RZ, RZ, R44 ;
        /*2a70*/                   IMAD.MOV.U32 R27, RZ, RZ, R46 ;
        /*2a80*/                   IMAD.MOV.U32 R25, RZ, RZ, R48 ;
        /*2a90*/                   IMAD.MOV.U32 R24, RZ, RZ, R20 ;
        /*2aa0*/                   PRMT R20, R23, 0x4342, R65 ;
        /*2ab0*/                   LOP3.LUT R23, R22, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2ac0*/                   HMMA.16816.F32.BF16 R28, R24, R50, R28 ;
        /*2ad0*/                   LOP3.LUT R51, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2ae0*/                   LDSM.16.M88.4 R24, [R39+UR11+0x180] ;
        /*2af0*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2b00*/                   LOP3.LUT R50, R22, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2b10*/                   IMAD.MOV.U32 R22, RZ, RZ, R45 ;
        /*2b20*/                   HADD2.BF16_V2 R51, R51, -R20 ;
        /*2b30*/                   IMAD.MOV.U32 R20, RZ, RZ, R21 ;
        /*2b40*/                   HADD2.BF16_V2 R50, R50, -R23 ;
        /*2b50*/                   IMAD.MOV.U32 R21, RZ, RZ, R49 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2b60*/                   LDS.64 R44, [R36+UR11+0x8300] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2b70*/                   IMAD.MOV.U32 R23, RZ, RZ, R47 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2b80*/                   LDS.64 R48, [R37+UR11+0x8300] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2b90*/                   HMMA.16816.F32.BF16 R20, R20, R50, R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2ba0*/                   LDS.64 R50, [R37+UR11+0xa300] ;
        /*2bb0*/                   LDS.64 R46, [R36+UR11+0xa300] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2bc0*/                   PRMT R30, R25, 0x4140, R65 ;
        /*2bd0*/                   PRMT R28, R24, 0x4140, R65.reuse ;
        /*2be0*/                   LOP3.LUT R53, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2bf0*/                   LOP3.LUT R52, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2c00*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2c10*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2c20*/                   PRMT R24, R24, 0x4342, R65 ;
        /*2c30*/                   HADD2.BF16_V2 R52, R52, -R29 ;
        /*2c40*/                   IMAD.MOV.U32 R28, RZ, RZ, R48 ;
        /*2c50*/                   HADD2.BF16_V2 R53, R53, -R30 ;
        /*2c60*/                   IMAD.MOV.U32 R30, RZ, RZ, R44 ;
        /*2c70*/                   IMAD.MOV.U32 R29, RZ, RZ, R50 ;
        /*2c80*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        /*2c90*/                   HMMA.16816.F32.BF16 R20, R28, R52, R20 ;
        /*2ca0*/                   PRMT R28, R25, 0x4342, R65 ;
        /*2cb0*/                   IMAD.MOV.U32 R30, RZ, RZ, R45 ;
        /*2cc0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2cd0*/                   IMAD.MOV.U32 R31, RZ, RZ, R47 ;
        /*2ce0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2cf0*/                   LDS.64 R44, [R34+UR11+0x8300] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2d00*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2d10*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2d20*/                   HADD2.BF16_V2 R24, R25, -R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2d30*/                   LDS.64 R46, [R34+UR11+0xa300] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2d40*/                   HADD2.BF16_V2 R25, R29, -R28 ;
        /*2d50*/                   IMAD.MOV.U32 R28, RZ, RZ, R49 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2d60*/                   LDS.64 R52, [R36+UR11+0x8380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2d70*/                   IMAD.MOV.U32 R29, RZ, RZ, R51 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2d80*/                   LDS.64 R48, [R35+UR11+0xa300] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2d90*/                   HMMA.16816.F32.BF16 R28, R28, R24, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2da0*/                   LDS.64 R24, [R35+UR11+0x8300] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2db0*/                   PRMT R20, R26.reuse, 0x4140, R65.reuse ;
        /*2dc0*/                   PRMT R26, R26, 0x4342, R65 ;
        /*2dd0*/                   LOP3.LUT R50, R20, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2de0*/                   LOP3.LUT R21, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2df0*/                   PRMT R20, R27, 0x4140, R65 ;
        /*2e00*/                   HADD2.BF16_V2 R50, R50, -R21 ;
        /*2e10*/                   LOP3.LUT R51, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2e20*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2e30*/                   HADD2.BF16_V2 R51, R51, -R20 ;
        /*2e40*/                   IMAD.MOV.U32 R22, RZ, RZ, R44 ;
        /*2e50*/                   IMAD.MOV.U32 R23, RZ, RZ, R46 ;
        /*2e60*/                   IMAD.MOV.U32 R21, RZ, RZ, R48 ;
        /*2e70*/                   IMAD.MOV.U32 R20, RZ, RZ, R24 ;
        /*2e80*/                   PRMT R24, R27, 0x4342, R65 ;
        /*2e90*/                   LOP3.LUT R27, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2ea0*/                   HMMA.16816.F32.BF16 R28, R20, R50, R28 ;
        /*2eb0*/                   LDSM.16.M88.4 R20, [R38+UR11+0x180] ;
        /*2ec0*/                   LOP3.LUT R51, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2ed0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2ee0*/                   LOP3.LUT R50, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2ef0*/                   IMAD.MOV.U32 R26, RZ, RZ, R45 ;
        /*2f00*/                   HADD2.BF16_V2 R51, R51, -R24 ;
        /*2f10*/                   IMAD.MOV.U32 R24, RZ, RZ, R25 ;
        /*2f20*/                   HADD2.BF16_V2 R50, R50, -R27 ;
        /*2f30*/                   IMAD.MOV.U32 R25, RZ, RZ, R49 ;
        /*2f40*/                   IMAD.MOV.U32 R27, RZ, RZ, R47 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2f50*/                   LDS.64 R48, [R35+UR11+0x8380] ;
        /*2f60*/                   LDS.64 R46, [R34+UR11+0xa380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2f70*/                   HMMA.16816.F32.BF16 R24, R24, R50, R28 ;
        /*2f80*/                   IMAD.MOV.U32 R31, RZ, RZ, R54 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2f90*/                   LDS.64 R50, [R35+UR11+0xa380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2fa0*/                   PRMT R30, R21, 0x4140, R65 ;
        /*2fb0*/                   PRMT R28, R20, 0x4140, R65.reuse ;
        /*2fc0*/                   LOP3.LUT R45, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2fd0*/                   LOP3.LUT R44, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2fe0*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2ff0*/                   IMAD.MOV.U32 R28, RZ, RZ, R56 ;
        /*3000*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*3010*/                   PRMT R21, R21, 0x4342, R65 ;
        /*3020*/                   HADD2.BF16_V2 R44, R44, -R29 ;
        /*3030*/                   IMAD.MOV.U32 R29, RZ, RZ, R58 ;
        /*3040*/                   HADD2.BF16_V2 R45, R45, -R30 ;
        /*3050*/                   IMAD.MOV.U32 R30, RZ, RZ, R52 ;
        /*3060*/                   PRMT R20, R20, 0x4342, R65 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*3070*/                   IMAD.U32 R52, RZ, RZ, UR8 ;
        /*3080*/                   IMAD R54, R52, 0x4000, R43 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*3090*/                   HMMA.16816.F32.BF16 R24, R28, R44, R24 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*30a0*/                   IADD3 R30, P6, PT, R68, R3, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*30b0*/                   LDS.64 R44, [R34+UR11+0x8380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*30c0*/                   ULEA UR11, UR8, UR7, 0xe ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*30d0*/                   IMAD.X R31, R67, 0x1, R6, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*30e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*30f0*/                   IADD3 R92, P6, PT, R68, R9, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*3100*/                   IADD3 R56, PT, PT, R42, UR11, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*3110*/                   IMAD.X R93, R67, 0x1, R10, P6 ;
        /*3120*/                   IADD3 R90, P6, PT, R68, R12, RZ ;
        /*3130*/                   IMAD.X R91, R67, 0x1, R15, P6 ;
        /*3140*/                   IADD3 R28, P6, PT, R68, R5, RZ ;
        /*3150*/                   IMAD.X R29, R67, 0x1, R8, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*3160*/                   ISETP.NE.U32.AND P6, PT, R66, RZ, PT ;
        /*3170*/              @!PT LDS RZ, [RZ] ;
        /*3180*/              @!PT LDS RZ, [RZ] ;
        /*3190*/              @!PT LDS RZ, [RZ] ;
        /*31a0*/                   LDGSTS.E.BYPASS.128 [R54], desc[UR16][R88.64], P5 ;
        /*31b0*/                   LDGSTS.E.BYPASS.128 [R54+0x1000], desc[UR16][R86.64], P5 ;
        /*31c0*/                   LDGSTS.E.BYPASS.128 [R54+0x2000], desc[UR16][R92.64], P6 ;
        /*31d0*/                   LDGSTS.E.BYPASS.128 [R54+0x3000], desc[UR16][R90.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*31e0*/                   IADD3 R89, PT, PT, R33, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*31f0*/                   UIADD3 UR4, UPT, UPT, UR4, 0x200, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*3200*/                   LDGSTS.E.BYPASS.128 [R56+0x800], desc[UR16][R30.64], P5 ;
        /*3210*/                   LDGSTS.E.BYPASS.128 [R56+0x1800], desc[UR16][R28.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*3220*/                   IADD3 R86, P5, PT, R68, R11, RZ ;
        /*3230*/                   IMAD.X R87, R67, 0x1, R14, P5 ;
        /*3240*/                   IADD3 R68, P5, PT, R68, R13, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*3250*/                   LDGSTS.E.BYPASS.128 [R56+0x2800], desc[UR16][R86.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*3260*/                   IMAD.X R69, R67, 0x1, R16, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*3270*/                   ISETP.GE.AND P5, PT, R89, UR14, PT ;
        /*3280*/                   IMAD R67, R52, 0x4000, R41 ;
        /*3290*/                   SEL R54, RZ, 0x10, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*32a0*/                   LDGSTS.E.BYPASS.128 [R56+0x3800], desc[UR16][R68.64], P6 ;
        /*32b0*/                   ISETP.NE.AND P5, PT, R62, RZ, PT ;
        /*32c0*/                   ISETP.NE.AND P6, PT, R60, RZ, PT ;
        /*32d0*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*32e0*/                   SEL R30, R54.reuse, RZ, !P5 ;
        /*32f0*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*3300*/                   SEL R28, R54, RZ, !P6 ;
        /*3310*/                   SEL R30, R30, RZ, P5 ;
        /*3320*/                   SEL R52, R54, RZ, !P0 ;
        /*3330*/                   ISETP.NE.U32.AND P5, PT, R30, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*3340*/                   IMAD.WIDE R30, R89, 0x2, R84 ;
        /*3350*/                   ISETP.NE.AND P6, PT, R61, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*3360*/                   IADD3 R69, PT, PT, R40, UR11, RZ ;
        /*3370*/                   LDGSTS.E.BYPASS.128 [R67+0x8000], desc[UR16][R30.64], P5 ;
        /*3380*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*3390*/                   SEL R28, R28, RZ, P5 ;
        /*33a0*/                   ISETP.NE.U32.AND P5, PT, R28, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*33b0*/                   IMAD.WIDE R28, R89, 0x2, R80 ;
        /*33c0*/                   IMAD.WIDE R30, R89, 0x2, R76 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*33d0*/                   LDGSTS.E.BYPASS.128 [R67+0x9000], desc[UR16][R28.64], P5 ;
        /*33e0*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*33f0*/                   SEL R52, R52, RZ, P5 ;
        /*3400*/                   ISETP.NE.U32.AND P5, PT, R52, RZ, PT ;
        /*3410*/                   SEL R52, R54, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*3420*/                   IMAD.WIDE R28, R89, 0x2, R72 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*3430*/                   LDGSTS.E.BYPASS.128 [R67+0xa000], desc[UR16][R30.64], P5 ;
        /*3440*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*3450*/                   SEL R52, R52, RZ, P5 ;
        /*3460*/                   ISETP.NE.U32.AND P5, PT, R52, RZ, PT ;
        /*3470*/                   SEL R52, R54, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*3480*/                   IMAD.WIDE R30, R89, 0x2, R82 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*3490*/                   LDGSTS.E.BYPASS.128 [R67+0xb000], desc[UR16][R28.64], P5 ;
        /*34a0*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*34b0*/                   SEL R52, R52, RZ, P5 ;
        /*34c0*/                   ISETP.NE.U32.AND P5, PT, R52, RZ, PT ;
        /*34d0*/                   SEL R52, R54.reuse, RZ, !P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*34e0*/                   IMAD.WIDE R66, R89, 0x2, R78 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*34f0*/                   SEL R28, R54.reuse, RZ, !P3 ;
        /*3500*/                   SEL R54, R54, RZ, !P4 ;
        /*3510*/                   LDGSTS.E.BYPASS.128 [R69+0x8800], desc[UR16][R30.64], P5 ;
        /*3520*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*3530*/                   SEL R52, R52, RZ, P5 ;
        /*3540*/                   ISETP.NE.U32.AND P5, PT, R52, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*3550*/                   LOP3.LUT R52, R20, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*3560*/                   IMAD.WIDE R30, R89, 0x2, R70 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*3570*/                   LDGSTS.E.BYPASS.128 [R69+0x9800], desc[UR16][R66.64], P5 ;
        /*3580*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
        /*3590*/                   SEL R28, R28, RZ, P5 ;
        /*35a0*/                   ISETP.NE.U32.AND P5, PT, R28, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*35b0*/                   IMAD.WIDE R28, R89, 0x2, R74 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*35c0*/                   LOP3.LUT R67, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*35d0*/                   HADD2.BF16_V2 R20, R52, -R67 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*35e0*/                   LDGSTS.E.BYPASS.128 [R69+0xa800], desc[UR16][R28.64], P5 ;
        /*35f0*/                   PLOP3.LUT P5, PT, PT, PT, UP0, 0x40, 0x4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*3600*/                   UISETP.GE.AND UP0, UPT, UR4, UR14, UPT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*3610*/                   SEL R54, R54, RZ, P5 ;
        /*3620*/                   ISETP.NE.U32.AND P5, PT, R54, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*3630*/                   LOP3.LUT R28, R21.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*3640*/                   IMAD.MOV.U32 R29, RZ, RZ, R59 ;
        /*3650*/                   LOP3.LUT R21, R21, 0xff80ff80, RZ, 0xc0, !PT ;
        /*3660*/                   HADD2.BF16_V2 R21, R28, -R21 ;
        /*3670*/                   IMAD.MOV.U32 R28, RZ, RZ, R57 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*3680*/                   LDGSTS.E.BYPASS.128 [R69+0xb800], desc[UR16][R30.64], P5 ;
        /*3690*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*36a0*/                   IMAD.MOV.U32 R30, RZ, RZ, R53 ;
        /*36b0*/                   IMAD.MOV.U32 R31, RZ, RZ, R55 ;
        /*36c0*/                   HMMA.16816.F32.BF16 R24, R28, R20, R24 ;
        /*36d0*/                   PRMT R20, R22.reuse, 0x4140, R65.reuse ;
        /*36e0*/                   PRMT R30, R22, 0x4342, R65.reuse ;
        /*36f0*/                   IMAD.MOV.U32 R22, RZ, RZ, R44 ;
        /*3700*/                   LOP3.LUT R28, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*3710*/                   LOP3.LUT R21, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*3720*/                   PRMT R20, R23.reuse, 0x4140, R65.reuse ;
        /*3730*/                   PRMT R65, R23, 0x4342, R65 ;
        /*3740*/                   HADD2.BF16_V2 R28, R28, -R21 ;
        /*3750*/                   LOP3.LUT R29, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*3760*/                   IMAD.MOV.U32 R21, RZ, RZ, R50 ;
        /*3770*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*3780*/                   IMAD.MOV.U32 R23, RZ, RZ, R46 ;
        /*3790*/                   HADD2.BF16_V2 R29, R29, -R20 ;
        /*37a0*/                   IMAD.MOV.U32 R20, RZ, RZ, R48 ;
        /*37b0*/                   HMMA.16816.F32.BF16 R20, R20, R28, R24 ;
        /*37c0*/                   LOP3.LUT R28, R30.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*37d0*/                   IMAD.MOV.U32 R26, RZ, RZ, R45 ;
        /*37e0*/                   LOP3.LUT R25, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*37f0*/                   IMAD.MOV.U32 R27, RZ, RZ, R47 ;
        /*3800*/                   LOP3.LUT R29, R65.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*3810*/                   LOP3.LUT R24, R65, 0xff80ff80, RZ, 0xc0, !PT ;
        /*3820*/                   HADD2.BF16_V2 R28, R28, -R25 ;
        /*3830*/                   IMAD.MOV.U32 R25, RZ, RZ, R51 ;
        /*3840*/                   HADD2.BF16_V2 R29, R29, -R24 ;
        /*3850*/                   IMAD.MOV.U32 R24, RZ, RZ, R49 ;
        /*3860*/                   HMMA.16816.F32.BF16 R20, R24, R28, R20 ;
        /*3870*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3880*/                   BRA.U !UP0, `(.L_x_1) ;
.L_x_0:
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*3890*/                   S2R R11, SR_TID.X ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*38a0*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*38b0*/                   LOP3.LUT R17, R17, 0x6, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*38c0*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*38d0*/                   CS2R R4, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*38e0*/                   LDCU UR4, c[0x0][0x3b4] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*38f0*/                   LOP3.LUT R0, R11, 0x60, RZ, 0xc0, !PT ;
        /*3900*/                   LEA.HI R17, R0, R17, RZ, 0x1e ;
        /*3910*/                   IADD3 R17, PT, PT, R17, UR5, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*3920*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*3930*/                   ISETP.GE.AND P0, PT, R17.reuse, UR13, PT ;
        /*3940*/                   LEA R2, P1, R17, UR8, 0x2 ;
        /*3950*/                   LEA.HI.X.SX32 R3, R17, UR9, 0x2, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*3960*/                   LDCU.64 UR8, c[0x0][0x398] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        // Load row scales as consecutive FP32 elements.
        /*3970*/              @!P0 LDG.E.64 R4, desc[UR16][R2.64] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3980*/                   LOP3.LUT R0, R11, 0x1, RZ, 0xc0, !PT ;
        /*3990*/                   SHF.R.S32.HI R7, RZ, 0x4, R11 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*39a0*/                   SHF.R.U32.HI R8, RZ, 0x3, R11.reuse ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*39b0*/                   IMAD.MOV R0, RZ, RZ, -R0 ;
        /*39c0*/                   SGXT R7, R7, 0x1 ;
        /*39d0*/                   LOP3.LUT R18, R18, 0x10, RZ, 0xc0, !PT ;
        /*39e0*/                   LOP3.LUT R6, R0, 0x240, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*39f0*/                   SGXT.U32 R0, R8, 0x4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3a00*/                   LOP3.LUT R6, R6, 0x6c, R11, 0x78, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*3a10*/                   LOP3.LUT R3, R11, 0x7, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3a20*/                   LOP3.LUT R9, R6, 0x120, R7, 0x78, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*3a30*/                   LOP3.LUT R0, R0, UR6, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3a40*/                   IADD3 R9, PT, PT, R9, UR7, R18 ;
        /*3a50*/                   SHF.R.U32.HI R2, RZ, 0x1, R11 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*3a60*/                   IMAD R6, R0, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*3a70*/                   LEA R3, R3, UR5, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3a80*/                   LOP3.LUT R19, R19, 0xc, R2, 0xf8, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*3a90*/                   IMAD.SHL.U32 R2, R6, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3aa0*/                   ISETP.GE.AND P0, PT, R3.reuse, UR13, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*3ab0*/                   IMAD.SHL.U32 R7, R3.reuse, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3ac0*/                   SHF.R.S32.HI R8, RZ, 0x5, R11 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*3ad0*/                   IMAD.HI R3, R3, 0x2, RZ ;
        /*3ae0*/                   ISETP.LT.AND P0, PT, R0, UR12, !P0 ;
        /*3af0*/                   IADD3 R2, P1, P2, R7, UR8, R2 ;
        /*3b00*/                   IMAD.HI R6, R6, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*3b10*/                   LOP3.LUT R7, R11, 0x40, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3b20*/                   SGXT R8, R8, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*3b30*/                   IADD3.X R3, PT, PT, R3, UR9, R6, P1, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3b40*/                   IMAD.SHL.U32 R7, R7, 0x2, RZ ;
        /*3b50*/                   LOP3.LUT R8, R19, 0x120, R8, 0x78, !PT ;
        /*3b60*/                   LOP3.LUT R7, R8, R7, RZ, 0xfc, !PT ;
        /*3b70*/                   LOP3.LUT R0, R7, 0x240, RZ, 0x3c, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*3b80*/                   FMUL R20, R4.reuse, R20 ;
        /*3b90*/                   FMUL R21, R5.reuse, R21 ;
        /*3ba0*/                   FMUL R4, R4, R22 ;
        /*3bb0*/                   FMUL R5, R5, R23 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3bc0*/                   F2FP.BF16.F32.PACK_AB R20, R21, R20 ;
        /*3bd0*/                   F2FP.BF16.F32.PACK_AB R4, R5, R4 ;
        /*3be0*/                   STS [R9], R20 ;
        /*3bf0*/                   STS [R9+0x80], R4 ;
        /*3c00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3c10*/              @!P0 EXIT ;
        /*3c20*/                   LDS R4, [R7+UR7] ;
        /*3c30*/                   LDS R5, [R0+UR7] ;
        // Commit valid rows and columns of the output tile.
        /*3c40*/                   STG.E.64 desc[UR16][R2.64], R4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 101
        /*3c50*/                   EXIT ;
.L_x_2:
        /*3c60*/                   BRA `(.L_x_2);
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
