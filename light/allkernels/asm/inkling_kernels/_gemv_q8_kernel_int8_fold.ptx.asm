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
// Launch arguments (example values for runtime scalars): X=*bfloat16, W=*int8, S=*float32,
// B=*bfloat16, Y=*bfloat16, M=1, N=32768, K=256, SX=256, SW=256, SY=32768, HAS_BIAS=True, BN=64,
// BK=256, MP=16
// Source SHA-256: 48c60000415fc7642d99b066ee4e0454b54004c9430d5924498c8229e94bb772
// Cubin SHA-256:  a4168cb1237dd0c1de90c086ea434bbb4c35bc52ac237826ef4f0e0c8d43f0ce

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
        /*0010*/                   S2R R38, SR_TID.X ;
	//## File "py/inkling_kernels/gemv_q8.py", line 81
        /*0020*/                   S2UR UR5, SR_CTAID.X ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0030*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0040*/                   S2R R68, SR_CTAID.Y ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0050*/                   LDCU.128 UR12, c[0x0][0x380] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0060*/                   LDC.64 R10, c[0x0][0x3a8] ;
        /*0070*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0080*/                   UMOV UR4, 0x400 ;
        /*0090*/                   S2UR UR6, SR_CgaCtaId ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*00a0*/                   USHF.L.U32 UR5, UR5, 0x6, URZ ;
        /*00b0*/                   SHF.R.U32.HI R0, RZ, 0x4, R38.reuse ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*00c0*/                   IMAD.SHL.U32 R39, R38, 0x8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*00d0*/                   SHF.R.U32.HI R29, RZ, 0x5, R38 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*00e0*/                   SGXT.U32 R0, R0, 0x3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*00f0*/                   IMAD.SHL.U32 R68, R68, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0100*/                   LOP3.LUT R62, R38, 0xf, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0110*/                   LOP3.LUT R23, R0, UR5, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0120*/                   ULEA UR6, UR6, UR4, 0x18 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0130*/                   SGXT.U32 R29, R29, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0140*/                   IMAD.SHL.U32 R55, R62, 0x10, RZ ;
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
        /*0290*/                   IADD3 R46, P1, PT, R12, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*02a0*/                   LOP3.LUT R21, R23, 0x30, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*02b0*/                   IADD3.X R8, PT, PT, R9, UR15, RZ, P0, !PT ;
        /*02c0*/                   IADD3 R48, P0, PT, R14, UR14, RZ ;
        /*02d0*/                   IMAD.WIDE R16, R21, UR9, RZ ;
        /*02e0*/                   IADD3.X R9, PT, PT, R13, UR15, RZ, P1, !PT ;
        /*02f0*/                   IADD3 R52, P1, PT, R18, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0300*/                   LOP3.LUT R12, R29, R68, RZ, 0xfc, !PT ;
        /*0310*/                   LOP3.LUT R13, R29, 0x4, R68.reuse, 0xfe, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0320*/                   IADD3.X R47, PT, PT, R15, UR15, RZ, P0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0330*/                   IMAD R12, R12, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0340*/                   IADD3.X R51, PT, PT, R19, UR15, RZ, P1, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0350*/                   IMAD R13, R13, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0360*/                   LOP3.LUT R15, R29, 0xc, R68.reuse, 0xfe, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0370*/                   ISETP.GE.AND P1, PT, R55, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*0380*/                   LOP3.LUT R14, R29, 0x8, R68, 0xfe, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0390*/                   IMAD R15, R15, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*03a0*/                   IADD3 R50, P2, PT, R16, UR14, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*03b0*/                   ISETP.GE.AND P0, PT, R23, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*03c0*/                   IMAD R14, R14, UR8, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*03d0*/                   SEL R23, RZ, 0x10, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*03e0*/                   LEA R78, P1, R12, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*03f0*/                   IADD3.X R49, PT, PT, R17, UR15, RZ, P2, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0400*/                   LEA R76, P2, R13, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0410*/                   ISETP.GT.AND P5, PT, R11, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0420*/                   LEA R72, P4, R15, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0430*/                   SEL R16, R23, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0440*/                   LEA.HI.X.SX32 R79, R12, UR13, 0x1, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0450*/                   ISETP.GE.AND P1, PT, R25, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0460*/                   LEA R74, P3, R14, UR12, 0x1 ;
        /*0470*/                   LEA.HI.X.SX32 R77, R13, UR13, 0x1, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0480*/                   IMAD.SHL.U32 R13, R38, 0x10, RZ ;
        /*0490*/                   SEL R16, R16, RZ, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*04a0*/                   LEA.HI.X.SX32 R73, R15, UR13, 0x1, P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*04b0*/                   SEL R15, R23, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*04c0*/                   IADD3 R12, P6, PT, R55.reuse, R0, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*04d0*/                   LEA.HI.X.SX32 R75, R14, UR13, 0x1, P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*04e0*/                   IADD3 R14, P3, PT, R55, R2, RZ ;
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
        /*0550*/                   IADD3 R16, P6, PT, R55, R3, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0560*/                   LOP3.LUT R67, R31, 0x70, R38, 0x78, !PT ;
        /*0570*/                   ISETP.NE.U32.AND P3, PT, R17, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0580*/                   IMAD.X R17, RZ, RZ, R6, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0590*/                   SEL R19, R23, RZ, !P2 ;
        /*05a0*/                   IADD3 R67, PT, PT, R67, UR6, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*05b0*/                   IADD3 R18, P6, PT, R55, R7, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*05c0*/                   SEL R20, R19, RZ, P5 ;
        /*05d0*/              @!PT LDS RZ, [RZ] ;
        /*05e0*/              @!PT LDS RZ, [RZ] ;
        /*05f0*/              @!PT LDS RZ, [RZ] ;
        // Stage quantized weight data for the K tile with predicated global-to-shared copies.
        /*0600*/                   LDGSTS.E.BYPASS.128 [R67], desc[UR10][R12.64], P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0610*/                   LOP3.LUT R39, R39, 0xf8, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0620*/                   IMAD.X R19, RZ, RZ, R8, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0630*/                   LOP3.LUT R66, R31, 0x60, R38, 0x78, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0640*/                   LDGSTS.E.BYPASS.128 [R67+0x800], desc[UR10][R14.64], P4 ;
        /*0650*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0660*/                   IMAD.WIDE.U32 R32, R39, 0x2, R74 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0670*/                   IADD3 R20, P6, PT, R55, R46, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0680*/                   LDGSTS.E.BYPASS.128 [R67+0x1000], desc[UR10][R16.64], P3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0690*/                   IADD3 R66, PT, PT, R66, UR6, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*06a0*/                   IMAD.WIDE.U32 R34, R39, 0x2, R72 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*06b0*/                   IADD3 R30, PT, PT, R55, 0x100, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*06c0*/                   LDGSTS.E.BYPASS.128 [R67+0x1800], desc[UR10][R18.64], P3 ;
        /*06d0*/                   ISETP.GE.AND P3, PT, R21, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*06e0*/                   IMAD.X R21, RZ, RZ, R9, P6 ;
        /*06f0*/                   IADD3 R22, P6, PT, R55, R48, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0700*/                   SEL R25, R23, RZ, !P3 ;
        /*0710*/                   LDGSTS.E.BYPASS.128 [R67+0x2000], desc[UR10][R20.64], P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0720*/                   IMAD.X R23, RZ, RZ, R47, P6 ;
        /*0730*/                   IADD3 R24, P6, PT, R55, R50, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0740*/                   SEL R27, R25, RZ, P5 ;
        /*0750*/                   LDGSTS.E.BYPASS.128 [R67+0x2800], desc[UR10][R22.64], P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*0760*/                   IADD3 R26, P4, PT, R55, R52, RZ ;
        /*0770*/                   IMAD.X R25, RZ, RZ, R49, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0780*/                   ISETP.NE.U32.AND P6, PT, R27, RZ, PT ;
        /*0790*/                   P2R R41, PR, RZ, 0x20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*07a0*/                   IMAD.X R27, RZ, RZ, R51, P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*07b0*/                   ISETP.GE.AND P4, PT, R39, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*07c0*/                   LOP3.LUT R64, R38, 0x7, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*07d0*/                   SEL R28, RZ, 0x10, P4 ;
        /*07e0*/                   LOP3.LUT P4, RZ, R29, R68, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*07f0*/                   LDGSTS.E.BYPASS.128 [R67+0x3000], desc[UR10][R24.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0800*/                   SEL R28, R28, RZ, !P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0810*/                   LDGSTS.E.BYPASS.128 [R67+0x3800], desc[UR10][R26.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0820*/                   ISETP.NE.U32.AND P6, PT, R28, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*0830*/                   IMAD.WIDE.U32 R28, R39, 0x2, R78 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0840*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0850*/                   LDGSTS.E.BYPASS.128 [R66+0x8000], desc[UR10][R28.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0860*/                   ISETP.GE.AND P6, PT, R30, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*0870*/                   LOP3.LUT R30, R39.reuse, 0x100, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0880*/                   SEL R36, RZ, 0x10, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0890*/                   ISETP.GE.AND P6, PT, R30, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*08a0*/                   IMAD.WIDE.U32 R30, R39, 0x2, R76 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*08b0*/                   SEL R37, R36, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*08c0*/                   SEL R40, RZ, 0x10, P6 ;
        /*08d0*/                   LDGSTS.E.BYPASS.128 [R66+0x8800], desc[UR10][R30.64], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*08e0*/                   ISETP.GT.AND P6, PT, R11, 0x100, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*08f0*/                   SEL R40, R40, RZ, !P4 ;
        /*0900*/                   LDGSTS.E.BYPASS.128 [R66+0x9000], desc[UR10][R32.64], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0910*/                   SEL R37, R37, RZ, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0920*/                   SEL R40, R40, RZ, P6 ;
        /*0930*/                   LDGSTS.E.BYPASS.128 [R66+0x9800], desc[UR10][R34.64], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0940*/                   ISETP.NE.U32.AND P5, PT, R37, RZ, PT ;
        /*0950*/                   SEL R37, R36, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0960*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0970*/                   SEL R37, R37, RZ, P6 ;
        /*0980*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0990*/              @!PT LDS RZ, [RZ] ;
        /*09a0*/              @!PT LDS RZ, [RZ] ;
        /*09b0*/              @!PT LDS RZ, [RZ] ;
        /*09c0*/                   LDGSTS.E.BYPASS.128 [R67+0x4000], desc[UR10][R12.64+0x100], P5 ;
        /*09d0*/                   LDGSTS.E.BYPASS.128 [R67+0x4800], desc[UR10][R14.64+0x100], P5 ;
        /*09e0*/                   ISETP.NE.U32.AND P5, PT, R37, RZ, PT ;
        /*09f0*/                   SEL R37, R36.reuse, RZ, !P2 ;
        /*0a00*/                   SEL R36, R36, RZ, !P3 ;
        /*0a10*/                   SEL R37, R37, RZ, P6 ;
        /*0a20*/                   SEL R36, R36, RZ, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0a30*/                   ISETP.NE.U32.AND P6, PT, R40, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0a40*/                   LOP3.LUT R14, R38, 0x60, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0a50*/                   LDGSTS.E.BYPASS.128 [R67+0x5000], desc[UR10][R16.64+0x100], P5 ;
        /*0a60*/                   LDGSTS.E.BYPASS.128 [R67+0x5800], desc[UR10][R18.64+0x100], P5 ;
        /*0a70*/                   ISETP.NE.U32.AND P5, PT, R37, RZ, PT ;
        /*0a80*/                   LDGSTS.E.BYPASS.128 [R67+0x6000], desc[UR10][R20.64+0x100], P5 ;
        /*0a90*/                   LDGSTS.E.BYPASS.128 [R67+0x6800], desc[UR10][R22.64+0x100], P5 ;
        /*0aa0*/                   ISETP.NE.U32.AND P5, PT, R36, RZ, PT ;
        /*0ab0*/                   LDGSTS.E.BYPASS.128 [R67+0x7000], desc[UR10][R24.64+0x100], P5 ;
        /*0ac0*/                   LDGSTS.E.BYPASS.128 [R67+0x7800], desc[UR10][R26.64+0x100], P5 ;
        /*0ad0*/                   ISETP.NE.AND P5, PT, R41, RZ, PT ;
        /*0ae0*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0af0*/                   LDGSTS.E.BYPASS.128 [R66+0xa000], desc[UR10][R28.64+0x200], P6 ;
        /*0b00*/                   LDGSTS.E.BYPASS.128 [R66+0xa800], desc[UR10][R30.64+0x200], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*0b10*/              @!P5 IMAD.SHL.U32 R53, R38, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*0b20*/              @!P5 CS2R R22, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0b30*/                   LDGSTS.E.BYPASS.128 [R66+0xb000], desc[UR10][R32.64+0x200], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*0b40*/              @!P5 IMAD.SHL.U32 R54, R64, 0x10, RZ ;
        /*0b50*/              @!P5 CS2R R20, SRZ ;
        /*0b60*/              @!P5 CS2R R12, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0b70*/                   LDGSTS.E.BYPASS.128 [R66+0xb800], desc[UR10][R34.64+0x200], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*0b80*/              @!P5 CS2R R36, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0b90*/                   LDGDEPBAR ;
        /*0ba0*/              @!P5 BRA `(.L_x_0) ;
        /*0bb0*/                   IMAD.SHL.U32 R54, R64, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0bc0*/                   LOP3.LUT R58, R39, 0x200, RZ, 0xfc, !PT ;
        /*0bd0*/                   IMAD.SHL.U32 R53, R38.reuse, 0x2, RZ ;
        /*0be0*/                   IADD3 R55, PT, PT, R55, 0x200, RZ ;
        /*0bf0*/                   IMAD.SHL.U32 R38, R38, 0x80, RZ ;
        /*0c00*/                   IADD3 R65, PT, PT, R11, -0x200, RZ ;
        /*0c10*/                   IMAD.MOV.U32 R69, RZ, RZ, 0x1 ;
        /*0c20*/                   LOP3.LUT R13, R54, 0x30, R53, 0x78, !PT ;
        /*0c30*/                   CS2R R36, SRZ ;
        /*0c40*/                   LOP3.LUT R15, R38, 0xe00, RZ, 0xc0, !PT ;
        /*0c50*/                   CS2R R38, SRZ ;
        /*0c60*/                   CS2R R20, SRZ ;
        /*0c70*/                   IMAD R13, R14, 0x40, R13 ;
        /*0c80*/                   CS2R R22, SRZ ;
        /*0c90*/                   IMAD R62, R62, 0x8, R15 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0ca0*/                   UMOV UR4, URZ ;
        /*0cb0*/                   IMAD R64, R64, 0x100, R13 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0cc0*/                   UMOV UR7, 0xffffffff ;
        /*0cd0*/                   LOP3.LUT R61, R62.reuse, 0x20, RZ, 0x3c, !PT ;
        /*0ce0*/                   LOP3.LUT R60, R62.reuse, 0x40, RZ, 0x3c, !PT ;
        /*0cf0*/                   LOP3.LUT R59, R62, 0x60, RZ, 0x3c, !PT ;
        /*0d00*/                   LOP3.LUT R63, R64, 0x40, RZ, 0x3c, !PT ;
.L_x_1:
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0d10*/                   DEPBAR.LE SB0, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0d20*/                   UIADD3 UR7, UPT, UPT, UR7, 0x1, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*0d30*/                   IMAD.MOV.U32 R70, RZ, RZ, 0x43 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0d40*/                   IADD3 R69, PT, PT, R69, 0x1, RZ ;
        /*0d50*/                   UISETP.GT.AND UP0, UPT, UR7, 0x1, UPT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0d60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*0d70*/                   ISETP.GT.AND P6, PT, R69.reuse, 0x1, PT ;
        /*0d80*/                   USEL UR7, UR7, URZ, !UP0 ;
        /*0d90*/                   SEL R69, R69, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*0da0*/                   ULEA UR8, UR7, UR6, 0xe ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0db0*/                   ULEA UR9, UR7, UR6, 0xd ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*0dc0*/                   LDSM.16.M88.4 R12, [R64+UR8] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0dd0*/                   LDS.64 R32, [R62+UR9+0x8000] ;
        /*0de0*/                   LDS.64 R44, [R62+UR9+0x9000] ;
        /*0df0*/                   LDS.64 R24, [R61+UR9+0x8000] ;
        /*0e00*/                   LDS.64 R34, [R61+UR9+0x9000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*0e10*/                   LDSM.16.M88.4 R16, [R64+UR8+0x2000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0e20*/                   LDS.64 R42, [R59+UR9+0x9000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*0e30*/                   PRMT R26, R12, 0x4140, R70 ;
        /*0e40*/                   PRMT R28, R13, 0x4140, R70 ;
        /*0e50*/                   LOP3.LUT R27, R26.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0e60*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0e70*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0e80*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0e90*/                   HADD2.BF16_V2 R26, R27, -R26 ;
        /*0ea0*/                   IMAD.MOV.U32 R30, RZ, RZ, R24 ;
        /*0eb0*/                   PRMT R12, R12, 0x4342, R70 ;
        /*0ec0*/                   HADD2.BF16_V2 R27, R29, -R28 ;
        /*0ed0*/                   IMAD.MOV.U32 R28, RZ, RZ, R32 ;
        /*0ee0*/                   PRMT R40, R13, 0x4342, R70 ;
        /*0ef0*/                   IMAD.MOV.U32 R29, RZ, RZ, R44 ;
        /*0f00*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0f10*/                   IMAD.MOV.U32 R31, RZ, RZ, R34 ;
        /*0f20*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0f30*/                   LOP3.LUT R24, R40.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0f40*/                   LOP3.LUT R41, R40, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0f50*/                   HADD2.BF16_V2 R12, R13, -R12 ;
        // Multiply BF16 fragments and accumulate into FP32. This is the inner projection.
        /*0f60*/                   HMMA.16816.F32.BF16 R36, R28, R26, R36 ;
        /*0f70*/                   PRMT R26, R16, 0x4140, R70 ;
        /*0f80*/                   PRMT R28, R17, 0x4140, R70.reuse ;
        /*0f90*/                   HADD2.BF16_V2 R13, R24, -R41 ;
        /*0fa0*/                   LOP3.LUT R27, R26.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*0fb0*/                   LDS.64 R40, [R60+UR9+0x9000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*0fc0*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0fd0*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0fe0*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0ff0*/                   HADD2.BF16_V2 R26, R27, -R26 ;
        /*1000*/                   PRMT R16, R16, 0x4342, R70 ;
        /*1010*/                   PRMT R24, R17, 0x4342, R70 ;
        /*1020*/                   HADD2.BF16_V2 R27, R29, -R28 ;
        /*1030*/                   IMAD.MOV.U32 R28, RZ, RZ, R32 ;
        /*1040*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1050*/                   IMAD.MOV.U32 R29, RZ, RZ, R44 ;
        /*1060*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1070*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*1080*/                   HMMA.16816.F32.BF16 R20, R28, R26, R20 ;
        /*1090*/                   IMAD.MOV.U32 R28, RZ, RZ, R33 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*10a0*/                   LDS.64 R26, [R60+UR9+0x8000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*10b0*/                   IMAD.MOV.U32 R29, RZ, RZ, R45 ;
        /*10c0*/                   IMAD.MOV.U32 R30, RZ, RZ, R25 ;
        /*10d0*/                   IMAD.MOV.U32 R31, RZ, RZ, R35 ;
        /*10e0*/                   HMMA.16816.F32.BF16 R36, R28, R12, R36 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*10f0*/                   LDS.64 R12, [R59+UR9+0x8000] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1100*/                   LOP3.LUT R28, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1110*/                   LOP3.LUT R29, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1120*/                   PRMT R24, R15, 0x4140, R70 ;
        /*1130*/                   HADD2.BF16_V2 R17, R28, -R29 ;
        /*1140*/                   IMAD.MOV.U32 R28, RZ, RZ, R33 ;
        /*1150*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1160*/                   IMAD.MOV.U32 R29, RZ, RZ, R45 ;
        /*1170*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1180*/                   HMMA.16816.F32.BF16 R20, R28, R16, R20 ;
        /*1190*/                   PRMT R16, R14.reuse, 0x4140, R70 ;
        /*11a0*/                   IMAD.MOV.U32 R29, RZ, RZ, R40 ;
        /*11b0*/                   PRMT R14, R14, 0x4342, R70 ;
        /*11c0*/                   IMAD.MOV.U32 R31, RZ, RZ, R42 ;
        /*11d0*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*11e0*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*11f0*/                   IMAD.MOV.U32 R28, RZ, RZ, R26 ;
        /*1200*/                   IMAD.MOV.U32 R40, RZ, RZ, R27 ;
        /*1210*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*1220*/                   HADD2.BF16_V2 R17, R25, -R24 ;
        /*1230*/                   PRMT R24, R19.reuse, 0x4140, R70.reuse ;
        /*1240*/                   PRMT R19, R19, 0x4342, R70 ;
        /*1250*/                   LOP3.LUT R25, R24, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1260*/                   LOP3.LUT R45, R19, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1270*/                   IMAD.MOV.U32 R30, RZ, RZ, R12 ;
        /*1280*/                   LOP3.LUT R12, R14, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1290*/                   IMAD.MOV.U32 R42, RZ, RZ, R13 ;
        /*12a0*/                   HMMA.16816.F32.BF16 R36, R28, R16, R36 ;
        /*12b0*/                   PRMT R16, R18, 0x4140, R70.reuse ;
        /*12c0*/                   LOP3.LUT R28, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*12d0*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*12e0*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*12f0*/                   PRMT R24, R15, 0x4342, R70.reuse ;
        /*1300*/                   LOP3.LUT R15, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1310*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*1320*/                   PRMT R18, R18, 0x4342, R70 ;
        /*1330*/                   HADD2.BF16_V2 R17, R25, -R28 ;
        /*1340*/                   IMAD.MOV.U32 R28, RZ, RZ, R26 ;
        /*1350*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1360*/                   HADD2.BF16_V2 R14, R12, -R15 ;
        /*1370*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1380*/                   LOP3.LUT R44, R18.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1390*/                   HMMA.16816.F32.BF16 R20, R28, R16, R20 ;
        /*13a0*/                   LDSM.16.M88.4 R28, [R63+UR8] ;
        /*13b0*/                   HADD2.BF16_V2 R15, R25, -R24 ;
        /*13c0*/                   LOP3.LUT R33, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*13d0*/                   LOP3.LUT R12, R19, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*13e0*/                   LDS.64 R16, [R62+UR9+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*13f0*/                   HADD2.BF16_V2 R44, R44, -R33 ;
        /*1400*/                   HMMA.16816.F32.BF16 R36, R40, R14, R36 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1410*/                   LDS.64 R24, [R62+UR9+0x9080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1420*/                   HADD2.BF16_V2 R45, R45, -R12 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1430*/                   LDS.64 R14, [R61+UR9+0x8080] ;
        /*1440*/                   LDS.64 R18, [R61+UR9+0x9080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1450*/                   HMMA.16816.F32.BF16 R20, R40, R44, R20 ;
        /*1460*/                   LDSM.16.M88.4 R32, [R63+UR8+0x2000] ;
        /*1470*/                   PRMT R12, R28, 0x4140, R70.reuse ;
        /*1480*/                   PRMT R26, R29, 0x4140, R70 ;
        /*1490*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*14a0*/                   IMAD.MOV.U32 R40, RZ, RZ, R16 ;
        /*14b0*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*14c0*/                   LOP3.LUT R27, R26.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*14d0*/                   IMAD.MOV.U32 R41, RZ, RZ, R24 ;
        /*14e0*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*14f0*/                   HADD2.BF16_V2 R12, R13, -R12 ;
        /*1500*/                   PRMT R28, R28, 0x4342, R70 ;
        /*1510*/                   IMAD.MOV.U32 R42, RZ, RZ, R14 ;
        /*1520*/                   PRMT R29, R29, 0x4342, R70 ;
        /*1530*/                   HADD2.BF16_V2 R13, R27, -R26 ;
        /*1540*/                   LOP3.LUT R14, R28, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1550*/                   IMAD.MOV.U32 R43, RZ, RZ, R18 ;
        /*1560*/                   LOP3.LUT R16, R29.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1570*/                   IMAD.MOV.U32 R24, RZ, RZ, R17 ;
        /*1580*/                   LOP3.LUT R29, R29, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1590*/                   PRMT R26, R33, 0x4140, R70.reuse ;
        /*15a0*/                   HMMA.16816.F32.BF16 R36, R40, R12, R36 ;
        /*15b0*/                   PRMT R12, R32, 0x4140, R70 ;
        /*15c0*/                   HADD2.BF16_V2 R29, R16, -R29 ;
        /*15d0*/                   LOP3.LUT R27, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*15e0*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*15f0*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1600*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1610*/                   PRMT R32, R32, 0x4342, R70.reuse ;
        /*1620*/                   HADD2.BF16_V2 R12, R13, -R12 ;
        /*1630*/                   PRMT R16, R33, 0x4342, R70 ;
        /*1640*/                   HADD2.BF16_V2 R13, R27, -R26 ;
        /*1650*/                   LOP3.LUT R27, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1660*/                   IMAD.MOV.U32 R26, RZ, RZ, R15 ;
        /*1670*/                   LOP3.LUT R33, R32, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1680*/                   LOP3.LUT R18, R16, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1690*/                   HADD2.BF16_V2 R28, R14, -R27 ;
        /*16a0*/                   IMAD.MOV.U32 R27, RZ, RZ, R19 ;
        /*16b0*/                   HMMA.16816.F32.BF16 R20, R40, R12, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*16c0*/                   LDS.64 R12, [R60+UR9+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*16d0*/                   LOP3.LUT R14, R32, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*16e0*/                   LOP3.LUT R43, R16, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*16f0*/                   LDS.64 R40, [R60+UR9+0x9080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1700*/                   IMAD.MOV.U32 R16, RZ, RZ, R17 ;
        /*1710*/                   HADD2.BF16_V2 R32, R14, -R33 ;
        /*1720*/                   HMMA.16816.F32.BF16 R36, R24, R28, R36 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1730*/                   LDS.64 R28, [R59+UR9+0x8080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1740*/                   HADD2.BF16_V2 R33, R18, -R43 ;
        /*1750*/                   IMAD.MOV.U32 R17, RZ, RZ, R25 ;
        /*1760*/                   PRMT R14, R30, 0x4140, R70.reuse ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1770*/                   LDS.64 R26, [R59+UR9+0x9080] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1780*/                   IMAD.MOV.U32 R18, RZ, RZ, R15 ;
        /*1790*/                   PRMT R24, R35, 0x4140, R70 ;
        /*17a0*/                   LOP3.LUT R15, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*17b0*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*17c0*/                   HMMA.16816.F32.BF16 R16, R16, R32, R20 ;
        /*17d0*/                   PRMT R20, R31, 0x4140, R70 ;
        /*17e0*/                   HADD2.BF16_V2 R14, R15, -R14 ;
        /*17f0*/                   LOP3.LUT R25, R24, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1800*/                   LOP3.LUT R21, R20, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1810*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1820*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1830*/                   PRMT R30, R30, 0x4342, R70.reuse ;
        /*1840*/                   HADD2.BF16_V2 R15, R21, -R20 ;
        /*1850*/                   PRMT R31, R31, 0x4342, R70 ;
        /*1860*/                   LOP3.LUT R32, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1870*/                   LOP3.LUT R33, R31, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1880*/                   IMAD.MOV.U32 R20, RZ, RZ, R12 ;
        /*1890*/                   IMAD.MOV.U32 R21, RZ, RZ, R40 ;
        /*18a0*/                   IMAD.MOV.U32 R22, RZ, RZ, R28 ;
        /*18b0*/                   IMAD.MOV.U32 R23, RZ, RZ, R26 ;
        /*18c0*/                   HMMA.16816.F32.BF16 R20, R20, R14, R36 ;
        /*18d0*/                   PRMT R14, R34, 0x4140, R70 ;
        /*18e0*/                   IMAD.MOV.U32 R36, RZ, RZ, R12 ;
        /*18f0*/                   LOP3.LUT R12, R31, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1900*/                   IMAD.MOV.U32 R37, RZ, RZ, R40 ;
        /*1910*/                   LOP3.LUT R15, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1920*/                   IMAD.MOV.U32 R38, RZ, RZ, R28 ;
        /*1930*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1940*/                   IMAD.MOV.U32 R39, RZ, RZ, R26 ;
        /*1950*/                   HADD2.BF16_V2 R33, R33, -R12 ;
        /*1960*/                   IMAD.MOV.U32 R26, RZ, RZ, R29 ;
        /*1970*/                   PRMT R12, R34, 0x4342, R70.reuse ;
        /*1980*/                   HADD2.BF16_V2 R14, R15, -R14 ;
        /*1990*/                   PRMT R28, R35, 0x4342, R70 ;
        /*19a0*/                   HADD2.BF16_V2 R15, R25, -R24 ;
        /*19b0*/                   LOP3.LUT R25, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*19c0*/                   IMAD.MOV.U32 R24, RZ, RZ, R13 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*19d0*/                   LDS.64 R30, [R62+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*19e0*/                   LOP3.LUT R44, R12, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*19f0*/                   HADD2.BF16_V2 R32, R32, -R25 ;
        /*1a00*/                   HMMA.16816.F32.BF16 R16, R36, R14, R16 ;
        /*1a10*/                   LDSM.16.M88.4 R36, [R64+UR8+0x80] ;
        /*1a20*/                   IMAD.MOV.U32 R25, RZ, RZ, R41 ;
        /*1a30*/                   LOP3.LUT R45, R28, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1a40*/                   LDS.64 R14, [R61+UR9+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1a50*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1a60*/                   HMMA.16816.F32.BF16 R32, R24, R32, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1a70*/                   LDS.64 R20, [R62+UR9+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1a80*/                   LOP3.LUT R25, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1a90*/                   HADD2.BF16_V2 R45, R45, -R28 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1aa0*/                   LDS.64 R22, [R61+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1ab0*/                   HADD2.BF16_V2 R44, R44, -R25 ;
        /*1ac0*/                   IMAD.MOV.U32 R25, RZ, RZ, R41 ;
        /*1ad0*/                   LDSM.16.M88.4 R40, [R64+UR8+0x2080] ;
        /*1ae0*/                   HMMA.16816.F32.BF16 R16, R24, R44, R16 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1af0*/                   LDS.64 R44, [R61+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1b00*/                   PRMT R12, R36, 0x4140, R70 ;
        /*1b10*/                   PRMT R24, R37.reuse, 0x4140, R70 ;
        /*1b20*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1b30*/                   IMAD.MOV.U32 R26, RZ, RZ, R14 ;
        /*1b40*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b50*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1b60*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b70*/                   HADD2.BF16_V2 R12, R13, -R12 ;
        /*1b80*/                   PRMT R36, R36, 0x4342, R70 ;
        /*1b90*/                   IMAD.MOV.U32 R27, RZ, RZ, R22 ;
        /*1ba0*/                   PRMT R37, R37, 0x4342, R70 ;
        /*1bb0*/                   HADD2.BF16_V2 R13, R25, -R24 ;
        /*1bc0*/                   IMAD.MOV.U32 R24, RZ, RZ, R20 ;
        /*1bd0*/                   LOP3.LUT R28, R36.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1be0*/                   IMAD.MOV.U32 R25, RZ, RZ, R30 ;
        /*1bf0*/                   LOP3.LUT R29, R36, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1c00*/                   IMAD.MOV.U32 R22, RZ, RZ, R15 ;
        /*1c10*/                   LOP3.LUT R14, R37.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1c20*/                   LOP3.LUT R37, R37, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1c30*/                   HADD2.BF16_V2 R28, R28, -R29 ;
        /*1c40*/                   HMMA.16816.F32.BF16 R32, R24, R12, R32 ;
        /*1c50*/                   PRMT R12, R40, 0x4140, R70 ;
        /*1c60*/                   PRMT R24, R41, 0x4140, R70.reuse ;
        /*1c70*/                   HADD2.BF16_V2 R29, R14, -R37 ;
        /*1c80*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1c90*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ca0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1cb0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1cc0*/                   HADD2.BF16_V2 R12, R13, -R12 ;
        /*1cd0*/                   PRMT R40, R40, 0x4342, R70 ;
        /*1ce0*/                   PRMT R41, R41, 0x4342, R70 ;
        /*1cf0*/                   HADD2.BF16_V2 R13, R25, -R24 ;
        /*1d00*/                   IMAD.MOV.U32 R24, RZ, RZ, R20 ;
        /*1d10*/                   LOP3.LUT R36, R40.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1d20*/                   IMAD.MOV.U32 R25, RZ, RZ, R30 ;
        /*1d30*/                   LOP3.LUT R37, R40, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1d40*/                   IMAD.MOV.U32 R20, RZ, RZ, R21.reuse ;
        /*1d50*/                   LOP3.LUT R14, R41.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1d60*/                   LOP3.LUT R41, R41, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1d70*/                   HADD2.BF16_V2 R36, R36, -R37 ;
        /*1d80*/                   HMMA.16816.F32.BF16 R16, R24, R12, R16 ;
        /*1d90*/                   IMAD.MOV.U32 R24, RZ, RZ, R21 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1da0*/                   LDS.64 R12, [R60+UR9+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1db0*/                   IMAD.MOV.U32 R25, RZ, RZ, R31 ;
        /*1dc0*/                   HADD2.BF16_V2 R37, R14, -R41 ;
        /*1dd0*/                   IMAD.MOV.U32 R26, RZ, RZ, R15 ;
        /*1de0*/                   PRMT R14, R38, 0x4140, R70.reuse ;
        /*1df0*/                   IMAD.MOV.U32 R27, RZ, RZ, R23 ;
        /*1e00*/                   PRMT R30, R43, 0x4140, R70.reuse ;
        /*1e10*/                   IMAD.MOV.U32 R21, RZ, RZ, R31 ;
        /*1e20*/                   LOP3.LUT R15, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1e30*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1e40*/                   HMMA.16816.F32.BF16 R32, R24, R28, R32 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1e50*/                   LDS.64 R28, [R60+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1e60*/                   LOP3.LUT R31, R30.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1e70*/                   HADD2.BF16_V2 R14, R15, -R14 ;
        /*1e80*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1e90*/                   LDS.64 R24, [R59+UR9+0x8100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1ea0*/                   PRMT R38, R38, 0x4342, R70 ;
        /*1eb0*/                   HMMA.16816.F32.BF16 R16, R20, R36, R16 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*1ec0*/                   LDS.64 R26, [R59+UR9+0x9100] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*1ed0*/                   PRMT R20, R39.reuse, 0x4140, R70.reuse ;
        /*1ee0*/                   PRMT R39, R39, 0x4342, R70 ;
        /*1ef0*/                   LOP3.LUT R21, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f00*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1f10*/                   LOP3.LUT R36, R38, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f20*/                   LOP3.LUT R37, R39, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f30*/                   HADD2.BF16_V2 R15, R21, -R20 ;
        /*1f40*/                   PRMT R43, R43, 0x4342, R70 ;
        /*1f50*/                   LOP3.LUT R57, R43, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f60*/                   IMAD.MOV.U32 R20, RZ, RZ, R12 ;
        /*1f70*/                   IMAD.MOV.U32 R40, RZ, RZ, R13 ;
        /*1f80*/                   IMAD.MOV.U32 R21, RZ, RZ, R28 ;
        /*1f90*/                   IMAD.MOV.U32 R41, RZ, RZ, R29 ;
        /*1fa0*/                   IMAD.MOV.U32 R22, RZ, RZ, R24 ;
        /*1fb0*/                   IMAD.MOV.U32 R23, RZ, RZ, R26 ;
        /*1fc0*/                   HMMA.16816.F32.BF16 R20, R20, R14, R32 ;
        /*1fd0*/                   PRMT R14, R42, 0x4140, R70 ;
        /*1fe0*/                   IMAD.MOV.U32 R32, RZ, RZ, R12 ;
        /*1ff0*/                   LOP3.LUT R12, R39, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2000*/                   IMAD.MOV.U32 R33, RZ, RZ, R28 ;
        /*2010*/                   LOP3.LUT R15, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2020*/                   IMAD.MOV.U32 R34, RZ, RZ, R24 ;
        /*2030*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2040*/                   IMAD.MOV.U32 R35, RZ, RZ, R26 ;
        /*2050*/                   HADD2.BF16_V2 R37, R37, -R12 ;
        /*2060*/                   IMAD.MOV.U32 R28, RZ, RZ, R13 ;
        /*2070*/                   PRMT R42, R42, 0x4342, R70 ;
        /*2080*/                   HADD2.BF16_V2 R14, R15, -R14 ;
        /*2090*/                   LOP3.LUT R12, R43, 0xff80ff80, RZ, 0xc0, !PT ;
        /*20a0*/                   HADD2.BF16_V2 R15, R31, -R30 ;
        /*20b0*/                   LOP3.LUT R31, R38, 0xff80ff80, RZ, 0xc0, !PT ;
        /*20c0*/                   IMAD.MOV.U32 R30, RZ, RZ, R25 ;
        /*20d0*/                   LOP3.LUT R56, R42, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*20e0*/                   HADD2.BF16_V2 R57, R57, -R12 ;
        /*20f0*/                   IMAD.MOV.U32 R43, RZ, RZ, R27 ;
        /*2100*/                   HADD2.BF16_V2 R36, R36, -R31 ;
        /*2110*/                   HMMA.16816.F32.BF16 R32, R32, R14, R16 ;
        /*2120*/                   LDSM.16.M88.4 R16, [R63+UR8+0x80] ;
        /*2130*/                   IMAD.MOV.U32 R31, RZ, RZ, R27 ;
        /*2140*/                   IMAD.MOV.U32 R27, RZ, RZ, R44 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2150*/                   LDS.64 R14, [R61+UR9+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2160*/                   HMMA.16816.F32.BF16 R36, R28, R36, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2170*/                   LDS.64 R20, [R62+UR9+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2180*/                   LOP3.LUT R31, R42, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2190*/                   IMAD.MOV.U32 R42, RZ, RZ, R25 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*21a0*/                   LDS.64 R22, [R62+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*21b0*/                   HADD2.BF16_V2 R56, R56, -R31 ;
        /*21c0*/                   LDSM.16.M88.4 R28, [R63+UR8+0x2080] ;
        /*21d0*/                   HMMA.16816.F32.BF16 R32, R40, R56, R32 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*21e0*/                   IMAD R57, R69, 0x4000, R67 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*21f0*/                   PRMT R12, R16, 0x4140, R70 ;
        /*2200*/                   PRMT R24, R17, 0x4140, R70 ;
        /*2210*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2220*/                   IMAD.MOV.U32 R26, RZ, RZ, R14 ;
        /*2230*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2240*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2250*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2260*/                   HADD2.BF16_V2 R12, R13, -R12 ;
        /*2270*/                   PRMT R16, R16, 0x4342, R70 ;
        /*2280*/                   PRMT R40, R17, 0x4342, R70 ;
        /*2290*/                   HADD2.BF16_V2 R13, R25, -R24 ;
        /*22a0*/                   IMAD.MOV.U32 R24, RZ, RZ, R20 ;
        /*22b0*/                   LOP3.LUT R14, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*22c0*/                   IMAD.MOV.U32 R25, RZ, RZ, R22 ;
        /*22d0*/                   LOP3.LUT R17, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*22e0*/                   LOP3.LUT R41, R40, 0xff80ff80, RZ, 0xc0, !PT ;
        /*22f0*/                   HADD2.BF16_V2 R16, R14, -R17 ;
        /*2300*/                   HMMA.16816.F32.BF16 R36, R24, R12, R36 ;
        /*2310*/                   PRMT R12, R28, 0x4140, R70.reuse ;
        /*2320*/                   PRMT R24, R29, 0x4140, R70 ;
        /*2330*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2340*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2350*/                   LOP3.LUT R25, R24, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2360*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2370*/                   HADD2.BF16_V2 R12, R13, -R12 ;
        /*2380*/                   PRMT R28, R28, 0x4342, R70 ;
        /*2390*/                   HADD2.BF16_V2 R13, R25, -R24 ;
        /*23a0*/                   IMAD.MOV.U32 R24, RZ, RZ, R20 ;
        /*23b0*/                   LOP3.LUT R20, R40, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*23c0*/                   IMAD.MOV.U32 R25, RZ, RZ, R22 ;
        /*23d0*/                   LOP3.LUT R14, R28, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*23e0*/                   HADD2.BF16_V2 R17, R20, -R41 ;
        /*23f0*/                   PRMT R20, R29, 0x4342, R70 ;
        /*2400*/                   HMMA.16816.F32.BF16 R24, R24, R12, R32 ;
        /*2410*/                   IMAD.MOV.U32 R32, RZ, RZ, R21 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2420*/                   LDS.64 R12, [R60+UR9+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2430*/                   IMAD.MOV.U32 R33, RZ, RZ, R23 ;
        /*2440*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2450*/                   IMAD.MOV.U32 R34, RZ, RZ, R15 ;
        /*2460*/                   LOP3.LUT R22, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2470*/                   IMAD.MOV.U32 R35, RZ, RZ, R45 ;
        /*2480*/                   LOP3.LUT R41, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2490*/                   HADD2.BF16_V2 R28, R14, -R29 ;
        /*24a0*/                   IMAD.MOV.U32 R20, RZ, RZ, R21 ;
        /*24b0*/                   PRMT R14, R18, 0x4140, R70 ;
        /*24c0*/                   IMAD.MOV.U32 R21, RZ, RZ, R23 ;
        /*24d0*/                   HADD2.BF16_V2 R29, R22, -R41 ;
        /*24e0*/                   HMMA.16816.F32.BF16 R36, R32, R16, R36 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*24f0*/                   LDS.64 R16, [R60+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2500*/                   IMAD.MOV.U32 R22, RZ, RZ, R15 ;
        /*2510*/                   LOP3.LUT R15, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2520*/                   IMAD.MOV.U32 R23, RZ, RZ, R45 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2530*/                   LDS.64 R32, [R59+UR9+0x8180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2540*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*2550*/                   IADD3 R41, PT, PT, R55, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2560*/                   LDS.64 R34, [R59+UR9+0x9180] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2570*/                   HMMA.16816.F32.BF16 R20, R20, R28, R24 ;
        /*2580*/                   PRMT R24, R19, 0x4140, R70 ;
        /*2590*/                   HADD2.BF16_V2 R14, R15, -R14 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*25a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*25b0*/                   IADD3 R28, P5, PT, R41, R0, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*25c0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*25d0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*25e0*/                   HADD2.BF16_V2 R15, R25, -R24 ;
        /*25f0*/                   IMAD.MOV.U32 R24, RZ, RZ, R12 ;
        /*2600*/                   IMAD.MOV.U32 R25, RZ, RZ, R16 ;
        /*2610*/                   IMAD.MOV.U32 R26, RZ, RZ, R32 ;
        /*2620*/                   PRMT R32, R30, 0x4342, R70 ;
        /*2630*/                   IMAD.MOV.U32 R27, RZ, RZ, R34 ;
        /*2640*/                   PRMT R34, R19, 0x4342, R70 ;
        /*2650*/                   HMMA.16816.F32.BF16 R36, R24, R14, R36 ;
        /*2660*/                   PRMT R14, R30, 0x4140, R70.reuse ;
        /*2670*/                   PRMT R24, R31, 0x4140, R70 ;
        /*2680*/                   LOP3.LUT R15, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2690*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*26a0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*26b0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*26c0*/                   HADD2.BF16_V2 R14, R15, -R14 ;
        /*26d0*/                   HADD2.BF16_V2 R15, R25, -R24 ;
        /*26e0*/                   IMAD.MOV.U32 R24, RZ, RZ, R12 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*26f0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R41 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2700*/                   IMAD.MOV.U32 R25, RZ, RZ, R16 ;
        /*2710*/                   PRMT R16, R18, 0x4342, R70.reuse ;
        /*2720*/                   PRMT R70, R31, 0x4342, R70 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2730*/                   IMAD.X R29, R12, 0x1, R4, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2740*/                   HMMA.16816.F32.BF16 R20, R24, R14, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2750*/                   IADD3 R14, P5, PT, R41.reuse, R3, RZ ;
        /*2760*/                   IADD3 R24, P6, PT, R41, R2, RZ ;
        /*2770*/                   IMAD.X R15, R12.reuse, 0x1, R6, P5 ;
        /*2780*/                   IADD3 R18, P5, PT, R41.reuse, R46, RZ ;
        /*2790*/                   IMAD.X R25, R12, 0x1, R5, P6 ;
        /*27a0*/                   IADD3 R26, P6, PT, R41, R7, RZ ;
        /*27b0*/                   IMAD.X R19, R12.reuse, 0x1, R9, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*27c0*/                   ISETP.GE.AND P5, PT, R41.reuse, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*27d0*/                   IMAD.X R27, R12.reuse, 0x1, R8, P6 ;
        /*27e0*/                   IADD3 R42, P6, PT, R41.reuse, R48, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*27f0*/                   SEL R40, RZ, 0x10, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2800*/                   IADD3 R30, P5, PT, R41, R50, RZ ;
        /*2810*/                   IMAD.X R43, R12, 0x1, R47, P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2820*/                   ISETP.LE.AND P6, PT, R65, UR4, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2830*/                   SEL R45, R40, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2840*/                   IMAD.X R31, R12, 0x1, R49, P5 ;
        /*2850*/                   IADD3 R44, P5, PT, R41, R52, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2860*/                   SEL R41, R45, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*2870*/                   IMAD.X R45, R12, 0x1, R51, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2880*/                   ISETP.NE.U32.AND P5, PT, R41, RZ, PT ;
        /*2890*/                   SEL R12, R40, RZ, !P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 88
        /*28a0*/                   IADD3 R41, PT, PT, R58, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*28b0*/                   UIADD3 UR4, UPT, UPT, UR4, 0x100, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*28c0*/                   SEL R12, R12, RZ, !P6 ;
        /*28d0*/              @!PT LDS RZ, [RZ] ;
        /*28e0*/              @!PT LDS RZ, [RZ] ;
        /*28f0*/              @!PT LDS RZ, [RZ] ;
        /*2900*/                   LDGSTS.E.BYPASS.128 [R57], desc[UR10][R28.64], P5 ;
        /*2910*/                   LDGSTS.E.BYPASS.128 [R57+0x800], desc[UR10][R24.64], P5 ;
        /*2920*/                   ISETP.NE.U32.AND P5, PT, R12, RZ, PT ;
        /*2930*/                   SEL R12, R40.reuse, RZ, !P2 ;
        /*2940*/                   SEL R40, R40, RZ, !P3 ;
        /*2950*/                   SEL R12, R12, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2960*/                   IMAD.WIDE R28, R41, 0x2, R78 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2970*/                   SEL R40, R40, RZ, !P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2980*/                   LOP3.LUT R25, R34, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2990*/                   LDGSTS.E.BYPASS.128 [R57+0x1000], desc[UR10][R14.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*29a0*/                   LOP3.LUT R24, R16, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*29b0*/                   LOP3.LUT R34, R34, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*29c0*/                   LDGSTS.E.BYPASS.128 [R57+0x1800], desc[UR10][R26.64], P5 ;
        /*29d0*/                   ISETP.NE.U32.AND P5, PT, R12, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*29e0*/                   HADD2.BF16_V2 R25, R25, -R34 ;
        /*29f0*/                   LOP3.LUT R15, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2a00*/                   IMAD.MOV.U32 R16, RZ, RZ, R13 ;
        /*2a10*/                   LOP3.LUT R14, R32, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2a20*/                   IMAD.WIDE R26, R41, 0x2, R76 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2a30*/                   HADD2.BF16_V2 R24, R24, -R15 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2a40*/                   LDGSTS.E.BYPASS.128 [R57+0x2000], desc[UR10][R18.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2a50*/                   LOP3.LUT R15, R32, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2a60*/                   LDGSTS.E.BYPASS.128 [R57+0x2800], desc[UR10][R42.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2a70*/                   ISETP.GE.AND P5, PT, R41, R11, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2a80*/                   HADD2.BF16_V2 R14, R14, -R15 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2a90*/                   SEL R12, RZ, 0x10, P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2aa0*/                   ISETP.NE.U32.AND P5, PT, R40, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2ab0*/                   IMAD.MOV.U32 R18, RZ, RZ, R33 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2ac0*/                   SEL R12, R12, RZ, !P4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2ad0*/                   IMAD.MOV.U32 R19, RZ, RZ, R35 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2ae0*/                   IMAD R43, R69, 0x2000, R66 ;
        /*2af0*/                   SEL R12, R12, RZ, !P6 ;
        /*2b00*/                   ISETP.NE.U32.AND P6, PT, R12, RZ, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2b10*/                   HMMA.16816.F32.BF16 R36, R16, R24, R36 ;
        /*2b20*/                   LOP3.LUT R12, R70, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2b30*/                   LDGSTS.E.BYPASS.128 [R57+0x3000], desc[UR10][R30.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2b40*/                   IMAD.WIDE R24, R41, 0x2, R74 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2b50*/                   LDGSTS.E.BYPASS.128 [R57+0x3800], desc[UR10][R44.64], P5 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2b60*/                   ISETP.LE.AND P5, PT, R11, UR4, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 89
        /*2b70*/                   LDGDEPBAR ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2b80*/                   LOP3.LUT R31, R70, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2b90*/                   LDGSTS.E.BYPASS.128 [R43+0x8000], desc[UR10][R28.64], P6 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2ba0*/                   HADD2.BF16_V2 R15, R12, -R31 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 93
        /*2bb0*/                   IMAD.WIDE R30, R41, 0x2, R72 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2bc0*/                   LDGSTS.E.BYPASS.128 [R43+0x8800], desc[UR10][R26.64], !PT ;
        /*2bd0*/                   LDGSTS.E.BYPASS.128 [R43+0x9000], desc[UR10][R24.64], !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 97
        /*2be0*/                   HMMA.16816.F32.BF16 R20, R16, R14, R20 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 94
        /*2bf0*/                   LDGSTS.E.BYPASS.128 [R43+0x9800], desc[UR10][R30.64], !PT ;
        /*2c00*/                   LDGDEPBAR ;
        /*2c10*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2c20*/              @!P5 BRA `(.L_x_1) ;
        /*2c30*/                   IMAD.MOV.U32 R12, RZ, RZ, R38 ;
        /*2c40*/                   IMAD.MOV.U32 R13, RZ, RZ, R39 ;
.L_x_0:
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2c50*/                   S2R R16, SR_TID.X ;
        /*2c60*/                   LOP3.LUT R53, R53, 0x6, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2c70*/                   LDCU.64 UR12, c[0x0][0x398] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2c80*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2c90*/                   LDCU.64 UR8, c[0x0][0x390] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2ca0*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2cb0*/                   CS2R R4, SRZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2cc0*/                   IMAD.MOV.U32 R14, RZ, RZ, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2cd0*/                   LDCU UR4, c[0x0][0x3b8] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2ce0*/                   LOP3.LUT R18, R16, 0x60, RZ, 0xc0, !PT ;
        /*2cf0*/                   LEA.HI R53, R18, R53, RZ, 0x1e ;
        /*2d00*/                   IADD3 R53, PT, PT, R53, UR5, RZ ;
        /*2d10*/                   IADD3 R3, PT, PT, R53.reuse, 0x20, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 85
        /*2d20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2d30*/                   ISETP.GE.AND P2, PT, R53, R10.reuse, PT ;
        /*2d40*/                   ISETP.GE.AND P3, PT, R3, R10, PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2d50*/                   LEA R8, P1, R53.reuse, UR12, 0x1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2d60*/                   LEA R6, P0, R53.reuse, UR8, 0x2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2d70*/                   LEA.HI.X.SX32 R9, R53.reuse, UR13, 0x1, P1 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        /*2d80*/                   CS2R R2, SRZ ;
        /*2d90*/                   LEA.HI.X.SX32 R7, R53, UR9, 0x2, P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2da0*/                   IMAD.SHL.U32 R15, R16.reuse, 0x4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*2db0*/                   SHF.R.U32.HI R11, RZ, 0x3, R16 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2dc0*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        // Load the optional contiguous row bias.
        /*2dd0*/              @!P2 LDG.E R0, desc[UR10][R8.64] ;
        /*2de0*/              @!P3 LDG.E R14, desc[UR10][R8.64+0x40] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 98
        // Load row scales as consecutive FP32 elements.
        /*2df0*/              @!P2 LDG.E.64 R4, desc[UR10][R6.64] ;
        /*2e00*/              @!P3 LDG.E.64 R2, desc[UR10][R6.64+0x80] ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2e10*/                   LOP3.LUT R17, R16.reuse, 0x7, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2e20*/                   IMAD.SHL.U32 R9, R16.reuse, 0x20, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*2e30*/                   LOP3.LUT R8, R16, 0xf, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2e40*/                   LOP3.LUT R15, R15, 0x40, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*2e50*/                   SGXT.U32 R11, R11, 0x4 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2e60*/                   LEA.HI R15, R18, R15, RZ, 0x1f ;
	//## File "py/inkling_kernels/gemv_q8.py", line 86
        /*2e70*/                   IMAD.SHL.U32 R6, R8, 0x10, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 82
        /*2e80*/                   LEA R7, R17, UR5, 0x3 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*2e90*/                   LOP3.LUT R11, R11, R68, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2ea0*/                   ISETP.GE.AND P0, PT, R7, R10, PT ;
        /*2eb0*/                   LOP3.LUT R15, R15, R6, RZ, 0x3c, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2ec0*/                   IMAD R8, R11, UR4, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2ed0*/                   LEA R10, R17, UR6, 0x8 ;
        /*2ee0*/                   ISETP.EQ.U32.AND P0, PT, R11, RZ, !P0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2ef0*/                   IMAD.SHL.U32 R6, R8, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*2f00*/                   LOP3.LUT R25, R54, 0x700, R9, 0xf8, !PT ;
        /*2f10*/                   IMAD.IADD R24, R15, 0x1, R10 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 102
        /*2f20*/                   IMAD.SHL.U32 R9, R7.reuse, 0x2, RZ ;
        /*2f30*/                   IMAD.HI R7, R7, 0x2, RZ ;
        /*2f40*/                   IADD3 R6, P1, P2, R9, UR8, R6 ;
        /*2f50*/                   IMAD.HI R8, R8, 0x2, RZ ;
        /*2f60*/                   IADD3.X R7, PT, PT, R7, UR9, R8, P1, P2 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 100
        /*2f70*/                   PRMT R10, R0.reuse, 0x7632, R10 ;
        /*2f80*/                   IMAD.U32 R11, R0, 0x10000, RZ ;
        /*2f90*/                   PRMT R0, R14, 0x7632, R0 ;
        /*2fa0*/                   IMAD.U32 R10, R10, 0x10000, RZ ;
        /*2fb0*/                   IMAD.U32 R15, R14, 0x10000, RZ ;
        /*2fc0*/                   FFMA R9, R4, R12, R11.reuse ;
        /*2fd0*/                   IMAD.U32 R0, R0, 0x10000, RZ ;
        /*2fe0*/                   FFMA R12, R5.reuse, R13, R10.reuse ;
        /*2ff0*/                   FFMA R4, R4, R36, R11 ;
        /*3000*/                   FFMA R19, R2.reuse, R22, R15.reuse ;
        /*3010*/                   FFMA R5, R5, R37, R10 ;
        /*3020*/                   FFMA R18, R2, R20, R15 ;
        /*3030*/                   FFMA R21, R3.reuse, R21, R0.reuse ;
        /*3040*/                   FFMA R22, R3, R23, R0 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 83
        /*3050*/                   LOP3.LUT R0, R16, 0x78, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/gemv_q8.py", line 103
        // Pack the FP32 output into BF16 after scaling and bias.
        /*3060*/                   F2FP.BF16.F32.PACK_AB R16, R5, R4 ;
        /*3070*/                   F2FP.BF16.F32.PACK_AB R17, R12, R9 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*3080*/                   IMAD.SHL.U32 R0, R0, 0x2, RZ ;
	//## File "py/inkling_kernels/gemv_q8.py", line 103
        /*3090*/                   F2FP.BF16.F32.PACK_AB R18, R21, R18 ;
        /*30a0*/                   F2FP.BF16.F32.PACK_AB R19, R22, R19 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 104
        /*30b0*/                   LOP3.LUT R0, R25, R0, RZ, 0x3c, !PT ;
        /*30c0*/                   STSM.16.M88.4 [R24], R16 ;
        /*30d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*30e0*/              @!P0 EXIT ;
        /*30f0*/                   LDS.128 R8, [R0+UR6] ;
        // Commit valid rows and columns of the output tile.
        /*3100*/                   STG.E.128 desc[UR10][R6.64], R8 ;
	//## File "py/inkling_kernels/gemv_q8.py", line 101
        /*3110*/                   EXIT ;
.L_x_2:
        /*3120*/                   BRA `(.L_x_2);
        /*3130*/                   NOP;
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
