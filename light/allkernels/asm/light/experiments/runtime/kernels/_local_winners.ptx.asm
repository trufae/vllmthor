// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/experiments/runtime/kernels/selection.py  |  Entry: _local_winners
//
// Reduce 512 logits to one score and shortlist index. Respect BF16 rounding after the base-plus-bias
// sum and again after cap * tanh(x / cap). Equal maxima favor the lowest column.
//
// Correctness control. Equal maxima across columns 511 and 512 returned column 511. An all-NaN row
// returned column zero. This revision carries the column strides. A faster softcap must preserve
// both BF16 rounding points.
//
// Possible improvement. Try specializing the positive cap or reducing the number of expensive
// softcap evaluations. Compare output IDs near BF16 bin edges, saturation, NaNs and partial tiles.
// Monotonicity alone cannot justify taking argmax before the final BF16 rounding.
//
// 32768 columns, tile 512. Grid (64, rows).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): BASE=*bfloat16, BIAS=*bfloat16,
// VALUES=*float32, INDICES=*int32, base_stride=229376, bias_stride=32768, softcap=30.0, N=32768,
// PARTS=64, BLOCK=512, BASE_COL=1, BIAS_COL=1
// Source SHA-256: 395f4732009c009caf039ccef071c261cfedb8db028a408b415c4a86cbefc443
// Cubin SHA-256:  e4bb6c64e49db96e4e64383c12b4eae857ecb7875bc43fb6c785e217e1a3887f

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._local_winners      --------------------------
	.section	.text._local_winners,"ax",@progbits
	.align	128
        .global         _local_winners
        .type           _local_winners,@function
        .size           _local_winners,(.L_x_13 - _local_winners)
        .other          _local_winners,@"STO_CUDA_ENTRY STV_DEFAULT"
_local_winners:
.text._local_winners:
	//## File "py/light/experiments/runtime/kernels/selection.py", line 10
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*0010*/                   S2R R3, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 15
        /*0020*/                   LDC.64 R12, c[0x0][0x380] ;
        /*0030*/                   LDCU UR4, c[0x0][0x3a0] ;
        /*0040*/                   CS2R R8, SRZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 13
        /*0050*/                   S2R R4, SR_CTAID.Y ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 16
        /*0060*/                   CS2R R10, SRZ ;
        /*0070*/                   LDCU UR5, c[0x0][0x3a4] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 13
        /*0080*/                   S2R R2, SR_CTAID.X ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 16
        /*0090*/                   LDC.64 R14, c[0x0][0x388] ;
        /*00a0*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*00b0*/                   IMAD.SHL.U32 R0, R3, 0x4, RZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 15
        /*00c0*/                   IMAD R6, R4, UR4, RZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*00d0*/                   LOP3.LUT R5, R0, 0x1fc, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 16
        /*00e0*/                   IMAD R7, R4, UR5, RZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 15
        /*00f0*/                   LEA R12, P0, R6, R12, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*0100*/                   IMAD R5, R2, 0x200, R5 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 16
        /*0110*/                   LEA R14, P1, R7, R14, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 15
        /*0120*/                   LEA.HI.X.SX32 R13, R6, R13, 0x1, P0 ;
        /*0130*/                   ISETP.GE.AND P0, PT, R5, 0x8000, PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*0140*/                   LDC R6, c[0x0][0x3a8] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 16
        /*0150*/                   LEA.HI.X.SX32 R15, R7, R15, 0x1, P1 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 15
        /*0160*/                   IMAD.WIDE R12, R5, 0x2, R12 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 16
        /*0170*/                   IMAD.WIDE R14, R5, 0x2, R14 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 15
        // Fetch packed base logits from the row and tile selected by this block.
        /*0180*/              @!P0 LDG.E.64 R8, desc[UR6][R12.64] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 16
        // Fetch the corresponding packed bias logits.
        /*0190*/              @!P0 LDG.E.64 R10, desc[UR6][R14.64] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*01a0*/                   BSSY.RECONVERGENT B0, `(.L_x_0) ;
        /*01b0*/                   FSETP.GEU.AND P1, PT, |R6|.reuse, 1.175494350822287508e-38, PT ;
        /*01c0*/                   FMUL R7, R6.reuse, 0.25 ;
        /*01d0*/                   FSETP.GT.AND P2, PT, |R6|, 8.50705917302346158658e+37, PT ;
        /*01e0*/                   FSEL R7, R7, R6, P2 ;
        /*01f0*/              @!P1 FMUL R7, R7, 16777216 ;
        /*0200*/                   MUFU.RCP R7, R7 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 18
        // A packed multiply by one plus bias implements a BF16-rounded addition.
        /*0210*/                   HFMA2.BF16_V2 R0, R8, 1, 1, R10 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*0220*/                   SHF.L.U32 R8, R0.reuse, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 18
        /*0230*/                   PRMT R0, R0, 0x7632, R0 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*0240*/               @P2 FMUL R8, R8, 0.25 ;
        /*0250*/              @!P1 FMUL R8, R8, 16777216 ;
        /*0260*/                   FMUL R14, R7, R8 ;
        /*0270*/                   IMAD.U32 R8, R0, 0x10000, RZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 18
        /*0280*/                   HADD2.BF16_V2 R0, R9, R11 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*0290*/                   FADD.FTZ R15, -RZ, |R14| ;
        /*02a0*/               @P2 FMUL R8, R8, 0.25 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 18
        /*02b0*/                   PRMT R13, R0.reuse, 0x7632, R13 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*02c0*/                   IMAD.U32 R10, R0, 0x10000, RZ ;
        /*02d0*/                   FSETP.GE.AND P3, PT, R15, 0.60000002384185791016, PT ;
        /*02e0*/              @!P1 FMUL R8, R8, 16777216 ;
        /*02f0*/                   FMUL R8, R7, R8 ;
        /*0300*/              @!P3 BRA `(.L_x_1) ;
        /*0310*/                   FMUL R0, R15.reuse, 2.8853900432586669922 ;
        /*0320*/                   MOV R12, 0x3f800000 ;
        /*0330*/                   FSETP.GE.AND P3, PT, R15, 9.010913848876953125, PT ;
        // Part of the piecewise tanh evaluation. Approximation changes can move a value across a BF16
        // boundary.
        /*0340*/                   MUFU.EX2 R0, R0 ;
        /*0350*/                   FADD R11, R0, 1 ;
        /*0360*/                   MUFU.RCP R11, R11 ;
        /*0370*/                   FFMA.FTZ R9, R11, -2, R12 ;
        /*0380*/                   FSEL R9, R9, 1, !P3 ;
        /*0390*/                   LOP3.LUT R9, R9, 0x80000000, R14, 0xf8, !PT ;
        /*03a0*/                   BRA `(.L_x_2) ;
.L_x_1:
        /*03b0*/                   IMAD.MOV.U32 R0, RZ, RZ, 0x3c80f082 ;
        /*03c0*/                   FMUL R9, R14, R14 ;
        /*03d0*/                   FFMA.FTZ R0, R9, R0, -0.052303962409496307373 ;
        /*03e0*/                   FFMA.FTZ R0, R9, R0, 0.1331529766321182251 ;
        /*03f0*/                   FFMA.FTZ R0, R9, R0, -0.33332768082618713379 ;
        /*0400*/                   FFMA.FTZ R0, R9, R0, RZ ;
        /*0410*/                   FFMA.FTZ R9, R14, R0, R14 ;
.L_x_2:
        /*0420*/                   BSYNC.RECONVERGENT B0 ;
.L_x_0:
        /*0430*/                   FADD.FTZ R15, -RZ, |R8| ;
        /*0440*/               @P2 FMUL R10, R10, 0.25 ;
        /*0450*/                   BSSY.RECONVERGENT B0, `(.L_x_3) ;
        /*0460*/                   IMAD.U32 R12, R13, 0x10000, RZ ;
        /*0470*/                   FSETP.GE.AND P3, PT, R15, 0.60000002384185791016, PT ;
        /*0480*/              @!P1 FMUL R10, R10, 16777216 ;
        /*0490*/                   FMUL R10, R7, R10 ;
        /*04a0*/              @!P3 BRA `(.L_x_4) ;
        /*04b0*/                   FMUL R0, R15.reuse, 2.8853900432586669922 ;
        /*04c0*/                   MOV R14, 0x3f800000 ;
        /*04d0*/                   FSETP.GE.AND P3, PT, R15, 9.010913848876953125, PT ;
        /*04e0*/                   MUFU.EX2 R0, R0 ;
        /*04f0*/                   FADD R13, R0, 1 ;
        /*0500*/                   MUFU.RCP R13, R13 ;
        /*0510*/                   FFMA.FTZ R11, R13, -2, R14 ;
        /*0520*/                   FSEL R11, R11, 1, !P3 ;
        /*0530*/                   LOP3.LUT R11, R11, 0x80000000, R8, 0xf8, !PT ;
        /*0540*/                   BRA `(.L_x_5) ;
.L_x_4:
        /*0550*/                   IMAD.MOV.U32 R0, RZ, RZ, 0x3c80f082 ;
        /*0560*/                   FMUL R11, R8, R8 ;
        /*0570*/                   FFMA.FTZ R0, R11, R0, -0.052303962409496307373 ;
        /*0580*/                   FFMA.FTZ R0, R11, R0, 0.1331529766321182251 ;
        /*0590*/                   FFMA.FTZ R0, R11, R0, -0.33332768082618713379 ;
        /*05a0*/                   FFMA.FTZ R11, R11, R0, RZ ;
        /*05b0*/                   FFMA.FTZ R11, R8, R11, R8 ;
.L_x_5:
        /*05c0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_3:
        /*05d0*/                   FADD.FTZ R14, -RZ, |R10| ;
        /*05e0*/               @P2 FMUL R12, R12, 0.25 ;
        /*05f0*/                   BSSY.RECONVERGENT B0, `(.L_x_6) ;
        /*0600*/                   FSETP.GE.AND P2, PT, R14, 0.60000002384185791016, PT ;
        /*0610*/              @!P1 FMUL R12, R12, 16777216 ;
        /*0620*/                   FMUL R7, R7, R12 ;
        /*0630*/              @!P2 BRA `(.L_x_7) ;
        /*0640*/                   FMUL R0, R14.reuse, 2.8853900432586669922 ;
        /*0650*/                   IMAD.MOV.U32 R13, RZ, RZ, 0x3f800000 ;
        /*0660*/                   FSETP.GE.AND P1, PT, R14, 9.010913848876953125, PT ;
        /*0670*/                   MUFU.EX2 R0, R0 ;
        /*0680*/                   FADD R8, R0, 1 ;
        /*0690*/                   MUFU.RCP R8, R8 ;
        /*06a0*/                   FFMA.FTZ R12, R8, -2, R13 ;
        /*06b0*/                   FSEL R13, R12, 1, !P1 ;
        /*06c0*/                   LOP3.LUT R13, R13, 0x80000000, R10, 0xf8, !PT ;
        /*06d0*/                   BRA `(.L_x_8) ;
.L_x_7:
        /*06e0*/                   HFMA2 R0, -RZ, RZ, 1.125, -9232 ;
        /*06f0*/                   FMUL R13, R10, R10 ;
        /*0700*/                   FFMA.FTZ R0, R13, R0, -0.052303962409496307373 ;
        /*0710*/                   FFMA.FTZ R0, R13, R0, 0.1331529766321182251 ;
        /*0720*/                   FFMA.FTZ R0, R13, R0, -0.33332768082618713379 ;
        /*0730*/                   FFMA.FTZ R13, R13, R0, RZ ;
        /*0740*/                   FFMA.FTZ R13, R10, R13, R10 ;
.L_x_8:
        /*0750*/                   BSYNC.RECONVERGENT B0 ;
.L_x_6:
        /*0760*/                   FADD.FTZ R12, -RZ, |R7| ;
        /*0770*/                   BSSY.RECONVERGENT B0, `(.L_x_9) ;
        /*0780*/                   FSETP.GE.AND P1, PT, R12, 0.60000002384185791016, PT ;
        /*0790*/              @!P1 BRA `(.L_x_10) ;
        /*07a0*/                   FMUL R0, R12.reuse, 2.8853900432586669922 ;
        /*07b0*/                   IMAD.MOV.U32 R15, RZ, RZ, 0x3f800000 ;
        /*07c0*/                   FSETP.GE.AND P1, PT, R12, 9.010913848876953125, PT ;
        /*07d0*/                   MUFU.EX2 R0, R0 ;
        /*07e0*/                   FADD R8, R0, 1 ;
        /*07f0*/                   MUFU.RCP R8, R8 ;
        /*0800*/                   FFMA.FTZ R10, R8, -2, R15 ;
        /*0810*/                   FSEL R10, R10, 1, !P1 ;
        /*0820*/                   LOP3.LUT R7, R10, 0x80000000, R7, 0xf8, !PT ;
        /*0830*/                   BRA `(.L_x_11) ;
.L_x_10:
        /*0840*/                   MOV R0, 0x3c80f082 ;
        /*0850*/                   FMUL R15, R7, R7 ;
        /*0860*/                   FFMA.FTZ R0, R15, R0, -0.052303962409496307373 ;
        /*0870*/                   FFMA.FTZ R0, R15, R0, 0.1331529766321182251 ;
        /*0880*/                   FFMA.FTZ R0, R15, R0, -0.33332768082618713379 ;
        /*0890*/                   FFMA.FTZ R0, R15, R0, RZ ;
        /*08a0*/                   FFMA.FTZ R7, R7, R0, R7 ;
.L_x_11:
        /*08b0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_9:
        /*08c0*/                   FMUL R11, R11, R6.reuse ;
        /*08d0*/                   FMUL R9, R9, R6.reuse ;
        /*08e0*/                   FMUL R7, R7, R6.reuse ;
        /*08f0*/                   FMUL R13, R13, R6 ;
	//## File "triton/language/standard.py", line 191
        /*0900*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*0910*/                   F2F.BF16.F32 R10, R9 ;
	//## File "triton/language/standard.py", line 191
        /*0920*/                   UMOV UR4, 0x400 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*0930*/                   F2F.BF16.F32 R11, R11 ;
        /*0940*/                   F2F.BF16.F32 R7, R7 ;
        /*0950*/                   IMAD.U32 R12, R11, 0x10000, RZ ;
        /*0960*/                   F2F.BF16.F32 R8, R13 ;
	//## File "triton/language/standard.py", line 191
        /*0970*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*0980*/                   PRMT R13, R10, 0x5410, R11 ;
        /*0990*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
        /*09a0*/                   HSETP2.BF16_V2.NAN.AND P1, P2, R13, R13, PT ;
        /*09b0*/                   PRMT R9, R8.reuse, 0x5410, R7 ;
        /*09c0*/                   IMAD.U32 R7, R7, 0x10000, RZ ;
        /*09d0*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 20
        // Replace an invalid column or NaN score with negative infinity.
        /*09e0*/                   FSEL R12, R12, -INF , !P2 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 19
        /*09f0*/                   HSETP2.BF16_V2.NAN.AND P3, P4, R9, R9, PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 20
        /*0a00*/                   FSEL R10, R10, -INF , !P1 ;
        /*0a10*/                   FSEL R18, R12, -INF , !P0 ;
        /*0a20*/                   FSEL R7, R7, -INF , !P4 ;
        /*0a30*/                   FSEL R8, R8, -INF , !P3 ;
        /*0a40*/                   FSEL R15, R10, -INF , !P0 ;
        /*0a50*/                   FSEL R14, R7, -INF , !P0 ;
        /*0a60*/                   FSEL R16, R8, -INF , !P0 ;
	//## File "triton/language/standard.py", line 170
        /*0a70*/                   FMNMX R7, R18, R15, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0a80*/                   LOP3.LUT P2, RZ, R3, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 170
        /*0a90*/                   FMNMX3 R7, R7, R16, R14, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0aa0*/                   LOP3.LUT P0, RZ, R3, 0x3, RZ, 0xc0, !PT ;
        /*0ab0*/                   SHFL.BFLY PT, R8, R7, 0x10, 0x1f ;
	//## File "triton/language/standard.py", line 170
        /*0ac0*/                   FMNMX R9, R7, R8, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0ad0*/                   SHF.R.U32.HI R7, RZ, 0x3, R3 ;
        /*0ae0*/                   SHFL.BFLY PT, R8, R9, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 170
        /*0af0*/                   FMNMX R10, R9, R8, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0b00*/                   SHFL.BFLY PT, R11, R10, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 170
        /*0b10*/                   FMNMX R11, R10, R11, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0b20*/                   LOP3.LUT R10, R7, 0xc, RZ, 0xc0, !PT ;
        /*0b30*/                   SHFL.BFLY PT, R8, R11, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 170
        /*0b40*/                   FMNMX R12, R11, R8, !PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*0b50*/                   LOP3.LUT R8, R3, 0x7f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0b60*/                   SHFL.BFLY PT, R13, R12, 0x1, 0x1f ;
        /*0b70*/                   ISETP.GE.U32.AND P1, PT, R8.reuse, 0x4, PT ;
        /*0b80*/                   LEA R7, R8.reuse, UR4, 0x2 ;
        /*0b90*/                   ISETP.LT.U32.AND P0, PT, R8, 0x4, !P0 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*0ba0*/                   IADD3 R8, PT, PT, R5, 0x3, RZ ;
	//## File "triton/language/standard.py", line 170
        /*0bb0*/                   FMNMX R13, R12, R13, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0bc0*/              @!P2 STS [R10+UR4], R13 ;
        /*0bd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0be0*/              @!P1 LDS R6, [R7] ;
        /*0bf0*/                   SHFL.BFLY PT, R9, R6, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 170
        /*0c00*/                   FMNMX R9, R6, R9, !PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*0c10*/                   IADD3 R6, PT, PT, R5, 0x1, RZ ;
	//## File "triton/language/standard.py", line 191
        /*0c20*/                   SHFL.BFLY PT, R12, R9, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 170
        /*0c30*/                   FMNMX R12, R9, R12, !PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*0c40*/                   IADD3 R9, PT, PT, R5, 0x2, RZ ;
	//## File "triton/language/standard.py", line 191
        /*0c50*/               @P0 STS [R7], R12 ;
        /*0c60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0c70*/                   LDS R11, [UR4] ;
	//## File "triton/language/standard.py", line 250
        /*0c80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 22
        // Select matching columns for the minimum-index tie break.
        /*0c90*/                   FSETP.NEU.AND P3, PT, R18, R11, PT ;
        /*0ca0*/                   FSETP.NEU.AND P4, PT, R14, R11.reuse, PT ;
        /*0cb0*/                   FSETP.NEU.AND P6, PT, R16, R11.reuse, PT ;
        /*0cc0*/                   FSETP.NEU.AND P5, PT, R15, R11, PT ;
        /*0cd0*/                   SEL R13, R6, 0x8000, !P3 ;
        /*0ce0*/                   SEL R8, R8, 0x8000, !P4 ;
        /*0cf0*/                   SEL R9, R9, 0x8000, !P6 ;
        /*0d00*/                   SEL R6, R5, 0x8000, !P5 ;
	//## File "triton/language/standard.py", line 250
        /*0d10*/                   IMNMX R8, R8, R13, PT ;
        /*0d20*/                   IMNMX R9, R9, R6, PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 14
        /*0d30*/                   SHF.R.U32.HI R6, RZ, 0x5, R3 ;
	//## File "triton/language/standard.py", line 250
        /*0d40*/                   IMNMX R5, R8, R9, PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 23
        /*0d50*/                   SHF.L.U32 R15, R4, 0x6, RZ ;
	//## File "triton/language/standard.py", line 250
        /*0d60*/                   REDUX.MIN.S32 UR5, R5 ;
        /*0d70*/                   IMAD.U32 R17, RZ, RZ, UR5 ;
        /*0d80*/              @!P2 STS [R10+UR4], R17 ;
        /*0d90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0da0*/              @!P1 LDS R0, [R7] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 23
        /*0db0*/                   LOP3.LUT P1, RZ, R6, 0x1f, R3, 0xf8, !PT ;
	//## File "triton/language/standard.py", line 250
        /*0dc0*/                   SHFL.BFLY PT, R9, R0, 0x2, 0x1f ;
        /*0dd0*/                   IMNMX R12, R0, R9, PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 23
        /*0de0*/                   LDC.64 R8, c[0x0][0x390] ;
	//## File "triton/language/standard.py", line 250
        /*0df0*/                   SHFL.BFLY PT, R13, R12, 0x1, 0x1f ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 23
        /*0e00*/                   IMAD.WIDE.U32 R4, R15, 0x4, R8 ;
        /*0e10*/                   IMNMX R6, R12, R13, PT ;
        /*0e20*/                   IMAD.WIDE.U32 R4, R2, 0x4, R4 ;
	//## File "triton/language/standard.py", line 250
        /*0e30*/               @P0 STS [R7], R6 ;
        /*0e40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 23
        // Write the tile maximum to VALUES.
        /*0e50*/              @!P1 STG.E desc[UR6][R4.64], R11 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 24
        /*0e60*/               @P1 EXIT ;
	//## File "triton/language/standard.py", line 250
        /*0e70*/                   LDS R3, [UR4] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 24
        /*0e80*/                   LDC.64 R4, c[0x0][0x398] ;
        /*0e90*/                   IMAD.WIDE.U32 R4, R15, 0x4, R4 ;
        /*0ea0*/                   IMAD.WIDE.U32 R4, R2, 0x4, R4 ;
        // Write the first matching shortlist column to INDICES.
        /*0eb0*/                   STG.E desc[UR6][R4.64], R3 ;
        /*0ec0*/                   EXIT ;
.L_x_12:
        /*0ed0*/                   BRA `(.L_x_12);
        /*0ee0*/                   NOP;
        /*0ef0*/                   NOP;
        /*0f00*/                   NOP;
        /*0f10*/                   NOP;
        /*0f20*/                   NOP;
        /*0f30*/                   NOP;
        /*0f40*/                   NOP;
        /*0f50*/                   NOP;
        /*0f60*/                   NOP;
        /*0f70*/                   NOP;
.L_x_13:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
