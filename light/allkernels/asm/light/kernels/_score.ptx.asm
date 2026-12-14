// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/kernels/shortlist.py  |  Entry: _score
//
// Score 16 shortlist candidates per block from the folded weights and latent vector. Add base and
// bias, subtract the repetition penalty, then return the best FP32 score and earliest row in this
// tile.
//
// Confirmed numerical difference from the eager FP32 oracle. At penalty 0.7, count 5 and base 3.5
// the fused subtract leaves +2^-24. A tie with row zero becomes a win for row one. Invalid scores
// are already mapped to negative infinity in this snapshot.
//
// Tested repair for the example. Round just penalty * count with libdevice.mul_rn before
// subtracting. Compare first-tie IDs and count updates before evaluating speed. This leaves the FP32
// reduction and BF16 inputs alone.
//
// 12288 candidates, 256 coefficients, 16 rows/tile. Grid (768).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Fold=*bfloat16, Latent=*bfloat16,
// Base=*bfloat16, Bias=*bfloat16, Counts=*float32, Winners=*int32, Scores=*float32, size=12288,
// penalty=0.7, ROWS=16, RANK=256, FOLD_ROW=256, FOLD_COL=1, COUNT_STRIDE=1
// Source SHA-256: 76af7efd01fe9e26afb4475f4f82587224abca51f6cbfeb3929958f70eaaa2e9
// Cubin SHA-256:  45fafbfa7bc77f72279ff3f9313268239c4be5bb64a7a48b1a6e269078a59f10

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._score              --------------------------
	.section	.text._score,"ax",@progbits
	.align	128
        .global         _score
        .type           _score,@function
        .size           _score,(.L_x_1 - _score)
        .other          _score,@"STO_CUDA_ENTRY STV_DEFAULT"
_score:
.text._score:
	//## File "py/light/kernels/shortlist.py", line 9
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0010*/                   S2R R26, SR_TID.X ;
	//## File "py/light/kernels/shortlist.py", line 15
        /*0020*/                   LDCU.64 UR4, c[0x0][0x388] ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0030*/                   S2R R27, SR_CTAID.X ;
        /*0040*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*0050*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "py/light/kernels/shortlist.py", line 13
        /*0060*/                   IMAD.SHL.U32 R2, R26, 0x2, RZ ;
        /*0070*/                   LOP3.LUT R2, R2, 0xfe, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/shortlist.py", line 15
        /*0080*/                   LEA R32, P0, R2, UR4, 0x1 ;
        /*0090*/                   LEA.HI.X R33, R2, UR5, RZ, 0x1, P0 ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*00a0*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "py/light/kernels/shortlist.py", line 15
        /*00b0*/                   LDG.E R32, desc[UR6][R32.64] ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*00c0*/                   SHF.R.U32.HI R28, RZ, 0x5, R26 ;
        /*00d0*/                   IMAD.SHL.U32 R29, R27, 0x10, RZ ;
        /*00e0*/                   LOP3.LUT R34, R26, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*00f0*/                   CS2R R8, SRZ ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0100*/                   SGXT.U32 R28, R28, 0x2 ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*0110*/                   CS2R R10, SRZ ;
        /*0120*/                   SHF.L.U32 R15, R34, 0x3, RZ ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0130*/                   LOP3.LUT R29, R28, R29, RZ, 0xfc, !PT ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*0140*/                   ISETP.GE.AND P1, PT, R29.reuse, UR8, PT ;
        /*0150*/                   IMAD.SHL.U32 R2, R29.reuse, 0x100, RZ ;
        /*0160*/                   LEA R4, P0, R29.reuse, UR4, 0x9 ;
        /*0170*/                   CS2R R16, SRZ ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0180*/                   LOP3.LUT R25, R29.reuse, 0x4, RZ, 0xfc, !PT ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*0190*/                   CS2R R18, SRZ ;
        /*01a0*/                   LEA.HI.X.SX32 R5, R2, UR5, 0x1, P0 ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*01b0*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*01c0*/                   LOP3.LUT R30, R29, 0xc, RZ, 0xfc, !PT ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*01d0*/                   IMAD.SHL.U32 R3, R25, 0x100, RZ ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*01e0*/                   LOP3.LUT R31, R29, 0x8, RZ, 0xfc, !PT ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*01f0*/                   IMAD.WIDE.U32 R12, R15, 0x2, R4 ;
        /*0200*/                   LEA R22, P0, R25, UR4, 0x9 ;
        /*0210*/                   SHF.L.U32 R6, R31.reuse, 0x8, RZ ;
        /*0220*/                   IMAD.SHL.U32 R7, R30.reuse, 0x100, RZ ;
        // Read the folded weight rows. This specialization has a packed inner dimension.
        /*0230*/              @!P1 LDG.E.128 R8, desc[UR6][R12.64] ;
        /*0240*/                   LEA R2, P2, R31, UR4, 0x9 ;
        /*0250*/                   LEA R20, P3, R30, UR4, 0x9 ;
        /*0260*/                   LEA.HI.X.SX32 R23, R3, UR5, 0x1, P0 ;
        /*0270*/                   CS2R R4, SRZ ;
        /*0280*/                   LEA.HI.X.SX32 R3, R6, UR5, 0x1, P2 ;
        /*0290*/                   LEA.HI.X.SX32 R21, R7, UR5, 0x1, P3 ;
        /*02a0*/                   CS2R R6, SRZ ;
        /*02b0*/                   IMAD.WIDE.U32 R22, R15, 0x2, R22 ;
        /*02c0*/                   IMAD.WIDE.U32 R2, R15.reuse, 0x2, R2 ;
        /*02d0*/              @!P1 LDG.E.128 R4, desc[UR6][R22.64] ;
        /*02e0*/                   CS2R R12, SRZ ;
        /*02f0*/                   IMAD.WIDE.U32 R20, R15, 0x2, R20 ;
        /*0300*/                   CS2R R14, SRZ ;
        /*0310*/              @!P1 LDG.E.128 R16, desc[UR6][R2.64] ;
        /*0320*/              @!P1 LDG.E.128 R12, desc[UR6][R20.64] ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*0330*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0340*/                   SHF.R.U32.HI R33, RZ, 0x5, R26 ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*0350*/                   UMOV UR4, 0x400 ;
        /*0360*/                   SHF.L.U32 R23, R26, 0x4, RZ ;
        /*0370*/                   IMAD.SHL.U32 R22, R33, 0x80, RZ ;
        /*0380*/                   LOP3.LUT R22, R22, 0x1f0, R23, 0xc8, !PT ;
        /*0390*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*03a0*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*03b0*/                   IADD3 R37, PT, PT, R22, UR4, RZ ;
        /*03c0*/                   LEA R22, R34, UR4, 0x4 ;
        /*03d0*/                   STSM.16.M88 [R37], R32 ;
        /*03e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*03f0*/                   LDS.128 R20, [R22] ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*0400*/                   PRMT R2, R8, 0x7632, R2 ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*0410*/                   SHF.L.U32 R3, R2, 0x10, RZ ;
        /*0420*/                   PRMT R34, R20, 0x7632, R34 ;
        /*0430*/                   IMAD.U32 R2, R34, 0x10000, RZ ;
        /*0440*/                   FMUL R3, R3, R2 ;
	//## File "triton/language/standard.py", line 263
        // Accumulate BF16 products into partial FP32 dot products.
        /*0450*/                   FHFMA.BF16 R8, R20, R8, R3.reuse ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*0460*/                   PRMT R3, R4, 0x7632, R3 ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*0470*/                   SHF.L.U32 R35, R3, 0x10, RZ ;
	//## File "py/light/kernels/shortlist.py", line 14
        /*0480*/                   PRMT R3, R16, 0x7632, R3 ;
        /*0490*/                   PRMT R32, R12, 0x7632, R32 ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*04a0*/                   FMUL R35, R35, R2 ;
        /*04b0*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
        /*04c0*/                   SHF.L.U32 R37, R32, 0x10, RZ ;
	//## File "triton/language/standard.py", line 263
        /*04d0*/                   FHFMA.BF16 R4, R20, R4, R35 ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*04e0*/                   FMUL R3, R3, R2 ;
	//## File "triton/language/standard.py", line 263
        /*04f0*/                   FHFMA.BF16 R4, R21, R5.reuse, R4 ;
	//## File "py/light/kernels/shortlist.py", line 16
        /*0500*/                   FMUL R37, R37, R2 ;
	//## File "triton/language/standard.py", line 263
        /*0510*/                   FHFMA.BF16 R16, R20, R16, R3 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0520*/                   LDC.64 R2, c[0x0][0x390] ;
	//## File "triton/language/standard.py", line 263
        /*0530*/                   FHFMA.BF16 R35, R21.H1, R5.H1, R4 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0540*/                   LDC.64 R4, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 263
        /*0550*/                   FHFMA.BF16 R8, R21.reuse, R9, R8 ;
        /*0560*/                   FHFMA.BF16 R12, R20, R12, R37 ;
        /*0570*/                   FHFMA.BF16 R16, R21.reuse, R17, R16 ;
        /*0580*/                   FHFMA.BF16 R9, R21.reuse.H1, R9.H1, R8 ;
        /*0590*/                   FHFMA.BF16 R12, R21.reuse, R13, R12 ;
        /*05a0*/                   FHFMA.BF16 R17, R21.reuse.H1, R17.H1, R16 ;
        /*05b0*/                   FHFMA.BF16 R9, R22.reuse, R10, R9 ;
        /*05c0*/                   FHFMA.BF16 R13, R21.H1, R13.H1, R12 ;
        /*05d0*/                   FHFMA.BF16 R17, R22.reuse, R18, R17 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*05e0*/                   PRMT R16, RZ, 0x7610, R16 ;
	//## File "triton/language/standard.py", line 263
        /*05f0*/                   FHFMA.BF16 R10, R22.H1, R10.H1, R9 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0600*/                   PRMT R12, RZ, 0x7610, R12 ;
        /*0610*/                   IMAD.WIDE R8, R29, 0x2, R2 ;
	//## File "triton/language/standard.py", line 263
        /*0620*/                   FHFMA.BF16 R3, R22.reuse, R14, R13 ;
        /*0630*/                   FHFMA.BF16 R18, R22.reuse.H1, R18.H1, R17 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0640*/                   PRMT R13, RZ, 0x7610, R13 ;
	//## File "triton/language/standard.py", line 263
        /*0650*/                   FHFMA.BF16 R35, R22.reuse, R6.reuse, R35 ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0660*/                   PRMT R32, RZ, 0x7610, R32 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0670*/              @!P1 LDG.E.U16 R16, desc[UR6][R8.64+0x8] ;
        /*0680*/                   PRMT R14, RZ, 0x7610, R14 ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0690*/                   IMAD.WIDE R4, R29.reuse, 0x2, R4 ;
        /*06a0*/                   PRMT R17, RZ, 0x7610, R17 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*06b0*/              @!P1 LDG.E.U16 R12, desc[UR6][R8.64] ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*06c0*/                   PRMT R20, RZ, 0x7610, R20 ;
	//## File "triton/language/standard.py", line 263
        /*06d0*/                   FHFMA.BF16 R6, R22.reuse.H1, R6.H1, R35 ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*06e0*/                   PRMT R21, RZ, 0x7610, R21 ;
	//## File "triton/language/standard.py", line 263
        /*06f0*/                   FHFMA.BF16 R22, R22.H1, R14.H1, R3 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0700*/              @!P1 LDG.E.U16 R13, desc[UR6][R8.64+0x18] ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*0710*/                   LEA R2, P0, R29, UR8, 0x2 ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0720*/              @!P1 LDG.E.U16 R32, desc[UR6][R4.64+0x8] ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*0730*/                   CS2R R34, SRZ ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0740*/              @!P1 LDG.E.U16 R14, desc[UR6][R8.64+0x10] ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*0750*/                   LEA.HI.X.SX32 R3, R29, UR9, 0x2, P0 ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0760*/              @!P1 LDG.E.U16 R17, desc[UR6][R4.64] ;
        /*0770*/              @!P1 LDG.E.U16 R20, desc[UR6][R4.64+0x18] ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*0780*/                   CS2R R8, SRZ ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0790*/              @!P1 LDG.E.U16 R21, desc[UR6][R4.64+0x10] ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*07a0*/              @!P1 LDG.E R35, desc[UR6][R2.64] ;
        /*07b0*/              @!P1 LDG.E R34, desc[UR6][R2.64+0x10] ;
        /*07c0*/              @!P1 LDG.E R9, desc[UR6][R2.64+0x20] ;
        /*07d0*/              @!P1 LDG.E R8, desc[UR6][R2.64+0x30] ;
	//## File "triton/language/standard.py", line 263
        /*07e0*/                   FHFMA.BF16 R6, R23.reuse, R7, R6 ;
        /*07f0*/                   FHFMA.BF16 R10, R23.reuse, R11, R10 ;
        /*0800*/                   FHFMA.BF16 R18, R23.reuse, R19, R18 ;
        /*0810*/                   FHFMA.BF16 R22, R23.reuse, R15, R22 ;
        /*0820*/                   FHFMA.BF16 R7, R23.reuse.H1, R7.H1, R6 ;
        /*0830*/                   FHFMA.BF16 R10, R23.reuse.H1, R11.H1, R10 ;
        /*0840*/                   FHFMA.BF16 R18, R23.reuse.H1, R19.H1, R18 ;
        /*0850*/                   FHFMA.BF16 R22, R23.H1, R15.H1, R22 ;
	//## File "triton/language/standard.py", line 293
        // Exchange partial sums across warp lanes.
        /*0860*/                   SHFL.BFLY PT, R4, R7, 0x10, 0x1f ;
        /*0870*/                   SHFL.BFLY PT, R5, R10, 0x10, 0x1f ;
        /*0880*/                   SHFL.BFLY PT, R3, R18, 0x10, 0x1f ;
        /*0890*/                   SHFL.BFLY PT, R15, R22, 0x10, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*08a0*/                   FADD R4, R7, R4 ;
        /*08b0*/                   FADD R5, R10, R5 ;
        /*08c0*/                   FADD R11, R18, R3 ;
	//## File "triton/language/standard.py", line 293
        /*08d0*/                   SHFL.BFLY PT, R2, R5, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*08e0*/                   FADD R19, R22, R15 ;
	//## File "triton/language/standard.py", line 293
        /*08f0*/                   SHFL.BFLY PT, R3, R4, 0x8, 0x1f ;
        /*0900*/                   SHFL.BFLY PT, R36, R11, 0x8, 0x1f ;
        /*0910*/                   SHFL.BFLY PT, R10, R19, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0920*/                   FADD R2, R5, R2 ;
        /*0930*/                   FADD R6, R4, R3 ;
	//## File "triton/language/standard.py", line 293
        /*0940*/                   SHFL.BFLY PT, R3, R2, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0950*/                   FADD R36, R11, R36 ;
	//## File "triton/language/standard.py", line 293
        /*0960*/                   SHFL.BFLY PT, R7, R6, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0970*/                   FADD R18, R19, R10 ;
	//## File "triton/language/standard.py", line 293
        /*0980*/                   SHFL.BFLY PT, R15, R36, 0x4, 0x1f ;
        /*0990*/                   SHFL.BFLY PT, R5, R18, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*09a0*/                   FADD R3, R2, R3 ;
        /*09b0*/                   FADD R7, R6, R7 ;
	//## File "triton/language/standard.py", line 293
        /*09c0*/                   SHFL.BFLY PT, R4, R3, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*09d0*/                   FADD R15, R36, R15 ;
	//## File "triton/language/standard.py", line 293
        /*09e0*/                   SHFL.BFLY PT, R10, R7, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*09f0*/                   FADD R19, R18, R5 ;
	//## File "triton/language/standard.py", line 293
        /*0a00*/                   SHFL.BFLY PT, R6, R15, 0x2, 0x1f ;
        /*0a10*/                   SHFL.BFLY PT, R22, R19, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0a20*/                   FADD R4, R3, R4 ;
        /*0a30*/                   FADD R10, R7, R10 ;
	//## File "triton/language/standard.py", line 293
        /*0a40*/                   SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0a50*/                   FADD R2, R15, R6 ;
	//## File "triton/language/standard.py", line 293
        /*0a60*/                   SHFL.BFLY PT, R11, R10, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0a70*/                   FADD R22, R19, R22 ;
	//## File "triton/language/standard.py", line 293
        /*0a80*/                   SHFL.BFLY PT, R7, R2, 0x1, 0x1f ;
        /*0a90*/                   SHFL.BFLY PT, R3, R22, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0aa0*/                   FADD R5, R4, R5 ;
        /*0ab0*/                   FADD R11, R10, R11 ;
        /*0ac0*/                   FADD R7, R2, R7 ;
        /*0ad0*/                   FADD R2, R22, R3 ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0ae0*/                   LOP3.LUT R6, R26, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0af0*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, PT ;
        /*0b00*/                   LEA R28, R28, UR4, 0x2 ;
	//## File "py/light/kernels/shortlist.py", line 12
        /*0b10*/                   LOP3.LUT R4, R26, 0x7f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0b20*/                   LEA R6, R4, UR4, 0x2 ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0b30*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
        /*0b40*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*0b50*/                   FADD R11, R11, R16 ;
        /*0b60*/                   FADD R12, R5, R12 ;
        /*0b70*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0b80*/                   SHF.L.U32 R32, R32, 0x10, RZ ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0b90*/                   IMAD.U32 R14, R14, 0x10000, RZ ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0ba0*/                   IMAD.U32 R17, R17, 0x10000, RZ ;
	//## File "py/light/kernels/shortlist.py", line 17
        /*0bb0*/                   FADD R14, R7, R14 ;
        /*0bc0*/                   FADD R13, R2, R13 ;
	//## File "py/light/kernels/shortlist.py", line 18
        /*0bd0*/                   FADD R11, R11, R32 ;
        /*0be0*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
        /*0bf0*/                   FADD R12, R12, R17 ;
        /*0c00*/                   IMAD.U32 R21, R21, 0x10000, RZ ;
        /*0c10*/                   FADD R13, R13, R20 ;
        /*0c20*/                   FADD R14, R14, R21 ;
	//## File "py/light/kernels/shortlist.py", line 19
        // This fuses the repetition product with subtraction. Separate FP32 product rounding changes the tie
        // case.
        /*0c30*/                   FFMA R35, R35, -UR5, R12 ;
        /*0c40*/                   FFMA R34, R34, -UR5, R11 ;
	//## File "triton/language/standard.py", line 191
        /*0c50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/shortlist.py", line 20
        // Detect NaNs before the maximum reduction.
        /*0c60*/                   FSETP.NAN.AND P0, PT, R35, R35, PT ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*0c70*/                   FFMA R9, R9, -UR5, R14 ;
	//## File "py/light/kernels/shortlist.py", line 20
        /*0c80*/                   FSETP.NAN.AND P3, PT, R34, R34, PT ;
	//## File "py/light/kernels/shortlist.py", line 19
        /*0c90*/                   FFMA R8, R8, -UR5, R13 ;
	//## File "py/light/kernels/shortlist.py", line 20
        /*0ca0*/                   FSETP.NAN.AND P4, PT, R9, R9, PT ;
        /*0cb0*/                   FSEL R35, R35, -INF , !P0 ;
        /*0cc0*/                   FSETP.NAN.AND P5, PT, R8, R8, PT ;
        /*0cd0*/                   FSEL R34, R34, -INF , !P3 ;
        /*0ce0*/                   FSEL R9, R9, -INF , !P4 ;
        /*0cf0*/                   FSEL R8, R8, -INF , !P5 ;
        /*0d00*/                   FSEL R35, R35, -INF , !P1 ;
        /*0d10*/                   FSEL R34, R34, -INF , !P1 ;
        /*0d20*/                   FSEL R9, R9, -INF , !P1 ;
        /*0d30*/                   FSEL R8, R8, -INF , !P1 ;
	//## File "triton/language/standard.py", line 170
        /*0d40*/                   FMNMX R2, R34, R35, !PT ;
        /*0d50*/                   FMNMX3 R7, R2, R9, R8, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0d60*/              @!P2 STS [R28], R7 ;
        /*0d70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0d80*/                   ISETP.GE.U32.AND P3, PT, R4, 0x4, PT ;
        /*0d90*/              @!P3 LDS R24, [R6] ;
        /*0da0*/                   SHFL.BFLY PT, R3, R24, 0x2, 0x1f ;
        /*0db0*/                   LOP3.LUT P0, RZ, R26, 0x3, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 170
        /*0dc0*/                   FMNMX R3, R24, R3, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0dd0*/                   SHFL.BFLY PT, R2, R3, 0x1, 0x1f ;
        /*0de0*/                   ISETP.LT.U32.AND P0, PT, R4, 0x4, !P0 ;
	//## File "triton/language/standard.py", line 170
        /*0df0*/                   FMNMX R5, R3, R2, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0e00*/               @P0 STS [R6], R5 ;
        /*0e10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/shortlist.py", line 24
        /*0e20*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "triton/language/standard.py", line 191
        /*0e30*/                   LDS R7, [UR4] ;
	//## File "triton/language/standard.py", line 250
        /*0e40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/shortlist.py", line 22
        // Resolve ties by taking the minimum valid matching row index.
        /*0e50*/                   FSETP.NEU.AND P4, PT, R34, R7, PT ;
        /*0e60*/                   SEL R25, R25, 0x7fffffff, !P4 ;
        /*0e70*/                   FSETP.NEU.AND P4, PT, R35, R7, PT ;
        /*0e80*/                   SEL R25, R25, 0x7fffffff, !P1 ;
        /*0e90*/              @!P1 SEL R25, R29, R25, !P4 ;
        /*0ea0*/                   FSETP.NEU.AND P4, PT, R9, R7, PT ;
	//## File "triton/language/standard.py", line 250
        /*0eb0*/                   IMNMX R2, R31, R25, PT ;
	//## File "py/light/kernels/shortlist.py", line 22
        /*0ec0*/              @!P1 SEL R25, R2, R25, !P4 ;
        /*0ed0*/                   FSETP.NEU.AND P4, PT, R8, R7, PT ;
	//## File "triton/language/standard.py", line 250
        /*0ee0*/                   IMNMX R30, R30, R25, PT ;
	//## File "py/light/kernels/shortlist.py", line 22
        /*0ef0*/              @!P1 SEL R25, R30, R25, !P4 ;
	//## File "triton/language/standard.py", line 250
        /*0f00*/              @!P2 STS [R28], R25 ;
        /*0f10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0f20*/              @!P3 LDS R0, [R6] ;
        /*0f30*/                   SHFL.BFLY PT, R3, R0, 0x2, 0x1f ;
        /*0f40*/                   IMNMX R8, R0, R3, PT ;
        /*0f50*/                   SHFL.BFLY PT, R3, R8, 0x1, 0x1f ;
        /*0f60*/                   IMNMX R9, R8, R3, PT ;
	//## File "py/light/kernels/shortlist.py", line 23
        /*0f70*/                   LDC.64 R2, c[0x0][0x3a8] ;
	//## File "triton/language/standard.py", line 250
        /*0f80*/               @P0 STS [R6], R9 ;
        /*0f90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0fa0*/                   LDS R11, [UR4] ;
	//## File "py/light/kernels/shortlist.py", line 23
        /*0fb0*/                   LOP3.LUT P0, RZ, R33, 0x1f, R26, 0xf8, !PT ;
        /*0fc0*/                   IMAD.WIDE.U32 R2, R27, 0x4, R2 ;
	//## File "py/light/kernels/shortlist.py", line 24
        /*0fd0*/                   IMAD.WIDE.U32 R4, R27, 0x4, R4 ;
	//## File "py/light/kernels/shortlist.py", line 23
        // Write the winning row for this tile.
        /*0fe0*/              @!P0 STG.E desc[UR6][R2.64], R11 ;
	//## File "py/light/kernels/shortlist.py", line 24
        /*0ff0*/               @P0 EXIT ;
        // Write its FP32 score.
        /*1000*/                   STG.E desc[UR6][R4.64], R7 ;
        /*1010*/                   EXIT ;
.L_x_0:
        /*1020*/                   BRA `(.L_x_0);
        /*1030*/                   NOP;
        /*1040*/                   NOP;
        /*1050*/                   NOP;
        /*1060*/                   NOP;
        /*1070*/                   NOP;
        /*1080*/                   NOP;
        /*1090*/                   NOP;
        /*10a0*/                   NOP;
        /*10b0*/                   NOP;
        /*10c0*/                   NOP;
        /*10d0*/                   NOP;
        /*10e0*/                   NOP;
        /*10f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
