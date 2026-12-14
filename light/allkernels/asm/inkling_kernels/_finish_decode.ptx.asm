// NVIDIA Thor native SASS (sm_110a)
// Source: py/inkling_kernels/alignment.py  |  Entry: _finish_decode
//
// Single-chunk decode. Round each expert count up to BLOCK, prefix-sum padded counts to get starts,
// and scatter each valid original row using its rank.
//
// Layout finding. The ID read shares the packed-vector assumption of _count_routes. Changing only
// one stage would leave counts and scatter destinations inconsistent. Packed 128-route output
// matched a CPU stable grouping including padding.
//
// Possible improvement. Compare this count-plus-finish path against sorting once for intermediate
// decode sizes. Check all three output buffers, especially invalid experts and tails crossing an
// eight-row boundary.
//
// 128 routes, 128 experts, 8 rows/block. Grid (1).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Ids=*int32, Ranks=*int32, Counts=*int32,
// Rows=*int32, Experts=*int32, Total=*int32, N=128, E=128, BLOCK=8, EP=128, RP=128
// Source SHA-256: f29721cf814aa8ef7a9d2ff824fa94dd53bc8f4fec0743d27d0cde1679570762
// Cubin SHA-256:  7945b4c3d33b38211d5dd034b29660ea047ace6e53e0268dce5da67307038225

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._finish_decode      --------------------------
	.section	.text._finish_decode,"ax",@progbits
	.align	128
        .global         _finish_decode
        .type           _finish_decode,@function
        .size           _finish_decode,(.L_x_1 - _finish_decode)
        .other          _finish_decode,@"STO_CUDA_ENTRY STV_DEFAULT"
_finish_decode:
.text._finish_decode:
	//## File "py/inkling_kernels/alignment.py", line 29
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/inkling_kernels/alignment.py", line 32
        /*0010*/                   S2R R3, SR_TID.X ;
	//## File "py/inkling_kernels/alignment.py", line 33
        /*0020*/                   LDC.64 R4, c[0x0][0x390] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "triton/language/standard.py", line 343
        /*0040*/                   S2UR UR5, SR_CgaCtaId ;
        /*0050*/                   UMOV UR4, 0x400 ;
	//## File "py/inkling_kernels/alignment.py", line 38
        /*0060*/                   LDC.64 R16, c[0x0][0x388] ;
	//## File "py/inkling_kernels/alignment.py", line 32
        /*0070*/                   LOP3.LUT R0, R3, 0x7f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 33
        /*0080*/                   IMAD.WIDE.U32 R4, R0, 0x4, R4 ;
        // Read per-expert counts from chunk zero.
        /*0090*/                   LDG.E R4, desc[UR6][R4.64] ;
	//## File "triton/language/standard.py", line 343
        /*00a0*/                   LOP3.LUT P0, RZ, R3, 0x1f, RZ, 0xc0, !PT ;
        /*00b0*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*00c0*/                   SHF.R.U32.HI R11, RZ, 0x5, R3 ;
        /*00d0*/                   SGXT.U32 R11, R11, 0x2 ;
        /*00e0*/                   LEA R12, R11, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 43
        /*00f0*/                   IADD3 R2, PT, PT, R4, 0x7, RZ ;
        /*0100*/                   SHF.R.S32.HI R7, RZ, 0x1f, R2 ;
        /*0110*/                   LEA.HI R2, R7, R2, RZ, 0x3 ;
	//## File "py/inkling_kernels/alignment.py", line 34
        // Round each count to the next multiple of eight. Empty experts contribute zero.
        /*0120*/                   LOP3.LUT R2, R2, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 293
        /*0130*/                   REDUX.SUM.S32 UR8, R2 ;
	//## File "triton/language/standard.py", line 343
        /*0140*/                   SHFL.UP PT, R6, R2, 0x1, RZ ;
        /*0150*/                   SEL R7, R6, RZ, P0 ;
	//## File "triton/language/standard.py", line 293
        /*0160*/                   IMAD.U32 R13, RZ, RZ, UR8 ;
	//## File "py/inkling_kernels/alignment.py", line 32
        /*0170*/                   LOP3.LUT R6, R3, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 40
        /*0180*/                   IMAD.WIDE.U32 R16, R0, 0x4, R16 ;
	//## File "py/inkling_kernels/alignment.py", line 44
        /*0190*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "triton/language/standard.py", line 343
        /*01a0*/                   ISETP.GT.U32.AND P1, PT, R6, 0x1, PT ;
        /*01b0*/                   IMAD.IADD R7, R2, 0x1, R7 ;
        /*01c0*/                   ISETP.GT.U32.AND P2, PT, R6, 0xf, PT ;
        /*01d0*/                   SHFL.UP PT, R9, R7, 0x2, RZ ;
        /*01e0*/                   SEL R4, R9, RZ, P1 ;
        /*01f0*/                   ISETP.GT.U32.AND P1, PT, R6, 0x3, PT ;
        /*0200*/                   IMAD.IADD R4, R7, 0x1, R4 ;
        /*0210*/                   SHFL.UP PT, R5, R4, 0x4, RZ ;
        /*0220*/                   SEL R5, R5, RZ, P1 ;
        /*0230*/                   ISETP.GT.U32.AND P1, PT, R6, 0x7, PT ;
        /*0240*/                   IMAD.IADD R5, R4, 0x1, R5 ;
	//## File "triton/language/standard.py", line 293
        /*0250*/                   SHF.R.U32.HI R4, RZ, 0x3, R3 ;
	//## File "triton/language/standard.py", line 343
        /*0260*/                   SHFL.UP PT, R9, R5, 0x8, RZ ;
	//## File "triton/language/standard.py", line 293
        /*0270*/                   LOP3.LUT R14, R4, 0xc, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 343
        /*0280*/                   SEL R10, R9, RZ, P1 ;
        /*0290*/                   ISETP.NE.U32.AND P1, PT, R6, 0x1f, PT ;
        /*02a0*/                   IMAD.IADD R10, R5, 0x1, R10 ;
        /*02b0*/                   SHFL.UP PT, R7, R10, 0x10, RZ ;
        /*02c0*/                   SEL R7, R7, RZ, P2 ;
	//## File "triton/language/standard.py", line 293
        /*02d0*/                   ISETP.GE.U32.AND P2, PT, R0, 0x4, PT ;
	//## File "triton/language/standard.py", line 343
        /*02e0*/                   IMAD.IADD R9, R10, 0x1, R7 ;
	//## File "triton/language/standard.py", line 293
        /*02f0*/                   LEA R10, R0, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 343
        /*0300*/              @!P1 STS [R12], R9 ;
        /*0310*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0320*/                   LDS.128 R4, [UR4] ;
	//## File "triton/language/standard.py", line 293
        /*0330*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0340*/              @!P0 STS [R14+UR4], R13 ;
        /*0350*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0360*/                   LOP3.LUT P0, RZ, R3, 0x3, RZ, 0xc0, !PT ;
        /*0370*/                   ISETP.LT.U32.AND P0, PT, R0, 0x4, !P0 ;
	//## File "py/inkling_kernels/alignment.py", line 38
        /*0380*/                   LDC.64 R14, c[0x0][0x380] ;
	//## File "triton/language/standard.py", line 293
        /*0390*/              @!P2 LDS R8, [R10] ;
	//## File "py/inkling_kernels/alignment.py", line 38
        /*03a0*/                   IMAD.WIDE.U32 R14, R0, 0x4, R14 ;
	//## File "triton/language/standard.py", line 293
        /*03b0*/                   SHFL.BFLY PT, R7, R8, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*03c0*/                   IMAD.IADD R7, R8, 0x1, R7 ;
	//## File "triton/language/standard.py", line 293
        /*03d0*/                   SHFL.BFLY PT, R12, R7, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*03e0*/                   IMAD.IADD R19, R7, 0x1, R12 ;
	//## File "py/inkling_kernels/alignment.py", line 32
        /*03f0*/                   SHF.R.U32.HI R12, RZ, 0x5, R3 ;
	//## File "triton/language/standard.py", line 293
        /*0400*/               @P0 STS [R10], R19 ;
        /*0410*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/alignment.py", line 36
        /*0420*/                   LOP3.LUT P0, RZ, R12, 0x1f, R3, 0xf8, !PT ;
        /*0430*/              @!P0 LDC.64 R12, c[0x0][0x3a8] ;
	//## File "triton/language/standard.py", line 293
        /*0440*/                   LDS R21, [UR4] ;
	//## File "py/inkling_kernels/alignment.py", line 36
        // Publish the total number of padded rows.
        /*0450*/              @!P0 STG.E desc[UR6][R12.64], R21 ;
	//## File "py/inkling_kernels/alignment.py", line 38
        // Read an original expert ID. Keep this addressing consistent with _count_routes.
        /*0460*/                   LDG.E R15, desc[UR6][R14.64] ;
	//## File "py/inkling_kernels/alignment.py", line 40
        /*0470*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
	//## File "triton/language/standard.py", line 343
        /*0480*/                   ISETP.NE.U32.AND P0, PT, R11, 0x3, PT ;
	//## File "triton/language/standard.py", line 263
        /*0490*/                   IMAD.IADD R5, R4, 0x1, R5 ;
	//## File "triton/language/standard.py", line 343
        /*04a0*/                   ISETP.GT.U32.AND P2, PT, R0, 0x3f, PT ;
        /*04b0*/                   SEL R4, R5, R4, P2 ;
        /*04c0*/                   ISETP.NE.U32.AND P2, PT, R11, RZ, PT ;
	//## File "triton/language/standard.py", line 263
        /*04d0*/              @!P0 IMAD.IADD R4, R6, 0x1, R5 ;
	//## File "triton/language/standard.py", line 343
        /*04e0*/                   SEL R4, R4, RZ, P2 ;
	//## File "py/inkling_kernels/alignment.py", line 35
        // Subtract the current padded count from the inclusive scan to obtain the exclusive start.
        /*04f0*/                   IADD3 R9, PT, PT, -R2, R9, R4 ;
	//## File "py/inkling_kernels/alignment.py", line 39
        /*0500*/                   ISETP.GE.U32.AND P1, PT, R15, 0x80, PT ;
	//## File "py/inkling_kernels/alignment.py", line 40
        /*0510*/              @!P1 LDG.E R3, desc[UR6][R16.64] ;
	//## File "py/inkling_kernels/alignment.py", line 36
        /*0520*/                   IMNMX R5, RZ, R15, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 41
        /*0530*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0540*/                   IMNMX R5, R5, 0x7f, PT ;
        /*0550*/                   LEA R5, R5, UR4, 0x2 ;
	//## File "py/inkling_kernels/alignment.py", line 43
        /*0560*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/inkling_kernels/alignment.py", line 41
        /*0570*/                   STS [R10], R9 ;
        /*0580*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0590*/                   LDS R2, [R5] ;
	//## File "py/inkling_kernels/alignment.py", line 42
        /*05a0*/                   IMAD.IADD R7, R2, 0x1, R3 ;
	//## File "py/inkling_kernels/alignment.py", line 44
        /*05b0*/                   LOP3.LUT P0, RZ, R3, 0x7, RZ, 0xc0, !PT ;
        /*05c0*/                   SHF.R.S32.HI R2, RZ, 0x1f, R7 ;
        /*05d0*/                   ISETP.LT.U32.AND P0, PT, R15, 0x80, !P0 ;
        /*05e0*/                   LEA.HI R3, R2, R7, RZ, 0x3 ;
	//## File "py/inkling_kernels/alignment.py", line 43
        /*05f0*/                   LEA R2, P2, R7.reuse, UR4, 0x2 ;
	//## File "py/inkling_kernels/alignment.py", line 44
        /*0600*/                   SHF.R.S32.HI R6, RZ, 0x3, R3 ;
	//## File "py/inkling_kernels/alignment.py", line 43
        /*0610*/                   LEA.HI.X.SX32 R3, R7, UR5, 0x2, P2 ;
	//## File "py/inkling_kernels/alignment.py", line 44
        /*0620*/                   LEA R4, P2, R6, UR8, 0x2 ;
	//## File "py/inkling_kernels/alignment.py", line 43
        // Scatter the original row index to start[expert] + rank.
        /*0630*/              @!P1 STG.E desc[UR6][R2.64], R0 ;
	//## File "py/inkling_kernels/alignment.py", line 44
        /*0640*/                   LEA.HI.X.SX32 R5, R6, UR9, 0x2, P2 ;
        /*0650*/              @!P0 EXIT ;
        // The first row of each occupied block publishes its expert ID.
        /*0660*/                   STG.E desc[UR6][R4.64], R15 ;
        /*0670*/                   EXIT ;
.L_x_0:
        /*0680*/                   BRA `(.L_x_0);
        /*0690*/                   NOP;
        /*06a0*/                   NOP;
        /*06b0*/                   NOP;
        /*06c0*/                   NOP;
        /*06d0*/                   NOP;
        /*06e0*/                   NOP;
        /*06f0*/                   NOP;
        /*0700*/                   NOP;
        /*0710*/                   NOP;
        /*0720*/                   NOP;
        /*0730*/                   NOP;
        /*0740*/                   NOP;
        /*0750*/                   NOP;
        /*0760*/                   NOP;
        /*0770*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
