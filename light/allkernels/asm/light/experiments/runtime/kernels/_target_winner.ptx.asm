// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/experiments/runtime/kernels/selection.py  |  Entry: _target_winner
//
// One warp compares 64 tile maxima per request. Read the selected tile’s shortlist column, map it
// through IDS and write the target vocabulary ID.
//
// Correctness control. Cross-tile ties and an all-NaN source row selected the first valid column in
// their respective tests. The ID stride is an explicit specialization parameter here.
//
// Possible improvement. Compare packing score and index in one load against these separate buffers.
// Measure both producer and consumer since interleaving changes the producer stores. Preserve
// first-tile tie order.
//
// 64 tile winners per request. Grid (rows).
// Triton 3.7.1, 1 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): VALUES=*float32, INDICES=*int32,
// IDS=*int64, OUT=*int64, PARTS=64, BLOCK=64, ID_STRIDE=1
// Source SHA-256: 395f4732009c009caf039ccef071c261cfedb8db028a408b415c4a86cbefc443
// Cubin SHA-256:  bad3c5c57e8ed45cc3017b2eca69cfc64c320b58119f8a405aafb7eb5c2cd952

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._target_winner      --------------------------
	.section	.text._target_winner,"ax",@progbits
	.align	128
        .global         _target_winner
        .type           _target_winner,@function
        .size           _target_winner,(.L_x_1 - _target_winner)
        .other          _target_winner,@"STO_CUDA_ENTRY STV_DEFAULT"
_target_winner:
.text._target_winner:
	//## File "py/light/experiments/runtime/kernels/selection.py", line 28
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 30
        /*0010*/                   S2R R2, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 29
        /*0020*/                   S2UR UR9, SR_CTAID.X ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 31
        /*0030*/                   LDCU.128 UR4, c[0x0][0x380] ;
        /*0040*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0050*/                   USHF.L.U32 UR8, UR9, 0x6, URZ ;
        /*0060*/                   UIMAD.WIDE UR4, UR8, 0x4, UR4 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 30
        /*0070*/                   LOP3.LUT P1, R2, R2, 0x1f, RZ, 0xc0, !PT ;
        /*0080*/                   IMAD.SHL.U32 R0, R2.reuse, 0x2, RZ ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 31
        /*0090*/                   LEA R2, P0, R2, UR4, 0x3 ;
        /*00a0*/                   LEA.HI.X R3, R0, UR5, RZ, 0x2, P0 ;
        // Two adjacent scores per lane cover all 64 tiles.
        /*00b0*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 33
        /*00c0*/                   UIMAD.WIDE UR4, UR8, 0x4, UR6 ;
	//## File "triton/language/standard.py", line 152
        /*00d0*/                   FSETP.GE.AND P0, PT, R2, R3, PT ;
	//## File "triton/language/standard.py", line 154
        /*00e0*/                   SEL R5, RZ, 0x1, P0 ;
        /*00f0*/                   IMAD.IADD R5, R0, 0x1, R5 ;
	//## File "triton/language/standard.py", line 153
        /*0100*/                   FSEL R0, R3, R2, !P0 ;
	//## File "triton/language/standard.py", line 181
        // Exchange the candidate tile and its score between lanes.
        /*0110*/                   SHFL.BFLY PT, R4, R5, 0x10, 0x1f ;
        /*0120*/                   SHFL.BFLY PT, R7, R0, 0x10, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*0130*/                   ISETP.GE.AND P0, PT, R5, R4, PT ;
        /*0140*/                   FSETP.EQ.AND P0, PT, R0, R7, !P0 ;
        /*0150*/                   FSETP.GT.OR P0, PT, R0, R7, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0160*/                   SEL R4, R5, R4, P0 ;
	//## File "triton/language/standard.py", line 153
        /*0170*/                   FSEL R7, R0, R7, P0 ;
	//## File "triton/language/standard.py", line 181
        /*0180*/                   SHFL.BFLY PT, R3, R4, 0x8, 0x1f ;
        /*0190*/                   SHFL.BFLY PT, R2, R7, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*01a0*/                   ISETP.GE.AND P0, PT, R4, R3, PT ;
        /*01b0*/                   FSETP.EQ.AND P0, PT, R7, R2, !P0 ;
        /*01c0*/                   FSETP.GT.OR P0, PT, R7, R2, P0 ;
	//## File "triton/language/standard.py", line 154
        /*01d0*/                   SEL R3, R4, R3, P0 ;
	//## File "triton/language/standard.py", line 153
        /*01e0*/                   FSEL R2, R7, R2, P0 ;
	//## File "triton/language/standard.py", line 181
        /*01f0*/                   SHFL.BFLY PT, R0, R3, 0x4, 0x1f ;
        /*0200*/                   SHFL.BFLY PT, R5, R2, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*0210*/                   ISETP.GE.AND P0, PT, R3, R0, PT ;
        /*0220*/                   FSETP.EQ.AND P0, PT, R2, R5, !P0 ;
        /*0230*/                   FSETP.GT.OR P0, PT, R2, R5, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0240*/                   SEL R0, R3, R0, P0 ;
	//## File "triton/language/standard.py", line 153
        /*0250*/                   FSEL R5, R2, R5, P0 ;
	//## File "triton/language/standard.py", line 181
        /*0260*/                   SHFL.BFLY PT, R7, R0, 0x2, 0x1f ;
        /*0270*/                   SHFL.BFLY PT, R4, R5, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*0280*/                   ISETP.GE.AND P0, PT, R0, R7, PT ;
        /*0290*/                   FSETP.EQ.AND P0, PT, R5, R4, !P0 ;
        /*02a0*/                   FSETP.GT.OR P0, PT, R5, R4, P0 ;
	//## File "triton/language/standard.py", line 153
        /*02b0*/                   FSEL R4, R5, R4, P0 ;
	//## File "triton/language/standard.py", line 154
        /*02c0*/                   SEL R7, R0, R7, P0 ;
	//## File "triton/language/standard.py", line 181
        /*02d0*/                   SHFL.BFLY PT, R3, R4, 0x1, 0x1f ;
        /*02e0*/                   SHFL.BFLY PT, R2, R7, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*02f0*/                   FSETP.NEU.AND P2, PT, R4.reuse, R3.reuse, PT ;
	//## File "triton/language/standard.py", line 152
        /*0300*/                   FSETP.GT.AND P0, PT, R4, R3, PT ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 31
        /*0310*/              @!P2 IMNMX R2, R7, R2, PT ;
	//## File "triton/language/standard.py", line 154
        /*0320*/                   SEL R0, R7, R2, P0 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 33
        /*0330*/                   LEA R2, P0, R0, UR4, 0x2 ;
        /*0340*/                   LEA.HI.X.SX32 R3, R0, UR5, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 34
        /*0350*/                   LDCU.128 UR4, c[0x0][0x390] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 33
        // Read the column index supplied by the winning tile.
        /*0360*/                   LDG.E R2, desc[UR10][R2.64] ;
	//## File "py/light/experiments/runtime/kernels/selection.py", line 34
        /*0370*/                   LEA R4, P0, R2, UR4, 0x3 ;
        /*0380*/                   ULEA UR4, UP0, UR9, UR6, 0x3 ;
        /*0390*/                   LEA.HI.X.SX32 R5, R2, UR5, 0x3, P0 ;
        /*03a0*/                   ULEA.HI.X UR9, UR9, UR7, URZ, 0x3, UP0 ;
        /*03b0*/               @P1 EXIT ;
        // Map the winning shortlist column to a target token.
        /*03c0*/                   LDG.E.64 R2, desc[UR10][R4.64] ;
        /*03d0*/                   IMAD.U32 R6, RZ, RZ, UR4 ;
        /*03e0*/                   IMAD.U32 R7, RZ, RZ, UR9 ;
        // Store one 64-bit target token per row.
        /*03f0*/                   STG.E.64 desc[UR10][R6.64], R2 ;
        /*0400*/                   EXIT ;
.L_x_0:
        /*0410*/                   BRA `(.L_x_0);
        /*0420*/                   NOP;
        /*0430*/                   NOP;
        /*0440*/                   NOP;
        /*0450*/                   NOP;
        /*0460*/                   NOP;
        /*0470*/                   NOP;
        /*0480*/                   NOP;
        /*0490*/                   NOP;
        /*04a0*/                   NOP;
        /*04b0*/                   NOP;
        /*04c0*/                   NOP;
        /*04d0*/                   NOP;
        /*04e0*/                   NOP;
        /*04f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
