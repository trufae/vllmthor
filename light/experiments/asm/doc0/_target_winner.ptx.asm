// Light kernel SASS disassembly on NVIDIA Thor, workspace revision 3eea8cb.
// Triton 3.7.1, nvdisasm -c -g. Instruction offsets are local to each kernel.
//
// _target_winner
// 64 parts; int64 vocabulary IDs
// Existing host benchmark cache; 1 warp(s) per CTA
// SHA-256: 2fa03401e3751242fe952f59af7da5ce92ddb08a9af02f20689d3ed191bb07b6
//
// One warp handles a row of 64 tile maxima produced by _local_winners.
// The winning tile supplies a shortlist column in INDICES. IDS maps that column to the target vocabulary.
// OUT receives one 64-bit target token ID per row.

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
	//## File "light/kernels/selection.py", line 27
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "light/kernels/selection.py", line 29
        /*0010*/                   S2R R2, SR_TID.X ;
	//## File "light/kernels/selection.py", line 28
        /*0020*/                   S2UR UR9, SR_CTAID.X ;
	//## File "light/kernels/selection.py", line 30
        /*0030*/                   LDCU.128 UR4, c[0x0][0x380] ;
        /*0040*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0050*/                   USHF.L.U32 UR8, UR9, 0x6, URZ ;
        /*0060*/                   UIMAD.WIDE UR4, UR8, 0x4, UR4 ;
	//## File "light/kernels/selection.py", line 29
        /*0070*/                   LOP3.LUT P1, R2, R2, 0x1f, RZ, 0xc0, !PT ;
        /*0080*/                   IMAD.SHL.U32 R0, R2.reuse, 0x2, RZ ;
	//## File "light/kernels/selection.py", line 30
        /*0090*/                   LEA R2, P0, R2, UR4, 0x3 ;
        /*00a0*/                   LEA.HI.X R3, R0, UR5, RZ, 0x2, P0 ;
        // Each of the 32 lanes loads two FP32 tile scores in a single 64-bit transaction.
        /*00b0*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
	//## File "light/kernels/selection.py", line 32
        /*00c0*/                   UIMAD.WIDE UR4, UR8, 0x4, UR6 ;
	//## File "triton/language/standard.py", line 152
        // Find the better of the lane’s two adjacent tiles, preferring the first on equality.
        /*00d0*/                   FSETP.GE.AND P0, PT, R2, R3, PT ;
	//## File "triton/language/standard.py", line 154
        /*00e0*/                   SEL R5, RZ, 0x1, P0 ;
        /*00f0*/                   IMAD.IADD R5, R0, 0x1, R5 ;
	//## File "triton/language/standard.py", line 153
        /*0100*/                   FSEL R0, R3, R2, !P0 ;
	//## File "triton/language/standard.py", line 181
        // Shuffle both index and score. Repeated comparisons reduce the warp to one tile, breaking ties by index.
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
	//## File "light/kernels/selection.py", line 30
        /*0310*/              @!P2 IMNMX R2, R7, R2, PT ;
	//## File "triton/language/standard.py", line 154
        /*0320*/                   SEL R0, R7, R2, P0 ;
	//## File "light/kernels/selection.py", line 32
        /*0330*/                   LEA R2, P0, R0, UR4, 0x2 ;
        /*0340*/                   LEA.HI.X.SX32 R3, R0, UR5, 0x2, P0 ;
	//## File "light/kernels/selection.py", line 33
        /*0350*/                   LDCU.128 UR4, c[0x0][0x390] ;
	//## File "light/kernels/selection.py", line 32
        // Read the winning shortlist column from INDICES. Use it to address the 64-bit IDS table.
        /*0360*/                   LDG.E R2, desc[UR10][R2.64] ;
	//## File "light/kernels/selection.py", line 33
        /*0370*/                   LEA R4, P0, R2, UR4, 0x3 ;
        /*0380*/                   ULEA UR4, UP0, UR9, UR6, 0x3 ;
        /*0390*/                   LEA.HI.X.SX32 R5, R2, UR5, 0x3, P0 ;
        /*03a0*/                   ULEA.HI.X UR9, UR9, UR7, URZ, 0x3, UP0 ;
        /*03b0*/               @P1 EXIT ;
        /*03c0*/                   LDG.E.64 R2, desc[UR10][R4.64] ;
        /*03d0*/                   IMAD.U32 R6, RZ, RZ, UR4 ;
        /*03e0*/                   IMAD.U32 R7, RZ, RZ, UR9 ;
        // Write the mapped vocabulary ID to this row of OUT.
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
