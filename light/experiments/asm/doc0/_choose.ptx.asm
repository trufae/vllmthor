// Light kernel SASS disassembly on NVIDIA Thor, workspace revision 3eea8cb.
// Triton 3.7.1, nvdisasm -c -g. Instruction offsets are local to each kernel.
//
// _choose
// 768 tile winners; 1,024 reduction lanes; int64 vocabulary IDs
// Recompiled from the workspace source on Thor; 4 warp(s) per CTA
// SHA-256: 73df1ac4d496559103611bc37526445306cdd9ca28c0b44f36e295553b3994a1
//
// One thread block reduces the 768 (score, winning row) pairs emitted by _score.
// Equal scores favor the earlier tile. Within each tile, _score already chose the earliest matching row.
// Token receives the vocabulary ID at the winning row. Only that row has its repetition count incremented, up to 8.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._choose             --------------------------
	.section	.text._choose,"ax",@progbits
	.align	128
        .global         _choose
        .type           _choose,@function
        .size           _choose,(.L_x_5 - _choose)
        .other          _choose,@"STO_CUDA_ENTRY STV_DEFAULT"
_choose:
.text._choose:
	//## File "light/kernels/shortlist.py", line 27
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "light/kernels/shortlist.py", line 28
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "light/kernels/shortlist.py", line 29
        // Set up the bounds for reading 768 tile scores into a reduction with 1,024 logical entries.
        /*0020*/                   LDCU UR8, c[0x0][0x3a8] ;
        /*0030*/                   IMAD.MOV.U32 R12, RZ, RZ, -0x800000 ;
        /*0040*/                   IMAD.MOV.U32 R13, RZ, RZ, -0x800000 ;
        /*0050*/                   LDCU.64 UR4, c[0x0][0x388] ;
        /*0060*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x800000 ;
        /*0070*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x800000 ;
        /*0080*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "light/kernels/shortlist.py", line 28
        /*0090*/                   IMAD.SHL.U32 R2, R0, 0x4, RZ ;
        /*00a0*/                   LOP3.LUT R8, R2, 0x1fc, RZ, 0xc0, !PT ;
	//## File "light/kernels/shortlist.py", line 29
        /*00b0*/                   ISETP.GE.AND P0, PT, R8.reuse, UR8, PT ;
        /*00c0*/                   LEA R2, P1, R8, UR4, 0x2 ;
        /*00d0*/                   LEA.HI.X R3, R8, UR5, RZ, 0x2, P1 ;
        /*00e0*/              @!P0 LDG.E.128 R12, desc[UR6][R2.64] ;
	//## File "light/kernels/shortlist.py", line 28
        /*00f0*/                   LOP3.LUT R9, R8, 0x200, RZ, 0xfc, !PT ;
	//## File "light/kernels/shortlist.py", line 29
        /*0100*/                   IMAD.MOV.U32 R4, RZ, RZ, -0x800000 ;
        /*0110*/                   IMAD.MOV.U32 R5, RZ, RZ, -0x800000 ;
        /*0120*/                   ISETP.GE.AND P0, PT, R9, UR8, PT ;
        /*0130*/                   IMAD.MOV.U32 R6, RZ, RZ, -0x800000 ;
        /*0140*/                   IMAD.MOV.U32 R7, RZ, RZ, -0x800000 ;
        /*0150*/              @!P0 LDG.E.128 R4, desc[UR6][R2.64+0x800] ;
	//## File "triton/language/standard.py", line 181
        /*0160*/                   S2UR UR5, SR_CgaCtaId ;
        /*0170*/                   UMOV UR4, 0x400 ;
	//## File "triton/language/standard.py", line 153
        /*0180*/                   BSSY.RECONVERGENT B0, `(.L_x_0) ;
	//## File "light/kernels/shortlist.py", line 28
        /*0190*/                   LOP3.LUT R2, R8.reuse, 0x201, RZ, 0xfc, !PT ;
        /*01a0*/                   LOP3.LUT R3, R8, 0x202, RZ, 0xfc, !PT ;
	//## File "triton/language/standard.py", line 181
        /*01b0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "triton/language/standard.py", line 152
        // Compare scores held by the same thread before combining results from different lanes.
        /*01c0*/                   FSETP.GE.AND P3, PT, R12, R13, PT ;
	//## File "triton/language/standard.py", line 153
        /*01d0*/                   FSEL R13, R13, R12, !P3 ;
	//## File "triton/language/standard.py", line 154
        /*01e0*/                   SEL R10, RZ, 0x1, P3 ;
	//## File "triton/language/standard.py", line 152
        /*01f0*/                   FSETP.GE.AND P0, PT, R13, R14, PT ;
	//## File "triton/language/standard.py", line 153
        /*0200*/                   FSEL R14, R13, R14, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0210*/                   SEL R10, R10, 0x2, P0 ;
	//## File "triton/language/standard.py", line 152
        /*0220*/                   FSETP.GE.AND P1, PT, R14, R15, PT ;
	//## File "triton/language/standard.py", line 153
        /*0230*/                   FSEL R15, R14, R15, P1 ;
	//## File "triton/language/standard.py", line 154
        /*0240*/                   SEL R11, R10, 0x3, P1 ;
	//## File "triton/language/standard.py", line 152
        /*0250*/                   FSETP.GE.AND P2, PT, R15, R4, PT ;
	//## File "triton/language/standard.py", line 153
        /*0260*/                   FSEL R4, R15, R4, P2 ;
	//## File "triton/language/standard.py", line 154
        /*0270*/               @P2 LOP3.LUT R9, R11, R8, RZ, 0xfc, !PT ;
	//## File "light/kernels/shortlist.py", line 28
        /*0280*/                   LOP3.LUT R8, R8, 0x203, RZ, 0xfc, !PT ;
	//## File "triton/language/standard.py", line 149
        /*0290*/                   ISETP.GE.U32.AND P0, PT, R9, R2, PT ;
        /*02a0*/                   FSETP.EQ.AND P0, PT, R4, R5, !P0 ;
        /*02b0*/                   FSETP.GT.OR P0, PT, R4, R5, P0 ;
	//## File "triton/language/standard.py", line 154
        /*02c0*/                   SEL R2, R9, R2, P0 ;
	//## File "triton/language/standard.py", line 153
        /*02d0*/                   FSEL R5, R4, R5, P0 ;
	//## File "triton/language/standard.py", line 149
        /*02e0*/                   ISETP.GE.U32.AND P0, PT, R2, R3, PT ;
        /*02f0*/                   FSETP.EQ.AND P0, PT, R5, R6, !P0 ;
        /*0300*/                   FSETP.GT.OR P0, PT, R5, R6, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0310*/                   SEL R3, R2, R3, P0 ;
	//## File "triton/language/standard.py", line 153
        /*0320*/                   FSEL R6, R5, R6, P0 ;
	//## File "triton/language/standard.py", line 149
        /*0330*/                   ISETP.GE.U32.AND P0, PT, R3, R8, PT ;
        /*0340*/                   FSETP.EQ.AND P0, PT, R6, R7, !P0 ;
        /*0350*/                   FSETP.GT.OR P0, PT, R6, R7, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0360*/                   SEL R3, R3, R8, P0 ;
	//## File "triton/language/standard.py", line 153
        /*0370*/                   FSEL R6, R6, R7, P0 ;
	//## File "triton/language/standard.py", line 181
        // Shuffle both members of the candidate pair. Compare scores first and favor the lower tile index on a tie.
        /*0380*/                   SHFL.BFLY PT, R2, R3, 0x10, 0x1f ;
        /*0390*/                   SHFL.BFLY PT, R5, R6, 0x10, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*03a0*/                   ISETP.GE.AND P0, PT, R3, R2, PT ;
        /*03b0*/                   FSETP.EQ.AND P0, PT, R6, R5, !P0 ;
        /*03c0*/                   FSETP.GT.OR P0, PT, R6, R5, P0 ;
	//## File "triton/language/standard.py", line 154
        /*03d0*/                   SEL R2, R3, R2, P0 ;
	//## File "triton/language/standard.py", line 153
        /*03e0*/                   FSEL R5, R6, R5, P0 ;
	//## File "triton/language/standard.py", line 181
        /*03f0*/                   SHFL.BFLY PT, R7, R2, 0x8, 0x1f ;
        /*0400*/                   SHFL.BFLY PT, R4, R5, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*0410*/                   ISETP.GE.AND P0, PT, R2, R7, PT ;
        /*0420*/                   FSETP.EQ.AND P0, PT, R5, R4, !P0 ;
        /*0430*/                   FSETP.GT.OR P0, PT, R5, R4, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0440*/                   SEL R7, R2, R7, P0 ;
	//## File "triton/language/standard.py", line 153
        /*0450*/                   FSEL R4, R5, R4, P0 ;
	//## File "triton/language/standard.py", line 181
        /*0460*/                   SHFL.BFLY PT, R6, R7, 0x4, 0x1f ;
        /*0470*/                   SHFL.BFLY PT, R3, R4, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*0480*/                   ISETP.GE.AND P0, PT, R7, R6, PT ;
        /*0490*/                   FSETP.EQ.AND P0, PT, R4, R3, !P0 ;
        /*04a0*/                   FSETP.GT.OR P0, PT, R4, R3, P0 ;
	//## File "triton/language/standard.py", line 154
        /*04b0*/                   SEL R6, R7, R6, P0 ;
	//## File "triton/language/standard.py", line 153
        /*04c0*/                   FSEL R2, R4, R3, P0 ;
	//## File "triton/language/standard.py", line 181
        /*04d0*/                   SHFL.BFLY PT, R5, R6, 0x2, 0x1f ;
        /*04e0*/                   SHFL.BFLY PT, R3, R2, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*04f0*/                   ISETP.GE.AND P0, PT, R6, R5, PT ;
        /*0500*/                   FSETP.EQ.AND P0, PT, R2, R3, !P0 ;
        /*0510*/                   FSETP.GT.OR P0, PT, R2, R3, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0520*/                   SEL R5, R6, R5, P0 ;
	//## File "triton/language/standard.py", line 153
        /*0530*/                   FSEL R4, R2, R3, P0 ;
	//## File "light/kernels/shortlist.py", line 28
        /*0540*/                   LOP3.LUT R3, R0.reuse, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 181
        /*0550*/                   SHFL.BFLY PT, R8, R5, 0x1, 0x1f ;
	//## File "light/kernels/shortlist.py", line 28
        /*0560*/                   LOP3.LUT R2, R0, 0x7f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 181
        /*0570*/                   ISETP.NE.U32.AND P1, PT, R3, RZ, PT ;
        /*0580*/                   SHFL.BFLY PT, R7, R4, 0x1, 0x1f ;
        /*0590*/                   ISETP.GE.U32.AND P2, PT, R2, 0x4, PT ;
	//## File "triton/language/standard.py", line 149
        /*05a0*/                   ISETP.GE.AND P0, PT, R5, R8, PT ;
        /*05b0*/                   FSETP.EQ.AND P0, PT, R4, R7, !P0 ;
        /*05c0*/                   FSETP.GT.OR P0, PT, R4, R7, P0 ;
	//## File "triton/language/standard.py", line 154
        /*05d0*/                   SEL R8, R5, R8, P0 ;
	//## File "triton/language/standard.py", line 181
        /*05e0*/                   LEA R5, R2, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 153
        /*05f0*/                   SEL R4, R4, R7, P0 ;
	//## File "triton/language/standard.py", line 181
        /*0600*/               @P1 BRA `(.L_x_1) ;
        /*0610*/                   SHF.R.U32.HI R3, RZ, 0x3, R0 ;
        /*0620*/                   LOP3.LUT R3, R3, 0xc, RZ, 0xc0, !PT ;
        /*0630*/                   STS [R3+UR4], R4 ;
        /*0640*/                   STS [R3+UR4+0x10], R8 ;
.L_x_1:
        /*0650*/                   BSYNC.RECONVERGENT B0 ;
.L_x_0:
        /*0660*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0670*/                   BSSY.RECONVERGENT B0, `(.L_x_2) ;
        /*0680*/               @P2 BRA `(.L_x_3) ;
        /*0690*/                   LDS R3, [R5] ;
        /*06a0*/                   LDS R4, [R5+0x10] ;
.L_x_3:
        /*06b0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_2:
        /*06c0*/                   SHFL.BFLY PT, R7, R4, 0x2, 0x1f ;
        /*06d0*/                   LOP3.LUT P1, RZ, R0, 0x3, RZ, 0xc0, !PT ;
        /*06e0*/                   SHFL.BFLY PT, R6, R3, 0x2, 0x1f ;
        /*06f0*/                   ISETP.LT.U32.AND P1, PT, R2, 0x4, !P1 ;
	//## File "triton/language/standard.py", line 149
        /*0700*/                   ISETP.GE.AND P0, PT, R4, R7, PT ;
        /*0710*/                   FSETP.EQ.AND P0, PT, R3, R6, !P0 ;
        /*0720*/                   FSETP.GT.OR P0, PT, R3, R6, P0 ;
	//## File "triton/language/standard.py", line 154
        /*0730*/                   SEL R7, R4, R7, P0 ;
	//## File "triton/language/standard.py", line 153
        /*0740*/                   FSEL R6, R3, R6, P0 ;
	//## File "triton/language/standard.py", line 181
        /*0750*/                   SHFL.BFLY PT, R8, R7, 0x1, 0x1f ;
        /*0760*/                   SHFL.BFLY PT, R9, R6, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 149
        /*0770*/                   ISETP.GE.AND P0, PT, R7, R8, PT ;
        /*0780*/                   FSETP.EQ.AND P0, PT, R6, R9, !P0 ;
        /*0790*/                   FSETP.GT.OR P0, PT, R6, R9, P0 ;
	//## File "triton/language/standard.py", line 153
        /*07a0*/                   SEL R10, R6, R9, P0 ;
	//## File "triton/language/standard.py", line 154
        /*07b0*/                   SEL R4, R7, R8, P0 ;
	//## File "light/kernels/shortlist.py", line 31
        // Use the selected tile to look up its winning shortlist row in Winners.
        /*07c0*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "triton/language/standard.py", line 181
        /*07d0*/               @P1 STS [R5], R10 ;
        /*07e0*/               @P1 STS [R5+0x10], R4 ;
	//## File "light/kernels/shortlist.py", line 33
        /*07f0*/                   LDC.64 R6, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 181
        /*0800*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0810*/                   LDS R2, [UR4+0x10] ;
	//## File "light/kernels/shortlist.py", line 31
        /*0820*/                   LEA R8, P0, R2, R8, 0x2 ;
        /*0830*/                   LEA.HI.X.SX32 R9, R2, R9, 0x2, P0 ;
	//## File "light/kernels/shortlist.py", line 32
        /*0840*/                   LDC.64 R2, c[0x0][0x390] ;
	//## File "light/kernels/shortlist.py", line 31
        /*0850*/                   LDG.E R8, desc[UR6][R8.64] ;
	//## File "light/kernels/shortlist.py", line 28
        /*0860*/                   SHF.R.U32.HI R5, RZ, 0x5, R0 ;
	//## File "light/kernels/shortlist.py", line 32
        /*0870*/                   LEA R2, P0, R8, R2, 0x3 ;
        /*0880*/                   LEA.HI.X.SX32 R3, R8, R3, 0x3, P0 ;
        /*0890*/                   LDG.E.64 R2, desc[UR6][R2.64] ;
        /*08a0*/                   LOP3.LUT P0, RZ, R5, 0x1f, R0, 0xf8, !PT ;
	//## File "light/kernels/shortlist.py", line 33
        /*08b0*/                   LEA R6, P1, R8, R6, 0x2 ;
        /*08c0*/                   LEA.HI.X.SX32 R7, R8, R7, 0x2, P1 ;
	//## File "light/kernels/shortlist.py", line 32
        /*08d0*/              @!P0 LDC.64 R4, c[0x0][0x3a0] ;
        // Write the 64-bit vocabulary ID for that row to Token.
        /*08e0*/              @!P0 STG.E.64 desc[UR6][R4.64], R2 ;
	//## File "light/kernels/shortlist.py", line 33
        /*08f0*/               @P0 EXIT ;
        /*0900*/                   LDG.E R0, desc[UR6][R6.64] ;
        // Increment the winning row’s FP32 count, clamp it to 8, and write it back to Counts.
        /*0910*/                   FADD R0, R0, 1 ;
        /*0920*/                   FMNMX R3, R0, 8, PT ;
        /*0930*/                   STG.E desc[UR6][R6.64], R3 ;
        /*0940*/                   EXIT ;
.L_x_4:
        /*0950*/                   BRA `(.L_x_4);
        /*0960*/                   NOP;
        /*0970*/                   NOP;
        /*0980*/                   NOP;
        /*0990*/                   NOP;
        /*09a0*/                   NOP;
        /*09b0*/                   NOP;
        /*09c0*/                   NOP;
        /*09d0*/                   NOP;
        /*09e0*/                   NOP;
        /*09f0*/                   NOP;
.L_x_5:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
