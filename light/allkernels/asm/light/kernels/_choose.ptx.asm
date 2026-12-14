// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/kernels/shortlist.py  |  Entry: _choose
//
// Reduce packed tile scores and retain the earliest maximum. Gather its row from Winners, then its
// token from Vocab. Increment only the winning row’s count and clamp to eight.
//
// Observed downstream effect. When _score rounded the near-tie upwards, this kernel correctly
// selected row one and incremented its count from 5 to 6. Correcting the producer selected row zero
// and left row one at 5.
//
// Possible improvement. Compare the cost of staging 768 tile winners against larger producer tiles.
// Preserve leftmost ties across tiles, count saturation, and updates through strided Counts views.
//
// 768 tile winners padded to 1024. Grid (1).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Winners=*int32, Scores=*float32,
// Vocab=*int64, Counts=*float32, Token=*int64, ntiles=768, TILE=1024, COUNT_STRIDE=1
// Source SHA-256: 76af7efd01fe9e26afb4475f4f82587224abca51f6cbfeb3929958f70eaaa2e9
// Cubin SHA-256:  2d43f2dd272076ffd7e93dc510728882cabd29af6b8aa1e6b41d1fc1b74aba9c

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
	//## File "py/light/kernels/shortlist.py", line 28
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/kernels/shortlist.py", line 29
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "py/light/kernels/shortlist.py", line 30
        /*0020*/                   LDCU UR8, c[0x0][0x3a8] ;
        /*0030*/                   IMAD.MOV.U32 R12, RZ, RZ, -0x800000 ;
        /*0040*/                   IMAD.MOV.U32 R13, RZ, RZ, -0x800000 ;
        /*0050*/                   LDCU.64 UR4, c[0x0][0x388] ;
        /*0060*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x800000 ;
        /*0070*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x800000 ;
        /*0080*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/light/kernels/shortlist.py", line 29
        /*0090*/                   IMAD.SHL.U32 R2, R0, 0x4, RZ ;
        /*00a0*/                   LOP3.LUT R8, R2, 0x1fc, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/shortlist.py", line 30
        /*00b0*/                   ISETP.GE.AND P0, PT, R8.reuse, UR8, PT ;
        /*00c0*/                   LEA R2, P1, R8, UR4, 0x2 ;
        /*00d0*/                   LEA.HI.X R3, R8, UR5, RZ, 0x2, P1 ;
        // Load scores from the 768 real tiles. The reduction spans 1024 logical entries.
        /*00e0*/              @!P0 LDG.E.128 R12, desc[UR6][R2.64] ;
	//## File "py/light/kernels/shortlist.py", line 29
        /*00f0*/                   LOP3.LUT R9, R8, 0x200, RZ, 0xfc, !PT ;
	//## File "py/light/kernels/shortlist.py", line 30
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
	//## File "py/light/kernels/shortlist.py", line 29
        /*0190*/                   LOP3.LUT R2, R8.reuse, 0x201, RZ, 0xfc, !PT ;
        /*01a0*/                   LOP3.LUT R3, R8, 0x202, RZ, 0xfc, !PT ;
	//## File "triton/language/standard.py", line 181
        /*01b0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "triton/language/standard.py", line 152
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
	//## File "py/light/kernels/shortlist.py", line 29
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
        // Shuffle candidate scores and indices so the reduction can resolve equal scores by tile order.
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
	//## File "py/light/kernels/shortlist.py", line 29
        /*0540*/                   LOP3.LUT R3, R0.reuse, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 181
        /*0550*/                   SHFL.BFLY PT, R8, R5, 0x1, 0x1f ;
	//## File "py/light/kernels/shortlist.py", line 29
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
	//## File "py/light/kernels/shortlist.py", line 32
        /*07c0*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "triton/language/standard.py", line 181
        /*07d0*/               @P1 STS [R5], R10 ;
        /*07e0*/               @P1 STS [R5+0x10], R4 ;
	//## File "py/light/kernels/shortlist.py", line 34
        /*07f0*/                   LDC.64 R6, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 181
        /*0800*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0810*/                   LDS R2, [UR4+0x10] ;
	//## File "py/light/kernels/shortlist.py", line 32
        /*0820*/                   LEA R8, P0, R2, R8, 0x2 ;
        /*0830*/                   LEA.HI.X.SX32 R9, R2, R9, 0x2, P0 ;
	//## File "py/light/kernels/shortlist.py", line 33
        /*0840*/                   LDC.64 R2, c[0x0][0x390] ;
	//## File "py/light/kernels/shortlist.py", line 32
        // Look up the winning shortlist row in the winning tile.
        /*0850*/                   LDG.E R8, desc[UR6][R8.64] ;
	//## File "py/light/kernels/shortlist.py", line 29
        /*0860*/                   SHF.R.U32.HI R5, RZ, 0x5, R0 ;
	//## File "py/light/kernels/shortlist.py", line 33
        /*0870*/                   LEA R2, P0, R8, R2, 0x3 ;
        /*0880*/                   LEA.HI.X.SX32 R3, R8, R3, 0x3, P0 ;
        /*0890*/                   LDG.E.64 R2, desc[UR6][R2.64] ;
        /*08a0*/                   LOP3.LUT P0, RZ, R5, 0x1f, R0, 0xf8, !PT ;
	//## File "py/light/kernels/shortlist.py", line 34
        /*08b0*/                   LEA R6, P1, R8, R6, 0x2 ;
        /*08c0*/                   LEA.HI.X.SX32 R7, R8, R7, 0x2, P1 ;
	//## File "py/light/kernels/shortlist.py", line 33
        /*08d0*/              @!P0 LDC.64 R4, c[0x0][0x3a0] ;
        // Store the corresponding 64-bit token ID.
        /*08e0*/              @!P0 STG.E.64 desc[UR6][R4.64], R2 ;
	//## File "py/light/kernels/shortlist.py", line 35
        /*08f0*/               @P0 EXIT ;
        /*0900*/                   LDG.E R0, desc[UR6][R6.64] ;
        /*0910*/                   FADD R0, R0, 1 ;
        // Clamp the incremented count before storing it back to the same row.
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
