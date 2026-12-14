// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/experiments/runtime/kernels/consensus.py  |  Entry: _complete
//
// Use the anchor and first three draft tokens as the four-token span key. A table hit supplies four
// continuation tokens. Update the draft only where a token differs, then update two counters.
//
// Correctness control. An exact hit changed two tokens and produced Stats=[1,2]. A deliberately
// different stored key in the addressed bucket left the draft and counters unchanged. Hash and key
// comparison serve different purposes.
//
// Possible improvement. Both counter paths use global atomics. Test optional metrics or skipping
// zero adds on miss-heavy workloads. Preserve the exact-key check and separately compare both
// counters over hits, misses and unchanged continuations.
//
// 65536 span buckets, depth 7. Grid (requests).
// Triton 3.7.1, 1 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Draft=*int64, Input=*int32, Anchor=*int64,
// Spans=*int32, Stats=*int32, MASK=65535, STRIDE=7
// Source SHA-256: 726be2e2eab1ff85db01e8df714ddf3b30eee06cb2a918f2fca675161bd9dc4a
// Cubin SHA-256:  520feb729c29e8a64ea9fac3fad32834da65d1345a0753eb58ec854df45c5ca0

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._complete           --------------------------
	.section	.text._complete,"ax",@progbits
	.align	128
        .global         _complete
        .type           _complete,@function
        .size           _complete,(.L_x_3 - _complete)
        .other          _complete,@"STO_CUDA_ENTRY STV_DEFAULT"
_complete:
.text._complete:
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 13
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 14
        /*0010*/                   S2UR UR4, SR_CTAID.X ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 16
        /*0020*/                   LDCU.128 UR12, c[0x0][0x390] ;
        /*0030*/                   LDCU.64 UR16, c[0x0][0x358] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 15
        /*0040*/                   LDCU.128 UR8, c[0x0][0x380] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 16
        /*0050*/                   ULEA UR5, UP0, UR4, UR12, 0x3 ;
        /*0060*/                   ULEA.HI.X UR6, UR4, UR13, URZ, 0x3, UP0 ;
        /*0070*/                   IMAD.U32 R4, RZ, RZ, UR5 ;
        /*0080*/                   IMAD.U32 R5, RZ, RZ, UR6 ;
        // Read the anchor index, which selects a token from the input buffer.
        /*0090*/                   LDG.E.64 R4, desc[UR16][R4.64] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 15
        /*00a0*/                   UIMAD UR5, UR4, 0x38, URZ ;
        /*00b0*/                   UIMAD UR4, UR4, 0x7, URZ ;
        /*00c0*/                   UIADD3 UR5, UP0, UPT, UR5, UR8, URZ ;
        /*00d0*/                   ULEA.HI.X.SX32 UR4, UR4, UR9, 0x3, UP0 ;
        /*00e0*/                   IMAD.U32 R2, RZ, RZ, UR5 ;
        /*00f0*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 17
        /*0100*/                   LDG.E R10, desc[UR16][R2.64] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 18
        /*0110*/                   LDG.E R11, desc[UR16][R2.64+0x8] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 19
        /*0120*/                   LDG.E R12, desc[UR16][R2.64+0x10] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 16
        /*0130*/                   LEA R6, P0, R4, UR10, 0x2 ;
        /*0140*/                   LEA.HI.X R7, R4, UR11, R5, 0x2, P0 ;
        /*0150*/                   LDG.E R0, desc[UR16][R6.64] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 20
        // Mix the four key tokens. The low 16 bits select one of 65536 buckets.
        /*0160*/                   IMAD R8, R10, 0xca77, RZ ;
        /*0170*/                   IMAD R9, R11, 0xae3d, RZ ;
        /*0180*/                   IMAD R5, R12, 0xeb2f, RZ ;
        /*0190*/                   LOP3.LUT R8, R8, R9, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 24
        /*01a0*/                   S2R R16, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 20
        /*01b0*/                   IMAD R4, R0, 0x79b1, RZ ;
        /*01c0*/                   LOP3.LUT R4, R8, R4, R5, 0x96, !PT ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 21
        /*01d0*/                   IMAD.SHL.U32 R4, R4, 0x8, RZ ;
        /*01e0*/                   LOP3.LUT R4, R4, 0x7fff8, RZ, 0xc0, !PT ;
        /*01f0*/                   LEA R2, P0, R4, UR14, 0x2 ;
        /*0200*/                   LEA.HI.X R3, R4, UR15, RZ, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 22
        // Read the stored key, which must equal all four requested tokens.
        /*0210*/                   LDG.E R13, desc[UR16][R2.64] ;
        /*0220*/                   LDG.E R15, desc[UR16][R2.64+0x4] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 24
        /*0230*/                   LOP3.LUT R5, R16, 0x3, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 23
        /*0240*/                   LDG.E R14, desc[UR16][R2.64+0x8] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 26
        /*0250*/                   LEA R8, P1, R5, R2, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 23
        /*0260*/                   LDG.E R17, desc[UR16][R2.64+0xc] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 25
        /*0270*/                   LEA R4, P0, R5.reuse, UR5, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 26
        /*0280*/                   LEA.HI.X R9, R5.reuse, R3, RZ, 0x2, P1 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 25
        /*0290*/                   LEA.HI.X R5, R5, UR4, RZ, 0x3, P0 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 26
        /*02a0*/                   LDG.E R8, desc[UR16][R8.64+0x10] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 25
        /*02b0*/                   LDG.E.64 R6, desc[UR16][R4.64+0x18] ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 29
        /*02c0*/                   LOP3.LUT P3, RZ, R16, 0x1f, RZ, 0xc0, !PT ;
        /*02d0*/                   BSSY.RECONVERGENT B0, `(.L_x_0) ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 23
        /*02e0*/                   ISETP.NE.U32.AND P0, PT, R13, R0, PT ;
        /*02f0*/                   ISETP.NE.U32.AND P1, PT, R15, R10, PT ;
        /*0300*/                   SEL R0, RZ, 0x1, !P0 ;
        /*0310*/                   SEL R13, RZ, 0x1fffe, !P1 ;
        /*0320*/                   ISETP.NE.U32.AND P0, PT, R14, R11, PT ;
        /*0330*/                   ISETP.NE.U32.AND P1, PT, R17, R12, PT ;
        /*0340*/                   IMAD.IADD R13, R0, 0x1, R13 ;
        /*0350*/                   SEL R0, RZ, 0x4, !P0 ;
        /*0360*/                   SEL R3, RZ, 0x7fff8, !P1 ;
        /*0370*/                   LOP3.LUT R13, R13, 0x3, RZ, 0xc0, !PT ;
        /*0380*/                   IADD3 R0, PT, PT, R13, R3, R0 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 27
        /*0390*/                   SHF.R.S32.HI R9, RZ, 0x1f, R8 ;
        /*03a0*/                   ISETP.NE.U32.AND P0, PT, R6, R8, PT ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 23
        /*03b0*/                   LOP3.LUT P2, RZ, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 28
        /*03c0*/                   LOP3.LUT P1, RZ, R16, 0x1c, RZ, 0xc0, !PT ;
        /*03d0*/                   ISETP.NE.U32.AND.EX P0, PT, R7, R9, !P2, P0 ;
        /*03e0*/                   PLOP3.LUT P1, PT, P1, P0, PT, 0x8, 0x80 ;
        // Only matching rows with changed continuation tokens update the 64-bit draft buffer.
        /*03f0*/               @P1 STG.E.64 desc[UR16][R4.64+0x18], R8 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 30
        /*0400*/                   SEL R6, RZ, 0x1, !P0 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 29
        /*0410*/                   SEL R0, RZ, 0x1, P2 ;
        /*0420*/               @P3 BRA `(.L_x_1) ;
        /*0430*/                   S2R R4, SR_LANEID ;
        /*0440*/                   LDC.64 R2, c[0x0][0x3a0] ;
        /*0450*/                   VOTEU.ANY UR4, UPT, PT ;
        /*0460*/                   UFLO.U32 UR5, UR4 ;
        /*0470*/                   UPOPC UR4, UR4 ;
        /*0480*/                   IMAD R5, R0, UR4, RZ ;
        /*0490*/                   ISETP.EQ.U32.AND P0, PT, R4, UR5, PT ;
        /*04a0*/               @P0 MEMBAR.ALL.GPU ;
        /*04b0*/               @P0 ERRBAR;
        /*04c0*/               @P0 CGAERRBAR ;
        // Accumulate a matching-row count into Stats[0].
        /*04d0*/               @P0 ATOMG.E.ADD.STRONG.GPU PT, RZ, desc[UR16][R2.64], R5 ;
        /*04e0*/               @P0 CCTL.IVALL ;
.L_x_1:
        /*04f0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_0:
	//## File "triton/language/standard.py", line 293
        /*0500*/                   SHFL.BFLY PT, R3, R6, 0x2, 0x1f ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 30
        /*0510*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
        /*0520*/                   UIADD3 UR5, UP0, UPT, UR6, 0x4, URZ ;
        /*0530*/                   UIADD3.X UR6, UPT, UPT, URZ, UR7, URZ, UP0, !UPT ;
	//## File "triton/language/standard.py", line 263
        /*0540*/                   IMAD.IADD R3, R6, 0x1, R3 ;
	//## File "triton/language/standard.py", line 293
        /*0550*/                   SHFL.BFLY PT, R0, R3, 0x1, 0x1f ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 30
        /*0560*/               @P3 EXIT ;
        /*0570*/                   S2R R2, SR_LANEID ;
	//## File "triton/language/standard.py", line 263
        /*0580*/                   IMAD.IADD R0, R3, 0x1, R0 ;
	//## File "py/light/experiments/runtime/kernels/consensus.py", line 30
        /*0590*/                   VOTEU.ANY UR4, UPT, PT ;
        /*05a0*/                   IMAD.U32 R3, RZ, RZ, UR6 ;
        /*05b0*/                   UFLO.U32 UR4, UR4 ;
        /*05c0*/                   REDUX.SUM UR7, R0 ;
        /*05d0*/                   IMAD.U32 R5, RZ, RZ, UR7 ;
        /*05e0*/                   ISETP.EQ.U32.AND P0, PT, R2, UR4, PT ;
        /*05f0*/                   IMAD.U32 R2, RZ, RZ, UR5 ;
        /*0600*/               @P0 MEMBAR.ALL.GPU ;
        /*0610*/               @P0 ERRBAR;
        /*0620*/               @P0 CGAERRBAR ;
        // Accumulate the number of changed tokens into Stats[1].
        /*0630*/               @P0 ATOMG.E.ADD.STRONG.GPU PT, RZ, desc[UR16][R2.64], R5 ;
        /*0640*/               @P0 CCTL.IVALL ;
        /*0650*/                   EXIT ;
.L_x_2:
        /*0660*/                   BRA `(.L_x_2);
        /*0670*/                   NOP;
        /*0680*/                   NOP;
        /*0690*/                   NOP;
        /*06a0*/                   NOP;
        /*06b0*/                   NOP;
        /*06c0*/                   NOP;
        /*06d0*/                   NOP;
        /*06e0*/                   NOP;
        /*06f0*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
