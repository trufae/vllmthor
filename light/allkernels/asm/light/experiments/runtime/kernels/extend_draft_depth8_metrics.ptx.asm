// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/experiments/runtime/kernels/draft_extension.py  |  Entry: extend_draft
//
// One block searches 1024 candidate endpoints in the committed history of a single request. Rank by
// the number of matching suffix tokens (up to four), then by recency. On a miss, repeat the seventh
// draft ID.
//
// Correctness control. An empty slot, a repeated length-four match and a length-two match used
// reordered request slots. Both compiled depths selected the expected continuations. Metrics builds
// counted exactly one match in buckets 0, 2 and 4.
//
// Possible improvement. Adjacent candidate endpoints request overlapping history values. Compare
// reusing neighbor values through shuffles against repeated predicated reads. Preserve lower-bound
// masks, space for the entire continuation, and the latest-position tie break.
// The eighth slot needs one observed continuation, so the last committed token cannot itself be a
// candidate endpoint.
//
// 1024 endpoints, depth 8, metrics on. Grid (requests).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Draft=*int64, History=*int32,
// Length=*int32, Slots=*int64, Counts=*int64, ROW=262144, DEPTH=8, WINDOW=1024
// Source SHA-256: 77460210bdd5a77115286c4d5fd296d377eea06ba9978ceb6ba1c50d6f9b2505
// Cubin SHA-256:  10a5af4a572a4b3af70146254bf1a77ab76812d1eb7757b09873333112037dc1

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text.extend_draft        --------------------------
	.section	.text.extend_draft,"ax",@progbits
	.align	128
        .global         extend_draft
        .type           extend_draft,@function
        .size           extend_draft,(.L_x_4 - extend_draft)
        .other          extend_draft,@"STO_CUDA_ENTRY STV_DEFAULT"
extend_draft:
.text.extend_draft:
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 16
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 18
        /*0010*/                   S2UR UR6, SR_CTAID.X ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 19
        /*0020*/                   LDCU.128 UR8, c[0x0][0x390] ;
        /*0030*/                   LDCU.64 UR18, c[0x0][0x358] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0040*/                   S2R R27, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 21
        /*0050*/                   LDCU.128 UR12, c[0x0][0x380] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 19
        /*0060*/                   USHF.L.U32 UR16, UR6, 0x3, URZ ;
        /*0070*/                   UIADD3 UR4, UP0, UPT, UR16, UR10, URZ ;
        /*0080*/                   ULEA.HI.X UR5, UR6, UR11, URZ, 0x3, UP0 ;
        /*0090*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
        /*00a0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        // Load the request-state slot, distinct from the physical draft row.
        /*00b0*/                   LDG.E.64 R2, desc[UR18][R2.64] ;
        /*00c0*/                   R2UR UR4, R2 ;
        /*00d0*/                   R2UR UR5, R3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 20
        /*00e0*/                   ULEA UR7, UP0, UR4, UR8, 0x2 ;
        /*00f0*/                   ULEA.HI.X UR8, UR4, UR9, UR5, 0x2, UP0 ;
        /*0100*/                   IMAD.U32 R6, RZ, RZ, UR7 ;
        /*0110*/                   IMAD.U32 R7, RZ, RZ, UR8 ;
        // Read the committed length for the selected slot.
        /*0120*/                   LDG.E R6, desc[UR18][R6.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 22
        /*0130*/                   ULEA UR6, UP0, UR6, UR12, 0x6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0140*/                   LOP3.LUT R4, R27, 0x7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 22
        /*0150*/                   ULEA.HI.X.SX32 UR7, UR16, UR13, 0x3, UP0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*0160*/                   IMAD.U32 R8, RZ, RZ, UR6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 21
        /*0170*/                   ULEA UR11, UP0, UR4, UR14, 0x14 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*0180*/                   IMAD.U32 R9, RZ, RZ, UR7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 21
        /*0190*/                   ULEA.HI.X UR12, UR4, UR15, UR5, 0x14, UP0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*01a0*/                   IMAD.MOV.U32 R12, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*01b0*/                   LOP3.LUT R24, R4, 0x80, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 20
        /*01c0*/                   R2UR UR8, R6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*01d0*/                   LDG.E.64 R6, desc[UR18][R8.64+0x30] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*01e0*/                   UIADD3 UR10, UPT, UPT, UR8, -0x401, URZ ;
        /*01f0*/                   IADD3 R0, PT, PT, R4, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0200*/                   ISETP.GT.AND P0, PT, R0.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0210*/                   LEA R2, P1, R0, UR11, 0x2 ;
        /*0220*/                   LEA.HI.X.SX32 R3, R0, UR12, 0x2, P1 ;
        // Read a candidate history token under the position and previous-match predicates.
        /*0230*/               @P0 LDG.E R12, desc[UR18][R2.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0240*/                   IADD3 R5, PT, PT, R24, UR10, RZ ;
        /*0250*/                   LOP3.LUT R0, R4, 0x100, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0260*/                   ISETP.GT.AND P1, PT, R5.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0270*/                   LEA R16, P0, R5.reuse, UR11, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0280*/                   IADD3 R8, PT, PT, R0, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0290*/                   IMAD.MOV.U32 R13, RZ, RZ, -0x1 ;
        /*02a0*/                   LEA.HI.X.SX32 R17, R5, UR12, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*02b0*/                   ISETP.GT.AND P2, PT, R8.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*02c0*/                   LEA R14, P0, R8, UR11, 0x2 ;
        /*02d0*/               @P1 LDG.E R13, desc[UR18][R16.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*02e0*/                   LOP3.LUT R25, R4, 0x300, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*02f0*/                   IMAD.MOV.U32 R21, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0300*/                   IADD3 R27, PT, PT, R27, 0x380, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0310*/                   LEA.HI.X.SX32 R15, R8, UR12, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0320*/                   IADD3 R5, PT, PT, R25, UR10, RZ ;
        /*0330*/                   IADD3 R9, PT, PT, R27, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0340*/               @P2 LDG.E R21, desc[UR18][R14.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0350*/                   ISETP.GT.AND P2, PT, R5, -0x1, PT ;
        /*0360*/                   ISETP.GT.AND P3, PT, R9, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0370*/                   LEA R10, P0, R5, UR11, 0x2 ;
        /*0380*/                   LEA R8, P1, R9, UR11, 0x2 ;
        /*0390*/                   IMAD.MOV.U32 R22, RZ, RZ, -0x1 ;
        /*03a0*/                   LEA.HI.X.SX32 R11, R5, UR12, 0x2, P0 ;
        /*03b0*/                   IMAD.MOV.U32 R23, RZ, RZ, -0x1 ;
        /*03c0*/                   LEA.HI.X.SX32 R9, R9, UR12, 0x2, P1 ;
        /*03d0*/               @P2 LDG.E R22, desc[UR18][R10.64] ;
        /*03e0*/               @P3 LDG.E R23, desc[UR18][R8.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*03f0*/                   IADD3 R28, PT, PT, R4, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*0400*/                   IMAD.U32 R18, RZ, RZ, UR6 ;
        /*0410*/                   IMAD.U32 R19, RZ, RZ, UR7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0420*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*0430*/                   LDG.E.64 R18, desc[UR18][R18.64+0x28] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*0440*/                   R2UR UR14, R6 ;
        /*0450*/                   R2UR UR15, R7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0460*/                   ISETP.NE.U32.AND P2, PT, R12, UR14, PT ;
        /*0470*/                   SHF.R.S32.HI R12, RZ, 0x1f, R12 ;
        /*0480*/                   ISETP.NE.U32.AND.EX P2, PT, R12, UR15, PT, P2 ;
        /*0490*/                   ISETP.GT.AND P0, PT, R28, RZ, !P2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*04a0*/               @P0 LDG.E R31, desc[UR18][R2.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*04b0*/                   ISETP.NE.U32.AND P6, PT, R13, UR14, PT ;
        /*04c0*/                   SHF.R.S32.HI R13, RZ, 0x1f, R13 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*04d0*/                   IADD3 R24, PT, PT, R24, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*04e0*/                   ISETP.NE.U32.AND.EX P6, PT, R13, UR15, PT, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*04f0*/                   LOP3.LUT R26, R4, 0x180, RZ, 0xfc, !PT ;
        /*0500*/                   ISETP.GT.AND P4, PT, R24, RZ, !P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0510*/                   ISETP.NE.U32.AND P1, PT, R21, UR14, PT ;
        /*0520*/                   SHF.R.S32.HI R21, RZ, 0x1f, R21 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0530*/                   IADD3 R5, PT, PT, R26, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0540*/                   IMAD.MOV.U32 R29, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0550*/                   ISETP.NE.U32.AND.EX P1, PT, R21, UR15, PT, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0560*/                   IADD3 R0, PT, PT, R0, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0570*/                   ISETP.GT.AND P0, PT, R5.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0580*/               @P4 LDG.E R29, desc[UR18][R16.64+-0x4] ;
        /*0590*/                   LEA R6, P3, R5, UR11, 0x2 ;
        /*05a0*/                   ISETP.GT.AND P5, PT, R0, RZ, !P1 ;
        /*05b0*/                   LEA.HI.X.SX32 R7, R5, UR12, 0x2, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*05c0*/                   ISETP.NE.U32.AND P4, PT, R22, UR14, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*05d0*/                   IMAD.MOV.U32 R32, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*05e0*/                   ISETP.NE.U32.AND P3, PT, R23, UR14, PT ;
        /*05f0*/                   SHF.R.S32.HI R22, RZ, 0x1f, R22 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0600*/                   IMAD.MOV.U32 R35, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0610*/                   SHF.R.S32.HI R23, RZ, 0x1f, R23 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0620*/               @P0 LDG.E R32, desc[UR18][R6.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0630*/                   ISETP.NE.U32.AND.EX P4, PT, R22, UR15, PT, P4 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0640*/                   IADD3 R25, PT, PT, R25, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0650*/               @P5 LDG.E R35, desc[UR18][R14.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0660*/                   ISETP.NE.U32.AND.EX P3, PT, R23, UR15, PT, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0670*/                   IADD3 R27, PT, PT, R27, UR10, RZ ;
        /*0680*/                   ISETP.GT.AND P0, PT, R25, RZ, !P4 ;
        /*0690*/                   ISETP.GT.AND P5, PT, R27, RZ, !P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*06a0*/                   IMAD.MOV.U32 R21, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*06b0*/                   LOP3.LUT R23, R4, 0x200, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*06c0*/                   IMAD.MOV.U32 R33, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*06d0*/                   IADD3 R5, PT, PT, R23, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*06e0*/               @P0 LDG.E R21, desc[UR18][R10.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*06f0*/                   ISETP.GT.AND P0, PT, R5, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0700*/               @P5 LDG.E R33, desc[UR18][R8.64+-0x4] ;
        /*0710*/                   LEA R12, P5, R5.reuse, UR11, 0x2 ;
        /*0720*/                   P2R R38, PR, RZ, 0x8 ;
        /*0730*/                   LEA.HI.X.SX32 R13, R5, UR12, 0x2, P5 ;
        /*0740*/                   ISETP.GT.AND P3, PT, R28, -0x1, !P2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0750*/                   LOP3.LUT R22, R4, 0x280, RZ, 0xfc, !PT ;
        /*0760*/                   IADD3 R30, PT, PT, R22, UR10, RZ ;
        /*0770*/                   P2R R45, PR, RZ, 0x8 ;
        /*0780*/                   ISETP.EQ.U32.AND P2, PT, R18, R31, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0790*/                   SHF.R.S32.HI R5, RZ, 0x1f, R31 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*07a0*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
        /*07b0*/               @P0 LDG.E R31, desc[UR18][R12.64] ;
        /*07c0*/                   LEA R4, P0, R30.reuse, UR11, 0x2 ;
        /*07d0*/                   ISETP.EQ.U32.AND.EX P3, PT, R19, R5, P3, P2 ;
        /*07e0*/                   LEA.HI.X.SX32 R5, R30.reuse, UR12, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*07f0*/                   ISETP.GT.AND P0, PT, R30, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0800*/                   IMAD.MOV.U32 R30, RZ, RZ, -0x1 ;
        /*0810*/               @P0 LDG.E R30, desc[UR18][R4.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0820*/                   IADD3 R23, PT, PT, R23, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0830*/                   IMAD.MOV.U32 R43, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0840*/                   IADD3 R22, PT, PT, R22, UR10, RZ ;
        /*0850*/                   IADD3 R26, PT, PT, R26, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0860*/                   IMAD.MOV.U32 R39, RZ, RZ, -0x1 ;
        /*0870*/                   IMAD.MOV.U32 R37, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0880*/                   ISETP.NE.U32.AND P2, PT, R31, UR14, PT ;
        /*0890*/                   SHF.R.S32.HI R31, RZ, 0x1f, R31 ;
        /*08a0*/                   ISETP.NE.U32.AND.EX P2, PT, R31, UR15, PT, P2 ;
        /*08b0*/                   ISETP.GT.AND P0, PT, R23, RZ, !P2 ;
        /*08c0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R30 ;
        /*08d0*/                   ISETP.NE.U32.AND P5, PT, R30, UR14, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*08e0*/               @P0 LDG.E R43, desc[UR18][R12.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*08f0*/                   ISETP.NE.U32.AND.EX P5, PT, R31, UR15, PT, P5 ;
        /*0900*/                   ISETP.GT.AND P0, PT, R22, RZ, !P5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0910*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
        /*0920*/                   P2R R34, PR, RZ, 0x20 ;
        /*0930*/               @P0 LDG.E R31, desc[UR18][R4.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0940*/                   ISETP.NE.U32.AND P0, PT, R32, UR14, PT ;
        /*0950*/                   SHF.R.S32.HI R32, RZ, 0x1f, R32 ;
        /*0960*/                   ISETP.NE.U32.AND.EX P0, PT, R32, UR15, PT, P0 ;
        /*0970*/                   ISETP.GT.AND P5, PT, R26, RZ, !P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0980*/               @P5 LDG.E R39, desc[UR18][R6.64+-0x4] ;
        /*0990*/                   ISETP.GT.AND P5, PT, R24, -0x1, !P6 ;
        /*09a0*/                   ISETP.EQ.U32.AND P6, PT, R18, R29, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*09b0*/                   SHF.R.S32.HI R29, RZ, 0x1f, R29 ;
        /*09c0*/                   P2R R36, PR, RZ, 0x20 ;
        /*09d0*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R29, P5, P6 ;
        /*09e0*/                   ISETP.GT.AND P6, PT, R28, 0x1, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*09f0*/               @P6 LDG.E R37, desc[UR18][R2.64+-0x8] ;
        /*0a00*/                   ISETP.GT.AND P6, PT, R0, -0x1, !P1 ;
        /*0a10*/                   ISETP.EQ.U32.AND P1, PT, R18, R35, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0a20*/                   SHF.R.S32.HI R35, RZ, 0x1f, R35 ;
        /*0a30*/                   P2R R32, PR, RZ, 0x40 ;
        /*0a40*/                   ISETP.EQ.U32.AND.EX P6, PT, R19, R35, P6, P1 ;
        /*0a50*/                   ISETP.GT.AND P1, PT, R24, 0x1, P5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0a60*/                   IMAD.MOV.U32 R35, RZ, RZ, -0x1 ;
        /*0a70*/                   P2R R49, PR, RZ, 0x8 ;
        /*0a80*/                   ISETP.NE.AND P3, PT, R38, RZ, PT ;
        /*0a90*/                   ISETP.GT.AND P3, PT, R27, -0x1, !P3 ;
        /*0aa0*/               @P1 LDG.E R35, desc[UR18][R16.64+-0x8] ;
        /*0ab0*/                   ISETP.EQ.U32.AND P1, PT, R18, R33, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0ac0*/                   SHF.R.S32.HI R33, RZ, 0x1f, R33 ;
        /*0ad0*/                   P2R R38, PR, RZ, 0x20 ;
        /*0ae0*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R33, P3, P1 ;
        /*0af0*/                   ISETP.GT.AND P1, PT, R0, 0x1, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0b00*/                   IMAD.MOV.U32 R33, RZ, RZ, -0x1 ;
        /*0b10*/                   P2R R41, PR, RZ, 0x8 ;
        /*0b20*/                   ISETP.GT.AND P3, PT, R25, -0x1, !P4 ;
        /*0b30*/                   P2R R40, PR, RZ, 0x8 ;
        /*0b40*/               @P1 LDG.E R33, desc[UR18][R14.64+-0x8] ;
        /*0b50*/                   ISETP.EQ.U32.AND P1, PT, R18, R21, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0b60*/                   SHF.R.S32.HI R21, RZ, 0x1f, R21 ;
        /*0b70*/                   ISETP.EQ.U32.AND.EX P3, PT, R19, R21, P3, P1 ;
        /*0b80*/                   ISETP.GT.AND P1, PT, R27, 0x1, P5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0b90*/                   IMAD.MOV.U32 R29, RZ, RZ, -0x1 ;
        /*0ba0*/                   ISETP.GT.AND P2, PT, R23, -0x1, !P2 ;
        /*0bb0*/                   P2R R30, PR, RZ, 0x40 ;
        /*0bc0*/                   P2R R42, PR, RZ, 0x40 ;
        /*0bd0*/               @P1 LDG.E R29, desc[UR18][R8.64+-0x8] ;
        /*0be0*/                   IMAD.MOV.U32 R21, RZ, RZ, -0x1 ;
        /*0bf0*/                   P2R R48, PR, RZ, 0x20 ;
        /*0c00*/                   ISETP.NE.AND P5, PT, R34, RZ, PT ;
        /*0c10*/                   P2R R34, PR, RZ, 0x4 ;
        /*0c20*/                   ISETP.EQ.U32.AND P1, PT, R18, R43, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0c30*/                   SHF.R.S32.HI R43, RZ, 0x1f, R43 ;
        /*0c40*/                   ISETP.EQ.U32.AND.EX P6, PT, R19, R43, P2, P1 ;
        /*0c50*/                   ISETP.GT.AND P1, PT, R25, 0x1, P3 ;
        /*0c60*/                   ISETP.GT.AND P2, PT, R22, -0x1, !P5 ;
        /*0c70*/                   P2R R44, PR, RZ, 0x4 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0c80*/               @P1 LDG.E R21, desc[UR18][R10.64+-0x8] ;
        /*0c90*/                   ISETP.EQ.U32.AND P1, PT, R18, R31, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0ca0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R31 ;
        /*0cb0*/                   ISETP.EQ.U32.AND.EX P2, PT, R19, R31, P2, P1 ;
        /*0cc0*/                   ISETP.GT.AND P1, PT, R23, 0x1, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0cd0*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
        /*0ce0*/                   ISETP.GT.AND P5, PT, R26, -0x1, !P0 ;
        /*0cf0*/               @P1 LDG.E R31, desc[UR18][R12.64+-0x8] ;
        /*0d00*/                   ISETP.EQ.U32.AND P0, PT, R18, R39, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0d10*/                   SHF.R.S32.HI R39, RZ, 0x1f, R39 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*0d20*/                   IMAD.U32 R18, RZ, RZ, UR6 ;
        /*0d30*/                   ISETP.EQ.U32.AND.EX P1, PT, R19, R39, P5, P0 ;
        /*0d40*/                   IMAD.U32 R19, RZ, RZ, UR7 ;
        /*0d50*/                   LDG.E.64 R18, desc[UR18][R18.64+0x20] ;
        /*0d60*/                   ISETP.GT.AND P0, PT, R22, 0x1, P2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0d70*/                   IMAD.MOV.U32 R39, RZ, RZ, -0x1 ;
        /*0d80*/               @P0 LDG.E R39, desc[UR18][R4.64+-0x8] ;
        /*0d90*/                   P2R R50, PR, RZ, 0x2 ;
        /*0da0*/                   ISETP.GT.AND P1, PT, R26, 0x1, P1 ;
        /*0db0*/                   ISETP.NE.AND P4, PT, R49, RZ, PT ;
        /*0dc0*/                   P2R R47, PR, RZ, 0x8 ;
        /*0dd0*/                   ISETP.NE.AND P3, PT, R38, RZ, PT ;
        /*0de0*/                   P2R R43, PR, RZ, 0x4 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0df0*/                   SHF.R.S32.HI R53, RZ, 0x1f, R35 ;
        /*0e00*/                   P2R R46, PR, RZ, 0x40 ;
        /*0e10*/                   ISETP.NE.AND P6, PT, R42, RZ, PT ;
        /*0e20*/                   P2R R42, PR, RZ, 0x20 ;
        /*0e30*/                   ISETP.EQ.U32.AND P0, PT, R18, R37, PT ;
        /*0e40*/                   SHF.R.S32.HI R37, RZ, 0x1f, R37 ;
        /*0e50*/                   ISETP.EQ.U32.AND.EX P0, PT, R19, R37, P4, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0e60*/                   IMAD.MOV.U32 R37, RZ, RZ, -0x1 ;
        /*0e70*/               @P1 LDG.E R37, desc[UR18][R6.64+-0x8] ;
        /*0e80*/                   ISETP.GT.AND P1, PT, R28, 0x2, P0 ;
        /*0e90*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1 ;
        /*0ea0*/               @P1 LDG.E R28, desc[UR18][R2.64+-0xc] ;
        /*0eb0*/                   ISETP.EQ.U32.AND P1, PT, R18, R35, PT ;
        /*0ec0*/                   ISETP.EQ.U32.AND.EX P1, PT, R19, R53, P3, P1 ;
        /*0ed0*/                   ISETP.GT.AND P2, PT, R24, 0x2, P1 ;
        /*0ee0*/                   IMAD.MOV.U32 R35, RZ, RZ, -0x1 ;
        /*0ef0*/                   P2R R51, PR, RZ, 0x1 ;
        /*0f00*/                   ISETP.NE.AND P0, PT, R46, RZ, PT ;
        /*0f10*/                   P2R R46, PR, RZ, 0x2 ;
        /*0f20*/                   ISETP.NE.AND P1, PT, R43, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0f30*/                   SHF.R.S32.HI R43, RZ, 0x1f, R33 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0f40*/               @P2 LDG.E R35, desc[UR18][R16.64+-0xc] ;
        /*0f50*/                   ISETP.EQ.U32.AND P2, PT, R18, R33, PT ;
        /*0f60*/                   ISETP.EQ.U32.AND.EX P2, PT, R19, R43, P6, P2 ;
        /*0f70*/                   ISETP.GT.AND P3, PT, R0, 0x2, P2 ;
        /*0f80*/                   IMAD.MOV.U32 R24, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0f90*/                   SHF.R.S32.HI R3, RZ, 0x1f, R31 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0fa0*/               @P3 LDG.E R24, desc[UR18][R14.64+-0xc] ;
        /*0fb0*/                   ISETP.EQ.U32.AND P3, PT, R18, R31, PT ;
        /*0fc0*/                   ISETP.EQ.U32.AND.EX P3, PT, R19, R3, P0, P3 ;
        /*0fd0*/                   ISETP.GT.AND P4, PT, R23, 0x2, P3 ;
        /*0fe0*/                   IMAD.MOV.U32 R0, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0ff0*/                   SHF.R.S32.HI R17, RZ, 0x1f, R39 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*1000*/               @P4 LDG.E R0, desc[UR18][R12.64+-0xc] ;
        /*1010*/                   ISETP.EQ.U32.AND P4, PT, R18, R39, PT ;
        /*1020*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R17, P1, P4 ;
        /*1030*/                   ISETP.GT.AND P4, PT, R22, 0x2, P5 ;
        /*1040*/                   IMAD.MOV.U32 R17, RZ, RZ, -0x1 ;
        /*1050*/                   P2R R2, PR, RZ, 0x4 ;
        /*1060*/                   ISETP.NE.AND P2, PT, R47, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1070*/                   SHF.R.S32.HI R15, RZ, 0x1f, R21 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*1080*/               @P4 LDG.E R17, desc[UR18][R4.64+-0xc] ;
        /*1090*/                   ISETP.EQ.U32.AND P4, PT, R18, R21, PT ;
        /*10a0*/                   ISETP.EQ.U32.AND.EX P4, PT, R19, R15, P2, P4 ;
        /*10b0*/                   P2R R23, PR, RZ, 0x20 ;
        /*10c0*/                   ISETP.GT.AND P5, PT, R25, 0x2, P4 ;
        /*10d0*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x1 ;
        /*10e0*/                   P2R R3, PR, RZ, 0x1 ;
        /*10f0*/                   ISETP.NE.AND P0, PT, R48, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1100*/                   SHF.R.S32.HI R13, RZ, 0x1f, R29 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*1110*/               @P5 LDG.E R15, desc[UR18][R10.64+-0xc] ;
        /*1120*/                   ISETP.EQ.U32.AND P5, PT, R18, R29, PT ;
        /*1130*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R13, P0, P5 ;
        /*1140*/                   ISETP.GT.AND P6, PT, R27, 0x2, P5 ;
        /*1150*/                   IMAD.MOV.U32 R29, RZ, RZ, -0x1 ;
        /*1160*/                   P2R R14, PR, RZ, 0x8 ;
        /*1170*/                   P2R R16, PR, RZ, 0x2 ;
        /*1180*/                   ISETP.NE.AND P3, PT, R50, RZ, PT ;
        /*1190*/                   ISETP.NE.AND P1, PT, R30, RZ, PT ;
        /*11a0*/               @P6 LDG.E R29, desc[UR18][R8.64+-0xc] ;
        /*11b0*/                   P2R R31, PR, RZ, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*11c0*/                   SEL R21, RZ, 0x1, !P3 ;
        /*11d0*/                   ISETP.NE.AND P1, PT, R38, RZ, PT ;
        /*11e0*/                   P2R R38, PR, RZ, 0x2 ;
        /*11f0*/                   ISETP.NE.AND P1, PT, R49, RZ, PT ;
        /*1200*/                   P2R R33, PR, RZ, 0x2 ;
        /*1210*/                   ISETP.NE.AND P1, PT, R44, RZ, PT ;
        /*1220*/                   P2R R12, PR, RZ, 0x2 ;
        /*1230*/                   ISETP.NE.AND P1, PT, R34, RZ, PT ;
        /*1240*/                   P2R R34, PR, RZ, 0x2 ;
        /*1250*/                   ISETP.NE.AND P1, PT, R40, RZ, PT ;
        /*1260*/                   P2R R39, PR, RZ, 0x2 ;
        /*1270*/                   ISETP.NE.AND P1, PT, R41, RZ, PT ;
        /*1280*/                   P2R R40, PR, RZ, 0x2 ;
        /*1290*/                   ISETP.NE.AND P1, PT, R42, RZ, PT ;
        /*12a0*/                   P2R R42, PR, RZ, 0x2 ;
        /*12b0*/                   ISETP.NE.AND P1, PT, R32, RZ, PT ;
        /*12c0*/                   P2R R41, PR, RZ, 0x2 ;
        /*12d0*/                   ISETP.NE.AND P1, PT, R36, RZ, PT ;
        /*12e0*/                   P2R R32, PR, RZ, 0x2 ;
        /*12f0*/                   ISETP.NE.AND P1, PT, R45, RZ, PT ;
        /*1300*/                   P2R R30, PR, RZ, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1310*/                   SHF.R.S32.HI R5, RZ, 0x1f, R37 ;
        /*1320*/                   ISETP.EQ.U32.AND P6, PT, R18, R37, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1330*/                   SEL R18, RZ, 0x1, !P2 ;
        /*1340*/                   ISETP.EQ.U32.AND.EX P6, PT, R19, R5, P3, P6 ;
        /*1350*/                   ISETP.NE.AND P3, PT, R14, RZ, PT ;
        /*1360*/                   SEL R14, RZ, 0x1, !P0 ;
        /*1370*/                   ISETP.NE.AND P0, PT, R3, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*1380*/                   IMAD.U32 R3, RZ, RZ, UR7 ;
        /*1390*/                   ISETP.NE.AND P2, PT, R2, RZ, PT ;
        /*13a0*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*13b0*/                   LDG.E.64 R2, desc[UR18][R2.64+0x18] ;
        /*13c0*/                   ISETP.GT.AND P1, PT, R26, 0x2, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*13d0*/                   IMAD.MOV.U32 R5, RZ, RZ, -0x1 ;
        /*13e0*/               @P1 LDG.E R5, desc[UR18][R6.64+-0xc] ;
        /*13f0*/                   ISETP.NE.AND P1, PT, R30, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1400*/                   SEL R4, RZ, 0x1, !P1 ;
        /*1410*/                   ISETP.NE.AND P1, PT, R32, RZ, PT ;
        /*1420*/                   SEL R30, RZ, 0x1, !P1 ;
        /*1430*/                   ISETP.NE.AND P1, PT, R41, RZ, PT ;
        /*1440*/                   SEL R26, RZ, 0x1, !P1 ;
        /*1450*/                   ISETP.NE.AND P1, PT, R42, RZ, PT ;
        /*1460*/                   SEL R13, RZ, 0x1, !P1 ;
        /*1470*/                   ISETP.NE.AND P1, PT, R40, RZ, PT ;
        /*1480*/                   SEL R11, RZ, 0x1, !P1 ;
        /*1490*/                   ISETP.NE.AND P1, PT, R39, RZ, PT ;
        /*14a0*/                   SEL R10, RZ, 0x1, !P1 ;
        /*14b0*/                   ISETP.NE.AND P1, PT, R34, RZ, PT ;
        /*14c0*/                   SEL R9, RZ, 0x1, !P1 ;
        /*14d0*/                   ISETP.NE.AND P1, PT, R12, RZ, PT ;
        /*14e0*/                   SEL R12, RZ, 0x1, !P1 ;
        /*14f0*/                   ISETP.NE.AND P1, PT, R33, RZ, PT ;
        /*1500*/                   SEL R33, RZ, 0x1, !P1 ;
        /*1510*/                   ISETP.NE.AND P1, PT, R38, RZ, PT ;
        /*1520*/                   SEL R8, RZ, 0x1, !P1 ;
        /*1530*/                   ISETP.NE.AND P1, PT, R31, RZ, PT ;
        /*1540*/                   SEL R27, RZ, 0x1, !P1 ;
        /*1550*/                   ISETP.NE.AND P1, PT, R16, RZ, PT ;
        /*1560*/                   SEL R16, RZ, 0x1, !P0 ;
        /*1570*/                   SEL R19, RZ, 0x1, !P1 ;
        /*1580*/                   ISETP.NE.AND P0, PT, R51, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1590*/                   SHF.R.S32.HI R7, RZ, 0x1f, R28 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*15a0*/                   SEL R32, RZ, 0x1, !P0 ;
        /*15b0*/                   SEL R25, RZ, 0x1, !P3 ;
        /*15c0*/                   PRMT R11, R11, 0x5410, RZ ;
        /*15d0*/                   PRMT R14, R14, 0x5410, RZ ;
        /*15e0*/                   PRMT R18, R18, 0x5410, RZ ;
        /*15f0*/                   IMAD.IADD R14, R14, 0x1, R11 ;
        /*1600*/                   PRMT R11, R10, 0x5410, RZ ;
        /*1610*/                   PRMT R9, R9, 0x5410, RZ ;
        /*1620*/                   PRMT R16, R16, 0x5410, RZ ;
        /*1630*/                   PRMT R12, R12, 0x5410, RZ ;
        /*1640*/                   PRMT R19, R19, 0x5410, RZ ;
        /*1650*/                   IMAD.IADD R18, R18, 0x1, R11 ;
        /*1660*/                   IMAD.IADD R10, R16, 0x1, R9 ;
        /*1670*/                   IMAD.IADD R11, R19, 0x1, R12 ;
        /*1680*/                   PRMT R26, R26, 0x5410, RZ ;
        /*1690*/                   PRMT R27, R27, 0x5410, RZ ;
        /*16a0*/                   PRMT R11, R11, 0x5410, RZ ;
        /*16b0*/                   IMAD.IADD R27, R27, 0x1, R26 ;
        /*16c0*/                   SEL R22, RZ, 0x1, !P5 ;
        /*16d0*/                   PRMT R27, R27, 0x5410, RZ ;
        /*16e0*/                   PRMT R4, R4, 0x5410, RZ ;
        /*16f0*/                   PRMT R33, R33, 0x5410, RZ ;
        /*1700*/                   PRMT R8, R8, 0x5410, RZ ;
        /*1710*/                   PRMT R32, R32, 0x5410, RZ ;
        /*1720*/                   PRMT R10, R10, 0x5410, RZ ;
        /*1730*/                   PRMT R25, R25, 0x5410, RZ ;
        /*1740*/                   IMAD.IADD R10, R10, 0x1, R25 ;
        /*1750*/                   PRMT R10, R10, 0x5410, RZ ;
	//## File "triton/language/standard.py", line 191
        /*1760*/                   S2UR UR5, SR_CgaCtaId ;
        /*1770*/                   ISETP.EQ.U32.AND P1, PT, R2, R28, PT ;
        /*1780*/                   ISETP.EQ.U32.AND.EX P1, PT, R3, R7, P0, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1790*/                   SHF.R.S32.HI R7, RZ, 0x1f, R35 ;
        /*17a0*/                   P2R R6, PR, RZ, 0x2 ;
        /*17b0*/                   ISETP.NE.AND P1, PT, R46, RZ, PT ;
        /*17c0*/                   ISETP.EQ.U32.AND P0, PT, R2, R35, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*17d0*/                   SEL R31, RZ, 0x1, !P1 ;
        /*17e0*/                   ISETP.EQ.U32.AND.EX P0, PT, R3.reuse, R7, P1, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*17f0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R24 ;
        /*1800*/                   ISETP.EQ.U32.AND P1, PT, R2, R24, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1810*/                   SEL R28, RZ, 0x1, !P2 ;
        /*1820*/                   ISETP.EQ.U32.AND.EX P1, PT, R3, R7, P2, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1830*/                   SHF.R.S32.HI R7, RZ, 0x1f, R0 ;
        /*1840*/                   ISETP.EQ.U32.AND P2, PT, R2, R0, PT ;
        /*1850*/                   ISETP.EQ.U32.AND.EX P2, PT, R3, R7, P3, P2 ;
        /*1860*/                   SHF.R.S32.HI R7, RZ, 0x1f, R15 ;
        /*1870*/                   ISETP.EQ.U32.AND P3, PT, R2, R15, PT ;
        /*1880*/                   ISETP.EQ.U32.AND.EX P3, PT, R3, R7, P4, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1890*/                   S2R R0, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*18a0*/                   SEL R15, RZ, 0x1, !P3 ;
        /*18b0*/                   ISETP.NE.AND P3, PT, R23, RZ, PT ;
        /*18c0*/                   SEL R9, RZ, 0x1, !P3 ;
        /*18d0*/                   SEL R24, RZ, 0x1, !P4 ;
        /*18e0*/                   PRMT R12, R9, 0x5410, RZ ;
        /*18f0*/                   PRMT R24, R24, 0x5410, RZ ;
        /*1900*/                   IMAD.IADD R9, R11, 0x1, R12 ;
        /*1910*/                   PRMT R11, R18, 0x5410, RZ ;
        /*1920*/                   PRMT R28, R28, 0x5410, RZ ;
        /*1930*/                   IMAD.IADD R24, R11, 0x1, R24 ;
        /*1940*/                   SEL R11, RZ, 0x1, !P1 ;
        /*1950*/                   IMAD.IADD R27, R27, 0x1, R28 ;
        /*1960*/                   PRMT R28, R13, 0x5410, RZ ;
        /*1970*/                   ISETP.EQ.U32.AND P1, PT, R2, R5, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1980*/                   SHF.R.S32.HI R19, RZ, 0x1f, R5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1990*/                   PRMT R13, R21, 0x5410, RZ ;
        /*19a0*/                   PRMT R12, R14, 0x5410, RZ ;
        /*19b0*/                   PRMT R5, R22, 0x5410, RZ ;
        /*19c0*/                   IMAD.IADD R13, R13, 0x1, R28 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*19d0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R29 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*19e0*/                   IMAD.IADD R16, R12, 0x1, R5 ;
        /*19f0*/                   SEL R5, RZ, 0x1, !P6 ;
        /*1a00*/                   IMAD.IADD R23, R33, 0x1, R4 ;
        /*1a10*/                   ISETP.EQ.U32.AND P4, PT, R2, R29, PT ;
        /*1a20*/                   ISETP.EQ.U32.AND.EX P6, PT, R3, R19, P6, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1a30*/                   LOP3.LUT R4, R0, 0x7f, RZ, 0xc0, !PT ;
        /*1a40*/                   ISETP.EQ.U32.AND P1, PT, R2, R17, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1a50*/                   PRMT R13, R13, 0x5410, RZ ;
        /*1a60*/                   PRMT R2, R5, 0x5410, RZ ;
        /*1a70*/                   ISETP.EQ.U32.AND.EX P4, PT, R3, R7, P5, P4 ;
        /*1a80*/                   ISETP.NE.AND P5, PT, R6, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1a90*/                   LOP3.LUT R6, R4.reuse, 0x280, RZ, 0xfc, !PT ;
        /*1aa0*/                   LOP3.LUT R7, R4, 0x200, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1ab0*/                   IMAD.IADD R18, R13, 0x1, R2 ;
        /*1ac0*/                   PRMT R27, R27, 0x5410, RZ ;
        /*1ad0*/                   PRMT R2, R11, 0x5410, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        // Encode length * 1024 + offset so a longer match wins and recency breaks ties.
        /*1ae0*/                   PRMT R6, R7, 0x5410, R6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1af0*/                   PRMT R7, R30, 0x5410, RZ ;
        /*1b00*/                   IMAD.IADD R14, R27, 0x1, R2 ;
        /*1b10*/                   PRMT R23, R23, 0x5410, RZ ;
        /*1b20*/                   PRMT R2, R24, 0x5410, RZ ;
        /*1b30*/                   IMAD.IADD R29, R8, 0x1, R7 ;
        /*1b40*/                   PRMT R15, R15, 0x5410, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1b50*/                   SHF.R.S32.HI R17, RZ, 0x1f, R17 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1b60*/                   IMAD.IADD R23, R23, 0x1, R32 ;
        /*1b70*/                   PRMT R26, R29, 0x5410, RZ ;
        /*1b80*/                   IMAD.IADD R12, R2, 0x1, R15 ;
        /*1b90*/                   PRMT R31, R31, 0x5410, RZ ;
        /*1ba0*/                   ISETP.EQ.U32.AND.EX P1, PT, R3, R17, P3, P1 ;
        /*1bb0*/                   SEL R2, RZ, 0x1, !P5 ;
        /*1bc0*/                   SEL R3, RZ, 0x1, !P4 ;
        /*1bd0*/                   IMAD.IADD R26, R26, 0x1, R31 ;
        /*1be0*/                   PRMT R5, R16, 0x5410, RZ ;
        /*1bf0*/                   PRMT R23, R23, 0x5410, RZ ;
        /*1c00*/                   PRMT R2, R2, 0x5410, RZ ;
        /*1c10*/                   PRMT R16, R3, 0x5410, RZ ;
        /*1c20*/                   SEL R3, RZ, 0x1, !P0 ;
        /*1c30*/                   IMAD.IADD R23, R23, 0x1, R2 ;
        /*1c40*/                   PRMT R26, R26, 0x5410, RZ ;
        /*1c50*/                   SEL R2, RZ, 0x1, !P2 ;
        /*1c60*/                   PRMT R3, R3, 0x5410, RZ ;
        /*1c70*/                   IMAD.IADD R16, R5, 0x1, R16 ;
        /*1c80*/                   PRMT R5, R2, 0x5410, RZ ;
        /*1c90*/                   SEL R2, RZ, 0x1, !P1 ;
        /*1ca0*/                   IMAD.IADD R26, R26, 0x1, R3 ;
        /*1cb0*/                   SEL R3, RZ, 0x1, !P6 ;
        /*1cc0*/                   IMAD.IADD R13, R10, 0x1, R5 ;
        /*1cd0*/                   PRMT R9, R9, 0x5410, RZ ;
        /*1ce0*/                   PRMT R2, R2, 0x5410, RZ ;
        /*1cf0*/                   PRMT R5, R18, 0x5410, RZ ;
        /*1d00*/                   PRMT R10, R3, 0x5410, RZ ;
        /*1d10*/                   IMAD.IADD R2, R9, 0x1, R2 ;
        /*1d20*/                   IMAD.IADD R11, R5, 0x1, R10 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1d30*/                   IMAD.SHL.U32 R5, R26, 0x400, RZ ;
        /*1d40*/                   IMAD.SHL.U32 R10, R23, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1d50*/                   IADD3 R8, PT, PT, R0, 0x380, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1d60*/                   IMAD.SHL.U32 R3, R13, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1d70*/                   LOP3.LUT R7, R4, 0x300, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1d80*/                   IMAD.SHL.U32 R2, R2, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1d90*/                   LOP3.LUT R15, R4, 0x80, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1da0*/                   IMAD.SHL.U32 R9, R16, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1db0*/                   LOP3.LUT R30, R4, 0x180, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1dc0*/                   IMAD.SHL.U32 R12, R12, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1dd0*/                   LOP3.LUT R33, R4, 0x100, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1de0*/                   IMAD.SHL.U32 R14, R14, 0x400, RZ ;
        /*1df0*/                   IMAD.SHL.U32 R11, R11, 0x400, RZ ;
        /*1e00*/                   PRMT R5, R10, 0x5410, R5 ;
        /*1e10*/                   PRMT R7, R7, 0x5410, R8 ;
        /*1e20*/                   PRMT R10, R4, 0x5410, R15 ;
        /*1e30*/                   PRMT R3, R3, 0x5410, R2 ;
        /*1e40*/                   PRMT R8, R33, 0x5410, R30 ;
        /*1e50*/                   PRMT R12, R12, 0x5410, R9 ;
        /*1e60*/                   PRMT R11, R14, 0x5410, R11 ;
        /*1e70*/                   LOP3.LUT R3, R3, R6, RZ, 0xfc, !PT ;
        /*1e80*/                   LOP3.LUT R5, R5, R10, RZ, 0xfc, !PT ;
        /*1e90*/                   LOP3.LUT R7, R12, R7, RZ, 0xfc, !PT ;
        /*1ea0*/                   LOP3.LUT R8, R11, R8, RZ, 0xfc, !PT ;
	//## File "triton/language/standard.py", line 170
        /*1eb0*/                   PRMT R9, R3, 0x7732, RZ ;
        /*1ec0*/                   PRMT R10, R5, 0x7732, RZ ;
        /*1ed0*/                   PRMT R11, R7, 0x7732, RZ ;
        /*1ee0*/                   PRMT R12, R8.reuse, 0x7732, RZ ;
        /*1ef0*/                   LOP3.LUT R2, R3, 0xffff, RZ, 0xc0, !PT ;
        /*1f00*/                   LOP3.LUT R3, R5, 0xffff, RZ, 0xc0, !PT ;
        /*1f10*/                   LOP3.LUT R5, R7, 0xffff, RZ, 0xc0, !PT ;
        /*1f20*/                   IMAD.MOV.U32 R7, RZ, RZ, R9 ;
        /*1f30*/                   LOP3.LUT R6, R8, 0xffff, RZ, 0xc0, !PT ;
        /*1f40*/                   IMAD.MOV.U32 R8, RZ, RZ, R10 ;
        /*1f50*/                   IMAD.MOV.U32 R9, RZ, RZ, R11 ;
        /*1f60*/                   IMAD.MOV.U32 R10, RZ, RZ, R12 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1f70*/                   IMNMX.U32 R2, R2, R3, !PT ;
        /*1f80*/                   IMNMX.U32 R5, R5, R6, !PT ;
        /*1f90*/                   IMNMX.U32 R8, R7, R8, !PT ;
        /*1fa0*/                   IMNMX.U32 R9, R9, R10, !PT ;
        /*1fb0*/                   IMNMX.U32 R5, R5, R2, !PT ;
	//## File "triton/language/standard.py", line 191
        /*1fc0*/                   UMOV UR4, 0x400 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1fd0*/                   IMNMX.U32 R8, R9, R8, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*1fe0*/                   LDC.64 R10, c[0x0][0x3a0] ;
        /*1ff0*/                   IMNMX.U32 R5, R8, R5, !PT ;
	//## File "triton/language/standard.py", line 191
        // Reduce candidate ranks within each warp before selecting a block-wide maximum.
        /*2000*/                   REDUX.MAX.S32 UR8, R5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*2010*/                   LOP3.LUT R2, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 191
        /*2020*/                   ISETP.NE.U32.AND P0, PT, R2, RZ, PT ;
        /*2030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*2040*/                   SHF.R.U32.HI R2, RZ, 0x3, R0 ;
        /*2050*/                   LOP3.LUT R2, R2, 0xc, RZ, 0xc0, !PT ;
        /*2060*/                   IMAD.U32 R7, RZ, RZ, UR8 ;
        /*2070*/              @!P0 STS [R2+UR4], R7 ;
        /*2080*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2090*/                   ISETP.GE.U32.AND P1, PT, R4.reuse, 0x4, PT ;
        /*20a0*/                   LEA R3, R4, UR4, 0x2 ;
        /*20b0*/              @!P1 LDS R20, [R3] ;
        /*20c0*/                   SHFL.BFLY PT, R5, R20, 0x2, 0x1f ;
        /*20d0*/                   LOP3.LUT P0, RZ, R0, 0x3, RZ, 0xc0, !PT ;
        /*20e0*/                   IMNMX R5, R20, R5, !PT ;
        /*20f0*/                   SHFL.BFLY PT, R6, R5, 0x1, 0x1f ;
        /*2100*/                   ISETP.LT.U32.AND P0, PT, R4, 0x4, !P0 ;
        /*2110*/                   IMNMX R6, R5, R6, !PT ;
        /*2120*/               @P0 STS [R3], R6 ;
        /*2130*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2140*/                   LDS R2, [UR4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*2150*/                   SHF.R.U32.HI R5, RZ, 0x5, R0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*2160*/                   LOP3.LUT P1, RZ, R5, 0x1f, R0, 0xf8, !PT ;
        /*2170*/                   BSSY.RECONVERGENT B0, `(.L_x_0) ;
        /*2180*/                   SHF.R.S32.HI R7, RZ, 0x1f, R2 ;
        /*2190*/                   LEA.HI R7, R7, R2, RZ, 0xa ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 40
        /*21a0*/                   LOP3.LUT R9, R7, 0xfffffc00, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*21b0*/                   SHF.R.S32.HI R7, RZ, 0xa, R7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 40
        /*21c0*/                   IADD3 R9, PT, PT, R2.reuse, UR10, -R9 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*21d0*/                   LEA R4, P2, R7, R10, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 39
        // A rank above 1023 implies at least one matching token.
        /*21e0*/                   ISETP.GT.AND P0, PT, R2, 0x3ff, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 42
        /*21f0*/                   LEA R6, P3, R9, UR11, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*2200*/                   LEA.HI.X.SX32 R5, R7, R11, 0x3, P2 ;
        /*2210*/               @P1 BRA `(.L_x_1) ;
        /*2220*/                   S2R R0, SR_LANEID ;
        /*2230*/                   VOTEU.ANY UR4, UPT, PT ;
        /*2240*/                   UPOPC UR8, UR4 ;
        /*2250*/                   UFLO.U32 UR5, UR4 ;
        /*2260*/                   UIMAD.WIDE.U32 UR8, UR8, 0x1, URZ ;
        /*2270*/                   UMOV UR4, URZ ;
        /*2280*/                   UIADD3 UR4, UPT, UPT, UR9, UR4, URZ ;
        /*2290*/                   IMAD.U32 R3, RZ, RZ, UR9 ;
        /*22a0*/                   IMAD.U32 R2, RZ, RZ, UR8 ;
        /*22b0*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
        /*22c0*/                   ISETP.EQ.U32.AND P2, PT, R0, UR5, PT ;
        /*22d0*/               @P2 MEMBAR.ALL.GPU ;
        /*22e0*/               @P2 ERRBAR;
        /*22f0*/               @P2 CGAERRBAR ;
        // Record one row in the match-length histogram. This path exists only in the metrics build.
        /*2300*/               @P2 ATOMG.E.ADD.64.STRONG.GPU PT, RZ, desc[UR18][R4.64], R2 ;
        /*2310*/               @P2 CCTL.IVALL ;
.L_x_1:
        /*2320*/                   BSYNC.RECONVERGENT B0 ;
.L_x_0:
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 42
        /*2330*/                   IMAD.MOV.U32 R2, RZ, RZ, RZ ;
        /*2340*/                   LEA.HI.X.SX32 R7, R9, UR12, 0x2, P3 ;
        /*2350*/              @!P0 BRA `(.L_x_2) ;
        // On a hit, read the observed continuation after the winning endpoint.
        /*2360*/                   LDG.E R2, desc[UR18][R6.64+0x4] ;
.L_x_2:
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 43
        /*2370*/                   SHF.R.S32.HI R0, RZ, 0x1f, R2 ;
        /*2380*/                   SEL R2, R2, UR14, P0 ;
        /*2390*/                   SEL R3, R0, UR15, P0 ;
        /*23a0*/               @P1 EXIT ;
        /*23b0*/                   IMAD.U32 R4, RZ, RZ, UR6 ;
        /*23c0*/                   IMAD.U32 R5, RZ, RZ, UR7 ;
        // Store the next draft ID, choosing the final learned token on a miss.
        /*23d0*/                   STG.E.64 desc[UR18][R4.64+0x38], R2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 41
        /*23e0*/                   EXIT ;
.L_x_3:
        /*23f0*/                   BRA `(.L_x_3);
        /*2400*/                   NOP;
        /*2410*/                   NOP;
        /*2420*/                   NOP;
        /*2430*/                   NOP;
        /*2440*/                   NOP;
        /*2450*/                   NOP;
        /*2460*/                   NOP;
        /*2470*/                   NOP;
.L_x_4:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
