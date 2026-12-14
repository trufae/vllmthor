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
// The ninth slot needs a second observed continuation, so the latest legal endpoint is one token
// earlier than at depth eight.
//
// 1024 endpoints, depth 9, metrics on. Grid (requests).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Draft=*int64, History=*int32,
// Length=*int32, Slots=*int64, Counts=*int64, ROW=262144, DEPTH=9, WINDOW=1024
// Source SHA-256: 77460210bdd5a77115286c4d5fd296d377eea06ba9978ceb6ba1c50d6f9b2505
// Cubin SHA-256:  e4c0175a3b67d2b678ca66e934b82fbab065c532908e53050c2db796bfc2586d

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text.extend_draft        --------------------------
	.section	.text.extend_draft,"ax",@progbits
	.align	128
        .global         extend_draft
        .type           extend_draft,@function
        .size           extend_draft,(.L_x_5 - extend_draft)
        .other          extend_draft,@"STO_CUDA_ENTRY STV_DEFAULT"
extend_draft:
.text.extend_draft:
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 16
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 18
        /*0010*/                   S2UR UR7, SR_CTAID.X ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 19
        /*0020*/                   LDCU.128 UR8, c[0x0][0x390] ;
        /*0030*/                   LDCU.64 UR16, c[0x0][0x358] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0040*/                   S2R R27, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 21
        /*0050*/                   LDCU.128 UR12, c[0x0][0x380] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 19
        /*0060*/                   ULEA UR4, UP0, UR7, UR10, 0x3 ;
        /*0070*/                   ULEA.HI.X UR5, UR7, UR11, URZ, 0x3, UP0 ;
        /*0080*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
        /*0090*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        // Load the request-state slot, distinct from the physical draft row.
        /*00a0*/                   LDG.E.64 R2, desc[UR16][R2.64] ;
        /*00b0*/                   R2UR UR4, R2 ;
        /*00c0*/                   R2UR UR5, R3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 20
        /*00d0*/                   ULEA UR6, UP0, UR4, UR8, 0x2 ;
        /*00e0*/                   ULEA.HI.X UR8, UR4, UR9, UR5, 0x2, UP0 ;
        /*00f0*/                   IMAD.U32 R6, RZ, RZ, UR6 ;
        /*0100*/                   IMAD.U32 R7, RZ, RZ, UR8 ;
        // Read the committed length for the selected slot.
        /*0110*/                   LDG.E R6, desc[UR16][R6.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 22
        /*0120*/                   UIMAD UR6, UR7, 0x48, URZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0130*/                   LOP3.LUT R4, R27, 0x7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 22
        /*0140*/                   UIMAD UR7, UR7, 0x9, URZ ;
        /*0150*/                   UIADD3 UR6, UP0, UPT, UR6, UR12, URZ ;
        /*0160*/                   ULEA.HI.X.SX32 UR7, UR7, UR13, 0x3, UP0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*0170*/                   IMAD.U32 R8, RZ, RZ, UR6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 21
        /*0180*/                   ULEA UR11, UP0, UR4, UR14, 0x14 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*0190*/                   IMAD.U32 R9, RZ, RZ, UR7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 21
        /*01a0*/                   ULEA.HI.X UR12, UR4, UR15, UR5, 0x14, UP0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*01b0*/                   IMAD.MOV.U32 R12, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 20
        /*01c0*/                   R2UR UR8, R6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*01d0*/                   LDG.E.64 R6, desc[UR16][R8.64+0x30] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*01e0*/                   UIADD3 UR10, UPT, UPT, UR8, -0x402, URZ ;
        /*01f0*/                   IADD3 R0, PT, PT, R4, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0200*/                   ISETP.GT.AND P0, PT, R0.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0210*/                   LEA R2, P1, R0, UR11, 0x2 ;
        /*0220*/                   LEA.HI.X.SX32 R3, R0, UR12, 0x2, P1 ;
        // Read a candidate history token under the position and previous-match predicates.
        /*0230*/               @P0 LDG.E R12, desc[UR16][R2.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0240*/                   LOP3.LUT R24, R4, 0x80, RZ, 0xfc, !PT ;
        /*0250*/                   IADD3 R5, PT, PT, R24, UR10, RZ ;
        /*0260*/                   LOP3.LUT R0, R4, 0x100, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0270*/                   ISETP.GT.AND P1, PT, R5.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0280*/                   LEA R16, P0, R5.reuse, UR11, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0290*/                   IADD3 R8, PT, PT, R0, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*02a0*/                   IMAD.MOV.U32 R13, RZ, RZ, -0x1 ;
        /*02b0*/                   LEA.HI.X.SX32 R17, R5, UR12, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*02c0*/                   ISETP.GT.AND P2, PT, R8.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*02d0*/                   LEA R14, P0, R8, UR11, 0x2 ;
        /*02e0*/               @P1 LDG.E R13, desc[UR16][R16.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*02f0*/                   LOP3.LUT R25, R4, 0x300, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0300*/                   IMAD.MOV.U32 R21, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0310*/                   IADD3 R27, PT, PT, R27, 0x380, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0320*/                   LEA.HI.X.SX32 R15, R8, UR12, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0330*/                   IADD3 R5, PT, PT, R25, UR10, RZ ;
        /*0340*/                   IADD3 R9, PT, PT, R27, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0350*/               @P2 LDG.E R21, desc[UR16][R14.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0360*/                   ISETP.GT.AND P2, PT, R5, -0x1, PT ;
        /*0370*/                   ISETP.GT.AND P3, PT, R9, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0380*/                   LEA R10, P0, R5, UR11, 0x2 ;
        /*0390*/                   LEA R8, P1, R9, UR11, 0x2 ;
        /*03a0*/                   IMAD.MOV.U32 R22, RZ, RZ, -0x1 ;
        /*03b0*/                   LEA.HI.X.SX32 R11, R5, UR12, 0x2, P0 ;
        /*03c0*/                   IMAD.MOV.U32 R23, RZ, RZ, -0x1 ;
        /*03d0*/                   LEA.HI.X.SX32 R9, R9, UR12, 0x2, P1 ;
        /*03e0*/               @P2 LDG.E R22, desc[UR16][R10.64] ;
        /*03f0*/               @P3 LDG.E R23, desc[UR16][R8.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0400*/                   IADD3 R28, PT, PT, R4, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*0410*/                   IMAD.U32 R18, RZ, RZ, UR6 ;
        /*0420*/                   IMAD.U32 R19, RZ, RZ, UR7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0430*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*0440*/                   LDG.E.64 R18, desc[UR16][R18.64+0x28] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 26
        /*0450*/                   R2UR UR14, R6 ;
        /*0460*/                   R2UR UR15, R7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0470*/                   ISETP.NE.U32.AND P2, PT, R12, UR14, PT ;
        /*0480*/                   SHF.R.S32.HI R12, RZ, 0x1f, R12 ;
        /*0490*/                   ISETP.NE.U32.AND.EX P2, PT, R12, UR15, PT, P2 ;
        /*04a0*/                   ISETP.GT.AND P0, PT, R28, RZ, !P2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*04b0*/               @P0 LDG.E R31, desc[UR16][R2.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*04c0*/                   ISETP.NE.U32.AND P6, PT, R13, UR14, PT ;
        /*04d0*/                   SHF.R.S32.HI R13, RZ, 0x1f, R13 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*04e0*/                   IADD3 R24, PT, PT, R24, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*04f0*/                   ISETP.NE.U32.AND.EX P6, PT, R13, UR15, PT, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0500*/                   LOP3.LUT R26, R4, 0x180, RZ, 0xfc, !PT ;
        /*0510*/                   ISETP.GT.AND P4, PT, R24, RZ, !P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0520*/                   ISETP.NE.U32.AND P1, PT, R21, UR14, PT ;
        /*0530*/                   SHF.R.S32.HI R21, RZ, 0x1f, R21 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0540*/                   IADD3 R5, PT, PT, R26, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0550*/                   IMAD.MOV.U32 R29, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0560*/                   ISETP.NE.U32.AND.EX P1, PT, R21, UR15, PT, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0570*/                   IADD3 R0, PT, PT, R0, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0580*/                   ISETP.GT.AND P0, PT, R5.reuse, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0590*/               @P4 LDG.E R29, desc[UR16][R16.64+-0x4] ;
        /*05a0*/                   LEA R6, P3, R5, UR11, 0x2 ;
        /*05b0*/                   ISETP.GT.AND P5, PT, R0, RZ, !P1 ;
        /*05c0*/                   LEA.HI.X.SX32 R7, R5, UR12, 0x2, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*05d0*/                   ISETP.NE.U32.AND P4, PT, R22, UR14, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*05e0*/                   IMAD.MOV.U32 R32, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*05f0*/                   ISETP.NE.U32.AND P3, PT, R23, UR14, PT ;
        /*0600*/                   SHF.R.S32.HI R22, RZ, 0x1f, R22 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0610*/                   IMAD.MOV.U32 R35, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0620*/                   SHF.R.S32.HI R23, RZ, 0x1f, R23 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0630*/               @P0 LDG.E R32, desc[UR16][R6.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0640*/                   ISETP.NE.U32.AND.EX P4, PT, R22, UR15, PT, P4 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0650*/                   IADD3 R25, PT, PT, R25, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0660*/               @P5 LDG.E R35, desc[UR16][R14.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0670*/                   ISETP.NE.U32.AND.EX P3, PT, R23, UR15, PT, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0680*/                   IADD3 R27, PT, PT, R27, UR10, RZ ;
        /*0690*/                   ISETP.GT.AND P0, PT, R25, RZ, !P4 ;
        /*06a0*/                   ISETP.GT.AND P5, PT, R27, RZ, !P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*06b0*/                   IMAD.MOV.U32 R21, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*06c0*/                   LOP3.LUT R23, R4, 0x200, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*06d0*/                   IMAD.MOV.U32 R33, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*06e0*/                   IADD3 R5, PT, PT, R23, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*06f0*/               @P0 LDG.E R21, desc[UR16][R10.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0700*/                   ISETP.GT.AND P0, PT, R5, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0710*/               @P5 LDG.E R33, desc[UR16][R8.64+-0x4] ;
        /*0720*/                   LEA R12, P5, R5.reuse, UR11, 0x2 ;
        /*0730*/                   P2R R38, PR, RZ, 0x8 ;
        /*0740*/                   LEA.HI.X.SX32 R13, R5, UR12, 0x2, P5 ;
        /*0750*/                   ISETP.GT.AND P3, PT, R28, -0x1, !P2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0760*/                   LOP3.LUT R22, R4, 0x280, RZ, 0xfc, !PT ;
        /*0770*/                   IADD3 R30, PT, PT, R22, UR10, RZ ;
        /*0780*/                   P2R R45, PR, RZ, 0x8 ;
        /*0790*/                   ISETP.EQ.U32.AND P2, PT, R18, R31, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*07a0*/                   SHF.R.S32.HI R5, RZ, 0x1f, R31 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*07b0*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
        /*07c0*/               @P0 LDG.E R31, desc[UR16][R12.64] ;
        /*07d0*/                   LEA R4, P0, R30.reuse, UR11, 0x2 ;
        /*07e0*/                   ISETP.EQ.U32.AND.EX P3, PT, R19, R5, P3, P2 ;
        /*07f0*/                   LEA.HI.X.SX32 R5, R30.reuse, UR12, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 25
        /*0800*/                   ISETP.GT.AND P0, PT, R30, -0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0810*/                   IMAD.MOV.U32 R30, RZ, RZ, -0x1 ;
        /*0820*/               @P0 LDG.E R30, desc[UR16][R4.64] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0830*/                   IADD3 R23, PT, PT, R23, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0840*/                   IMAD.MOV.U32 R43, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*0850*/                   IADD3 R22, PT, PT, R22, UR10, RZ ;
        /*0860*/                   IADD3 R26, PT, PT, R26, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0870*/                   IMAD.MOV.U32 R39, RZ, RZ, -0x1 ;
        /*0880*/                   IMAD.MOV.U32 R37, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0890*/                   ISETP.NE.U32.AND P2, PT, R31, UR14, PT ;
        /*08a0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R31 ;
        /*08b0*/                   ISETP.NE.U32.AND.EX P2, PT, R31, UR15, PT, P2 ;
        /*08c0*/                   ISETP.GT.AND P0, PT, R23, RZ, !P2 ;
        /*08d0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R30 ;
        /*08e0*/                   ISETP.NE.U32.AND P5, PT, R30, UR14, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*08f0*/               @P0 LDG.E R43, desc[UR16][R12.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0900*/                   ISETP.NE.U32.AND.EX P5, PT, R31, UR15, PT, P5 ;
        /*0910*/                   ISETP.GT.AND P0, PT, R22, RZ, !P5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0920*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
        /*0930*/                   P2R R34, PR, RZ, 0x20 ;
        /*0940*/               @P0 LDG.E R31, desc[UR16][R4.64+-0x4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0950*/                   ISETP.NE.U32.AND P0, PT, R32, UR14, PT ;
        /*0960*/                   SHF.R.S32.HI R32, RZ, 0x1f, R32 ;
        /*0970*/                   ISETP.NE.U32.AND.EX P0, PT, R32, UR15, PT, P0 ;
        /*0980*/                   ISETP.GT.AND P5, PT, R26, RZ, !P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0990*/               @P5 LDG.E R39, desc[UR16][R6.64+-0x4] ;
        /*09a0*/                   ISETP.GT.AND P5, PT, R24, -0x1, !P6 ;
        /*09b0*/                   ISETP.EQ.U32.AND P6, PT, R18, R29, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*09c0*/                   SHF.R.S32.HI R29, RZ, 0x1f, R29 ;
        /*09d0*/                   P2R R36, PR, RZ, 0x20 ;
        /*09e0*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R29, P5, P6 ;
        /*09f0*/                   ISETP.GT.AND P6, PT, R28, 0x1, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0a00*/               @P6 LDG.E R37, desc[UR16][R2.64+-0x8] ;
        /*0a10*/                   ISETP.GT.AND P6, PT, R0, -0x1, !P1 ;
        /*0a20*/                   ISETP.EQ.U32.AND P1, PT, R18, R35, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0a30*/                   SHF.R.S32.HI R35, RZ, 0x1f, R35 ;
        /*0a40*/                   P2R R32, PR, RZ, 0x40 ;
        /*0a50*/                   ISETP.EQ.U32.AND.EX P6, PT, R19, R35, P6, P1 ;
        /*0a60*/                   ISETP.GT.AND P1, PT, R24, 0x1, P5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0a70*/                   IMAD.MOV.U32 R35, RZ, RZ, -0x1 ;
        /*0a80*/                   P2R R49, PR, RZ, 0x8 ;
        /*0a90*/                   ISETP.NE.AND P3, PT, R38, RZ, PT ;
        /*0aa0*/                   ISETP.GT.AND P3, PT, R27, -0x1, !P3 ;
        /*0ab0*/               @P1 LDG.E R35, desc[UR16][R16.64+-0x8] ;
        /*0ac0*/                   ISETP.EQ.U32.AND P1, PT, R18, R33, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0ad0*/                   SHF.R.S32.HI R33, RZ, 0x1f, R33 ;
        /*0ae0*/                   P2R R38, PR, RZ, 0x20 ;
        /*0af0*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R33, P3, P1 ;
        /*0b00*/                   ISETP.GT.AND P1, PT, R0, 0x1, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0b10*/                   IMAD.MOV.U32 R33, RZ, RZ, -0x1 ;
        /*0b20*/                   P2R R41, PR, RZ, 0x8 ;
        /*0b30*/                   ISETP.GT.AND P3, PT, R25, -0x1, !P4 ;
        /*0b40*/                   P2R R40, PR, RZ, 0x8 ;
        /*0b50*/               @P1 LDG.E R33, desc[UR16][R14.64+-0x8] ;
        /*0b60*/                   ISETP.EQ.U32.AND P1, PT, R18, R21, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0b70*/                   SHF.R.S32.HI R21, RZ, 0x1f, R21 ;
        /*0b80*/                   ISETP.EQ.U32.AND.EX P3, PT, R19, R21, P3, P1 ;
        /*0b90*/                   ISETP.GT.AND P1, PT, R27, 0x1, P5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0ba0*/                   IMAD.MOV.U32 R29, RZ, RZ, -0x1 ;
        /*0bb0*/                   ISETP.GT.AND P2, PT, R23, -0x1, !P2 ;
        /*0bc0*/                   P2R R30, PR, RZ, 0x40 ;
        /*0bd0*/                   P2R R42, PR, RZ, 0x40 ;
        /*0be0*/               @P1 LDG.E R29, desc[UR16][R8.64+-0x8] ;
        /*0bf0*/                   IMAD.MOV.U32 R21, RZ, RZ, -0x1 ;
        /*0c00*/                   P2R R48, PR, RZ, 0x20 ;
        /*0c10*/                   ISETP.NE.AND P5, PT, R34, RZ, PT ;
        /*0c20*/                   P2R R34, PR, RZ, 0x4 ;
        /*0c30*/                   ISETP.EQ.U32.AND P1, PT, R18, R43, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0c40*/                   SHF.R.S32.HI R43, RZ, 0x1f, R43 ;
        /*0c50*/                   ISETP.EQ.U32.AND.EX P6, PT, R19, R43, P2, P1 ;
        /*0c60*/                   ISETP.GT.AND P1, PT, R25, 0x1, P3 ;
        /*0c70*/                   ISETP.GT.AND P2, PT, R22, -0x1, !P5 ;
        /*0c80*/                   P2R R44, PR, RZ, 0x4 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0c90*/               @P1 LDG.E R21, desc[UR16][R10.64+-0x8] ;
        /*0ca0*/                   ISETP.EQ.U32.AND P1, PT, R18, R31, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0cb0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R31 ;
        /*0cc0*/                   ISETP.EQ.U32.AND.EX P2, PT, R19, R31, P2, P1 ;
        /*0cd0*/                   ISETP.GT.AND P1, PT, R23, 0x1, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0ce0*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
        /*0cf0*/                   ISETP.GT.AND P5, PT, R26, -0x1, !P0 ;
        /*0d00*/               @P1 LDG.E R31, desc[UR16][R12.64+-0x8] ;
        /*0d10*/                   ISETP.EQ.U32.AND P0, PT, R18, R39, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0d20*/                   SHF.R.S32.HI R39, RZ, 0x1f, R39 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*0d30*/                   IMAD.U32 R18, RZ, RZ, UR6 ;
        /*0d40*/                   ISETP.EQ.U32.AND.EX P1, PT, R19, R39, P5, P0 ;
        /*0d50*/                   IMAD.U32 R19, RZ, RZ, UR7 ;
        /*0d60*/                   LDG.E.64 R18, desc[UR16][R18.64+0x20] ;
        /*0d70*/                   ISETP.GT.AND P0, PT, R22, 0x1, P2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0d80*/                   IMAD.MOV.U32 R39, RZ, RZ, -0x1 ;
        /*0d90*/               @P0 LDG.E R39, desc[UR16][R4.64+-0x8] ;
        /*0da0*/                   P2R R50, PR, RZ, 0x2 ;
        /*0db0*/                   ISETP.GT.AND P1, PT, R26, 0x1, P1 ;
        /*0dc0*/                   ISETP.NE.AND P4, PT, R49, RZ, PT ;
        /*0dd0*/                   P2R R47, PR, RZ, 0x8 ;
        /*0de0*/                   ISETP.NE.AND P3, PT, R38, RZ, PT ;
        /*0df0*/                   P2R R43, PR, RZ, 0x4 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0e00*/                   SHF.R.S32.HI R53, RZ, 0x1f, R35 ;
        /*0e10*/                   P2R R46, PR, RZ, 0x40 ;
        /*0e20*/                   ISETP.NE.AND P6, PT, R42, RZ, PT ;
        /*0e30*/                   P2R R42, PR, RZ, 0x20 ;
        /*0e40*/                   ISETP.EQ.U32.AND P0, PT, R18, R37, PT ;
        /*0e50*/                   SHF.R.S32.HI R37, RZ, 0x1f, R37 ;
        /*0e60*/                   ISETP.EQ.U32.AND.EX P0, PT, R19, R37, P4, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0e70*/                   IMAD.MOV.U32 R37, RZ, RZ, -0x1 ;
        /*0e80*/               @P1 LDG.E R37, desc[UR16][R6.64+-0x8] ;
        /*0e90*/                   ISETP.GT.AND P1, PT, R28, 0x2, P0 ;
        /*0ea0*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1 ;
        /*0eb0*/               @P1 LDG.E R28, desc[UR16][R2.64+-0xc] ;
        /*0ec0*/                   ISETP.EQ.U32.AND P1, PT, R18, R35, PT ;
        /*0ed0*/                   ISETP.EQ.U32.AND.EX P1, PT, R19, R53, P3, P1 ;
        /*0ee0*/                   ISETP.GT.AND P2, PT, R24, 0x2, P1 ;
        /*0ef0*/                   IMAD.MOV.U32 R35, RZ, RZ, -0x1 ;
        /*0f00*/                   P2R R51, PR, RZ, 0x1 ;
        /*0f10*/                   ISETP.NE.AND P0, PT, R46, RZ, PT ;
        /*0f20*/                   P2R R46, PR, RZ, 0x2 ;
        /*0f30*/                   ISETP.NE.AND P1, PT, R43, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0f40*/                   SHF.R.S32.HI R43, RZ, 0x1f, R33 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0f50*/               @P2 LDG.E R35, desc[UR16][R16.64+-0xc] ;
        /*0f60*/                   ISETP.EQ.U32.AND P2, PT, R18, R33, PT ;
        /*0f70*/                   ISETP.EQ.U32.AND.EX P2, PT, R19, R43, P6, P2 ;
        /*0f80*/                   ISETP.GT.AND P3, PT, R0, 0x2, P2 ;
        /*0f90*/                   IMAD.MOV.U32 R24, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*0fa0*/                   SHF.R.S32.HI R3, RZ, 0x1f, R31 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*0fb0*/               @P3 LDG.E R24, desc[UR16][R14.64+-0xc] ;
        /*0fc0*/                   ISETP.EQ.U32.AND P3, PT, R18, R31, PT ;
        /*0fd0*/                   ISETP.EQ.U32.AND.EX P3, PT, R19, R3, P0, P3 ;
        /*0fe0*/                   ISETP.GT.AND P4, PT, R23, 0x2, P3 ;
        /*0ff0*/                   IMAD.MOV.U32 R0, RZ, RZ, -0x1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1000*/                   SHF.R.S32.HI R17, RZ, 0x1f, R39 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*1010*/               @P4 LDG.E R0, desc[UR16][R12.64+-0xc] ;
        /*1020*/                   ISETP.EQ.U32.AND P4, PT, R18, R39, PT ;
        /*1030*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R17, P1, P4 ;
        /*1040*/                   ISETP.GT.AND P4, PT, R22, 0x2, P5 ;
        /*1050*/                   IMAD.MOV.U32 R17, RZ, RZ, -0x1 ;
        /*1060*/                   P2R R2, PR, RZ, 0x4 ;
        /*1070*/                   ISETP.NE.AND P2, PT, R47, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1080*/                   SHF.R.S32.HI R15, RZ, 0x1f, R21 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*1090*/               @P4 LDG.E R17, desc[UR16][R4.64+-0xc] ;
        /*10a0*/                   ISETP.EQ.U32.AND P4, PT, R18, R21, PT ;
        /*10b0*/                   ISETP.EQ.U32.AND.EX P4, PT, R19, R15, P2, P4 ;
        /*10c0*/                   P2R R23, PR, RZ, 0x20 ;
        /*10d0*/                   ISETP.GT.AND P5, PT, R25, 0x2, P4 ;
        /*10e0*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x1 ;
        /*10f0*/                   P2R R3, PR, RZ, 0x1 ;
        /*1100*/                   ISETP.NE.AND P0, PT, R48, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1110*/                   SHF.R.S32.HI R13, RZ, 0x1f, R29 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*1120*/               @P5 LDG.E R15, desc[UR16][R10.64+-0xc] ;
        /*1130*/                   ISETP.EQ.U32.AND P5, PT, R18, R29, PT ;
        /*1140*/                   ISETP.EQ.U32.AND.EX P5, PT, R19, R13, P0, P5 ;
        /*1150*/                   ISETP.GT.AND P6, PT, R27, 0x2, P5 ;
        /*1160*/                   IMAD.MOV.U32 R29, RZ, RZ, -0x1 ;
        /*1170*/                   P2R R14, PR, RZ, 0x8 ;
        /*1180*/                   P2R R16, PR, RZ, 0x2 ;
        /*1190*/                   ISETP.NE.AND P3, PT, R50, RZ, PT ;
        /*11a0*/                   ISETP.NE.AND P1, PT, R30, RZ, PT ;
        /*11b0*/               @P6 LDG.E R29, desc[UR16][R8.64+-0xc] ;
        /*11c0*/                   P2R R31, PR, RZ, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*11d0*/                   SEL R21, RZ, 0x1, !P3 ;
        /*11e0*/                   ISETP.NE.AND P1, PT, R38, RZ, PT ;
        /*11f0*/                   P2R R38, PR, RZ, 0x2 ;
        /*1200*/                   ISETP.NE.AND P1, PT, R49, RZ, PT ;
        /*1210*/                   P2R R33, PR, RZ, 0x2 ;
        /*1220*/                   ISETP.NE.AND P1, PT, R44, RZ, PT ;
        /*1230*/                   P2R R12, PR, RZ, 0x2 ;
        /*1240*/                   ISETP.NE.AND P1, PT, R34, RZ, PT ;
        /*1250*/                   P2R R34, PR, RZ, 0x2 ;
        /*1260*/                   ISETP.NE.AND P1, PT, R40, RZ, PT ;
        /*1270*/                   P2R R39, PR, RZ, 0x2 ;
        /*1280*/                   ISETP.NE.AND P1, PT, R41, RZ, PT ;
        /*1290*/                   P2R R40, PR, RZ, 0x2 ;
        /*12a0*/                   ISETP.NE.AND P1, PT, R42, RZ, PT ;
        /*12b0*/                   P2R R42, PR, RZ, 0x2 ;
        /*12c0*/                   ISETP.NE.AND P1, PT, R32, RZ, PT ;
        /*12d0*/                   P2R R41, PR, RZ, 0x2 ;
        /*12e0*/                   ISETP.NE.AND P1, PT, R36, RZ, PT ;
        /*12f0*/                   P2R R32, PR, RZ, 0x2 ;
        /*1300*/                   ISETP.NE.AND P1, PT, R45, RZ, PT ;
        /*1310*/                   P2R R30, PR, RZ, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1320*/                   SHF.R.S32.HI R5, RZ, 0x1f, R37 ;
        /*1330*/                   ISETP.EQ.U32.AND P6, PT, R18, R37, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1340*/                   SEL R18, RZ, 0x1, !P2 ;
        /*1350*/                   ISETP.EQ.U32.AND.EX P6, PT, R19, R5, P3, P6 ;
        /*1360*/                   ISETP.NE.AND P3, PT, R14, RZ, PT ;
        /*1370*/                   SEL R14, RZ, 0x1, !P0 ;
        /*1380*/                   ISETP.NE.AND P0, PT, R3, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 30
        /*1390*/                   IMAD.U32 R3, RZ, RZ, UR7 ;
        /*13a0*/                   ISETP.NE.AND P2, PT, R2, RZ, PT ;
        /*13b0*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*13c0*/                   LDG.E.64 R2, desc[UR16][R2.64+0x18] ;
        /*13d0*/                   ISETP.GT.AND P1, PT, R26, 0x2, P6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 29
        /*13e0*/                   IMAD.MOV.U32 R5, RZ, RZ, -0x1 ;
        /*13f0*/               @P1 LDG.E R5, desc[UR16][R6.64+-0xc] ;
        /*1400*/                   ISETP.NE.AND P1, PT, R30, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1410*/                   SEL R4, RZ, 0x1, !P1 ;
        /*1420*/                   ISETP.NE.AND P1, PT, R32, RZ, PT ;
        /*1430*/                   SEL R30, RZ, 0x1, !P1 ;
        /*1440*/                   ISETP.NE.AND P1, PT, R41, RZ, PT ;
        /*1450*/                   SEL R26, RZ, 0x1, !P1 ;
        /*1460*/                   ISETP.NE.AND P1, PT, R42, RZ, PT ;
        /*1470*/                   SEL R13, RZ, 0x1, !P1 ;
        /*1480*/                   ISETP.NE.AND P1, PT, R40, RZ, PT ;
        /*1490*/                   SEL R11, RZ, 0x1, !P1 ;
        /*14a0*/                   ISETP.NE.AND P1, PT, R39, RZ, PT ;
        /*14b0*/                   SEL R10, RZ, 0x1, !P1 ;
        /*14c0*/                   ISETP.NE.AND P1, PT, R34, RZ, PT ;
        /*14d0*/                   SEL R9, RZ, 0x1, !P1 ;
        /*14e0*/                   ISETP.NE.AND P1, PT, R12, RZ, PT ;
        /*14f0*/                   SEL R12, RZ, 0x1, !P1 ;
        /*1500*/                   ISETP.NE.AND P1, PT, R33, RZ, PT ;
        /*1510*/                   SEL R33, RZ, 0x1, !P1 ;
        /*1520*/                   ISETP.NE.AND P1, PT, R38, RZ, PT ;
        /*1530*/                   SEL R8, RZ, 0x1, !P1 ;
        /*1540*/                   ISETP.NE.AND P1, PT, R31, RZ, PT ;
        /*1550*/                   SEL R27, RZ, 0x1, !P1 ;
        /*1560*/                   ISETP.NE.AND P1, PT, R16, RZ, PT ;
        /*1570*/                   SEL R16, RZ, 0x1, !P0 ;
        /*1580*/                   SEL R19, RZ, 0x1, !P1 ;
        /*1590*/                   ISETP.NE.AND P0, PT, R51, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*15a0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R28 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*15b0*/                   SEL R32, RZ, 0x1, !P0 ;
        /*15c0*/                   SEL R25, RZ, 0x1, !P3 ;
        /*15d0*/                   PRMT R11, R11, 0x5410, RZ ;
        /*15e0*/                   PRMT R14, R14, 0x5410, RZ ;
        /*15f0*/                   PRMT R18, R18, 0x5410, RZ ;
        /*1600*/                   IMAD.IADD R14, R14, 0x1, R11 ;
        /*1610*/                   PRMT R11, R10, 0x5410, RZ ;
        /*1620*/                   PRMT R9, R9, 0x5410, RZ ;
        /*1630*/                   PRMT R16, R16, 0x5410, RZ ;
        /*1640*/                   PRMT R12, R12, 0x5410, RZ ;
        /*1650*/                   PRMT R19, R19, 0x5410, RZ ;
        /*1660*/                   IMAD.IADD R18, R18, 0x1, R11 ;
        /*1670*/                   IMAD.IADD R10, R16, 0x1, R9 ;
        /*1680*/                   IMAD.IADD R11, R19, 0x1, R12 ;
        /*1690*/                   PRMT R26, R26, 0x5410, RZ ;
        /*16a0*/                   PRMT R27, R27, 0x5410, RZ ;
        /*16b0*/                   PRMT R11, R11, 0x5410, RZ ;
        /*16c0*/                   IMAD.IADD R27, R27, 0x1, R26 ;
        /*16d0*/                   SEL R22, RZ, 0x1, !P5 ;
        /*16e0*/                   PRMT R27, R27, 0x5410, RZ ;
        /*16f0*/                   PRMT R4, R4, 0x5410, RZ ;
        /*1700*/                   PRMT R33, R33, 0x5410, RZ ;
        /*1710*/                   PRMT R8, R8, 0x5410, RZ ;
        /*1720*/                   PRMT R32, R32, 0x5410, RZ ;
        /*1730*/                   PRMT R10, R10, 0x5410, RZ ;
        /*1740*/                   PRMT R25, R25, 0x5410, RZ ;
        /*1750*/                   IMAD.IADD R10, R10, 0x1, R25 ;
        /*1760*/                   PRMT R10, R10, 0x5410, RZ ;
	//## File "triton/language/standard.py", line 191
        /*1770*/                   S2UR UR5, SR_CgaCtaId ;
        /*1780*/                   ISETP.EQ.U32.AND P1, PT, R2, R28, PT ;
        /*1790*/                   ISETP.EQ.U32.AND.EX P1, PT, R3, R7, P0, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*17a0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R35 ;
        /*17b0*/                   P2R R6, PR, RZ, 0x2 ;
        /*17c0*/                   ISETP.NE.AND P1, PT, R46, RZ, PT ;
        /*17d0*/                   ISETP.EQ.U32.AND P0, PT, R2, R35, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*17e0*/                   SEL R31, RZ, 0x1, !P1 ;
        /*17f0*/                   ISETP.EQ.U32.AND.EX P0, PT, R3.reuse, R7, P1, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1800*/                   SHF.R.S32.HI R7, RZ, 0x1f, R24 ;
        /*1810*/                   ISETP.EQ.U32.AND P1, PT, R2, R24, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1820*/                   SEL R28, RZ, 0x1, !P2 ;
        /*1830*/                   ISETP.EQ.U32.AND.EX P1, PT, R3, R7, P2, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1840*/                   SHF.R.S32.HI R7, RZ, 0x1f, R0 ;
        /*1850*/                   ISETP.EQ.U32.AND P2, PT, R2, R0, PT ;
        /*1860*/                   ISETP.EQ.U32.AND.EX P2, PT, R3, R7, P3, P2 ;
        /*1870*/                   SHF.R.S32.HI R7, RZ, 0x1f, R15 ;
        /*1880*/                   ISETP.EQ.U32.AND P3, PT, R2, R15, PT ;
        /*1890*/                   ISETP.EQ.U32.AND.EX P3, PT, R3, R7, P4, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*18a0*/                   S2R R0, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*18b0*/                   SEL R15, RZ, 0x1, !P3 ;
        /*18c0*/                   ISETP.NE.AND P3, PT, R23, RZ, PT ;
        /*18d0*/                   SEL R9, RZ, 0x1, !P3 ;
        /*18e0*/                   SEL R24, RZ, 0x1, !P4 ;
        /*18f0*/                   PRMT R12, R9, 0x5410, RZ ;
        /*1900*/                   PRMT R24, R24, 0x5410, RZ ;
        /*1910*/                   IMAD.IADD R9, R11, 0x1, R12 ;
        /*1920*/                   PRMT R11, R18, 0x5410, RZ ;
        /*1930*/                   PRMT R28, R28, 0x5410, RZ ;
        /*1940*/                   IMAD.IADD R24, R11, 0x1, R24 ;
        /*1950*/                   SEL R11, RZ, 0x1, !P1 ;
        /*1960*/                   IMAD.IADD R27, R27, 0x1, R28 ;
        /*1970*/                   PRMT R28, R13, 0x5410, RZ ;
        /*1980*/                   ISETP.EQ.U32.AND P1, PT, R2, R5, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1990*/                   SHF.R.S32.HI R19, RZ, 0x1f, R5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*19a0*/                   PRMT R13, R21, 0x5410, RZ ;
        /*19b0*/                   PRMT R12, R14, 0x5410, RZ ;
        /*19c0*/                   PRMT R5, R22, 0x5410, RZ ;
        /*19d0*/                   IMAD.IADD R13, R13, 0x1, R28 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*19e0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R29 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*19f0*/                   IMAD.IADD R16, R12, 0x1, R5 ;
        /*1a00*/                   SEL R5, RZ, 0x1, !P6 ;
        /*1a10*/                   IMAD.IADD R23, R33, 0x1, R4 ;
        /*1a20*/                   ISETP.EQ.U32.AND P4, PT, R2, R29, PT ;
        /*1a30*/                   ISETP.EQ.U32.AND.EX P6, PT, R3, R19, P6, P1 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1a40*/                   LOP3.LUT R4, R0, 0x7f, RZ, 0xc0, !PT ;
        /*1a50*/                   ISETP.EQ.U32.AND P1, PT, R2, R17, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1a60*/                   PRMT R13, R13, 0x5410, RZ ;
        /*1a70*/                   PRMT R2, R5, 0x5410, RZ ;
        /*1a80*/                   ISETP.EQ.U32.AND.EX P4, PT, R3, R7, P5, P4 ;
        /*1a90*/                   ISETP.NE.AND P5, PT, R6, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1aa0*/                   LOP3.LUT R6, R4.reuse, 0x280, RZ, 0xfc, !PT ;
        /*1ab0*/                   LOP3.LUT R7, R4, 0x200, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1ac0*/                   IMAD.IADD R18, R13, 0x1, R2 ;
        /*1ad0*/                   PRMT R27, R27, 0x5410, RZ ;
        /*1ae0*/                   PRMT R2, R11, 0x5410, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        // Encode length * 1024 + offset so a longer match wins and recency breaks ties.
        /*1af0*/                   PRMT R6, R7, 0x5410, R6 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1b00*/                   PRMT R7, R30, 0x5410, RZ ;
        /*1b10*/                   IMAD.IADD R14, R27, 0x1, R2 ;
        /*1b20*/                   PRMT R23, R23, 0x5410, RZ ;
        /*1b30*/                   PRMT R2, R24, 0x5410, RZ ;
        /*1b40*/                   IMAD.IADD R29, R8, 0x1, R7 ;
        /*1b50*/                   PRMT R15, R15, 0x5410, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 31
        /*1b60*/                   SHF.R.S32.HI R17, RZ, 0x1f, R17 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 32
        /*1b70*/                   IMAD.IADD R23, R23, 0x1, R32 ;
        /*1b80*/                   PRMT R26, R29, 0x5410, RZ ;
        /*1b90*/                   IMAD.IADD R12, R2, 0x1, R15 ;
        /*1ba0*/                   PRMT R31, R31, 0x5410, RZ ;
        /*1bb0*/                   ISETP.EQ.U32.AND.EX P1, PT, R3, R17, P3, P1 ;
        /*1bc0*/                   SEL R2, RZ, 0x1, !P5 ;
        /*1bd0*/                   SEL R3, RZ, 0x1, !P4 ;
        /*1be0*/                   IMAD.IADD R26, R26, 0x1, R31 ;
        /*1bf0*/                   PRMT R5, R16, 0x5410, RZ ;
        /*1c00*/                   PRMT R23, R23, 0x5410, RZ ;
        /*1c10*/                   PRMT R2, R2, 0x5410, RZ ;
        /*1c20*/                   PRMT R16, R3, 0x5410, RZ ;
        /*1c30*/                   SEL R3, RZ, 0x1, !P0 ;
        /*1c40*/                   IMAD.IADD R23, R23, 0x1, R2 ;
        /*1c50*/                   PRMT R26, R26, 0x5410, RZ ;
        /*1c60*/                   SEL R2, RZ, 0x1, !P2 ;
        /*1c70*/                   PRMT R3, R3, 0x5410, RZ ;
        /*1c80*/                   IMAD.IADD R16, R5, 0x1, R16 ;
        /*1c90*/                   PRMT R5, R2, 0x5410, RZ ;
        /*1ca0*/                   SEL R2, RZ, 0x1, !P1 ;
        /*1cb0*/                   IMAD.IADD R26, R26, 0x1, R3 ;
        /*1cc0*/                   SEL R3, RZ, 0x1, !P6 ;
        /*1cd0*/                   IMAD.IADD R13, R10, 0x1, R5 ;
        /*1ce0*/                   PRMT R9, R9, 0x5410, RZ ;
        /*1cf0*/                   PRMT R2, R2, 0x5410, RZ ;
        /*1d00*/                   PRMT R5, R18, 0x5410, RZ ;
        /*1d10*/                   PRMT R10, R3, 0x5410, RZ ;
        /*1d20*/                   IMAD.IADD R2, R9, 0x1, R2 ;
        /*1d30*/                   IMAD.IADD R11, R5, 0x1, R10 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1d40*/                   IMAD.SHL.U32 R5, R26, 0x400, RZ ;
        /*1d50*/                   IMAD.SHL.U32 R10, R23, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1d60*/                   IADD3 R8, PT, PT, R0, 0x380, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1d70*/                   IMAD.SHL.U32 R3, R13, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1d80*/                   LOP3.LUT R7, R4, 0x300, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1d90*/                   IMAD.SHL.U32 R2, R2, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1da0*/                   LOP3.LUT R15, R4, 0x80, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1db0*/                   IMAD.SHL.U32 R9, R16, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1dc0*/                   LOP3.LUT R30, R4, 0x180, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1dd0*/                   IMAD.SHL.U32 R12, R12, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1de0*/                   LOP3.LUT R33, R4, 0x100, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 35
        /*1df0*/                   IMAD.SHL.U32 R14, R14, 0x400, RZ ;
        /*1e00*/                   IMAD.SHL.U32 R11, R11, 0x400, RZ ;
        /*1e10*/                   PRMT R5, R10, 0x5410, R5 ;
        /*1e20*/                   PRMT R7, R7, 0x5410, R8 ;
        /*1e30*/                   PRMT R10, R4, 0x5410, R15 ;
        /*1e40*/                   PRMT R3, R3, 0x5410, R2 ;
        /*1e50*/                   PRMT R8, R33, 0x5410, R30 ;
        /*1e60*/                   PRMT R12, R12, 0x5410, R9 ;
        /*1e70*/                   PRMT R11, R14, 0x5410, R11 ;
        /*1e80*/                   LOP3.LUT R3, R3, R6, RZ, 0xfc, !PT ;
        /*1e90*/                   LOP3.LUT R5, R5, R10, RZ, 0xfc, !PT ;
        /*1ea0*/                   LOP3.LUT R7, R12, R7, RZ, 0xfc, !PT ;
        /*1eb0*/                   LOP3.LUT R8, R11, R8, RZ, 0xfc, !PT ;
	//## File "triton/language/standard.py", line 170
        /*1ec0*/                   PRMT R9, R3, 0x7732, RZ ;
        /*1ed0*/                   PRMT R10, R5, 0x7732, RZ ;
        /*1ee0*/                   PRMT R11, R7, 0x7732, RZ ;
        /*1ef0*/                   PRMT R12, R8.reuse, 0x7732, RZ ;
        /*1f00*/                   LOP3.LUT R2, R3, 0xffff, RZ, 0xc0, !PT ;
        /*1f10*/                   LOP3.LUT R3, R5, 0xffff, RZ, 0xc0, !PT ;
        /*1f20*/                   LOP3.LUT R5, R7, 0xffff, RZ, 0xc0, !PT ;
        /*1f30*/                   IMAD.MOV.U32 R7, RZ, RZ, R9 ;
        /*1f40*/                   LOP3.LUT R6, R8, 0xffff, RZ, 0xc0, !PT ;
        /*1f50*/                   IMAD.MOV.U32 R8, RZ, RZ, R10 ;
        /*1f60*/                   IMAD.MOV.U32 R9, RZ, RZ, R11 ;
        /*1f70*/                   IMAD.MOV.U32 R10, RZ, RZ, R12 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*1f80*/                   IMNMX.U32 R2, R2, R3, !PT ;
        /*1f90*/                   IMNMX.U32 R5, R5, R6, !PT ;
        /*1fa0*/                   IMNMX.U32 R8, R7, R8, !PT ;
        /*1fb0*/                   IMNMX.U32 R9, R9, R10, !PT ;
        /*1fc0*/                   IMNMX.U32 R5, R5, R2, !PT ;
        /*1fd0*/                   IMNMX.U32 R8, R9, R8, !PT ;
        /*1fe0*/                   IMNMX.U32 R5, R8, R5, !PT ;
        /*1ff0*/                   LOP3.LUT R2, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 191
        /*2000*/                   UMOV UR4, 0x400 ;
        // Reduce candidate ranks within each warp before selecting a block-wide maximum.
        /*2010*/                   REDUX.MAX.S32 UR8, R5 ;
        /*2020*/                   ISETP.GE.U32.AND P1, PT, R4, 0x4, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*2030*/                   LDC.64 R8, c[0x0][0x3a0] ;
	//## File "triton/language/standard.py", line 191
        /*2040*/                   ISETP.NE.U32.AND P0, PT, R2, RZ, PT ;
        /*2050*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*2060*/                   SHF.R.U32.HI R2, RZ, 0x3, R0 ;
        /*2070*/                   LOP3.LUT R2, R2, 0xc, RZ, 0xc0, !PT ;
        /*2080*/                   IMAD.U32 R7, RZ, RZ, UR8 ;
        /*2090*/              @!P0 STS [R2+UR4], R7 ;
        /*20a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*20b0*/                   LEA R3, R4, UR4, 0x2 ;
        /*20c0*/              @!P1 LDS R20, [R3] ;
        /*20d0*/                   SHFL.BFLY PT, R5, R20, 0x2, 0x1f ;
        /*20e0*/                   LOP3.LUT P0, RZ, R0, 0x3, RZ, 0xc0, !PT ;
        /*20f0*/                   IMNMX R5, R20, R5, !PT ;
        /*2100*/                   SHFL.BFLY PT, R6, R5, 0x1, 0x1f ;
        /*2110*/                   ISETP.LT.U32.AND P0, PT, R4, 0x4, !P0 ;
        /*2120*/                   IMNMX R6, R5, R6, !PT ;
        /*2130*/               @P0 STS [R3], R6 ;
        /*2140*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2150*/                   LDS R2, [UR4] ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 24
        /*2160*/                   SHF.R.U32.HI R11, RZ, 0x5, R0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*2170*/                   LOP3.LUT P1, RZ, R11, 0x1f, R0, 0xf8, !PT ;
        /*2180*/                   BSSY.RECONVERGENT B0, `(.L_x_0) ;
        /*2190*/                   SHF.R.S32.HI R7, RZ, 0x1f, R2 ;
        /*21a0*/                   LEA.HI R7, R7, R2, RZ, 0xa ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 40
        /*21b0*/                   LOP3.LUT R5, R7, 0xfffffc00, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*21c0*/                   SHF.R.S32.HI R7, RZ, 0xa, R7 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 40
        /*21d0*/                   IADD3 R5, PT, PT, R2.reuse, UR10, -R5 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 39
        // A rank above 1023 implies at least one matching token.
        /*21e0*/                   ISETP.GT.AND P0, PT, R2, 0x3ff, PT ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 42
        /*21f0*/                   LEA R2, P3, R5, UR11, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*2200*/                   LEA R6, P2, R7, R8, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 42
        /*2210*/                   LEA.HI.X.SX32 R3, R5, UR12, 0x2, P3 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 38
        /*2220*/                   LEA.HI.X.SX32 R7, R7, R9, 0x3, P2 ;
        /*2230*/               @P1 BRA `(.L_x_1) ;
        /*2240*/                   S2R R0, SR_LANEID ;
        /*2250*/                   VOTEU.ANY UR4, UPT, PT ;
        /*2260*/                   UPOPC UR8, UR4 ;
        /*2270*/                   UFLO.U32 UR5, UR4 ;
        /*2280*/                   UIMAD.WIDE.U32 UR8, UR8, 0x1, URZ ;
        /*2290*/                   UMOV UR4, URZ ;
        /*22a0*/                   UIADD3 UR4, UPT, UPT, UR9, UR4, URZ ;
        /*22b0*/                   IMAD.U32 R5, RZ, RZ, UR9 ;
        /*22c0*/                   IMAD.U32 R4, RZ, RZ, UR8 ;
        /*22d0*/                   IMAD.U32 R5, RZ, RZ, UR4 ;
        /*22e0*/                   ISETP.EQ.U32.AND P2, PT, R0, UR5, PT ;
        /*22f0*/               @P2 MEMBAR.ALL.GPU ;
        /*2300*/               @P2 ERRBAR;
        /*2310*/               @P2 CGAERRBAR ;
        // Record one row in the match-length histogram. This path exists only in the metrics build.
        /*2320*/               @P2 ATOMG.E.ADD.64.STRONG.GPU PT, RZ, desc[UR16][R6.64], R4 ;
        /*2330*/               @P2 CCTL.IVALL ;
.L_x_1:
        /*2340*/                   BSYNC.RECONVERGENT B0 ;
.L_x_0:
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 42
        /*2350*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
        /*2360*/              @!P0 BRA `(.L_x_2) ;
        // On a hit, read the observed continuation after the winning endpoint.
        /*2370*/                   LDG.E R4, desc[UR16][R2.64+0x4] ;
.L_x_2:
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 43
        /*2380*/                   SHF.R.S32.HI R0, RZ, 0x1f, R4 ;
        /*2390*/                   IMAD.U32 R6, RZ, RZ, UR6 ;
        /*23a0*/                   SEL R4, R4, UR14, P0 ;
        /*23b0*/                   IMAD.U32 R7, RZ, RZ, UR7 ;
        /*23c0*/                   SEL R5, R0, UR15, P0 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 42
        /*23d0*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 43
        // Store the next draft ID, choosing the final learned token on a miss.
        /*23e0*/              @!P1 STG.E.64 desc[UR16][R6.64+0x38], R4 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 42
        /*23f0*/              @!P0 BRA `(.L_x_3) ;
        /*2400*/                   LDG.E R0, desc[UR16][R2.64+0x8] ;
.L_x_3:
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 43
        /*2410*/                   SHF.R.S32.HI R3, RZ, 0x1f, R0 ;
        /*2420*/                   SEL R2, R0, UR14, P0 ;
        /*2430*/                   SEL R3, R3, UR15, P0 ;
        /*2440*/               @P1 EXIT ;
        /*2450*/                   IMAD.U32 R4, RZ, RZ, UR6 ;
        /*2460*/                   IMAD.U32 R5, RZ, RZ, UR7 ;
        /*2470*/                   STG.E.64 desc[UR16][R4.64+0x40], R2 ;
	//## File "py/light/experiments/runtime/kernels/draft_extension.py", line 41
        /*2480*/                   EXIT ;
.L_x_4:
        /*2490*/                   BRA `(.L_x_4);
        /*24a0*/                   NOP;
        /*24b0*/                   NOP;
        /*24c0*/                   NOP;
        /*24d0*/                   NOP;
        /*24e0*/                   NOP;
        /*24f0*/                   NOP;
        /*2500*/                   NOP;
        /*2510*/                   NOP;
        /*2520*/                   NOP;
        /*2530*/                   NOP;
        /*2540*/                   NOP;
        /*2550*/                   NOP;
        /*2560*/                   NOP;
        /*2570*/                   NOP;
.L_x_5:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
