// Light kernel SASS disassembly on NVIDIA Thor, workspace revision 3eea8cb.
// Triton 3.7.1, nvdisasm -c -g. Instruction offsets are local to each kernel.
//
// _score
// 12,288 shortlist rows; 16 rows per tile; rank 256; BF16 operands; FP32 penalty 0.7
// Recompiled from the workspace source on Thor; 4 warp(s) per CTA
// SHA-256: 228e09a7909aa7543f6468721c534dc90b1d9e86d13710831130ff8fb20a13ef
//
// Each thread block scores 16 shortlist rows against the same 256-element latent vector.
// For each row, sum Fold[row, :] * Latent[:], add Base[row] and Bias[row], then subtract penalty * Counts[row].
// Winners receives the lowest row index attaining the tile maximum. Scores receives its FP32 score.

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
	//## File "light/kernels/shortlist.py", line 9
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "light/kernels/shortlist.py", line 11
        /*0010*/                   S2R R26, SR_TID.X ;
	//## File "light/kernels/shortlist.py", line 14
        /*0020*/                   LDCU.64 UR4, c[0x0][0x388] ;
	//## File "light/kernels/shortlist.py", line 11
        /*0030*/                   S2R R27, SR_CTAID.X ;
        /*0040*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "light/kernels/shortlist.py", line 13
        /*0050*/                   LDCU UR8, c[0x0][0x3b8] ;
	//## File "light/kernels/shortlist.py", line 12
        /*0060*/                   SHF.L.U32 R2, R26, 0x1, RZ ;
        /*0070*/                   LOP3.LUT R3, R2, 0xfe, RZ, 0xc0, !PT ;
	//## File "light/kernels/shortlist.py", line 14
        /*0080*/                   LEA R2, P0, R3, UR4, 0x1 ;
        /*0090*/                   LEA.HI.X R3, R3, UR5, RZ, 0x1, P0 ;
	//## File "light/kernels/shortlist.py", line 13
        /*00a0*/                   LDCU.64 UR4, c[0x0][0x380] ;
	//## File "light/kernels/shortlist.py", line 14
        /*00b0*/                   LDG.E R33, desc[UR6][R2.64] ;
	//## File "light/kernels/shortlist.py", line 11
        /*00c0*/                   SHF.R.U32.HI R28, RZ, 0x5, R26 ;
	//## File "light/kernels/shortlist.py", line 13
        /*00d0*/                   CS2R R8, SRZ ;
	//## File "light/kernels/shortlist.py", line 11
        /*00e0*/                   SHF.L.U32 R25, R27, 0x4, RZ ;
	//## File "light/kernels/shortlist.py", line 13
        /*00f0*/                   CS2R R10, SRZ ;
	//## File "light/kernels/shortlist.py", line 11
        /*0100*/                   SGXT.U32 R28, R28, 0x2 ;
        /*0110*/                   LOP3.LUT R34, R26, 0x1f, RZ, 0xc0, !PT ;
        /*0120*/                   LOP3.LUT R25, R28, R25, RZ, 0xfc, !PT ;
	//## File "light/kernels/shortlist.py", line 13
        /*0130*/                   IMAD.SHL.U32 R15, R34, 0x8, RZ ;
        /*0140*/                   SHF.L.U32 R4, R25.reuse, 0x9, RZ ;
        /*0150*/                   SHF.L.U32 R2, R25.reuse, 0x8, RZ ;
        /*0160*/                   IADD3 R4, P1, PT, R4, UR4, RZ ;
        /*0170*/                   ISETP.GE.AND P0, PT, R25.reuse, UR8, PT ;
        /*0180*/                   CS2R R16, SRZ ;
        /*0190*/                   LEA.HI.X.SX32 R5, R2, UR5, 0x1, P1 ;
        /*01a0*/                   CS2R R18, SRZ ;
	//## File "light/kernels/shortlist.py", line 11
        /*01b0*/                   LOP3.LUT R29, R25.reuse, 0x4, RZ, 0xfc, !PT ;
	//## File "light/kernels/shortlist.py", line 18
        /*01c0*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "light/kernels/shortlist.py", line 11
        /*01d0*/                   LOP3.LUT R32, R25, 0x8, RZ, 0xfc, !PT ;
	//## File "light/kernels/shortlist.py", line 13
        /*01e0*/                   IMAD.WIDE.U32 R12, R15, 0x2, R4 ;
	//## File "light/kernels/shortlist.py", line 11
        /*01f0*/                   LOP3.LUT R30, R25, 0xc, RZ, 0xfc, !PT ;
	//## File "light/kernels/shortlist.py", line 13
        /*0200*/                   LEA R22, P2, R29.reuse, UR4, 0x9 ;
        /*0210*/                   IMAD.SHL.U32 R3, R29, 0x100, RZ ;
        /*0220*/                   SHF.L.U32 R6, R32.reuse, 0x8, RZ ;
        // Load eight BF16 weights per 128-bit transaction. The predicate guards the shortlist row bound.
        /*0230*/              @!P0 LDG.E.128 R8, desc[UR6][R12.64] ;
        /*0240*/                   LEA R2, P1, R32, UR4, 0x9 ;
        /*0250*/                   SHF.L.U32 R7, R30.reuse, 0x8, RZ ;
        /*0260*/                   LEA R20, P3, R30, UR4, 0x9 ;
        /*0270*/                   LEA.HI.X.SX32 R23, R3, UR5, 0x1, P2 ;
        /*0280*/                   CS2R R4, SRZ ;
        /*0290*/                   LEA.HI.X.SX32 R3, R6, UR5, 0x1, P1 ;
        /*02a0*/                   LEA.HI.X.SX32 R21, R7, UR5, 0x1, P3 ;
        /*02b0*/                   CS2R R6, SRZ ;
        /*02c0*/                   IMAD.WIDE.U32 R22, R15, 0x2, R22 ;
        /*02d0*/                   CS2R R12, SRZ ;
        /*02e0*/                   IMAD.WIDE.U32 R2, R15.reuse, 0x2, R2 ;
        /*02f0*/              @!P0 LDG.E.128 R4, desc[UR6][R22.64] ;
        /*0300*/                   IMAD.WIDE.U32 R20, R15, 0x2, R20 ;
        /*0310*/                   CS2R R14, SRZ ;
        /*0320*/              @!P0 LDG.E.128 R16, desc[UR6][R2.64] ;
        /*0330*/              @!P0 LDG.E.128 R12, desc[UR6][R20.64] ;
	//## File "light/kernels/shortlist.py", line 15
        /*0340*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "light/kernels/shortlist.py", line 11
        /*0350*/                   SHF.R.U32.HI R31, RZ, 0x5, R26 ;
	//## File "light/kernels/shortlist.py", line 15
        /*0360*/                   IMAD.SHL.U32 R23, R26, 0x10, RZ ;
        /*0370*/                   UMOV UR4, 0x400 ;
        /*0380*/                   SHF.L.U32 R22, R31, 0x7, RZ ;
        /*0390*/                   LOP3.LUT R22, R22, 0x1f0, R23, 0xc8, !PT ;
        /*03a0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "light/kernels/shortlist.py", line 18
        /*03b0*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "light/kernels/shortlist.py", line 15
        /*03c0*/                   IADD3 R36, PT, PT, R22, UR4, RZ ;
        /*03d0*/                   LEA R22, R34, UR4, 0x4 ;
        // Stage the latent values in shared memory so threads can read the layout used for the dot products.
        /*03e0*/                   STSM.16.M88 [R36], R33 ;
        /*03f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0400*/                   LDS.128 R20, [R22] ;
	//## File "light/kernels/shortlist.py", line 13
        /*0410*/                   PRMT R2, R8, 0x7632, R2 ;
	//## File "light/kernels/shortlist.py", line 15
        /*0420*/                   SHF.L.U32 R3, R2, 0x10, RZ ;
        /*0430*/                   PRMT R34, R20, 0x7632, R34 ;
        /*0440*/                   IMAD.U32 R2, R34, 0x10000, RZ ;
        /*0450*/                   FMUL R3, R3, R2 ;
	//## File "triton/language/standard.py", line 263
        // Accumulate products of BF16 weights and latent elements into FP32 partial sums.
        /*0460*/                   FHFMA.BF16 R8, R20, R8, R3.reuse ;
	//## File "light/kernels/shortlist.py", line 13
        /*0470*/                   PRMT R3, R4, 0x7632, R3 ;
	//## File "light/kernels/shortlist.py", line 15
        /*0480*/                   SHF.L.U32 R35, R3, 0x10, RZ ;
	//## File "light/kernels/shortlist.py", line 13
        /*0490*/                   PRMT R3, R16, 0x7632, R3 ;
        /*04a0*/                   PRMT R33, R12, 0x7632, R33 ;
	//## File "light/kernels/shortlist.py", line 15
        /*04b0*/                   FMUL R35, R35, R2 ;
        /*04c0*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
        /*04d0*/                   IMAD.U32 R33, R33, 0x10000, RZ ;
	//## File "triton/language/standard.py", line 263
        /*04e0*/                   FHFMA.BF16 R4, R20.reuse, R4, R35 ;
	//## File "light/kernels/shortlist.py", line 15
        /*04f0*/                   FMUL R3, R3, R2.reuse ;
        /*0500*/                   FMUL R33, R33, R2 ;
	//## File "triton/language/standard.py", line 263
        /*0510*/                   FHFMA.BF16 R4, R21.reuse, R5.reuse, R4 ;
        /*0520*/                   FHFMA.BF16 R16, R20.reuse, R16, R3 ;
	//## File "light/kernels/shortlist.py", line 16
        /*0530*/                   LDC.64 R2, c[0x0][0x390] ;
	//## File "triton/language/standard.py", line 263
        /*0540*/                   FHFMA.BF16 R12, R20, R12, R33 ;
        /*0550*/                   FHFMA.BF16 R33, R21.H1, R5.H1, R4 ;
	//## File "light/kernels/shortlist.py", line 16
        /*0560*/                   LDC.64 R4, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 263
        /*0570*/                   FHFMA.BF16 R8, R21.reuse, R9, R8 ;
        /*0580*/                   FHFMA.BF16 R16, R21, R17, R16 ;
        /*0590*/                   FHFMA.BF16 R9, R21.reuse.H1, R9.H1, R8 ;
        /*05a0*/                   FHFMA.BF16 R17, R21.reuse.H1, R17.H1, R16 ;
        /*05b0*/                   FHFMA.BF16 R12, R21.reuse, R13.reuse, R12 ;
        /*05c0*/                   FHFMA.BF16 R9, R22.reuse, R10, R9 ;
        /*05d0*/                   FHFMA.BF16 R17, R22.reuse, R18, R17 ;
        /*05e0*/                   FHFMA.BF16 R13, R21.H1, R13.H1, R12.reuse ;
        /*05f0*/                   FHFMA.BF16 R33, R22.reuse, R6, R33 ;
        /*0600*/                   FHFMA.BF16 R10, R22.H1, R10.H1, R9 ;
	//## File "light/kernels/shortlist.py", line 16
        /*0610*/                   PRMT R12, RZ, 0x7610, R12 ;
        /*0620*/                   PRMT R16, RZ, 0x7610, R16 ;
        /*0630*/                   IMAD.WIDE R8, R25, 0x2, R2 ;
	//## File "triton/language/standard.py", line 263
        /*0640*/                   FHFMA.BF16 R18, R22.reuse.H1, R18.H1, R17 ;
        /*0650*/                   FHFMA.BF16 R3, R22.reuse, R14, R13 ;
        /*0660*/                   FHFMA.BF16 R6, R22.H1, R6.H1, R33 ;
	//## File "light/kernels/shortlist.py", line 16
        /*0670*/                   PRMT R13, RZ, 0x7610, R13 ;
        /*0680*/              @!P0 LDG.E.U16 R12, desc[UR6][R8.64] ;
	//## File "light/kernels/shortlist.py", line 17
        /*0690*/                   PRMT R17, RZ, 0x7610, R17 ;
        /*06a0*/                   IMAD.WIDE R4, R25, 0x2, R4 ;
	//## File "light/kernels/shortlist.py", line 16
        /*06b0*/                   PRMT R14, RZ, 0x7610, R14 ;
        /*06c0*/              @!P0 LDG.E.U16 R16, desc[UR6][R8.64+0x8] ;
	//## File "light/kernels/shortlist.py", line 17
        /*06d0*/                   PRMT R33, RZ, 0x7610, R33 ;
        /*06e0*/                   PRMT R20, RZ, 0x7610, R20 ;
        /*06f0*/                   PRMT R21, RZ, 0x7610, R21 ;
	//## File "triton/language/standard.py", line 263
        /*0700*/                   FHFMA.BF16 R22, R22.H1, R14.H1, R3 ;
	//## File "light/kernels/shortlist.py", line 16
        /*0710*/              @!P0 LDG.E.U16 R13, desc[UR6][R8.64+0x18] ;
	//## File "light/kernels/shortlist.py", line 18
        /*0720*/                   LEA R2, P1, R25, UR8, 0x2 ;
	//## File "light/kernels/shortlist.py", line 17
        /*0730*/              @!P0 LDG.E.U16 R17, desc[UR6][R4.64] ;
	//## File "light/kernels/shortlist.py", line 18
        /*0740*/                   CS2R R34, SRZ ;
	//## File "light/kernels/shortlist.py", line 16
        /*0750*/              @!P0 LDG.E.U16 R14, desc[UR6][R8.64+0x10] ;
	//## File "light/kernels/shortlist.py", line 18
        /*0760*/                   LEA.HI.X.SX32 R3, R25, UR9, 0x2, P1 ;
	//## File "light/kernels/shortlist.py", line 17
        /*0770*/              @!P0 LDG.E.U16 R33, desc[UR6][R4.64+0x8] ;
        /*0780*/              @!P0 LDG.E.U16 R20, desc[UR6][R4.64+0x10] ;
        /*0790*/              @!P0 LDG.E.U16 R21, desc[UR6][R4.64+0x18] ;
	//## File "light/kernels/shortlist.py", line 18
        /*07a0*/                   CS2R R8, SRZ ;
        /*07b0*/              @!P0 LDG.E R35, desc[UR6][R2.64] ;
        /*07c0*/              @!P0 LDG.E R34, desc[UR6][R2.64+0x10] ;
        /*07d0*/              @!P0 LDG.E R9, desc[UR6][R2.64+0x20] ;
        /*07e0*/              @!P0 LDG.E R8, desc[UR6][R2.64+0x30] ;
	//## File "triton/language/standard.py", line 263
        /*07f0*/                   FHFMA.BF16 R6, R23.reuse, R7, R6 ;
        /*0800*/                   FHFMA.BF16 R10, R23.reuse, R11, R10 ;
        /*0810*/                   FHFMA.BF16 R18, R23.reuse, R19, R18 ;
        /*0820*/                   FHFMA.BF16 R22, R23.reuse, R15, R22 ;
        /*0830*/                   FHFMA.BF16 R7, R23.reuse.H1, R7.H1, R6 ;
        /*0840*/                   FHFMA.BF16 R10, R23.reuse.H1, R11.H1, R10 ;
        /*0850*/                   FHFMA.BF16 R18, R23.reuse.H1, R19.H1, R18 ;
        /*0860*/                   FHFMA.BF16 R22, R23.H1, R15.H1, R22 ;
	//## File "triton/language/standard.py", line 293
        // Exchange partial sums between warp lanes. The shuffle distances halve from 16 to 1.
        /*0870*/                   SHFL.BFLY PT, R4, R7, 0x10, 0x1f ;
        /*0880*/                   SHFL.BFLY PT, R5, R10, 0x10, 0x1f ;
        /*0890*/                   SHFL.BFLY PT, R3, R18, 0x10, 0x1f ;
        /*08a0*/                   SHFL.BFLY PT, R15, R22, 0x10, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*08b0*/                   FADD R4, R7, R4 ;
        /*08c0*/                   FADD R5, R10, R5 ;
        /*08d0*/                   FADD R11, R18, R3 ;
	//## File "triton/language/standard.py", line 293
        /*08e0*/                   SHFL.BFLY PT, R2, R5, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*08f0*/                   FADD R19, R22, R15 ;
	//## File "triton/language/standard.py", line 293
        /*0900*/                   SHFL.BFLY PT, R3, R4, 0x8, 0x1f ;
        /*0910*/                   SHFL.BFLY PT, R36, R11, 0x8, 0x1f ;
        /*0920*/                   SHFL.BFLY PT, R10, R19, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0930*/                   FADD R2, R5, R2 ;
        /*0940*/                   FADD R6, R4, R3 ;
	//## File "triton/language/standard.py", line 293
        /*0950*/                   SHFL.BFLY PT, R3, R2, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0960*/                   FADD R36, R11, R36 ;
	//## File "triton/language/standard.py", line 293
        /*0970*/                   SHFL.BFLY PT, R7, R6, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0980*/                   FADD R18, R19, R10 ;
	//## File "triton/language/standard.py", line 293
        /*0990*/                   SHFL.BFLY PT, R15, R36, 0x4, 0x1f ;
        /*09a0*/                   SHFL.BFLY PT, R5, R18, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*09b0*/                   FADD R3, R2, R3 ;
        /*09c0*/                   FADD R7, R6, R7 ;
	//## File "triton/language/standard.py", line 293
        /*09d0*/                   SHFL.BFLY PT, R4, R3, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*09e0*/                   FADD R15, R36, R15 ;
	//## File "triton/language/standard.py", line 293
        /*09f0*/                   SHFL.BFLY PT, R10, R7, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0a00*/                   FADD R19, R18, R5 ;
	//## File "triton/language/standard.py", line 293
        /*0a10*/                   SHFL.BFLY PT, R6, R15, 0x2, 0x1f ;
        /*0a20*/                   SHFL.BFLY PT, R22, R19, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0a30*/                   FADD R4, R3, R4 ;
        /*0a40*/                   FADD R10, R7, R10 ;
	//## File "triton/language/standard.py", line 293
        /*0a50*/                   SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0a60*/                   FADD R2, R15, R6 ;
	//## File "triton/language/standard.py", line 293
        /*0a70*/                   SHFL.BFLY PT, R11, R10, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0a80*/                   FADD R22, R19, R22 ;
	//## File "triton/language/standard.py", line 293
        /*0a90*/                   SHFL.BFLY PT, R7, R2, 0x1, 0x1f ;
        /*0aa0*/                   SHFL.BFLY PT, R3, R22, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0ab0*/                   FADD R5, R4, R5 ;
        /*0ac0*/                   FADD R11, R10, R11 ;
        /*0ad0*/                   FADD R7, R2, R7 ;
        /*0ae0*/                   FADD R2, R22, R3 ;
	//## File "light/kernels/shortlist.py", line 11
        /*0af0*/                   LOP3.LUT R6, R26, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0b00*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, PT ;
        /*0b10*/                   LEA R28, R28, UR4, 0x2 ;
	//## File "light/kernels/shortlist.py", line 11
        /*0b20*/                   LOP3.LUT R4, R26, 0x7f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0b30*/                   ISETP.GE.U32.AND P1, PT, R4.reuse, 0x4, PT ;
        /*0b40*/                   LEA R6, R4, UR4, 0x2 ;
        /*0b50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/shortlist.py", line 16
        /*0b60*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
        /*0b70*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
        // Add the base logits and the per-row bias to the completed dot products.
        /*0b80*/                   FADD R12, R5, R12 ;
        /*0b90*/                   FADD R16, R11, R16 ;
        /*0ba0*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
	//## File "light/kernels/shortlist.py", line 17
        /*0bb0*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
	//## File "light/kernels/shortlist.py", line 16
        /*0bc0*/                   IMAD.U32 R14, R14, 0x10000, RZ ;
	//## File "light/kernels/shortlist.py", line 17
        /*0bd0*/                   IMAD.U32 R33, R33, 0x10000, RZ ;
	//## File "light/kernels/shortlist.py", line 16
        /*0be0*/                   FADD R7, R7, R14 ;
        /*0bf0*/                   FADD R2, R2, R13 ;
	//## File "light/kernels/shortlist.py", line 17
        /*0c00*/                   FADD R12, R12, R17 ;
        /*0c10*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
        /*0c20*/                   FADD R33, R16, R33 ;
        /*0c30*/                   SHF.L.U32 R21, R21, 0x10, RZ ;
        /*0c40*/                   FADD R20, R7, R20 ;
	//## File "light/kernels/shortlist.py", line 18
        // Subtract repetition cost with a fused multiply-add using the negated penalty.
        /*0c50*/                   FFMA R35, R35, -UR5, R12 ;
	//## File "light/kernels/shortlist.py", line 17
        /*0c60*/                   FADD R21, R2, R21 ;
	//## File "light/kernels/shortlist.py", line 18
        /*0c70*/                   FFMA R34, R34, -UR5, R33 ;
	//## File "light/kernels/shortlist.py", line 19
        /*0c80*/                   FSEL R35, R35, -INF , !P0 ;
	//## File "light/kernels/shortlist.py", line 18
        /*0c90*/                   FFMA R9, R9, -UR5, R20 ;
	//## File "light/kernels/shortlist.py", line 19
        /*0ca0*/                   FSEL R34, R34, -INF , !P0 ;
	//## File "light/kernels/shortlist.py", line 18
        /*0cb0*/                   FFMA R8, R8, -UR5, R21 ;
	//## File "light/kernels/shortlist.py", line 19
        /*0cc0*/                   FSEL R9, R9, -INF , !P0 ;
	//## File "triton/language/standard.py", line 170
        // Reduce the tile scores to their maximum. The preceding selects mask invalid rows to negative infinity.
        /*0cd0*/                   FMNMX R2, R34, R35, !PT ;
	//## File "light/kernels/shortlist.py", line 19
        /*0ce0*/                   FSEL R8, R8, -INF , !P0 ;
	//## File "triton/language/standard.py", line 170
        /*0cf0*/                   FMNMX3 R7, R2, R9, R8, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0d00*/              @!P2 STS [R28], R7 ;
        /*0d10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0d20*/              @!P1 LDS R24, [R6] ;
        /*0d30*/                   SHFL.BFLY PT, R3, R24, 0x2, 0x1f ;
        /*0d40*/                   LOP3.LUT P0, RZ, R26, 0x3, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 170
        /*0d50*/                   FMNMX R3, R24, R3, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0d60*/                   SHFL.BFLY PT, R2, R3, 0x1, 0x1f ;
        /*0d70*/                   ISETP.LT.U32.AND P0, PT, R4, 0x4, !P0 ;
	//## File "triton/language/standard.py", line 170
        /*0d80*/                   FMNMX R5, R3, R2, !PT ;
	//## File "triton/language/standard.py", line 191
        /*0d90*/               @P0 STS [R6], R5 ;
        /*0da0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/shortlist.py", line 23
        /*0db0*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "triton/language/standard.py", line 191
        /*0dc0*/                   LDS R7, [UR4] ;
	//## File "triton/language/standard.py", line 250
        /*0dd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/shortlist.py", line 21
        // Keep the row index for each score equal to the maximum. The minimum index resolves ties.
        /*0de0*/                   FSETP.NEU.AND P5, PT, R35, R7, PT ;
        /*0df0*/                   FSETP.NEU.AND P4, PT, R9, R7.reuse, PT ;
        /*0e00*/                   FSETP.NEU.AND P3, PT, R8, R7.reuse, PT ;
        /*0e10*/                   FSETP.NEU.AND P6, PT, R34, R7, PT ;
        /*0e20*/               @P5 SEL R25, R29, 0x7fffffff, !P6 ;
	//## File "triton/language/standard.py", line 250
        /*0e30*/              @!P4 IMNMX R25, R32, R25, PT ;
        /*0e40*/              @!P3 IMNMX R25, R30, R25, PT ;
        /*0e50*/              @!P2 STS [R28], R25 ;
        /*0e60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0e70*/              @!P1 LDS R0, [R6] ;
        /*0e80*/                   SHFL.BFLY PT, R3, R0, 0x2, 0x1f ;
        /*0e90*/                   IMNMX R8, R0, R3, PT ;
        /*0ea0*/                   SHFL.BFLY PT, R3, R8, 0x1, 0x1f ;
        /*0eb0*/                   IMNMX R9, R8, R3, PT ;
	//## File "light/kernels/shortlist.py", line 22
        /*0ec0*/                   LDC.64 R2, c[0x0][0x3a8] ;
	//## File "triton/language/standard.py", line 250
        /*0ed0*/               @P0 STS [R6], R9 ;
        /*0ee0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0ef0*/                   LDS R11, [UR4] ;
	//## File "light/kernels/shortlist.py", line 22
        /*0f00*/                   LOP3.LUT P0, RZ, R31, 0x1f, R26, 0xf8, !PT ;
        /*0f10*/                   IMAD.WIDE.U32 R2, R27, 0x4, R2 ;
	//## File "light/kernels/shortlist.py", line 23
        /*0f20*/                   IMAD.WIDE.U32 R4, R27, 0x4, R4 ;
	//## File "light/kernels/shortlist.py", line 22
        // Write the winning shortlist row to Winners. The next global store writes the tile score to Scores.
        /*0f30*/              @!P0 STG.E desc[UR6][R2.64], R11 ;
	//## File "light/kernels/shortlist.py", line 23
        /*0f40*/               @P0 EXIT ;
        /*0f50*/                   STG.E desc[UR6][R4.64], R7 ;
        /*0f60*/                   EXIT ;
.L_x_0:
        /*0f70*/                   BRA `(.L_x_0);
        /*0f80*/                   NOP;
        /*0f90*/                   NOP;
        /*0fa0*/                   NOP;
        /*0fb0*/                   NOP;
        /*0fc0*/                   NOP;
        /*0fd0*/                   NOP;
        /*0fe0*/                   NOP;
        /*0ff0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
