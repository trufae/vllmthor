// Light kernel SASS disassembly on NVIDIA Thor, workspace revision 3eea8cb.
// Triton 3.7.1, nvdisasm -c -g. Instruction offsets are local to each kernel.
//
// _small_routes
// 64 int32 routes; 128 experts; block 64; output capacity 4,096
// Recompiled from the workspace source on Thor; 4 warp(s) per CTA
// SHA-256: b6bde8d0d1d6d5a73f0f700be7946b3a299f760ea047a7ee73ea27cfa5fe198e
//
// One thread block constructs one padded output block of 64 routes. Each block examines the same input IDs.
// Sort by expert ID and original route offset, then find the start of this output block in the sorted list.
// Experts records its expert ID (-1 for an unused block). Rows holds original route offsets, padded with 64.
// Total counts padded rows across all occupied blocks.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._small_routes       --------------------------
	.section	.text._small_routes,"ax",@progbits
	.align	128
        .global         _small_routes
        .type           _small_routes,@function
        .size           _small_routes,(.L_x_2 - _small_routes)
        .other          _small_routes,@"STO_CUDA_ENTRY STV_DEFAULT"
_small_routes:
.text._small_routes:
	//## File "light/kernels/routes.py", line 14
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "light/kernels/routes.py", line 17
        /*0010*/                   S2R R3, SR_TID.X ;
	//## File "light/kernels/routes.py", line 18
        /*0020*/                   LDCU.64 UR4, c[0x0][0x380] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "light/kernels/routes.py", line 17
        /*0040*/                   LOP3.LUT R0, R3, 0x3f, RZ, 0xc0, !PT ;
	//## File "light/kernels/routes.py", line 18
        /*0050*/                   LEA R8, P0, R0, UR4, 0x2 ;
        /*0060*/                   LEA.HI.X R9, R0, UR5, RZ, 0x2, P0 ;
        // Load the expert ID for an input route. Invalid IDs sort after all 128 valid experts.
        /*0070*/                   LDG.E R8, desc[UR6][R8.64] ;
	//## File "triton/language/standard.py", line 368
        /*0080*/                   SHF.R.U32.HI R6, RZ, 0x1, R3 ;
	//## File "triton/language/standard.py", line 309
        /*0090*/                   S2UR UR5, SR_CgaCtaId ;
        /*00a0*/                   UMOV UR4, 0x400 ;
	//## File "triton/language/standard.py", line 368
        /*00b0*/                   SGXT.U32 R6, R6, 0x1 ;
	//## File "triton/language/standard.py", line 309
        /*00c0*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*00d0*/                   IMNMX.U32 R5, R8, 0x80, PT ;
	//## File "light/kernels/routes.py", line 21
        // Form expert * 64 + original offset. Sorting these keys preserves input order within each expert.
        /*00e0*/                   IMAD R7, R5, 0x40, R0 ;
	//## File "triton/language/standard.py", line 388
        /*00f0*/                   LOP3.LUT R5, R6, 0x1, R3, 0x78, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0100*/                   SHFL.BFLY PT, R10, R7, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0110*/                   ISETP.GT.AND P0, PT, R7, R10, PT ;
        /*0120*/                   SEL R12, RZ, 0x1, !P0 ;
        /*0130*/                   ISETP.NE.U32.AND P0, PT, R5, R12, PT ;
	//## File "triton/language/standard.py", line 368
        /*0140*/                   SHF.R.U32.HI R5, RZ, 0x2, R3 ;
	//## File "triton/language/standard.py", line 388
        /*0150*/                   SEL R10, R7, R10, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*0160*/                   SGXT.U32 R5, R5, 0x1 ;
	//## File "triton/language/standard.py", line 309
        /*0170*/                   SHFL.BFLY PT, R9, R10, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0180*/                   LOP3.LUT R7, R5, R6, RZ, 0x3c, !PT ;
        /*0190*/                   ISETP.GT.AND P0, PT, R10, R9, PT ;
        /*01a0*/                   SEL R8, RZ, 0x1, !P0 ;
        /*01b0*/                   ISETP.NE.U32.AND P0, PT, R7, R8, PT ;
        /*01c0*/                   LOP3.LUT R7, R5, 0x1, R3, 0x78, !PT ;
        /*01d0*/                   SEL R9, R10, R9, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*01e0*/                   SHFL.BFLY PT, R8, R9, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*01f0*/                   ISETP.GT.AND P0, PT, R9, R8, PT ;
        /*0200*/                   SEL R10, RZ, 0x1, !P0 ;
        /*0210*/                   ISETP.NE.U32.AND P0, PT, R7, R10, PT ;
        /*0220*/                   SEL R7, R9, R8, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*0230*/                   SHF.R.U32.HI R8, RZ, 0x3, R3 ;
	//## File "triton/language/standard.py", line 309
        /*0240*/                   SHFL.BFLY PT, R10, R7, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 368
        /*0250*/                   SGXT.U32 R8, R8, 0x1 ;
	//## File "triton/language/standard.py", line 388
        /*0260*/                   LOP3.LUT R11, R8, R5, RZ, 0x3c, !PT ;
        /*0270*/                   ISETP.GT.AND P0, PT, R7, R10, PT ;
        /*0280*/                   SEL R12, RZ, 0x1, !P0 ;
        /*0290*/                   ISETP.NE.U32.AND P0, PT, R11, R12, PT ;
        /*02a0*/                   LOP3.LUT R11, R8.reuse, R6, RZ, 0x3c, !PT ;
        /*02b0*/                   SEL R10, R7, R10, !P0 ;
        /*02c0*/                   LOP3.LUT R7, R8, 0x1, R3, 0x78, !PT ;
	//## File "triton/language/standard.py", line 309
        /*02d0*/                   SHFL.BFLY PT, R9, R10, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*02e0*/                   ISETP.GT.AND P0, PT, R10, R9, PT ;
        /*02f0*/                   SEL R12, RZ, 0x1, !P0 ;
        /*0300*/                   ISETP.NE.U32.AND P0, PT, R11, R12, PT ;
        /*0310*/                   SEL R9, R10, R9, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0320*/                   SHFL.BFLY PT, R12, R9, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0330*/                   ISETP.GT.AND P0, PT, R9, R12, PT ;
        /*0340*/                   SEL R14, RZ, 0x1, !P0 ;
        /*0350*/                   ISETP.NE.U32.AND P0, PT, R7, R14, PT ;
	//## File "triton/language/standard.py", line 368
        /*0360*/                   SHF.R.U32.HI R7, RZ, 0x4, R3 ;
	//## File "triton/language/standard.py", line 388
        /*0370*/                   SEL R12, R9, R12, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*0380*/                   SGXT.U32 R7, R7, 0x1 ;
	//## File "triton/language/standard.py", line 309
        /*0390*/                   SHFL.BFLY PT, R11, R12, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*03a0*/                   LOP3.LUT R10, R7, R8, RZ, 0x3c, !PT ;
        /*03b0*/                   ISETP.GT.AND P0, PT, R12, R11, PT ;
        /*03c0*/                   SEL R9, RZ, 0x1, !P0 ;
        /*03d0*/                   ISETP.NE.U32.AND P0, PT, R10, R9, PT ;
        /*03e0*/                   LOP3.LUT R9, R7, R5, RZ, 0x3c, !PT ;
        /*03f0*/                   SEL R11, R12, R11, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0400*/                   SHFL.BFLY PT, R10, R11, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0410*/                   ISETP.GT.AND P0, PT, R11, R10, PT ;
        /*0420*/                   SEL R12, RZ, 0x1, !P0 ;
        /*0430*/                   ISETP.NE.U32.AND P0, PT, R9, R12, PT ;
        /*0440*/                   LOP3.LUT R12, R7, R6, RZ, 0x3c, !PT ;
        /*0450*/                   SEL R10, R11, R10, !P0 ;
        /*0460*/                   LOP3.LUT R11, R7, 0x1, R3, 0x78, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0470*/                   SHFL.BFLY PT, R9, R10, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0480*/                   ISETP.GT.AND P0, PT, R10, R9, PT ;
        /*0490*/                   SEL R13, RZ, 0x1, !P0 ;
        /*04a0*/                   ISETP.NE.U32.AND P0, PT, R12, R13, PT ;
        /*04b0*/                   SEL R9, R10, R9, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*04c0*/                   SHF.R.U32.HI R10, RZ, 0x5, R3 ;
	//## File "triton/language/standard.py", line 309
        /*04d0*/                   SHFL.BFLY PT, R12, R9, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 368
        /*04e0*/                   SGXT.U32 R10, R10, 0x1 ;
	//## File "triton/language/standard.py", line 388
        /*04f0*/                   LOP3.LUT R13, R10.reuse, R7, RZ, 0x3c, !PT ;
	//## File "light/kernels/routes.py", line 25
        /*0500*/                   ISETP.NE.U32.AND P6, PT, R10, RZ, PT ;
	//## File "triton/language/standard.py", line 388
        /*0510*/                   ISETP.GT.AND P0, PT, R9, R12, PT ;
        /*0520*/                   SEL R14, RZ, 0x1, !P0 ;
        /*0530*/                   ISETP.NE.U32.AND P0, PT, R11, R14, PT ;
        /*0540*/                   SEL R12, R9, R12, !P0 ;
        /*0550*/                   LOP3.LUT R9, R10, R8, RZ, 0x3c, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0560*/                   IMAD.SHL.U32 R8, R8, 0x2, RZ ;
        /*0570*/                   SHFL.BFLY PT, R11, R12, 0x10, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0580*/                   ISETP.GT.AND P0, PT, R12, R11, PT ;
        /*0590*/                   SEL R14, RZ, 0x1, !P0 ;
        /*05a0*/                   ISETP.NE.U32.AND P0, PT, R13, R14, PT ;
        /*05b0*/                   SEL R11, R12, R11, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*05c0*/                   SHFL.BFLY PT, R14, R11, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*05d0*/                   ISETP.GT.AND P0, PT, R11, R14, PT ;
        /*05e0*/                   SEL R12, RZ, 0x1, !P0 ;
        /*05f0*/                   ISETP.NE.U32.AND P0, PT, R9, R12, PT ;
        /*0600*/                   LOP3.LUT R12, R10.reuse, R5, RZ, 0x3c, !PT ;
        /*0610*/                   SEL R14, R11, R14, !P0 ;
        /*0620*/                   LOP3.LUT R11, R10, R6, RZ, 0x3c, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0630*/                   SHFL.BFLY PT, R9, R14, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0640*/                   ISETP.GT.AND P0, PT, R14, R9, PT ;
        /*0650*/                   SEL R13, RZ, 0x1, !P0 ;
        /*0660*/                   ISETP.NE.U32.AND P0, PT, R12, R13, PT ;
        /*0670*/                   SEL R9, R14, R9, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0680*/                   IMAD.SHL.U32 R14, R7, 0x4, RZ ;
	//## File "triton/language/standard.py", line 368
        /*0690*/                   LOP3.LUT R7, R3, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*06a0*/                   SHFL.BFLY PT, R12, R9, 0x2, 0x1f ;
        /*06b0*/                   LOP3.LUT R8, R5, R14, R8, 0xfe, !PT ;
        /*06c0*/                   IMAD.SHL.U32 R5, R6, 0x2, RZ ;
	//## File "light/kernels/routes.py", line 17
        /*06d0*/                   LOP3.LUT R14, R3, 0x7f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*06e0*/                   IMAD.SHL.U32 R8, R8, 0x4, RZ ;
        /*06f0*/                   ISETP.GE.U32.AND P4, PT, R14, 0x40, PT ;
        /*0700*/                   LOP3.LUT R8, R8, R5, RZ, 0xfc, !PT ;
	//## File "triton/language/standard.py", line 388
        /*0710*/                   LOP3.LUT R5, R10, 0x1, R3.reuse, 0x78, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0720*/                   LOP3.LUT R8, R8, 0x1, R3, 0xf8, !PT ;
	//## File "triton/language/standard.py", line 388
        /*0730*/                   ISETP.GT.AND P0, PT, R9, R12, PT ;
        /*0740*/                   SEL R16, RZ, 0x1, !P0 ;
        /*0750*/                   ISETP.NE.U32.AND P0, PT, R11, R16, PT ;
        /*0760*/                   SEL R12, R9, R12, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0770*/                   LOP3.LUT P0, RZ, R3, 0x40, RZ, 0xc0, !PT ;
        /*0780*/                   LEA R9, R8, UR4, 0x3 ;
        /*0790*/                   SHFL.BFLY PT, R11, R12, 0x1, 0x1f ;
        /*07a0*/                   P2R R15, PR, RZ, 0x1 ;
	//## File "triton/language/standard.py", line 388
        /*07b0*/                   ISETP.GT.AND P1, PT, R12, R11, PT ;
        /*07c0*/                   SEL R6, RZ, 0x1, !P1 ;
        /*07d0*/                   ISETP.NE.U32.AND P1, PT, R5, R6, PT ;
	//## File "triton/language/standard.py", line 309
        /*07e0*/                   IMAD R6, R10, 0x4, R9 ;
        /*07f0*/                   LEA R5, R14, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 388
        /*0800*/                   SEL R11, R12, R11, !P1 ;
	//## File "triton/language/standard.py", line 309
        /*0810*/                   ISETP.NE.U32.AND P1, PT, R7, RZ, PT ;
        /*0820*/              @!P0 STS [R6], R11 ;
        /*0830*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0840*/                   ISETP.LT.U32.AND P2, PT, R14, 0x40, !P1 ;
        /*0850*/                   P2R R16, PR, RZ, 0x2 ;
	//## File "light/kernels/routes.py", line 17
        /*0860*/                   SHF.R.U32.HI R6, RZ, 0x5, R3 ;
	//## File "triton/language/standard.py", line 309
        /*0870*/              @!P4 LDS R4, [R5] ;
        /*0880*/                   SHFL.BFLY PT, R13, R4, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 298
        /*0890*/                   LOP3.LUT R8, R13, R4, RZ, 0x3c, !PT ;
	//## File "triton/language/standard.py", line 368
        /*08a0*/                   SHF.R.U32.HI R4, RZ, 0x4, R3 ;
	//## File "triton/language/standard.py", line 309
        /*08b0*/               @P2 STS [R5], R8 ;
        /*08c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "triton/language/standard.py", line 388
        /*08d0*/                   LOP3.LUT P2, RZ, R6, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*08e0*/                   LDS R12, [R9] ;
	//## File "triton/language/standard.py", line 381
        /*08f0*/                   LOP3.LUT R12, R11.reuse, R12, RZ, 0x3c, !PT ;
	//## File "light/kernels/routes.py", line 23
        /*0900*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0910*/                   ISETP.LE.XOR P2, PT, R11, R12, P2 ;
	//## File "triton/language/standard.py", line 388
        /*0920*/                   SEL R11, R11, R12, P2 ;
        /*0930*/                   LOP3.LUT P2, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*0940*/                   SHF.R.U32.HI R4, RZ, 0x3, R3 ;
	//## File "triton/language/standard.py", line 309
        /*0950*/                   SHFL.BFLY PT, R12, R11, 0x10, 0x1f ;
        /*0960*/                   ISETP.LE.XOR P2, PT, R11, R12, P2 ;
	//## File "triton/language/standard.py", line 388
        /*0970*/                   SEL R12, R11, R12, P2 ;
        /*0980*/                   LOP3.LUT P2, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*0990*/                   SHF.R.U32.HI R4, RZ, 0x2, R3 ;
	//## File "triton/language/standard.py", line 309
        /*09a0*/                   SHFL.BFLY PT, R9, R12, 0x8, 0x1f ;
        /*09b0*/                   ISETP.LE.XOR P2, PT, R12, R9, P2 ;
	//## File "triton/language/standard.py", line 388
        /*09c0*/                   SEL R9, R12, R9, P2 ;
        /*09d0*/                   LOP3.LUT P2, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*09e0*/                   SHF.R.U32.HI R4, RZ, 0x1, R3 ;
	//## File "triton/language/standard.py", line 309
        /*09f0*/                   SHFL.BFLY PT, R8, R9, 0x4, 0x1f ;
	//## File "light/kernels/routes.py", line 23
        /*0a00*/                   IMNMX.U32 R12, R0, 0x1, !PT ;
        /*0a10*/                   LEA R12, R12, UR4, 0x2 ;
        /*0a20*/                   ISETP.LE.XOR P2, PT, R9, R8, P2 ;
	//## File "triton/language/standard.py", line 388
        /*0a30*/                   SEL R8, R9, R8, P2 ;
        /*0a40*/                   LOP3.LUT P2, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0a50*/                   SHFL.BFLY PT, R11, R8, 0x2, 0x1f ;
        /*0a60*/                   ISETP.LE.XOR P2, PT, R8, R11, P2 ;
	//## File "triton/language/standard.py", line 388
        /*0a70*/                   SEL R11, R8, R11, P2 ;
        /*0a80*/                   ISETP.NE.U32.AND P2, PT, R7, RZ, PT ;
	//## File "triton/language/standard.py", line 309
        /*0a90*/                   SHFL.BFLY PT, R4, R11, 0x1, 0x1f ;
        /*0aa0*/                   ISETP.LE.XOR P2, PT, R11, R4, P2 ;
	//## File "triton/language/standard.py", line 388
        /*0ab0*/                   SEL R4, R11, R4, P2 ;
	//## File "light/kernels/routes.py", line 22
        // Recover expert IDs from the sorted keys. Compare adjacent IDs to identify where each expert group starts.
        /*0ac0*/                   SHF.R.S32.HI R7, RZ, 0x1f, R4 ;
        /*0ad0*/                   LEA.HI R9, R7, R4, RZ, 0x6 ;
	//## File "light/kernels/routes.py", line 23
        /*0ae0*/                   LEA R7, R0, UR4, 0x2 ;
	//## File "light/kernels/routes.py", line 22
        /*0af0*/                   SHF.R.S32.HI R8, RZ, 0x6, R9 ;
	//## File "light/kernels/routes.py", line 23
        /*0b00*/                   STS [R7], R8 ;
        /*0b10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0b20*/                   LDS R9, [R12+-0x4] ;
	//## File "light/kernels/routes.py", line 25
        /*0b30*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 24
        // Mark group starts. A prefix maximum propagates the last start so each route can derive its offset within the group.
        /*0b40*/                   ISETP.NE.U32.AND P2, PT, R8, R9, PT ;
	//## File "light/kernels/routes.py", line 17
        /*0b50*/                   LOP3.LUT R9, R3, 0x1f, RZ, 0xc0, !PT ;
	//## File "light/kernels/routes.py", line 25
        /*0b60*/                   SEL R18, R0, RZ, P2 ;
        /*0b70*/                   ISETP.NE.U32.AND P2, PT, R9.reuse, RZ, PT ;
        /*0b80*/                   ISETP.GT.U32.AND P1, PT, R9.reuse, 0x1, PT ;
        /*0b90*/                   SHFL.UP PT, R11, R18, 0x1, RZ ;
        /*0ba0*/                   ISETP.GT.U32.AND P0, PT, R9.reuse, 0x3, PT ;
        /*0bb0*/                   ISETP.GT.U32.AND P3, PT, R9, 0x7, PT ;
        /*0bc0*/                   ISETP.GT.U32.AND P5, PT, R9.reuse, 0xf, PT ;
        /*0bd0*/                   ISETP.EQ.U32.AND P4, PT, R9, 0x1f, !P4 ;
        /*0be0*/               @P2 IMNMX R18, R18, R11, !PT ;
        /*0bf0*/                   SHFL.UP PT, R11, R18, 0x2, RZ ;
        /*0c00*/               @P1 IMNMX R18, R18, R11, !PT ;
        /*0c10*/                   SHFL.UP PT, R11, R18, 0x4, RZ ;
        /*0c20*/               @P0 IMNMX R18, R18, R11, !PT ;
        /*0c30*/                   SHFL.UP PT, R11, R18, 0x8, RZ ;
        /*0c40*/               @P3 IMNMX R18, R18, R11, !PT ;
        /*0c50*/                   LEA R11, R10, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 368
        /*0c60*/                   IMAD.MOV R10, RZ, RZ, -R10 ;
	//## File "light/kernels/routes.py", line 25
        /*0c70*/                   SHFL.UP PT, R13, R18, 0x10, RZ ;
        /*0c80*/               @P5 IMNMX R18, R18, R13, !PT ;
        /*0c90*/               @P4 STS [R11], R18 ;
        /*0ca0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0cb0*/                   LDS R13, [UR4] ;
        /*0cc0*/                   IMNMX R13, R18, R13, !PT ;
        /*0cd0*/                   SEL R12, R18, R13, !P6 ;
        /*0ce0*/                   IMAD.IADD R12, R3, 0x1, -R12 ;
	//## File "triton/language/standard.py", line 343
        /*0cf0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 26
        /*0d00*/                   LOP3.LUT P6, RZ, R12, 0x3f, RZ, 0xc0, !PT ;
        // A valid route at an offset divisible by 64 starts an output block. Prefix-sum these flags to number the blocks.
        /*0d10*/                   ISETP.LT.AND P6, PT, R4, 0x2000, !P6 ;
	//## File "light/kernels/routes.py", line 27
        /*0d20*/                   SEL R12, RZ, 0x1, !P6 ;
	//## File "triton/language/standard.py", line 343
        /*0d30*/                   SHFL.UP PT, R13, R12, 0x1, RZ ;
        /*0d40*/                   SEL R13, R13, RZ, P2 ;
        /*0d50*/                   IMAD.IADD R13, R12, 0x1, R13 ;
        /*0d60*/                   SHFL.UP PT, R17, R13, 0x2, RZ ;
        /*0d70*/                   SEL R18, R17, RZ, P1 ;
        /*0d80*/                   ISETP.NE.AND P1, PT, R16, RZ, PT ;
        /*0d90*/                   IMAD.IADD R18, R13, 0x1, R18 ;
        /*0da0*/                   ISETP.LT.U32.AND P1, PT, R14, 0x2, !P1 ;
	//## File "light/kernels/routes.py", line 16
        /*0db0*/                   S2R R13, SR_CTAID.X ;
	//## File "triton/language/standard.py", line 343
        /*0dc0*/                   SHFL.UP PT, R16, R18, 0x4, RZ ;
        /*0dd0*/                   SEL R17, R16, RZ, P0 ;
        /*0de0*/                   ISETP.NE.AND P0, PT, R15, RZ, PT ;
        /*0df0*/                   IMAD.IADD R17, R18, 0x1, R17 ;
        /*0e00*/                   SHFL.UP PT, R15, R17, 0x8, RZ ;
        /*0e10*/                   SEL R16, R15, RZ, P3 ;
	//## File "triton/language/standard.py", line 250
        /*0e20*/                   ISETP.GE.U32.AND P3, PT, R14, 0x2, PT ;
	//## File "triton/language/standard.py", line 343
        /*0e30*/                   IMAD.IADD R16, R17, 0x1, R16 ;
        /*0e40*/                   SHFL.UP PT, R15, R16, 0x10, RZ ;
        /*0e50*/                   SEL R15, R15, RZ, P5 ;
        /*0e60*/                   IMAD.IADD R20, R16, 0x1, R15 ;
        /*0e70*/               @P4 STS [R11], R20 ;
        /*0e80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 29
        /*0e90*/                   ISETP.NE.U32.AND P4, PT, R13, RZ, PT ;
	//## File "triton/language/standard.py", line 343
        /*0ea0*/                   LDS R15, [UR4] ;
        /*0eb0*/                   LOP3.LUT R15, R10, R15, RZ, 0xc0, !PT ;
	//## File "light/kernels/routes.py", line 27
        /*0ec0*/                   IADD3 R10, PT, PT, R20, -0x1, R15 ;
	//## File "triton/language/standard.py", line 250
        /*0ed0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 28
        /*0ee0*/                   ISETP.NE.U32.AND P2, PT, R10, R13, PT ;
        /*0ef0*/                   SEL R10, R0, 0x40, !P2 ;
	//## File "triton/language/standard.py", line 250
        /*0f00*/                   LOP3.LUT P2, RZ, R3, 0x5f, RZ, 0xc0, !PT ;
	//## File "light/kernels/routes.py", line 28
        /*0f10*/                   SEL R10, R10, 0x40, P6 ;
	//## File "triton/language/standard.py", line 250
        // Take the minimum matching sorted position to locate this output block. The sentinel 64 denotes an unused block.
        /*0f20*/                   REDUX.MIN.S32 UR5, R10 ;
        /*0f30*/                   IMAD.U32 R16, RZ, RZ, UR5 ;
        /*0f40*/              @!P2 STS [R11], R16 ;
        /*0f50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0f60*/              @!P3 LDS R2, [R5] ;
        /*0f70*/                   SHFL.BFLY PT, R15, R2, 0x1, 0x1f ;
        /*0f80*/                   IMNMX R14, R2, R15, PT ;
        /*0f90*/               @P1 STS [R5], R14 ;
        /*0fa0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0fb0*/                   LDS R15, [UR4] ;
	//## File "light/kernels/routes.py", line 31
        /*0fc0*/                   ISETP.NE.U32.AND P5, PT, R0, R15, PT ;
        /*0fd0*/                   SEL R18, R8, 0x80, !P5 ;
	//## File "light/kernels/routes.py", line 32
        /*0fe0*/               @P4 LOP3.LUT R8, R6, 0x1f, R3, 0xf8, !PT ;
	//## File "light/kernels/routes.py", line 29
        /*0ff0*/               @P4 BRA `(.L_x_0) ;
	//## File "triton/language/standard.py", line 293
        // Block zero counts all block starts and multiplies by 64 to get the padded row total.
        /*1000*/                   REDUX.SUM.S32 UR5, R12 ;
        /*1010*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 30
        /*1020*/                   LOP3.LUT P4, R8, R9, RZ, R6, 0xfa, !PT ;
	//## File "triton/language/standard.py", line 293
        /*1030*/                   IMAD.U32 R10, RZ, RZ, UR5 ;
        /*1040*/              @!P2 STS [R11], R10 ;
        /*1050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1060*/              @!P3 LDS R14, [R5] ;
        /*1070*/                   SHFL.BFLY PT, R3, R14, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*1080*/                   IMAD.IADD R16, R14, 0x1, R3 ;
	//## File "light/kernels/routes.py", line 30
        /*1090*/              @!P4 LDC.64 R2, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 293
        /*10a0*/               @P1 STS [R5], R16 ;
        /*10b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*10c0*/                   LDS R17, [UR4] ;
	//## File "light/kernels/routes.py", line 30
        /*10d0*/                   IMAD.SHL.U32 R17, R17, 0x40, RZ ;
        /*10e0*/              @!P4 STG.E desc[UR6][R2.64], R17 ;
.L_x_0:
	//## File "triton/language/standard.py", line 250
        /*10f0*/                   REDUX.MIN.S32 UR5, R18 ;
        /*1100*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1110*/                   IMAD.U32 R6, RZ, RZ, UR5 ;
        /*1120*/              @!P2 STS [R11], R6 ;
        /*1130*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 32
        /*1140*/                   ISETP.NE.U32.AND P2, PT, R8, RZ, PT ;
	//## File "light/kernels/routes.py", line 34
        /*1150*/                   IMAD.IADD R6, R0, 0x1, R15 ;
	//## File "light/kernels/routes.py", line 37
        /*1160*/                   IMAD R0, R13, 0x40, R0 ;
	//## File "triton/language/standard.py", line 250
        /*1170*/                   IMNMX R8, R6, 0x3f, PT ;
	//## File "light/kernels/routes.py", line 35
        /*1180*/                   ISETP.LT.AND P0, PT, R0, 0x1000, !P0 ;
        /*1190*/                   LEA R8, R8, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 250
        /*11a0*/              @!P3 LDS R9, [R5] ;
        /*11b0*/                   SHFL.BFLY PT, R2, R9, 0x1, 0x1f ;
        /*11c0*/                   IMNMX R10, R9, R2, PT ;
	//## File "light/kernels/routes.py", line 32
        /*11d0*/                   LDC.64 R2, c[0x0][0x390] ;
	//## File "triton/language/standard.py", line 250
        /*11e0*/               @P1 STS [R5], R10 ;
        /*11f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 32
        /*1200*/                   ISETP.GE.AND P1, PT, R15, 0x40, PT ;
        /*1210*/                   LEA R2, P3, R13, R2, 0x2 ;
        /*1220*/                   LEA.HI.X R3, R13, R3, RZ, 0x2, P3 ;
	//## File "triton/language/standard.py", line 250
        /*1230*/                   LDS R12, [UR4] ;
	//## File "light/kernels/routes.py", line 38
        /*1240*/                   LDCU.64 UR4, c[0x0][0x388] ;
	//## File "light/kernels/routes.py", line 32
        /*1250*/                   SEL R9, R12, 0xffffffff, !P1 ;
        // Store the expert assigned to this block, or -1 if the block is unused.
        /*1260*/              @!P2 STG.E desc[UR6][R2.64], R9 ;
	//## File "light/kernels/routes.py", line 35
        /*1270*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "light/kernels/routes.py", line 36
        /*1280*/                   ISETP.GE.AND P2, PT, R12, 0x80, PT ;
	//## File "light/kernels/routes.py", line 38
        /*1290*/                   LEA R2, P3, R0, UR4, 0x2 ;
        /*12a0*/                   LEA.HI.X.SX32 R3, R0, UR5, 0x2, P3 ;
	//## File "light/kernels/routes.py", line 35
        /*12b0*/                   STS [R7], R4 ;
        /*12c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*12d0*/                   LDS R8, [R8] ;
	//## File "light/kernels/routes.py", line 36
        /*12e0*/                   SHF.R.S32.HI R5, RZ, 0x1f, R8 ;
        /*12f0*/                   LEA.HI R5, R5, R8, RZ, 0x6 ;
        /*1300*/                   SHF.R.S32.HI R11, RZ, 0x6, R5 ;
        /*1310*/                   LOP3.LUT R5, R5, 0xffffffc0, RZ, 0xc0, !PT ;
        /*1320*/                   ISETP.NE.U32.AND P1, PT, R11, R12, PT ;
        /*1330*/                   IMAD.IADD R5, R8, 0x1, -R5 ;
        /*1340*/                   SEL R5, R5, 0x40, !P1 ;
        /*1350*/                   ISETP.GE.AND P1, PT, R6, 0x40, PT ;
        /*1360*/                   SEL R5, R5, 0x40, !P2 ;
        /*1370*/                   SEL R5, R5, 0x40, !P1 ;
	//## File "light/kernels/routes.py", line 38
        /*1380*/              @!P0 EXIT ;
        // Store the original route offset. Lanes beyond this expert’s routes write the padding value 64.
        /*1390*/                   STG.E desc[UR6][R2.64], R5 ;
        /*13a0*/                   EXIT ;
.L_x_1:
        /*13b0*/                   BRA `(.L_x_1);
        /*13c0*/                   NOP;
        /*13d0*/                   NOP;
        /*13e0*/                   NOP;
        /*13f0*/                   NOP;
        /*1400*/                   NOP;
        /*1410*/                   NOP;
        /*1420*/                   NOP;
        /*1430*/                   NOP;
        /*1440*/                   NOP;
        /*1450*/                   NOP;
        /*1460*/                   NOP;
        /*1470*/                   NOP;
.L_x_2:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
