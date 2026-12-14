// NVIDIA Thor native SASS (sm_110a)
// Source: py/inkling_kernels/alignment.py  |  Entry: _scatter_routes
//
// The final multichunk pass combines the offset for (chunk, expert) with a stable rank inside the
// chunk. It fills real routes over the padding emitted by _count_routes.
//
// Layout finding. Ids is read with unit stride here and in the rank pass. Both need the same
// normalized tensor or the same explicit stride. Packed 512-route input matched the CPU reference
// for Rows, Experts and Total.
//
// Possible improvement. Compare gathering the offsets needed by this chunk against caching a small
// per-expert offset table in shared memory. Measure both skewed and evenly distributed routes.
//
// 512 routes, 128 experts, two chunks. Grid (2).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Ids=*int32, Ranks=*int32, Offsets=*int32,
// Rows=*int32, Experts=*int32, N=512, E=128, BLOCK=8, CHUNK=256
// Source SHA-256: f29721cf814aa8ef7a9d2ff824fa94dd53bc8f4fec0743d27d0cde1679570762
// Cubin SHA-256:  66777c82e28bfa874dd8b59793da135ef16c209b78ecb659833ca4b043f8a837

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._scatter_routes     --------------------------
	.section	.text._scatter_routes,"ax",@progbits
	.align	128
        .global         _scatter_routes
        .type           _scatter_routes,@function
        .size           _scatter_routes,(.L_x_1 - _scatter_routes)
        .other          _scatter_routes,@"STO_CUDA_ENTRY STV_DEFAULT"
_scatter_routes:
.text._scatter_routes:
	//## File "py/inkling_kernels/alignment.py", line 66
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/inkling_kernels/alignment.py", line 70
        /*0010*/                   S2R R4, SR_TID.X ;
	//## File "py/inkling_kernels/alignment.py", line 71
        /*0020*/                   LDC.64 R6, c[0x0][0x380] ;
        /*0030*/                   LDCU.64 UR4, c[0x0][0x358] ;
        /*0040*/                   IMAD.MOV.U32 R2, RZ, RZ, -0x1 ;
	//## File "py/inkling_kernels/alignment.py", line 69
        /*0050*/                   S2R R9, SR_CTAID.X ;
	//## File "py/inkling_kernels/alignment.py", line 74
        /*0060*/                   LDC.64 R10, c[0x0][0x390] ;
	//## File "py/inkling_kernels/alignment.py", line 73
        /*0070*/                   LDC.64 R12, c[0x0][0x388] ;
        /*0080*/                   CS2R R16, SRZ ;
	//## File "py/inkling_kernels/alignment.py", line 76
        /*0090*/                   S2R R19, SR_CgaCtaId ;
        /*00a0*/                   LDCU.64 UR6, c[0x0][0x398] ;
	//## File "py/inkling_kernels/alignment.py", line 70
        /*00b0*/                   LOP3.LUT R0, R4, 0x7f, RZ, 0xc0, !PT ;
        /*00c0*/                   IMAD.SHL.U32 R3, R9, 0x100, RZ ;
        /*00d0*/                   IMAD R5, R0, 0x2, R3 ;
	//## File "py/inkling_kernels/alignment.py", line 71
        /*00e0*/                   IMAD.MOV.U32 R3, RZ, RZ, -0x1 ;
        /*00f0*/                   IMAD.WIDE R6, R5.reuse, 0x4, R6 ;
        /*0100*/                   ISETP.GE.AND P0, PT, R5, 0x200, PT ;
        // Read adjacent route IDs for this input chunk.
        /*0110*/              @!P0 LDG.E.64 R2, desc[UR4][R6.64] ;
	//## File "py/inkling_kernels/alignment.py", line 74
        /*0120*/                   IMAD.SHL.U32 R8, R9.reuse, 0x80, RZ ;
        /*0130*/                   LEA R10, P2, R9, R10, 0x9 ;
	//## File "py/inkling_kernels/alignment.py", line 73
        /*0140*/                   IMAD.WIDE R12, R5, 0x4, R12 ;
	//## File "py/inkling_kernels/alignment.py", line 74
        /*0150*/                   LEA.HI.X.SX32 R11, R8, R11, 0x2, P2 ;
	//## File "py/inkling_kernels/alignment.py", line 73
        /*0160*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
	//## File "py/inkling_kernels/alignment.py", line 74
        /*0170*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
        /*0180*/                   ISETP.LT.U32.AND P1, PT, R2.reuse, 0x80, !P0 ;
        /*0190*/                   ISETP.LT.U32.AND P0, PT, R3.reuse, 0x80, !P0 ;
        /*01a0*/                   LEA R14, P2, R2, R10.reuse, 0x2 ;
        /*01b0*/                   LEA R6, P3, R3, R10, 0x2 ;
        /*01c0*/                   LEA.HI.X.SX32 R15, R2, R11.reuse, 0x2, P2 ;
        /*01d0*/                   LEA.HI.X.SX32 R7, R3, R11, 0x2, P3 ;
	//## File "py/inkling_kernels/alignment.py", line 73
        // Load the rank only for a valid expert.
        /*01e0*/               @P1 LDG.E R5, desc[UR4][R12.64] ;
	//## File "py/inkling_kernels/alignment.py", line 74
        // Gather the per-expert offset for this chunk, including earlier chunks.
        /*01f0*/               @P1 LDG.E R8, desc[UR4][R14.64] ;
	//## File "py/inkling_kernels/alignment.py", line 73
        /*0200*/               @P0 LDG.E R16, desc[UR4][R12.64+0x4] ;
	//## File "py/inkling_kernels/alignment.py", line 74
        /*0210*/               @P0 LDG.E R17, desc[UR4][R6.64] ;
	//## File "py/inkling_kernels/alignment.py", line 76
        /*0220*/                   LOP3.LUT R11, R4, 0x1, RZ, 0xc0, !PT ;
        /*0230*/                   MOV R10, 0x400 ;
        /*0240*/                   IMAD.MOV R11, RZ, RZ, -R11 ;
        /*0250*/                   IMAD.SHL.U32 R12, R4.reuse, 0x2, RZ ;
        /*0260*/                   LEA R10, R19, R10, 0x18 ;
        /*0270*/                   LOP3.LUT R15, R11, 0xc0, RZ, 0xc0, !PT ;
        /*0280*/                   LOP3.LUT R7, R4, 0x40, RZ, 0xc0, !PT ;
        /*0290*/                   SHF.R.U32.HI R20, RZ, 0x6, R4 ;
        /*02a0*/                   LOP3.LUT R12, R15, 0x7c, R12, 0x78, !PT ;
        /*02b0*/                   LEA.HI R19, R7, R10, RZ, 0x1b ;
        /*02c0*/                   SHF.R.U32.HI R18, RZ, 0x4, R4 ;
        /*02d0*/                   SGXT.U32 R13, R20, 0x1 ;
        /*02e0*/                   IMAD.SHL.U32 R6, R4, 0x4, RZ ;
        /*02f0*/                   LOP3.LUT R13, R13, 0x2, R18, 0xf8, !PT ;
        /*0300*/                   LOP3.LUT R7, R13, 0x7c, R6, 0xf8, !PT ;
        /*0310*/                   LOP3.LUT R21, R4, 0x7e, RZ, 0xc0, !PT ;
        /*0320*/                   IMAD.SHL.U32 R4, R21, 0x4, RZ ;
        /*0330*/                   IMAD.IADD R18, R10, 0x1, R7 ;
        /*0340*/                   SEL R25, RZ, 0x1, !P1 ;
        /*0350*/                   SEL R27, RZ, 0x1, !P0 ;
	//## File "py/inkling_kernels/alignment.py", line 70
        /*0360*/                   PRMT R9, R0, 0x6540, R9 ;
	//## File "py/inkling_kernels/alignment.py", line 75
        /*0370*/                   IMAD.IADD R15, R8, 0x1, R5 ;
	//## File "py/inkling_kernels/alignment.py", line 76
        /*0380*/                   IMAD.SHL.U32 R5, R0, 0x8, RZ ;
        /*0390*/                   IMAD.IADD R8, R12, 0x1, R19 ;
	//## File "py/inkling_kernels/alignment.py", line 75
        /*03a0*/                   IMAD.IADD R14, R17, 0x1, R16 ;
	//## File "py/inkling_kernels/alignment.py", line 76
        /*03b0*/                   LEA R22, P2, R15, UR6, 0x2 ;
        /*03c0*/                   LOP3.LUT R17, R5.reuse, 0x40, RZ, 0x3c, !PT ;
        /*03d0*/                   LEA R12, P3, R14, UR6, 0x2 ;
        /*03e0*/                   IMAD.IADD R16, R5, 0x1, R10 ;
        /*03f0*/                   LEA.HI.X.SX32 R23, R15, UR7, 0x2, P2 ;
        /*0400*/                   IMAD.IADD R17, R10, 0x1, R17 ;
        /*0410*/                   LEA.HI.X.SX32 R13, R14, UR7, 0x2, P3 ;
	//## File "py/inkling_kernels/alignment.py", line 78
        /*0420*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
	//## File "py/inkling_kernels/alignment.py", line 76
        /*0430*/                   STS.64 [R16], R22 ;
        /*0440*/                   STS.64 [R17+0x400], R12 ;
        /*0450*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0460*/                   LOP3.LUT R19, R4, 0x440, R11, 0x78, !PT ;
        /*0470*/                   LOP3.LUT R5, R7, 0x40, RZ, 0x3c, !PT ;
        /*0480*/                   IMAD.IADD R19, R10.reuse, 0x1, R19 ;
        /*0490*/                   IMAD.IADD R20, R10, 0x1, R5 ;
        /*04a0*/                   LDS.64 R6, [R19] ;
        /*04b0*/                   LDS.64 R4, [R19+0x200] ;
        /*04c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*04d0*/                   STS.U8 [R18], R25 ;
        /*04e0*/                   STS.U8 [R20+0x80], R27 ;
        /*04f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0500*/                   LDS.U8 R12, [R8] ;
        /*0510*/                   LDS.U8 R13, [R8+0x1] ;
	//## File "py/inkling_kernels/alignment.py", line 78
        /*0520*/                   IMAD.SHL.U32 R22, R21, 0x2, RZ ;
        /*0530*/                   IMAD.SHL.U32 R21, R0, 0x4, RZ ;
        /*0540*/                   IMAD.IADD R23, R10, 0x1, R21 ;
        /*0550*/                   LOP3.LUT R29, R22, 0x240, R11, 0x78, !PT ;
        /*0560*/                   SHF.R.S32.HI R11, RZ, 0x1f, R14 ;
	//## File "py/inkling_kernels/alignment.py", line 76
        /*0570*/                   LOP3.LUT P3, RZ, R12, 0x1, RZ, 0xc0, !PT ;
        /*0580*/                   LOP3.LUT P4, RZ, R13, 0x1, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 78
        /*0590*/                   LOP3.LUT R13, R21, 0x40, RZ, 0x3c, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 70
        /*05a0*/                   LOP3.LUT R21, R9, 0x80, RZ, 0xfc, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 76
        // Write the original row at offset + local rank.
        /*05b0*/               @P3 STG.E desc[UR4][R6.64], R9 ;
        /*05c0*/               @P4 STG.E desc[UR4][R4.64], R21 ;
	//## File "py/inkling_kernels/alignment.py", line 78
        /*05d0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R15 ;
        /*05e0*/                   LEA.HI R11, R11, R14, RZ, 0x3 ;
        /*05f0*/                   LEA.HI R12, R12, R15, RZ, 0x3 ;
        /*0600*/                   IMAD.IADD R22, R10, 0x1, R13 ;
        /*0610*/                   SHF.R.S32.HI R13, RZ, 0x3, R11 ;
        /*0620*/                   SHF.R.S32.HI R0, RZ, 0x3, R12 ;
        /*0630*/                   IMAD.IADD R29, R10, 0x1, R29 ;
        /*0640*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0650*/                   LEA R12, P5, R13.reuse, UR6, 0x2 ;
        /*0660*/                   LEA R10, P6, R0.reuse, UR6, 0x2 ;
        /*0670*/                   LEA.HI.X.SX32 R13, R13, UR7, 0x2, P5 ;
        /*0680*/                   LEA.HI.X.SX32 R11, R0, UR7, 0x2, P6 ;
        /*0690*/                   STS.64 [R16], R10 ;
        /*06a0*/                   STS.64 [R17+0x400], R12 ;
        /*06b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*06c0*/                   LOP3.LUT P2, RZ, R15, 0x7, RZ, 0xc0, !PT ;
        /*06d0*/                   LOP3.LUT P3, RZ, R14, 0x7, RZ, 0xc0, !PT ;
        /*06e0*/                   LDS.64 R14, [R19] ;
        /*06f0*/                   LDS.64 R6, [R19+0x200] ;
        /*0700*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0710*/                   STS [R23], R2 ;
        /*0720*/                   STS [R22+0x200], R3 ;
        /*0730*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0740*/                   PLOP3.LUT P2, PT, P1, P2, PT, 0x20, 0x2 ;
        /*0750*/                   PLOP3.LUT P0, PT, P0, P3, PT, 0x20, 0x2 ;
        /*0760*/                   LDS R5, [R29] ;
        /*0770*/                   LDS R9, [R29+0x100] ;
        /*0780*/                   SEL R21, RZ, 0x1, !P2 ;
        /*0790*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*07a0*/                   SEL R11, RZ, 0x1, !P0 ;
        /*07b0*/                   STS.U8 [R18], R21 ;
        /*07c0*/                   STS.U8 [R20+0x80], R11 ;
        /*07d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*07e0*/                   LDS.U8 R0, [R8] ;
        /*07f0*/                   LDS.U8 R2, [R8+0x1] ;
        /*0800*/                   LOP3.LUT P0, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*0810*/                   LOP3.LUT P1, RZ, R2, 0x1, RZ, 0xc0, !PT ;
        // Test the global destination modulo BLOCK. A block can start in the middle of a chunk.
        /*0820*/               @P0 STG.E desc[UR4][R14.64], R5 ;
        /*0830*/              @!P1 EXIT ;
        /*0840*/                   STG.E desc[UR4][R6.64], R9 ;
        /*0850*/                   EXIT ;
.L_x_0:
        /*0860*/                   BRA `(.L_x_0);
        /*0870*/                   NOP;
        /*0880*/                   NOP;
        /*0890*/                   NOP;
        /*08a0*/                   NOP;
        /*08b0*/                   NOP;
        /*08c0*/                   NOP;
        /*08d0*/                   NOP;
        /*08e0*/                   NOP;
        /*08f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
