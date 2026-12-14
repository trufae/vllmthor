// NVIDIA Thor native SASS (sm_110a)
// Source: py/inkling_kernels/alignment.py  |  Entry: _prefix_chunks
//
// One block scans the chunk-by-expert count matrix. For each expert the output is its global padded
// start plus its unpadded count in earlier chunks.
//
// Correctness control. The 512-route test crossed a chunk boundary, mixed five experts with ignored
// rows, and matched all CPU reference buffers. Padding each chunk separately would introduce holes
// in blocks that span chunks.
//
// Possible improvement. For larger input sizes the single block must cover a power-of-two rectangle.
// Try a hierarchical scan only after measuring chunk counts, spills and extra launch cost. Preserve
// exclusive offsets and pad once per expert.
//
// 512 routes, 128 experts, two chunks. Grid (1).
// Triton 3.7.1, 8 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Counts=*int32, Offsets=*int32,
// Total=*int32, E=128, CHUNKS=2, EP=128, CP=2, BLOCK=8
// Source SHA-256: f29721cf814aa8ef7a9d2ff824fa94dd53bc8f4fec0743d27d0cde1679570762
// Cubin SHA-256:  98f4fbe0472842e5eca4cb87f46a422c4b80d3add33de43c4969de345825b1af

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._prefix_chunks      --------------------------
	.section	.text._prefix_chunks,"ax",@progbits
	.align	128
        .global         _prefix_chunks
        .type           _prefix_chunks,@function
        .size           _prefix_chunks,(.L_x_1 - _prefix_chunks)
        .other          _prefix_chunks,@"STO_CUDA_ENTRY STV_DEFAULT"
_prefix_chunks:
.text._prefix_chunks:
	//## File "py/inkling_kernels/alignment.py", line 48
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/inkling_kernels/alignment.py", line 53
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   LDC.64 R4, c[0x0][0x380] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
        /*0040*/                   LOP3.LUT R3, R0, 0x80, RZ, 0xc0, !PT ;
        /*0050*/                   LOP3.LUT R8, R0, 0x7f, RZ, 0xc0, !PT ;
        /*0060*/                   IMAD.WIDE.U32 R4, R3, 0x4, R4 ;
        /*0070*/                   IMAD.WIDE.U32 R4, R8, 0x4, R4 ;
	//## File "py/inkling_kernels/alignment.py", line 54
        // Read the two chunks of per-expert counts.
        /*0080*/                   LDG.E R4, desc[UR6][R4.64] ;
	//## File "triton/language/standard.py", line 343
        /*0090*/                   S2UR UR5, SR_CgaCtaId ;
        /*00a0*/                   UMOV UR4, 0x400 ;
	//## File "py/inkling_kernels/alignment.py", line 53
        /*00b0*/                   LOP3.LUT R10, R0.reuse, 0xff, RZ, 0xc0, !PT ;
        /*00c0*/                   SHF.R.U32.HI R11, RZ, 0x5, R0 ;
	//## File "triton/language/standard.py", line 293
        /*00d0*/                   LOP3.LUT P0, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*00e0*/                   LOP3.LUT R7, R11, 0x4, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 343
        /*00f0*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0100*/                   LEA R9, R10, UR4, 0x2 ;
        /*0110*/                   LEA R12, R8.reuse, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 293
        /*0120*/                   LEA R6, R8, UR4, 0x3 ;
        /*0130*/                   IMAD.IADD R7, R6, 0x1, R7 ;
	//## File "triton/language/standard.py", line 343
        /*0140*/                   STS [R9], R4 ;
        /*0150*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0160*/                   LDS R12, [R12] ;
	//## File "triton/language/standard.py", line 293
        /*0170*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0180*/                   STS [R7], R4 ;
        /*0190*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/alignment.py", line 53
        /*01a0*/                   LOP3.LUT R4, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 343
        /*01b0*/                   ISETP.GT.U32.AND P1, PT, R4, 0xf, PT ;
	//## File "triton/language/standard.py", line 293
        /*01c0*/                   LDS R5, [R9] ;
        /*01d0*/                   SHFL.BFLY PT, R14, R5, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*01e0*/                   IMAD.IADD R14, R5, 0x1, R14 ;
	//## File "triton/language/standard.py", line 293
        /*01f0*/              @!P0 STS [R9], R14 ;
        /*0200*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "triton/language/standard.py", line 343
        /*0210*/                   ISETP.NE.U32.AND P0, PT, R4, RZ, PT ;
	//## File "triton/language/standard.py", line 293
        /*0220*/                   LDS R6, [R6] ;
	//## File "triton/language/standard.py", line 43
        /*0230*/                   IADD3 R13, PT, PT, R6, 0x7, RZ ;
        /*0240*/                   SHF.R.S32.HI R16, RZ, 0x1f, R13 ;
        /*0250*/                   LEA.HI R13, R16, R13, RZ, 0x3 ;
	//## File "py/inkling_kernels/alignment.py", line 57
        // Round each expert total after combining chunks.
        /*0260*/                   LOP3.LUT R13, R13, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 293
        /*0270*/                   REDUX.SUM.S32 UR5, R13 ;
	//## File "triton/language/standard.py", line 343
        /*0280*/                   SHFL.UP PT, R7, R13, 0x1, RZ ;
        /*0290*/                   SEL R16, R7, RZ, P0 ;
        /*02a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*02b0*/                   ISETP.GT.U32.AND P0, PT, R4, 0x1, PT ;
        /*02c0*/                   IMAD.IADD R16, R13, 0x1, R16 ;
        /*02d0*/                   SHFL.UP PT, R5, R16, 0x2, RZ ;
        /*02e0*/                   SEL R5, R5, RZ, P0 ;
        /*02f0*/                   ISETP.GT.U32.AND P0, PT, R4, 0x3, PT ;
        /*0300*/                   IMAD.IADD R5, R16, 0x1, R5 ;
        /*0310*/                   SHF.R.U32.HI R16, RZ, 0x5, R0 ;
        /*0320*/                   SHFL.UP PT, R6, R5, 0x4, RZ ;
        /*0330*/                   SGXT.U32 R16, R16, 0x2 ;
        /*0340*/                   LEA R18, R16, UR4, 0x2 ;
        /*0350*/                   SEL R6, R6, RZ, P0 ;
        /*0360*/                   ISETP.GT.U32.AND P0, PT, R4, 0x7, PT ;
        /*0370*/                   IMAD.IADD R6, R5, 0x1, R6 ;
        /*0380*/                   SHFL.UP PT, R7, R6, 0x8, RZ ;
        /*0390*/                   SEL R7, R7, RZ, P0 ;
        /*03a0*/                   ISETP.GE.U32.AND P0, PT, R10, 0x80, PT ;
        /*03b0*/                   IMAD.IADD R7, R6, 0x1, R7 ;
        /*03c0*/                   ISETP.EQ.U32.AND P0, PT, R4, 0x1f, !P0 ;
        /*03d0*/                   SHFL.UP PT, R14, R7, 0x10, RZ ;
        /*03e0*/                   SEL R14, R14, RZ, P1 ;
        /*03f0*/                   ISETP.GT.U32.AND P1, PT, R16, 0x1, PT ;
        /*0400*/                   IMAD.IADD R17, R7, 0x1, R14 ;
	//## File "py/inkling_kernels/alignment.py", line 60
        /*0410*/                   LDC.64 R14, c[0x0][0x388] ;
	//## File "triton/language/standard.py", line 343
        /*0420*/               @P0 STS [R18], R17 ;
        /*0430*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0440*/                   ISETP.NE.U32.AND P0, PT, R16, 0x3, PT ;
	//## File "py/inkling_kernels/alignment.py", line 60
        /*0450*/                   IMAD.WIDE.U32 R14, R3, 0x4, R14 ;
	//## File "triton/language/standard.py", line 293
        /*0460*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
	//## File "py/inkling_kernels/alignment.py", line 60
        /*0470*/                   IMAD.WIDE.U32 R14, R8, 0x4, R14 ;
	//## File "triton/language/standard.py", line 343
        /*0480*/                   LDS.128 R4, [UR4] ;
	//## File "triton/language/standard.py", line 263
        /*0490*/                   IMAD.IADD R5, R4, 0x1, R5 ;
	//## File "py/inkling_kernels/alignment.py", line 53
        /*04a0*/                   SHF.R.S32.HI R7, RZ, 0x7, R0 ;
	//## File "triton/language/standard.py", line 343
        /*04b0*/                   SEL R4, R5, R4, P1 ;
	//## File "triton/language/standard.py", line 263
        /*04c0*/              @!P0 IMAD.IADD R4, R6, 0x1, R5 ;
	//## File "triton/language/standard.py", line 343
        /*04d0*/                   ISETP.NE.U32.AND P1, PT, R16, RZ, PT ;
	//## File "py/inkling_kernels/alignment.py", line 53
        /*04e0*/                   SGXT R5, R7, 0x1 ;
	//## File "triton/language/standard.py", line 343
        /*04f0*/                   SEL R4, R4, RZ, P1 ;
        /*0500*/                   LOP3.LUT R12, R5, R12, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 293
        /*0510*/                   LOP3.LUT P0, RZ, R0, 0x9f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 343
        /*0520*/                   IMAD.IADD R4, R17, 0x1, R4 ;
	//## File "triton/language/standard.py", line 293
        /*0530*/                   ISETP.GE.U32.AND P1, PT, R10, 0x4, PT ;
	//## File "py/inkling_kernels/alignment.py", line 59
        // Add the padded expert start to the exclusive count within this expert.
        /*0540*/                   IADD3 R13, PT, PT, R4, R12, -R13 ;
	//## File "py/inkling_kernels/alignment.py", line 61
        // Write the destination base for each (chunk, expert).
        /*0550*/                   STG.E desc[UR6][R14.64], R13 ;
	//## File "triton/language/standard.py", line 293
        /*0560*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0570*/              @!P0 STS [R18], R3 ;
        /*0580*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0590*/                   LOP3.LUT P0, RZ, R0, 0x3, RZ, 0xc0, !PT ;
        /*05a0*/                   ISETP.LT.U32.AND P0, PT, R10, 0x4, !P0 ;
        /*05b0*/              @!P1 LDS R2, [R9] ;
	//## File "py/inkling_kernels/alignment.py", line 62
        /*05c0*/                   LOP3.LUT P1, RZ, R11, 0x1f, R0, 0xf8, !PT ;
	//## File "triton/language/standard.py", line 293
        /*05d0*/                   SHFL.BFLY PT, R5, R2, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*05e0*/                   IMAD.IADD R5, R2, 0x1, R5 ;
	//## File "triton/language/standard.py", line 293
        /*05f0*/                   SHFL.BFLY PT, R4, R5, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0600*/                   IMAD.IADD R4, R5, 0x1, R4 ;
	//## File "triton/language/standard.py", line 293
        /*0610*/               @P0 STS [R9], R4 ;
        /*0620*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/alignment.py", line 62
        /*0630*/               @P1 EXIT ;
	//## File "triton/language/standard.py", line 293
        /*0640*/                   LDS R5, [UR4] ;
	//## File "py/inkling_kernels/alignment.py", line 62
        /*0650*/                   LDC.64 R2, c[0x0][0x390] ;
        // Write the sum of padded expert counts.
        /*0660*/                   STG.E desc[UR6][R2.64], R5 ;
        /*0670*/                   EXIT ;
.L_x_0:
        /*0680*/                   BRA `(.L_x_0);
        /*0690*/                   NOP;
        /*06a0*/                   NOP;
        /*06b0*/                   NOP;
        /*06c0*/                   NOP;
        /*06d0*/                   NOP;
        /*06e0*/                   NOP;
        /*06f0*/                   NOP;
        /*0700*/                   NOP;
        /*0710*/                   NOP;
        /*0720*/                   NOP;
        /*0730*/                   NOP;
        /*0740*/                   NOP;
        /*0750*/                   NOP;
        /*0760*/                   NOP;
        /*0770*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
