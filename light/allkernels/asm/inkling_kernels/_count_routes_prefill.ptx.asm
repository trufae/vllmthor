// NVIDIA Thor native SASS (sm_110a)
// Source: py/inkling_kernels/alignment.py  |  Entry: _count_routes
//
// One block per (expert, input chunk) scans route IDs. A matching row gets its stable rank inside
// that chunk. Counts holds one subtotal per chunk and expert. Rows and Experts are initialized for
// the later scatter.
//
// Layout finding. Ids + row assumes adjacent route IDs. A stride-two view survives reshape(-1). The
// count pass and its consuming pass can agree with each other while assigning the wrong experts.
//
// Possible improvement. Normalize the flat ID tensor once for both launches, or pass its element
// stride to both. Each expert scans the same chunk. Compare a per-chunk histogram and stable rank
// calculation against this repeated work, including synchronization and scratch costs.
//
// 512 routes, 128 experts, 8 rows/block. Grid (128, 2).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Ids=*int32, Ranks=*int32, Counts=*int32,
// Rows=*int32, Experts=*int32, N=512, E=128, BLOCK=8, CAPACITY=1408, CHUNK=256, CHUNKS=2, INIT=8
// Source SHA-256: f29721cf814aa8ef7a9d2ff824fa94dd53bc8f4fec0743d27d0cde1679570762
// Cubin SHA-256:  c939bfcc9ed6cc6daf52cfae433da41784d44c66bb7b8f4c8ca028830bbbefdc

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._count_routes       --------------------------
	.section	.text._count_routes,"ax",@progbits
	.align	128
        .global         _count_routes
        .type           _count_routes,@function
        .size           _count_routes,(.L_x_1 - _count_routes)
        .other          _count_routes,@"STO_CUDA_ENTRY STV_DEFAULT"
_count_routes:
.text._count_routes:
	//## File "py/inkling_kernels/alignment.py", line 10
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/inkling_kernels/alignment.py", line 16
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "py/inkling_kernels/alignment.py", line 17
        /*0020*/                   LDC.64 R4, c[0x0][0x380] ;
        /*0030*/                   LDCU.64 UR8, c[0x0][0x358] ;
	//## File "py/inkling_kernels/alignment.py", line 15
        /*0040*/                   S2R R2, SR_CTAID.Y ;
	//## File "py/inkling_kernels/alignment.py", line 14
        /*0050*/                   S2UR UR6, SR_CTAID.X ;
	//## File "triton/language/standard.py", line 343
        /*0060*/                   S2UR UR5, SR_CgaCtaId ;
        /*0070*/                   UMOV UR4, 0x400 ;
	//## File "py/inkling_kernels/alignment.py", line 21
        /*0080*/                   LDC.64 R16, c[0x0][0x390] ;
	//## File "py/inkling_kernels/alignment.py", line 16
        /*0090*/                   IMAD.SHL.U32 R6, R0, 0x2, RZ ;
	//## File "py/inkling_kernels/alignment.py", line 17
        /*00a0*/                   ISETP.GE.U32.AND P0, PT, R2, 0x2, PT ;
	//## File "py/inkling_kernels/alignment.py", line 16
        /*00b0*/                   LOP3.LUT R7, R6, 0xfe, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 17
        /*00c0*/                   IMAD.MOV.U32 R6, RZ, RZ, -0x1 ;
	//## File "py/inkling_kernels/alignment.py", line 16
        /*00d0*/                   IMAD R8, R2, 0x100, R7 ;
	//## File "py/inkling_kernels/alignment.py", line 17
        /*00e0*/                   IMAD.MOV.U32 R7, RZ, RZ, -0x1 ;
        /*00f0*/                   IMAD.WIDE.U32 R4, R8, 0x4, R4 ;
        // Read adjacent IDs for this expert. A strided input changes which logical rows are counted.
        /*0100*/              @!P0 LDG.E.64 R6, desc[UR8][R4.64] ;
	//## File "triton/language/standard.py", line 343
        /*0110*/                   SHF.R.U32.HI R11, RZ, 0x5, R0 ;
        /*0120*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/inkling_kernels/alignment.py", line 21
        /*0130*/                   USHF.L.U32 UR7, UR6, 0x2, URZ ;
	//## File "triton/language/standard.py", line 343
        /*0140*/                   SGXT.U32 R11, R11, 0x2 ;
        /*0150*/                   LEA R13, R11, UR4, 0x2 ;
        /*0160*/                   ISETP.EQ.U32.AND P1, PT, R7, UR6, !P0 ;
        /*0170*/                   ISETP.EQ.U32.AND P0, PT, R6, UR6, !P0 ;
	//## File "py/inkling_kernels/alignment.py", line 16
        /*0180*/                   LOP3.LUT R6, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 19
        /*0190*/                   SEL R9, RZ, 0x1, !P0 ;
	//## File "triton/language/standard.py", line 343
        /*01a0*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, PT ;
	//## File "triton/language/standard.py", line 263
        /*01b0*/                   IADD3 R12, PT, PT, R9, 0x1, RZ ;
	//## File "triton/language/standard.py", line 343
        /*01c0*/                   ISETP.GT.U32.AND P3, PT, R6.reuse, 0x1, PT ;
	//## File "triton/language/standard.py", line 263
        /*01d0*/              @!P1 IMAD.MOV R12, RZ, RZ, R9 ;
	//## File "triton/language/standard.py", line 343
        /*01e0*/                   ISETP.NE.U32.AND P4, PT, R6, 0x1f, PT ;
	//## File "triton/language/standard.py", line 293
        /*01f0*/                   REDUX.SUM.S32 UR5, R12 ;
	//## File "triton/language/standard.py", line 343
        // The inclusive prefix scan propagates matching-lane counts. Subtract one to get zero-based ranks.
        /*0200*/                   SHFL.UP PT, R7, R12, 0x1, RZ ;
        /*0210*/                   SEL R7, R7, RZ, P2 ;
        /*0220*/                   IMAD.IADD R7, R7, 0x1, R12 ;
	//## File "py/inkling_kernels/alignment.py", line 23
        /*0230*/                   LOP3.LUT R12, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 343
        /*0240*/                   SHFL.UP PT, R4, R7, 0x2, RZ ;
        /*0250*/                   SEL R4, R4, RZ, P3 ;
        /*0260*/                   ISETP.GT.U32.AND P3, PT, R6, 0x3, PT ;
        /*0270*/                   IMAD.IADD R4, R7, 0x1, R4 ;
        /*0280*/                   SHFL.UP PT, R5, R4, 0x4, RZ ;
        /*0290*/                   SEL R5, R5, RZ, P3 ;
        /*02a0*/                   ISETP.GT.U32.AND P3, PT, R6, 0x7, PT ;
        /*02b0*/                   IMAD.IADD R5, R4, 0x1, R5 ;
        /*02c0*/                   SHFL.UP PT, R10, R5, 0x8, RZ ;
        /*02d0*/                   SEL R10, R10, RZ, P3 ;
        /*02e0*/                   ISETP.GT.U32.AND P3, PT, R6, 0xf, PT ;
        /*02f0*/                   IMAD.IADD R10, R5, 0x1, R10 ;
        /*0300*/                   SHFL.UP PT, R7, R10, 0x10, RZ ;
        /*0310*/                   SEL R7, R7, RZ, P3 ;
        /*0320*/                   ISETP.NE.U32.AND P3, PT, R11, 0x3, PT ;
        /*0330*/                   IMAD.IADD R14, R10, 0x1, R7 ;
	//## File "py/inkling_kernels/alignment.py", line 16
        /*0340*/                   LOP3.LUT R10, R0, 0x7f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 343
        /*0350*/              @!P4 STS [R13], R14 ;
        /*0360*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0370*/                   ISETP.GT.U32.AND P4, PT, R10, 0x3f, PT ;
        /*0380*/                   LDS.128 R4, [UR4] ;
	//## File "triton/language/standard.py", line 263
        /*0390*/                   IMAD.IADD R5, R4, 0x1, R5 ;
	//## File "triton/language/standard.py", line 343
        /*03a0*/                   SEL R7, R5, R4, P4 ;
	//## File "triton/language/standard.py", line 263
        /*03b0*/              @!P3 IMAD.IADD R7, R6, 0x1, R5 ;
	//## File "triton/language/standard.py", line 343
        /*03c0*/                   ISETP.NE.U32.AND P4, PT, R11.reuse, RZ, PT ;
        /*03d0*/                   LOP3.LUT P3, RZ, R11, 0x1f, R0, 0xf8, !PT ;
        /*03e0*/                   SEL R4, R7, RZ, P4 ;
	//## File "triton/language/standard.py", line 293
        /*03f0*/                   ISETP.GE.U32.AND P4, PT, R10.reuse, 0x4, PT ;
        /*0400*/                   LEA R11, R10, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 343
        /*0410*/                   IMAD.IADD R6, R14, 0x1, R4 ;
	//## File "py/inkling_kernels/alignment.py", line 20
        /*0420*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "triton/language/standard.py", line 343
        /*0430*/                   SHFL.UP PT, R14, R6, 0x1, RZ ;
	//## File "py/inkling_kernels/alignment.py", line 19
        /*0440*/                   IADD3 R15, PT, PT, R6, -0x1, RZ ;
	//## File "py/inkling_kernels/alignment.py", line 20
        /*0450*/                   IMAD.WIDE.U32 R4, R8, 0x4, R4 ;
	//## File "triton/language/standard.py", line 343
        /*0460*/                   SEL R14, R7, R14, !P2 ;
	//## File "py/inkling_kernels/alignment.py", line 20
        // Write a rank only for a route owned by this expert.
        /*0470*/               @P1 STG.E desc[UR8][R4.64+0x4], R15 ;
	//## File "triton/language/standard.py", line 293
        /*0480*/                   SHF.R.U32.HI R7, RZ, 0x3, R0 ;
	//## File "triton/language/standard.py", line 343
        /*0490*/                   SEL R14, R14, RZ, P3 ;
	//## File "triton/language/standard.py", line 293
        /*04a0*/                   LOP3.LUT R7, R7, 0xc, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 19
        /*04b0*/                   IADD3 R13, PT, PT, R9, -0x1, R14 ;
	//## File "triton/language/standard.py", line 293
        /*04c0*/                   IMAD.U32 R14, RZ, RZ, UR5 ;
	//## File "py/inkling_kernels/alignment.py", line 20
        /*04d0*/               @P0 STG.E desc[UR8][R4.64], R13 ;
	//## File "triton/language/standard.py", line 293
        /*04e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*04f0*/                   LOP3.LUT P0, RZ, R0, 0x3, RZ, 0xc0, !PT ;
        /*0500*/                   ISETP.LT.U32.AND P0, PT, R10, 0x4, !P0 ;
	//## File "py/inkling_kernels/alignment.py", line 24
        /*0510*/                   LDC.64 R4, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 293
        /*0520*/              @!P2 STS [R7+UR4], R14 ;
        /*0530*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0540*/              @!P4 LDS R3, [R11] ;
        /*0550*/                   SHFL.BFLY PT, R6, R3, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*0560*/                   IMAD.IADD R8, R3, 0x1, R6 ;
	//## File "py/inkling_kernels/alignment.py", line 16
        /*0570*/                   SHF.R.U32.HI R3, RZ, 0x5, R0 ;
	//## File "py/inkling_kernels/alignment.py", line 21
        /*0580*/                   IMAD.SHL.U32 R6, R2, 0x80, RZ ;
	//## File "triton/language/standard.py", line 293
        /*0590*/                   SHFL.BFLY PT, R9, R8, 0x1, 0x1f ;
	//## File "py/inkling_kernels/alignment.py", line 21
        /*05a0*/                   LOP3.LUT P1, RZ, R3, 0x1f, R0, 0xf8, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 23
        /*05b0*/                   IADD3 R7, PT, PT, R6, UR6, RZ ;
        /*05c0*/                   IMAD R15, R7, 0x8, R12 ;
        /*05d0*/                   IMAD.SHL.U32 R7, R2, 0x200, RZ ;
	//## File "py/inkling_kernels/alignment.py", line 24
        /*05e0*/                   IMAD.WIDE R2, R15, 0x4, R4 ;
	//## File "triton/language/standard.py", line 263
        /*05f0*/                   IMAD.IADD R10, R8, 0x1, R9 ;
	//## File "py/inkling_kernels/alignment.py", line 25
        /*0600*/                   LDC.64 R8, c[0x0][0x3a0] ;
	//## File "triton/language/standard.py", line 293
        /*0610*/               @P0 STS [R11], R10 ;
        /*0620*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/inkling_kernels/alignment.py", line 24
        /*0630*/                   LOP3.LUT P0, RZ, R0, 0x78, RZ, 0xc0, !PT ;
	//## File "py/inkling_kernels/alignment.py", line 21
        /*0640*/                   IMAD.HI.U32 R0, R6, 0x4, RZ ;
        /*0650*/                   IADD3 R6, P3, P4, R16, UR7, R7 ;
        /*0660*/                   ISETP.LT.AND P2, PT, R15.reuse, 0x580, !P0 ;
        /*0670*/                   ISETP.LT.AND P0, PT, R15.reuse, 0xb0, !P0 ;
	//## File "py/inkling_kernels/alignment.py", line 25
        /*0680*/                   IMAD.WIDE R4, R15, 0x4, R8 ;
	//## File "py/inkling_kernels/alignment.py", line 24
        /*0690*/               @P2 IMAD.MOV.U32 R11, RZ, RZ, 0x200 ;
	//## File "triton/language/standard.py", line 293
        /*06a0*/                   LDS R13, [UR4] ;
	//## File "py/inkling_kernels/alignment.py", line 21
        /*06b0*/                   UIMAD.WIDE.U32 UR4, UR6, 0x4, URZ ;
        /*06c0*/                   IADD3.X R7, PT, PT, R17, UR5, R0, P3, P4 ;
        // Save this (chunk, expert) subtotal for decode or the multichunk prefix pass.
        /*06d0*/              @!P1 STG.E desc[UR8][R6.64], R13 ;
	//## File "py/inkling_kernels/alignment.py", line 24
        // Fill unused row entries with the route count N, the padding sentinel.
        /*06e0*/               @P2 STG.E desc[UR8][R2.64], R11 ;
	//## File "py/inkling_kernels/alignment.py", line 25
        /*06f0*/              @!P0 EXIT ;
        /*0700*/                   IMAD.MOV.U32 R3, RZ, RZ, -0x1 ;
        // Mark unused expert blocks with -1.
        /*0710*/                   STG.E desc[UR8][R4.64], R3 ;
        /*0720*/                   EXIT ;
.L_x_0:
        /*0730*/                   BRA `(.L_x_0);
        /*0740*/                   NOP;
        /*0750*/                   NOP;
        /*0760*/                   NOP;
        /*0770*/                   NOP;
        /*0780*/                   NOP;
        /*0790*/                   NOP;
        /*07a0*/                   NOP;
        /*07b0*/                   NOP;
        /*07c0*/                   NOP;
        /*07d0*/                   NOP;
        /*07e0*/                   NOP;
        /*07f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
