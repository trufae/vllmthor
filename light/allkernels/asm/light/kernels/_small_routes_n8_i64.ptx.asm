// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/kernels/routes.py  |  Entry: _small_routes
//
// Each output block independently sorts the same input by (expert, original offset). It selects the
// start of its own block and writes a stable list of original row indices.
//
// Layout finding. The packed Ids + slot load misroutes a stride-two view. An int64-specific issue is
// documented in the n8_i64 listing. The ordinary int32 case also needs the true element stride or a
// packed input.
//
// Possible improvement. Try sorting once and emitting several output blocks per workgroup. Compare
// the narrower parallelism against repeating N sorts for these shapes. Check block order, padding
// sentinels and total for both skewed and distinct expert IDs.
// Here N <= B, so marking the first key of each expert group suffices.
// Confirmed int64 defect. The 8-byte-pitched input is narrowed before validation. Expert 4294967296
// became expert zero. Validate ids in their original dtype, then narrow the valid values.
//
// 8 int64 route IDs, 128 experts, 8 rows/block. Grid (8).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Ids=*int64, Rows=*int32, Experts=*int32,
// Total=*int32, N=8, E=128, B=8, WIDTH=8, LANES=8, CAPACITY=64
// Source SHA-256: 8cde6873acd1aca12751199f7b1c4005c295a8a202b9b7cab3cec02d07319f37
// Cubin SHA-256:  cf59e413bf5fe8955707d01f7862aef1b39eb44e6567033e4fa1cccf27090705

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
	//## File "py/light/kernels/routes.py", line 14
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/kernels/routes.py", line 17
        /*0010*/                   S2R R2, SR_TID.X ;
	//## File "py/light/kernels/routes.py", line 18
        /*0020*/                   LDCU.64 UR6, c[0x0][0x380] ;
        /*0030*/                   LDCU.64 UR4, c[0x0][0x358] ;
	//## File "py/light/kernels/routes.py", line 17
        /*0040*/                   LOP3.LUT R0, R2, 0x7, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 18
        /*0050*/                   LEA R4, P0, R0, UR6, 0x3 ;
        /*0060*/                   LEA.HI.X R5, R0, UR7, RZ, 0x3, P0 ;
        // Read one expert ID. The address advances by one input element for each slot.
        /*0070*/                   LDG.E R4, desc[UR4][R4.64] ;
	//## File "triton/language/standard.py", line 368
        /*0080*/                   SHF.R.U32.HI R7, RZ, 0x1, R2 ;
	//## File "py/light/kernels/routes.py", line 24
        /*0090*/                   LOP3.LUT P1, RZ, R2, 0x7, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*00a0*/                   SGXT.U32 R7, R7, 0x1 ;
	//## File "triton/language/standard.py", line 388
        /*00b0*/                   LOP3.LUT R8, R7, 0x1, R2.reuse, 0x78, !PT ;
	//## File "py/light/kernels/routes.py", line 18
        /*00c0*/                   IMNMX.U32 R3, R4, 0x80, PT ;
	//## File "triton/language/standard.py", line 368
        /*00d0*/                   SHF.R.U32.HI R4, RZ, 0x2, R2 ;
	//## File "py/light/kernels/routes.py", line 21
        // Combine expert and original offset into a single sortable key to preserve stable order.
        /*00e0*/                   IMAD R3, R3, 0x8, R0 ;
	//## File "triton/language/standard.py", line 368
        /*00f0*/                   SGXT.U32 R4, R4, 0x1 ;
	//## File "triton/language/standard.py", line 309
        /*0100*/                   SHFL.BFLY PT, R6, R3, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0110*/                   LOP3.LUT R7, R4.reuse, R7, RZ, 0x3c, !PT ;
        /*0120*/                   LOP3.LUT R4, R4, 0x1, R2, 0x78, !PT ;
        /*0130*/                   ISETP.GT.AND P0, PT, R3, R6, PT ;
        /*0140*/                   SEL R9, RZ, 0x1, !P0 ;
        /*0150*/                   ISETP.NE.U32.AND P0, PT, R8, R9, PT ;
        /*0160*/                   SEL R6, R3, R6, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0170*/                   SHFL.BFLY PT, R5, R6, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0180*/                   ISETP.GT.AND P0, PT, R6, R5, PT ;
        /*0190*/                   SEL R8, RZ, 0x1, !P0 ;
        /*01a0*/                   ISETP.NE.U32.AND P0, PT, R7, R8, PT ;
        /*01b0*/                   SEL R5, R6, R5, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*01c0*/                   SHFL.BFLY PT, R8, R5, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*01d0*/                   ISETP.GT.AND P0, PT, R5, R8, PT ;
        /*01e0*/                   SEL R3, RZ, 0x1, !P0 ;
        /*01f0*/                   ISETP.NE.U32.AND P0, PT, R4, R3, PT ;
	//## File "triton/language/standard.py", line 368
        /*0200*/                   SHF.R.U32.HI R3, RZ, 0x2, R2.reuse ;
	//## File "triton/language/standard.py", line 388
        /*0210*/                   SEL R8, R5, R8, !P0 ;
        /*0220*/                   LOP3.LUT P0, RZ, R3, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*0230*/                   SHF.R.U32.HI R3, RZ, 0x1, R2 ;
	//## File "triton/language/standard.py", line 309
        /*0240*/                   SHFL.BFLY PT, R7, R8, 0x4, 0x1f ;
	//## File "py/light/kernels/routes.py", line 18
        /*0250*/                   IMNMX.U32 R5, R0, 0x1, !PT ;
	//## File "py/light/kernels/routes.py", line 23
        /*0260*/                   IADD3 R5, PT, PT, R5, -0x1, RZ ;
        /*0270*/                   ISETP.LE.XOR P0, PT, R8, R7, P0 ;
	//## File "triton/language/standard.py", line 388
        /*0280*/                   SEL R7, R8, R7, P0 ;
        /*0290*/                   LOP3.LUT P0, RZ, R3, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*02a0*/                   SHFL.BFLY PT, R4, R7, 0x2, 0x1f ;
        /*02b0*/                   ISETP.LE.XOR P0, PT, R7, R4, P0 ;
	//## File "triton/language/standard.py", line 388
        /*02c0*/                   SEL R4, R7, R4, P0 ;
        /*02d0*/                   LOP3.LUT P0, RZ, R2, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*02e0*/                   SHFL.BFLY PT, R3, R4, 0x1, 0x1f ;
        /*02f0*/                   ISETP.LE.XOR P0, PT, R4, R3, P0 ;
	//## File "triton/language/standard.py", line 388
        /*0300*/                   SEL R3, R4, R3, P0 ;
	//## File "py/light/kernels/routes.py", line 22
        /*0310*/                   SHF.R.S32.HI R6, RZ, 0x1f, R3 ;
        /*0320*/                   LEA.HI R6, R6, R3, RZ, 0x3 ;
        /*0330*/                   SHF.R.S32.HI R6, RZ, 0x3, R6 ;
	//## File "py/light/kernels/routes.py", line 23
        /*0340*/                   SHFL.IDX PT, R5, R6, R5, 0x1f ;
        /*0350*/                   ISETP.NE.U32.OR P0, PT, R6, R5, !P1 ;
	//## File "py/light/kernels/routes.py", line 16
        /*0360*/                   S2R R5, SR_CTAID.X ;
        /*0370*/                   ISETP.LT.AND P0, PT, R3, 0x400, P0 ;
	//## File "py/light/kernels/routes.py", line 31
        /*0380*/                   SEL R8, RZ, 0x1, !P0 ;
	//## File "triton/language/standard.py", line 343
        /*0390*/                   SHFL.UP PT, R4, R8, 0x1, RZ ;
        /*03a0*/                   SEL R7, R4, RZ, P1 ;
        /*03b0*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1, PT ;
        /*03c0*/                   IMAD.IADD R7, R8, 0x1, R7 ;
        /*03d0*/                   SHFL.UP PT, R4, R7, 0x2, RZ ;
        /*03e0*/                   SEL R4, R4, RZ, P1 ;
        /*03f0*/                   ISETP.GT.U32.AND P1, PT, R0, 0x3, PT ;
        /*0400*/                   IMAD.IADD R4, R7, 0x1, R4 ;
        /*0410*/                   SHFL.UP PT, R9, R4, 0x4, RZ ;
        /*0420*/                   IADD3 R9, PT, PT, R9, -0x1, RZ ;
        /*0430*/                   SEL R9, R9, 0xffffffff, P1 ;
	//## File "py/light/kernels/routes.py", line 31
        /*0440*/                   IMAD.IADD R10, R4, 0x1, R9 ;
	//## File "py/light/kernels/routes.py", line 32
        /*0450*/                   ISETP.NE.U32.AND P1, PT, R10, R5, PT ;
        /*0460*/                   SEL R7, R0, 0x8, !P1 ;
        /*0470*/                   SEL R9, R7, 0x8, P0 ;
	//## File "py/light/kernels/routes.py", line 33
        /*0480*/                   ISETP.NE.U32.AND P0, PT, R5, RZ, PT ;
	//## File "triton/language/standard.py", line 250
        /*0490*/                   SHFL.BFLY PT, R10, R9, 0x4, 0x1f ;
	//## File "py/light/kernels/routes.py", line 16
        /*04a0*/                   IMNMX R10, R9, R10, PT ;
	//## File "triton/language/standard.py", line 250
        /*04b0*/                   SHFL.BFLY PT, R7, R10, 0x2, 0x1f ;
	//## File "py/light/kernels/routes.py", line 16
        /*04c0*/                   IMNMX R4, R10, R7, PT ;
	//## File "triton/language/standard.py", line 250
        /*04d0*/                   SHFL.BFLY PT, R7, R4, 0x1, 0x1f ;
	//## File "py/light/kernels/routes.py", line 16
        /*04e0*/                   IMNMX R13, R4, R7, PT ;
	//## File "py/light/kernels/routes.py", line 17
        /*04f0*/                   SHF.R.U32.HI R7, RZ, 0x5, R2 ;
	//## File "py/light/kernels/routes.py", line 35
        /*0500*/                   ISETP.NE.U32.AND P1, PT, R0, R13, PT ;
        /*0510*/                   SEL R12, R6, 0x80, !P1 ;
	//## File "py/light/kernels/routes.py", line 33
        /*0520*/               @P0 LOP3.LUT P1, RZ, R7, 0x1f, R2, 0xf8, !PT ;
        /*0530*/               @P0 BRA `(.L_x_0) ;
	//## File "triton/language/standard.py", line 293
        /*0540*/                   SHFL.BFLY PT, R9, R8, 0x4, 0x1f ;
	//## File "py/light/kernels/routes.py", line 17
        /*0550*/                   LOP3.LUT R4, R2, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 34
        /*0560*/                   LOP3.LUT P0, R4, R4, RZ, R7, 0xfa, !PT ;
        /*0570*/                   ISETP.NE.U32.AND P1, PT, R4, RZ, PT ;
	//## File "triton/language/standard.py", line 263
        /*0580*/                   IMAD.IADD R9, R8, 0x1, R9 ;
	//## File "triton/language/standard.py", line 293
        /*0590*/                   SHFL.BFLY PT, R6, R9, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*05a0*/                   IMAD.IADD R10, R9, 0x1, R6 ;
	//## File "py/light/kernels/routes.py", line 34
        /*05b0*/              @!P0 LDC.64 R6, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 293
        /*05c0*/                   SHFL.BFLY PT, R11, R10, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*05d0*/                   IMAD.IADD R11, R10, 0x1, R11 ;
	//## File "py/light/kernels/routes.py", line 34
        /*05e0*/                   IMAD.SHL.U32 R11, R11, 0x8, RZ ;
        // Block zero writes the padded total across all occupied blocks.
        /*05f0*/              @!P0 STG.E desc[UR4][R6.64], R11 ;
.L_x_0:
	//## File "triton/language/standard.py", line 250
        /*0600*/                   SHFL.BFLY PT, R7, R12, 0x4, 0x1f ;
	//## File "py/light/kernels/routes.py", line 38
        /*0610*/                   IMAD.IADD R6, R0, 0x1, R13 ;
	//## File "py/light/kernels/routes.py", line 36
        /*0620*/                   LDC.64 R14, c[0x0][0x390] ;
	//## File "py/light/kernels/routes.py", line 42
        /*0630*/                   LDCU.64 UR6, c[0x0][0x388] ;
	//## File "py/light/kernels/routes.py", line 41
        /*0640*/                   IMAD R0, R5, 0x8, R0 ;
	//## File "py/light/kernels/routes.py", line 42
        /*0650*/                   LOP3.LUT P0, RZ, R2, 0x78, RZ, 0xc0, !PT ;
        /*0660*/                   IMNMX R8, R6, 0x7, PT ;
	//## File "py/light/kernels/routes.py", line 39
        /*0670*/                   ISETP.LT.AND P0, PT, R0, 0x40, !P0 ;
        /*0680*/                   LOP3.LUT R8, R8, 0x7, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 36
        /*0690*/                   ISETP.GE.AND P2, PT, R13, 0x8, PT ;
	//## File "py/light/kernels/routes.py", line 39
        /*06a0*/                   SHFL.IDX PT, R8, R3, R8, 0x1f ;
	//## File "py/light/kernels/routes.py", line 42
        /*06b0*/                   IMNMX R7, R12, R7, PT ;
	//## File "py/light/kernels/routes.py", line 36
        /*06c0*/                   LEA R2, P4, R5, R14, 0x2 ;
	//## File "triton/language/standard.py", line 250
        /*06d0*/                   SHFL.BFLY PT, R4, R7, 0x2, 0x1f ;
	//## File "py/light/kernels/routes.py", line 36
        /*06e0*/                   LEA.HI.X R3, R5, R15, RZ, 0x2, P4 ;
	//## File "py/light/kernels/routes.py", line 40
        /*06f0*/                   SHF.R.S32.HI R11, RZ, 0x1f, R8 ;
        /*0700*/                   LEA.HI R11, R11, R8, RZ, 0x3 ;
        /*0710*/                   SHF.R.S32.HI R10, RZ, 0x3, R11 ;
	//## File "py/light/kernels/routes.py", line 42
        /*0720*/                   IMNMX R4, R7, R4, PT ;
	//## File "py/light/kernels/routes.py", line 40
        /*0730*/                   LOP3.LUT R7, R11, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 250
        /*0740*/                   SHFL.BFLY PT, R9, R4, 0x1, 0x1f ;
	//## File "py/light/kernels/routes.py", line 40
        /*0750*/                   IMAD.IADD R7, R8, 0x1, -R7 ;
	//## File "py/light/kernels/routes.py", line 42
        /*0760*/                   IMNMX R9, R4, R9, PT ;
	//## File "py/light/kernels/routes.py", line 40
        /*0770*/                   ISETP.NE.U32.AND P3, PT, R10, R9, PT ;
        /*0780*/                   ISETP.GE.AND P4, PT, R9, 0x80, PT ;
        /*0790*/                   SEL R7, R7, 0x8, !P3 ;
	//## File "py/light/kernels/routes.py", line 36
        /*07a0*/                   SEL R9, R9, 0xffffffff, !P2 ;
	//## File "py/light/kernels/routes.py", line 42
        /*07b0*/                   LEA R4, P3, R0, UR6, 0x2 ;
	//## File "py/light/kernels/routes.py", line 40
        /*07c0*/                   ISETP.GE.AND P2, PT, R6, 0x8, PT ;
	//## File "py/light/kernels/routes.py", line 36
        // Emit this block’s expert ID, using -1 for an unused block.
        /*07d0*/              @!P1 STG.E desc[UR4][R2.64], R9 ;
	//## File "py/light/kernels/routes.py", line 40
        /*07e0*/                   SEL R7, R7, 0x8, !P4 ;
	//## File "py/light/kernels/routes.py", line 42
        /*07f0*/                   LEA.HI.X.SX32 R5, R0, UR7, 0x2, P3 ;
	//## File "py/light/kernels/routes.py", line 40
        /*0800*/                   SEL R7, R7, 0x8, !P2 ;
	//## File "py/light/kernels/routes.py", line 42
        /*0810*/              @!P0 EXIT ;
        // Emit original offsets, using N in unused lanes.
        /*0820*/                   STG.E desc[UR4][R4.64], R7 ;
        /*0830*/                   EXIT ;
.L_x_1:
        /*0840*/                   BRA `(.L_x_1);
        /*0850*/                   NOP;
        /*0860*/                   NOP;
        /*0870*/                   NOP;
        /*0880*/                   NOP;
        /*0890*/                   NOP;
        /*08a0*/                   NOP;
        /*08b0*/                   NOP;
        /*08c0*/                   NOP;
        /*08d0*/                   NOP;
        /*08e0*/                   NOP;
        /*08f0*/                   NOP;
.L_x_2:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
