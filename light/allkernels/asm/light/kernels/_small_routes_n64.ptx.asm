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
// Here N > B, so a group can occupy several output blocks. The offset scan is required.
//
// 64 routes, 128 experts, 8 rows/block. Grid (64).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): Ids=*int32, Rows=*int32, Experts=*int32,
// Total=*int32, N=64, E=128, B=8, WIDTH=64, LANES=8, CAPACITY=512
// Source SHA-256: 8cde6873acd1aca12751199f7b1c4005c295a8a202b9b7cab3cec02d07319f37
// Cubin SHA-256:  44627ab4dec2b039ca43ce54f67230a63d8b5218cf2492b4aea208db36f378a8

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
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "py/light/kernels/routes.py", line 18
        /*0020*/                   LDCU.64 UR4, c[0x0][0x380] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/light/kernels/routes.py", line 17
        /*0040*/                   LOP3.LUT R2, R0, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 18
        /*0050*/                   LEA R6, P0, R2, UR4, 0x2 ;
        /*0060*/                   LEA.HI.X R7, R2, UR5, RZ, 0x2, P0 ;
        // Read one expert ID. The address advances by one input element for each slot.
        /*0070*/                   LDG.E R6, desc[UR6][R6.64] ;
	//## File "triton/language/standard.py", line 309
        /*0080*/                   S2UR UR5, SR_CgaCtaId ;
        /*0090*/                   UMOV UR4, 0x400 ;
        /*00a0*/                   LOP3.LUT P1, RZ, R0, 0x40, RZ, 0xc0, !PT ;
        /*00b0*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*00c0*/                   IMNMX.U32 R5, R6, 0x80, PT ;
	//## File "triton/language/standard.py", line 368
        /*00d0*/                   SHF.R.U32.HI R6, RZ, 0x2, R0 ;
	//## File "py/light/kernels/routes.py", line 21
        // Combine expert and original offset into a single sortable key to preserve stable order.
        /*00e0*/                   IMAD R8, R5, 0x40, R2 ;
	//## File "triton/language/standard.py", line 368
        /*00f0*/                   SHF.R.U32.HI R5, RZ, 0x1, R0 ;
        /*0100*/                   SGXT.U32 R6, R6, 0x1 ;
	//## File "triton/language/standard.py", line 309
        /*0110*/                   SHFL.BFLY PT, R9, R8, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 368
        /*0120*/                   SGXT.U32 R5, R5, 0x1 ;
	//## File "triton/language/standard.py", line 388
        /*0130*/                   LOP3.LUT R10, R5, 0x1, R0, 0x78, !PT ;
        /*0140*/                   LOP3.LUT R7, R6, R5, RZ, 0x3c, !PT ;
        /*0150*/                   ISETP.GT.AND P0, PT, R8, R9, PT ;
        /*0160*/                   SEL R11, RZ, 0x1, !P0 ;
        /*0170*/                   ISETP.NE.U32.AND P0, PT, R10, R11, PT ;
        /*0180*/                   SEL R9, R8, R9, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0190*/                   SHFL.BFLY PT, R10, R9, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*01a0*/                   ISETP.GT.AND P0, PT, R9, R10, PT ;
        /*01b0*/                   SEL R8, RZ, 0x1, !P0 ;
        /*01c0*/                   ISETP.NE.U32.AND P0, PT, R7, R8, PT ;
        /*01d0*/                   LOP3.LUT R8, R6, 0x1, R0, 0x78, !PT ;
        /*01e0*/                   SEL R10, R9, R10, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*01f0*/                   SHFL.BFLY PT, R7, R10, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0200*/                   ISETP.GT.AND P0, PT, R10, R7, PT ;
        /*0210*/                   SEL R9, RZ, 0x1, !P0 ;
        /*0220*/                   ISETP.NE.U32.AND P0, PT, R8, R9, PT ;
        /*0230*/                   SEL R8, R10, R7, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*0240*/                   SHF.R.U32.HI R7, RZ, 0x3, R0 ;
	//## File "triton/language/standard.py", line 309
        /*0250*/                   SHFL.BFLY PT, R9, R8, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 368
        /*0260*/                   SGXT.U32 R7, R7, 0x1 ;
	//## File "triton/language/standard.py", line 388
        /*0270*/                   LOP3.LUT R11, R7, R6, RZ, 0x3c, !PT ;
        /*0280*/                   ISETP.GT.AND P0, PT, R8, R9, PT ;
        /*0290*/                   SEL R10, RZ, 0x1, !P0 ;
        /*02a0*/                   ISETP.NE.U32.AND P0, PT, R11, R10, PT ;
        /*02b0*/                   LOP3.LUT R11, R7, R5, RZ, 0x3c, !PT ;
        /*02c0*/                   SEL R9, R8, R9, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*02d0*/                   SHFL.BFLY PT, R10, R9, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*02e0*/                   ISETP.GT.AND P0, PT, R9, R10, PT ;
        /*02f0*/                   SEL R8, RZ, 0x1, !P0 ;
        /*0300*/                   ISETP.NE.U32.AND P0, PT, R11, R8, PT ;
        /*0310*/                   LOP3.LUT R8, R7, 0x1, R0, 0x78, !PT ;
        /*0320*/                   SEL R10, R9, R10, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0330*/                   SHFL.BFLY PT, R11, R10, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0340*/                   ISETP.GT.AND P0, PT, R10, R11, PT ;
        /*0350*/                   SEL R13, RZ, 0x1, !P0 ;
        /*0360*/                   ISETP.NE.U32.AND P0, PT, R8, R13, PT ;
	//## File "triton/language/standard.py", line 368
        /*0370*/                   SHF.R.U32.HI R8, RZ, 0x4, R0 ;
	//## File "triton/language/standard.py", line 388
        /*0380*/                   SEL R11, R10, R11, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*0390*/                   SGXT.U32 R8, R8, 0x1 ;
	//## File "triton/language/standard.py", line 309
        /*03a0*/                   SHFL.BFLY PT, R12, R11, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*03b0*/                   LOP3.LUT R9, R8, R7, RZ, 0x3c, !PT ;
        /*03c0*/                   ISETP.GT.AND P0, PT, R11, R12, PT ;
        /*03d0*/                   SEL R10, RZ, 0x1, !P0 ;
        /*03e0*/                   ISETP.NE.U32.AND P0, PT, R9, R10, PT ;
        /*03f0*/                   LOP3.LUT R10, R8, R6, RZ, 0x3c, !PT ;
        /*0400*/                   SEL R12, R11, R12, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0410*/                   SHFL.BFLY PT, R9, R12, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0420*/                   ISETP.GT.AND P0, PT, R12, R9, PT ;
        /*0430*/                   SEL R11, RZ, 0x1, !P0 ;
        /*0440*/                   ISETP.NE.U32.AND P0, PT, R10, R11, PT ;
        /*0450*/                   LOP3.LUT R11, R8, R5, RZ, 0x3c, !PT ;
        /*0460*/                   SEL R9, R12, R9, !P0 ;
        /*0470*/                   LOP3.LUT R12, R8, 0x1, R0, 0x78, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0480*/                   SHFL.BFLY PT, R10, R9, 0x2, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0490*/                   ISETP.GT.AND P0, PT, R9, R10, PT ;
        /*04a0*/                   SEL R14, RZ, 0x1, !P0 ;
        /*04b0*/                   ISETP.NE.U32.AND P0, PT, R11, R14, PT ;
        /*04c0*/                   SEL R10, R9, R10, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*04d0*/                   SHF.R.U32.HI R9, RZ, 0x5, R0 ;
	//## File "triton/language/standard.py", line 309
        /*04e0*/                   SHFL.BFLY PT, R11, R10, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 368
        /*04f0*/                   SGXT.U32 R9, R9, 0x1 ;
	//## File "py/light/kernels/routes.py", line 29
        /*0500*/                   ISETP.NE.U32.AND P6, PT, R9, RZ, PT ;
	//## File "triton/language/standard.py", line 388
        /*0510*/                   ISETP.GT.AND P0, PT, R10, R11, PT ;
        /*0520*/                   SEL R13, RZ, 0x1, !P0 ;
        /*0530*/                   ISETP.NE.U32.AND P0, PT, R12, R13, PT ;
        /*0540*/                   LOP3.LUT R13, R9, R8, RZ, 0x3c, !PT ;
        /*0550*/                   SEL R11, R10, R11, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0560*/                   SHFL.BFLY PT, R12, R11, 0x10, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0570*/                   ISETP.GT.AND P0, PT, R11, R12, PT ;
        /*0580*/                   SEL R10, RZ, 0x1, !P0 ;
        /*0590*/                   ISETP.NE.U32.AND P0, PT, R13, R10, PT ;
        /*05a0*/                   LOP3.LUT R10, R9, R7, RZ, 0x3c, !PT ;
	//## File "triton/language/standard.py", line 309
        /*05b0*/                   IMAD.SHL.U32 R7, R7, 0x2, RZ ;
	//## File "triton/language/standard.py", line 388
        /*05c0*/                   SEL R12, R11, R12, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*05d0*/                   SHFL.BFLY PT, R13, R12, 0x8, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*05e0*/                   ISETP.GT.AND P0, PT, R12, R13, PT ;
        /*05f0*/                   SEL R11, RZ, 0x1, !P0 ;
        /*0600*/                   ISETP.NE.U32.AND P0, PT, R10, R11, PT ;
        /*0610*/                   LOP3.LUT R11, R9.reuse, R6, RZ, 0x3c, !PT ;
        /*0620*/                   SEL R13, R12, R13, !P0 ;
        /*0630*/                   LOP3.LUT R12, R9, R5, RZ, 0x3c, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0640*/                   SHFL.BFLY PT, R10, R13, 0x4, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*0650*/                   ISETP.GT.AND P0, PT, R13, R10, PT ;
        /*0660*/                   SEL R14, RZ, 0x1, !P0 ;
        /*0670*/                   ISETP.NE.U32.AND P0, PT, R11, R14, PT ;
	//## File "py/light/kernels/routes.py", line 17
        /*0680*/                   LOP3.LUT R14, R0, 0x7f, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 388
        /*0690*/                   SEL R10, R13, R10, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*06a0*/                   IMAD.SHL.U32 R13, R8, 0x4, RZ ;
        /*06b0*/                   ISETP.GE.U32.AND P5, PT, R14, 0x40, PT ;
        /*06c0*/                   SHFL.BFLY PT, R11, R10, 0x2, 0x1f ;
        /*06d0*/                   LOP3.LUT R7, R6, R13, R7, 0xfe, !PT ;
        /*06e0*/                   IMAD.SHL.U32 R6, R5, 0x2, RZ ;
	//## File "triton/language/standard.py", line 388
        /*06f0*/                   LOP3.LUT R5, R9, 0x1, R0, 0x78, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0700*/                   IMAD.SHL.U32 R7, R7, 0x4, RZ ;
        /*0710*/                   LOP3.LUT R7, R7, R6, RZ, 0xfc, !PT ;
        /*0720*/                   LOP3.LUT R7, R7, 0x1, R0, 0xf8, !PT ;
        /*0730*/                   LEA R8, R7, UR4, 0x3 ;
	//## File "triton/language/standard.py", line 388
        /*0740*/                   ISETP.GT.AND P0, PT, R10, R11, PT ;
        /*0750*/                   SEL R15, RZ, 0x1, !P0 ;
        /*0760*/                   ISETP.NE.U32.AND P0, PT, R12, R15, PT ;
        /*0770*/                   SEL R11, R10, R11, !P0 ;
	//## File "triton/language/standard.py", line 309
        /*0780*/                   IMAD R10, R9, 0x4, R8 ;
        /*0790*/                   SHFL.BFLY PT, R12, R11, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 388
        /*07a0*/                   ISETP.GT.AND P0, PT, R11, R12, PT ;
        /*07b0*/                   SEL R6, RZ, 0x1, !P0 ;
        /*07c0*/                   ISETP.NE.U32.AND P0, PT, R5, R6, PT ;
	//## File "triton/language/standard.py", line 309
        /*07d0*/                   LEA R5, R14, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 388
        /*07e0*/                   SEL R11, R11, R12, !P0 ;
	//## File "triton/language/standard.py", line 368
        /*07f0*/                   LOP3.LUT R6, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0800*/              @!P1 STS [R10], R11 ;
        /*0810*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0820*/                   ISETP.NE.U32.AND P0, PT, R6, RZ, PT ;
        /*0830*/                   ISETP.LT.U32.AND P1, PT, R14, 0x40, !P0 ;
        /*0840*/                   P2R R15, PR, RZ, 0x1 ;
        /*0850*/              @!P5 LDS R4, [R5] ;
        /*0860*/                   SHFL.BFLY PT, R7, R4, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 298
        /*0870*/                   LOP3.LUT R12, R7, R4, RZ, 0x3c, !PT ;
	//## File "py/light/kernels/routes.py", line 17
        /*0880*/                   SHF.R.U32.HI R7, RZ, 0x5, R0 ;
	//## File "triton/language/standard.py", line 368
        /*0890*/                   SHF.R.U32.HI R4, RZ, 0x4, R0 ;
	//## File "triton/language/standard.py", line 309
        /*08a0*/               @P1 STS [R5], R12 ;
        /*08b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "triton/language/standard.py", line 388
        /*08c0*/                   LOP3.LUT P1, RZ, R7, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 309
        /*08d0*/                   LDS R8, [R8] ;
	//## File "triton/language/standard.py", line 381
        /*08e0*/                   LOP3.LUT R10, R11.reuse, R8, RZ, 0x3c, !PT ;
	//## File "py/light/kernels/routes.py", line 23
        /*08f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0900*/                   ISETP.LE.XOR P1, PT, R11, R10, P1 ;
	//## File "triton/language/standard.py", line 388
        /*0910*/                   SEL R10, R11, R10, P1 ;
        /*0920*/                   LOP3.LUT P1, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*0930*/                   SHF.R.U32.HI R4, RZ, 0x3, R0 ;
	//## File "triton/language/standard.py", line 309
        /*0940*/                   SHFL.BFLY PT, R11, R10, 0x10, 0x1f ;
        /*0950*/                   ISETP.LE.XOR P1, PT, R10, R11, P1 ;
	//## File "triton/language/standard.py", line 388
        /*0960*/                   SEL R11, R10, R11, P1 ;
        /*0970*/                   LOP3.LUT P1, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*0980*/                   SHF.R.U32.HI R4, RZ, 0x2, R0 ;
	//## File "triton/language/standard.py", line 309
        /*0990*/                   SHFL.BFLY PT, R8, R11, 0x8, 0x1f ;
        /*09a0*/                   ISETP.LE.XOR P1, PT, R11, R8, P1 ;
	//## File "triton/language/standard.py", line 388
        /*09b0*/                   SEL R8, R11, R8, P1 ;
        /*09c0*/                   LOP3.LUT P1, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "triton/language/standard.py", line 368
        /*09d0*/                   SHF.R.U32.HI R4, RZ, 0x1, R0 ;
	//## File "triton/language/standard.py", line 309
        /*09e0*/                   SHFL.BFLY PT, R13, R8, 0x4, 0x1f ;
        /*09f0*/                   ISETP.LE.XOR P1, PT, R8, R13, P1 ;
	//## File "triton/language/standard.py", line 388
        /*0a00*/                   SEL R13, R8, R13, P1 ;
        /*0a10*/                   LOP3.LUT P1, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 23
        /*0a20*/                   IMNMX.U32 R8, R2, 0x1, !PT ;
	//## File "triton/language/standard.py", line 309
        /*0a30*/                   SHFL.BFLY PT, R10, R13, 0x2, 0x1f ;
	//## File "py/light/kernels/routes.py", line 23
        /*0a40*/                   LEA R12, R8, UR4, 0x2 ;
	//## File "py/light/kernels/routes.py", line 17
        /*0a50*/                   LOP3.LUT R8, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 29
        /*0a60*/                   ISETP.GT.U32.AND P0, PT, R8.reuse, 0x1, PT ;
        /*0a70*/                   ISETP.GT.U32.AND P2, PT, R8.reuse, 0x3, PT ;
        /*0a80*/                   ISETP.GT.U32.AND P3, PT, R8.reuse, 0x7, PT ;
        /*0a90*/                   ISETP.GT.U32.AND P4, PT, R8.reuse, 0xf, PT ;
        /*0aa0*/                   ISETP.EQ.U32.AND P5, PT, R8, 0x1f, !P5 ;
        /*0ab0*/                   ISETP.LE.XOR P1, PT, R13, R10, P1 ;
	//## File "triton/language/standard.py", line 388
        /*0ac0*/                   SEL R10, R13, R10, P1 ;
        /*0ad0*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, PT ;
	//## File "triton/language/standard.py", line 309
        /*0ae0*/                   SHFL.BFLY PT, R11, R10, 0x1, 0x1f ;
        /*0af0*/                   ISETP.LE.XOR P1, PT, R10, R11, P1 ;
	//## File "triton/language/standard.py", line 388
        /*0b00*/                   SEL R4, R10, R11, P1 ;
	//## File "py/light/kernels/routes.py", line 22
        /*0b10*/                   SHF.R.S32.HI R11, RZ, 0x1f, R4 ;
        /*0b20*/                   LEA.HI R6, R11, R4, RZ, 0x6 ;
	//## File "py/light/kernels/routes.py", line 23
        /*0b30*/                   LEA R11, R2, UR4, 0x2 ;
	//## File "py/light/kernels/routes.py", line 22
        /*0b40*/                   SHF.R.S32.HI R6, RZ, 0x6, R6 ;
	//## File "py/light/kernels/routes.py", line 23
        /*0b50*/                   STS [R11], R6 ;
        /*0b60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0b70*/                   LDS R13, [R12+-0x4] ;
	//## File "py/light/kernels/routes.py", line 29
        /*0b80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/routes.py", line 24
        // Mark a new group when adjacent sorted experts differ.
        /*0b90*/                   ISETP.NE.U32.AND P1, PT, R6, R13, PT ;
	//## File "py/light/kernels/routes.py", line 29
        /*0ba0*/                   SEL R13, R2, RZ, P1 ;
        /*0bb0*/                   ISETP.NE.U32.AND P1, PT, R8, RZ, PT ;
        // Propagate the start of each group. The offset identifies every additional eight-row boundary.
        /*0bc0*/                   SHFL.UP PT, R10, R13, 0x1, RZ ;
        /*0bd0*/               @P1 IMNMX R13, R13, R10, !PT ;
        /*0be0*/                   SHFL.UP PT, R10, R13, 0x2, RZ ;
        /*0bf0*/               @P0 IMNMX R13, R13, R10, !PT ;
        /*0c00*/                   SHFL.UP PT, R10, R13, 0x4, RZ ;
        /*0c10*/               @P2 IMNMX R13, R13, R10, !PT ;
        /*0c20*/                   SHFL.UP PT, R10, R13, 0x8, RZ ;
        /*0c30*/               @P3 IMNMX R13, R13, R10, !PT ;
        /*0c40*/                   LEA R10, R9, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 368
        /*0c50*/                   IMAD.MOV R9, RZ, RZ, -R9 ;
	//## File "py/light/kernels/routes.py", line 29
        /*0c60*/                   SHFL.UP PT, R12, R13, 0x10, RZ ;
        /*0c70*/               @P4 IMNMX R13, R13, R12, !PT ;
        /*0c80*/               @P5 STS [R10], R13 ;
        /*0c90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0ca0*/                   LDS R12, [UR4] ;
        /*0cb0*/                   IMNMX R12, R13, R12, !PT ;
        /*0cc0*/                   SEL R17, R13, R12, !P6 ;
        /*0cd0*/                   IMAD.IADD R17, R0, 0x1, -R17 ;
	//## File "triton/language/standard.py", line 343
        /*0ce0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/routes.py", line 30
        /*0cf0*/                   LOP3.LUT P6, RZ, R17, 0x7, RZ, 0xc0, !PT ;
        /*0d00*/                   ISETP.LT.AND P6, PT, R4, 0x2000, !P6 ;
	//## File "py/light/kernels/routes.py", line 31
        /*0d10*/                   SEL R12, RZ, 0x1, !P6 ;
	//## File "triton/language/standard.py", line 343
        /*0d20*/                   SHFL.UP PT, R16, R12, 0x1, RZ ;
        /*0d30*/                   SEL R13, R16, RZ, P1 ;
        /*0d40*/                   IMAD.IADD R13, R12, 0x1, R13 ;
        /*0d50*/                   SHFL.UP PT, R16, R13, 0x2, RZ ;
        /*0d60*/                   SEL R16, R16, RZ, P0 ;
        /*0d70*/                   ISETP.NE.AND P0, PT, R15, RZ, PT ;
        /*0d80*/                   IMAD.IADD R16, R13, 0x1, R16 ;
        /*0d90*/                   ISETP.LT.U32.AND P0, PT, R14, 0x2, !P0 ;
	//## File "py/light/kernels/routes.py", line 16
        /*0da0*/                   S2R R13, SR_CTAID.X ;
	//## File "triton/language/standard.py", line 343
        /*0db0*/                   SHFL.UP PT, R15, R16, 0x4, RZ ;
        /*0dc0*/                   SEL R15, R15, RZ, P2 ;
	//## File "py/light/kernels/routes.py", line 33
        /*0dd0*/                   ISETP.NE.U32.AND P2, PT, R13, RZ, PT ;
	//## File "triton/language/standard.py", line 343
        /*0de0*/                   IMAD.IADD R15, R16, 0x1, R15 ;
        /*0df0*/                   SHFL.UP PT, R17, R15, 0x8, RZ ;
        /*0e00*/                   SEL R18, R17, RZ, P3 ;
        /*0e10*/                   IMAD.IADD R18, R15, 0x1, R18 ;
        /*0e20*/                   SHFL.UP PT, R17, R18, 0x10, RZ ;
        /*0e30*/                   SEL R17, R17, RZ, P4 ;
	//## File "triton/language/standard.py", line 250
        /*0e40*/                   ISETP.GE.U32.AND P4, PT, R14, 0x2, PT ;
	//## File "triton/language/standard.py", line 343
        /*0e50*/                   IMAD.IADD R17, R18, 0x1, R17 ;
        /*0e60*/               @P5 STS [R10], R17 ;
        /*0e70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0e80*/                   LDS R16, [UR4] ;
        /*0e90*/                   LOP3.LUT R16, R9, R16, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 31
        /*0ea0*/                   IADD3 R16, PT, PT, R17, -0x1, R16 ;
	//## File "triton/language/standard.py", line 250
        /*0eb0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/routes.py", line 32
        /*0ec0*/                   ISETP.NE.U32.AND P1, PT, R16, R13, PT ;
        /*0ed0*/                   SEL R9, R2, 0x40, !P1 ;
	//## File "triton/language/standard.py", line 250
        /*0ee0*/                   LOP3.LUT P1, RZ, R0, 0x5f, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 32
        /*0ef0*/                   SEL R9, R9, 0x40, P6 ;
	//## File "triton/language/standard.py", line 250
        /*0f00*/                   REDUX.MIN.S32 UR5, R9 ;
        /*0f10*/                   IMAD.U32 R15, RZ, RZ, UR5 ;
        /*0f20*/              @!P1 STS [R10], R15 ;
        /*0f30*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0f40*/              @!P4 LDS R3, [R5] ;
        /*0f50*/                   SHFL.BFLY PT, R16, R3, 0x1, 0x1f ;
        /*0f60*/                   IMNMX R16, R3, R16, PT ;
        /*0f70*/               @P0 STS [R5], R16 ;
        /*0f80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0f90*/                   LDS R9, [UR4] ;
	//## File "py/light/kernels/routes.py", line 35
        /*0fa0*/                   ISETP.NE.U32.AND P3, PT, R2, R9, PT ;
        /*0fb0*/                   SEL R18, R6, 0x80, !P3 ;
	//## File "py/light/kernels/routes.py", line 36
        /*0fc0*/               @P2 LOP3.LUT R6, R7, 0x1f, R0, 0xf8, !PT ;
	//## File "py/light/kernels/routes.py", line 33
        /*0fd0*/               @P2 BRA `(.L_x_0) ;
	//## File "triton/language/standard.py", line 293
        /*0fe0*/                   REDUX.SUM.S32 UR5, R12 ;
        /*0ff0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/routes.py", line 34
        /*1000*/                   LOP3.LUT P2, R6, R8, RZ, R7, 0xfa, !PT ;
	//## File "triton/language/standard.py", line 293
        /*1010*/                   IMAD.U32 R15, RZ, RZ, UR5 ;
        /*1020*/              @!P1 STS [R10], R15 ;
        /*1030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1040*/              @!P4 LDS R14, [R5] ;
        /*1050*/                   SHFL.BFLY PT, R3, R14, 0x1, 0x1f ;
	//## File "triton/language/standard.py", line 263
        /*1060*/                   IMAD.IADD R16, R14, 0x1, R3 ;
	//## File "py/light/kernels/routes.py", line 34
        /*1070*/              @!P2 LDC.64 R2, c[0x0][0x398] ;
	//## File "triton/language/standard.py", line 293
        /*1080*/               @P0 STS [R5], R16 ;
        /*1090*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*10a0*/                   LDS R17, [UR4] ;
	//## File "py/light/kernels/routes.py", line 34
        /*10b0*/                   IMAD.SHL.U32 R17, R17, 0x8, RZ ;
        // Block zero writes the padded total across all occupied blocks.
        /*10c0*/              @!P2 STG.E desc[UR6][R2.64], R17 ;
.L_x_0:
	//## File "triton/language/standard.py", line 250
        /*10d0*/                   REDUX.MIN.S32 UR5, R18 ;
        /*10e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/routes.py", line 36
        /*10f0*/                   LDC.64 R14, c[0x0][0x390] ;
	//## File "triton/language/standard.py", line 250
        /*1100*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        /*1110*/              @!P1 STS [R10], R3 ;
        /*1120*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/routes.py", line 36
        /*1130*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, PT ;
	//## File "py/light/kernels/routes.py", line 37
        /*1140*/                   LOP3.LUT R6, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 38
        /*1150*/                   IMAD.IADD R10, R9, 0x1, R6.reuse ;
	//## File "py/light/kernels/routes.py", line 41
        /*1160*/                   IMAD R6, R13, 0x8, R6 ;
	//## File "triton/language/standard.py", line 250
        /*1170*/              @!P4 LDS R7, [R5] ;
        /*1180*/                   SHFL.BFLY PT, R2, R7, 0x1, 0x1f ;
        /*1190*/                   IMNMX R8, R7, R2, PT ;
	//## File "py/light/kernels/routes.py", line 36
        /*11a0*/                   LEA R2, P2, R13, R14, 0x2 ;
	//## File "triton/language/standard.py", line 250
        /*11b0*/                   IMNMX R7, R10, 0x3f, PT ;
        /*11c0*/               @P0 STS [R5], R8 ;
        /*11d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/kernels/routes.py", line 36
        /*11e0*/                   ISETP.GE.AND P0, PT, R9, 0x40, PT ;
        /*11f0*/                   LEA.HI.X R3, R13, R15, RZ, 0x2, P2 ;
	//## File "py/light/kernels/routes.py", line 39
        /*1200*/                   LEA R7, R7, UR4, 0x2 ;
	//## File "triton/language/standard.py", line 250
        /*1210*/                   LDS R12, [UR4] ;
	//## File "py/light/kernels/routes.py", line 42
        /*1220*/                   LDCU.64 UR4, c[0x0][0x388] ;
	//## File "py/light/kernels/routes.py", line 36
        /*1230*/                   SEL R5, R12, 0xffffffff, !P0 ;
	//## File "py/light/kernels/routes.py", line 42
        /*1240*/                   LOP3.LUT P0, RZ, R0, 0x78, RZ, 0xc0, !PT ;
	//## File "py/light/kernels/routes.py", line 40
        /*1250*/                   ISETP.GE.AND P2, PT, R12, 0x80, PT ;
	//## File "py/light/kernels/routes.py", line 36
        // Emit this block’s expert ID, using -1 for an unused block.
        /*1260*/              @!P1 STG.E desc[UR6][R2.64], R5 ;
	//## File "py/light/kernels/routes.py", line 39
        /*1270*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1280*/                   ISETP.LT.AND P0, PT, R6.reuse, 0x200, !P0 ;
	//## File "py/light/kernels/routes.py", line 42
        /*1290*/                   LEA R2, P3, R6, UR4, 0x2 ;
        /*12a0*/                   LEA.HI.X.SX32 R3, R6, UR5, 0x2, P3 ;
	//## File "py/light/kernels/routes.py", line 39
        /*12b0*/                   STS [R11], R4 ;
        /*12c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*12d0*/                   LDS R7, [R7] ;
	//## File "py/light/kernels/routes.py", line 40
        /*12e0*/                   SHF.R.S32.HI R8, RZ, 0x1f, R7 ;
        /*12f0*/                   LEA.HI R8, R8, R7, RZ, 0x6 ;
        /*1300*/                   SHF.R.S32.HI R9, RZ, 0x6, R8 ;
        /*1310*/                   LOP3.LUT R8, R8, 0xffffffc0, RZ, 0xc0, !PT ;
        /*1320*/                   ISETP.NE.U32.AND P1, PT, R9, R12, PT ;
        /*1330*/                   IMAD.IADD R8, R7, 0x1, -R8 ;
        /*1340*/                   SEL R8, R8, 0x40, !P1 ;
        /*1350*/                   ISETP.GE.AND P1, PT, R10, 0x40, PT ;
        /*1360*/                   SEL R8, R8, 0x40, !P2 ;
        /*1370*/                   SEL R5, R8, 0x40, !P1 ;
	//## File "py/light/kernels/routes.py", line 42
        /*1380*/              @!P0 EXIT ;
        // Emit original offsets, using N in unused lanes.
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
