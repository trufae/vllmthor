// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/experiments/runtime/kernels/batch_vocab.py  |  Entry: _indexed_q8
//
// For each physical request, look up its persistent slot and shortlist token IDs. Project the
// corresponding full-vocabulary weight rows into request-local output columns.
//
// Layout finding. IDS is addressed as slot * N + col. A stride-two column view gave the wrong
// projections with otherwise packed FP32 scales and weights. The ordinary caller builds a packed
// table. SLOTS and the scale/bias vectors also have implicit unit strides.
//
// Possible improvement. Specialize row/column strides, and preserve the existing packed path.
// Compare direct indexed reads against packing weights once at shortlist refresh. Include refresh
// costs, ID reuse across steps, and changed slot mappings.
// This base-head specialization has seven rows and omits the bias path.
//
// 32768 selected rows per slot, steps 7, width 2304. Grid (1024, requests).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): X=*bfloat16, W=*int8, SCALE=*float32,
// BIAS=None, IDS=*int64, SLOTS=*int64, OUT=*bfloat16, N=32768, K=2304, M=7, BN=32, BK=512,
// HAS_BIAS=False
// Source SHA-256: fa50261788a65ccfde9d0f747192ddd99a3c03912a382bca2e5a6b27993cd6e3
// Cubin SHA-256:  4cb31127259d8fed04daf6c02e35f785a2070342bdbea0ff700e6e67d934b798

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._indexed_q8         --------------------------
	.section	.text._indexed_q8,"ax",@progbits
	.align	128
        .global         _indexed_q8
        .type           _indexed_q8,@function
        .size           _indexed_q8,(.L_x_2 - _indexed_q8)
        .other          _indexed_q8,@"STO_CUDA_ENTRY STV_DEFAULT"
_indexed_q8:
.text._indexed_q8:
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 12
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 14
        /*0010*/                   S2R R0, SR_CTAID.Y ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 16
        /*0020*/                   LDC.64 R2, c[0x0][0x3a0] ;
        /*0030*/                   LDCU.64 UR14, c[0x0][0x358] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0040*/                   S2R R11, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0050*/                   LDC.64 R4, c[0x0][0x398] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0060*/                   S2UR UR4, SR_CTAID.X ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0070*/                   CS2R R46, SRZ ;
        /*0080*/                   CS2R R44, SRZ ;
        /*0090*/                   CS2R R42, SRZ ;
        /*00a0*/                   CS2R R40, SRZ ;
        /*00b0*/                   CS2R R38, SRZ ;
        /*00c0*/                   CS2R R36, SRZ ;
        /*00d0*/                   CS2R R34, SRZ ;
        /*00e0*/                   CS2R R54, SRZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*00f0*/                   S2UR UR6, SR_CgaCtaId ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 16
        /*0100*/                   LEA R2, P0, R0, R2, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0110*/                   LDC.64 R26, c[0x0][0x380] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 16
        /*0120*/                   LEA.HI.X R3, R0, R3, RZ, 0x3, P0 ;
        // Load the persistent slot for this request.
        /*0130*/                   LDG.E.64 R2, desc[UR14][R2.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0140*/                   USHF.L.U32 UR4, UR4, 0x5, URZ ;
        /*0150*/                   IMAD.SHL.U32 R7, R11.reuse, 0x2, RZ ;
        /*0160*/                   LOP3.LUT R6, R11.reuse, 0x60, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 21
        /*0170*/                   IMAD.SHL.U32 R50, R11.reuse, 0x10, RZ ;
        /*0180*/                   LOP3.LUT R9, R11.reuse, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0190*/                   UMOV UR5, 0x400 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*01a0*/                   LOP3.LUT P1, RZ, R11, 0x40, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*01b0*/                   ULEA UR5, UR6, UR5, 0x18 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*01c0*/                   LEA R21, P0, R2.reuse, R4, 0x12 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*01d0*/                   IMAD.SHL.U32 R10, R9, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*01e0*/                   LOP3.LUT R23, R7, 0x6, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 21
        /*01f0*/                   IMAD.SHL.U32 R51, R9, 0x8, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0200*/                   LEA.HI.X R20, R2, R5, R3, 0x12, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0210*/                   LDCU.64 UR6, c[0x0][0x380] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0220*/                   SHF.R.U32.HI R5, RZ, 0x6, R11 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0230*/                   SHF.R.U32.HI R2, RZ, 0x5, R11 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0240*/                   SGXT.U32 R5, R5, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0250*/                   SGXT.U32 R2, R2, 0x2 ;
        /*0260*/                   LEA.HI R23, R6, R23, RZ, 0x1e ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0270*/                   IMAD R72, R0, 0x7, R5 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0280*/                   LOP3.LUT R5, R2, UR4, RZ, 0xfc, !PT ;
        /*0290*/                   IADD3 R23, PT, PT, R23, UR4, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*02a0*/                   IMAD R72, R72, 0x900, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*02b0*/                   ISETP.GE.AND P0, PT, R5, 0x8000, PT ;
        /*02c0*/                   LEA R4, P2, R5.reuse, R21, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*02d0*/                   IMAD.WIDE.U32 R28, R72.reuse, 0x2, R26 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*02e0*/                   SHF.R.U32.HI R53, RZ, 0x1, R6 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*02f0*/                   LEA.HI.X.SX32 R5, R5, R20, 0x3, P2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0300*/                   SHF.R.S32.HI R3, RZ, 0x6, R11 ;
        /*0310*/                   IMAD.WIDE.U32 R28, R51, 0x2, R28 ;
        /*0320*/                   IADD3 R76, PT, PT, R72.reuse, 0x2400, RZ ;
        /*0330*/                   SGXT R3, R3, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        // Gather shortlist IDs from a packed row. Both the row pitch and column stride matter for views.
        /*0340*/              @!P0 LDG.E.64 R46, desc[UR14][R4.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0350*/                   IADD3 R49, PT, PT, R72, 0x4800, RZ ;
        /*0360*/                   IMAD.WIDE.U32 R30, R76, 0x2, R26 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0370*/                   LOP3.LUT R3, R10, 0x420, R3, 0x78, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0380*/              @!P0 LDG.E.64 R44, desc[UR14][R4.64+0x20] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0390*/                   IADD3 R15, PT, PT, R72.reuse, 0x6c00, RZ ;
        /*03a0*/                   IMAD.WIDE.U32 R32, R49, 0x2, R26.reuse ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*03b0*/                   IADD3 R2, PT, PT, R3.reuse, UR5, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*03c0*/              @!P0 LDG.E.64 R42, desc[UR14][R4.64+0x40] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*03d0*/                   LOP3.LUT R3, R3, 0x40, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*03e0*/                   IMAD.WIDE.U32 R24, R15, 0x2, R26 ;
        /*03f0*/                   IADD3 R74, PT, PT, R72.reuse, 0x1200, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0400*/              @!PT LDS RZ, [RZ] ;
        /*0410*/              @!PT LDS RZ, [RZ] ;
        /*0420*/              @!PT LDS RZ, [RZ] ;
        /*0430*/                   LDGSTS.E.BYPASS.128 [R2], desc[UR14][R28.64] ;
        /*0440*/                   IADD3 R8, PT, PT, R3, UR5, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0450*/                   IMAD.WIDE.U32 R30, R51, 0x2, R30 ;
        /*0460*/                   IADD3 R78, PT, PT, R72.reuse, 0x3600, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0470*/              @!P0 LDG.E.64 R40, desc[UR14][R4.64+0x60] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0480*/                   IADD3 R48, PT, PT, R72, 0x5a00, RZ ;
        /*0490*/                   IMAD.WIDE.U32 R12, R74, 0x2, R26.reuse ;
        /*04a0*/                   IADD3 R14, PT, PT, R72, 0x7e00, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*04b0*/                   LDGSTS.E.BYPASS.128 [R2+0x1000], desc[UR14][R30.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*04c0*/                   IMAD.WIDE.U32 R16, R78, 0x2, R26 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*04d0*/              @!P0 LDG.E.64 R38, desc[UR14][R4.64+0x80] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*04e0*/                   IMAD.WIDE.U32 R18, R48, 0x2, R26.reuse ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*04f0*/              @!P0 LDG.E.64 R36, desc[UR14][R4.64+0xa0] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0500*/                   IMAD.WIDE.U32 R26, R14, 0x2, R26 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0510*/              @!P0 LDG.E.64 R34, desc[UR14][R4.64+0xc0] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0520*/                   IMAD.WIDE.U32 R32, R51, 0x2, R32 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0530*/              @!P0 LDG.E.64 R54, desc[UR14][R4.64+0xe0] ;
        /*0540*/                   LEA R56, P2, R23, R21, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0550*/                   IMAD.WIDE.U32 R24, R51, 0x2, R24 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0560*/                   LOP3.LUT R52, R53, 0x7f0, R50, 0x78, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0570*/                   LDGSTS.E.BYPASS.128 [R2+0x2000], desc[UR14][R32.64], !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0580*/                   IMAD.WIDE.U32 R12, R51, 0x2, R12 ;
        /*0590*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*05a0*/                   ISETP.GE.AND P0, PT, R23, 0x8000, PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*05b0*/                   IMAD.WIDE.U32 R16, R51, 0x2, R16 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*05c0*/                   LEA.HI.X.SX32 R57, R23, R20, 0x3, P2 ;
        /*05d0*/                   CS2R R20, SRZ ;
        /*05e0*/                   CS2R R22, SRZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 21
        /*05f0*/                   LOP3.LUT R50, R50, 0x1f0, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0600*/                   IMAD.WIDE.U32 R18, R51.reuse, 0x2, R18 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0610*/                   LDGSTS.E.BYPASS.128 [R2+0x3000], desc[UR14][R24.64], !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0620*/                   IMAD.WIDE.U32 R26, R51, 0x2, R26 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0630*/                   LDGSTS.E.BYPASS.128 [R8+0x800], desc[UR14][R12.64] ;
        /*0640*/                   LDGSTS.E.BYPASS.128 [R8+0x1800], desc[UR14][R16.64], !P1 ;
        /*0650*/                   LDGSTS.E.BYPASS.128 [R8+0x2800], desc[UR14][R18.64], !PT ;
        /*0660*/                   LDGSTS.E.BYPASS.128 [R8+0x3800], desc[UR14][R26.64], !PT ;
        /*0670*/                   LDGDEPBAR ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0680*/              @!P0 LDG.E.128 R20, desc[UR14][R56.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0690*/                   UMOV UR10, 0xfffffe00 ;
        /*06a0*/                   UMOV UR11, 0xffffffff ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*06b0*/                   IMAD R67, R47, 0x900, RZ ;
        /*06c0*/                   IMAD.WIDE.U32 R46, R46, 0x900, R4 ;
        /*06d0*/                   IMAD R63, R45, 0x900, RZ ;
        /*06e0*/                   IADD3 R70, P0, PT, R50, R46, RZ ;
        /*06f0*/                   IMAD R61, R43, 0x900, RZ ;
        /*0700*/                   IMAD.WIDE.U32 R44, R44, 0x900, R4 ;
        /*0710*/                   IMAD.WIDE.U32 R42, R42, 0x900, R4 ;
        /*0720*/                   IMAD R65, R41, 0x900, RZ ;
        /*0730*/                   IMAD.WIDE.U32 R40, R40, 0x900, R4 ;
        /*0740*/                   IADD3 R62, P2, PT, R50, R44, RZ ;
        /*0750*/                   IMAD R59, R39, 0x900, RZ ;
        /*0760*/                   IMAD.X R71, R47, 0x1, R67, P0 ;
        /*0770*/                   IADD3 R68, P0, PT, R50.reuse, R42, RZ ;
        /*0780*/                   IMAD R57, R37, 0x900, RZ ;
        /*0790*/                   IADD3 R60, P3, PT, R50, R40, RZ ;
        /*07a0*/                   IMAD.WIDE.U32 R38, R38, 0x900, R4 ;
        /*07b0*/                   IMAD R53, R35, 0x900, RZ ;
        /*07c0*/                   IMAD.WIDE.U32 R36, R36, 0x900, R4 ;
        /*07d0*/                   IMAD.WIDE.U32 R34, R34, 0x900, R4 ;
        /*07e0*/                   IMAD.WIDE.U32 R4, R54, 0x900, R4 ;
        /*07f0*/                   IMAD.X R63, R45, 0x1, R63, P2 ;
        /*0800*/                   IADD3 R66, P2, PT, R50.reuse, R38, RZ ;
        /*0810*/                   IMAD.X R69, R43, 0x1, R61, P0 ;
        /*0820*/                   IMAD.X R61, R41, 0x1, R65, P3 ;
        /*0830*/                   IADD3 R54, P3, PT, R50.reuse, R4, RZ ;
        /*0840*/                   IMAD R55, R55, 0x900, RZ ;
        /*0850*/                   IMAD.X R67, R39, 0x1, R59, P2 ;
        /*0860*/                   IADD3 R64, P2, PT, R50, R34, RZ ;
        /*0870*/                   IMAD.X R55, R5, 0x1, R55, P3 ;
        /*0880*/                   LOP3.LUT R4, R52, 0x40, RZ, 0x3c, !PT ;
        /*0890*/                   IADD3 R5, PT, PT, R52, UR5, RZ ;
        /*08a0*/                   IADD3 R58, P0, PT, R50, R36, RZ ;
        /*08b0*/                   IMAD.X R65, R35, 0x1, R53, P2 ;
        /*08c0*/                   IADD3 R35, PT, PT, R4, UR5, RZ ;
        // Fetch quantized weights using the selected vocabulary row.
        /*08d0*/                   LDGSTS.E.BYPASS.128 [R5+0x8000], desc[UR14][R70.64] ;
        /*08e0*/                   IMAD.X R59, R37, 0x1, R57, P0 ;
        /*08f0*/                   LDGSTS.E.BYPASS.128 [R5+0x9000], desc[UR14][R68.64] ;
        /*0900*/                   LDGSTS.E.BYPASS.128 [R5+0xa000], desc[UR14][R66.64] ;
        /*0910*/                   LDGSTS.E.BYPASS.128 [R5+0xb000], desc[UR14][R64.64] ;
        /*0920*/                   LDGSTS.E.BYPASS.128 [R35+0x8800], desc[UR14][R62.64] ;
        /*0930*/                   LDGSTS.E.BYPASS.128 [R35+0x9800], desc[UR14][R60.64] ;
        /*0940*/                   LDGSTS.E.BYPASS.128 [R35+0xa800], desc[UR14][R58.64] ;
        /*0950*/                   LDGSTS.E.BYPASS.128 [R35+0xb800], desc[UR14][R54.64] ;
        /*0960*/                   LDGDEPBAR ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0970*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0980*/                   LOP3.LUT R34, R11, 0x7, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0990*/                   IMAD.SHL.U32 R37, R34, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*09a0*/              @!PT LDS RZ, [RZ] ;
        /*09b0*/              @!PT LDS RZ, [RZ] ;
        /*09c0*/              @!PT LDS RZ, [RZ] ;
        /*09d0*/                   LDGSTS.E.BYPASS.128 [R2+0x4000], desc[UR14][R28.64+0x400] ;
        /*09e0*/                   LDGSTS.E.BYPASS.128 [R2+0x5000], desc[UR14][R30.64+0x400] ;
        /*09f0*/                   LDGSTS.E.BYPASS.128 [R2+0x6000], desc[UR14][R32.64+0x400], !PT ;
        /*0a00*/                   LDGSTS.E.BYPASS.128 [R2+0x7000], desc[UR14][R24.64+0x400], !PT ;
        /*0a10*/                   LDGSTS.E.BYPASS.128 [R8+0x4800], desc[UR14][R12.64+0x400] ;
        /*0a20*/                   LDGSTS.E.BYPASS.128 [R8+0x5800], desc[UR14][R16.64+0x400], !P1 ;
        /*0a30*/                   LDGSTS.E.BYPASS.128 [R8+0x6800], desc[UR14][R18.64+0x400], !PT ;
        /*0a40*/                   LDGSTS.E.BYPASS.128 [R8+0x7800], desc[UR14][R26.64+0x400], !PT ;
        /*0a50*/                   LDGDEPBAR ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0a60*/                   LDGSTS.E.BYPASS.128 [R5+0xc000], desc[UR14][R70.64+0x200] ;
        /*0a70*/                   LDGSTS.E.BYPASS.128 [R5+0xd000], desc[UR14][R68.64+0x200] ;
        /*0a80*/                   LDGSTS.E.BYPASS.128 [R5+0xe000], desc[UR14][R66.64+0x200] ;
        /*0a90*/                   LDGSTS.E.BYPASS.128 [R5+0xf000], desc[UR14][R64.64+0x200] ;
        /*0aa0*/                   LDGSTS.E.BYPASS.128 [R35+0xc800], desc[UR14][R62.64+0x200] ;
        /*0ab0*/                   LDGSTS.E.BYPASS.128 [R35+0xd800], desc[UR14][R60.64+0x200] ;
        /*0ac0*/                   LDGSTS.E.BYPASS.128 [R35+0xe800], desc[UR14][R58.64+0x200] ;
        /*0ad0*/                   LDGSTS.E.BYPASS.128 [R35+0xf800], desc[UR14][R54.64+0x200] ;
        /*0ae0*/                   LDGDEPBAR ;
        /*0af0*/                   IMAD R36, R6, 0x80, R37 ;
        /*0b00*/                   IMAD.SHL.U32 R6, R11.reuse, 0x100, RZ ;
        /*0b10*/                   IMAD.SHL.U32 R11, R11, 0x8, RZ ;
        /*0b20*/                   LOP3.LUT R7, R36, 0x30, R7, 0x78, !PT ;
        /*0b30*/                   LOP3.LUT R6, R6, 0x1c00, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0b40*/                   IMAD.MOV.U32 R12, RZ, RZ, 0x800 ;
        /*0b50*/                   IMAD.MOV.U32 R13, RZ, RZ, 0x0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0b60*/                   LOP3.LUT R6, R6, 0x78, R11, 0xf8, !PT ;
        /*0b70*/                   IMAD R7, R34, 0x200, R7 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0b80*/                   IADD3 R10, P0, PT, R10, UR6, RZ ;
        /*0b90*/                   IMAD.WIDE.U32 R72, R72, 0x2, R12.reuse ;
        /*0ba0*/                   CS2R R28, SRZ ;
        /*0bb0*/                   CS2R R30, SRZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0bc0*/                   LOP3.LUT R11, R6, 0x60, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0bd0*/                   IMAD.WIDE.U32 R78, R78, 0x2, R12 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0be0*/                   LOP3.LUT R8, R7, 0x40, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0bf0*/                   IMAD.WIDE.U32 R76, R76, 0x2, R12 ;
        /*0c00*/                   LEA.HI.X R9, R9, UR7, RZ, 0x4, P0 ;
        /*0c10*/                   IMAD.WIDE.U32 R74, R74, 0x2, R12 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0c20*/                   LOP3.LUT R13, R6.reuse, 0x20, RZ, 0x3c, !PT ;
        /*0c30*/                   LOP3.LUT R12, R6, 0x40, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0c40*/                   UMOV UR6, 0x1 ;
        /*0c50*/                   UMOV UR7, 0xffffffff ;
.L_x_0:
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0c60*/                   DEPBAR.LE SB0, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0c70*/                   UIADD3 UR7, UPT, UPT, UR7, 0x1, URZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0c80*/                   IMAD.MOV.U32 R52, RZ, RZ, 0x43 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0c90*/                   UIADD3 UR6, UPT, UPT, UR6, 0x1, URZ ;
        /*0ca0*/                   UISETP.GT.AND UP0, UPT, UR7, 0x1, UPT ;
        /*0cb0*/                   UISETP.GT.AND UP1, UPT, UR6, 0x1, UPT ;
        /*0cc0*/                   USEL UR7, UR7, URZ, !UP0 ;
        /*0cd0*/                   UIADD3 UR8, UP0, UPT, UR10, 0x200, URZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0ce0*/                   ULEA UR12, UR7, UR5, 0xe ;
        /*0cf0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*0d00*/                   UIADD3.X UR9, UPT, UPT, URZ, UR11, URZ, UP0, !UPT ;
        /*0d10*/                   UISETP.GE.U32.AND UP0, UPT, UR8, 0x500, UPT ;
        /*0d20*/                   USEL UR6, UR6, URZ, !UP1 ;
        /*0d30*/                   UISETP.GE.U32.AND.EX UP0, UPT, UR9, URZ, UPT, UP0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0d40*/                   LDSM.16.M88.4 R24, [R7+UR12+0x8000] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0d50*/                   LDS.64 R44, [R6+UR12] ;
        /*0d60*/                   LDS.64 R46, [R6+UR12+0x2000] ;
        /*0d70*/                   LDS.64 R32, [R13+UR12] ;
        /*0d80*/                   LDS.64 R34, [R13+UR12+0x2000] ;
        /*0d90*/                   LDS.64 R36, [R12+UR12] ;
        /*0da0*/                   LDS.64 R42, [R12+UR12+0x2000] ;
        /*0db0*/                   LDS.64 R40, [R11+UR12+0x2000] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0dc0*/                   PRMT R18, R25, 0x4140, R52 ;
        /*0dd0*/                   PRMT R16, R24, 0x4140, R52 ;
        /*0de0*/                   LOP3.LUT R39, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0df0*/                   LOP3.LUT R38, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0e00*/                   LOP3.LUT R17, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0e10*/                   IMAD.MOV.U32 R16, RZ, RZ, R44 ;
        /*0e20*/                   LOP3.LUT R18, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0e30*/                   PRMT R25, R25, 0x4342, R52 ;
        /*0e40*/                   HADD2.BF16_V2 R38, R38, -R17 ;
        /*0e50*/                   IMAD.MOV.U32 R17, RZ, RZ, R46 ;
        /*0e60*/                   HADD2.BF16_V2 R39, R39, -R18 ;
        /*0e70*/                   IMAD.MOV.U32 R18, RZ, RZ, R32 ;
        /*0e80*/                   PRMT R24, R24, 0x4342, R52 ;
        /*0e90*/                   IMAD.MOV.U32 R19, RZ, RZ, R34 ;
        /*0ea0*/                   IMAD.MOV.U32 R32, RZ, RZ, R36 ;
        // Apply BF16 tensor-core multiply with FP32 accumulation.
        /*0eb0*/                   HMMA.16816.F32.BF16 R28, R16, R38, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0ec0*/                   LDS.64 R38, [R11+UR12] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0ed0*/                   LOP3.LUT R18, R25.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0ee0*/                   IMAD.MOV.U32 R19, RZ, RZ, R35 ;
        /*0ef0*/                   LOP3.LUT R16, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0f00*/                   IMAD.MOV.U32 R35, RZ, RZ, R40 ;
        /*0f10*/                   LOP3.LUT R17, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0f20*/                   LOP3.LUT R25, R25, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0f30*/                   HADD2.BF16_V2 R24, R16, -R17 ;
        /*0f40*/                   IMAD.MOV.U32 R16, RZ, RZ, R45 ;
        /*0f50*/                   HADD2.BF16_V2 R25, R18, -R25 ;
        /*0f60*/                   IMAD.MOV.U32 R17, RZ, RZ, R47 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0f70*/                   LDS.64 R44, [R6+UR12+0x80] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0f80*/                   IMAD.MOV.U32 R18, RZ, RZ, R33 ;
        /*0f90*/                   IMAD.MOV.U32 R33, RZ, RZ, R42 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0fa0*/                   LDS.64 R46, [R6+UR12+0x2080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0fb0*/                   HMMA.16816.F32.BF16 R28, R16, R24, R28 ;
        /*0fc0*/                   PRMT R18, R27, 0x4140, R52 ;
        /*0fd0*/                   PRMT R16, R26, 0x4140, R52.reuse ;
        /*0fe0*/                   LOP3.LUT R25, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0ff0*/                   LOP3.LUT R24, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1000*/                   LOP3.LUT R17, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1010*/                   LOP3.LUT R18, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1020*/                   PRMT R26, R26, 0x4342, R52.reuse ;
        /*1030*/                   HADD2.BF16_V2 R24, R24, -R17 ;
        /*1040*/                   PRMT R27, R27, 0x4342, R52 ;
        /*1050*/                   HADD2.BF16_V2 R25, R25, -R18 ;
        /*1060*/                   LOP3.LUT R56, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1070*/                   LDSM.16.M88.4 R16, [R8+UR12+0x8000] ;
        /*1080*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*1090*/                   LOP3.LUT R57, R27, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*10a0*/                   HMMA.16816.F32.BF16 R28, R32, R24, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*10b0*/                   LDS.64 R32, [R13+UR12+0x80] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*10c0*/                   LOP3.LUT R25, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*10d0*/                   IMAD.MOV.U32 R26, RZ, RZ, R39 ;
        /*10e0*/                   LOP3.LUT R24, R27, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*10f0*/                   LDS.64 R34, [R13+UR12+0x2080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1100*/                   IMAD.MOV.U32 R27, RZ, RZ, R41 ;
        /*1110*/                   HADD2.BF16_V2 R56, R56, -R25 ;
        /*1120*/                   IMAD.MOV.U32 R25, RZ, RZ, R43 ;
        /*1130*/                   HADD2.BF16_V2 R57, R57, -R24 ;
        /*1140*/                   IMAD.MOV.U32 R24, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1150*/                   LDS.64 R42, [R12+UR12+0x2080] ;
        /*1160*/                   LDS.64 R36, [R12+UR12+0x80] ;
        /*1170*/                   LDS.64 R40, [R11+UR12+0x2080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1180*/                   HMMA.16816.F32.BF16 R28, R24, R56, R28 ;
        /*1190*/                   PRMT R26, R17, 0x4140, R52 ;
        /*11a0*/                   PRMT R24, R16, 0x4140, R52 ;
        /*11b0*/                   LOP3.LUT R39, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*11c0*/                   LOP3.LUT R38, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*11d0*/                   LOP3.LUT R25, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*11e0*/                   IMAD.MOV.U32 R24, RZ, RZ, R44 ;
        /*11f0*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1200*/                   PRMT R16, R16, 0x4342, R52 ;
        /*1210*/                   HADD2.BF16_V2 R38, R38, -R25 ;
        /*1220*/                   IMAD.MOV.U32 R25, RZ, RZ, R46 ;
        /*1230*/                   HADD2.BF16_V2 R39, R39, -R26 ;
        /*1240*/                   IMAD.MOV.U32 R26, RZ, RZ, R32 ;
        /*1250*/                   IMAD.MOV.U32 R27, RZ, RZ, R34 ;
        /*1260*/                   IMAD.MOV.U32 R32, RZ, RZ, R36 ;
        /*1270*/                   HMMA.16816.F32.BF16 R28, R24, R38, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1280*/                   LDS.64 R38, [R11+UR12+0x80] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1290*/                   PRMT R24, R17, 0x4342, R52 ;
        /*12a0*/                   IMAD.MOV.U32 R26, RZ, RZ, R33 ;
        /*12b0*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*12c0*/                   IMAD.MOV.U32 R27, RZ, RZ, R35 ;
        /*12d0*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*12e0*/                   IMAD.MOV.U32 R33, RZ, RZ, R42 ;
        /*12f0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1300*/                   IMAD.MOV.U32 R35, RZ, RZ, R40 ;
        /*1310*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1320*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*1330*/                   HADD2.BF16_V2 R17, R25, -R24 ;
        /*1340*/                   IMAD.MOV.U32 R24, RZ, RZ, R45 ;
        /*1350*/                   IMAD.MOV.U32 R25, RZ, RZ, R47 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1360*/                   LDS.64 R44, [R6+UR12+0x100] ;
        /*1370*/                   LDS.64 R46, [R6+UR12+0x2100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1380*/                   HMMA.16816.F32.BF16 R28, R24, R16, R28 ;
        /*1390*/                   PRMT R16, R18, 0x4140, R52 ;
        /*13a0*/                   PRMT R24, R19, 0x4140, R52.reuse ;
        /*13b0*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*13c0*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*13d0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*13e0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*13f0*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*1400*/                   PRMT R18, R18, 0x4342, R52 ;
        /*1410*/                   PRMT R19, R19, 0x4342, R52 ;
        /*1420*/                   HADD2.BF16_V2 R17, R25, -R24 ;
        /*1430*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*1440*/                   LDSM.16.M88.4 R24, [R7+UR12+0x8080] ;
        /*1450*/                   LOP3.LUT R56, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1460*/                   LOP3.LUT R57, R19, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1470*/                   HMMA.16816.F32.BF16 R28, R32, R16, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1480*/                   LDS.64 R32, [R13+UR12+0x100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1490*/                   LOP3.LUT R17, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*14a0*/                   IMAD.MOV.U32 R18, RZ, RZ, R39 ;
        /*14b0*/                   LOP3.LUT R16, R19, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*14c0*/                   LDS.64 R34, [R13+UR12+0x2100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*14d0*/                   IMAD.MOV.U32 R19, RZ, RZ, R41 ;
        /*14e0*/                   HADD2.BF16_V2 R56, R56, -R17 ;
        /*14f0*/                   IMAD.MOV.U32 R17, RZ, RZ, R43 ;
        /*1500*/                   HADD2.BF16_V2 R57, R57, -R16 ;
        /*1510*/                   IMAD.MOV.U32 R16, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1520*/                   LDS.64 R42, [R12+UR12+0x2100] ;
        /*1530*/                   LDS.64 R36, [R12+UR12+0x100] ;
        /*1540*/                   LDS.64 R40, [R11+UR12+0x2100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1550*/                   HMMA.16816.F32.BF16 R28, R16, R56, R28 ;
        /*1560*/                   PRMT R18, R25, 0x4140, R52 ;
        /*1570*/                   PRMT R16, R24, 0x4140, R52 ;
        /*1580*/                   LOP3.LUT R39, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1590*/                   LOP3.LUT R38, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*15a0*/                   LOP3.LUT R17, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*15b0*/                   IMAD.MOV.U32 R16, RZ, RZ, R44 ;
        /*15c0*/                   LOP3.LUT R18, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*15d0*/                   IMAD.MOV.U32 R19, RZ, RZ, R34 ;
        /*15e0*/                   PRMT R25, R25, 0x4342, R52 ;
        /*15f0*/                   HADD2.BF16_V2 R38, R38, -R17 ;
        /*1600*/                   IMAD.MOV.U32 R17, RZ, RZ, R46 ;
        /*1610*/                   HADD2.BF16_V2 R39, R39, -R18 ;
        /*1620*/                   IMAD.MOV.U32 R18, RZ, RZ, R32 ;
        /*1630*/                   PRMT R24, R24, 0x4342, R52 ;
        /*1640*/                   IMAD.MOV.U32 R32, RZ, RZ, R36 ;
        /*1650*/                   HMMA.16816.F32.BF16 R28, R16, R38, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1660*/                   LDS.64 R38, [R11+UR12+0x100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1670*/                   LOP3.LUT R18, R25.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1680*/                   IMAD.MOV.U32 R19, RZ, RZ, R35 ;
        /*1690*/                   LOP3.LUT R16, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*16a0*/                   IMAD.MOV.U32 R35, RZ, RZ, R40 ;
        /*16b0*/                   LOP3.LUT R17, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*16c0*/                   LOP3.LUT R25, R25, 0xff80ff80, RZ, 0xc0, !PT ;
        /*16d0*/                   HADD2.BF16_V2 R24, R16, -R17 ;
        /*16e0*/                   IMAD.MOV.U32 R16, RZ, RZ, R45 ;
        /*16f0*/                   HADD2.BF16_V2 R25, R18, -R25 ;
        /*1700*/                   IMAD.MOV.U32 R17, RZ, RZ, R47 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1710*/                   LDS.64 R44, [R6+UR12+0x180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1720*/                   IMAD.MOV.U32 R18, RZ, RZ, R33 ;
        /*1730*/                   IMAD.MOV.U32 R33, RZ, RZ, R42 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1740*/                   LDS.64 R46, [R6+UR12+0x2180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1750*/                   HMMA.16816.F32.BF16 R28, R16, R24, R28 ;
        /*1760*/                   PRMT R18, R27, 0x4140, R52 ;
        /*1770*/                   PRMT R16, R26, 0x4140, R52.reuse ;
        /*1780*/                   LOP3.LUT R25, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1790*/                   LOP3.LUT R24, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*17a0*/                   LOP3.LUT R17, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*17b0*/                   LOP3.LUT R18, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*17c0*/                   PRMT R26, R26, 0x4342, R52.reuse ;
        /*17d0*/                   HADD2.BF16_V2 R24, R24, -R17 ;
        /*17e0*/                   PRMT R27, R27, 0x4342, R52 ;
        /*17f0*/                   HADD2.BF16_V2 R25, R25, -R18 ;
        /*1800*/                   LOP3.LUT R56, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1810*/                   LDSM.16.M88.4 R16, [R8+UR12+0x8080] ;
        /*1820*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*1830*/                   LOP3.LUT R57, R27, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1840*/                   HMMA.16816.F32.BF16 R28, R32, R24, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1850*/                   LDS.64 R32, [R13+UR12+0x180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1860*/                   LOP3.LUT R25, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1870*/                   IMAD.MOV.U32 R26, RZ, RZ, R39 ;
        /*1880*/                   LOP3.LUT R24, R27, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1890*/                   LDS.64 R34, [R13+UR12+0x2180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*18a0*/                   IMAD.MOV.U32 R27, RZ, RZ, R41 ;
        /*18b0*/                   HADD2.BF16_V2 R56, R56, -R25 ;
        /*18c0*/                   IMAD.MOV.U32 R25, RZ, RZ, R43 ;
        /*18d0*/                   HADD2.BF16_V2 R57, R57, -R24 ;
        /*18e0*/                   IMAD.MOV.U32 R24, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*18f0*/                   LDS.64 R42, [R12+UR12+0x2180] ;
        /*1900*/                   LDS.64 R36, [R12+UR12+0x180] ;
        /*1910*/                   LDS.64 R40, [R11+UR12+0x2180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1920*/                   HMMA.16816.F32.BF16 R28, R24, R56, R28 ;
        /*1930*/                   PRMT R26, R17, 0x4140, R52 ;
        /*1940*/                   PRMT R24, R16, 0x4140, R52 ;
        /*1950*/                   LOP3.LUT R39, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1960*/                   LOP3.LUT R38, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1970*/                   LOP3.LUT R25, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1980*/                   IMAD.MOV.U32 R24, RZ, RZ, R44 ;
        /*1990*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*19a0*/                   PRMT R16, R16, 0x4342, R52 ;
        /*19b0*/                   HADD2.BF16_V2 R38, R38, -R25 ;
        /*19c0*/                   IMAD.MOV.U32 R25, RZ, RZ, R46 ;
        /*19d0*/                   HADD2.BF16_V2 R39, R39, -R26 ;
        /*19e0*/                   IMAD.MOV.U32 R26, RZ, RZ, R32 ;
        /*19f0*/                   IMAD.MOV.U32 R27, RZ, RZ, R34 ;
        /*1a00*/                   IMAD.MOV.U32 R32, RZ, RZ, R36 ;
        /*1a10*/                   HMMA.16816.F32.BF16 R28, R24, R38, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1a20*/                   LDS.64 R38, [R11+UR12+0x180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1a30*/                   PRMT R24, R17, 0x4342, R52 ;
        /*1a40*/                   IMAD.MOV.U32 R26, RZ, RZ, R33 ;
        /*1a50*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1a60*/                   IMAD.MOV.U32 R27, RZ, RZ, R35 ;
        /*1a70*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1a80*/                   IMAD.MOV.U32 R33, RZ, RZ, R42 ;
        /*1a90*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1aa0*/                   IMAD.MOV.U32 R35, RZ, RZ, R40 ;
        /*1ab0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ac0*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*1ad0*/                   HADD2.BF16_V2 R17, R25, -R24 ;
        /*1ae0*/                   IMAD.MOV.U32 R24, RZ, RZ, R45 ;
        /*1af0*/                   IMAD.MOV.U32 R25, RZ, RZ, R47 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1b00*/                   LDS.64 R44, [R6+UR12+0x2200] ;
        /*1b10*/                   LDS.64 R46, [R6+UR12+0x200] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1b20*/                   HMMA.16816.F32.BF16 R28, R24, R16, R28 ;
        /*1b30*/                   PRMT R16, R18, 0x4140, R52 ;
        /*1b40*/                   PRMT R24, R19, 0x4140, R52.reuse ;
        /*1b50*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1b60*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b70*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1b80*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b90*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*1ba0*/                   PRMT R18, R18, 0x4342, R52 ;
        /*1bb0*/                   PRMT R19, R19, 0x4342, R52 ;
        /*1bc0*/                   HADD2.BF16_V2 R17, R25, -R24 ;
        /*1bd0*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*1be0*/                   LDSM.16.M88.4 R24, [R7+UR12+0x8100] ;
        /*1bf0*/                   LOP3.LUT R56, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1c00*/                   LOP3.LUT R57, R19, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1c10*/                   HMMA.16816.F32.BF16 R28, R32, R16, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1c20*/                   LDS.64 R32, [R13+UR12+0x200] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1c30*/                   LOP3.LUT R17, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1c40*/                   IMAD.MOV.U32 R18, RZ, RZ, R39 ;
        /*1c50*/                   LOP3.LUT R16, R19, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1c60*/                   LDS.64 R34, [R13+UR12+0x2200] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1c70*/                   IMAD.MOV.U32 R19, RZ, RZ, R41 ;
        /*1c80*/                   HADD2.BF16_V2 R56, R56, -R17 ;
        /*1c90*/                   IMAD.MOV.U32 R17, RZ, RZ, R43 ;
        /*1ca0*/                   HADD2.BF16_V2 R57, R57, -R16 ;
        /*1cb0*/                   IMAD.MOV.U32 R16, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1cc0*/                   LDS.64 R42, [R12+UR12+0x2200] ;
        /*1cd0*/                   LDS.64 R36, [R12+UR12+0x200] ;
        /*1ce0*/                   LDS.64 R40, [R11+UR12+0x2200] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1cf0*/                   HMMA.16816.F32.BF16 R28, R16, R56, R28 ;
        /*1d00*/                   PRMT R18, R25, 0x4140, R52 ;
        /*1d10*/                   PRMT R16, R24, 0x4140, R52 ;
        /*1d20*/                   LOP3.LUT R39, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1d30*/                   LOP3.LUT R38, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1d40*/                   LOP3.LUT R17, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1d50*/                   IMAD.MOV.U32 R16, RZ, RZ, R46 ;
        /*1d60*/                   LOP3.LUT R18, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1d70*/                   IMAD.MOV.U32 R19, RZ, RZ, R34 ;
        /*1d80*/                   PRMT R25, R25, 0x4342, R52 ;
        /*1d90*/                   HADD2.BF16_V2 R38, R38, -R17 ;
        /*1da0*/                   IMAD.MOV.U32 R17, RZ, RZ, R44 ;
        /*1db0*/                   HADD2.BF16_V2 R39, R39, -R18 ;
        /*1dc0*/                   IMAD.MOV.U32 R18, RZ, RZ, R32 ;
        /*1dd0*/                   PRMT R24, R24, 0x4342, R52 ;
        /*1de0*/                   IMAD.MOV.U32 R32, RZ, RZ, R36 ;
        /*1df0*/                   HMMA.16816.F32.BF16 R28, R16, R38, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1e00*/                   LDS.64 R38, [R11+UR12+0x200] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1e10*/                   LOP3.LUT R18, R25.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1e20*/                   IMAD.MOV.U32 R19, RZ, RZ, R35 ;
        /*1e30*/                   LOP3.LUT R16, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1e40*/                   IMAD.MOV.U32 R35, RZ, RZ, R40 ;
        /*1e50*/                   LOP3.LUT R17, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1e60*/                   LOP3.LUT R25, R25, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1e70*/                   HADD2.BF16_V2 R24, R16, -R17 ;
        /*1e80*/                   IMAD.MOV.U32 R16, RZ, RZ, R47 ;
        /*1e90*/                   HADD2.BF16_V2 R25, R18, -R25 ;
        /*1ea0*/                   IMAD.MOV.U32 R17, RZ, RZ, R45 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1eb0*/                   LDS.64 R46, [R6+UR12+0x280] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1ec0*/                   IMAD.MOV.U32 R18, RZ, RZ, R33 ;
        /*1ed0*/                   IMAD.MOV.U32 R33, RZ, RZ, R42 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1ee0*/                   LDS.64 R44, [R6+UR12+0x2280] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1ef0*/                   HMMA.16816.F32.BF16 R28, R16, R24, R28 ;
        /*1f00*/                   PRMT R18, R27, 0x4140, R52 ;
        /*1f10*/                   PRMT R16, R26, 0x4140, R52.reuse ;
        /*1f20*/                   LOP3.LUT R25, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f30*/                   LOP3.LUT R24, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f40*/                   LOP3.LUT R17, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1f50*/                   LOP3.LUT R18, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1f60*/                   PRMT R26, R26, 0x4342, R52.reuse ;
        /*1f70*/                   HADD2.BF16_V2 R24, R24, -R17 ;
        /*1f80*/                   PRMT R27, R27, 0x4342, R52 ;
        /*1f90*/                   HADD2.BF16_V2 R25, R25, -R18 ;
        /*1fa0*/                   LOP3.LUT R56, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1fb0*/                   LDSM.16.M88.4 R16, [R8+UR12+0x8100] ;
        /*1fc0*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*1fd0*/                   LOP3.LUT R57, R27, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1fe0*/                   HMMA.16816.F32.BF16 R28, R32, R24, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1ff0*/                   LDS.64 R32, [R13+UR12+0x280] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2000*/                   LOP3.LUT R25, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2010*/                   IMAD.MOV.U32 R26, RZ, RZ, R39 ;
        /*2020*/                   LOP3.LUT R24, R27, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2030*/                   LDS.64 R34, [R13+UR12+0x2280] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2040*/                   IMAD.MOV.U32 R27, RZ, RZ, R41 ;
        /*2050*/                   HADD2.BF16_V2 R56, R56, -R25 ;
        /*2060*/                   IMAD.MOV.U32 R25, RZ, RZ, R43 ;
        /*2070*/                   HADD2.BF16_V2 R57, R57, -R24 ;
        /*2080*/                   IMAD.MOV.U32 R24, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2090*/                   LDS.64 R42, [R12+UR12+0x2280] ;
        /*20a0*/                   LDS.64 R36, [R12+UR12+0x280] ;
        /*20b0*/                   LDS.64 R40, [R11+UR12+0x2280] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*20c0*/                   HMMA.16816.F32.BF16 R28, R24, R56, R28 ;
        /*20d0*/                   PRMT R26, R17, 0x4140, R52 ;
        /*20e0*/                   PRMT R24, R16, 0x4140, R52 ;
        /*20f0*/                   LOP3.LUT R39, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2100*/                   LOP3.LUT R38, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2110*/                   LOP3.LUT R25, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2120*/                   IMAD.MOV.U32 R24, RZ, RZ, R46 ;
        /*2130*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2140*/                   PRMT R16, R16, 0x4342, R52 ;
        /*2150*/                   HADD2.BF16_V2 R38, R38, -R25 ;
        /*2160*/                   IMAD.MOV.U32 R25, RZ, RZ, R44 ;
        /*2170*/                   HADD2.BF16_V2 R39, R39, -R26 ;
        /*2180*/                   IMAD.MOV.U32 R26, RZ, RZ, R32 ;
        /*2190*/                   IMAD.MOV.U32 R27, RZ, RZ, R34 ;
        /*21a0*/                   IMAD.MOV.U32 R32, RZ, RZ, R36 ;
        /*21b0*/                   HMMA.16816.F32.BF16 R28, R24, R38, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*21c0*/                   LDS.64 R38, [R11+UR12+0x280] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*21d0*/                   PRMT R24, R17, 0x4342, R52 ;
        /*21e0*/                   IMAD.MOV.U32 R26, RZ, RZ, R33 ;
        /*21f0*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2200*/                   IMAD.MOV.U32 R27, RZ, RZ, R35 ;
        /*2210*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2220*/                   IMAD.MOV.U32 R33, RZ, RZ, R42 ;
        /*2230*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2240*/                   IMAD.MOV.U32 R35, RZ, RZ, R40 ;
        /*2250*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2260*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*2270*/                   HADD2.BF16_V2 R17, R25, -R24 ;
        /*2280*/                   IMAD.MOV.U32 R24, RZ, RZ, R47 ;
        /*2290*/                   IMAD.MOV.U32 R25, RZ, RZ, R45 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*22a0*/                   LDS.64 R46, [R6+UR12+0x300] ;
        /*22b0*/                   LDS.64 R44, [R6+UR12+0x2300] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*22c0*/                   HMMA.16816.F32.BF16 R28, R24, R16, R28 ;
        /*22d0*/                   PRMT R16, R18, 0x4140, R52 ;
        /*22e0*/                   PRMT R24, R19, 0x4140, R52.reuse ;
        /*22f0*/                   LOP3.LUT R17, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2300*/                   LOP3.LUT R16, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2310*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2320*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2330*/                   HADD2.BF16_V2 R16, R17, -R16 ;
        /*2340*/                   PRMT R18, R18, 0x4342, R52 ;
        /*2350*/                   PRMT R19, R19, 0x4342, R52 ;
        /*2360*/                   HADD2.BF16_V2 R17, R25, -R24 ;
        /*2370*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*2380*/                   LDSM.16.M88.4 R24, [R7+UR12+0x8180] ;
        /*2390*/                   LOP3.LUT R56, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*23a0*/                   LOP3.LUT R57, R19, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*23b0*/                   HMMA.16816.F32.BF16 R28, R32, R16, R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*23c0*/                   LDS.64 R32, [R13+UR12+0x300] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*23d0*/                   LOP3.LUT R17, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*23e0*/                   IMAD.MOV.U32 R18, RZ, RZ, R39 ;
        /*23f0*/                   LOP3.LUT R16, R19, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2400*/                   LDS.64 R34, [R13+UR12+0x2300] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2410*/                   IMAD.MOV.U32 R19, RZ, RZ, R41 ;
        /*2420*/                   HADD2.BF16_V2 R56, R56, -R17 ;
        /*2430*/                   IMAD.MOV.U32 R17, RZ, RZ, R43 ;
        /*2440*/                   HADD2.BF16_V2 R57, R57, -R16 ;
        /*2450*/                   IMAD.MOV.U32 R16, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2460*/                   LDS.64 R42, [R12+UR12+0x2300] ;
        /*2470*/                   LDS.64 R36, [R12+UR12+0x300] ;
        /*2480*/                   LDS.64 R40, [R11+UR12+0x2300] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2490*/                   HMMA.16816.F32.BF16 R16, R16, R56, R28 ;
        /*24a0*/                   PRMT R30, R25, 0x4140, R52 ;
        /*24b0*/                   PRMT R28, R24, 0x4140, R52 ;
        /*24c0*/                   LOP3.LUT R39, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*24d0*/                   LOP3.LUT R38, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*24e0*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*24f0*/                   IMAD.MOV.U32 R28, RZ, RZ, R46 ;
        /*2500*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2510*/                   IMAD.MOV.U32 R31, RZ, RZ, R34 ;
        /*2520*/                   PRMT R24, R24, 0x4342, R52 ;
        /*2530*/                   HADD2.BF16_V2 R38, R38, -R29 ;
        /*2540*/                   IMAD.MOV.U32 R29, RZ, RZ, R44 ;
        /*2550*/                   HADD2.BF16_V2 R39, R39, -R30 ;
        /*2560*/                   IMAD.MOV.U32 R30, RZ, RZ, R32 ;
        /*2570*/                   IMAD.MOV.U32 R32, RZ, RZ, R36 ;
        /*2580*/                   HMMA.16816.F32.BF16 R16, R28, R38, R16 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2590*/                   LDS.64 R38, [R11+UR12+0x300] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*25a0*/                   PRMT R28, R25, 0x4342, R52 ;
        /*25b0*/                   IMAD.MOV.U32 R30, RZ, RZ, R33 ;
        /*25c0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*25d0*/                   IMAD.MOV.U32 R31, RZ, RZ, R35 ;
        /*25e0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*25f0*/                   IMAD.MOV.U32 R33, RZ, RZ, R42 ;
        /*2600*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2610*/                   IMAD.MOV.U32 R35, RZ, RZ, R40 ;
        /*2620*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2630*/                   HADD2.BF16_V2 R24, R25, -R24 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 21
        /*2640*/                   IMAD.U32 R36, RZ, RZ, UR10 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2650*/                   IADD3 R42, P4, PT, R76, R10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2660*/                   HADD2.BF16_V2 R25, R29, -R28 ;
        /*2670*/                   IMAD.MOV.U32 R28, RZ, RZ, R47 ;
        /*2680*/                   IMAD.MOV.U32 R29, RZ, RZ, R45 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2690*/                   LDS.64 R46, [R6+UR12+0x2380] ;
        /*26a0*/                   LDS.64 R44, [R6+UR12+0x380] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*26b0*/                   HMMA.16816.F32.BF16 R16, R28, R24, R16 ;
        /*26c0*/                   PRMT R24, R26, 0x4140, R52 ;
        /*26d0*/                   PRMT R28, R27, 0x4140, R52.reuse ;
        /*26e0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*26f0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2700*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2710*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2720*/                   HADD2.BF16_V2 R24, R25, -R24 ;
        /*2730*/                   PRMT R26, R26, 0x4342, R52 ;
        /*2740*/                   PRMT R27, R27, 0x4342, R52 ;
        /*2750*/                   HADD2.BF16_V2 R25, R29, -R28 ;
        /*2760*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*2770*/                   LDSM.16.M88.4 R28, [R8+UR12+0x8180] ;
        /*2780*/                   LOP3.LUT R56, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2790*/                   LOP3.LUT R57, R27, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*27a0*/                   HMMA.16816.F32.BF16 R16, R32, R24, R16 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*27b0*/                   LDS.64 R32, [R13+UR12+0x380] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*27c0*/                   LOP3.LUT R25, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*27d0*/                   IMAD.MOV.U32 R26, RZ, RZ, R39 ;
        /*27e0*/                   LOP3.LUT R24, R27, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*27f0*/                   LDS.64 R34, [R13+UR12+0x2380] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2800*/                   IMAD.MOV.U32 R27, RZ, RZ, R41 ;
        /*2810*/                   HADD2.BF16_V2 R56, R56, -R25 ;
        /*2820*/                   IMAD.MOV.U32 R25, RZ, RZ, R43 ;
        /*2830*/                   HADD2.BF16_V2 R57, R57, -R24 ;
        /*2840*/                   IMAD.MOV.U32 R24, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2850*/                   IMAD.U32 R39, RZ, RZ, UR6 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2860*/                   IMAD.X R43, R77, 0x1, R9, P4 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2870*/                   HMMA.16816.F32.BF16 R16, R24, R56, R16 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 21
        /*2880*/                   IADD3 R27, P2, P3, R51, 0x600, R36 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2890*/                   IMAD R57, R39, 0x4000, R5 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*28a0*/                   ISETP.GE.U32.AND P0, PT, R27, 0x900, PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 21
        /*28b0*/                   IADD3.X R38, PT, PT, RZ, UR11, RZ, P2, P3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*28c0*/                   PLOP3.LUT P2, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*28d0*/                   UISETP.GE.U32.AND UP0, UPT, UR8, 0x700, UPT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*28e0*/                   ISETP.GE.U32.AND.EX P0, PT, R38, RZ, PT, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*28f0*/                   IADD3 R40, P3, PT, R72, R10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*2900*/                   UISETP.GE.U32.AND.EX UP0, UPT, UR9, URZ, UPT, UP0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2910*/                   PRMT R26, R29, 0x4140, R52 ;
        /*2920*/                   PRMT R24, R28, 0x4140, R52 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2930*/                   IMAD.X R41, R73, 0x1, R9, P3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2940*/                   LOP3.LUT R37, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2950*/                   LOP3.LUT R36, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2960*/                   LOP3.LUT R25, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2970*/                   IMAD.MOV.U32 R24, RZ, RZ, R44 ;
        /*2980*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2990*/                   IMAD.MOV.U32 R27, RZ, RZ, R34 ;
        /*29a0*/                   PRMT R28, R28, 0x4342, R52 ;
        /*29b0*/                   HADD2.BF16_V2 R36, R36, -R25 ;
        /*29c0*/                   IMAD.MOV.U32 R25, RZ, RZ, R46 ;
        /*29d0*/                   HADD2.BF16_V2 R37, R37, -R26 ;
        /*29e0*/                   IMAD.MOV.U32 R26, RZ, RZ, R32 ;
        /*29f0*/                   PRMT R32, R29, 0x4342, R52 ;
        /*2a00*/                   LOP3.LUT R29, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2a10*/                   LOP3.LUT R28, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2a20*/                   HMMA.16816.F32.BF16 R16, R24, R36, R16 ;
        /*2a30*/                   LOP3.LUT R24, R32.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2a40*/                   IMAD.MOV.U32 R26, RZ, RZ, R33 ;
        /*2a50*/                   LOP3.LUT R25, R32, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2a60*/                   HADD2.BF16_V2 R28, R29, -R28 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2a70*/                   SEL R38, RZ, 0x10, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2a80*/                   IMAD.MOV.U32 R27, RZ, RZ, R35 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2a90*/                   LDS.64 R36, [R12+UR12+0x2380] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2aa0*/                   HADD2.BF16_V2 R29, R24, -R25 ;
        /*2ab0*/                   IMAD.MOV.U32 R24, RZ, RZ, R45 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2ac0*/                   SEL R32, R38, RZ, !P2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2ad0*/                   IMAD.MOV.U32 R25, RZ, RZ, R47 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2ae0*/                   LDS.64 R34, [R11+UR12+0x2380] ;
        /*2af0*/                   IMAD R47, R39, 0x4000, R2 ;
        /*2b00*/                   ISETP.NE.U32.AND P0, PT, R32, RZ, PT ;
        /*2b10*/                   LDS.64 R32, [R11+UR12+0x380] ;
        /*2b20*/                   SEL R38, R38, RZ, !P1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2b30*/                   PRMT R39, R30, 0x4342, R52 ;
        /*2b40*/                   HMMA.16816.F32.BF16 R16, R24, R28, R16 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2b50*/                   LDS.64 R28, [R12+UR12+0x380] ;
        /*2b60*/                   ULEA UR12, UR6, UR5, 0xe ;
        /*2b70*/                   SEL R38, R38, RZ, !P2 ;
        /*2b80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2b90*/                   IADD3 R53, PT, PT, R3, UR12, RZ ;
        /*2ba0*/              @!PT LDS RZ, [RZ] ;
        /*2bb0*/              @!PT LDS RZ, [RZ] ;
        /*2bc0*/              @!PT LDS RZ, [RZ] ;
        /*2bd0*/                   LDGSTS.E.BYPASS.128 [R47], desc[UR14][R40.64], P0 ;
        /*2be0*/                   LDGSTS.E.BYPASS.128 [R47+0x1000], desc[UR14][R42.64], P0 ;
        /*2bf0*/                   IMAD.MOV.U32 R40, RZ, RZ, R10 ;
        /*2c00*/                   IMAD.MOV.U32 R41, RZ, RZ, R9 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2c10*/                   IMAD.U32 R43, RZ, RZ, UR10 ;
        /*2c20*/                   IMAD.WIDE.U32 R24, R49, 0x2, R40 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2c30*/                   IADD3 R26, P3, PT, R24, 0x1000, RZ ;
        /*2c40*/                   IMAD.X R27, RZ, RZ, R25, P3 ;
        /*2c50*/                   IMAD.WIDE.U32 R24, R15, 0x2, R40 ;
        /*2c60*/                   LDGSTS.E.BYPASS.128 [R47+0x2000], desc[UR14][R26.64+-0x800], !PT ;
        /*2c70*/                   IADD3 R24, P3, PT, R24, 0x1000, RZ ;
        /*2c80*/                   IMAD.X R25, RZ, RZ, R25, P3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2c90*/                   IADD3 R44, P3, PT, R74, R10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2ca0*/                   LDGSTS.E.BYPASS.128 [R47+0x3000], desc[UR14][R24.64+-0x800], !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2cb0*/                   IMAD.X R45, R75, 0x1, R9, P3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2cc0*/                   ISETP.NE.U32.AND P3, PT, R38, RZ, PT ;
        /*2cd0*/                   IMAD.WIDE.U32 R26, R48, 0x2, R40 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2ce0*/                   PRMT R38, R30, 0x4140, R52 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2cf0*/                   LDGSTS.E.BYPASS.128 [R53+0x800], desc[UR14][R44.64], P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2d00*/                   IADD3 R42, P0, PT, R78, R10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2d10*/                   LOP3.LUT R30, R38, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2d20*/                   IADD3 R24, P4, P5, R50, 0x600, R43 ;
        /*2d30*/                   IMAD.X R43, R79, 0x1, R9, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2d40*/                   ISETP.GE.U32.AND P0, PT, R24, 0x900, PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2d50*/                   IADD3.X R24, PT, PT, RZ, UR11, RZ, P4, P5 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2d60*/                   LDGSTS.E.BYPASS.128 [R53+0x1800], desc[UR14][R42.64], P3 ;
        /*2d70*/                   IADD3 R46, P3, PT, R26, 0x1000, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2d80*/                   ISETP.GE.U32.AND.EX P0, PT, R24, RZ, PT, P0 ;
        /*2d90*/                   IMAD.WIDE.U32 R24, R14, 0x2, R40 ;
        /*2da0*/                   SEL R26, RZ, 0x10, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2db0*/                   IMAD.X R47, RZ, RZ, R27, P3 ;
        /*2dc0*/                   IADD3 R44, P0, PT, R24, 0x1000, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2dd0*/                   SEL R26, R26, RZ, !P2 ;
        /*2de0*/                   IADD3 R42, P2, PT, R70, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2df0*/                   IMAD.X R45, RZ, RZ, R25, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2e00*/                   ISETP.NE.U32.AND P0, PT, R26, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2e10*/                   LDGSTS.E.BYPASS.128 [R53+0x2800], desc[UR14][R46.64+-0x800], !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2e20*/                   IADD3 R26, P3, PT, R68, UR10, RZ ;
        /*2e30*/                   IADD3.X R43, PT, PT, R71, UR11, RZ, P2, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2e40*/                   LDGSTS.E.BYPASS.128 [R53+0x3800], desc[UR14][R44.64+-0x800], !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2e50*/                   IADD3.X R27, PT, PT, R69, UR11, RZ, P3, !PT ;
        /*2e60*/                   IADD3 R24, P2, PT, R66, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2e70*/                   LDGDEPBAR ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2e80*/                   IADD3 R40, P3, PT, R64, UR10, RZ ;
        /*2e90*/                   IADD3.X R25, PT, PT, R67, UR11, RZ, P2, !PT ;
        /*2ea0*/                   LDGSTS.E.BYPASS.128 [R57+0x8000], desc[UR14][R42.64+0x600], P0 ;
        /*2eb0*/                   IADD3.X R41, PT, PT, R65, UR11, RZ, P3, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2ec0*/                   PRMT R44, R31.reuse, 0x4140, R52.reuse ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2ed0*/                   LDGSTS.E.BYPASS.128 [R57+0x9000], desc[UR14][R26.64+0x600], P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2ee0*/                   PRMT R52, R31, 0x4342, R52 ;
        /*2ef0*/                   LOP3.LUT R31, R38, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2f00*/                   LDGSTS.E.BYPASS.128 [R57+0xa000], desc[UR14][R24.64+0x600], P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2f10*/                   LOP3.LUT R38, R44, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2f20*/                   IADD3 R42, P3, PT, R60, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2f30*/                   HADD2.BF16_V2 R30, R30, -R31 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2f40*/                   LDGSTS.E.BYPASS.128 [R57+0xb000], desc[UR14][R40.64+0x600], P0 ;
        /*2f50*/                   IADD3.X R43, PT, PT, R61, UR11, RZ, P3, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2f60*/                   IMAD.MOV.U32 R26, RZ, RZ, R32 ;
        /*2f70*/                   LOP3.LUT R27, R44, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2f80*/                   IADD3 R44, P2, PT, R62, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2f90*/                   IMAD.MOV.U32 R24, RZ, RZ, R28 ;
        /*2fa0*/                   HADD2.BF16_V2 R31, R38, -R27 ;
        /*2fb0*/                   IMAD.MOV.U32 R25, RZ, RZ, R36 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2fc0*/                   IADD3.X R45, PT, PT, R63, UR11, RZ, P2, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2fd0*/                   IMAD.MOV.U32 R27, RZ, RZ, R34 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2fe0*/                   IADD3 R40, P2, PT, R58, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2ff0*/                   IMAD.MOV.U32 R28, RZ, RZ, R29 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*3000*/                   IADD3 R38, PT, PT, R4, UR12, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*3010*/                   IMAD.MOV.U32 R29, RZ, RZ, R37 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*3020*/                   IADD3.X R41, PT, PT, R59, UR11, RZ, P2, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*3030*/                   HMMA.16816.F32.BF16 R16, R24, R30, R16 ;
        /*3040*/                   LOP3.LUT R24, R39.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*3050*/                   IMAD.MOV.U32 R30, RZ, RZ, R33 ;
        /*3060*/                   LOP3.LUT R25, R52.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*3070*/                   IMAD.MOV.U32 R31, RZ, RZ, R35 ;
        /*3080*/                   LOP3.LUT R39, R39, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*3090*/                   LDGSTS.E.BYPASS.128 [R38+0x8800], desc[UR14][R44.64+0x600], P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*30a0*/                   LOP3.LUT R52, R52, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*30b0*/                   IADD3 R26, P2, PT, R54, UR10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*30c0*/                   HADD2.BF16_V2 R24, R24, -R39 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*30d0*/                   LDGSTS.E.BYPASS.128 [R38+0x9800], desc[UR14][R42.64+0x600], P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*30e0*/                   HADD2.BF16_V2 R25, R25, -R52 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*30f0*/                   IADD3.X R27, PT, PT, R55, UR11, RZ, P2, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*3100*/                   UMOV UR10, UR8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*3110*/                   LDGSTS.E.BYPASS.128 [R38+0xa800], desc[UR14][R40.64+0x600], P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*3120*/                   UMOV UR11, UR9 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*3130*/                   LDGSTS.E.BYPASS.128 [R38+0xb800], desc[UR14][R26.64+0x600], P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*3140*/                   HMMA.16816.F32.BF16 R28, R28, R24, R16 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*3150*/                   IADD3 R10, P0, PT, R10, 0x400, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*3160*/                   LDGDEPBAR ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*3170*/                   IMAD.X R9, RZ, RZ, R9, P0 ;
        /*3180*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3190*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*31a0*/                   LDCU.64 UR6, c[0x0][0x390] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 20
        /*31b0*/                   DEPBAR.LE SB0, 0x0 ;
        /*31c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*31d0*/                   LEA R2, P0, R20, UR6, 0x2 ;
        /*31e0*/                   LEA R4, P1, R22, UR6, 0x2 ;
        /*31f0*/                   LEA.HI.X R3, R20, UR7, R21, 0x2, P0 ;
        /*3200*/                   LEA.HI.X R5, R22, UR7, R23, 0x2, P1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*3210*/                   S2R R15, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3220*/                   LDCU.64 UR6, c[0x0][0x3a8] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        // Gather scales from the same full-vocabulary rows.
        /*3230*/                   LDG.E R7, desc[UR14][R2.64] ;
        /*3240*/                   LDG.E R4, desc[UR14][R4.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*3250*/                   LOP3.LUT R6, R15, 0x1, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3260*/                   SHF.R.U32.HI R9, RZ, 0x3, R15.reuse ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*3270*/                   SHF.R.S32.HI R11, RZ, 0x4, R15 ;
        /*3280*/                   IMAD.MOV R6, RZ, RZ, -R6 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3290*/                   SGXT.U32 R5, R9, 0x4 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*32a0*/                   LOP3.LUT R10, R15, 0x7, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*32b0*/                   LOP3.LUT R2, R6, 0x240, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*32c0*/                   IMAD R0, R0, 0x7, R5 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*32d0*/                   SGXT R6, R11, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*32e0*/                   IMAD.SHL.U32 R13, R10, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*32f0*/                   LOP3.LUT R9, R2, 0x6c, R15.reuse, 0x78, !PT ;
        /*3300*/                   IMAD.U32 R2, R0.reuse, 0x10000, RZ ;
        /*3310*/                   SHF.R.U32.HI R8, RZ, 0x1, R15 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3320*/                   IMAD.SHL.U32 R0, R0, 0x8000, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*3330*/                   LOP3.LUT R11, R9, 0x120, R6, 0x78, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*3340*/                   IMAD.SHL.U32 R6, R15, 0x8, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*3350*/                   LEA R3, R10, UR4, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3360*/                   IMAD.HI R0, R0, 0x2, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*3370*/                   LOP3.LUT R13, R13, 0xc, R8, 0xf8, !PT ;
        /*3380*/                   LOP3.LUT R6, R6, 0x10, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3390*/                   IMAD.SHL.U32 R9, R3.reuse, 0x2, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*33a0*/                   ISETP.GE.AND P0, PT, R3.reuse, 0x8000, PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*33b0*/                   IMAD.HI R3, R3, 0x2, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*33c0*/                   IADD3 R6, PT, PT, R11, UR5, R6 ;
        /*33d0*/                   SHF.R.S32.HI R8, RZ, 0x5, R15 ;
        /*33e0*/                   ISETP.LT.U32.AND P0, PT, R5, 0x7, !P0 ;
        /*33f0*/                   SGXT R8, R8, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*3400*/                   LOP3.LUT R15, R15, 0x40, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*3410*/                   LOP3.LUT R8, R13, 0x120, R8, 0x78, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3420*/                   IADD3 R2, P1, P2, R9, UR6, R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*3430*/                   IMAD R8, R15, 0x2, R8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3440*/                   IADD3.X R3, PT, PT, R3, UR7, R0, P1, P2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*3450*/                   LOP3.LUT R9, R8, 0x40, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*3460*/                   FMUL R28, R28, R7.reuse ;
        /*3470*/                   FMUL R7, R30, R7 ;
        /*3480*/                   FMUL R29, R29, R4.reuse ;
        /*3490*/                   FMUL R4, R31, R4 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*34a0*/                   F2FP.BF16.F32.PACK_AB R29, R29, R28 ;
        /*34b0*/                   F2FP.BF16.F32.PACK_AB R7, R4, R7 ;
        /*34c0*/                   STS [R6], R29 ;
        /*34d0*/                   STS [R6+0x80], R7 ;
        /*34e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*34f0*/              @!P0 EXIT ;
        /*3500*/                   LDS R8, [R8+UR5] ;
        /*3510*/                   LDS R9, [R9+UR5+0x200] ;
        // Write the result in shortlist-column order for this request.
        /*3520*/                   STG.E.64 desc[UR14][R2.64], R8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*3530*/                   EXIT ;
.L_x_1:
        /*3540*/                   BRA `(.L_x_1);
        /*3550*/                   NOP;
        /*3560*/                   NOP;
        /*3570*/                   NOP;
        /*3580*/                   NOP;
        /*3590*/                   NOP;
        /*35a0*/                   NOP;
        /*35b0*/                   NOP;
        /*35c0*/                   NOP;
        /*35d0*/                   NOP;
        /*35e0*/                   NOP;
        /*35f0*/                   NOP;
.L_x_2:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
