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
// This folded-head specialization has one active row in the 16-row MMA tile and includes the bias
// path.
//
// 32768 selected rows per slot, steps 1, width 256. Grid (512, requests).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): X=*bfloat16, W=*int8, SCALE=*float32,
// BIAS=*bfloat16, IDS=*int64, SLOTS=*int64, OUT=*bfloat16, N=32768, K=256, M=1, BN=64, BK=256,
// HAS_BIAS=True
// Source SHA-256: fa50261788a65ccfde9d0f747192ddd99a3c03912a382bca2e5a6b27993cd6e3
// Cubin SHA-256:  529d91db738a4171351230b8f356dd4bce737eacc2a2198d37839ef0eefec9d1

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._indexed_q8         --------------------------
	.section	.text._indexed_q8,"ax",@progbits
	.align	128
        .global         _indexed_q8
        .type           _indexed_q8,@function
        .size           _indexed_q8,(.L_x_1 - _indexed_q8)
        .other          _indexed_q8,@"STO_CUDA_ENTRY STV_DEFAULT"
_indexed_q8:
.text._indexed_q8:
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 12
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 14
        /*0010*/                   S2UR UR7, SR_CTAID.Y ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 16
        /*0020*/                   LDCU.128 UR12, c[0x0][0x3a0] ;
        /*0030*/                   LDCU.64 UR8, c[0x0][0x358] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0040*/                   S2R R0, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0050*/                   CS2R R18, SRZ ;
        /*0060*/                   CS2R R20, SRZ ;
        /*0070*/                   CS2R R24, SRZ ;
        /*0080*/                   CS2R R10, SRZ ;
        /*0090*/                   CS2R R22, SRZ ;
        /*00a0*/                   CS2R R8, SRZ ;
        /*00b0*/                   CS2R R12, SRZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*00c0*/                   LDCU.64 UR10, c[0x0][0x380] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 16
        /*00d0*/                   ULEA UR4, UP0, UR7, UR14, 0x3 ;
        /*00e0*/                   ULEA.HI.X UR5, UR7, UR15, URZ, 0x3, UP0 ;
        /*00f0*/                   IMAD.U32 R6, RZ, RZ, UR4 ;
        /*0100*/                   IMAD.U32 R7, RZ, RZ, UR5 ;
        // Load the persistent slot for this request.
        /*0110*/                   LDG.E.64 R2, desc[UR8][R6.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0120*/                   S2UR UR4, SR_CTAID.X ;
        /*0130*/                   SHF.R.U32.HI R4, RZ, 0x4, R0 ;
        /*0140*/                   SGXT.U32 R4, R4, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0150*/                   CS2R R6, SRZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0160*/                   USHF.L.U32 UR4, UR4, 0x6, URZ ;
        /*0170*/                   LOP3.LUT R5, R4, UR4, RZ, 0xfc, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0180*/                   ISETP.GE.AND P0, PT, R5, 0x8000, PT ;
        /*0190*/                   LEA R16, P1, R2, UR12, 0x12 ;
        /*01a0*/                   LEA.HI.X R3, R2, UR13, R3, 0x12, P1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*01b0*/                   LDCU.64 UR12, c[0x0][0x388] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*01c0*/                   LEA R4, P1, R5, R16, 0x3 ;
        /*01d0*/                   LEA.HI.X.SX32 R5, R5, R3, 0x3, P1 ;
        // Gather shortlist IDs from a packed row. Both the row pitch and column stride matter for views.
        /*01e0*/              @!P0 LDG.E.64 R6, desc[UR8][R4.64] ;
        /*01f0*/              @!P0 LDG.E.64 R18, desc[UR8][R4.64+0x40] ;
        /*0200*/              @!P0 LDG.E.64 R20, desc[UR8][R4.64+0x80] ;
        /*0210*/              @!P0 LDG.E.64 R24, desc[UR8][R4.64+0x100] ;
        /*0220*/              @!P0 LDG.E.64 R10, desc[UR8][R4.64+0x180] ;
        /*0230*/              @!P0 LDG.E.64 R22, desc[UR8][R4.64+0xc0] ;
        /*0240*/              @!P0 LDG.E.64 R8, desc[UR8][R4.64+0x1c0] ;
        /*0250*/              @!P0 LDG.E.64 R12, desc[UR8][R4.64+0x140] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0260*/                   SHF.R.U32.HI R2, RZ, 0x5, R0 ;
        /*0270*/                   SGXT.U32 R2, R2, 0x2 ;
        /*0280*/                   IADD3 R2, PT, PT, R2, UR7, RZ ;
        /*0290*/                   LEA R14, P0, R2.reuse, UR10, 0x9 ;
        /*02a0*/                   IMAD.SHL.U32 R15, R2, 0x100, RZ ;
        /*02b0*/                   IMAD.SHL.U32 R2, R0, 0x8, RZ ;
        /*02c0*/                   LEA.HI.X R15, R15, UR11, RZ, 0x1, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*02d0*/                   LOP3.LUT R53, R0, 0xf, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*02e0*/                   CS2R R4, SRZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*02f0*/                   LOP3.LUT R17, R2, 0xf8, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0300*/                   IMAD.SHL.U32 R50, R0.reuse, 0x2, RZ ;
        /*0310*/                   LOP3.LUT R2, R0.reuse, 0x60, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0320*/                   S2UR UR6, SR_CgaCtaId ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0330*/                   LOP3.LUT R54, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*0340*/                   IMAD.WIDE.U32 R14, R17, 0x2, R14 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0350*/                   UMOV UR5, 0x400 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*0360*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0370*/                   LEA R27, P0, R6, UR12, 0x8 ;
        /*0380*/                   LEA R29, P1, R18, UR12, 0x8 ;
        /*0390*/                   LEA.HI.X R26, R6, UR13, R7, 0x8, P0 ;
        /*03a0*/                   LEA R33, P0, R20, UR12, 0x8 ;
        /*03b0*/                   LEA.HI.X R19, R18, UR13, R19, 0x8, P1 ;
        /*03c0*/                   LEA R41, P2, R24, UR12, 0x8 ;
        /*03d0*/                   LEA.HI.X R18, R20, UR13, R21, 0x8, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*03e0*/                   ISETP.NE.U32.AND P0, PT, R2, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*03f0*/                   LEA.HI.X R24, R24, UR13, R25, 0x8, P2 ;
        /*0400*/                   IMAD.SHL.U32 R20, R53, 0x10, RZ ;
        /*0410*/                   LEA R17, P2, R10, UR12, 0x8 ;
        /*0420*/                   LEA R37, P1, R22, UR12, 0x8 ;
        /*0430*/                   LEA R21, P3, R8, UR12, 0x8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0440*/                   CS2R R6, SRZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0450*/                   LEA.HI.X R11, R10, UR13, R11, 0x8, P2 ;
        /*0460*/                   LEA.HI.X R22, R22, UR13, R23, 0x8, P1 ;
        /*0470*/                   LEA.HI.X R10, R8, UR13, R9, 0x8, P3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0480*/              @!P0 LDG.E.128 R4, desc[UR8][R14.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0490*/                   LEA R45, P1, R12, UR12, 0x8 ;
        /*04a0*/                   IADD3 R8, P6, PT, R20, R27, RZ ;
        /*04b0*/                   LEA.HI.X R13, R12, UR13, R13, 0x8, P1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*04c0*/                   IMAD.SHL.U32 R51, R54, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*04d0*/                   IADD3 R28, P5, PT, R20.reuse, R29, RZ ;
        /*04e0*/                   IMAD.X R9, RZ, RZ, R26, P6 ;
        /*04f0*/                   IADD3 R32, P4, PT, R20.reuse, R33, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0500*/                   ULEA UR5, UR6, UR5, 0x18 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0510*/                   IADD3 R36, P3, PT, R20.reuse, R37, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*0520*/                   LDCU.128 UR12, c[0x0][0x390] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*0530*/                   IADD3 R40, P2, PT, R20, R41, RZ ;
        /*0540*/                   IADD3 R44, P1, PT, R20.reuse, R45, RZ ;
        /*0550*/                   IADD3 R12, P0, PT, R20.reuse, R17, RZ ;
        /*0560*/                   IADD3 R20, P6, PT, R20, R21, RZ ;
        /*0570*/                   IMAD.X R45, RZ, RZ, R13, P1 ;
        /*0580*/                   IMAD.X R29, RZ, RZ, R19, P5 ;
        /*0590*/                   IMAD.X R33, RZ, RZ, R18, P4 ;
        /*05a0*/                   IMAD.X R37, RZ, RZ, R22, P3 ;
        // Fetch quantized weights using the selected vocabulary row.
        /*05b0*/                   LDG.E.128 R44, desc[UR8][R44.64] ;
        /*05c0*/                   IMAD.X R41, RZ, RZ, R24, P2 ;
        /*05d0*/                   IMAD.X R13, RZ, RZ, R11, P0 ;
        /*05e0*/                   LDG.E.128 R28, desc[UR8][R28.64] ;
        /*05f0*/                   IMAD.X R21, RZ, RZ, R10, P6 ;
        /*0600*/                   LDG.E.128 R8, desc[UR8][R8.64] ;
        /*0610*/                   LDG.E.128 R32, desc[UR8][R32.64] ;
        /*0620*/                   LDG.E.128 R36, desc[UR8][R36.64] ;
        /*0630*/                   LDG.E.128 R40, desc[UR8][R40.64] ;
        /*0640*/                   LDG.E.128 R12, desc[UR8][R12.64] ;
        /*0650*/                   LDG.E.128 R20, desc[UR8][R20.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*0660*/                   LOP3.LUT R17, R50, 0x6, RZ, 0xc0, !PT ;
        /*0670*/                   LEA.HI R17, R2, R17, RZ, 0x1e ;
        /*0680*/                   IADD3 R17, PT, PT, R17, UR4, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 17
        /*0690*/                   ISETP.GE.AND P0, PT, R17.reuse, 0x8000, PT ;
        /*06a0*/                   LEA R48, P1, R17.reuse, R16, 0x3 ;
        /*06b0*/                   CS2R R24, SRZ ;
        /*06c0*/                   CS2R R26, SRZ ;
        /*06d0*/                   LEA.HI.X.SX32 R49, R17, R3, 0x3, P1 ;
        /*06e0*/                   CS2R R16, SRZ ;
        /*06f0*/                   CS2R R18, SRZ ;
        /*0700*/              @!P0 LDG.E.128 R24, desc[UR8][R48.64] ;
        /*0710*/              @!P0 LDG.E.128 R16, desc[UR8][R48.64+0x100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0720*/                   IMAD.SHL.U32 R3, R0, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0730*/                   LOP3.LUT R51, R51, 0x30, R50, 0x78, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0740*/                   LOP3.LUT R3, R3, 0x7f0, RZ, 0xc0, !PT ;
        /*0750*/                   LOP3.LUT R50, R3.reuse, 0x60, R0.reuse, 0x78, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0760*/                   LOP3.LUT R3, R3, 0x70, R0, 0x78, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0770*/                   STS.128 [R50+UR5+0x4800], RZ ;
        /*0780*/                   STS.128 [R50+UR5+0x5000], RZ ;
        /*0790*/                   STS.128 [R50+UR5+0x5800], RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*07a0*/                   IMAD R51, R2, 0x40, R51 ;
        /*07b0*/                   IMAD R57, R54, 0x100, R51 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*07c0*/                   IMAD.SHL.U32 R2, R0, 0x80, RZ ;
        /*07d0*/                   LOP3.LUT R2, R2, 0xe00, RZ, 0xc0, !PT ;
        /*07e0*/                   IMAD R53, R53, 0x8, R2 ;
        /*07f0*/                   LOP3.LUT R52, R53.reuse, 0x20, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0800*/                   IMAD.MOV.U32 R2, RZ, RZ, 0x43 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0810*/                   LOP3.LUT R55, R53, 0x60, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0820*/                   LOP3.LUT R56, R57, 0x40, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0830*/                   STS.128 [R50+UR5+0x4000], R4 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0840*/                   STS.128 [R3+UR5+0x2800], R44 ;
        /*0850*/                   STS.128 [R3+UR5+0x800], R28 ;
        /*0860*/                   STS.128 [R3+UR5], R8 ;
        /*0870*/                   STS.128 [R3+UR5+0x1000], R32 ;
        /*0880*/                   STS.128 [R3+UR5+0x1800], R36 ;
        /*0890*/                   STS.128 [R3+UR5+0x2000], R40 ;
        /*08a0*/                   STS.128 [R3+UR5+0x3000], R12 ;
        /*08b0*/                   STS.128 [R3+UR5+0x3800], R20 ;
        /*08c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*08d0*/                   LDSM.16.M88.4 R8, [R57+UR5] ;
        /*08e0*/                   LDSM.16.M88.4 R4, [R57+UR5+0x2000] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*08f0*/                   LDS.64 R32, [R53+UR5+0x4000] ;
        /*0900*/                   LDS.64 R28, [R53+UR5+0x5000] ;
        /*0910*/                   LDS.64 R12, [R52+UR5+0x4000] ;
        /*0920*/                   LDS.64 R30, [R52+UR5+0x5000] ;
        /*0930*/                   LDS.64 R46, [R55+UR5+0x5000] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0940*/                   PRMT R3, R8, 0x4140, R2 ;
        /*0950*/                   LOP3.LUT R14, R3.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0960*/                   LOP3.LUT R3, R3, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0970*/                   HADD2.BF16_V2 R40, R14, -R3 ;
        /*0980*/                   PRMT R14, R5, 0x4140, R2.reuse ;
        /*0990*/                   PRMT R3, R4, 0x4140, R2.reuse ;
        /*09a0*/                   LOP3.LUT R35, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*09b0*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*09c0*/                   PRMT R15, R9, 0x4140, R2.reuse ;
        /*09d0*/                   LOP3.LUT R34, R3, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*09e0*/                   HADD2.BF16_V2 R35, R35, -R14 ;
        /*09f0*/                   PRMT R8, R8, 0x4342, R2 ;
        /*0a00*/                   LOP3.LUT R3, R3, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0a10*/                   PRMT R14, R9, 0x4342, R2 ;
        /*0a20*/                   LOP3.LUT R41, R15.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0a30*/                   LOP3.LUT R20, R15, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0a40*/                   LOP3.LUT R9, R8.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0a50*/                   HADD2.BF16_V2 R34, R34, -R3 ;
        /*0a60*/                   LOP3.LUT R8, R8, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0a70*/                   LOP3.LUT R15, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0a80*/                   LOP3.LUT R14, R14, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0a90*/                   LOP3.LUT R3, R53, 0x40, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0aa0*/                   HADD2.BF16_V2 R8, R9, -R8 ;
        /*0ab0*/                   IMAD.MOV.U32 R21, RZ, RZ, R28 ;
        /*0ac0*/                   HADD2.BF16_V2 R41, R41, -R20 ;
        /*0ad0*/                   IMAD.MOV.U32 R20, RZ, RZ, R32 ;
        /*0ae0*/                   HADD2.BF16_V2 R9, R15, -R14 ;
        /*0af0*/                   IMAD.MOV.U32 R22, RZ, RZ, R12 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0b00*/                   LDS.64 R44, [R3+UR5+0x4000] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0b10*/                   IMAD.MOV.U32 R23, RZ, RZ, R30 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0b20*/                   LDS.64 R48, [R3+UR5+0x5000] ;
        /*0b30*/                   LDS.64 R14, [R55+UR5+0x4000] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        // Apply BF16 tensor-core multiply with FP32 accumulation.
        /*0b40*/                   HMMA.16816.F32.BF16 R40, R20, R40, RZ ;
        /*0b50*/                   PRMT R4, R4, 0x4342, R2 ;
        /*0b60*/                   IMAD.MOV.U32 R28, RZ, RZ, R33 ;
        /*0b70*/                   IMAD.MOV.U32 R30, RZ, RZ, R13 ;
        /*0b80*/                   HMMA.16816.F32.BF16 R20, R20, R34, RZ ;
        /*0b90*/                   PRMT R12, R5, 0x4342, R2 ;
        /*0ba0*/                   LOP3.LUT R5, R4.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0bb0*/                   LOP3.LUT R4, R4, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0bc0*/                   LOP3.LUT R32, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0bd0*/                   LOP3.LUT R35, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0be0*/                   HMMA.16816.F32.BF16 R40, R28.reuse, R8, R40 ;
        /*0bf0*/                   PRMT R8, R10, 0x4140, R2.reuse ;
        /*0c00*/                   HADD2.BF16_V2 R4, R5, -R4 ;
        /*0c10*/                   PRMT R12, R11, 0x4140, R2.reuse ;
        /*0c20*/                   HADD2.BF16_V2 R5, R32, -R35 ;
        /*0c30*/                   LOP3.LUT R9, R8.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0c40*/                   LDSM.16.M88.4 R32, [R56+UR5] ;
        /*0c50*/                   LOP3.LUT R8, R8, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0c60*/                   LOP3.LUT R13, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0c70*/                   LOP3.LUT R12, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0c80*/                   HMMA.16816.F32.BF16 R20, R28, R4, R20 ;
        /*0c90*/                   HADD2.BF16_V2 R8, R9, -R8 ;
        /*0ca0*/                   PRMT R4, R6, 0x4140, R2 ;
        /*0cb0*/                   IMAD.MOV.U32 R28, RZ, RZ, R44 ;
        /*0cc0*/                   HADD2.BF16_V2 R9, R13, -R12 ;
        /*0cd0*/                   IMAD.MOV.U32 R29, RZ, RZ, R48 ;
        /*0ce0*/                   IMAD.MOV.U32 R30, RZ, RZ, R14 ;
        /*0cf0*/                   IMAD.MOV.U32 R31, RZ, RZ, R46 ;
        /*0d00*/                   PRMT R12, R7, 0x4140, R2.reuse ;
        /*0d10*/                   LOP3.LUT R5, R4, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0d20*/                   PRMT R13, R10, 0x4342, R2 ;
        /*0d30*/                   LOP3.LUT R4, R4, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0d40*/                   HMMA.16816.F32.BF16 R40, R28, R8, R40 ;
        /*0d50*/                   LOP3.LUT R36, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0d60*/                   LOP3.LUT R37, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0d70*/                   LOP3.LUT R50, R13.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0d80*/                   LOP3.LUT R29, R13, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0d90*/                   HADD2.BF16_V2 R4, R5, -R4 ;
        /*0da0*/                   PRMT R12, R11, 0x4342, R2 ;
        /*0db0*/                   HADD2.BF16_V2 R5, R36, -R37 ;
        /*0dc0*/                   IMAD.MOV.U32 R8, RZ, RZ, R44 ;
        /*0dd0*/                   IMAD.MOV.U32 R9, RZ, RZ, R48 ;
        /*0de0*/                   IMAD.MOV.U32 R10, RZ, RZ, R14 ;
        /*0df0*/                   IMAD.MOV.U32 R11, RZ, RZ, R46 ;
        /*0e00*/                   HADD2.BF16_V2 R50, R50, -R29 ;
        /*0e10*/                   LDSM.16.M88.4 R28, [R56+UR5+0x2000] ;
        /*0e20*/                   LOP3.LUT R51, R12, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0e30*/                   LOP3.LUT R14, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0e40*/                   HMMA.16816.F32.BF16 R20, R8, R4, R20 ;
        /*0e50*/                   PRMT R12, R6, 0x4342, R2.reuse ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0e60*/                   LDS.64 R4, [R53+UR5+0x4080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0e70*/                   PRMT R13, R7, 0x4342, R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*0e80*/                   LDS.64 R6, [R53+UR5+0x5080] ;
        /*0e90*/                   LDS.64 R8, [R52+UR5+0x4080] ;
        /*0ea0*/                   LDS.64 R10, [R52+UR5+0x5080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*0eb0*/                   HADD2.BF16_V2 R51, R51, -R14 ;
        /*0ec0*/                   IMAD.MOV.U32 R36, RZ, RZ, R45 ;
        /*0ed0*/                   IMAD.MOV.U32 R37, RZ, RZ, R49 ;
        /*0ee0*/                   IMAD.MOV.U32 R38, RZ, RZ, R15 ;
        /*0ef0*/                   IMAD.MOV.U32 R39, RZ, RZ, R47 ;
        /*0f00*/                   LOP3.LUT R14, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0f10*/                   LOP3.LUT R59, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0f20*/                   LOP3.LUT R44, R13.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0f30*/                   LOP3.LUT R13, R13, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0f40*/                   HMMA.16816.F32.BF16 R36, R36, R50, R40 ;
        /*0f50*/                   PRMT R46, R33, 0x4140, R2.reuse ;
        /*0f60*/                   HADD2.BF16_V2 R12, R14, -R59 ;
        /*0f70*/                   PRMT R14, R32, 0x4140, R2 ;
        /*0f80*/                   HADD2.BF16_V2 R13, R44, -R13 ;
        /*0f90*/                   IMAD.MOV.U32 R40, RZ, RZ, R45 ;
        /*0fa0*/                   LOP3.LUT R45, R46.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*0fb0*/                   IMAD.MOV.U32 R41, RZ, RZ, R49 ;
        /*0fc0*/                   IMAD.MOV.U32 R42, RZ, RZ, R15 ;
        /*0fd0*/                   IMAD.MOV.U32 R43, RZ, RZ, R47 ;
        /*0fe0*/                   LOP3.LUT R46, R46, 0xff80ff80, RZ, 0xc0, !PT ;
        /*0ff0*/                   LOP3.LUT R44, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1000*/                   LOP3.LUT R15, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1010*/                   PRMT R47, R29, 0x4140, R2 ;
        /*1020*/                   HADD2.BF16_V2 R45, R45, -R46 ;
        /*1030*/                   HMMA.16816.F32.BF16 R20, R40, R12, R20 ;
        /*1040*/                   HADD2.BF16_V2 R44, R44, -R15 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*1050*/                   LEA R42, P0, R24.reuse, UR12, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1060*/                   IMAD.MOV.U32 R12, RZ, RZ, R4 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*1070*/                   LEA R46, P2, R24, UR14, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1080*/                   IMAD.MOV.U32 R13, RZ, RZ, R6 ;
        /*1090*/                   LOP3.LUT R48, R47.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*10a0*/                   IMAD.MOV.U32 R14, RZ, RZ, R8 ;
        /*10b0*/                   LOP3.LUT R49, R47, 0xff80ff80, RZ, 0xc0, !PT ;
        /*10c0*/                   IMAD.MOV.U32 R15, RZ, RZ, R10 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*10d0*/                   LEA R62, P1, R26, UR12, 0x2 ;
        /*10e0*/                   LEA.HI.X R43, R24.reuse, UR13, R25.reuse, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*10f0*/                   LEA.HI.X R47, R24, UR15, R25, 0x1, P2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1100*/                   HADD2.BF16_V2 R25, R48, -R49 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*1110*/                   LEA.HI.X R63, R26, UR13, R27, 0x2, P1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*1120*/                   LEA R48, P1, R16.reuse, UR14, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1130*/                   HMMA.16816.F32.BF16 R36, R12, R44, R36 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*1140*/                   LEA R44, P0, R16.reuse, UR12, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*1150*/                   LDG.E.U16 R46, desc[UR8][R46.64] ;
        /*1160*/                   LEA.HI.X R49, R16, UR15, R17, 0x1, P1 ;
        /*1170*/                   LEA R58, P3, R26, UR14, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        // Gather scales from the same full-vocabulary rows.
        /*1180*/                   LDG.E R43, desc[UR8][R42.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*1190*/                   LEA R60, P1, R18, UR14, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*11a0*/                   LEA.HI.X R45, R16, UR13, R17, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*11b0*/                   LDG.E.U16 R48, desc[UR8][R48.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*11c0*/                   PRMT R40, R28, 0x4140, R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*11d0*/                   LEA.HI.X R59, R26, UR15, R27, 0x1, P3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*11e0*/                   LDS.64 R16, [R3+UR5+0x5080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*11f0*/                   LEA R50, P0, R18, UR12, 0x2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*1200*/                   LEA.HI.X R61, R18, UR15, R19.reuse, 0x1, P1 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*1210*/                   LDG.E R45, desc[UR8][R44.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1220*/                   LOP3.LUT R41, R40.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1230*/                   LOP3.LUT R40, R40, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*1240*/                   LDG.E.U16 R47, desc[UR8][R60.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*1250*/                   LEA.HI.X R51, R18, UR13, R19, 0x2, P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1260*/                   PRMT R32, R32, 0x4342, R2.reuse ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*1270*/                   LDG.E R42, desc[UR8][R62.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*1280*/                   LDG.E.U16 R44, desc[UR8][R58.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1290*/                   HADD2.BF16_V2 R24, R41, -R40 ;
        /*12a0*/                   PRMT R33, R33, 0x4342, R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 26
        /*12b0*/                   LDG.E R50, desc[UR8][R50.64] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*12c0*/                   LOP3.LUT R40, R32.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*12d0*/                   LOP3.LUT R27, R32, 0xff80ff80, RZ, 0xc0, !PT ;
        /*12e0*/                   HMMA.16816.F32.BF16 R20, R12, R24, R20 ;
        /*12f0*/                   LOP3.LUT R41, R33.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1300*/                   LDS.64 R24, [R55+UR5+0x4080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1310*/                   LOP3.LUT R4, R33, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1320*/                   HADD2.BF16_V2 R40, R40, -R27 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1330*/                   LDS.64 R32, [R3+UR5+0x4080] ;
        /*1340*/                   LDS.64 R26, [R55+UR5+0x5080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1350*/                   PRMT R28, R28, 0x4342, R2 ;
        /*1360*/                   PRMT R65, R29, 0x4342, R2.reuse ;
        /*1370*/                   HADD2.BF16_V2 R41, R41, -R4 ;
        /*1380*/                   LOP3.LUT R4, R28.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1390*/                   LOP3.LUT R29, R28, 0xff80ff80, RZ, 0xc0, !PT ;
        /*13a0*/                   LOP3.LUT R6, R65.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*13b0*/                   LOP3.LUT R65, R65, 0xff80ff80, RZ, 0xc0, !PT ;
        /*13c0*/                   HADD2.BF16_V2 R18, R4, -R29 ;
        /*13d0*/                   IMAD.MOV.U32 R12, RZ, RZ, R5.reuse ;
        /*13e0*/                   PRMT R10, R35, 0x4140, R2 ;
        /*13f0*/                   IMAD.MOV.U32 R4, RZ, RZ, R5 ;
        /*1400*/                   HADD2.BF16_V2 R19, R6, -R65 ;
        /*1410*/                   IMAD.MOV.U32 R13, RZ, RZ, R7.reuse ;
        /*1420*/                   PRMT R8, R34, 0x4140, R2 ;
        /*1430*/                   IMAD.MOV.U32 R5, RZ, RZ, R7 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1440*/                   LDS.64 R28, [R53+UR5+0x4100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1450*/                   IMAD.MOV.U32 R6, RZ, RZ, R9 ;
        /*1460*/                   IMAD.MOV.U32 R7, RZ, RZ, R11 ;
        /*1470*/                   IMAD.MOV.U32 R14, RZ, RZ, R9 ;
        /*1480*/                   IMAD.MOV.U32 R15, RZ, RZ, R11 ;
        /*1490*/                   HMMA.16816.F32.BF16 R20, R4, R18, R20 ;
        /*14a0*/                   PRMT R6, R31, 0x4140, R2.reuse ;
        /*14b0*/                   PRMT R4, R30, 0x4140, R2 ;
        /*14c0*/                   HMMA.16816.F32.BF16 R36, R12, R40, R36 ;
        /*14d0*/                   LOP3.LUT R15, R6, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*14e0*/                   LOP3.LUT R14, R4.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*14f0*/                   LOP3.LUT R5, R4, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1500*/                   LOP3.LUT R6, R6, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1510*/                   LOP3.LUT R13, R10, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1520*/                   LOP3.LUT R12, R8, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1530*/                   LOP3.LUT R9, R8, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1540*/                   LOP3.LUT R10, R10, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1550*/                   HADD2.BF16_V2 R14, R14, -R5 ;
        /*1560*/                   HADD2.BF16_V2 R15, R15, -R6 ;
        /*1570*/                   LDSM.16.M88.4 R4, [R57+UR5+0x80] ;
        /*1580*/                   HADD2.BF16_V2 R12, R12, -R9 ;
        /*1590*/                   IMAD.MOV.U32 R8, RZ, RZ, R32 ;
        /*15a0*/                   HADD2.BF16_V2 R13, R13, -R10 ;
        /*15b0*/                   IMAD.MOV.U32 R9, RZ, RZ, R16 ;
        /*15c0*/                   IMAD.MOV.U32 R10, RZ, RZ, R24 ;
        /*15d0*/                   IMAD.MOV.U32 R11, RZ, RZ, R26 ;
        /*15e0*/                   PRMT R16, R34, 0x4342, R2.reuse ;
        /*15f0*/                   PRMT R18, R35, 0x4342, R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1600*/                   LDS.64 R34, [R53+UR5+0x5100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1610*/                   HMMA.16816.F32.BF16 R36, R8.reuse, R12, R36 ;
        /*1620*/                   HMMA.16816.F32.BF16 R20, R8, R14, R20 ;
        /*1630*/                   LDSM.16.M88.4 R12, [R57+UR5+0x2080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1640*/                   LDS.64 R8, [R52+UR5+0x4100] ;
        /*1650*/                   LDS.64 R10, [R52+UR5+0x5100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1660*/                   LOP3.LUT R41, R18, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1670*/                   LOP3.LUT R40, R16.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1680*/                   LOP3.LUT R19, R16, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1690*/                   LOP3.LUT R18, R18, 0xff80ff80, RZ, 0xc0, !PT ;
        /*16a0*/                   PRMT R30, R30, 0x4342, R2.reuse ;
        /*16b0*/                   HADD2.BF16_V2 R40, R40, -R19 ;
        /*16c0*/                   PRMT R26, R31, 0x4342, R2 ;
        /*16d0*/                   HADD2.BF16_V2 R41, R41, -R18 ;
        /*16e0*/                   IMAD.MOV.U32 R16, RZ, RZ, R33 ;
        /*16f0*/                   LOP3.LUT R24, R30.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1700*/                   IMAD.MOV.U32 R18, RZ, RZ, R25 ;
        /*1710*/                   LOP3.LUT R31, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1720*/                   IMAD.MOV.U32 R19, RZ, RZ, R27 ;
        /*1730*/                   LOP3.LUT R32, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1740*/                   LOP3.LUT R49, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1750*/                   HADD2.BF16_V2 R30, R24, -R31 ;
        /*1760*/                   PRMT R24, R4, 0x4140, R2.reuse ;
        /*1770*/                   HMMA.16816.F32.BF16 R36, R16, R40, R36 ;
        /*1780*/                   PRMT R26, R5, 0x4140, R2 ;
        /*1790*/                   HADD2.BF16_V2 R31, R32, -R49 ;
        /*17a0*/                   LOP3.LUT R25, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*17b0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*17c0*/                   LOP3.LUT R27, R26, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*17d0*/                   LOP3.LUT R26, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*17e0*/                   HMMA.16816.F32.BF16 R16, R16, R30, R20 ;
        /*17f0*/                   HADD2.BF16_V2 R24, R25, -R24 ;
        /*1800*/                   PRMT R30, R13, 0x4140, R2.reuse ;
        /*1810*/                   HADD2.BF16_V2 R25, R27, -R26 ;
        /*1820*/                   PRMT R4, R4, 0x4342, R2.reuse ;
        /*1830*/                   PRMT R26, R12, 0x4140, R2 ;
        /*1840*/                   IMAD.MOV.U32 R20, RZ, RZ, R28 ;
        /*1850*/                   LOP3.LUT R41, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1860*/                   IMAD.MOV.U32 R21, RZ, RZ, R34 ;
        /*1870*/                   IMAD.MOV.U32 R22, RZ, RZ, R8 ;
        /*1880*/                   IMAD.MOV.U32 R23, RZ, RZ, R10 ;
        /*1890*/                   LOP3.LUT R32, R4.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*18a0*/                   LOP3.LUT R27, R4, 0xff80ff80, RZ, 0xc0, !PT ;
        /*18b0*/                   LOP3.LUT R40, R26.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*18c0*/                   LOP3.LUT R31, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*18d0*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*18e0*/                   PRMT R5, R5, 0x4342, R2.reuse ;
        /*18f0*/                   HADD2.BF16_V2 R32, R32, -R27 ;
        /*1900*/                   HMMA.16816.F32.BF16 R36, R20.reuse, R24, R36 ;
        /*1910*/                   HADD2.BF16_V2 R40, R40, -R31 ;
        /*1920*/                   LOP3.LUT R33, R5.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1930*/                   HADD2.BF16_V2 R41, R41, -R30 ;
        /*1940*/                   LOP3.LUT R8, R5, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1950*/                   LDS.64 R24, [R3+UR5+0x5100] ;
        /*1960*/                   LDS.64 R4, [R3+UR5+0x4100] ;
        /*1970*/                   LDS.64 R26, [R55+UR5+0x4100] ;
        /*1980*/                   LDS.64 R30, [R55+UR5+0x5100] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1990*/                   HMMA.16816.F32.BF16 R16, R20, R40, R16 ;
        /*19a0*/                   PRMT R12, R12, 0x4342, R2 ;
        /*19b0*/                   PRMT R10, R13, 0x4342, R2.reuse ;
        /*19c0*/                   HADD2.BF16_V2 R33, R33, -R8 ;
        /*19d0*/                   LOP3.LUT R8, R12.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*19e0*/                   LOP3.LUT R13, R12, 0xff80ff80, RZ, 0xc0, !PT ;
        /*19f0*/                   LOP3.LUT R28, R10.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1a00*/                   LOP3.LUT R41, R10, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1a10*/                   HADD2.BF16_V2 R12, R8, -R13 ;
        /*1a20*/                   PRMT R10, R7, 0x4140, R2 ;
        /*1a30*/                   IMAD.MOV.U32 R20, RZ, RZ, R29 ;
        /*1a40*/                   IMAD.MOV.U32 R21, RZ, RZ, R35 ;
        /*1a50*/                   HADD2.BF16_V2 R13, R28, -R41 ;
        /*1a60*/                   IMAD.MOV.U32 R22, RZ, RZ, R9 ;
        /*1a70*/                   IMAD.MOV.U32 R23, RZ, RZ, R11 ;
        /*1a80*/                   LOP3.LUT R29, R10.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1a90*/                   LDS.64 R34, [R52+UR5+0x5180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1aa0*/                   LOP3.LUT R10, R10, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ab0*/                   PRMT R8, R6, 0x4140, R2 ;
        /*1ac0*/                   HMMA.16816.F32.BF16 R36, R20.reuse, R32, R36 ;
        /*1ad0*/                   HADD2.BF16_V2 R29, R29, -R10 ;
        /*1ae0*/                   LOP3.LUT R28, R8.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1af0*/                   LDS.64 R32, [R53+UR5+0x5180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1b00*/                   LOP3.LUT R9, R8, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b10*/                   PRMT R10, R15, 0x4140, R2.reuse ;
        /*1b20*/                   HMMA.16816.F32.BF16 R16, R20, R12, R16 ;
        /*1b30*/                   PRMT R8, R14, 0x4140, R2 ;
        /*1b40*/                   HADD2.BF16_V2 R28, R28, -R9 ;
        /*1b50*/                   LOP3.LUT R13, R10, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1b60*/                   LOP3.LUT R12, R8.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1b70*/                   LOP3.LUT R9, R8, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b80*/                   LOP3.LUT R10, R10, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1b90*/                   IMAD.MOV.U32 R20, RZ, RZ, R4 ;
        /*1ba0*/                   HADD2.BF16_V2 R12, R12, -R9 ;
        /*1bb0*/                   IMAD.MOV.U32 R21, RZ, RZ, R24 ;
        /*1bc0*/                   HADD2.BF16_V2 R13, R13, -R10 ;
        /*1bd0*/                   IMAD.MOV.U32 R22, RZ, RZ, R26 ;
        /*1be0*/                   LDSM.16.M88.4 R8, [R56+UR5+0x80] ;
        /*1bf0*/                   IMAD.MOV.U32 R23, RZ, RZ, R30 ;
        /*1c00*/                   PRMT R4, R6, 0x4342, R2.reuse ;
        /*1c10*/                   PRMT R24, R7, 0x4342, R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1c20*/                   LDS.64 R6, [R53+UR5+0x4180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1c30*/                   HMMA.16816.F32.BF16 R36, R20.reuse, R28, R36 ;
        /*1c40*/                   HMMA.16816.F32.BF16 R16, R20, R12, R16 ;
        /*1c50*/                   LDSM.16.M88.4 R20, [R56+UR5+0x2080] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1c60*/                   LDS.64 R12, [R52+UR5+0x4180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1c70*/                   LOP3.LUT R40, R4, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1c80*/                   LOP3.LUT R29, R4, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1c90*/                   LOP3.LUT R41, R24.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1ca0*/                   LOP3.LUT R24, R24, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1cb0*/                   HADD2.BF16_V2 R40, R40, -R29 ;
        /*1cc0*/                   PRMT R14, R14, 0x4342, R2.reuse ;
        /*1cd0*/                   IMAD.MOV.U32 R28, RZ, RZ, R5 ;
        /*1ce0*/                   PRMT R26, R15, 0x4342, R2 ;
        /*1cf0*/                   HADD2.BF16_V2 R41, R41, -R24 ;
        /*1d00*/                   IMAD.MOV.U32 R29, RZ, RZ, R25 ;
        /*1d10*/                   IMAD.MOV.U32 R30, RZ, RZ, R27.reuse ;
        /*1d20*/                   LOP3.LUT R4, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1d30*/                   LOP3.LUT R15, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1d40*/                   LOP3.LUT R24, R26.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1d50*/                   LOP3.LUT R49, R26, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1d60*/                   HMMA.16816.F32.BF16 R36, R28, R40, R36 ;
        /*1d70*/                   HADD2.BF16_V2 R14, R4, -R15 ;
        /*1d80*/                   PRMT R4, R8, 0x4140, R2 ;
        /*1d90*/                   IMAD.MOV.U32 R26, RZ, RZ, R27 ;
        /*1da0*/                   HADD2.BF16_V2 R15, R24, -R49 ;
        /*1db0*/                   PRMT R29, R9, 0x4140, R2.reuse ;
        /*1dc0*/                   IMAD.MOV.U32 R24, RZ, RZ, R5 ;
        /*1dd0*/                   IMAD.MOV.U32 R27, RZ, RZ, R31 ;
        /*1de0*/                   LOP3.LUT R28, R4.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1df0*/                   LOP3.LUT R5, R4, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1e00*/                   LOP3.LUT R4, R29.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1e10*/                   LOP3.LUT R29, R29, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1e20*/                   HMMA.16816.F32.BF16 R16, R24, R14, R16 ;
        /*1e30*/                   PRMT R8, R8, 0x4342, R2 ;
        /*1e40*/                   PRMT R30, R21, 0x4140, R2.reuse ;
        /*1e50*/                   PRMT R14, R20, 0x4140, R2 ;
        /*1e60*/                   HADD2.BF16_V2 R28, R28, -R5 ;
        /*1e70*/                   IMAD.MOV.U32 R24, RZ, RZ, R6 ;
        /*1e80*/                   HADD2.BF16_V2 R29, R4, -R29 ;
        /*1e90*/                   IMAD.MOV.U32 R25, RZ, RZ, R32 ;
        /*1ea0*/                   LOP3.LUT R4, R8.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1eb0*/                   IMAD.MOV.U32 R26, RZ, RZ, R12 ;
        /*1ec0*/                   LOP3.LUT R5, R8, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1ed0*/                   IMAD.MOV.U32 R27, RZ, RZ, R34 ;
        /*1ee0*/                   LOP3.LUT R41, R30, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1ef0*/                   LOP3.LUT R40, R14.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f00*/                   LOP3.LUT R15, R14, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1f10*/                   LOP3.LUT R30, R30, 0xff80ff80, RZ, 0xc0, !PT ;
        /*1f20*/                   PRMT R9, R9, 0x4342, R2.reuse ;
        /*1f30*/                   HADD2.BF16_V2 R4, R4, -R5 ;
        /*1f40*/                   HMMA.16816.F32.BF16 R36, R24.reuse, R28, R36 ;
        /*1f50*/                   HADD2.BF16_V2 R40, R40, -R15 ;
        /*1f60*/                   LOP3.LUT R5, R9.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*1f70*/                   HADD2.BF16_V2 R41, R41, -R30 ;
        /*1f80*/                   LOP3.LUT R6, R9, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*1f90*/                   LDS.64 R14, [R3+UR5+0x5180] ;
        /*1fa0*/                   LDS.64 R8, [R3+UR5+0x4180] ;
        /*1fb0*/                   LDS.64 R28, [R55+UR5+0x4180] ;
        /*1fc0*/                   LDS.64 R30, [R55+UR5+0x5180] ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*1fd0*/                   HMMA.16816.F32.BF16 R16, R24, R40, R16 ;
        /*1fe0*/                   PRMT R20, R20, 0x4342, R2 ;
        /*1ff0*/                   PRMT R21, R21, 0x4342, R2.reuse ;
        /*2000*/                   HADD2.BF16_V2 R5, R5, -R6 ;
        /*2010*/                   LOP3.LUT R3, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2020*/                   IMAD.MOV.U32 R32, RZ, RZ, R7 ;
        /*2030*/                   LOP3.LUT R20, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2040*/                   IMAD.MOV.U32 R34, RZ, RZ, R13 ;
        /*2050*/                   LOP3.LUT R6, R21.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2060*/                   LOP3.LUT R21, R21, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2070*/                   HADD2.BF16_V2 R20, R3, -R20 ;
        /*2080*/                   PRMT R3, R10, 0x4140, R2 ;
        /*2090*/                   HMMA.16816.F32.BF16 R36, R32.reuse, R4, R36 ;
        /*20a0*/                   HADD2.BF16_V2 R21, R6, -R21 ;
        /*20b0*/                   PRMT R4, R11, 0x4140, R2 ;
        /*20c0*/                   LOP3.LUT R12, R3.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*20d0*/                   LOP3.LUT R5, R3, 0xff80ff80, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*20e0*/                   S2R R3, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*20f0*/                   LOP3.LUT R13, R4.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2100*/                   HMMA.16816.F32.BF16 R16, R32, R20, R16 ;
        /*2110*/                   LOP3.LUT R4, R4, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2120*/                   PRMT R20, R22, 0x4140, R2.reuse ;
        /*2130*/                   PRMT R21, R23, 0x4140, R2 ;
        /*2140*/                   HADD2.BF16_V2 R12, R12, -R5 ;
        /*2150*/                   IMAD.MOV.U32 R5, RZ, RZ, R14 ;
        /*2160*/                   HADD2.BF16_V2 R13, R13, -R4 ;
        /*2170*/                   IMAD.MOV.U32 R4, RZ, RZ, R8 ;
        /*2180*/                   LOP3.LUT R24, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2190*/                   IMAD.MOV.U32 R6, RZ, RZ, R28 ;
        /*21a0*/                   LOP3.LUT R25, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*21b0*/                   IMAD.MOV.U32 R7, RZ, RZ, R30 ;
        /*21c0*/                   LOP3.LUT R26, R21, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*21d0*/                   LOP3.LUT R27, R21, 0xff80ff80, RZ, 0xc0, !PT ;
        /*21e0*/                   PRMT R20, R10, 0x4342, R2.reuse ;
        /*21f0*/                   HADD2.BF16_V2 R10, R24, -R25 ;
        /*2200*/                   PRMT R21, R11, 0x4342, R2 ;
        /*2210*/                   HADD2.BF16_V2 R11, R26, -R27 ;
        /*2220*/                   HMMA.16816.F32.BF16 R36, R4, R12, R36 ;
        /*2230*/                   LOP3.LUT R12, R20.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2240*/                   LOP3.LUT R13, R20, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2250*/                   LOP3.LUT R8, R21, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2260*/                   LOP3.LUT R21, R21, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2270*/                   PRMT R22, R22, 0x4342, R2.reuse ;
        /*2280*/                   HMMA.16816.F32.BF16 R4, R4, R10, R16 ;
        /*2290*/                   PRMT R2, R23, 0x4342, R2 ;
        /*22a0*/                   HADD2.BF16_V2 R12, R12, -R13 ;
        /*22b0*/                   HADD2.BF16_V2 R13, R8, -R21 ;
        /*22c0*/                   LOP3.LUT R21, R2.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*22d0*/                   LOP3.LUT R2, R2, 0xff80ff80, RZ, 0xc0, !PT ;
        /*22e0*/                   IMAD.MOV.U32 R16, RZ, RZ, R9 ;
        /*22f0*/                   LOP3.LUT R20, R22.reuse, 0xff7fff7f, RZ, 0xc0, !PT ;
        /*2300*/                   IMAD.MOV.U32 R17, RZ, RZ, R15 ;
        /*2310*/                   LOP3.LUT R11, R22, 0xff80ff80, RZ, 0xc0, !PT ;
        /*2320*/                   IMAD.MOV.U32 R18, RZ, RZ, R29 ;
        /*2330*/                   IMAD.MOV.U32 R19, RZ, RZ, R31 ;
        /*2340*/                   HADD2.BF16_V2 R21, R21, -R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*2350*/                   LOP3.LUT R2, R3.reuse, 0xf, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2360*/                   IMAD.SHL.U32 R14, R3, 0x4, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2370*/                   HADD2.BF16_V2 R20, R20, -R11 ;
        /*2380*/                   IMAD.MOV.U32 R8, RZ, RZ, R9 ;
        /*2390*/                   IMAD.MOV.U32 R9, RZ, RZ, R15 ;
        /*23a0*/                   HMMA.16816.F32.BF16 R36, R16, R12, R36 ;
        /*23b0*/                   IMAD.MOV.U32 R10, RZ, RZ, R29 ;
        /*23c0*/                   IMAD.MOV.U32 R11, RZ, RZ, R31 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 24
        /*23d0*/                   IMAD.SHL.U32 R13, R2, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*23e0*/                   SHF.R.U32.HI R2, RZ, 0x3, R0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*23f0*/                   LOP3.LUT R23, R3, 0x60, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2400*/                   LOP3.LUT R14, R14, 0x40, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*2410*/                   HMMA.16816.F32.BF16 R4, R8, R20, R4 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2420*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 23
        /*2430*/                   LOP3.LUT P0, RZ, R0, 0x78, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2440*/                   SGXT.U32 R0, R2, 0x4 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2450*/                   LEA.HI R14, R23, R14, RZ, 0x1f ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*2460*/                   LEA R54, R54, UR4, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2470*/                   IADD3 R0, PT, PT, R0, UR7, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2480*/                   LOP3.LUT R14, R14, R13, RZ, 0x3c, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 15
        /*2490*/                   LOP3.LUT R13, R3, 0x7, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*24a0*/                   IMAD.SHL.U32 R9, R54, 0x2, RZ ;
        /*24b0*/                   IMAD.U32 R2, R0, 0x10000, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*24c0*/                   IMAD.SHL.U32 R8, R3, 0x20, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 25
        /*24d0*/                   IMAD.SHL.U32 R15, R13, 0x10, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*24e0*/                   IADD3 R2, P1, P2, R9, UR10, R2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*24f0*/                   IMAD.U32 R9, R48, 0x10000, RZ ;
        /*2500*/                   IMAD.U32 R11, R46, 0x10000, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2510*/                   LOP3.LUT R15, R15, 0x700, R8, 0xf8, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*2520*/                   IMAD.U32 R44, R44, 0x10000, RZ ;
        /*2530*/                   IMAD.U32 R8, R47, 0x10000, RZ ;
        // For the folded head, apply the row scale and bias.
        /*2540*/                   FFMA R10, R6, R45.reuse, R9.reuse ;
        /*2550*/                   FFMA R6, R4, R45, R9 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2560*/                   LEA R13, R13, UR5, 0x8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 28
        /*2570*/                   FFMA R38, R38, R43.reuse, R11.reuse ;
        /*2580*/                   FFMA R36, R36, R43, R11 ;
        /*2590*/                   FFMA R39, R39, R42.reuse, R44.reuse ;
        /*25a0*/                   FFMA R37, R37, R42, R44 ;
        /*25b0*/                   FFMA R7, R7, R50.reuse, R8.reuse ;
        /*25c0*/                   FFMA R9, R5, R50, R8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*25d0*/                   IMAD.IADD R13, R14, 0x1, R13 ;
        /*25e0*/                   F2FP.BF16.F32.PACK_AB R5, R39, R38 ;
        /*25f0*/                   F2FP.BF16.F32.PACK_AB R4, R37, R36 ;
        /*2600*/                   F2FP.BF16.F32.PACK_AB R6, R9, R6 ;
        /*2610*/                   F2FP.BF16.F32.PACK_AB R7, R7, R10 ;
        /*2620*/                   STSM.16.M88.4 [R13], R4 ;
        /*2630*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2640*/                   ISETP.LT.AND P0, PT, R54, 0x8000, !P0 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*2650*/                   IMAD.SHL.U32 R0, R0, 0x8000, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 22
        /*2660*/                   LOP3.LUT R8, R3, 0x78, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*2670*/                   IMAD.HI R3, R54, 0x2, RZ ;
        /*2680*/                   IMAD.HI R0, R0, 0x2, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*2690*/                   IMAD.SHL.U32 R8, R8, 0x2, RZ ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*26a0*/                   IADD3.X R3, PT, PT, R3, UR11, R0, P1, P2 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 30
        /*26b0*/                   LOP3.LUT R8, R15, R8, RZ, 0x3c, !PT ;
        /*26c0*/              @!P0 EXIT ;
        /*26d0*/                   LDS.128 R8, [R8+UR5] ;
        // Write the result in shortlist-column order for this request.
        /*26e0*/                   STG.E.128 desc[UR8][R2.64], R8 ;
	//## File "py/light/experiments/runtime/kernels/batch_vocab.py", line 29
        /*26f0*/                   EXIT ;
.L_x_0:
        /*2700*/                   BRA `(.L_x_0);
        /*2710*/                   NOP;
        /*2720*/                   NOP;
        /*2730*/                   NOP;
        /*2740*/                   NOP;
        /*2750*/                   NOP;
        /*2760*/                   NOP;
        /*2770*/                   NOP;
        /*2780*/                   NOP;
        /*2790*/                   NOP;
        /*27a0*/                   NOP;
        /*27b0*/                   NOP;
        /*27c0*/                   NOP;
        /*27d0*/                   NOP;
        /*27e0*/                   NOP;
        /*27f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
