// NVIDIA Thor native SASS (sm_110a)
// Source: py/light/experiments/runtime/kernels/vocab_rows.py  |  Entry: _replace_rows
//
// One block copies a tile of one displaced vocabulary row. Six aligned tensors and the ID map must
// all reflect the same update when the kernel finishes.
//
// Layout finding. The wrapper checks storage of its six tensor pairs but assumes packed positions,
// tokens and output IDs. A stride-two positions view updated slots 0 and 1 for intended slots 0 and
// 2. Packing positions restored all six fields.
//
// Possible improvement. Pass the index strides and the writable ID stride, or enforce the required
// layout at the boundary. A contiguous temporary for the output requires copy-back. Compare block
// 128 and 256 at realistic change counts with index_copy_ as the oracle.
//
// base width 2304, rank 256, tile 128. Grid (changes, 18).
// Triton 3.7.1, 4 warp(s)/CTA, 3 stage(s). nvdisasm 13.0.39 -c -g.
// Launch arguments (example values for runtime scalars): positions=*int64, tokens=*int64,
// ids=*int64, w=*int8, scale=*float32, fold=*int8, fold_scale=*float32, bias=*bfloat16,
// fold_weight=*bfloat16, out_w=*int8, out_scale=*float32, out_fold=*int8, out_fold_scale=*float32,
// out_bias=*bfloat16, out_fold_weight=*bfloat16, WIDTH=2304, RANK=256, BLOCK=128
// Source SHA-256: 00307ba0f7d443940464deb989a7e9d2c7350a8ba908ab51bbba3a9fbe89ece2
// Cubin SHA-256:  a5e818baee7e559a7109e687727d23b9902db10af56ac6d739398a79d10aa985

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._replace_rows       --------------------------
	.section	.text._replace_rows,"ax",@progbits
	.align	128
        .global         _replace_rows
        .type           _replace_rows,@function
        .size           _replace_rows,(.L_x_1 - _replace_rows)
        .other          _replace_rows,@"STO_CUDA_ENTRY STV_DEFAULT"
_replace_rows:
.text._replace_rows:
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 14
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 17
        /*0010*/                   S2R R7, SR_CTAID.X ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 18
        /*0020*/                   LDC.64 R2, c[0x0][0x388] ;
        /*0030*/                   LDCU.64 UR4, c[0x0][0x358] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 20
        /*0040*/                   S2R R0, SR_TID.X ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 17
        /*0050*/                   S2R R6, SR_CTAID.Y ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 18
        /*0060*/                   LDC.64 R4, c[0x0][0x380] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*0070*/                   LDC.64 R8, c[0x0][0x398] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 18
        /*0080*/                   IMAD.WIDE.U32 R2, R7, 0x8, R2 ;
        // Read the full-vocabulary token for this replacement.
        /*0090*/                   LDG.E.64 R2, desc[UR4][R2.64] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 19
        /*00a0*/                   IMAD.WIDE.U32 R4, R7, 0x8, R4 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 20
        /*00b0*/                   LOP3.LUT R7, R0, 0x7f, RZ, 0xc0, !PT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*00c0*/                   ISETP.GE.U32.AND P0, PT, R6, 0x12, PT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 19
        // Read the destination shortlist slot. This load has no positions stride argument.
        /*00d0*/                   LDG.E.64 R4, desc[UR4][R4.64] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 20
        /*00e0*/                   IMAD R7, R6, 0x80, R7 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*00f0*/                   PRMT R13, RZ, 0x7610, R13 ;
        /*0100*/                   IMAD.WIDE.U32 R8, R2, 0x900, R8 ;
        /*0110*/                   IMAD R11, R3, 0x900, RZ ;
        /*0120*/                   IADD3 R8, P1, PT, R7, R8, RZ ;
        /*0130*/                   IMAD.X R9, R9, 0x1, R11, P1 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*0140*/                   LDC.64 R10, c[0x0][0x3c8] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        // The inlined _copy_vector helper reads a tile of one source row.
        /*0150*/              @!P0 LDG.E.U8 R13, desc[UR4][R8.64] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 22
        // Only tiles within the folded rank need to copy the two smaller vectors.
        /*0160*/                   ISETP.GT.U32.AND P1, PT, R6, 0x1, PT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*0170*/                   IMAD R15, R5, 0x900, RZ ;
        /*0180*/                   IMAD.WIDE.U32 R10, R4, 0x900, R10 ;
        /*0190*/                   IADD3 R10, P2, PT, R7, R10, RZ ;
        /*01a0*/                   IMAD.X R11, R11, 0x1, R15, P2 ;
        // Write the corresponding tile to the selected destination slot.
        /*01b0*/              @!P0 STG.E.U8 desc[UR4][R10.64], R13 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 22
        /*01c0*/               @P1 EXIT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*01d0*/                   LDC.64 R8, c[0x0][0x3a8] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*01e0*/                   LDC.64 R10, c[0x0][0x3d8] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*01f0*/                   LDC.64 R16, c[0x0][0x3c0] ;
        /*0200*/                   LEA R8, P0, R2, R8, 0x8 ;
        /*0210*/                   LEA.HI.X R9, R2, R9, R3, 0x8, P0 ;
        /*0220*/                   IADD3 R8, P0, PT, R7, R8, RZ ;
        /*0230*/                   IMAD.X R9, RZ, RZ, R9, P0 ;
        /*0240*/                   LDG.E.U8 R15, desc[UR4][R8.64] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*0250*/                   LEA R10, P0, R4, R10, 0x8 ;
        /*0260*/                   IMAD.SHL.U32 R14, R7.reuse, 0x2, RZ ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*0270*/                   LEA R13, P1, R2, R16, 0x9 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*0280*/                   LEA.HI.X R11, R4, R11, R5, 0x8, P0 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*0290*/                   LEA.HI.X R16, R2, R17, R3, 0x9, P1 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*02a0*/                   IADD3 R10, P0, PT, R7, R10, RZ ;
        /*02b0*/                   SHF.R.U32.HI R7, RZ, 0x1f, R7 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*02c0*/                   IADD3 R12, P1, PT, R14, R13, RZ ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*02d0*/                   IMAD.X R11, RZ, RZ, R11, P0 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*02e0*/                   IMAD.X R13, R7, 0x1, R16, P1 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*02f0*/                   LDC.64 R16, c[0x0][0x3f0] ;
        /*0300*/                   STG.E.U8 desc[UR4][R10.64], R15 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 9
        /*0310*/                   LDG.E.U16 R13, desc[UR4][R12.64] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*0320*/                   LEA R9, P0, R4, R16, 0x9 ;
        /*0330*/                   IADD3 R8, P1, PT, R14, R9, RZ ;
        /*0340*/                   LEA.HI.X R14, R4, R17, R5, 0x9, P0 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 25
        /*0350*/                   ISETP.NE.U32.AND P0, PT, R6, RZ, PT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 10
        /*0360*/                   IMAD.X R9, R7, 0x1, R14, P1 ;
        /*0370*/                   STG.E.U16 desc[UR4][R8.64], R13 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 25
        /*0380*/               @P0 EXIT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 26
        /*0390*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
        /*03a0*/                   IMAD.SHL.U32 R10, R2.reuse, 0x4, RZ ;
        /*03b0*/                   SHF.L.U64.HI R11, R2, 0x2, R3 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 28
        /*03c0*/                   LDC.64 R18, c[0x0][0x3b8] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 27
        /*03d0*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 26
        /*03e0*/                   IADD3 R6, P0, PT, R10, UR6, RZ ;
        /*03f0*/                   IADD3.X R7, PT, PT, R11, UR7, RZ, P0, !PT ;
        /*0400*/                   LDCU.64 UR6, c[0x0][0x3d0] ;
        /*0410*/                   LDG.E R15, desc[UR4][R6.64] ;
        /*0420*/                   ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;
        /*0430*/                   IMAD.SHL.U32 R0, R4.reuse, 0x4, RZ ;
        /*0440*/                   SHF.L.U64.HI R13, R4, 0x2, R5 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 27
        /*0450*/                   IADD3 R10, P2, PT, R10, UR8, RZ ;
        /*0460*/                   IADD3.X R11, PT, PT, R11, UR9, RZ, P2, !PT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 26
        /*0470*/                   IADD3 R8, P1, PT, R0, UR6, RZ ;
        /*0480*/                   IADD3.X R9, PT, PT, R13, UR7, RZ, P1, !PT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 27
        /*0490*/                   LDCU.64 UR6, c[0x0][0x3e0] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 26
        // Tile zero also copies the FP32 row scale.
        /*04a0*/              @!P0 STG.E desc[UR4][R8.64], R15 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 27
        /*04b0*/                   LDG.E R17, desc[UR4][R10.64] ;
        /*04c0*/                   IADD3 R6, P1, PT, R0, UR6, RZ ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 28
        /*04d0*/                   LEA R12, P2, R2.reuse, R18, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 27
        /*04e0*/                   IADD3.X R7, PT, PT, R13, UR7, RZ, P1, !PT ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 28
        /*04f0*/                   LEA.HI.X R13, R2, R19, R3, 0x1, P2 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 29
        /*0500*/                   LDC.64 R14, c[0x0][0x390] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 28
        /*0510*/                   LDC.64 R18, c[0x0][0x3e8] ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 27
        /*0520*/              @!P0 STG.E desc[UR4][R6.64], R17 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 28
        /*0530*/                   LDG.E.U16 R13, desc[UR4][R12.64] ;
        /*0540*/                   LEA R8, P1, R4, R18, 0x1 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 29
        /*0550*/                   LEA R10, P2, R4.reuse, R14, 0x3 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 28
        /*0560*/                   LEA.HI.X R9, R4.reuse, R19, R5.reuse, 0x1, P1 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 29
        /*0570*/                   LEA.HI.X R11, R4, R15, R5, 0x3, P2 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 28
        /*0580*/              @!P0 STG.E.U16 desc[UR4][R8.64], R13 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 29
        /*0590*/               @P0 EXIT ;
        // Publish the token ID in the same destination slot.
        /*05a0*/                   STG.E.64 desc[UR4][R10.64], R2 ;
	//## File "py/light/experiments/runtime/kernels/vocab_rows.py", line 25
        /*05b0*/                   EXIT ;
.L_x_0:
        /*05c0*/                   BRA `(.L_x_0);
        /*05d0*/                   NOP;
        /*05e0*/                   NOP;
        /*05f0*/                   NOP;
        /*0600*/                   NOP;
        /*0610*/                   NOP;
        /*0620*/                   NOP;
        /*0630*/                   NOP;
        /*0640*/                   NOP;
        /*0650*/                   NOP;
        /*0660*/                   NOP;
        /*0670*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
