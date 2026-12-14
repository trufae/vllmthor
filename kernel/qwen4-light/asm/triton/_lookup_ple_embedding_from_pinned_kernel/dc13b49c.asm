// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ngram_embedding.py
// PTX ptx/triton/_lookup_ple_embedding_from_pinned_kernel/dc13b49c.ptx
// PTX SHA-256 6bb2be0e90e6f7ff40a2aea654b06b74e4f2cb65867af575c918409c8d2a6690
// Resources are 14 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Triton reserves 0 dynamic shared bytes/CTA at launch.
// One CTA handles one hash ID and loads it before forming the owned shard's byte address.
//
// Source phases
//   L675  One CTA handles one hash ID and loads it before forming the owned shard's byte address.
//   L681  The SM110a capture executes byte-width global load/store. A remote ID masks off the UVA read while the output row still receives zeros.
//   L686  128-byte FP8 rows use one byte per lane in a four-warp CTA. The raw copy preserves the embedding's bit pattern.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._lookup_ple_embedding_from_pinned_kernel --------------------------
	.section	.text._lookup_ple_embedding_from_pinned_kernel,"ax",@progbits
	.align	128
        .global         _lookup_ple_embedding_from_pinned_kernel
        .type           _lookup_ple_embedding_from_pinned_kernel,@function
        .size           _lookup_ple_embedding_from_pinned_kernel,(.L_x_1 - _lookup_ple_embedding_from_pinned_kernel)
        .other          _lookup_ple_embedding_from_pinned_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_lookup_ple_embedding_from_pinned_kernel:
.text._lookup_ple_embedding_from_pinned_kernel:
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 660
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 674
        /*0010*/                   S2UR UR8, SR_CTAID.X ;
	// One CTA handles one hash ID and loads it before forming the owned shard's byte address.
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 675
        /*0020*/                   LDCU.64 UR4, c[0x0][0x388] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 676
        /*0040*/                   LDC.64 R8, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 678
        /*0050*/                   S2R R7, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 682
        /*0060*/                   LDCU.64 UR10, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 675
        /*0070*/                   ULEA UR4, UP0, UR8, UR4, 0x3 ;
        /*0080*/                   ULEA.HI.X UR5, UR8, UR5, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 676
        /*0090*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
        /*00a0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        /*00b0*/                   LDCU UR5, c[0x0][0x3a0] ;
        /*00c0*/                   LDG.E.64 R2, desc[UR6][R2.64] ;
        /*00d0*/                   SHF.R.S32.HI R5, RZ, 0x1f, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 678
        /*00e0*/                   LOP3.LUT R7, R7, 0x7f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 676
        /*00f0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
        /*0100*/                   ISETP.GE.U32.AND P1, PT, R2.reuse, UR5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 677
        /*0110*/                   IADD3 R0, P2, PT, R2.reuse, -R9.reuse, RZ ;
        /*0120*/                   ISETP.GE.U32.AND P0, PT, R2, R9, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 676
        /*0130*/                   ISETP.GE.AND.EX P1, PT, R3.reuse, UR4, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 677
        /*0140*/                   IMAD.X R2, R3.reuse, 0x1, ~R5, P2 ;
	// The SM110a capture executes byte-width global load/store. A remote ID masks off the UVA read while the output row still receives zeros.
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 681
        /*0150*/                   PRMT R9, RZ, 0x7610, R9 ;
        /*0160*/                   ISETP.GE.AND.EX P0, PT, R3, R5, !P1, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 677
        /*0170*/                   SEL R3, R2, RZ, P0 ;
        /*0180*/                   SEL R5, R0, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 682
        /*0190*/                   SHF.R.S32.HI R0, RZ, 0x1f, R8 ;
        /*01a0*/                   IMAD R4, R3, R8.reuse, RZ ;
        /*01b0*/                   ISETP.LT.AND P0, PT, R7, R8.reuse, P0 ;
        /*01c0*/                   IMAD.WIDE.U32 R2, R5, R8, UR10 ;
        /*01d0*/                   IMAD R5, R0, R5, R4 ;
        /*01e0*/                   IADD3 R2, P1, PT, R7, R2, RZ ;
        /*01f0*/                   IMAD.X R3, R3, 0x1, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 687
        /*0200*/                   LDC.64 R4, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 681
        /*0210*/               @P0 LDG.E.U8 R9, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 679
        /*0220*/                   ISETP.GE.AND P0, PT, R7, R8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 687
        /*0230*/                   IMAD R11, R0, UR8, RZ ;
        /*0240*/                   IMAD.WIDE.U32 R4, R8, UR8, R4 ;
        /*0250*/                   IADD3 R4, P1, PT, R7, R4, RZ ;
        /*0260*/                   IMAD.X R5, R5, 0x1, R11, P1 ;
	// 128-byte FP8 rows use one byte per lane in a four-warp CTA. The raw copy preserves the embedding's bit pattern.
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 686
        /*0270*/               @P0 EXIT ;
        /*0280*/                   STG.E.U8 desc[UR6][R4.64], R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 660
        /*0290*/                   EXIT ;
.L_x_0:
        /*02a0*/                   BRA `(.L_x_0);
        /*02b0*/                   NOP;
        /*02c0*/                   NOP;
        /*02d0*/                   NOP;
        /*02e0*/                   NOP;
        /*02f0*/                   NOP;
        /*0300*/                   NOP;
        /*0310*/                   NOP;
        /*0320*/                   NOP;
        /*0330*/                   NOP;
        /*0340*/                   NOP;
        /*0350*/                   NOP;
        /*0360*/                   NOP;
        /*0370*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
