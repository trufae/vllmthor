// Triton AOT example for SM110a
// Source py/vllm/models/qwen4_exp/common/ngram_embedding.py
// PTX ptx/triton/_lookup_nvfp4_ple_embedding_kernel/source-only.ptx
// PTX SHA-256 5bde73d1261d04967d3a17d9bbb1cdbc8a25f6cae562e10f8d3ee424d72d46b7
// Resources are 15 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Each CTA loads one hash ID and range-checks shard ownership, then selects the low or high nibble for each output coordinate.
//
// Source phases
//   L602  Each CTA loads one hash ID and range-checks shard ownership, then selects the low or high nibble for each output coordinate.
//   L615  Decode E2M1 and the corresponding E4M3 scale byte. Sixteen values share a scale byte and all rows share the global scale.
//   L624  Store the scaled activation row. A miss masks both table loads and emits zero values.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._lookup_nvfp4_ple_embedding_kernel --------------------------
	.section	.text._lookup_nvfp4_ple_embedding_kernel,"ax",@progbits
	.align	128
        .global         _lookup_nvfp4_ple_embedding_kernel
        .type           _lookup_nvfp4_ple_embedding_kernel,@function
        .size           _lookup_nvfp4_ple_embedding_kernel,(.L_x_1 - _lookup_nvfp4_ple_embedding_kernel)
        .other          _lookup_nvfp4_ple_embedding_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_lookup_nvfp4_ple_embedding_kernel:
.text._lookup_nvfp4_ple_embedding_kernel:
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 589
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 601
        /*0010*/                   S2UR UR6, SR_CTAID.X ;
	// Each CTA loads one hash ID and range-checks shard ownership, then selects the low or high nibble for each output coordinate.
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 602
        /*0020*/                   LDCU.64 UR4, c[0x0][0x398] ;
        /*0030*/                   LDCU.64 UR10, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 605
        /*0040*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*0050*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 603
        /*0060*/                   LDCU.64 UR12, c[0x0][0x3a8] ;
	// Store the scaled activation row. A miss masks both table loads and emits zero values.
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 624
        /*0070*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 602
        /*0080*/                   ULEA UR4, UP0, UR6, UR4, 0x3 ;
        /*0090*/                   ULEA.HI.X UR5, UR6, UR5, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 603
        /*00a0*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
        /*00b0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        /*00c0*/                   LDCU UR4, c[0x0][0x3b0] ;
        /*00d0*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
        /*00e0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR13 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*00f0*/                   SHF.R.U32.HI R9, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 605
        /*0100*/                   LOP3.LUT R12, R0, 0x7f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*0110*/                   SGXT.U32 R9, R9, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 603
        /*0120*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
        /*0130*/                   ISETP.GE.U32.AND P0, PT, R2.reuse, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 609
        /*0140*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR12 ;
        /*0150*/                   ISETP.GE.U32.AND P1, PT, R2.reuse, UR13, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 604
        /*0160*/                   IADD3 R11, P2, PT, R2, -UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*0170*/                   ULEA.HI UR4, UR4, UR12, URZ, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 603
        /*0180*/                   ISETP.GE.AND.EX P0, PT, R3.reuse, UR7, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 604
        /*0190*/                   IADD3.X R6, PT, PT, R3.reuse, ~UR5, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*01a0*/                   USHF.R.S32.HI UR4, URZ, 0x4, UR4 ;
        /*01b0*/                   ISETP.GE.AND.EX P0, PT, R3, UR5, !P0, P1 ;
        /*01c0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 604
        /*01d0*/                   SEL R6, R6, RZ, P0 ;
        /*01e0*/                   SEL R11, R11, RZ, P0 ;
        /*01f0*/                   ISETP.LT.AND P0, PT, R12, UR12, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*0200*/                   IMAD R8, R6, UR4, RZ ;
        /*0210*/                   IMAD.WIDE.U32 R2, R11.reuse, UR4, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 609
        /*0220*/                   LDC.64 R4, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*0230*/                   IMAD R7, R11, UR5, R8 ;
        /*0240*/                   IADD3 R8, P1, PT, R9, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 616
        /*0250*/                   PRMT R2, RZ, 0x7610, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 617
        /*0260*/                   IMAD.X R9, R3, 0x1, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 609
        /*0270*/                   ULEA.HI UR4, UR12, UR12, URZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 616
        /*0280*/               @P0 LDG.E.U8 R2, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 609
        /*0290*/                   USHF.R.S32.HI UR4, URZ, 0x1, UR4 ;
        /*02a0*/                   SHF.R.U32.HI R7, RZ, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 608
        /*02b0*/                   PRMT R3, RZ, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 609
        /*02c0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR4 ;
        /*02d0*/                   SGXT.U32 R7, R7, 0x6 ;
        /*02e0*/                   IMAD R6, R6, UR4, RZ ;
        /*02f0*/                   IMAD.WIDE.U32 R4, R11, UR4, R4 ;
        /*0300*/                   IMAD R11, R11, UR5, R6 ;
        /*0310*/                   IADD3 R6, P1, PT, R7, R4, RZ ;
        /*0320*/                   IMAD.X R7, R5, 0x1, R11, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 608
        /*0330*/               @P0 LDG.E.U8 R3, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 623
        /*0340*/                   LDC.64 R4, c[0x0][0x390] ;
        /*0350*/                   LDG.E R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 614
        /*0360*/                   IMAD.SHL.U32 R0, R0, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 624
        /*0370*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 64
        /*0380*/                   IMAD.MOV.U32 R6, RZ, RZ, 0x3e000000 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 624
        /*0390*/                   UIMAD.WIDE.U32 UR4, UR6, UR12, URZ ;
        /*03a0*/                   UIMAD UR7, UR7, UR6, URZ ;
        /*03b0*/                   ULEA UR6, UP0, UR4, UR8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 614
        /*03c0*/                   LOP3.LUT R5, R0, 0x4, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 624
        /*03d0*/                   UIADD3 UR5, UPT, UPT, UR5, UR7, URZ ;
        /*03e0*/                   ULEA.HI.X UR4, UR4, UR9, UR5, 0x1, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 61
        /*03f0*/                   LOP3.LUT R8, R2.reuse, 0xffff, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 67
        /*0400*/                   PRMT R2, R2, 0x8880, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 61
        /*0410*/                   SHF.R.U32.HI R9, RZ, 0x3, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 63
        /*0420*/                   LOP3.LUT R11, R8, 0x7, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 62
        /*0430*/                   LOP3.LUT R9, R9, 0xffff, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 63
        /*0440*/                   I2FP.F32.U32 R11, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 62
        /*0450*/                   LOP3.LUT R10, R9.reuse, 0xf, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 65
        /*0460*/                   LOP3.LUT P3, RZ, R9, 0xf, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 64
        /*0470*/                   IADD3 R10, PT, PT, R10, -0x7, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 66
        /*0480*/                   LOP3.LUT R8, R8, 0x7f, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 64
        /*0490*/                   I2FP.F32.S32 R10, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 66
        /*04a0*/                   ISETP.NE.U32.AND P2, PT, R8, 0x7f, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 64
        /*04b0*/                   MUFU.EX2 R10, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 614
        /*04c0*/                   LOP3.LUT R0, R3, 0xff, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 64
        /*04d0*/                   FFMA R3, R11, R6, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 614
        /*04e0*/                   SHF.R.U32.HI R0, RZ, R5, R0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 51
        /*04f0*/                   LOP3.LUT P0, RZ, R0.reuse, 0x8, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 42
        /*0500*/                   LOP3.LUT P1, R0, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 64
        /*0510*/                   FMUL R3, R10, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 65
        /*0520*/              @!P3 FMUL R3, R11, 0.001953125 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 49
        /*0530*/                   ISETP.NE.U32.AND P3, PT, R0.reuse, 0x1, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 45
        /*0540*/                   LEA R0, R0, 0x3f000000, 0x16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 66
        /*0550*/                   FSEL R3, R3, +QNAN , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 48
        /*0560*/                   FSEL R0, R0, RZ, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 67
        /*0570*/                   ISETP.GE.AND P1, PT, R2, RZ, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 49
        /*0580*/                   FSEL R0, R0, 0.5, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 67
        /*0590*/                   FSEL R3, -R3, R3, !P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py", line 51
        /*05a0*/                   FSEL R0, R0, -R0, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 606
        /*05b0*/                   ISETP.GE.AND P0, PT, R12, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 624
        /*05c0*/                   LEA R2, P1, R12, UR6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 623
        /*05d0*/                   FMUL R5, R3, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 624
        /*05e0*/                   LEA.HI.X R3, R12, UR4, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 623
        /*05f0*/                   FMUL R4, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 624
        /*0600*/               @P0 EXIT ;
        /*0610*/                   F2FP.BF16.F32.PACK_AB R4, RZ, R4 ;
        /*0620*/                   STG.E.U16 desc[UR10][R2.64], R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ngram_embedding.py", line 589
        /*0630*/                   EXIT ;
.L_x_0:
        /*0640*/                   BRA `(.L_x_0);
        /*0650*/                   NOP;
        /*0660*/                   NOP;
        /*0670*/                   NOP;
        /*0680*/                   NOP;
        /*0690*/                   NOP;
        /*06a0*/                   NOP;
        /*06b0*/                   NOP;
        /*06c0*/                   NOP;
        /*06d0*/                   NOP;
        /*06e0*/                   NOP;
        /*06f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
