// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
// PTX ptx/triton/_qsa_prepare_kernel/a2bc39ac.ptx
// PTX SHA-256 0b37e8e698395018b5ff7f1308e9576ddb336fbec658722170411ac6cc43c276
// Resources are 53 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 1024 dynamic shared bytes/CTA at launch.
// One launch partitions CTAs into main-attention Q/KV preparation, indexer Q preparation, and K compression plus raw-state ring updates.
//
// Source phases
//   L188  The program ID selects the main-attention, indexer Q, or compressor branch. Main Q/KV uses one CTA per token and head.
//   L207  Read full RMSNorm weights and reload rotated halves under the rotary layout. Main source values are likewise loaded twice at lines 223–227.
//   L224  Reduce the squared input and compute reciprocal RMS. Preserve BF16 rounding on the rotated inputs.
//   L232  KV branch writes the paged K/V row, including optional NVFP4 quantization. Q branch emits normalized, rotated Q and copies output-gate activations.
//   L266  Indexer Q CTAs tile tokens and heads so they can reuse position-table values within a CTA.
//   L324  Compressor work CTA looks up its request and group; inactive metadata entries return.
//   L385  Only the first completed group can span old ring rows and current activations. Select pointers before the vector load.
//   L398  Average one complete group, round the pooled input to BF16, then RMSNorm and rotate it before storing compressed K.
//   L479  Work item zero synchronizes after reading history and serially writes the retained raw-state ring suffix.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._qsa_prepare_kernel --------------------------
	.section	.text._qsa_prepare_kernel,"ax",@progbits
	.align	128
        .global         _qsa_prepare_kernel
        .type           _qsa_prepare_kernel,@function
        .size           _qsa_prepare_kernel,(.L_x_6 - _qsa_prepare_kernel)
        .other          _qsa_prepare_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_prepare_kernel:
.text._qsa_prepare_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 117
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0010*/                   LDCU UR12, c[0x0][0x430] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 186
        /*0020*/                   S2UR UR6, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 187
        /*0030*/                   LDCU UR5, c[0x0][0x43c] ;
        /*0040*/                   LDCU.64 UR10, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 185
        /*0050*/                   PREEXIT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0060*/                   UIADD3 UR4, UPT, UPT, UR12, 0x1, URZ ;
        /*0070*/                   ULEA.HI UR4, UR4, UR4, URZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 187
        /*0080*/                   ULOP3.LUT UR4, UR4, 0xfffffffe, URZ, 0xc0, !UPT ;
        /*0090*/                   UIADD3 UR4, UPT, UPT, UR4, UR5, URZ ;
	// The program ID selects the main-attention, indexer Q, or compressor branch. Main Q/KV uses one CTA per token and head.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 188
        /*00a0*/                   UISETP.GE.AND UP0, UPT, UR6, UR4, UPT ;
        /*00b0*/                   BRA.U UP0, `(.L_x_0) ;
	// Indexer Q CTAs tile tokens and heads so they can reuse position-table values within a CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 266
        /*00c0*/                   UISETP.GE.AND UP0, UPT, UR6, UR5, UPT ;
        /*00d0*/                   BRA.U UP0, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*00e0*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 331
        /*00f0*/                   LDCU.64 UR8, c[0x0][0x418] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0100*/                   LDCU.64 UR14, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 331
        /*0110*/                   USHF.L.U32 UR4, UR6, 0x1, URZ ;
        /*0120*/                   ULEA UR6, UP0, UR6, UR8, 0x3 ;
        /*0130*/                   ULEA.HI.X.SX32 UR4, UR4, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 333
        /*0140*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*0150*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0160*/                   LOP3.LUT R6, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0170*/                   LEA R4, P0, R6.reuse, UR14, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0180*/                   IMAD.SHL.U32 R7, R6, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0190*/                   LEA.HI.X R5, R7, UR15, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 330
        /*01a0*/                   LDG.E.64 R4, desc[UR10][R4.64] ;
        /*01b0*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 333
        /*01c0*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
        /*01d0*/                   ISETP.GE.AND P0, PT, R2, RZ, PT ;
        /*01e0*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 336
        /*01f0*/                   LDC.64 R12, c[0x0][0x400] ;
        /*0200*/                   LDC.64 R14, c[0x0][0x408] ;
        /*0210*/                   LEA R12, P0, R2, R12, 0x2 ;
        /*0220*/                   LEA.HI.X R13, R2, R13, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*0230*/                   LDG.E R8, desc[UR10][R12.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 337
        /*0240*/                   LDG.E R9, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*0250*/                   LEA R14, P0, R8, R14, 0x3 ;
        /*0260*/                   LEA.HI.X.SX32 R15, R8, R15, 0x3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0270*/                   LDG.E.64 R14, desc[UR10][R14.64+-0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*0280*/                   IMAD.IADD R10, R8, 0x1, -R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0290*/                   SHF.R.S32.HI R11, RZ, 0x1f, R10 ;
        /*02a0*/                   IADD3 R20, P0, PT, -R10, R14, RZ ;
        /*02b0*/                   IADD3 R17, P1, PT, R14, 0x1, RZ ;
        /*02c0*/                   IMAD.X R40, R15, 0x1, ~R11, P0 ;
        /*02d0*/                   IADD3 R11, P0, PT, R20, 0x1, RZ ;
        /*02e0*/                   IMAD.X R19, RZ, RZ, R15, P1 ;
        /*02f0*/                   IMAD.X R18, RZ, RZ, R40, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 341
        /*0300*/                   SHF.R.S32.HI R16, RZ, 0x1f, R19 ;
        /*0310*/                   SHF.R.S32.HI R12, RZ, 0x1f, R18 ;
        /*0320*/                   LEA.HI R14, P1, R16, R17, RZ, 0x2 ;
        /*0330*/                   LEA.HI R15, P0, R12, R11, RZ, 0x2 ;
        /*0340*/                   IMAD.X R13, RZ, RZ, R19, P1 ;
        /*0350*/                   IMAD.X R16, RZ, RZ, R18, P0 ;
        /*0360*/                   SHF.R.S64 R14, R14, 0x2, R13 ;
        /*0370*/                   SHF.R.S64 R15, R15, 0x2, R16.reuse ;
        /*0380*/                   SHF.R.S32.HI R16, RZ, 0x2, R16 ;
        /*0390*/                   IADD3 R14, P0, PT, R14, -R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*03a0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 341
        /*03b0*/                   LEA.HI.X.SX32 R13, R13, ~R16, 0x1e, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*03c0*/                   ISETP.GT.U32.AND P0, PT, R14, R3, PT ;
        /*03d0*/                   ISETP.GT.AND.EX P0, PT, R13, R12, PT, P0 ;
        /*03e0*/              @!P0 BRA `(.L_x_2) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*03f0*/                   LDC.64 R12, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0400*/                   LDCU UR5, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*0410*/                   LDCU.64 UR6, c[0x0][0x428] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0420*/                   LDC.64 R24, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0430*/                   LDC R32, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0440*/                   LEA R12, P0, R2, R12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0450*/                   LDC R49, c[0x0][0x434] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0460*/                   LEA.HI.X R13, R2, R13, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0470*/                   LDG.E R2, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*0480*/                   IADD3 R14, P0, PT, R20, 0x5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0490*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*04a0*/                   IMAD.X R17, RZ, RZ, R40, P0 ;
        /*04b0*/                   LOP3.LUT R40, RZ, R40, RZ, 0x33, !PT ;
        /*04c0*/                   SHF.R.S32.HI R37, RZ, 0x1f, R17 ;
        /*04d0*/                   LEA.HI R37, P0, R37, R14, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*04e0*/                   IMAD.SHL.U32 R14, R3, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*04f0*/                   LOP3.LUT R37, R37, 0xfffffffc, RZ, 0xc0, !PT ;
        /*0500*/                   IADD3 R37, P1, PT, R14, R37, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*0510*/                   SHF.R.S32.HI R14, RZ, 0x1f, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0520*/                   IADD3 R22, P4, PT, R37, -0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*0530*/                   IADD3.X R42, PT, PT, R14, RZ, R17, P1, P0 ;
        /*0540*/                   LOP3.LUT R14, RZ, R20, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0550*/                   SHF.R.S32.HI R17, RZ, 0x1f, R9 ;
        /*0560*/                   IADD3 R19, P1, PT, R9, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0570*/                   ISETP.LT.U32.AND P0, PT, R8, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0580*/                   IADD3 R30, P6, PT, R22, R19, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0590*/                   IMAD.X R40, R17, 0x1, R40, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*05a0*/                   IADD3.X R21, PT, PT, R42, -0x1, RZ, P4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*05b0*/                   SHF.R.S32.HI R43, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*05c0*/                   IMAD.X R36, R21, 0x1, R40, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*05d0*/                   ISETP.GE.U32.AND P6, PT, R30, R9, PT ;
        /*05e0*/                   ISETP.GE.AND.EX P6, PT, R36, R17, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*05f0*/                   IMNMX R15, RZ, R2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0600*/                   IMAD.WIDE.U32 R12, R15.reuse, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0610*/                   LDCU UR5, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0620*/                   IMAD R27, R15, UR4, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0630*/                   LEA R23, P2, R12, R24, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 352
        /*0640*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0650*/                   LEA.HI.X R27, R12, R25, R27, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0660*/                   IADD3 R14, P2, PT, R37, -0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*0670*/                   SHF.R.S32.HI R12, RZ, 0x1f, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0680*/                   IADD3.X R15, PT, PT, R42, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0690*/                   ISETP.LT.AND.EX P0, PT, R12, UR4, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*06a0*/                   SHF.R.S32.HI R13, RZ, 0x1f, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*06b0*/                   IADD3 R16, P1, PT, R14, R19, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*06c0*/                   LEA.HI R13, P3, R13, R14, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*06d0*/                   IADD3 R20, P2, PT, R37, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*06e0*/                   IMAD.X R26, R15, 0x1, R40, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*06f0*/                   SEL R35, R12, UR4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0700*/                   IMAD.X R12, RZ, RZ, R15, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0710*/                   IADD3 R37, P5, PT, R37, -0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0720*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0730*/                   SEL R29, R8, UR12, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*0740*/                   ISETP.GE.U32.AND P3, PT, R16, R9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0750*/                   IADD3 R33, P0, PT, R20, R19.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0760*/                   IADD3 R38, P1, PT, R37, R19, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*0770*/                   IADD3.X R19, PT, PT, R42, -0x1, RZ, P2, !PT ;
        /*0780*/                   ISETP.GT.U32.AND P2, PT, R29, R16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*0790*/                   ISETP.GE.AND.EX P3, PT, R26, R17, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*07a0*/                   IMAD.X R34, R19, 0x1, R40, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*07b0*/                   LOP3.LUT R13, R13, 0xfffffff8, RZ, 0xc0, !PT ;
        /*07c0*/                   ISETP.GT.AND.EX P2, PT, R35, R26, P3, P2 ;
        /*07d0*/                   LOP3.LUT R12, R12, 0x7fffffff, RZ, 0xc0, !PT ;
        /*07e0*/                   IADD3 R24, P3, PT, -R13, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*07f0*/                   ISETP.GT.U32.AND P0, PT, R16, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0800*/                   IADD3.X R42, PT, PT, R42, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0810*/                   IMAD.X R25, R15, 0x1, ~R12, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0820*/                   ISETP.GT.AND.EX P0, PT, R26, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0830*/                   LDC.64 R12, c[0x0][0x390] ;
        /*0840*/                   ISETP.GT.U32.AND P4, PT, R29, R30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0850*/                   IMAD.X R40, R42, 0x1, R40, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0860*/                   SEL R16, R16, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0870*/                   IMAD R25, R25, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0880*/                   SEL R26, R26, RZ, P0 ;
        /*0890*/                   ISETP.GT.U32.AND P0, PT, R29.reuse, R33, PT ;
        /*08a0*/                   ISETP.GT.U32.AND P3, PT, R29, R38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*08b0*/                   SHF.R.S32.HI R29, RZ, 0x1f, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*08c0*/                   ISETP.GE.U32.AND P5, PT, R33, R9.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08d0*/                   ISETP.GE.U32.AND P1, PT, R38, R9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*08e0*/                   IMAD R41, R29, R24, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*08f0*/                   ISETP.GE.AND.EX P5, PT, R34, R17.reuse, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0900*/                   IMAD.WIDE.U32 R24, R24, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*0910*/                   ISETP.GE.AND.EX P1, PT, R40, R17, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0920*/                   SHF.R.S32.HI R31, RZ, 0x1f, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0930*/                   IMAD R17, R26, UR5, RZ ;
        /*0940*/                   ISETP.GT.AND.EX P0, PT, R35, R34, P5, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0950*/                   IMAD.IADD R26, R25, 0x1, R41 ;
        /*0960*/                   ISETP.GT.AND.EX P3, PT, R35, R40, P1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0970*/                   IMAD R39, R16, UR4, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0980*/                   LEA R28, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0990*/                   IMAD.WIDE.U32 R16, R16, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*09a0*/                   LEA.HI R25, P1, R31, R37, RZ, 0x3 ;
        /*09b0*/                   ISETP.GT.AND.EX P4, PT, R35, R36, P6, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*09c0*/                   IMAD.IADD R35, R17, 0x1, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*09d0*/                   LEA.HI.X R26, R24, R27, R26, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*09e0*/                   IMAD.X R17, RZ, RZ, R42, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*09f0*/                   LEA R31, P5, R16, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a00*/                   LOP3.LUT R24, R25, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0a10*/                   LEA.HI.X R25, R16, R13, R35, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a20*/                   IADD3 R24, P5, PT, -R24, R37, RZ ;
        /*0a30*/                   LOP3.LUT R17, R17, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a40*/                   ISETP.GE.U32.AND P1, PT, R14, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a50*/                   ISETP.GT.U32.AND P6, PT, R38, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a60*/                   IMAD.X R17, R42, 0x1, ~R17, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a70*/                   ISETP.GE.AND.EX P1, PT, R15, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a80*/                   ISETP.GT.AND.EX P5, PT, R40, RZ, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a90*/                   IMAD R35, R17, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0aa0*/                   SEL R26, R26, R25, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0ab0*/                   SEL R25, R40, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ac0*/                   IMAD R37, R29, R24, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0ad0*/                   SEL R28, R28, R31, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0ae0*/                   SEL R16, R38, RZ, P5 ;
        /*0af0*/                   IMAD R17, R25, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b00*/                   SHF.R.S32.HI R31, RZ, 0x1f, R19 ;
        /*0b10*/                   IMAD.WIDE.U32 R24, R24, R32, RZ ;
        /*0b20*/                   LEA.HI R43, P5, R43, R22, RZ, 0x3 ;
        /*0b30*/                   LEA.HI R31, P6, R31, R20, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0b40*/                   IMAD R35, R16, UR4, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0b50*/                   ISETP.GT.U32.AND P1, PT, R20, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0b60*/                   IMAD.WIDE.U32 R16, R16, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b70*/                   LOP3.LUT R43, R43, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0b80*/                   LOP3.LUT R31, R31, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0b90*/                   IMAD.X R39, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0ba0*/                   LEA R38, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0bb0*/                   IMAD.X R42, RZ, RZ, R19, P6 ;
        /*0bc0*/                   IMAD.IADD R37, R25, 0x1, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0bd0*/                   LEA R25, P6, R16, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0be0*/                   IMAD.IADD R17, R17, 0x1, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0bf0*/                   LOP3.LUT R42, R42, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0c00*/                   LEA.HI.X R37, R24, R27, R37, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0c10*/                   LEA.HI.X R16, R16, R13, R17, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0c20*/                   ISETP.GT.AND.EX P5, PT, R19, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c30*/                   ISETP.GT.U32.AND P6, PT, R30, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0c40*/                   SEL R38, R25, R38, P5 ;
        /*0c50*/                   SEL R37, R16, R37, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c60*/                   ISETP.GT.AND.EX P6, PT, R36.reuse, RZ, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0c70*/                   LDC.64 R16, c[0x0][0x410] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c80*/                   ISETP.GT.U32.AND P5, PT, R33.reuse, RZ, PT ;
        /*0c90*/                   SEL R36, R36, RZ, P6 ;
        /*0ca0*/                   ISETP.GT.AND.EX P5, PT, R34, RZ, PT, P5 ;
        /*0cb0*/                   SEL R35, R30, RZ, P6 ;
        /*0cc0*/                   IMAD R44, R36, UR5, RZ ;
        /*0cd0*/                   SEL R41, R33, RZ, P5 ;
        /*0ce0*/                   SEL R40, R34, RZ, P5 ;
        /*0cf0*/                   IMAD R47, R35, UR4, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d00*/                   LOP3.LUT R30, R39, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d10*/                   IMAD.WIDE.U32 R24, R35, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d20*/                   IADD3 R43, P5, PT, -R43, R22, RZ ;
        /*0d30*/                   ISETP.GT.AND.EX P1, PT, R19, R18, P3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d40*/                   IMAD R44, R40, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d50*/                   IADD3 R40, P6, PT, -R31, R20, RZ ;
        /*0d60*/                   IMAD.X R45, R21, 0x1, ~R30, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0d70*/                   LEA R39, P5, R24, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d80*/                   IMAD.WIDE.U32 R30, R41, UR5, RZ ;
        /*0d90*/                   IMAD.IADD R47, R25, 0x1, R47 ;
        /*0da0*/                   IMAD R25, R41, UR4, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*0db0*/                   LDCU UR4, c[0x0][0x438] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0dc0*/                   IMAD.X R41, R19, 0x1, ~R42, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0dd0*/                   LEA R42, P6, R30, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0de0*/                   IMAD R12, R45, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0df0*/                   LEA.HI.X R47, R24, R13, R47, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0e00*/                   IMAD.IADD R31, R31, 0x1, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0e10*/                   LEA R16, P5, R33, R16, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e20*/                   IMAD.WIDE.U32 R24, R43, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0e30*/                   LEA.HI.X R31, R30, R13, R31, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e40*/                   IMAD R43, R29, R43, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0e50*/                   LEA.HI.X R17, R33, R17, R34, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e60*/                   IMAD R41, R41, R32.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0e70*/                   LEA R12, P6, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e80*/                   IMAD.IADD R13, R25, 0x1, R43 ;
        /*0e90*/                   ISETP.GE.U32.AND P5, PT, R14, R11, PT ;
        /*0ea0*/                   IMAD.WIDE.U32 R32, R40, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0eb0*/                   LEA.HI.X R13, R24, R27, R13, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ec0*/                   IMAD R41, R29, R40, R41 ;
        /*0ed0*/                   ISETP.GE.AND.EX P6, PT, R15, R18.reuse, P2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0ee0*/                   ISETP.GE.U32.AND P2, PT, R20, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ef0*/                   IMAD.IADD R34, R33, 0x1, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0f00*/                   LEA R23, P5, R32.reuse, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0f10*/                   ISETP.GE.AND.EX P2, PT, R19, R18, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0f20*/                   LEA.HI.X R34, R32, R27, R34, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0f30*/                   ISETP.GE.AND P5, PT, R2, R49, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0f40*/                   SEL R32, R23, R42, !P2 ;
        /*0f50*/                   SEL R34, R34, R31, !P2 ;
        /*0f60*/                   ISETP.LT.U32.AND P2, PT, R14, R11, PT ;
        /*0f70*/                   ISETP.GT.AND P5, PT, R2, -0x1, !P5 ;
        /*0f80*/                   P2R R25, PR, RZ, 0x40 ;
        /*0f90*/                   ISETP.LT.AND.EX P6, PT, R15, R18.reuse, P5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*0fa0*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x1 ;
        /*0fb0*/                   ISETP.LT.U32.AND P2, PT, R22, R11.reuse, PT ;
        /*0fc0*/                   P2R R2, PR, RZ, 0x40 ;
        /*0fd0*/                   ISETP.LE.U32.AND P6, PT, R20, R11, PT ;
        /*0fe0*/                   ISETP.LT.AND.EX P2, PT, R21, R18.reuse, P5, P2 ;
        /*0ff0*/                   ISETP.LE.AND.EX P6, PT, R19, R18, P5, P6 ;
        /*1000*/                   P2R R14, PR, RZ, 0x40 ;
        /*1010*/                   ISETP.LT.U32.AND P6, PT, R20, R11, PT ;
        /*1020*/                   ISETP.LT.AND.EX P5, PT, R19, R18, P5, P6 ;
        /*1030*/                   P2R R24, PR, RZ, 0x20 ;
        /*1040*/                   ISETP.NE.AND P5, PT, R14, RZ, PT ;
        /*1050*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*1060*/                   UIMAD UR4, UR4, 0x110, URZ ;
        /*1070*/                   P2R R27, PR, RZ, 0x2 ;
        /*1080*/                   IMAD.SHL.U32 R33, R7, 0x2, RZ ;
        /*1090*/                   P2R R23, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*10a0*/               @P0 LDG.E.64 R14, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*10b0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR4 ;
        /*10c0*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*10d0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 444
        /*10e0*/                   CS2R R30, SRZ ;
        /*10f0*/               @P2 LDG.E.64 R30, desc[UR10][R12.64+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*1100*/                   ISETP.GE.U32.AND P1, PT, R14.reuse, UR4, PT ;
        /*1110*/                   ISETP.GT.U32.AND P3, PT, R14, -0x1, PT ;
        /*1120*/                   ISETP.GE.AND.EX P1, PT, R15.reuse, UR5, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*1130*/                   LDCU.64 UR4, c[0x0][0x3b0] ;
        /*1140*/                   ISETP.GT.AND.EX P1, PT, R15, -0x1, !P1, P3 ;
        /*1150*/                   ISETP.GE.U32.AND P3, PT, R20, R11, PT ;
        /*1160*/                   ISETP.GE.AND.EX P3, PT, R19, R18, P0, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 360
        /*1170*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*1180*/                   ISETP.GE.U32.AND P1, PT, R22, R11, PT ;
        /*1190*/                   ISETP.GE.AND.EX P4, PT, R21.reuse, R18.reuse, P4, P1 ;
        /*11a0*/                   ISETP.GE.AND.EX P1, PT, R21, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*11b0*/                   SEL R20, R39, R12, P1 ;
        /*11c0*/                   SEL R2, R47, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*11d0*/                   IADD3 R20, P6, PT, R33, R20, RZ ;
        /*11e0*/                   IMAD.X R21, RZ, RZ, R2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*11f0*/                   PLOP3.LUT P6, PT, P0, P4, P2, 0xe0, 0x0 ;
        /*1200*/                   P2R R19, PR, RZ, 0x8 ;
        /*1210*/                   ISETP.NE.AND P3, PT, R25, RZ, PT ;
        /*1220*/                   PLOP3.LUT P5, PT, P0, P5, P3, 0xe0, 0x0 ;
        /*1230*/                   P2R R2, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1240*/               @P6 LDG.E.64 R16, desc[UR10][R20.64] ;
        /*1250*/                   ISETP.NE.AND P6, PT, R27, RZ, PT ;
        /*1260*/                   ISETP.NE.AND P5, PT, R23, RZ, PT ;
        /*1270*/                   ISETP.NE.AND P3, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*1280*/                   PLOP3.LUT P6, PT, P0, P6, P5, 0xe0, 0x0 ;
        /*1290*/                   ISETP.NE.AND P5, PT, R24, RZ, PT ;
        /*12a0*/                   PLOP3.LUT P3, PT, P0, P5, P3, 0xe0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*12b0*/                   IADD3 R28, P5, PT, R33, R28, RZ ;
        /*12c0*/                   IMAD.X R29, RZ, RZ, R26, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*12d0*/                   LDC.64 R26, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*12e0*/                   IADD3 R38, P5, PT, R33, R38, RZ ;
        /*12f0*/                   IMAD.X R39, RZ, RZ, R37, P5 ;
        /*1300*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
        /*1310*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*1320*/                   CS2R R24, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1330*/                   CS2R R22, SRZ ;
        /*1340*/                   CS2R R20, SRZ ;
        /*1350*/               @P6 LDG.E.64 R22, desc[UR10][R38.64] ;
        /*1360*/               @P5 LDG.E.64 R18, desc[UR10][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*1370*/                   LEA R26, P5, R35, R26, 0x3 ;
        /*1380*/                   LEA.HI.X R27, R35, R27, R36, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1390*/                   IADD3 R32, P5, PT, R33, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*13a0*/                   CS2R R28, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*13b0*/               @P4 LDG.E.64 R24, desc[UR10][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*13c0*/                   IMAD.X R33, RZ, RZ, R34, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*13d0*/               @P2 LDG.E.64 R28, desc[UR10][R12.64+0x108] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*13e0*/               @P3 LDG.E.64 R20, desc[UR10][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 446
        /*13f0*/                   CS2R R26, SRZ ;
        /*1400*/               @P2 LDG.E.64 R26, desc[UR10][R12.64+0x110] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*1410*/                   IMAD R2, R6, 0x56, RZ ;
        /*1420*/                   SHF.R.U32.HI R2, RZ, 0x8, R2 ;
        /*1430*/                   PRMT R2, R2, 0x9910, RZ ;
        /*1440*/                   IMAD R2, R2, 0x3, RZ ;
        /*1450*/                   IMAD.MOV R2, RZ, RZ, -R2 ;
        /*1460*/                   PRMT R11, R2, 0x7710, RZ ;
        /*1470*/                   IMAD.IADD R2, R6, 0x1, R11 ;
        /*1480*/                   LOP3.LUT P4, R32, R2, 0xff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*1490*/                   LEA R36, P5, R6, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*14a0*/                   ISETP.NE.U32.AND P3, PT, R32.reuse, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*14b0*/                   ISETP.NE.U32.AND P2, PT, R32, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*14c0*/                   IMAD.U32 R2, R16, 0x10000, RZ ;
        /*14d0*/                   IMAD.U32 R11, R17.reuse, 0x10000, RZ ;
        /*14e0*/                   PRMT R17, R17, 0x7632, R17 ;
        /*14f0*/                   IMAD.U32 R17, R17, 0x10000, RZ ;
        /*1500*/                   IMAD.U32 R13, R18, 0x10000, RZ ;
        /*1510*/                   IMAD.U32 R12, R19.reuse, 0x10000, RZ ;
        /*1520*/                   PRMT R19, R19, 0x7632, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1530*/                   FADD R33, R2, R13 ;
        /*1540*/                   FADD R34, R11, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1550*/                   IMAD.U32 R12, R23, 0x10000, RZ ;
        /*1560*/                   IMAD.U32 R2, R19, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*1570*/                   LEA.HI.X R19, R6, UR5, RZ, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 447
        /*1580*/                   SEL R38, R24, R30, P1 ;
        /*1590*/                   SEL R31, R25, R31, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*15a0*/                   LEA R30, P5, R38, R36, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*15b0*/                   IMAD.U32 R13, R21, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*15c0*/                   FADD R37, R12, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*15d0*/                   SEL R12, R24, R28, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*15e0*/                   LEA.HI.X R31, R38, R19, R31, 0x7, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*15f0*/                   SEL R29, R25, R29, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1600*/                   LEA R28, P5, R12, R36, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1610*/                   IMAD.U32 R11, R22, 0x10000, RZ ;
        /*1620*/                   IMAD.U32 R32, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1630*/                   LEA.HI.X R29, R12, R19, R29, 0x7, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1640*/                   FADD R35, R17, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*1650*/                   SEL R12, R24, R26, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1660*/                   FADD R32, R11, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1670*/                   PRMT R2, RZ, 0x7610, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1680*/                   PRMT R11, RZ, 0x7610, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*1690*/                   SEL R25, R25, R27, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*16a0*/                   LEA R24, P1, R12.reuse, R36, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*16b0*/              @!P4 LDG.E.U16 R2, desc[UR10][R30.64] ;
        /*16c0*/                   PRMT R17, RZ, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*16d0*/                   PRMT R13, RZ, 0x7610, R13 ;
        /*16e0*/              @!P4 LDG.E.U16 R11, desc[UR10][R30.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*16f0*/                   LEA.HI.X R25, R12, R19, R25, 0x7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1700*/                   PRMT R12, R21, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1710*/              @!P3 LDG.E.U16 R17, desc[UR10][R28.64] ;
        /*1720*/                   PRMT R21, RZ, 0x7610, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1730*/                   PRMT R19, RZ, 0x7610, R19 ;
        /*1740*/              @!P3 LDG.E.U16 R13, desc[UR10][R28.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1750*/              @!P2 LDG.E.U16 R21, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1760*/              @!P2 LDG.E.U16 R19, desc[UR10][R24.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1770*/                   PRMT R23, R23, 0x7632, R23 ;
        /*1780*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*1790*/                   PRMT R16, R16, 0x7632, R16 ;
        /*17a0*/                   PRMT R18, R18, 0x7632, R18 ;
        /*17b0*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
        /*17c0*/                   PRMT R22, R22, 0x7632, R22 ;
        /*17d0*/                   PRMT R20, R20, 0x7632, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*17e0*/                   FADD R12, R23, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*17f0*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1800*/                   FADD R34, R34, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1810*/                   IMAD.U32 R23, R18, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1820*/                   FADD R32, R33, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1830*/                   IMAD.U32 R22, R22, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1840*/                   LDC R28, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1850*/                   IMAD.U32 R25, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1860*/                   FADD R16, R16, R23 ;
        /*1870*/                   FADD R12, R35, R12 ;
        /*1880*/                   FADD R25, R22, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1890*/                   FMUL R34, R34, 0.25 ;
        /*18a0*/                   FMUL R24, R12, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*18b0*/                   FADD R16, R16, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*18c0*/                   FMUL R26, R32, 0.25 ;
        /*18d0*/                   F2F.BF16.F32 R18, R34 ;
        /*18e0*/                   FMUL R22, R16, 0.25 ;
        /*18f0*/                   F2F.BF16.F32 R20, R24 ;
        /*1900*/                   F2F.BF16.F32 R26, R26 ;
        /*1910*/                   F2F.BF16.F32 R12, R22 ;
        /*1920*/                   IMAD.U32 R18, R18, 0x10000, RZ ;
        /*1930*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1940*/                   FMUL R23, R18, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1950*/                   IMAD.U32 R26, R26, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1960*/                   FMUL R25, R20, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1970*/                   FFMA R23, R26, R26, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1980*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1990*/                   FFMA R16, R12, R12, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*19a0*/                   FADD R16, R23, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19b0*/                   SHFL.BFLY PT, R23, R16, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*19c0*/                   FADD R23, R16, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19d0*/                   SHFL.BFLY PT, R22, R23, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*19e0*/                   FADD R22, R23, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19f0*/                   SHFL.BFLY PT, R25, R22, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a00*/                   FADD R25, R22, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a10*/                   SHFL.BFLY PT, R24, R25, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a20*/                   FADD R24, R25, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a30*/                   SHFL.BFLY PT, R27, R24, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1a40*/                   IMAD.SHL.U32 R16, R0, 0x10, RZ ;
        /*1a50*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a60*/                   FADD R27, R24, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1a70*/                   FFMA R27, R27, 0.0078125, R28 ;
        /*1a80*/                   MUFU.RSQ R27, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1a90*/                   SHF.R.U32.HI R23, RZ, 0x2, R0 ;
        /*1aa0*/                   IMAD.U32 R22, R4, 0x10000, RZ ;
        /*1ab0*/                   LOP3.LUT R16, R16, 0x70, RZ, 0xc0, !PT ;
        /*1ac0*/                   PRMT R4, R4, 0x7632, R4 ;
        /*1ad0*/                   IMAD.U32 R24, R5.reuse, 0x10000, RZ ;
        /*1ae0*/                   LOP3.LUT R16, R16, 0x6, R23.reuse, 0xf8, !PT ;
        /*1af0*/                   PRMT R23, R5, 0x7632, R23 ;
        /*1b00*/                   FADD R5, R22, 1 ;
        /*1b10*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
        /*1b20*/                   FADD R25, R24, 1 ;
        /*1b30*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1b40*/                   FMUL R26, R26, R27.reuse ;
        /*1b50*/                   FMUL R18, R18, R27 ;
        /*1b60*/                   FMUL R26, R26, R5 ;
        /*1b70*/                   FADD R5, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1b80*/                   LOP3.LUT R4, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1b90*/                   FMUL R20, R20, R27.reuse ;
        /*1ba0*/                   FADD R23, R23, 1 ;
        /*1bb0*/                   FMUL R12, R12, R27 ;
        /*1bc0*/                   FMUL R18, R18, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1bd0*/                   IMAD.MOV R25, RZ, RZ, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1be0*/                   FMUL R23, R20, R23 ;
        /*1bf0*/                   FMUL R5, R12, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c00*/                   UMOV UR4, 0x400 ;
        /*1c10*/                   IMAD.SHL.U32 R4, R0, 0x4, RZ ;
        /*1c20*/                   LOP3.LUT R25, R25, 0x82, RZ, 0xc0, !PT ;
        /*1c30*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1c40*/                   F2FP.BF16.F32.PACK_AB R18, R23, R18 ;
        /*1c50*/                   F2FP.BF16.F32.PACK_AB R5, R5, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1c70*/                   LOP3.LUT R25, R25, 0x78, R4.reuse, 0xf8, !PT ;
        /*1c80*/                   PRMT R4, R18, 0x7610, R4 ;
        /*1c90*/                   LOP3.LUT R12, R16, 0x82, RZ, 0x3c, !PT ;
        /*1ca0*/                   PRMT R23, R5, 0x7632, R23 ;
        /*1cb0*/                   PRMT R24, R18, 0x7632, R24 ;
        /*1cc0*/                   LOP3.LUT R20, R25, 0x2, RZ, 0x3c, !PT ;
        /*1cd0*/                   PRMT R27, R18.reuse, 0x7610, R27 ;
        /*1ce0*/                   PRMT R29, R18, 0x7632, R29 ;
        /*1cf0*/                   STS.U16 [R16+UR4], R5 ;
        /*1d00*/                   STS.U16 [R16+UR4+0x8], R4 ;
        /*1d10*/                   STS.U16 [R12+UR4], R23 ;
        /*1d20*/                   STS.U16 [R12+UR4+0x8], R24 ;
        /*1d30*/                   NOP ;
        /*1d40*/                   LDS.U16 R22, [R20+UR4] ;
        /*1d50*/                   LDS.U16 R18, [R25+UR4] ;
        /*1d60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1d70*/                   PRMT R26, R5.reuse, 0x7610, R26 ;
        /*1d80*/                   PRMT R28, R5, 0x7632, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1d90*/                   HADD2.BF16_V2 R2, R2.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1da0*/                   HADD2.BF16_V2 R11, R11.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1db0*/                   HADD2.BF16_V2 R2, R2.H0_H0, R17.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1dc0*/                   HADD2.BF16_V2 R11, R11.H0_H0, R13.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1dd0*/                   STS.U16 [R16+UR4], R26 ;
        /*1de0*/                   STS.U16 [R16+UR4+0x8], R27 ;
        /*1df0*/                   STS.U16 [R12+UR4], R28 ;
        /*1e00*/                   STS.U16 [R12+UR4+0x8], R29 ;
        /*1e10*/                   NOP ;
        /*1e20*/                   LDS.U16 R23, [R25+UR4+0x4] ;
        /*1e30*/                   LDS.U16 R20, [R20+UR4+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e40*/                   HADD2.BF16_V2 R2, R2.H0_H0, R21.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1e50*/                   IMAD.WIDE.U32 R4, R15, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1e60*/                   HADD2.BF16_V2 R19, R11.H0_H0, R19.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1e70*/                   PRMT R19, R19, 0x5410, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1e80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1e90*/                   IMAD.WIDE.U32 R12, P1, R14, 0x78787878, R4 ;
        /*1ea0*/                   IMAD.WIDE.U32 R4, R14, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1eb0*/                   HMUL2.BF16_V2 R22, R19.reuse, R22.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1ec0*/                   IMAD.X R17, RZ, RZ, RZ, P1 ;
        /*1ed0*/                   IADD3 RZ, P1, PT, R5, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*1ee0*/                   HFMA2.BF16_V2 R2, R2.H0_H0, R18.reuse.H0_H0, -R22.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1ef0*/                   IMAD.MOV.U32 R16, RZ, RZ, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*1f00*/                   HFMA2.BF16_V2 R11, R19.H0_H0, R18.H0_H0, R22.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f10*/                   IMAD.WIDE.U32.X R4, R15, 0x78787878, R16, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1f20*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*1f30*/                   IMAD.U32 R11, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f40*/                   IADD3 R19, P1, PT, R4, -0x78787879, RZ ;
        /*1f50*/                   ISETP.LT.AND P2, PT, R15, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1f60*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R11, R11, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1f70*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f80*/                   SEL R19, R19, R4, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*1f90*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1fa0*/                   IADD3.X R13, PT, PT, R5, -0x78787879, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*1fb0*/                   PRMT R4, R11, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1fc0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R23, R20, R23, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1fd0*/                   SEL R2, R13, R5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*1fe0*/                   IMAD.MOV.U32 R5, RZ, RZ, R4 ;
        /*1ff0*/                   PRMT R17, R23, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2000*/                   LDC.64 R12, c[0x0][0x420] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2010*/                   SHF.R.S32.HI R5, RZ, 0x8, R5 ;
        /*2020*/                   SHF.R.S32.HI R17, RZ, 0x8, R17 ;
        /*2030*/                   STS.U8 [R6+UR4], R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2040*/                   SHF.R.S64 R19, R19, 0x7, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2050*/                   STS.U8 [R6+UR4+0x40], R23 ;
        /*2060*/                   STS.U8 [R6+UR4+0x20], R5 ;
        /*2070*/                   STS.U8 [R6+UR4+0x60], R17 ;
        /*2080*/                   NOP ;
        /*2090*/                   LDS R11, [R7+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*20a0*/                   LEA.HI R19, P1, R2, R19, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*20b0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*20c0*/                   LEA.HI.X.SX32 R2, R2, RZ, 0x19, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*20d0*/                   IMAD.MOV.U32 R4, RZ, RZ, R14 ;
        /*20e0*/                   IMAD.MOV.U32 R5, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*20f0*/                   IMAD R16, R2, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2100*/                   IMAD.WIDE.U32 R4, R19, -0x110, R4 ;
        /*2110*/                   IMAD R2, R2, -0x110, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2120*/                   IMAD.WIDE.U32 R12, R19, UR6, R12 ;
        /*2130*/                   IMAD R15, R19, UR4, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2140*/                   IADD3 R2, PT, PT, R5, -R19, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 473
        /*2150*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2160*/                   IMAD.IADD R13, R13, 0x1, R15 ;
        /*2170*/                   IMAD R5, R2, UR7, RZ ;
        /*2180*/                   IMAD.WIDE.U32 R12, R4, UR7, R12 ;
        /*2190*/                   IMAD R5, R4, UR4, R5 ;
        /*21a0*/                   IADD3 R4, P1, PT, R7, R12, RZ ;
        /*21b0*/                   IMAD.X R5, R13, 0x1, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*21c0*/               @P0 STG.E desc[UR10][R4.64], R11 ;
.L_x_2:
	// Work item zero synchronizes after reading history and serially writes the retained raw-state ring suffix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 479
        /*21d0*/                   ISETP.NE.U32.AND P0, PT, R3, RZ, PT ;
        /*21e0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 482
        /*21f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2200*/                   ISETP.GE.AND P0, PT, R10, 0x1, PT ;
        /*2210*/              @!P0 EXIT ;
        /*2220*/                   IMAD.SHL.U32 R2, R0, 0x10, RZ ;
        /*2230*/                   SHF.R.U32.HI R3, RZ, 0x2, R0 ;
        /*2240*/                   LDCU.64 UR14, c[0x0][0x390] ;
        /*2250*/                   S2UR UR9, SR_CgaCtaId ;
        /*2260*/                   IMNMX R31, R10, 0x8, PT ;
        /*2270*/                   IMAD.MOV.U32 R22, RZ, RZ, RZ ;
        /*2280*/                   LOP3.LUT R2, R2, 0x70, RZ, 0xc0, !PT ;
        /*2290*/                   LDCU.64 UR4, c[0x0][0x3e8] ;
        /*22a0*/                   LOP3.LUT R28, R2, 0x6, R3, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*22b0*/                   LDC.64 R14, c[0x0][0x3a0] ;
        /*22c0*/                   LOP3.LUT R2, R0.reuse, 0x1, RZ, 0xc0, !PT ;
        /*22d0*/                   LDCU UR7, c[0x0][0x434] ;
        /*22e0*/                   IMAD.SHL.U32 R0, R0, 0x4, RZ ;
        /*22f0*/                   LOP3.LUT R30, R28, 0x82, RZ, 0x3c, !PT ;
        /*2300*/                   IMAD.MOV R11, RZ, RZ, -R2 ;
        /*2310*/                   LDCU UR13, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*2320*/                   LDC.64 R12, c[0x0][0x3f0] ;
        /*2330*/                   LEA R33, P0, R7, UR14, 0x1 ;
        /*2340*/                   LOP3.LUT R11, R11, 0x82, RZ, 0xc0, !PT ;
        /*2350*/                   UMOV UR8, 0x400 ;
        /*2360*/                   IMNMX R7, R8.reuse, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 488
        /*2370*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR4 ;
        /*2380*/                   LOP3.LUT R32, R11, 0x78, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2390*/                   LDC.64 R4, c[0x0][0x3e0] ;
        /*23a0*/                   IMAD.X R24, RZ, RZ, UR15, P0 ;
        /*23b0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*23c0*/                   IMAD.IADD R8, R8, 0x1, -R31 ;
        /*23d0*/                   USHF.L.U32 UR4, UR7, 0x3, URZ ;
        /*23e0*/                   LOP3.LUT R34, R32, 0x2, RZ, 0x3c, !PT ;
        /*23f0*/                   ULEA UR8, UR9, UR8, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2400*/                   LDC.64 R2, c[0x0][0x3e8] ;
        /*2410*/                   USHF.R.S32.HI UR14, URZ, 0x1f, UR13 ;
        /*2420*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
.L_x_3:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 488
        /*2430*/                   ISETP.GE.AND P0, PT, R8.reuse, R9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*2440*/                   IMAD.MOV.U32 R10, RZ, RZ, -0x1 ;
        /*2450*/                   LEA R16, P1, R8.reuse, R12, 0x3 ;
        /*2460*/                   IMAD.MOV.U32 R11, RZ, RZ, -0x1 ;
        /*2470*/                   ISETP.GT.AND P0, PT, R7, R8, P0 ;
        /*2480*/                   LEA.HI.X.SX32 R17, R8, R13, 0x3, P1 ;
        /*2490*/               @P0 LDG.E.64 R10, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*24a0*/                   ISETP.GT.U32.AND P3, PT, R8, RZ, PT ;
        /*24b0*/                   CS2R R20, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 486
        /*24c0*/                   SHF.R.S32.HI R0, RZ, 0x1f, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*24d0*/                   ISETP.GT.AND.EX P3, PT, R0, RZ, PT, P3 ;
        /*24e0*/                   SEL R26, R0, RZ, P3 ;
        /*24f0*/                   SEL R35, R8, RZ, P3 ;
        /*2500*/                   IMAD R0, R26, UR13, RZ ;
        /*2510*/                   IMAD.WIDE.U32 R16, R35, UR13, RZ ;
        /*2520*/                   IMAD R19, R35, UR14, R0 ;
        /*2530*/                   IMAD.IADD R17, R17, 0x1, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 492
        /*2540*/                   ISETP.GE.U32.AND P1, PT, R10.reuse, UR4, PT ;
        /*2550*/                   ISETP.GT.U32.AND P2, PT, R10, -0x1, PT ;
        /*2560*/                   ISETP.GE.AND.EX P1, PT, R11, UR7, PT, P1 ;
        /*2570*/                   ISETP.GT.AND.EX P1, PT, R11, -0x1, !P1, P2 ;
        /*2580*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2590*/                   LEA R18, P1, R16, R33, 0x1 ;
        /*25a0*/                   LEA.HI.X R19, R16, R24, R17, 0x1, P1 ;
        /*25b0*/               @P0 LDG.E.64 R20, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*25c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 494
        /*25d0*/                   ISETP.GT.U32.AND P1, PT, R10, RZ, PT ;
        /*25e0*/                   ISETP.GT.AND.EX P1, PT, R11, RZ, PT, P1 ;
        /*25f0*/                   SEL R17, R11, RZ, P1 ;
        /*2600*/                   SEL R0, R10, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2610*/                   SHF.R.U32.HI R11, RZ, 0x3, R17.reuse ;
        /*2620*/                   SHF.R.U64 R17, R0.reuse, 0x3, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2630*/                   LOP3.LUT R0, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2640*/                   IMAD R16, R11, R2.reuse, RZ ;
        /*2650*/                   IMAD.WIDE.U32 R10, R17, R2, RZ ;
        /*2660*/                   IMAD R17, R17, UR6, R16 ;
        /*2670*/                   IMAD.IADD R11, R11, 0x1, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2680*/                   IMAD.WIDE.U32 R16, R0, R3, RZ ;
        /*2690*/                   IMAD R0, R0, UR5, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*26a0*/                   PRMT R19, R20, 0x7632, R19 ;
        /*26b0*/                   STS.U16 [R28+UR8], R20 ;
        /*26c0*/                   PRMT R36, R21, 0x7632, R36 ;
        /*26d0*/                   STS.U16 [R28+UR8+0x8], R21 ;
        /*26e0*/                   STS.U16 [R30+UR8], R19 ;
        /*26f0*/                   STS.U16 [R30+UR8+0x8], R36 ;
        /*2700*/                   NOP ;
        /*2710*/                   LDS.U16 R23, [R32+UR8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2720*/                   LEA R19, P1, R10, R4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2730*/                   LDS.U16 R25, [R32+UR8+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2740*/                   LEA.HI.X R11, R10, R5, R11, 0x1, P1 ;
        /*2750*/                   LEA R18, P1, R16.reuse, R19, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2760*/                   LDS.U16 R27, [R34+UR8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2770*/                   LEA.HI.X R19, R16, R11, R0, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2780*/                   LDS.U16 R29, [R34+UR8+0x4] ;
        /*2790*/                   LEA R20, P1, R6, R18, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*27a0*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*27b0*/                   LEA R16, P2, R35, R14, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*27c0*/                   IMAD.X R21, RZ, RZ, R19, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*27d0*/                   LEA.HI.X R17, R35, R15, R26, 0x3, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*27e0*/               @P0 STG.E.U16 desc[UR10][R20.64], R23 ;
        /*27f0*/               @P0 STG.E.U16 desc[UR10][R20.64+0x80], R25 ;
        /*2800*/               @P0 STG.E.U16 desc[UR10][R20.64+0x40], R27 ;
        /*2810*/               @P0 STG.E.U16 desc[UR10][R20.64+0xc0], R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*2820*/               @P0 LDG.E.64 R10, desc[UR10][R16.64] ;
        /*2830*/                   ISETP.EQ.U32.AND P0, PT, R6, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2840*/                   IADD3 R8, PT, PT, R8, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 531
        /*2850*/               @P0 STG.E.64 desc[UR10][R18.64+0x100], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 532
        /*2860*/               @P0 STG.E.64 desc[UR10][R18.64+0x108], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 533
        /*2870*/               @P0 STG.E.64 desc[UR10][R18.64+0x110], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2880*/                   IADD3 R31, P0, PT, R31, -0x1, RZ ;
        /*2890*/                   IADD3.X R22, PT, PT, R22, -0x1, RZ, P0, !PT ;
        /*28a0*/                   ISETP.NE.U32.AND P0, PT, R31, RZ, PT ;
        /*28b0*/                   ISETP.NE.U32.AND.EX P0, PT, R22, RZ, PT, P0 ;
        /*28c0*/               @P0 BRA `(.L_x_3) ;
        /*28d0*/                   EXIT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*28e0*/                   S2R R3, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 267
        /*28f0*/                   UIADD3 UR4, UPT, UPT, UR6, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2900*/                   CS2R R4, SRZ ;
        /*2910*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 269
        /*2920*/                   ULEA.HI UR5, UR4, UR4, URZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2930*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*2940*/                   ULOP3.LUT UR5, UR5, 0xfffffffe, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2950*/                   SHF.R.U32.HI R0, RZ, 0x4, R3 ;
        /*2960*/                   SGXT.U32 R0, R0, 0x1 ;
        /*2970*/                   LOP3.LUT R0, R0, UR5, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 273
        /*2980*/                   ISETP.GE.AND P0, PT, R0.reuse, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 50
        /*2990*/                   LDCU.128 UR12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*29a0*/                   LEA R6, P1, R0.reuse, UR6, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*29b0*/                   LDCU UR6, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*29c0*/                   LEA.HI.X.SX32 R7, R0, UR7, 0x3, P1 ;
        /*29d0*/              @!P0 LDG.E.64 R4, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*29e0*/                   UIADD3 UR4, UPT, UPT, UR4, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*29f0*/                   SHF.R.U32.HI R21, RZ, 0x3, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*2a00*/                   IMAD.SHL.U32 R20, R3.reuse, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 50
        /*2a10*/                   LOP3.LUT R10, R3, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*2a20*/                   USHF.L.U32 UR4, UR4, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2a30*/                   SGXT.U32 R21, R21, 0x1 ;
        /*2a40*/                   LOP3.LUT R2, R3, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*2a50*/                   IMAD.WIDE R8, R0, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*2a60*/                   LOP3.LUT R21, R21, UR4, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*2a70*/                   LOP3.LUT R20, R20, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2a80*/                   LEA R12, P2, R8, UR8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2a90*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 50
        /*2aa0*/                   LEA R11, P1, R4, UR12, 0x7 ;
        /*2ab0*/                   LEA.HI.X R13, R4, UR13, R5, 0x7, P1 ;
        /*2ac0*/                   IMAD.SHL.U32 R4, R10.reuse, 0x2, RZ ;
        /*2ad0*/                   LEA R6, P1, R10, R11, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2ae0*/                   LEA.HI.X R5, R8, UR9, R9, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 275
        /*2af0*/                   IMAD.SHL.U32 R9, R2, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 50
        /*2b00*/                   LEA.HI.X R7, R4, R13, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2b10*/                   IMAD.SHL.U32 R4, R21.reuse, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*2b20*/                   LEA R8, P1, R2, UR14, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2b30*/                   LEA R17, P2, R21, R12, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 51
        /*2b40*/                   LDG.E R23, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*2b50*/                   LEA.HI.X R9, R9, UR15, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2b60*/                   LEA.HI.X.SX32 R5, R4, R5, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 52
        /*2b70*/                   LDG.E R22, desc[UR10][R6.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2b80*/                   LEA R16, P1, R20.reuse, R17, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2b90*/                   CS2R R12, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*2ba0*/                   LDG.E.64 R8, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2bb0*/                   LEA.HI.X R17, R20, R5, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2bc0*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*2bd0*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2be0*/                   CS2R R6, SRZ ;
        /*2bf0*/              @!P0 LDG.E.128 R12, desc[UR10][R16.64] ;
        /*2c00*/              @!P0 LDG.E.128 R4, desc[UR10][R16.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*2c10*/                   S2UR UR5, SR_CgaCtaId ;
        /*2c20*/                   UMOV UR4, 0x400 ;
        /*2c30*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*2c40*/                   IADD3 R43, PT, PT, R20, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*2c50*/                   LOP3.LUT R45, R3.reuse, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*2c60*/                   IMAD.SHL.U32 R42, R3, 0x10, RZ ;
        /*2c70*/                   SHF.R.U32.HI R41, RZ, 0x1, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*2c80*/                   IMAD.SHL.U32 R46, R45.reuse, 0x4, RZ ;
        /*2c90*/                   IMAD R45, R45, 0x20, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*2ca0*/                   SGXT.U32 R41, R41, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*2cb0*/                   IMAD.SHL.U32 R47, R3, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*2cc0*/                   LOP3.LUT R42, R42, 0x10, RZ, 0xe2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2cd0*/                   PRMT R33, R13.reuse, 0x7632, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2ce0*/                   IMAD.U32 R25, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2cf0*/                   PRMT R35, R15.reuse, 0x7632, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d00*/                   IMAD.U32 R27, R15, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d10*/                   PRMT R37, R5.reuse, 0x7632, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d20*/                   IMAD.U32 R29, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d30*/                   PRMT R39, R7.reuse, 0x7632, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d40*/                   IMAD.U32 R31, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d50*/                   PRMT R32, R12.reuse, 0x7632, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d60*/                   IMAD.U32 R24, R12, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d70*/                   PRMT R34, R14.reuse, 0x7632, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d80*/                   IMAD.U32 R26, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d90*/                   PRMT R36, R4.reuse, 0x7632, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2da0*/                   IMAD.U32 R28, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2db0*/                   PRMT R38, R6.reuse, 0x7632, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2dc0*/                   IMAD.U32 R30, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2dd0*/                   FMUL R5, R25, R25 ;
        /*2de0*/                   FMUL R7, R27, R27 ;
        /*2df0*/                   FMUL R11, R29, R29 ;
        /*2e00*/                   FMUL R13, R31, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2e10*/                   IMAD.U32 R33, R33, 0x10000, RZ ;
        /*2e20*/                   IMAD.U32 R35, R35, 0x10000, RZ ;
        /*2e30*/                   IMAD.U32 R37, R37, 0x10000, RZ ;
        /*2e40*/                   IMAD.U32 R39, R39, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e50*/                   FFMA R4, R24, R24, R5 ;
        /*2e60*/                   FFMA R15, R26, R26, R7 ;
        /*2e70*/                   FFMA R12, R28, R28, R11 ;
        /*2e80*/                   FFMA R17, R30, R30, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2e90*/                   IMAD.U32 R32, R32, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2ea0*/                   FMUL R5, R33, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2eb0*/                   IMAD.U32 R34, R34, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2ec0*/                   FMUL R7, R35, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2ed0*/                   IMAD.U32 R36, R36, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2ee0*/                   FMUL R11, R37, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2ef0*/                   IMAD.U32 R38, R38, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2f00*/                   FMUL R13, R39, R39 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2f10*/                   FFMA R5, R32, R32, R5 ;
        /*2f20*/                   FFMA R6, R34, R34, R7 ;
        /*2f30*/                   FFMA R11, R36, R36, R11 ;
        /*2f40*/                   FFMA R14, R38, R38, R13 ;
        /*2f50*/                   FADD R4, R4, R15 ;
        /*2f60*/                   FADD R5, R5, R6 ;
        /*2f70*/                   FADD R17, R12, R17 ;
        /*2f80*/                   FADD R14, R11, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2f90*/                   LDC R15, c[0x0][0x3c8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2fa0*/                   FADD R4, R4, R17 ;
        /*2fb0*/                   FADD R5, R5, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fc0*/                   FADD R6, R4, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2fd0*/                   SHFL.BFLY PT, R5, R6, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fe0*/                   FADD R7, R6, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ff0*/                   SHFL.BFLY PT, R4, R7, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3000*/                   IMAD.U32 R5, R8.reuse, 0x10000, RZ ;
        /*3010*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3020*/                   FADD R11, R7, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3030*/                   SHFL.BFLY PT, R12, R11, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3040*/                   LOP3.LUT R4, R3, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3050*/                   IMAD.SHL.U32 R6, R10, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3060*/                   FADD R10, R5, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3070*/                   ISETP.NE.U32.AND P1, PT, R4.reuse, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3080*/                   IMAD.SHL.U32 R13, R4, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3090*/                   IMAD.U32 R4, R8, 0x10000, RZ ;
        /*30a0*/                   PRMT R8, R9.reuse, 0x7632, R8 ;
        /*30b0*/                   IMAD.U32 R9, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*30c0*/                   STSM.16.M88 [R43], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*30d0*/                   FADD R16, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*30e0*/                   LOP3.LUT R48, R6, R13, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*30f0*/                   NOP ;
        /*3100*/                   LDS.128 R4, [R20+UR4] ;
        /*3110*/                   NOP ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3120*/                   FADD R12, R11, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3130*/                   FADD R17, R9, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3140*/                   STSM.16.M88 [R43], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3150*/                   FFMA R44, R12, 0.0078125, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3160*/                   IMAD.U32 R12, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3170*/                   NOP ;
        /*3180*/                   LDS.128 R8, [R20+UR4] ;
        /*3190*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*31a0*/                   FADD R40, R12, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*31b0*/                   STSM.16.M88 [R43], R17 ;
        /*31c0*/                   NOP ;
        /*31d0*/                   LDS.128 R12, [R20+UR4] ;
        /*31e0*/                   NOP ;
        /*31f0*/                   STSM.16.M88 [R43], R40 ;
        /*3200*/                   NOP ;
        /*3210*/                   LDS.128 R16, [R20+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3220*/                   MUFU.RSQ R44, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3230*/                   LOP3.LUT R43, R45, R46, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3240*/                   LOP3.LUT R40, R41, R42, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3250*/                   LOP3.LUT R41, R48, 0x300, R47, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3260*/                   FMUL R45, R24, R44.reuse ;
        /*3270*/                   FMUL R24, R27, R44.reuse ;
        /*3280*/                   FMUL R47, R32, R44.reuse ;
        /*3290*/                   FMUL R27, R28, R44.reuse ;
        /*32a0*/                   FMUL R32, R35, R44.reuse ;
        /*32b0*/                   FMUL R28, R31, R44.reuse ;
        /*32c0*/                   FMUL R25, R25, R44.reuse ;
        /*32d0*/                   FMUL R33, R33, R44.reuse ;
        /*32e0*/                   FMUL R26, R26, R44.reuse ;
        /*32f0*/                   FMUL R34, R34, R44.reuse ;
        /*3300*/                   FMUL R35, R36, R44.reuse ;
        /*3310*/                   FMUL R29, R29, R44.reuse ;
        /*3320*/                   FMUL R37, R37, R44.reuse ;
        /*3330*/                   FMUL R30, R30, R44.reuse ;
        /*3340*/                   FMUL R38, R38, R44.reuse ;
        /*3350*/                   FMUL R44, R39, R44 ;
        /*3360*/                   FMUL R27, R27, R6 ;
        /*3370*/                   FMUL R28, R28, R15 ;
        /*3380*/                   FMUL R4, R45, R4 ;
        /*3390*/                   FMUL R5, R26, R5 ;
        /*33a0*/                   FMUL R47, R47, R8 ;
        /*33b0*/                   FMUL R34, R34, R9 ;
        /*33c0*/                   FMUL R25, R25, R12 ;
        /*33d0*/                   FMUL R24, R24, R13 ;
        /*33e0*/                   FMUL R6, R33, R16 ;
        /*33f0*/                   FMUL R15, R32, R17 ;
        /*3400*/                   FMUL R7, R30, R7 ;
        /*3410*/                   FMUL R10, R35, R10 ;
        /*3420*/                   FMUL R38, R38, R11 ;
        /*3430*/                   FMUL R29, R29, R14 ;
        /*3440*/                   FMUL R8, R37, R18 ;
        /*3450*/                   FMUL R19, R44, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3460*/                   F2FP.BF16.F32.PACK_AB R12, R47, R4 ;
        /*3470*/                   F2FP.BF16.F32.PACK_AB R14, R34, R5 ;
        /*3480*/                   F2FP.BF16.F32.PACK_AB R13, R6, R25 ;
        /*3490*/                   F2FP.BF16.F32.PACK_AB R15, R15, R24 ;
        /*34a0*/                   IADD3 R43, PT, PT, R43, UR4, RZ ;
        /*34b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 52
        /*34c0*/                   PRMT R50, R23, 0x7632, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*34d0*/                   F2FP.BF16.F32.PACK_AB R16, R10, R27 ;
        /*34e0*/                   F2FP.BF16.F32.PACK_AB R18, R38, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 52
        /*34f0*/                   PRMT R5, R22, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3500*/                   F2FP.BF16.F32.PACK_AB R17, R8, R29 ;
        /*3510*/                   F2FP.BF16.F32.PACK_AB R19, R19, R28 ;
        /*3520*/                   LOP3.LUT R4, R41, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3530*/                   SEL R42, R23, R50, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3540*/                   SEL R8, R22, R5, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3550*/                   SEL R23, R50, R23, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3560*/                   SEL R24, R5, R22, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3570*/                   STSM.16.MT88.4 [R43], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3580*/                   LOP3.LUT R25, R42, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3590*/                   STSM.16.MT88.4 [R43+0x80], R16 ;
        /*35a0*/                   NOP ;
        /*35b0*/                   LDS.128 R4, [R4+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*35c0*/                   LOP3.LUT R27, R8, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*35d0*/                   LOP3.LUT R22, R40, 0x10, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*35e0*/                   LDS.128 R8, [R41+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*35f0*/                   LOP3.LUT R23, R23, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3600*/                   LOP3.LUT R29, R24, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3610*/                   SHFL.IDX PT, R25, R25, R40, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3620*/                   SHFL.IDX PT, R27, R27, R40, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3630*/                   SHFL.IDX PT, R14, R23, R22, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3640*/                   SHFL.IDX PT, R16, R29, R22, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3650*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3660*/                   LOP3.LUT P1, RZ, R3, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3670*/                   SHF.R.S32.HI R12, RZ, 0x4, R3.reuse ;
        /*3680*/                   SHF.R.S32.HI R3, RZ, 0x3, R3 ;
        /*3690*/                   SGXT R12, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*36a0*/                   SEL R13, R25, R14, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*36b0*/                   SEL R18, R27, R16, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*36c0*/                   SEL R15, R14, R25, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*36d0*/                   PRMT R14, R18, 0x5410, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*36e0*/                   SEL R16, R16, R27, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*36f0*/                   LOP3.LUT R24, R12, 0x81, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3700*/                   HMUL2.BF16_V2 R12, R14.reuse, R4.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3710*/                   SGXT R3, R3, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3720*/                   HMUL2.BF16_V2 R14, R14, R5.H0_H0 ;
        /*3730*/                   PRMT R17, R16, 0x5410, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3740*/                   HFMA2.BF16_V2 R19, R13.reuse.H0_H0, R8.reuse.H0_H0, -R12.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3750*/                   LOP3.LUT R3, R24, 0x102, R3, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3760*/                   HFMA2.BF16_V2 R22, R13.H0_H0, R9.reuse.H0_H0, -R14.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3770*/                   PRMT R4, R4, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3780*/                   HFMA2.BF16_V2 R23, R18.reuse.H0_H0, R8.H0_H0, R12.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3790*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*37a0*/                   HMUL2.BF16_V2 R13, R17.reuse, R6.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*37b0*/                   PRMT R6, R5, 0x7632, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*37c0*/                   HFMA2.BF16_V2 R24, R18.H0_H0, R9.H0_H0, R14.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*37d0*/                   PRMT R9, R9, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*37e0*/                   HMUL2.BF16_V2 R17, R17, R7.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*37f0*/                   PRMT R7, R6, 0x7632, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3800*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3810*/                   IMAD.U32 R5, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3820*/                   IMAD.U32 R9, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3830*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3840*/                   HFMA2.BF16_V2 R25, R16.H0_H0, R10.reuse.H0_H0, R13.reuse.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3850*/                   PRMT R12, R11, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3860*/                   HFMA2.BF16_V2 R14, R15.H0_H0, R10.H0_H0, -R13.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3870*/                   IMAD.U32 R13, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3880*/                   HFMA2.BF16_V2 R18, R15.H0_H0, R11.reuse.H0_H0, -R17.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3890*/                   HFMA2.BF16_V2 R16, R16.H0_H0, R11.H0_H0, R17.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*38a0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R11, R5, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*38b0*/                   PRMT R7, R7, 0x7632, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*38c0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R8, R6, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*38d0*/                   PRMT R4, R19, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*38e0*/                   PRMT R6, R23, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*38f0*/                   IMAD.U32 R15, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3900*/                   PRMT R10, R10, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3910*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3920*/                   PRMT R5, R22, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3930*/                   IMAD.U32 R9, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3940*/                   PRMT R7, R24, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3950*/                   IMAD.U32 R10, R10, 0x10000, RZ ;
        /*3960*/                   IMAD.U32 R6, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3970*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R9, R9, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3980*/                   IMAD.U32 R7, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3990*/                   PRMT R4, R14, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*39a0*/                   PRMT R5, R25, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*39b0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R13, R13, R10, RZ ;
        /*39c0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R6, R7, R6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*39d0*/                   IMAD.U32 R7, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*39e0*/                   PRMT R4, R18, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*39f0*/                   IMAD.U32 R10, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3a00*/                   PRMT R5, R16, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3a10*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*3a20*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3a30*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R7, R10, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3a40*/                   IMAD.U32 R5, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3a50*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R12, R15, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3a60*/                   PRMT R15, R11, 0x9910, RZ ;
        /*3a70*/                   PRMT R10, R9, 0x9910, RZ ;
        /*3a80*/                   PRMT R14, R6, 0x9910, RZ ;
        /*3a90*/                   PRMT R16, R8, 0x9910, RZ ;
        /*3aa0*/                   STS.U8 [R2+UR4+0x40], R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3ab0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R4, R5, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3ac0*/                   SHF.R.S32.HI R15, RZ, 0x8, R15 ;
        /*3ad0*/                   SHF.R.S32.HI R5, RZ, 0x8, R10 ;
        /*3ae0*/                   SHF.R.S32.HI R10, RZ, 0x8, R14 ;
        /*3af0*/                   IMAD.MOV.U32 R14, RZ, RZ, R16 ;
        /*3b00*/                   LOP3.LUT R11, R2, 0x102, RZ, 0x3c, !PT ;
        /*3b10*/                   PRMT R16, R7, 0x9910, RZ ;
        /*3b20*/                   STS.U8 [R2+UR4], R9 ;
        /*3b30*/                   SHF.R.S32.HI R14, RZ, 0x8, R14 ;
        /*3b40*/                   STS.U8 [R2+UR4+0x60], R15 ;
        /*3b50*/                   STS.U8 [R2+UR4+0x20], R5 ;
        /*3b60*/                   IMAD.MOV.U32 R9, RZ, RZ, R16 ;
        /*3b70*/                   STS.U8 [R11+UR4+0x20], R10 ;
        /*3b80*/                   PRMT R15, R13, 0x9910, RZ ;
        /*3b90*/                   LOP3.LUT R16, R2, 0x81, RZ, 0x3c, !PT ;
        /*3ba0*/                   STS.U8 [R11+UR4], R6 ;
        /*3bb0*/                   PRMT R10, R12, 0x9910, RZ ;
        /*3bc0*/                   STS.U8 [R11+UR4+0x40], R8 ;
        /*3bd0*/                   IMAD.MOV.U32 R5, RZ, RZ, R15 ;
        /*3be0*/                   SHF.R.S32.HI R9, RZ, 0x8, R9 ;
        /*3bf0*/                   PRMT R6, R4, 0x9910, RZ ;
        /*3c00*/                   STS.U8 [R11+UR4+0x60], R14 ;
        /*3c10*/                   LOP3.LUT R15, R2, 0x183, RZ, 0x3c, !PT ;
        /*3c20*/                   IMAD.MOV.U32 R8, RZ, RZ, R10 ;
        /*3c30*/                   STS.U8 [R16+UR4], R7 ;
        /*3c40*/                   SHF.R.S32.HI R5, RZ, 0x8, R5 ;
        /*3c50*/                   SHF.R.S32.HI R2, RZ, 0x8, R6 ;
        /*3c60*/                   STS.U8 [R16+UR4+0x20], R9 ;
        /*3c70*/                   SHF.R.S32.HI R6, RZ, 0x8, R8 ;
        /*3c80*/                   LOP3.LUT R7, R3, R20, RZ, 0xfc, !PT ;
        /*3c90*/                   STS.U8 [R16+UR4+0x40], R13 ;
        /*3ca0*/                   LOP3.LUT R9, R7.reuse, 0x2, RZ, 0x3c, !PT ;
        /*3cb0*/                   LOP3.LUT R3, R7, 0x3, RZ, 0x3c, !PT ;
        /*3cc0*/                   LOP3.LUT R8, R7, 0x1, RZ, 0x3c, !PT ;
        /*3cd0*/                   STS.U8 [R16+UR4+0x60], R5 ;
        /*3ce0*/                   STS.U8 [R15+UR4], R4 ;
        /*3cf0*/                   STS.U8 [R15+UR4+0x20], R2 ;
        /*3d00*/                   STS.U8 [R15+UR4+0x40], R12 ;
        /*3d10*/                   STS.U8 [R15+UR4+0x60], R6 ;
        /*3d20*/                   NOP ;
        /*3d30*/                   LDS.U8 R5, [R3+UR4] ;
        /*3d40*/                   LDS.U8 R4, [R9+UR4] ;
        /*3d50*/                   LDS.U8 R6, [R8+UR4] ;
        /*3d60*/                   LDS.U8 R11, [R7+UR4] ;
        /*3d70*/                   LDS.U8 R10, [R3+UR4+0x4] ;
        /*3d80*/                   LDS.U8 R14, [R3+UR4+0x8] ;
        /*3d90*/                   LDS.U8 R18, [R3+UR4+0xc] ;
        /*3da0*/                   LDS.U8 R13, [R9+UR4+0x4] ;
        /*3db0*/                   LDS.U8 R17, [R9+UR4+0x8] ;
        /*3dc0*/                   LDS.U8 R23, [R9+UR4+0xc] ;
        /*3dd0*/                   LDS.U8 R12, [R8+UR4+0x4] ;
        /*3de0*/                   LDS.U8 R15, [R7+UR4+0x4] ;
        /*3df0*/                   LDS.U8 R16, [R8+UR4+0x8] ;
        /*3e00*/                   LDS.U8 R19, [R7+UR4+0x8] ;
        /*3e10*/                   LDS.U8 R22, [R8+UR4+0xc] ;
        /*3e20*/                   LDS.U8 R25, [R7+UR4+0xc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3e30*/                   LDCU.128 UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3e40*/                   PRMT R4, R4, 0x3340, R5 ;
        /*3e50*/                   PRMT R11, R11, 0x3340, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3e60*/                   IMAD.WIDE R2, R0, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3e70*/                   IMAD R21, R21, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3e80*/                   IADD3 R9, P1, P2, R21, UR4, R2 ;
        /*3e90*/                   SHF.R.S32.HI R21, RZ, 0x1f, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3ea0*/                   PRMT R5, R13, 0x3340, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3eb0*/                   IADD3.X R21, PT, PT, R21, UR5, R3, P1, P2 ;
        /*3ec0*/                   IADD3 R20, P1, PT, R20, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3ed0*/                   PRMT R12, R15, 0x3340, R12 ;
        /*3ee0*/                   PRMT R6, R17, 0x3340, R14 ;
        /*3ef0*/                   PRMT R19, R19, 0x3340, R16 ;
        /*3f00*/                   PRMT R7, R23, 0x3340, R18 ;
        /*3f10*/                   PRMT R22, R25, 0x3340, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3f20*/                   IMAD.X R21, RZ, RZ, R21, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3f30*/                   PRMT R4, R11, 0x5410, R4 ;
        /*3f40*/                   PRMT R5, R12, 0x5410, R5 ;
        /*3f50*/                   PRMT R6, R19, 0x5410, R6 ;
        /*3f60*/                   PRMT R7, R22, 0x5410, R7 ;
        /*3f70*/               @P0 EXIT ;
        /*3f80*/                   STG.E.128 desc[UR10][R20.64], R4 ;
	// Compressor work CTA looks up its request and group; inactive metadata entries return.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 324
        /*3f90*/                   EXIT ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 192
        /*3fa0*/                   UIADD3 UR6, UPT, UPT, -UR4, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*3fb0*/                   LDCU.64 UR14, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*3fc0*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*3fd0*/                   LDC.64 R20, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*3fe0*/                   UIMAD.WIDE UR4, UR6, 0x38e38e39, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*3ff0*/                   LDCU.64 UR18, c[0x0][0x458] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*4000*/                   USHF.R.U32.HI UR4, URZ, 0x1f, UR5 ;
	// Reduce the squared input and compute reciprocal RMS. Preserve BF16 rounding on the rotated inputs.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4010*/                   LDC R28, c[0x0][0x460] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*4020*/                   ULEA.HI.SX32 UR7, UR5, UR4, 0x1e ;
        /*4030*/                   USHF.R.S32.HI UR8, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4040*/                   USHF.L.U32 UR9, UR7, 0x3, URZ ;
        /*4050*/                   USHF.L.U64.HI UR12, UR7, 0x3, UR8 ;
        /*4060*/                   UIADD3 UR4, UP0, UPT, UR9, UR14, URZ ;
        /*4070*/                   UIADD3.X UR5, UPT, UPT, UR12, UR15, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4080*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4090*/                   LDCU.64 UR14, c[0x0][0x440] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*40a0*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*40b0*/                   LDCU UR4, c[0x0][0x448] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*40c0*/                   LDG.E.64 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 194
        /*40d0*/                   UIMAD UR6, UR7, -0x12, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*40e0*/                   LOP3.LUT R0, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 199
        /*40f0*/                   UISETP.GT.AND UP1, UPT, UR6, 0xf, UPT ;
        /*4100*/                   UISETP.GE.AND UP0, UPT, UR6, 0x10, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*4110*/                   IMAD.SHL.U32 R8, R0, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4120*/                   UIMAD.WIDE UR4, UR7, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4130*/                   @!UP1 LDCU UR18, c[0x0][0x450] ;
        /*4140*/                   @!UP1 LDCU UR19, c[0x0][0x454] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4150*/                   ULEA UR14, UP1, UR4, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*4160*/                   @!UP0 USHF.L.U32 UR16, UR6, 0x9, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4170*/                   ULEA.HI.X UR15, UR4, UR15, UR5, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*4180*/                   @UP0 USHF.L.U32 UR4, UR6, 0x8, URZ ;
        /*4190*/                   @UP0 ULEA UR5, UP1, UR6, UR14, 0x9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*41a0*/                   IMAD.U32 R2, RZ, RZ, UR18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*41b0*/                   @UP0 ULEA.HI.X UR13, UR4, UR15, URZ, 0x1, UP1 ;
        /*41c0*/                   @UP0 UIADD3 UR4, UP1, UPT, UR5, 0x2000, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*41d0*/                   IMAD.U32 R3, RZ, RZ, UR19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*41e0*/                   @UP0 UIADD3.X UR5, UPT, UPT, URZ, UR13, URZ, UP1, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 208
        /*41f0*/                   IMAD.WIDE.U32 R18, R0, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*4200*/                   @!UP0 ULEA UR4, UP1, UR6, UR14, 0xa ;
        /*4210*/                   @!UP0 ULEA.HI.X.SX32 UR5, UR16, UR15, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4220*/                   LDG.E.U16 R10, desc[UR10][R18.64] ;
        /*4230*/                   IMAD.U32 R22, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4240*/                   LDG.E.U16 R24, desc[UR10][R18.64+0x40] ;
        /*4250*/                   IMAD.U32 R23, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*4260*/                   LEA R20, P0, R4, R20, 0x7 ;
        /*4270*/                   LEA.HI.X R21, R4, R21, R5, 0x7, P0 ;
	// Read full RMSNorm weights and reload rotated halves under the rotary layout. Main source values are likewise loaded twice at lines 223–227.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 207
        /*4280*/                   IMAD.WIDE.U32 R4, R8, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*4290*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*42a0*/                   LDG.E.128 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 223
        /*42b0*/                   IMAD.WIDE.U32 R2, R8, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*42c0*/                   LDG.E.U16 R9, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*42d0*/                   LDG.E.U16 R11, desc[UR10][R20.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 222
        /*42e0*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*42f0*/                   LDG.E.128 R12, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 226
        /*4300*/                   IMAD.WIDE.U32 R22, R0, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4310*/                   LDG.E.U16 R29, desc[UR10][R22.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4320*/                   LDG.E.U16 R16, desc[UR10][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4330*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
        /*4340*/                   FADD R24, R24, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4350*/                   PRMT R18, R12.reuse, 0x7632, R18 ;
        /*4360*/                   IMAD.U32 R25, R12, 0x10000, RZ ;
        /*4370*/                   PRMT R12, R13.reuse, 0x7632, R12 ;
        /*4380*/                   IMAD.U32 R26, R13, 0x10000, RZ ;
        /*4390*/                   PRMT R13, R14.reuse, 0x7632, R13 ;
        /*43a0*/                   IMAD.U32 R17, R14, 0x10000, RZ ;
        /*43b0*/                   PRMT R14, R15.reuse, 0x7632, R14 ;
        /*43c0*/                   IMAD.U32 R21, R18, 0x10000, RZ ;
        /*43d0*/                   IMAD.U32 R15, R15, 0x10000, RZ ;
        /*43e0*/                   IMAD.U32 R27, R12, 0x10000, RZ ;
        /*43f0*/                   IMAD.U32 R18, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4400*/                   FMUL R12, R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4410*/                   IMAD.U32 R22, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4420*/                   FMUL R20, R15, R15 ;
        /*4430*/                   FMUL R14, R27, R27 ;
        /*4440*/                   FMUL R13, R18, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4450*/                   FFMA R12, R25, R25, R12 ;
        /*4460*/                   FFMA R19, R17, R17, R20 ;
        /*4470*/                   FFMA R14, R21, R21, R14 ;
        /*4480*/                   FFMA R13, R22, R22, R13 ;
        /*4490*/                   FADD R12, R12, R19 ;
        /*44a0*/                   FADD R13, R14, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*44b0*/                   FADD R12, R12, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*44c0*/                   SHFL.BFLY PT, R13, R12, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*44d0*/                   FADD R13, R12, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*44e0*/                   SHFL.BFLY PT, R14, R13, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*44f0*/                   FADD R14, R13, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4500*/                   SHFL.BFLY PT, R19, R14, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4510*/                   FADD R19, R14, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4520*/                   SHFL.BFLY PT, R20, R19, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4530*/                   FADD R20, R19, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4540*/                   SHFL.BFLY PT, R23, R20, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4550*/                   IMAD.U32 R29, R29, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4560*/                   FADD R23, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4570*/                   FFMA R23, R23, 0.00390625, R28 ;
        /*4580*/                   MUFU.RSQ R28, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4590*/                   PRMT R12, R4.reuse, 0x7632, R12 ;
        /*45a0*/                   IMAD.U32 R14, R5, 0x10000, RZ ;
        /*45b0*/                   IMAD.U32 R13, R4, 0x10000, RZ ;
        /*45c0*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*45d0*/                   FADD R20, R14, 1 ;
        /*45e0*/                   FADD R13, R13, 1 ;
        /*45f0*/                   FADD R14, R12, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4600*/                   FMUL R29, R28, R29 ;
        /*4610*/                   FMUL R24, R24, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4620*/                   FMUL R12, R25, R28.reuse ;
        /*4630*/                   FMUL R21, R21, R28.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4640*/                   PRMT R4, R5, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4650*/                   FMUL R23, R26, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4660*/                   PRMT R5, R6, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4670*/                   F2F.BF16.F32 R24, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4680*/                   FMUL R12, R13, R12 ;
        /*4690*/                   FMUL R13, R14, R21 ;
        /*46a0*/                   FMUL R14, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*46b0*/                   IMAD.U32 R19, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*46c0*/                   IMAD.U32 R20, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*46d0*/                   IMAD.U32 R23, R16, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*46e0*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
        /*46f0*/                   IMAD.U32 R5, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4700*/                   FMUL R17, R17, R28.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4710*/                   FMUL R23, R28, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4720*/                   FADD R10, R19, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4730*/                   FADD R20, R20, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4740*/                   PRMT R6, R7, 0x7632, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4750*/                   FMUL R27, R27, R28.reuse ;
        /*4760*/                   FMUL R22, R22, R28.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4770*/                   FADD R4, R4, 1 ;
        /*4780*/                   FADD R5, R5, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4790*/                   FMUL R16, R15, R28 ;
        /*47a0*/                   FMUL R10, R10, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*47b0*/                   FMUL R20, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*47c0*/                   FMUL R15, R4, R27 ;
        /*47d0*/                   FMUL R17, R5, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*47e0*/                   IMAD.U32 R7, R7, 0x10000, RZ ;
        /*47f0*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*4800*/                   IMAD.U32 R5, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4810*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*4820*/                   IMAD.U32 R4, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4830*/                   FMUL R21, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4840*/                   F2FP.BF16.F32.PACK_AB R20, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4850*/                   FADD R7, R7, 1 ;
        /*4860*/                   FADD R6, R6, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*4870*/                   FMUL R18, R5, R24.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*4880*/                   FMUL R4, R4, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4890*/                   FMUL R16, R7, R16 ;
        /*48a0*/                   FMUL R19, R6, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*48b0*/                   FHFMA.BF16 R28, R9, R20.reuse, -R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*48c0*/                   FHFMA.BF16 R29, R11, R20, R4 ;
        /*48d0*/                   BRA.U !UP0, `(.L_x_4) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 233
        /*48e0*/                   LDCU.64 UR4, c[0x0][0x490] ;
        /*48f0*/                   UIADD3 UR4, UP0, UPT, UR9, UR4, URZ ;
        /*4900*/                   UIADD3.X UR5, UPT, UPT, UR12, UR5, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*4910*/                   IMAD.U32 R20, RZ, RZ, UR4 ;
        /*4920*/                   IMAD.U32 R21, RZ, RZ, UR5 ;
        /*4930*/                   LDG.E.64 R20, desc[UR10][R20.64] ;
        /*4940*/                   ISETP.GE.AND P0, PT, R21, RZ, PT ;
        /*4950*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 245
        /*4960*/                   LDG.E.128 R4, desc[UR10][R2.64+0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4970*/                   IMAD.WIDE.U32 R22, R21, -0xf0f0f0f, RZ ;
        /*4980*/                   LDCU.64 UR8, c[0x0][0x480] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*4990*/                   LDC R18, c[0x0][0x488] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*49a0*/                   F2FP.BF16.F32.PACK_AB R12, R13, R12 ;
        /*49b0*/                   UIADD3 UR6, UPT, UPT, UR6, -0x10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*49c0*/                   IMAD.WIDE.U32 R24, P0, R20.reuse, -0xf0f0f10, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*49d0*/                   F2FP.BF16.F32.PACK_AB R13, R15, R14 ;
        /*49e0*/                   F2FP.BF16.F32.PACK_AB R14, R17, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*49f0*/                   IMAD.WIDE.U32 R22, R20, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4a00*/                   F2FP.BF16.F32.PACK_AB R15, R19, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4a10*/                   IMAD.X R27, RZ, RZ, RZ, P0 ;
        /*4a20*/                   IADD3 RZ, P0, PT, R23, R24, RZ ;
        /*4a30*/                   IMAD.MOV.U32 R26, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4a40*/                   LDC.64 R24, c[0x0][0x478] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4a50*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR8 ;
        /*4a60*/                   IMAD.WIDE.U32.X R22, R21, -0xf0f0f10, R26, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4a70*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4a80*/                   SHF.R.U64 R9, R22, 0xa, R23.reuse ;
        /*4a90*/                   SHF.R.U32.HI R22, RZ, 0xa, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4aa0*/                   IMAD.WIDE.U32 R20, R9, -0x440, R20 ;
        /*4ab0*/                   IMAD R2, R22.reuse, -0x440, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4ac0*/                   IMAD R22, R22, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4ad0*/                   IADD3 R2, PT, PT, R21, -R9, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4ae0*/                   IMAD R11, R9, UR4, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4af0*/                   IMAD R21, R2, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4b00*/                   IMAD.WIDE.U32 R2, R9, UR8, RZ ;
        /*4b10*/                   IMAD.IADD R11, R3, 0x1, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4b20*/                   LEA R9, P0, R2, R24, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4b30*/                   IMAD R23, R20.reuse, UR5, R21 ;
        /*4b40*/                   IMAD.WIDE.U32 R20, R20, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4b50*/                   LEA.HI.X R11, R2, R25, R11, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4b60*/                   ISETP.GT.U32.AND P0, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*4b70*/                   IMAD R3, R18, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4b80*/                   LEA R18, P1, R20, R9, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4b90*/                   IMAD.IADD R2, R21, 0x1, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4ba0*/                   LEA R9, P2, R3.reuse, R18, 0x1 ;
        /*4bb0*/                   LEA.HI.X R20, R20, R11, R2, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4bc0*/                   LEA R8, P1, R8, R9.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4bd0*/                   LEA.HI.X.SX32 R3, R3, R20, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4be0*/                   LEA R2, P3, R0, R9, 0x1 ;
        /*4bf0*/                   F2FP.BF16.F32.PACK_AB R0, R29, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4c00*/                   IMAD.X R9, RZ, RZ, R3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4c10*/                   IMAD.X R3, RZ, RZ, R3, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4c20*/                   PRMT R10, R0, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4c30*/               @P0 STG.E.128 desc[UR10][R8.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4c40*/                   STG.E.U16 desc[UR10][R2.64], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4c50*/                   STG.E.U16 desc[UR10][R2.64+0x40], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 255
        /*4c60*/                   STG.E.128 desc[UR10][R8.64+0x200], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*4c70*/                   EXIT ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*4c80*/                   LDCU.64 UR12, c[0x0][0x468] ;
        /*4c90*/                   IMAD.SHL.U32 R11, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4ca0*/                   ISETP.GT.U32.AND P2, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*4cb0*/                   LDC.64 R8, c[0x0][0x470] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*4cc0*/                   USHF.L.U32 UR9, UR6, 0x8, URZ ;
        /*4cd0*/                   F2FP.BF16.F32.PACK_AB R28, R29, R28 ;
        /*4ce0*/                   UIMAD.WIDE UR4, UR6, 0x100, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4cf0*/                   F2FP.BF16.F32.PACK_AB R20, R13, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*4d00*/                   ULEA UR6, UP0, UR7, UR9, 0xc ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4d10*/                   F2FP.BF16.F32.PACK_AB R21, R15, R14 ;
        /*4d20*/                   F2FP.BF16.F32.PACK_AB R22, R17, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*4d30*/                   ULEA.HI.X UR5, UR7, UR5, UR8, 0xc, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4d40*/                   F2FP.BF16.F32.PACK_AB R23, R19, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*4d50*/                   USHF.L.U32 UR7, UR6, 0x1, URZ ;
        /*4d60*/                   USHF.L.U64.HI UR6, UR6, 0x1, UR5 ;
        /*4d70*/                   UIADD3 UR4, UP0, UPT, UR7, UR12, URZ ;
        /*4d80*/                   UIADD3.X UR5, UPT, UPT, UR6, UR13, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4d90*/                   IADD3 R6, P0, PT, R11, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4da0*/                   LEA R4, P1, R0, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4db0*/                   PRMT R0, R28, 0x7632, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4dc0*/                   IMAD.X R7, RZ, RZ, UR5, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4dd0*/                   IMAD.X R5, RZ, RZ, UR5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4de0*/               @P2 STG.E.128 desc[UR10][R6.64], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4df0*/                   STG.E.U16 desc[UR10][R4.64], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4e00*/                   STG.E.U16 desc[UR10][R4.64+0x40], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 264
        /*4e10*/                   LDG.E.128 R12, desc[UR10][R2.64+0x200] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*4e20*/                   IADD3 R8, P0, P1, R11, UR7, R8 ;
        /*4e30*/                   IADD3.X R9, PT, PT, RZ, UR6, R9, P0, P1 ;
        /*4e40*/                   STG.E.128 desc[UR10][R8.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 262
        /*4e50*/                   EXIT ;
.L_x_5:
        /*4e60*/                   BRA `(.L_x_5);
        /*4e70*/                   NOP;
        /*4e80*/                   NOP;
        /*4e90*/                   NOP;
        /*4ea0*/                   NOP;
        /*4eb0*/                   NOP;
        /*4ec0*/                   NOP;
        /*4ed0*/                   NOP;
        /*4ee0*/                   NOP;
        /*4ef0*/                   NOP;
.L_x_6:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
