// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
// PTX ptx/triton/_qsa_prepare_kernel/035c1b39.ptx
// PTX SHA-256 e2ea70edc69d9f4a61161fc0bee7c708507fa51d3082e6094149982bd7b01ca6
// Resources are 56 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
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
        /*0010*/                   LDCU UR16, c[0x0][0x430] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 186
        /*0020*/                   S2UR UR6, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 187
        /*0030*/                   LDCU UR5, c[0x0][0x43c] ;
        /*0040*/                   LDCU.64 UR10, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 185
        /*0050*/                   PREEXIT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0060*/                   UIADD3 UR4, UPT, UPT, UR16, 0x1, URZ ;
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
        /*0100*/                   LDCU.64 UR12, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 331
        /*0110*/                   USHF.L.U32 UR4, UR6, 0x1, URZ ;
        /*0120*/                   ULEA UR6, UP0, UR6, UR8, 0x3 ;
        /*0130*/                   ULEA.HI.X.SX32 UR4, UR4, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 333
        /*0140*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*0150*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0160*/                   LOP3.LUT R8, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0170*/                   LEA R4, P0, R8.reuse, UR12, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0180*/                   IMAD.SHL.U32 R9, R8, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0190*/                   LEA.HI.X R5, R9, UR13, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 330
        /*01a0*/                   LDG.E.64 R4, desc[UR10][R4.64] ;
        /*01b0*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 333
        /*01c0*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
        /*01d0*/                   ISETP.GE.AND P0, PT, R2, RZ, PT ;
        /*01e0*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 336
        /*01f0*/                   LDC.64 R6, c[0x0][0x400] ;
        /*0200*/                   LDC.64 R14, c[0x0][0x408] ;
        /*0210*/                   LEA R6, P0, R2, R6, 0x2 ;
        /*0220*/                   LEA.HI.X R7, R2, R7, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*0230*/                   LDG.E R10, desc[UR10][R6.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 337
        /*0240*/                   LDG.E R11, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*0250*/                   LEA R14, P0, R10, R14, 0x3 ;
        /*0260*/                   LEA.HI.X.SX32 R15, R10, R15, 0x3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0270*/                   LDG.E.64 R14, desc[UR10][R14.64+-0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*0280*/                   IMAD.IADD R12, R10, 0x1, -R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0290*/                   SHF.R.S32.HI R13, RZ, 0x1f, R12 ;
        /*02a0*/                   IADD3 R20, P0, PT, -R12, R14, RZ ;
        /*02b0*/                   IADD3 R17, P1, PT, R14, 0x1, RZ ;
        /*02c0*/                   IMAD.X R21, R15, 0x1, ~R13, P0 ;
        /*02d0*/                   IADD3 R13, P0, PT, R20, 0x1, RZ ;
        /*02e0*/                   IMAD.X R19, RZ, RZ, R15, P1 ;
        /*02f0*/                   IMAD.X R18, RZ, RZ, R21, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 341
        /*0300*/                   SHF.R.S32.HI R16, RZ, 0x1f, R19 ;
        /*0310*/                   SHF.R.S32.HI R6, RZ, 0x1f, R18 ;
        /*0320*/                   LEA.HI R14, P1, R16, R17, RZ, 0x2 ;
        /*0330*/                   LEA.HI R15, P0, R6, R13, RZ, 0x2 ;
        /*0340*/                   IMAD.X R7, RZ, RZ, R19, P1 ;
        /*0350*/                   IMAD.X R16, RZ, RZ, R18, P0 ;
        /*0360*/                   SHF.R.S64 R14, R14, 0x2, R7 ;
        /*0370*/                   SHF.R.S64 R15, R15, 0x2, R16.reuse ;
        /*0380*/                   SHF.R.S32.HI R16, RZ, 0x2, R16 ;
        /*0390*/                   IADD3 R14, P0, PT, R14, -R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*03a0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 341
        /*03b0*/                   LEA.HI.X.SX32 R7, R7, ~R16, 0x1e, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*03c0*/                   ISETP.GT.U32.AND P0, PT, R14, R3, PT ;
        /*03d0*/                   ISETP.GT.AND.EX P0, PT, R7, R6, PT, P0 ;
        /*03e0*/              @!P0 BRA `(.L_x_2) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*03f0*/                   LDC.64 R6, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0400*/                   LDCU UR5, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*0410*/                   LDCU.64 UR6, c[0x0][0x428] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0420*/                   LDC.64 R16, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0430*/                   LDC R33, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0440*/                   LEA R6, P0, R2, R6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0450*/                   LDC R47, c[0x0][0x434] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0460*/                   LEA.HI.X R7, R2, R7, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0470*/                   LDG.E R2, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*0480*/                   IADD3 R14, P0, PT, R20, 0x5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0490*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*04a0*/                   IMAD.X R41, RZ, RZ, R21, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*04b0*/                   SHF.R.S32.HI R32, RZ, 0x1f, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*04c0*/                   SHF.R.S32.HI R39, RZ, 0x1f, R41 ;
        /*04d0*/                   LEA.HI R39, P0, R39, R14, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*04e0*/                   IMAD.SHL.U32 R14, R3, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*04f0*/                   LOP3.LUT R39, R39, 0xfffffffc, RZ, 0xc0, !PT ;
        /*0500*/                   IADD3 R39, P1, PT, R14, R39, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*0510*/                   SHF.R.S32.HI R14, RZ, 0x1f, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0520*/                   IADD3 R22, P4, PT, R39, -0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*0530*/                   IADD3.X R41, PT, PT, R14, RZ, R41, P1, P0 ;
        /*0540*/                   LOP3.LUT R14, RZ, R20, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0550*/                   ISETP.LT.U32.AND P0, PT, R10, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0560*/                   IMNMX R15, RZ, R2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0570*/                   IMAD.WIDE.U32 R6, R15.reuse, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0580*/                   LDCU UR5, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0590*/                   IMAD R27, R15, UR4, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*05a0*/                   LEA R23, P2, R6.reuse, R16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 352
        /*05b0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR16 ;
        /*05c0*/                   LOP3.LUT R7, RZ, R21, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*05d0*/                   LEA.HI.X R27, R6, R17, R27, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*05e0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*05f0*/                   IADD3 R17, P1, PT, R11, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0600*/                   IADD3 R14, P2, PT, R39, -0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0610*/                   SHF.R.S32.HI R16, RZ, 0x1f, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0620*/                   ISETP.LT.AND.EX P0, PT, R6, UR4, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0630*/                   IADD3.X R15, PT, PT, R41, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0640*/                   IMAD.X R28, R16, 0x1, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*0650*/                   IADD3 R20, P2, PT, R39, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0660*/                   SEL R40, R6, UR4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0670*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0680*/                   SEL R29, R10, UR16, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0690*/                   SHF.R.S32.HI R7, RZ, 0x1f, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*06a0*/                   IADD3 R6, P1, PT, R14, R17.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*06b0*/                   IADD3 R36, P0, PT, R20, R17, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*06c0*/                   IADD3.X R19, PT, PT, R41, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*06d0*/                   IMAD.X R25, R15, 0x1, R28, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*06e0*/                   LEA.HI R7, P3, R7, R14, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*06f0*/                   ISETP.GE.U32.AND P2, PT, R6.reuse, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0700*/                   IMAD.X R35, R19, 0x1, R28, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0710*/                   ISETP.GT.U32.AND P0, PT, R6, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0720*/                   IMAD.X R26, RZ, RZ, R15, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0730*/                   IADD3 R39, P5, PT, R39, -0x2, RZ ;
        /*0740*/                   ISETP.GT.U32.AND P3, PT, R29, R6, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*0750*/                   ISETP.GE.AND.EX P2, PT, R25, R16, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0760*/                   LOP3.LUT R7, R7, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0770*/                   ISETP.GT.AND.EX P0, PT, R25, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0780*/                   IADD3 R30, P6, PT, R22, R17.reuse, RZ ;
        /*0790*/                   IADD3 R38, P1, PT, R39, R17, RZ ;
        /*07a0*/                   ISETP.GT.AND.EX P3, PT, R40, R25, P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*07b0*/                   IADD3 R24, P2, PT, -R7, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*07c0*/                   SEL R17, R6, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*07d0*/                   LOP3.LUT R26, R26, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*07e0*/                   LDC.64 R6, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*07f0*/                   IADD3.X R21, PT, PT, R41.reuse, -0x1, RZ, P4, !PT ;
        /*0800*/                   IADD3.X R41, PT, PT, R41, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0810*/                   IMAD.X R26, R15, 0x1, ~R26, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0820*/                   SEL R25, R25, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0830*/                   IMAD.X R34, R21, 0x1, R28.reuse, P6 ;
        /*0840*/                   ISETP.GT.U32.AND P0, PT, R29, R36, PT ;
        /*0850*/                   IMAD.X R37, R41, 0x1, R28, P1 ;
        /*0860*/                   ISETP.GT.U32.AND P2, PT, R29, R30, PT ;
        /*0870*/                   ISETP.GT.U32.AND P4, PT, R29, R38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0880*/                   IMAD R29, R26, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0890*/                   ISETP.GE.U32.AND P5, PT, R36, R11.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08a0*/                   ISETP.GE.U32.AND P6, PT, R30, R11.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*08b0*/                   IMAD R43, R32, R24, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08c0*/                   ISETP.GE.U32.AND P1, PT, R38, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*08d0*/                   ISETP.GE.AND.EX P5, PT, R35, R16.reuse, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08e0*/                   ISETP.GE.AND.EX P6, PT, R34, R16, PT, P6 ;
        /*08f0*/                   ISETP.GE.AND.EX P1, PT, R37, R16, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0900*/                   IMAD R16, R25, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0910*/                   SHF.R.S32.HI R29, RZ, 0x1f, R41 ;
        /*0920*/                   IMAD.WIDE.U32 R24, R24, R33, RZ ;
        /*0930*/                   ISETP.GT.AND.EX P0, PT, R40.reuse, R35, P5, P0 ;
        /*0940*/                   ISETP.GT.AND.EX P4, PT, R40, R37, P1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0950*/                   IMAD R31, R17, UR4, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0960*/                   LEA R28, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0970*/                   IMAD.IADD R26, R25, 0x1, R43 ;
        /*0980*/                   LEA.HI R25, P1, R29, R39, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0990*/                   IMAD.WIDE.U32 R16, R17, UR5, RZ ;
        /*09a0*/                   ISETP.GT.AND.EX P2, PT, R40, R34, P6, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*09b0*/                   LEA.HI.X R26, R24, R27, R26, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*09c0*/                   IMAD.IADD R31, R17, 0x1, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*09d0*/                   LEA R29, P5, R16.reuse, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*09e0*/                   IMAD.X R17, RZ, RZ, R41, P1 ;
        /*09f0*/                   LOP3.LUT R24, R25, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0a00*/                   LEA.HI.X R25, R16, R7, R31, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a10*/                   IADD3 R24, P5, PT, -R24, R39, RZ ;
        /*0a20*/                   LOP3.LUT R16, R17, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a30*/                   ISETP.GE.U32.AND P1, PT, R14, R13, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a40*/                   ISETP.GT.U32.AND P6, PT, R38, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a50*/                   IMAD.X R16, R41, 0x1, ~R16, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a60*/                   ISETP.GE.AND.EX P1, PT, R15, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a70*/                   ISETP.GT.AND.EX P5, PT, R37.reuse, RZ, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0a80*/                   SEL R26, R26, R25, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a90*/                   SEL R25, R37, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0aa0*/                   SEL R28, R28, R29, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ab0*/                   IMAD R29, R16, R33.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0ac0*/                   SEL R17, R38, RZ, P5 ;
        /*0ad0*/                   IMAD R16, R25, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ae0*/                   SHF.R.S32.HI R41, RZ, 0x1f, R21 ;
        /*0af0*/                   IMAD R37, R32, R24, R29 ;
        /*0b00*/                   SHF.R.S32.HI R31, RZ, 0x1f, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0b10*/                   IMAD R29, R17, UR4, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b20*/                   LEA.HI R41, P5, R41, R22, RZ, 0x3 ;
        /*0b30*/                   IMAD.WIDE.U32 R24, R24, R33, RZ ;
        /*0b40*/                   LEA.HI R31, P6, R31, R20, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0b50*/                   ISETP.GT.U32.AND P1, PT, R20, R13, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0b60*/                   IMAD.WIDE.U32 R16, R17, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b70*/                   LOP3.LUT R41, R41, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0b80*/                   LOP3.LUT R31, R31, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0b90*/                   IMAD.X R44, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0ba0*/                   LEA R38, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0bb0*/                   IMAD.X R42, RZ, RZ, R19, P6 ;
        /*0bc0*/                   IMAD.IADD R37, R25, 0x1, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0bd0*/                   LEA R25, P6, R16, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0be0*/                   IMAD.IADD R17, R17, 0x1, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0bf0*/                   LOP3.LUT R44, R44, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0c00*/                   LEA.HI.X R37, R24, R27, R37, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0c10*/                   LEA.HI.X R16, R16, R7, R17, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0c20*/                   ISETP.GT.AND.EX P5, PT, R19, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c30*/                   ISETP.GT.U32.AND P6, PT, R30, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0c40*/                   SEL R37, R16, R37, P5 ;
        /*0c50*/                   SEL R38, R25, R38, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0c60*/                   LDC.64 R16, c[0x0][0x410] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c70*/                   ISETP.GT.AND.EX P6, PT, R34, RZ, PT, P6 ;
        /*0c80*/                   ISETP.GT.U32.AND P5, PT, R36, RZ, PT ;
        /*0c90*/                   SEL R34, R34, RZ, P6 ;
        /*0ca0*/                   ISETP.GT.AND.EX P5, PT, R35.reuse, RZ, PT, P5 ;
        /*0cb0*/                   SEL R29, R30, RZ, P6 ;
        /*0cc0*/                   IMAD R40, R34, UR5, RZ ;
        /*0cd0*/                   SEL R30, R35, RZ, P5 ;
        /*0ce0*/                   SEL R43, R36, RZ, P5 ;
        /*0cf0*/                   IMAD R45, R29, UR4, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d00*/                   IADD3 R41, P5, PT, -R41, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d10*/                   IMAD.WIDE.U32 R24, R29, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d20*/                   LOP3.LUT R42, R42, 0x7fffffff, RZ, 0xc0, !PT ;
        /*0d30*/                   IADD3 R40, P6, PT, -R31, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d40*/                   IMAD R46, R30, UR5, RZ ;
        /*0d50*/                   ISETP.GT.AND.EX P1, PT, R19, R18, P4, P1 ;
        /*0d60*/                   IMAD.WIDE.U32 R30, R43, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d70*/                   IMAD.X R44, R21, 0x1, ~R44, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0d80*/                   LEA R39, P5, R24, R6.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d90*/                   IMAD.IADD R45, R25, 0x1, R45 ;
        /*0da0*/                   IMAD R25, R43, UR4, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*0db0*/                   LDCU UR4, c[0x0][0x438] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0dc0*/                   IMAD.X R42, R19, 0x1, ~R42, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0dd0*/                   LEA R43, P6, R30, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0de0*/                   IMAD R6, R44, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0df0*/                   LEA.HI.X R45, R24, R7, R45, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0e00*/                   IMAD.IADD R44, R31, 0x1, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0e10*/                   LEA R16, P5, R36, R16, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e20*/                   IMAD.WIDE.U32 R24, R41, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0e30*/                   LEA.HI.X R44, R30, R7, R44, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e40*/                   IMAD R41, R32, R41, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0e50*/                   LEA.HI.X R17, R36, R17, R35, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e60*/                   IMAD R35, R42, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0e70*/                   LEA R6, P6, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e80*/                   IMAD.IADD R7, R25, 0x1, R41 ;
        /*0e90*/                   ISETP.GE.U32.AND P5, PT, R14, R13, PT ;
        /*0ea0*/                   IMAD.WIDE.U32 R30, R40, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0eb0*/                   LEA.HI.X R7, R24, R27, R7, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ec0*/                   IMAD R35, R32, R40, R35 ;
        /*0ed0*/                   ISETP.GE.AND.EX P6, PT, R15, R18.reuse, P3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0ee0*/                   LEA R42, P5, R30, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ef0*/                   IMAD.IADD R23, R31, 0x1, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0f00*/                   ISETP.GE.U32.AND P3, PT, R20, R13, PT ;
        /*0f10*/                   P2R R32, PR, RZ, 0x40 ;
        /*0f20*/                   ISETP.GE.AND.EX P3, PT, R19, R18, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0f30*/                   LEA.HI.X R23, R30, R27, R23, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0f40*/                   ISETP.GE.AND P5, PT, R2, R47, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0f50*/                   SEL R42, R42, R43, !P3 ;
        /*0f60*/                   SEL R23, R23, R44, !P3 ;
        /*0f70*/                   ISETP.LT.U32.AND P3, PT, R14, R13, PT ;
        /*0f80*/                   ISETP.GT.AND P5, PT, R2, -0x1, !P5 ;
        /*0f90*/                   ISETP.LT.AND.EX P6, PT, R15, R18.reuse, P5, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*0fa0*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x1 ;
        /*0fb0*/                   ISETP.LT.U32.AND P3, PT, R22, R13.reuse, PT ;
        /*0fc0*/                   P2R R2, PR, RZ, 0x40 ;
        /*0fd0*/                   ISETP.LE.U32.AND P6, PT, R20, R13, PT ;
        /*0fe0*/                   ISETP.LT.AND.EX P3, PT, R21, R18.reuse, P5, P3 ;
        /*0ff0*/                   ISETP.LE.AND.EX P6, PT, R19, R18, P5, P6 ;
        /*1000*/                   P2R R14, PR, RZ, 0x40 ;
        /*1010*/                   ISETP.LT.U32.AND P6, PT, R20, R13, PT ;
        /*1020*/                   ISETP.LT.AND.EX P5, PT, R19, R18, P5, P6 ;
        /*1030*/                   P2R R25, PR, RZ, 0x20 ;
        /*1040*/                   ISETP.NE.AND P5, PT, R14, RZ, PT ;
        /*1050*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*1060*/                   UIMAD UR4, UR4, 0x110, URZ ;
        /*1070*/                   P2R R27, PR, RZ, 0x2 ;
        /*1080*/                   IMAD.SHL.U32 R43, R9, 0x2, RZ ;
        /*1090*/                   P2R R24, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*10a0*/               @P0 LDG.E.64 R14, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*10b0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR4 ;
        /*10c0*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*10d0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*10e0*/                   ISETP.GE.U32.AND P1, PT, R14, UR4, PT ;
        /*10f0*/                   ISETP.GT.U32.AND P4, PT, R14, -0x1, PT ;
        /*1100*/                   ISETP.GE.AND.EX P1, PT, R15, UR5, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*1110*/                   LDCU.64 UR4, c[0x0][0x3b0] ;
        /*1120*/                   ISETP.GT.AND.EX P1, PT, R15, -0x1, !P1, P4 ;
        /*1130*/                   ISETP.GE.U32.AND P4, PT, R20, R13, PT ;
        /*1140*/                   ISETP.GE.AND.EX P4, PT, R19, R18, P0, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 360
        /*1150*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*1160*/                   ISETP.GE.U32.AND P1, PT, R22, R13, PT ;
        /*1170*/                   ISETP.GE.AND.EX P2, PT, R21.reuse, R18.reuse, P2, P1 ;
        /*1180*/                   ISETP.GE.AND.EX P1, PT, R21, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*1190*/                   SEL R18, R39, R6, P1 ;
        /*11a0*/                   SEL R2, R45, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 423
        /*11b0*/                   LDC R39, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*11c0*/                   IADD3 R18, P6, PT, R43, R18, RZ ;
        /*11d0*/                   IMAD.X R19, RZ, RZ, R2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*11e0*/                   PLOP3.LUT P6, PT, P0, P2, P3, 0xe0, 0x0 ;
        /*11f0*/                   P2R R20, PR, RZ, 0x10 ;
        /*1200*/                   ISETP.NE.AND P4, PT, R32, RZ, PT ;
        /*1210*/                   PLOP3.LUT P5, PT, P0, P5, P4, 0xe0, 0x0 ;
        /*1220*/                   P2R R2, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1230*/               @P6 LDG.E.64 R16, desc[UR10][R18.64] ;
        /*1240*/                   ISETP.NE.AND P6, PT, R27, RZ, PT ;
        /*1250*/                   ISETP.NE.AND P5, PT, R24, RZ, PT ;
        /*1260*/                   ISETP.NE.AND P4, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*1270*/                   PLOP3.LUT P6, PT, P0, P6, P5, 0xe0, 0x0 ;
        /*1280*/                   ISETP.NE.AND P5, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*1290*/                   LDC.64 R24, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*12a0*/                   PLOP3.LUT P4, PT, P0, P5, P4, 0xe0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*12b0*/                   IADD3 R30, P5, PT, R43, R28, RZ ;
        /*12c0*/                   IMAD.X R31, RZ, RZ, R26, P5 ;
        /*12d0*/                   IADD3 R40, P5, PT, R43, R38, RZ ;
        /*12e0*/                   IMAD.X R41, RZ, RZ, R37, P5 ;
        /*12f0*/                   IADD3 R42, P5, PT, R43, R42, RZ ;
        /*1300*/                   IMAD.X R43, RZ, RZ, R23, P5 ;
        /*1310*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
        /*1320*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*1330*/                   CS2R R32, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1340*/               @P5 LDG.E.64 R18, desc[UR10][R30.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*1350*/                   LEA R24, P5, R29, R24, 0x3 ;
        /*1360*/                   LEA.HI.X R25, R29, R25, R34, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 444
        /*1370*/                   CS2R R34, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1380*/                   CS2R R22, SRZ ;
        /*1390*/                   CS2R R20, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 423
        /*13a0*/                   IMAD.WIDE R36, R39, 0x8, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 422
        /*13b0*/                   CS2R R28, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*13c0*/                   CS2R R30, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*13d0*/               @P2 LDG.E.64 R32, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 427
        /*13e0*/                   CS2R R26, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 444
        /*13f0*/               @P3 LDG.E.64 R34, desc[UR10][R6.64+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 428
        /*1400*/                   IMAD.WIDE R38, R39, 0x8, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1410*/               @P6 LDG.E.64 R22, desc[UR10][R40.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 446
        /*1420*/                   CS2R R24, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1430*/               @P4 LDG.E.64 R20, desc[UR10][R42.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 422
        /*1440*/               @P2 LDG.E.64 R28, desc[UR10][R36.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*1450*/               @P3 LDG.E.64 R30, desc[UR10][R6.64+0x108] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 446
        /*1460*/               @P3 LDG.E.64 R24, desc[UR10][R6.64+0x110] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 427
        /*1470*/               @P2 LDG.E.64 R26, desc[UR10][R38.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*1480*/                   IMAD R2, R8, 0x56, RZ ;
        /*1490*/                   SHF.R.U32.HI R2, RZ, 0x8, R2 ;
        /*14a0*/                   PRMT R2, R2, 0x9910, RZ ;
        /*14b0*/                   IMAD R2, R2, 0x3, RZ ;
        /*14c0*/                   IMAD.MOV R2, RZ, RZ, -R2 ;
        /*14d0*/                   PRMT R13, R2, 0x7710, RZ ;
        /*14e0*/                   IMAD.IADD R2, R8.reuse, 0x1, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*14f0*/                   LEA R39, P5, R8, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*1500*/                   LOP3.LUT P4, R36, R2, 0xff, RZ, 0xc0, !PT ;
        /*1510*/                   ISETP.NE.U32.AND P3, PT, R36.reuse, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*1520*/                   ISETP.NE.U32.AND P2, PT, R36, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1530*/                   IMAD.U32 R2, R16, 0x10000, RZ ;
        /*1540*/                   IMAD.U32 R6, R17.reuse, 0x10000, RZ ;
        /*1550*/                   PRMT R17, R17, 0x7632, R17 ;
        /*1560*/                   IMAD.U32 R17, R17, 0x10000, RZ ;
        /*1570*/                   IMAD.U32 R13, R19.reuse, 0x10000, RZ ;
        /*1580*/                   PRMT R19, R19, 0x7632, R19 ;
        /*1590*/                   IMAD.U32 R7, R18, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*15a0*/                   FADD R37, R6, R13 ;
        /*15b0*/                   FADD R36, R2, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*15c0*/                   IMAD.U32 R2, R19, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*15d0*/                   LEA.HI.X R19, R8, UR5, RZ, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 447
        /*15e0*/                   SEL R40, R32, R34, P1 ;
        /*15f0*/                   SEL R33, R33, R35, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1600*/                   IMAD.U32 R6, R22, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1610*/                   LEA R32, P5, R40, R39, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1620*/                   IMAD.U32 R13, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1630*/                   FADD R38, R17, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1640*/                   IMAD.U32 R7, R23, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1650*/                   LEA.HI.X R33, R40, R19, R33, 0x7, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1660*/                   IMAD.U32 R34, R21, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1670*/                   FADD R35, R6, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*1680*/                   SEL R30, R28, R30, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1690*/                   PRMT R2, RZ, 0x7610, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*16a0*/                   PRMT R6, RZ, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*16b0*/                   SEL R29, R29, R31, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*16c0*/                   SEL R26, R26, R24, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*16d0*/                   FADD R34, R7, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*16e0*/                   LEA R28, P5, R30, R39, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*16f0*/              @!P4 LDG.E.U16 R2, desc[UR10][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*1700*/                   SEL R25, R27, R25, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1710*/                   LEA R24, P1, R26, R39, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1720*/              @!P4 LDG.E.U16 R6, desc[UR10][R32.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1730*/                   PRMT R13, RZ, 0x7610, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1740*/                   PRMT R7, RZ, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1750*/                   LEA.HI.X R29, R30, R19.reuse, R29, 0x7, P5 ;
        /*1760*/                   LEA.HI.X R25, R26, R19, R25, 0x7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1770*/                   PRMT R19, RZ, 0x7610, R19 ;
        /*1780*/              @!P3 LDG.E.U16 R13, desc[UR10][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1790*/                   PRMT R17, RZ, 0x7610, R17 ;
        /*17a0*/              @!P3 LDG.E.U16 R7, desc[UR10][R28.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*17b0*/              @!P2 LDG.E.U16 R19, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*17c0*/              @!P2 LDG.E.U16 R17, desc[UR10][R24.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*17d0*/                   PRMT R23, R23, 0x7632, R23 ;
        /*17e0*/                   PRMT R21, R21, 0x7632, R21 ;
        /*17f0*/                   PRMT R16, R16, 0x7632, R16 ;
        /*1800*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
        /*1810*/                   PRMT R18, R18, 0x7632, R18 ;
        /*1820*/                   IMAD.U32 R26, R21, 0x10000, RZ ;
        /*1830*/                   PRMT R22, R22, 0x7632, R22 ;
        /*1840*/                   PRMT R20, R20, 0x7632, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1850*/                   FADD R27, R23, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1860*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
        /*1870*/                   IMAD.U32 R21, R18, 0x10000, RZ ;
        /*1880*/                   IMAD.U32 R22, R22, 0x10000, RZ ;
        /*1890*/                   IMAD.U32 R23, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*18a0*/                   FADD R34, R37, R34 ;
        /*18b0*/                   FADD R16, R16, R21 ;
        /*18c0*/                   FADD R27, R38, R27 ;
        /*18d0*/                   FADD R23, R22, R23 ;
        /*18e0*/                   FADD R35, R36, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*18f0*/                   FMUL R34, R34, 0.25 ;
        /*1900*/                   FMUL R27, R27, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1910*/                   FADD R16, R16, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1920*/                   FMUL R26, R35, 0.25 ;
        /*1930*/                   F2F.BF16.F32 R18, R34 ;
        /*1940*/                   FMUL R24, R16, 0.25 ;
        /*1950*/                   F2F.BF16.F32 R20, R27 ;
        /*1960*/                   F2F.BF16.F32 R26, R26 ;
        /*1970*/                   IMAD.U32 R18, R18, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1980*/                   LDC R27, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1990*/                   F2F.BF16.F32 R16, R24 ;
        /*19a0*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*19b0*/                   FMUL R21, R18, R18 ;
        /*19c0*/                   FMUL R23, R20, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*19d0*/                   IMAD.U32 R26, R26, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19e0*/                   FFMA R21, R26, R26, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*19f0*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a00*/                   FFMA R22, R16, R16, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a10*/                   FADD R21, R21, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a20*/                   SHFL.BFLY PT, R22, R21, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a30*/                   FADD R22, R21, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a40*/                   SHFL.BFLY PT, R23, R22, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a50*/                   FADD R23, R22, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a60*/                   SHFL.BFLY PT, R24, R23, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a70*/                   FADD R24, R23, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a80*/                   SHFL.BFLY PT, R25, R24, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a90*/                   FADD R25, R24, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1aa0*/                   SHFL.BFLY PT, R28, R25, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1ab0*/                   S2UR UR5, SR_CgaCtaId ;
        /*1ac0*/                   PRMT R23, R4.reuse, 0x7632, R23 ;
        /*1ad0*/                   IMAD.U32 R24, R4, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ae0*/                   FADD R28, R25, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1af0*/                   FFMA R28, R28, 0.0078125, R27 ;
        /*1b00*/                   MUFU.RSQ R21, R28 ;
        /*1b10*/                   IMAD.U32 R4, R5.reuse, 0x10000, RZ ;
        /*1b20*/                   PRMT R5, R5, 0x7632, R5 ;
        /*1b30*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
        /*1b40*/                   FADD R25, R24, 1 ;
        /*1b50*/                   IMAD.U32 R24, R5, 0x10000, RZ ;
        /*1b60*/                   FADD R5, R23, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1b70*/                   IMAD.SHL.U32 R22, R0, 0x10, RZ ;
        /*1b80*/                   FADD R23, R24, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1b90*/                   FMUL R26, R26, R21.reuse ;
        /*1ba0*/                   FMUL R16, R16, R21.reuse ;
        /*1bb0*/                   FMUL R18, R18, R21.reuse ;
        /*1bc0*/                   FMUL R20, R20, R21 ;
        /*1bd0*/                   FADD R21, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1be0*/                   LOP3.LUT R4, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1bf0*/                   FMUL R5, R16, R5 ;
        /*1c00*/                   FMUL R18, R18, R21 ;
        /*1c10*/                   FMUL R21, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c20*/                   IMAD.MOV R16, RZ, RZ, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1c30*/                   FMUL R26, R26, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c40*/                   SHF.R.U32.HI R27, RZ, 0x2, R0 ;
        /*1c50*/                   UMOV UR4, 0x400 ;
        /*1c60*/                   LOP3.LUT R22, R22, 0x70, RZ, 0xc0, !PT ;
        /*1c70*/                   IMAD.SHL.U32 R4, R0, 0x4, RZ ;
        /*1c80*/                   LOP3.LUT R23, R16, 0x82, RZ, 0xc0, !PT ;
        /*1c90*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1ca0*/                   F2FP.BF16.F32.PACK_AB R18, R21, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1cb0*/                   LOP3.LUT R22, R22, 0x6, R27, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1cc0*/                   F2FP.BF16.F32.PACK_AB R5, R5, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1cd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1ce0*/                   LOP3.LUT R23, R23, 0x78, R4, 0xf8, !PT ;
        /*1cf0*/                   PRMT R4, R18, 0x7610, R4 ;
        /*1d00*/                   LOP3.LUT R16, R22, 0x82, RZ, 0x3c, !PT ;
        /*1d10*/                   PRMT R24, R5, 0x7632, R24 ;
        /*1d20*/                   PRMT R25, R18.reuse, 0x7632, R25 ;
        /*1d30*/                   LOP3.LUT R20, R23, 0x2, RZ, 0x3c, !PT ;
        /*1d40*/                   PRMT R27, R18, 0x7610, R27 ;
        /*1d50*/                   PRMT R29, R18, 0x7632, R29 ;
        /*1d60*/                   STS.U16 [R22+UR4], R5 ;
        /*1d70*/                   STS.U16 [R22+UR4+0x8], R4 ;
        /*1d80*/                   STS.U16 [R16+UR4], R24 ;
        /*1d90*/                   STS.U16 [R16+UR4+0x8], R25 ;
        /*1da0*/                   NOP ;
        /*1db0*/                   LDS.U16 R21, [R20+UR4] ;
        /*1dc0*/                   LDS.U16 R18, [R23+UR4] ;
        /*1dd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1de0*/                   PRMT R26, R5.reuse, 0x7610, R26 ;
        /*1df0*/                   PRMT R28, R5, 0x7632, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e00*/                   HADD2.BF16_V2 R2, R2.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1e10*/                   HADD2.BF16_V2 R6, R6.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e20*/                   HADD2.BF16_V2 R2, R2.H0_H0, R13.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1e30*/                   HADD2.BF16_V2 R6, R6.H0_H0, R7.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e40*/                   HADD2.BF16_V2 R2, R2.H0_H0, R19.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1e50*/                   STS.U16 [R22+UR4], R26 ;
        /*1e60*/                   STS.U16 [R22+UR4+0x8], R27 ;
        /*1e70*/                   STS.U16 [R16+UR4], R28 ;
        /*1e80*/                   STS.U16 [R16+UR4+0x8], R29 ;
        /*1e90*/                   NOP ;
        /*1ea0*/                   LDS.U16 R24, [R23+UR4+0x4] ;
        /*1eb0*/                   LDS.U16 R20, [R20+UR4+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1ec0*/                   HADD2.BF16_V2 R17, R6.H0_H0, R17.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1ed0*/                   IMAD.WIDE.U32 R4, R15, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1ee0*/                   PRMT R17, R17, 0x5410, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1ef0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f00*/                   IMAD.WIDE.U32 R6, P1, R14, 0x78787878, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1f10*/                   HMUL2.BF16_V2 R21, R17, R21.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f20*/                   IMAD.WIDE.U32 R4, R14, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*1f30*/                   HFMA2.BF16_V2 R2, R2.H0_H0, R18.reuse.H0_H0, -R21.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*1f40*/                   HFMA2.BF16_V2 R18, R17.H0_H0, R18.H0_H0, R21.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f50*/                   IMAD.X R17, RZ, RZ, RZ, P1 ;
        /*1f60*/                   IADD3 RZ, P1, PT, R5, R6, RZ ;
        /*1f70*/                   IMAD.MOV.U32 R16, RZ, RZ, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*1f80*/                   PRMT R6, R18, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1f90*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1fa0*/                   IMAD.WIDE.U32.X R4, R15, 0x78787878, R16, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*1fb0*/                   IMAD.U32 R7, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1fc0*/                   IADD3 R21, P1, PT, R4, -0x78787879, RZ ;
        /*1fd0*/                   ISETP.LT.AND P2, PT, R15, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1fe0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R13, R7, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1ff0*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2000*/                   SEL R21, R21, R4, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*2010*/                   IMAD.U32 R17, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2020*/                   IADD3.X R7, PT, PT, R5, -0x78787879, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2030*/                   PRMT R4, R13, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*2040*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R17, R17, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2050*/                   SEL R2, R7, R5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2060*/                   IMAD.MOV.U32 R5, RZ, RZ, R4 ;
        /*2070*/                   PRMT R19, R17, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2080*/                   LDC.64 R6, c[0x0][0x420] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2090*/                   SHF.R.S32.HI R5, RZ, 0x8, R5 ;
        /*20a0*/                   SHF.R.S32.HI R19, RZ, 0x8, R19 ;
        /*20b0*/                   STS.U8 [R8+UR4], R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*20c0*/                   SHF.R.S64 R21, R21, 0x7, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*20d0*/                   STS.U8 [R8+UR4+0x40], R17 ;
        /*20e0*/                   STS.U8 [R8+UR4+0x20], R5 ;
        /*20f0*/                   STS.U8 [R8+UR4+0x60], R19 ;
        /*2100*/                   NOP ;
        /*2110*/                   LDS R13, [R9+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2120*/                   LEA.HI R21, P1, R2, R21, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*2130*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2140*/                   LEA.HI.X.SX32 R2, R2, RZ, 0x19, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2150*/                   IMAD.MOV.U32 R4, RZ, RZ, R14 ;
        /*2160*/                   IMAD.MOV.U32 R5, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2170*/                   IMAD R16, R2, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2180*/                   IMAD.WIDE.U32 R4, R21, -0x110, R4 ;
        /*2190*/                   IMAD R2, R2, -0x110, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*21a0*/                   IMAD.WIDE.U32 R6, R21, UR6, R6 ;
        /*21b0*/                   IMAD R15, R21, UR4, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*21c0*/                   IADD3 R2, PT, PT, R5, -R21, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 473
        /*21d0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*21e0*/                   IMAD.IADD R7, R7, 0x1, R15 ;
        /*21f0*/                   IMAD R5, R2, UR7, RZ ;
        /*2200*/                   IMAD.WIDE.U32 R6, R4, UR7, R6 ;
        /*2210*/                   IMAD R5, R4, UR4, R5 ;
        /*2220*/                   IADD3 R4, P1, PT, R9, R6, RZ ;
        /*2230*/                   IMAD.X R5, R7, 0x1, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2240*/               @P0 STG.E desc[UR10][R4.64], R13 ;
.L_x_2:
	// Work item zero synchronizes after reading history and serially writes the retained raw-state ring suffix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 479
        /*2250*/                   ISETP.NE.U32.AND P0, PT, R3, RZ, PT ;
        /*2260*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 482
        /*2270*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2280*/                   ISETP.GE.AND P0, PT, R12, 0x1, PT ;
        /*2290*/              @!P0 EXIT ;
        /*22a0*/                   IMAD.SHL.U32 R2, R0.reuse, 0x10, RZ ;
        /*22b0*/                   LOP3.LUT R14, R0, 0x1, RZ, 0xc0, !PT ;
        /*22c0*/                   LDCU.64 UR20, c[0x0][0x390] ;
        /*22d0*/                   SHF.R.U32.HI R13, RZ, 0x2, R0 ;
        /*22e0*/                   S2UR UR14, SR_CgaCtaId ;
        /*22f0*/                   LOP3.LUT R2, R2, 0x70, RZ, 0xc0, !PT ;
        /*2300*/                   IMAD.MOV R16, RZ, RZ, -R14 ;
        /*2310*/                   LDCU.64 UR6, c[0x0][0x3e8] ;
        /*2320*/                   IMAD.SHL.U32 R0, R0, 0x4, RZ ;
        /*2330*/                   LOP3.LUT R13, R2, 0x6, R13, 0xf8, !PT ;
        /*2340*/                   LDCU UR8, c[0x0][0x434] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*2350*/                   LDC.64 R2, c[0x0][0x3a0] ;
        /*2360*/                   LOP3.LUT R17, R16, 0x82, RZ, 0xc0, !PT ;
        /*2370*/                   LDCU UR13, c[0x0][0x3a8] ;
        /*2380*/                   IMNMX R41, R12, 0x8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2390*/                   IMAD.MOV.U32 R12, RZ, RZ, RZ ;
        /*23a0*/                   LOP3.LUT R36, R17, 0x78, R0, 0xf8, !PT ;
        /*23b0*/                   LDCU.64 UR4, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*23c0*/                   LDC.64 R4, c[0x0][0x3f0] ;
        /*23d0*/                   LEA R9, P0, R9, UR20, 0x1 ;
        /*23e0*/                   LDCU UR17, c[0x0][0x398] ;
        /*23f0*/                   IMNMX R33, R10.reuse, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2400*/                   IMAD.IADD R10, R10, 0x1, -R41 ;
        /*2410*/                   LOP3.LUT R34, R13, 0x82, RZ, 0x3c, !PT ;
        /*2420*/                   USHF.R.S32.HI UR9, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2430*/                   LDC.64 R6, c[0x0][0x3e0] ;
        /*2440*/                   USHF.L.U32 UR8, UR8, 0x3, URZ ;
        /*2450*/                   IMAD.X R32, RZ, RZ, UR21, P0 ;
        /*2460*/                   UMOV UR6, 0x400 ;
        /*2470*/                   LOP3.LUT R38, R36, 0x2, RZ, 0x3c, !PT ;
        /*2480*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR7 ;
        /*2490*/                   ULEA UR14, UR14, UR6, 0x18 ;
        /*24a0*/                   LDC.64 R14, c[0x0][0x3e8] ;
        /*24b0*/                   UIMAD.WIDE UR4, UR13, 0x8, UR4 ;
        /*24c0*/                   USHF.R.S32.HI UR15, URZ, 0x1f, UR8 ;
        /*24d0*/                   USHF.R.S32.HI UR18, URZ, 0x1f, UR17 ;
        /*24e0*/                   UIMAD.WIDE UR6, UR13, 0x8, UR4 ;
.L_x_3:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 488
        /*24f0*/                   ISETP.GE.AND P0, PT, R10.reuse, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*2500*/                   IMAD.MOV.U32 R16, RZ, RZ, -0x1 ;
        /*2510*/                   LEA R18, P1, R10.reuse, R4, 0x3 ;
        /*2520*/                   IMAD.MOV.U32 R17, RZ, RZ, -0x1 ;
        /*2530*/                   ISETP.GT.AND P0, PT, R33, R10, P0 ;
        /*2540*/                   LEA.HI.X.SX32 R19, R10, R5, 0x3, P1 ;
        /*2550*/               @P0 LDG.E.64 R16, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2560*/                   ISETP.GT.U32.AND P3, PT, R10, RZ, PT ;
        /*2570*/                   CS2R R22, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 486
        /*2580*/                   SHF.R.S32.HI R0, RZ, 0x1f, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2590*/                   ISETP.GT.AND.EX P3, PT, R0, RZ, PT, P3 ;
        /*25a0*/                   SEL R24, R0, RZ, P3 ;
        /*25b0*/                   SEL R25, R10, RZ, P3 ;
        /*25c0*/                   IMAD R0, R24, UR17, RZ ;
        /*25d0*/                   IMAD.WIDE.U32 R18, R25, UR17, RZ ;
        /*25e0*/                   IMAD R21, R25, UR18, R0 ;
        /*25f0*/                   IMAD.IADD R19, R19, 0x1, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 492
        /*2600*/                   ISETP.GE.U32.AND P1, PT, R16.reuse, UR8, PT ;
        /*2610*/                   ISETP.GT.U32.AND P2, PT, R16, -0x1, PT ;
        /*2620*/                   ISETP.GE.AND.EX P1, PT, R17, UR15, PT, P1 ;
        /*2630*/                   ISETP.GT.AND.EX P1, PT, R17, -0x1, !P1, P2 ;
        /*2640*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2650*/                   LEA R20, P1, R18, R9, 0x1 ;
        /*2660*/                   LEA.HI.X R21, R18, R32, R19, 0x1, P1 ;
        /*2670*/               @P0 LDG.E.64 R22, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2680*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 494
        /*2690*/                   ISETP.GT.U32.AND P1, PT, R16, RZ, PT ;
        /*26a0*/                   ISETP.GT.AND.EX P1, PT, R17, RZ, PT, P1 ;
        /*26b0*/                   SEL R19, R17, RZ, P1 ;
        /*26c0*/                   SEL R0, R16, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*26d0*/                   SHF.R.U32.HI R17, RZ, 0x3, R19.reuse ;
        /*26e0*/                   SHF.R.U64 R19, R0.reuse, 0x3, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*26f0*/                   LOP3.LUT R0, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2700*/                   IMAD R18, R17, R14.reuse, RZ ;
        /*2710*/                   IMAD.WIDE.U32 R16, R19, R14, RZ ;
        /*2720*/                   IMAD R19, R19, UR9, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2730*/                   LEA R29, P1, R16, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2740*/                   IMAD.IADD R17, R17, 0x1, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2750*/                   IMAD.WIDE.U32 R18, R0, R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2760*/                   LEA.HI.X R17, R16, R7, R17, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2770*/                   IMAD R0, R0, UR12, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2780*/                   LEA R28, P1, R18, R29, 0x1 ;
        /*2790*/                   LEA.HI.X R29, R18, R17, R0, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*27a0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*27b0*/                   LEA R30, P1, R8, R28, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 513
        /*27c0*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*27d0*/                   SHF.L.U64.HI R0, R25.reuse, 0x3, R24 ;
        /*27e0*/                   IMAD.SHL.U32 R25, R25, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*27f0*/                   IMAD.X R31, RZ, RZ, R29, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 514
        /*2800*/                   IADD3 R24, P2, PT, R25, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2810*/                   PRMT R26, R22, 0x7632, R26 ;
        /*2820*/                   STS.U16 [R13+UR14], R22 ;
        /*2830*/                   PRMT R27, R23, 0x7632, R27 ;
        /*2840*/                   STS.U16 [R13+UR14+0x8], R23 ;
        /*2850*/                   STS.U16 [R34+UR14], R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*2860*/                   IADD3 R22, P1, PT, R25, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2870*/                   STS.U16 [R34+UR14+0x8], R27 ;
        /*2880*/                   NOP ;
        /*2890*/                   LDS.U16 R21, [R36+UR14] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 521
        /*28a0*/                   IADD3 R26, P3, PT, R25, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*28b0*/                   IMAD.X R23, R0.reuse, 0x1, R3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 514
        /*28c0*/                   IADD3.X R25, PT, PT, R0.reuse, UR5, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*28d0*/                   LDS.U16 R35, [R36+UR14+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 521
        /*28e0*/                   IADD3.X R27, PT, PT, R0, UR7, RZ, P3, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*28f0*/                   LDS.U16 R37, [R38+UR14] ;
        /*2900*/                   LDS.U16 R39, [R38+UR14+0x4] ;
        /*2910*/               @P0 STG.E.U16 desc[UR10][R30.64], R21 ;
        /*2920*/               @P0 STG.E.U16 desc[UR10][R30.64+0x80], R35 ;
        /*2930*/               @P0 STG.E.U16 desc[UR10][R30.64+0x40], R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 520
        /*2940*/                   CS2R R20, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2950*/               @P0 STG.E.U16 desc[UR10][R30.64+0xc0], R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*2960*/               @P0 LDG.E.64 R16, desc[UR10][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 513
        /*2970*/               @P0 LDG.E.64 R18, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 520
        /*2980*/               @P0 LDG.E.64 R20, desc[UR10][R26.64] ;
        /*2990*/                   ISETP.EQ.U32.AND P0, PT, R8, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*29a0*/                   IADD3 R10, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 531
        /*29b0*/               @P0 STG.E.64 desc[UR10][R28.64+0x100], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 532
        /*29c0*/               @P0 STG.E.64 desc[UR10][R28.64+0x108], R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 533
        /*29d0*/               @P0 STG.E.64 desc[UR10][R28.64+0x110], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*29e0*/                   IADD3 R41, P0, PT, R41, -0x1, RZ ;
        /*29f0*/                   IADD3.X R12, PT, PT, R12, -0x1, RZ, P0, !PT ;
        /*2a00*/                   ISETP.NE.U32.AND P0, PT, R41, RZ, PT ;
        /*2a10*/                   ISETP.NE.U32.AND.EX P0, PT, R12, RZ, PT, P0 ;
        /*2a20*/               @P0 BRA `(.L_x_3) ;
        /*2a30*/                   EXIT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2a40*/                   S2R R23, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 267
        /*2a50*/                   UIADD3 UR4, UPT, UPT, UR6, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 280
        /*2a60*/                   LDC R15, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2a70*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
        /*2a80*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 269
        /*2a90*/                   ULEA.HI UR5, UR4, UR4, URZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 279
        /*2aa0*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 284
        /*2ab0*/                   CS2R R2, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2ac0*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*2ad0*/                   LDCU.64 UR12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2ae0*/                   PRMT R17, RZ, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2af0*/                   LDC R51, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*2b00*/                   ULOP3.LUT UR5, UR5, 0xfffffffe, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2b10*/                   SHF.R.U32.HI R20, RZ, 0x4, R23 ;
        /*2b20*/                   SGXT.U32 R20, R20, 0x1 ;
        /*2b30*/                   LOP3.LUT R20, R20, UR5, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 273
        /*2b40*/                   ISETP.GE.AND P1, PT, R20.reuse, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2b50*/                   LEA R8, P0, R20.reuse, UR6, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*2b60*/                   LDCU UR6, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2b70*/                   LEA.HI.X.SX32 R9, R20, UR7, 0x3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 280
        /*2b80*/                   IMAD.WIDE R10, R15, 0x8, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2b90*/              @!P1 LDG.E.64 R6, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 285
        /*2ba0*/                   IMAD.WIDE R14, R15, 0x8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 279
        /*2bb0*/              @!P1 LDG.E.64 R4, desc[UR10][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 284
        /*2bc0*/              @!P1 LDG.E.64 R2, desc[UR10][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 26
        /*2bd0*/                   LOP3.LUT R12, R23, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*2be0*/                   UIADD3 UR4, UPT, UPT, UR4, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*2bf0*/                   LEA R29, P4, R12.reuse, UR12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 26
        /*2c00*/                   IMAD.SHL.U32 R13, R12, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*2c10*/                   USHF.L.U32 UR4, UR4, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2c20*/                   IMAD R9, R13.reuse, 0x5556, RZ ;
        /*2c30*/                   IADD3 R0, PT, PT, R13.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*2c40*/                   LEA.HI.X R19, R13, UR13, RZ, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2c50*/                   SHF.R.U32.HI R9, RZ, 0x10, R9 ;
        /*2c60*/                   IMAD R16, R0, 0x5556, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2c70*/                   PRMT R14, RZ, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2c80*/                   PRMT R9, R9, 0x9910, RZ ;
        /*2c90*/                   SHF.R.U32.HI R8, RZ, 0x10, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2ca0*/                   PRMT R16, RZ, 0x7610, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2cb0*/                   IMAD R9, R9, 0x3, RZ ;
        /*2cc0*/                   PRMT R8, R8, 0x9910, RZ ;
        /*2cd0*/                   IMAD.MOV R10, RZ, RZ, -R9 ;
        /*2ce0*/                   IMAD R8, R8, 0x3, RZ ;
        /*2cf0*/                   PRMT R10, R10, 0x7710, RZ ;
        /*2d00*/                   IMAD.MOV R8, RZ, RZ, -R8 ;
        /*2d10*/                   IMAD.IADD R10, R13, 0x1, R10 ;
        /*2d20*/                   PRMT R9, R8, 0x7710, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2d30*/                   PRMT R13, RZ, 0x7610, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2d40*/                   IMAD.IADD R0, R0, 0x1, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*2d50*/                   IMAD.WIDE R8, R20, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2d60*/                   IMAD.SHL.U32 R11, R0, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2d70*/                   LEA R15, P0, R8, UR8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2d80*/                   SHF.R.U32.HI R0, RZ, 0x3, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2d90*/                   LOP3.LUT R11, R10, 0xffff, R11, 0xc8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2da0*/                   LEA.HI.X R30, R8, UR9, R9, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2db0*/                   SHF.R.U32.HI R11, RZ, 0x8, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2dc0*/                   SGXT.U32 R0, R0, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2dd0*/                   LOP3.LUT R11, R11, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*2de0*/                   LOP3.LUT R0, R0, UR4, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*2df0*/                   LDCU.64 UR4, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2e00*/                   ISETP.NE.U32.AND P0, PT, R11, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2e10*/                   LOP3.LUT R10, R10, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2e20*/                   IMAD.SHL.U32 R9, R0, 0x80, RZ ;
        /*2e30*/                   ISETP.NE.U32.AND P0, PT, R12, 0xf, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2e40*/                   LEA R34, P3, R0, R15, 0x8 ;
        /*2e50*/                   ISETP.EQ.U32.OR P4, PT, R11, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 32
        /*2e60*/                   ISETP.NE.U32.AND P2, PT, R10, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2e70*/                   LEA.HI.X.SX32 R30, R9, R30, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2e80*/                   ISETP.NE.U32.AND P3, PT, R11, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2e90*/                   PRMT R15, RZ, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*2ea0*/                   IMAD.SHL.U32 R21, R23, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2eb0*/                   PRMT R25, RZ, 0x7610, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2ec0*/                   LOP3.LUT R22, R23, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2ed0*/                   PRMT R46, RZ, 0x7610, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2ee0*/                   PRMT R27, RZ, 0x7610, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*2ef0*/                   LOP3.LUT R21, R21, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2f00*/                   PRMT R18, RZ, 0x7610, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2f10*/                   PRMT R24, RZ, 0x7610, R24 ;
        /*2f20*/                   PRMT R26, RZ, 0x7610, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2f30*/                   LEA R8, P5, R6, R29, 0x7 ;
        /*2f40*/                   LEA.HI.X R9, R6, R19, R7, 0x7, P5 ;
        /*2f50*/                   LEA R6, P6, R4, R29, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2f60*/                   ISETP.NE.U32.AND P5, PT, R10, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2f70*/              @!P4 LDG.E.U16 R16, desc[UR10][R8.64+0x2] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2f80*/                   LEA.HI.X R7, R4, R19, R5, 0x7, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2f90*/              @!P4 LDG.E.U16 R13, desc[UR10][R8.64+0x42] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2fa0*/                   LEA R28, P4, R2, R29, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2fb0*/              @!P2 LDG.E.U16 R15, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2fc0*/                   LEA.HI.X R29, R2, R19, R3, 0x7, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2fd0*/              @!P2 LDG.E.U16 R14, desc[UR10][R8.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2fe0*/                   ISETP.NE.U32.AND P2, PT, R10, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 275
        /*2ff0*/                   IMAD.SHL.U32 R3, R22.reuse, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3000*/              @!P3 LDG.E.U16 R17, desc[UR10][R6.64+0x2] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*3010*/              @!P3 LDG.E.U16 R25, desc[UR10][R6.64+0x42] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*3020*/                   LEA R2, P3, R22, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3030*/               @P0 LDG.E.U16 R46, desc[UR10][R28.64+0x2] ;
        /*3040*/                   PRMT R19, RZ, 0x7610, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*3050*/               @P0 LDG.E.U16 R27, desc[UR10][R28.64+0x42] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*3060*/                   LEA R34, P0, R21, R34, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*3070*/                   LEA.HI.X R3, R3, UR5, RZ, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3080*/              @!P5 LDG.E.U16 R18, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3090*/                   CS2R R8, SRZ ;
        /*30a0*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*30b0*/                   LEA.HI.X R35, R21, R30, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*30c0*/              @!P5 LDG.E.U16 R24, desc[UR10][R6.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*30d0*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*30e0*/              @!P2 LDG.E.U16 R19, desc[UR10][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*30f0*/              @!P2 LDG.E.U16 R26, desc[UR10][R28.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3100*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3110*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
        /*3120*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3130*/              @!P1 LDG.E.128 R8, desc[UR10][R34.64] ;
        /*3140*/              @!P1 LDG.E.128 R4, desc[UR10][R34.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3150*/                   S2UR UR5, SR_CgaCtaId ;
        /*3160*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3170*/                   IMAD.SHL.U32 R47, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3180*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*3190*/                   IADD3 R53, PT, PT, R21, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*31a0*/                   PRMT R40, R11.reuse, 0x7632, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*31b0*/                   IMAD.U32 R32, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*31c0*/                   PRMT R38, R9.reuse, 0x7632, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*31d0*/                   IMAD.U32 R30, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*31e0*/                   PRMT R43, R5, 0x7632, R43 ;
        /*31f0*/                   PRMT R45, R7, 0x7632, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3200*/                   IMAD.U32 R35, R6.reuse, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3210*/                   PRMT R44, R6, 0x7632, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3220*/                   IMAD.U32 R31, R10.reuse, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3230*/                   PRMT R39, R10, 0x7632, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3240*/                   IMAD.U32 R33, R4.reuse, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3250*/                   PRMT R42, R4, 0x7632, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3260*/                   FMUL R6, R32, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3270*/                   PRMT R37, R8.reuse, 0x7632, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3280*/                   IMAD.U32 R29, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3290*/                   FMUL R4, R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*32a0*/                   IMAD.U32 R40, R40, 0x10000, RZ ;
        /*32b0*/                   IMAD.U32 R34, R5, 0x10000, RZ ;
        /*32c0*/                   IMAD.U32 R36, R7, 0x10000, RZ ;
        /*32d0*/                   IMAD.U32 R38, R38, 0x10000, RZ ;
        /*32e0*/                   IMAD.U32 R43, R43, 0x10000, RZ ;
        /*32f0*/                   IMAD.U32 R45, R45, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3300*/                   FFMA R28, R31, R31, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3310*/                   IMAD.U32 R39, R39, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3320*/                   FFMA R9, R29, R29, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3330*/                   FMUL R6, R40, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3340*/                   IMAD.U32 R37, R37, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3350*/                   FMUL R8, R34, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3360*/                   IMAD.U32 R42, R42, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3370*/                   FMUL R10, R36, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3380*/                   IMAD.U32 R44, R44, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3390*/                   FMUL R4, R38, R38 ;
        /*33a0*/                   FMUL R5, R43, R43 ;
        /*33b0*/                   FMUL R7, R45, R45 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*33c0*/                   FFMA R11, R39, R39, R6 ;
        /*33d0*/                   FFMA R8, R33, R33, R8 ;
        /*33e0*/                   FFMA R41, R35, R35, R10 ;
        /*33f0*/                   FFMA R4, R37, R37, R4 ;
        /*3400*/                   FFMA R5, R42, R42, R5 ;
        /*3410*/                   FFMA R6, R44, R44, R7 ;
        /*3420*/                   FADD R9, R9, R28 ;
        /*3430*/                   FADD R4, R4, R11 ;
        /*3440*/                   FADD R8, R8, R41 ;
        /*3450*/                   FADD R5, R5, R6 ;
        /*3460*/                   FADD R8, R9, R8 ;
        /*3470*/                   FADD R5, R4, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3480*/                   FADD R5, R8, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3490*/                   SHFL.BFLY PT, R4, R5, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*34a0*/                   FADD R6, R5, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*34b0*/                   SHFL.BFLY PT, R7, R6, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*34c0*/                   IMAD.SHL.U32 R9, R23, 0x10, RZ ;
        /*34d0*/                   SHF.R.U32.HI R28, RZ, 0x1, R23 ;
        /*34e0*/                   SGXT.U32 R28, R28, 0x4 ;
        /*34f0*/                   LOP3.LUT R5, R9, 0x10, RZ, 0xe2, !PT ;
        /*3500*/                   LOP3.LUT R28, R28, R5, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3510*/                   PRMT R5, R16, 0x5410, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3520*/                   FADD R7, R6, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3530*/                   SHFL.BFLY PT, R10, R7, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3540*/                   LOP3.LUT R8, R23.reuse, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3550*/                   LOP3.LUT R4, R23, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3560*/                   HFMA2.BF16_V2 R5, R5, 1, 1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3570*/                   IMAD.SHL.U32 R41, R8, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3580*/                   ISETP.NE.U32.AND P0, PT, R4.reuse, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3590*/                   IMAD.SHL.U32 R6, R4, 0x2, RZ ;
        /*35a0*/                   IMAD R8, R8, 0x20, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*35b0*/                   PRMT R18, R17, 0x5410, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*35c0*/                   IMAD.U32 R4, R2.reuse, 0x10000, RZ ;
        /*35d0*/                   PRMT R2, R2, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*35e0*/                   LOP3.LUT R41, R8, R41, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*35f0*/                   FADD R8, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3600*/                   HADD2.BF16_V2 R5, R5, R18 ;
        /*3610*/                   PRMT R46, R46, 0x5410, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3620*/                   IMAD.U32 R4, R2, 0x10000, RZ ;
        /*3630*/                   PRMT R2, R3.reuse, 0x7632, R2 ;
        /*3640*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3650*/                   STSM.16.M88 [R53], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3660*/                   FADD R16, R4, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3670*/                   FADD R10, R7, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3680*/                   LOP3.LUT R47, R47, R6, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3690*/                   HFMA2.BF16_V2 R49, R5, 1, 1, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*36a0*/                   NOP ;
        /*36b0*/                   LDS.128 R4, [R21+UR4] ;
        /*36c0*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*36d0*/                   FADD R3, R3, 1 ;
        /*36e0*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*36f0*/                   STSM.16.M88 [R53], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3700*/                   FFMA R51, R10, 0.0078125, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3710*/                   NOP ;
        /*3720*/                   LDS.128 R8, [R21+UR4] ;
        /*3730*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3740*/                   FADD R46, R2, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3750*/                   STSM.16.M88 [R53], R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3760*/                   PRMT R48, R13, 0x5410, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3770*/                   NOP ;
        /*3780*/                   LDS.128 R12, [R21+UR4] ;
        /*3790*/                   NOP ;
        /*37a0*/                   STSM.16.M88 [R53], R46 ;
        /*37b0*/                   NOP ;
        /*37c0*/                   LDS.128 R16, [R21+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*37d0*/                   MUFU.RSQ R51, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*37e0*/                   HADD2.BF16_V2 R48, R48, RZ.H0_H0 ;
        /*37f0*/                   PRMT R25, R25, 0x5410, R24 ;
        /*3800*/                   HFMA2.BF16_V2 R48, R48, 1, 1, R25 ;
        /*3810*/                   PRMT R27, R27, 0x5410, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3820*/                   IMAD.SHL.U32 R2, R23, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3830*/                   PRMT R50, R49, 0x7632, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3840*/                   FMUL R25, R30, R51.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3850*/                   HADD2.BF16_V2 R48, R48, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3860*/                   FMUL R30, R39, R51.reuse ;
        /*3870*/                   FMUL R33, R33, R51.reuse ;
        /*3880*/                   FMUL R36, R36, R51.reuse ;
        /*3890*/                   FMUL R29, R29, R51.reuse ;
        /*38a0*/                   FMUL R37, R37, R51.reuse ;
        /*38b0*/                   FMUL R27, R38, R51.reuse ;
        /*38c0*/                   FMUL R26, R31, R51.reuse ;
        /*38d0*/                   FMUL R32, R32, R51.reuse ;
        /*38e0*/                   FMUL R40, R40, R51.reuse ;
        /*38f0*/                   FMUL R39, R34, R51.reuse ;
        /*3900*/                   FMUL R31, R42, R51.reuse ;
        /*3910*/                   FMUL R43, R43, R51.reuse ;
        /*3920*/                   FMUL R34, R35, R51.reuse ;
        /*3930*/                   FMUL R44, R44, R51.reuse ;
        /*3940*/                   FMUL R38, R45, R51 ;
        /*3950*/                   FMUL R33, R33, R6 ;
        /*3960*/                   FMUL R36, R36, R15 ;
        /*3970*/                   FMUL R29, R29, R4 ;
        /*3980*/                   FMUL R26, R26, R5 ;
        /*3990*/                   FMUL R8, R37, R8 ;
        /*39a0*/                   FMUL R9, R30, R9 ;
        /*39b0*/                   FMUL R25, R25, R12 ;
        /*39c0*/                   FMUL R32, R32, R13 ;
        /*39d0*/                   FMUL R6, R27, R16 ;
        /*39e0*/                   FMUL R15, R40, R17 ;
        /*39f0*/                   FMUL R7, R34, R7 ;
        /*3a00*/                   FMUL R10, R31, R10 ;
        /*3a10*/                   FMUL R44, R44, R11 ;
        /*3a20*/                   FMUL R39, R39, R14 ;
        /*3a30*/                   FMUL R30, R43, R18 ;
        /*3a40*/                   FMUL R19, R38, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3a50*/                   PRMT R5, R48, 0x7632, R5 ;
        /*3a60*/                   PRMT R4, R48, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3a70*/                   LOP3.LUT R2, R47, 0x300, R2, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3a80*/                   SEL R24, R50, R49, !P0 ;
        /*3a90*/                   SEL R3, R49, R50, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3aa0*/                   F2FP.BF16.F32.PACK_AB R12, R8, R29 ;
        /*3ab0*/                   F2FP.BF16.F32.PACK_AB R14, R9, R26 ;
        /*3ac0*/                   F2FP.BF16.F32.PACK_AB R13, R6, R25 ;
        /*3ad0*/                   F2FP.BF16.F32.PACK_AB R15, R15, R32 ;
        /*3ae0*/                   IADD3 R41, PT, PT, R41, UR4, RZ ;
        /*3af0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3b00*/                   F2FP.BF16.F32.PACK_AB R16, R10, R33 ;
        /*3b10*/                   F2FP.BF16.F32.PACK_AB R18, R44, R7 ;
        /*3b20*/                   F2FP.BF16.F32.PACK_AB R17, R30, R39 ;
        /*3b30*/                   F2FP.BF16.F32.PACK_AB R19, R19, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3b40*/                   SEL R8, R5, R4, !P0 ;
        /*3b50*/                   SEL R9, R4, R5, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3b60*/                   LOP3.LUT R4, R2, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3b70*/                   LOP3.LUT R27, R24, 0xffff, RZ, 0xc0, !PT ;
        /*3b80*/                   LOP3.LUT R24, R3, 0xffff, RZ, 0xc0, !PT ;
        /*3b90*/                   PRMT R3, R9, 0x5410, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3ba0*/                   STSM.16.MT88.4 [R41], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3bb0*/                   LOP3.LUT R29, R8, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3bc0*/                   STSM.16.MT88.4 [R41+0x80], R16 ;
        /*3bd0*/                   NOP ;
        /*3be0*/                   LDS.128 R4, [R4+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3bf0*/                   LOP3.LUT R25, R28, 0x10, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3c00*/                   LDS.128 R8, [R2+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3c10*/                   LOP3.LUT R12, R3, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3c20*/                   SHFL.IDX PT, R27, R27, R28, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3c30*/                   SHFL.IDX PT, R29, R29, R28, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3c40*/                   SHFL.IDX PT, R24, R24, R25, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3c50*/                   SHFL.IDX PT, R12, R12, R25, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3c60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3c70*/                   LOP3.LUT P0, RZ, R23, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3c80*/                   SHF.R.S32.HI R3, RZ, 0x4, R23.reuse ;
        /*3c90*/                   SHF.R.S32.HI R23, RZ, 0x3, R23 ;
        /*3ca0*/                   SGXT R3, R3, 0x1 ;
        /*3cb0*/                   SGXT R2, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3cc0*/                   LOP3.LUT R17, R3, 0x81, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3cd0*/                   SEL R13, R27, R24, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3ce0*/                   SEL R14, R29, R12, !P0 ;
        /*3cf0*/                   SEL R16, R12, R29, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3d00*/                   PRMT R12, R14, 0x5410, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3d10*/                   SEL R15, R24, R27, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3d20*/                   LOP3.LUT R2, R17, 0x102, R2, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3d30*/                   HMUL2.BF16_V2 R3, R12.reuse, R4.H0_H0 ;
        /*3d40*/                   PRMT R17, R16, 0x5410, R15 ;
        /*3d50*/                   HMUL2.BF16_V2 R12, R12, R5.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3d60*/                   PRMT R4, R4, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3d70*/                   HFMA2.BF16_V2 R18, R13.H0_H0, R8.H0_H0, -R3.H0_H0 ;
        /*3d80*/                   HFMA2.BF16_V2 R19, R13.H0_H0, R9.reuse.H0_H0, -R12.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3d90*/                   HFMA2.BF16_V2 R23, R14.reuse.H0_H0, R8.H0_H0, R3.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3da0*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3db0*/                   HMUL2.BF16_V2 R13, R17, R6.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3dc0*/                   HFMA2.BF16_V2 R24, R14.H0_H0, R9.H0_H0, R12.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3dd0*/                   PRMT R9, R9, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3de0*/                   HFMA2.BF16_V2 R14, R15.H0_H0, R10.reuse.H0_H0, -R13.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3df0*/                   PRMT R5, R5, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3e00*/                   HFMA2.BF16_V2 R25, R16.H0_H0, R10.H0_H0, R13.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3e10*/                   PRMT R10, R10, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3e20*/                   HMUL2.BF16_V2 R17, R17, R7.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3e30*/                   PRMT R6, R6, 0x7632, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3e40*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3e50*/                   IMAD.U32 R3, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3e60*/                   HFMA2.BF16_V2 R15, R15.H0_H0, R11.reuse.H0_H0, -R17.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3e70*/                   PRMT R12, R11, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3e80*/                   HFMA2.BF16_V2 R16, R16.H0_H0, R11.H0_H0, R17.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3e90*/                   PRMT R13, R7, 0x7632, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3ea0*/                   IMAD.U32 R9, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3eb0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R7, R3, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3ec0*/                   IMAD.U32 R11, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3ed0*/                   PRMT R3, R18, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3ee0*/                   IMAD.U32 R4, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3ef0*/                   PRMT R5, R23, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3f00*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3f10*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3f20*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R10, R4, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3f30*/                   IMAD.U32 R8, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3f40*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R11, R6, R11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3f50*/                   PRMT R4, R19, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3f60*/                   PRMT R6, R24, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3f70*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3f80*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R5, R8, R3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3f90*/                   IMAD.U32 R9, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3fa0*/                   PRMT R3, R14, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3fb0*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3fc0*/                   PRMT R4, R25, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3fd0*/                   IMAD.U32 R13, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3fe0*/                   IMAD.U32 R8, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3ff0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R6, R6, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*4000*/                   IMAD.U32 R9, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*4010*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R12, R13, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4020*/                   PRMT R13, R7, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*4030*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R8, R9, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*4040*/                   PRMT R3, R15, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4050*/                   IMAD.MOV.U32 R9, RZ, RZ, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*4060*/                   PRMT R4, R16, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4070*/                   PRMT R13, R5, 0x9910, RZ ;
        /*4080*/                   STS.U8 [R22+UR4+0x40], R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*4090*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*40a0*/                   SHF.R.S32.HI R9, RZ, 0x8, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*40b0*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*40c0*/                   PRMT R14, R6, 0x9910, RZ ;
        /*40d0*/                   IMAD.MOV.U32 R7, RZ, RZ, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*40e0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R3, R4, R3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*40f0*/                   IMAD.MOV.U32 R4, RZ, RZ, R14 ;
        /*4100*/                   STS.U8 [R22+UR4+0x60], R9 ;
        /*4110*/                   LOP3.LUT R13, R22, 0x102, RZ, 0x3c, !PT ;
        /*4120*/                   SHF.R.S32.HI R7, RZ, 0x8, R7 ;
        /*4130*/                   STS.U8 [R22+UR4], R5 ;
        /*4140*/                   SHF.R.S32.HI R4, RZ, 0x8, R4 ;
        /*4150*/                   PRMT R9, R11, 0x9910, RZ ;
        /*4160*/                   STS.U8 [R22+UR4+0x20], R7 ;
        /*4170*/                   PRMT R14, R10, 0x9910, RZ ;
        /*4180*/                   STS.U8 [R13+UR4], R6 ;
        /*4190*/                   IMAD.MOV.U32 R7, RZ, RZ, R9 ;
        /*41a0*/                   STS.U8 [R13+UR4+0x20], R4 ;
        /*41b0*/                   PRMT R6, R3, 0x9910, RZ ;
        /*41c0*/                   PRMT R16, R8, 0x9910, RZ ;
        /*41d0*/                   SHF.R.S32.HI R14, RZ, 0x8, R14 ;
        /*41e0*/                   SHF.R.S32.HI R4, RZ, 0x8, R7 ;
        /*41f0*/                   IMAD.MOV.U32 R7, RZ, RZ, R6 ;
        /*4200*/                   PRMT R9, R12, 0x9910, RZ ;
        /*4210*/                   LOP3.LUT R5, R22, 0x81, RZ, 0x3c, !PT ;
        /*4220*/                   LOP3.LUT R6, R2, R21, RZ, 0xfc, !PT ;
        /*4230*/                   SHF.R.S32.HI R16, RZ, 0x8, R16 ;
        /*4240*/                   STS.U8 [R13+UR4+0x40], R10 ;
        /*4250*/                   LOP3.LUT R22, R22, 0x183, RZ, 0x3c, !PT ;
        /*4260*/                   SHF.R.S32.HI R7, RZ, 0x8, R7 ;
        /*4270*/                   STS.U8 [R13+UR4+0x60], R14 ;
        /*4280*/                   SHF.R.S32.HI R9, RZ, 0x8, R9 ;
        /*4290*/                   LOP3.LUT R2, R6.reuse, 0x3, RZ, 0x3c, !PT ;
        /*42a0*/                   STS.U8 [R5+UR4], R8 ;
        /*42b0*/                   LOP3.LUT R10, R6, 0x2, RZ, 0x3c, !PT ;
        /*42c0*/                   STS.U8 [R5+UR4+0x20], R16 ;
        /*42d0*/                   STS.U8 [R5+UR4+0x40], R11 ;
        /*42e0*/                   LOP3.LUT R8, R6, 0x1, RZ, 0x3c, !PT ;
        /*42f0*/                   STS.U8 [R5+UR4+0x60], R4 ;
        /*4300*/                   STS.U8 [R22+UR4], R3 ;
        /*4310*/                   STS.U8 [R22+UR4+0x20], R7 ;
        /*4320*/                   STS.U8 [R22+UR4+0x40], R12 ;
        /*4330*/                   STS.U8 [R22+UR4+0x60], R9 ;
        /*4340*/                   NOP ;
        /*4350*/                   LDS.U8 R4, [R2+UR4] ;
        /*4360*/                   LDS.U8 R7, [R10+UR4] ;
        /*4370*/                   LDS.U8 R11, [R2+UR4+0x4] ;
        /*4380*/                   LDS.U8 R15, [R2+UR4+0x8] ;
        /*4390*/                   LDS.U8 R19, [R2+UR4+0xc] ;
        /*43a0*/                   LDS.U8 R14, [R10+UR4+0x4] ;
        /*43b0*/                   LDS.U8 R18, [R10+UR4+0x8] ;
        /*43c0*/                   LDS.U8 R24, [R10+UR4+0xc] ;
        /*43d0*/                   LDS.U8 R9, [R8+UR4] ;
        /*43e0*/                   LDS.U8 R12, [R6+UR4] ;
        /*43f0*/                   LDS.U8 R13, [R8+UR4+0x4] ;
        /*4400*/                   LDS.U8 R16, [R6+UR4+0x4] ;
        /*4410*/                   LDS.U8 R17, [R8+UR4+0x8] ;
        /*4420*/                   LDS.U8 R22, [R6+UR4+0x8] ;
        /*4430*/                   LDS.U8 R23, [R8+UR4+0xc] ;
        /*4440*/                   LDS.U8 R26, [R6+UR4+0xc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4450*/                   LDCU.128 UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4460*/                   PRMT R4, R7, 0x3340, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4470*/                   IMAD.WIDE R2, R20, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*4480*/                   IMAD R5, R0, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4490*/                   IADD3 R2, P0, P2, R5, UR4, R2 ;
        /*44a0*/                   SHF.R.S32.HI R5, RZ, 0x1f, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*44b0*/                   PRMT R9, R12, 0x3340, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*44c0*/                   IADD3.X R3, PT, PT, R5, UR5, R3, P0, P2 ;
        /*44d0*/                   IADD3 R2, P0, PT, R21, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*44e0*/                   PRMT R5, R14, 0x3340, R11 ;
        /*44f0*/                   PRMT R16, R16, 0x3340, R13 ;
        /*4500*/                   PRMT R6, R18, 0x3340, R15 ;
        /*4510*/                   PRMT R17, R22, 0x3340, R17 ;
        /*4520*/                   PRMT R7, R24, 0x3340, R19 ;
        /*4530*/                   PRMT R26, R26, 0x3340, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4540*/                   IMAD.X R3, RZ, RZ, R3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4550*/                   PRMT R4, R9, 0x5410, R4 ;
        /*4560*/                   PRMT R5, R16, 0x5410, R5 ;
        /*4570*/                   PRMT R6, R17, 0x5410, R6 ;
        /*4580*/                   PRMT R7, R26, 0x5410, R7 ;
        /*4590*/               @P1 EXIT ;
        /*45a0*/                   STG.E.128 desc[UR10][R2.64], R4 ;
	// Compressor work CTA looks up its request and group; inactive metadata entries return.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 324
        /*45b0*/                   EXIT ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 192
        /*45c0*/                   UIADD3 UR6, UPT, UPT, -UR4, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 212
        /*45d0*/                   LDC R7, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*45e0*/                   LDCU.64 UR14, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*45f0*/                   UIMAD.WIDE UR4, UR6, 0x38e38e39, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*4600*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*4610*/                   LDCU.64 UR20, c[0x0][0x3b0] ;
	// Reduce the squared input and compute reciprocal RMS. Preserve BF16 rounding on the rotated inputs.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4620*/                   LDC R28, c[0x0][0x460] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*4630*/                   USHF.R.U32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4640*/                   LDCU.64 UR18, c[0x0][0x458] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*4650*/                   ULEA.HI.SX32 UR7, UR5, UR4, 0x1e ;
        /*4660*/                   USHF.R.S32.HI UR8, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4670*/                   USHF.L.U32 UR9, UR7, 0x3, URZ ;
        /*4680*/                   USHF.L.U64.HI UR12, UR7, 0x3, UR8 ;
        /*4690*/                   UIADD3 UR4, UP0, UPT, UR9, UR14, URZ ;
        /*46a0*/                   UIADD3.X UR5, UPT, UPT, UR12, UR15, URZ, UP0, !UPT ;
        /*46b0*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*46c0*/                   LDCU.64 UR14, c[0x0][0x440] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*46d0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*46e0*/                   LOP3.LUT R0, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*46f0*/                   LDCU UR4, c[0x0][0x448] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 212
        /*4700*/                   IMAD.WIDE R4, R7, 0x8, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4710*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 213
        /*4720*/                   IMAD.WIDE R6, R7, 0x8, R4 ;
        /*4730*/                   LDG.E.64 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4740*/                   LDG.E.64 R6, desc[UR10][R6.64] ;
        /*4750*/                   IMAD R8, R0, 0x56, RZ ;
        /*4760*/                   SHF.R.U32.HI R8, RZ, 0x8, R8 ;
        /*4770*/                   PRMT R8, R8, 0x9910, RZ ;
        /*4780*/                   IMAD R8, R8, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4790*/                   UIMAD.WIDE UR4, UR7, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*47a0*/                   IMAD.MOV R8, RZ, RZ, -R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 194
        /*47b0*/                   UIMAD UR6, UR7, -0x12, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*47c0*/                   ULEA UR14, UP1, UR4, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*47d0*/                   PRMT R9, R8, 0x7710, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 199
        /*47e0*/                   UISETP.GT.AND UP0, UPT, UR6, 0xf, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*47f0*/                   ULEA.HI.X UR15, UR4, UR15, UR5, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4800*/                   IMAD.IADD R8, R0, 0x1, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 199
        /*4810*/                   UISETP.GE.AND UP1, UPT, UR6, 0x10, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4820*/                   LOP3.LUT R8, R8, 0xff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4830*/                   @!UP0 LDCU UR18, c[0x0][0x450] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 215
        /*4840*/                   ISETP.NE.U32.AND P0, PT, R8, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4850*/                   @!UP0 LDCU UR19, c[0x0][0x454] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 215
        /*4860*/                   ISETP.GE.U32.AND P1, PT, R0, 0x1e, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*4870*/                   @UP1 USHF.L.U32 UR4, UR6, 0x8, URZ ;
        /*4880*/                   @UP1 ULEA UR5, UP0, UR6, UR14, 0x9 ;
        /*4890*/                   @UP1 ULEA.HI.X UR13, UR4, UR15, URZ, 0x1, UP0 ;
        /*48a0*/                   @UP1 UIADD3 UR4, UP0, UPT, UR5, 0x2000, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*48b0*/                   @!UP1 USHF.L.U32 UR16, UR6, 0x9, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*48c0*/                   @UP1 UIADD3.X UR5, UPT, UPT, URZ, UR13, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*48d0*/                   @!UP1 ULEA UR4, UP0, UR6, UR14, 0xa ;
        /*48e0*/                   @!UP1 ULEA.HI.X.SX32 UR5, UR16, UR15, 0x1, UP0 ;
        /*48f0*/                   IMAD.U32 R22, RZ, RZ, UR4 ;
        /*4900*/                   IMAD.U32 R23, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 217
        /*4910*/                   SEL R9, R6, R2.reuse, !P0 ;
        /*4920*/                   SEL R11, R7, R3.reuse, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4930*/                   ISETP.NE.U32.AND P0, PT, R8, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 217
        /*4940*/                   SEL R7, R9, R2, !P1 ;
        /*4950*/                   SEL R9, R11, R3, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 216
        /*4960*/                   SEL R4, R4, R7, !P0 ;
        /*4970*/                   SEL R5, R5, R9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*4980*/                   LEA R20, P0, R4.reuse, UR20, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4990*/                   IMAD.U32 R2, RZ, RZ, UR18 ;
        /*49a0*/                   IMAD.U32 R3, RZ, RZ, UR19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*49b0*/                   LEA.HI.X R21, R4, UR21, R5, 0x7, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*49c0*/                   IMAD.SHL.U32 R8, R0.reuse, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 208
        /*49d0*/                   IMAD.WIDE.U32 R18, R0, 0x2, R2 ;
	// Read full RMSNorm weights and reload rotated halves under the rotary layout. Main source values are likewise loaded twice at lines 223–227.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 207
        /*49e0*/                   IMAD.WIDE.U32 R4, R8, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*49f0*/                   LDG.E.U16 R10, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*4a00*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4a10*/                   LDG.E.U16 R24, desc[UR10][R18.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 223
        /*4a20*/                   IMAD.WIDE.U32 R2, R8, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*4a30*/                   LDG.E.U16 R9, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*4a40*/                   LDG.E.U16 R11, desc[UR10][R20.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4a50*/                   LDG.E.128 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 222
        /*4a60*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4a70*/                   LDG.E.128 R12, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 226
        /*4a80*/                   IMAD.WIDE.U32 R22, R0, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4a90*/                   LDG.E.U16 R29, desc[UR10][R22.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4aa0*/                   LDG.E.U16 R16, desc[UR10][R22.64] ;
        /*4ab0*/                   PRMT R18, R12.reuse, 0x7632, R18 ;
        /*4ac0*/                   IMAD.U32 R25, R12, 0x10000, RZ ;
        /*4ad0*/                   PRMT R12, R13.reuse, 0x7632, R12 ;
        /*4ae0*/                   IMAD.U32 R26, R13, 0x10000, RZ ;
        /*4af0*/                   PRMT R13, R14.reuse, 0x7632, R13 ;
        /*4b00*/                   IMAD.U32 R17, R14, 0x10000, RZ ;
        /*4b10*/                   PRMT R14, R15, 0x7632, R14 ;
        /*4b20*/                   IMAD.U32 R21, R18, 0x10000, RZ ;
        /*4b30*/                   IMAD.U32 R15, R15, 0x10000, RZ ;
        /*4b40*/                   IMAD.U32 R27, R12, 0x10000, RZ ;
        /*4b50*/                   IMAD.U32 R18, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4b60*/                   FMUL R12, R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4b70*/                   IMAD.U32 R22, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4b80*/                   FMUL R20, R15, R15 ;
        /*4b90*/                   FMUL R14, R27, R27 ;
        /*4ba0*/                   FMUL R13, R18, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4bb0*/                   FFMA R12, R25, R25, R12 ;
        /*4bc0*/                   FFMA R19, R17, R17, R20 ;
        /*4bd0*/                   FFMA R14, R21, R21, R14 ;
        /*4be0*/                   FFMA R13, R22, R22, R13 ;
        /*4bf0*/                   FADD R12, R12, R19 ;
        /*4c00*/                   FADD R13, R14, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c10*/                   FADD R12, R12, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c20*/                   SHFL.BFLY PT, R13, R12, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c30*/                   FADD R13, R12, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c40*/                   SHFL.BFLY PT, R14, R13, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c50*/                   FADD R14, R13, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c60*/                   SHFL.BFLY PT, R19, R14, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c70*/                   FADD R19, R14, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c80*/                   SHFL.BFLY PT, R20, R19, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c90*/                   FADD R20, R19, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4ca0*/                   SHFL.BFLY PT, R23, R20, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4cb0*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4cc0*/                   FADD R23, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4cd0*/                   FFMA R23, R23, 0.00390625, R28 ;
        /*4ce0*/                   MUFU.RSQ R28, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4cf0*/                   IMAD.U32 R29, R29, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4d00*/                   PRMT R12, R4, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4d10*/                   FADD R24, R24, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4d20*/                   IMAD.U32 R14, R5, 0x10000, RZ ;
        /*4d30*/                   IMAD.U32 R13, R4, 0x10000, RZ ;
        /*4d40*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*4d50*/                   FADD R20, R14, 1 ;
        /*4d60*/                   FADD R13, R13, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4d70*/                   FMUL R29, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4d80*/                   FADD R14, R12, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4d90*/                   FMUL R24, R24, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4da0*/                   FMUL R12, R25, R28.reuse ;
        /*4db0*/                   FMUL R21, R21, R28.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4dc0*/                   PRMT R4, R5, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4dd0*/                   FMUL R23, R26, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4de0*/                   PRMT R5, R6, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4df0*/                   F2F.BF16.F32 R24, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4e00*/                   FMUL R12, R13, R12 ;
        /*4e10*/                   FMUL R13, R14, R21 ;
        /*4e20*/                   FMUL R14, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4e30*/                   IMAD.U32 R19, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4e40*/                   IMAD.U32 R20, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4e50*/                   IMAD.U32 R23, R16, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4e60*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
        /*4e70*/                   IMAD.U32 R5, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4e80*/                   FMUL R17, R17, R28.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4e90*/                   FMUL R23, R28, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4ea0*/                   FADD R10, R19, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4eb0*/                   FADD R20, R20, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4ec0*/                   PRMT R6, R7, 0x7632, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4ed0*/                   FMUL R27, R27, R28.reuse ;
        /*4ee0*/                   FMUL R22, R22, R28.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4ef0*/                   FADD R4, R4, 1 ;
        /*4f00*/                   FADD R5, R5, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4f10*/                   FMUL R16, R15, R28 ;
        /*4f20*/                   FMUL R10, R10, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4f30*/                   FMUL R20, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4f40*/                   FMUL R15, R4, R27 ;
        /*4f50*/                   FMUL R17, R5, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4f60*/                   IMAD.U32 R7, R7, 0x10000, RZ ;
        /*4f70*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*4f80*/                   IMAD.U32 R5, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4f90*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*4fa0*/                   IMAD.U32 R4, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4fb0*/                   FMUL R21, R18, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4fc0*/                   F2FP.BF16.F32.PACK_AB R20, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4fd0*/                   FADD R7, R7, 1 ;
        /*4fe0*/                   FADD R6, R6, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*4ff0*/                   FMUL R18, R5, R24.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*5000*/                   FMUL R4, R4, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*5010*/                   FMUL R16, R7, R16 ;
        /*5020*/                   FMUL R19, R6, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*5030*/                   FHFMA.BF16 R28, R9, R20.reuse, -R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*5040*/                   FHFMA.BF16 R29, R11, R20, R4 ;
        /*5050*/                   BRA.U !UP1, `(.L_x_4) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 233
        /*5060*/                   LDCU.64 UR4, c[0x0][0x490] ;
        /*5070*/                   UIADD3 UR4, UP0, UPT, UR9, UR4, URZ ;
        /*5080*/                   UIADD3.X UR5, UPT, UPT, UR12, UR5, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*5090*/                   IMAD.U32 R20, RZ, RZ, UR4 ;
        /*50a0*/                   IMAD.U32 R21, RZ, RZ, UR5 ;
        /*50b0*/                   LDG.E.64 R20, desc[UR10][R20.64] ;
        /*50c0*/                   ISETP.GE.AND P0, PT, R21, RZ, PT ;
        /*50d0*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 245
        /*50e0*/                   LDG.E.128 R4, desc[UR10][R2.64+0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*50f0*/                   IMAD.WIDE.U32 R22, R21, -0xf0f0f0f, RZ ;
        /*5100*/                   LDCU.64 UR8, c[0x0][0x480] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*5110*/                   LDC R18, c[0x0][0x488] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5120*/                   F2FP.BF16.F32.PACK_AB R12, R13, R12 ;
        /*5130*/                   UIADD3 UR6, UPT, UPT, UR6, -0x10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5140*/                   IMAD.WIDE.U32 R24, P0, R20.reuse, -0xf0f0f10, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5150*/                   F2FP.BF16.F32.PACK_AB R13, R15, R14 ;
        /*5160*/                   F2FP.BF16.F32.PACK_AB R14, R17, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5170*/                   IMAD.WIDE.U32 R22, R20, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5180*/                   F2FP.BF16.F32.PACK_AB R15, R19, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5190*/                   IMAD.X R27, RZ, RZ, RZ, P0 ;
        /*51a0*/                   IADD3 RZ, P0, PT, R23, R24, RZ ;
        /*51b0*/                   IMAD.MOV.U32 R26, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*51c0*/                   LDC.64 R24, c[0x0][0x478] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*51d0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR8 ;
        /*51e0*/                   IMAD.WIDE.U32.X R22, R21, -0xf0f0f10, R26, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*51f0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5200*/                   SHF.R.U64 R9, R22, 0xa, R23.reuse ;
        /*5210*/                   SHF.R.U32.HI R22, RZ, 0xa, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*5220*/                   IMAD.WIDE.U32 R20, R9, -0x440, R20 ;
        /*5230*/                   IMAD R2, R22.reuse, -0x440, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5240*/                   IMAD R22, R22, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*5250*/                   IADD3 R2, PT, PT, R21, -R9, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5260*/                   IMAD R11, R9, UR4, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*5270*/                   IMAD R21, R2, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5280*/                   IMAD.WIDE.U32 R2, R9, UR8, RZ ;
        /*5290*/                   IMAD.IADD R11, R3, 0x1, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*52a0*/                   LEA R9, P0, R2, R24, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*52b0*/                   IMAD R23, R20.reuse, UR5, R21 ;
        /*52c0*/                   IMAD.WIDE.U32 R20, R20, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*52d0*/                   LEA.HI.X R11, R2, R25, R11, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*52e0*/                   ISETP.GT.U32.AND P0, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*52f0*/                   IMAD R3, R18, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*5300*/                   LEA R18, P1, R20, R9, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*5310*/                   IMAD.IADD R2, R21, 0x1, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*5320*/                   LEA R9, P2, R3.reuse, R18, 0x1 ;
        /*5330*/                   LEA.HI.X R20, R20, R11, R2, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5340*/                   LEA R8, P1, R8, R9.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*5350*/                   LEA.HI.X.SX32 R3, R3, R20, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5360*/                   LEA R2, P3, R0, R9, 0x1 ;
        /*5370*/                   F2FP.BF16.F32.PACK_AB R0, R29, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5380*/                   IMAD.X R9, RZ, RZ, R3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5390*/                   IMAD.X R3, RZ, RZ, R3, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*53a0*/                   PRMT R10, R0, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*53b0*/               @P0 STG.E.128 desc[UR10][R8.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*53c0*/                   STG.E.U16 desc[UR10][R2.64], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*53d0*/                   STG.E.U16 desc[UR10][R2.64+0x40], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 255
        /*53e0*/                   STG.E.128 desc[UR10][R8.64+0x200], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*53f0*/                   EXIT ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*5400*/                   LDCU.64 UR12, c[0x0][0x468] ;
        /*5410*/                   IMAD.SHL.U32 R11, R8, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5420*/                   ISETP.GT.U32.AND P2, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*5430*/                   LDC.64 R8, c[0x0][0x470] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*5440*/                   USHF.L.U32 UR9, UR6, 0x8, URZ ;
        /*5450*/                   F2FP.BF16.F32.PACK_AB R28, R29, R28 ;
        /*5460*/                   UIMAD.WIDE UR4, UR6, 0x100, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5470*/                   F2FP.BF16.F32.PACK_AB R20, R13, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*5480*/                   ULEA UR6, UP0, UR7, UR9, 0xc ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5490*/                   F2FP.BF16.F32.PACK_AB R21, R15, R14 ;
        /*54a0*/                   F2FP.BF16.F32.PACK_AB R22, R17, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*54b0*/                   ULEA.HI.X UR5, UR7, UR5, UR8, 0xc, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*54c0*/                   F2FP.BF16.F32.PACK_AB R23, R19, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*54d0*/                   USHF.L.U32 UR7, UR6, 0x1, URZ ;
        /*54e0*/                   USHF.L.U64.HI UR6, UR6, 0x1, UR5 ;
        /*54f0*/                   UIADD3 UR4, UP0, UPT, UR7, UR12, URZ ;
        /*5500*/                   UIADD3.X UR5, UPT, UPT, UR6, UR13, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5510*/                   IADD3 R6, P0, PT, R11, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5520*/                   LEA R4, P1, R0, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*5530*/                   PRMT R0, R28, 0x7632, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5540*/                   IMAD.X R7, RZ, RZ, UR5, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5550*/                   IMAD.X R5, RZ, RZ, UR5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5560*/               @P2 STG.E.128 desc[UR10][R6.64], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5570*/                   STG.E.U16 desc[UR10][R4.64], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*5580*/                   STG.E.U16 desc[UR10][R4.64+0x40], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 264
        /*5590*/                   LDG.E.128 R12, desc[UR10][R2.64+0x200] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*55a0*/                   IADD3 R8, P0, P1, R11, UR7, R8 ;
        /*55b0*/                   IADD3.X R9, PT, PT, RZ, UR6, R9, P0, P1 ;
        /*55c0*/                   STG.E.128 desc[UR10][R8.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 262
        /*55d0*/                   EXIT ;
.L_x_5:
        /*55e0*/                   BRA `(.L_x_5);
        /*55f0*/                   NOP;
        /*5600*/                   NOP;
        /*5610*/                   NOP;
        /*5620*/                   NOP;
        /*5630*/                   NOP;
        /*5640*/                   NOP;
        /*5650*/                   NOP;
        /*5660*/                   NOP;
        /*5670*/                   NOP;
.L_x_6:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
