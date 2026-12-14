// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
// PTX ptx/triton/_qsa_prepare_kernel/4d74f7af.ptx
// PTX SHA-256 384a973c6be23719a9a2e6b8c006b3461a8d34fcbb0d7235371b637ce40f7431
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
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0050*/                   UIADD3 UR4, UPT, UPT, UR16, 0x1, URZ ;
        /*0060*/                   ULEA.HI UR4, UR4, UR4, URZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 187
        /*0070*/                   ULOP3.LUT UR4, UR4, 0xfffffffe, URZ, 0xc0, !UPT ;
        /*0080*/                   UIADD3 UR4, UPT, UPT, UR4, UR5, URZ ;
	// The program ID selects the main-attention, indexer Q, or compressor branch. Main Q/KV uses one CTA per token and head.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 188
        /*0090*/                   UISETP.GE.AND UP0, UPT, UR6, UR4, UPT ;
        /*00a0*/                   BRA.U UP0, `(.L_x_0) ;
	// Indexer Q CTAs tile tokens and heads so they can reuse position-table values within a CTA.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 266
        /*00b0*/                   UISETP.GE.AND UP0, UPT, UR6, UR5, UPT ;
        /*00c0*/                   BRA.U UP0, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 331
        /*00d0*/                   LDCU.64 UR8, c[0x0][0x418] ;
        /*00e0*/                   USHF.L.U32 UR4, UR6, 0x1, URZ ;
        /*00f0*/                   ULEA UR6, UP0, UR6, UR8, 0x3 ;
        /*0100*/                   ULEA.HI.X.SX32 UR4, UR4, UR9, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 333
        /*0110*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*0120*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
        /*0130*/                   LDG.E.64 R2, desc[UR10][R2.64] ;
        /*0140*/                   ISETP.GE.AND P0, PT, R2, RZ, PT ;
        /*0150*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 336
        /*0160*/                   LDC.64 R4, c[0x0][0x400] ;
        /*0170*/                   LDC.64 R6, c[0x0][0x408] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0180*/                   S2R R10, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0190*/                   LDCU.64 UR4, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 336
        /*01a0*/                   LEA R4, P0, R2, R4, 0x2 ;
        /*01b0*/                   LEA.HI.X R5, R2, R5, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*01c0*/                   LDG.E R0, desc[UR10][R4.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 337
        /*01d0*/                   LDG.E R9, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*01e0*/                   LEA R6, P0, R0, R6, 0x3 ;
        /*01f0*/                   LEA.HI.X.SX32 R7, R0, R7, 0x3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0200*/                   LDG.E.64 R6, desc[UR10][R6.64+-0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*0210*/                   IMAD.IADD R8, R0, 0x1, -R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0220*/                   SHF.R.S32.HI R11, RZ, 0x1f, R8 ;
        /*0230*/                   IADD3 R16, P0, PT, -R8, R6, RZ ;
        /*0240*/                   IADD3 R15, P1, PT, R6, 0x1, RZ ;
        /*0250*/                   IMAD.X R17, R7, 0x1, ~R11, P0 ;
        /*0260*/                   IADD3 R13, P0, PT, R16, 0x1, RZ ;
        /*0270*/                   IMAD.X R11, RZ, RZ, R7, P1 ;
        /*0280*/                   IMAD.X R18, RZ, RZ, R17, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 341
        /*0290*/                   SHF.R.S32.HI R4, RZ, 0x1f, R11 ;
        /*02a0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R18 ;
        /*02b0*/                   LEA.HI R4, P1, R4, R15, RZ, 0x2 ;
        /*02c0*/                   LEA.HI R7, P0, R6, R13, RZ, 0x2 ;
        /*02d0*/                   IMAD.X R5, RZ, RZ, R11, P1 ;
        /*02e0*/                   IMAD.X R6, RZ, RZ, R18, P0 ;
        /*02f0*/                   SHF.R.S64 R4, R4, 0x2, R5 ;
        /*0300*/                   SHF.R.S64 R7, R7, 0x2, R6.reuse ;
        /*0310*/                   SHF.R.S32.HI R6, RZ, 0x2, R6 ;
        /*0320*/                   IADD3 R4, P0, PT, R4, -R7, RZ ;
        /*0330*/                   LEA.HI.X.SX32 R6, R5, ~R6, 0x1e, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*0340*/                   ISETP.GT.U32.AND P0, PT, R4, R3, PT ;
        /*0350*/                   SHF.R.S32.HI R5, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0360*/                   LOP3.LUT R11, R10, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*0370*/                   ISETP.GT.AND.EX P0, PT, R6, R5, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0380*/                   LEA R4, P1, R11.reuse, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0390*/                   IMAD.SHL.U32 R12, R11, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*03a0*/                   LEA.HI.X R5, R12, UR5, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*03b0*/              @!P0 BRA `(.L_x_2) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*03c0*/                   LDC.64 R6, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*03d0*/                   LDCU UR5, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 330
        /*03e0*/                   LDG.E.64 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*03f0*/                   LDCU.64 UR6, c[0x0][0x428] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0400*/                   LDC.64 R20, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0410*/                   LDC R33, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0420*/                   LEA R6, P0, R2, R6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0430*/                   LDC R47, c[0x0][0x434] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0440*/                   LEA.HI.X R7, R2, R7, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0450*/                   LDG.E R2, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*0460*/                   IADD3 R14, P0, PT, R16, 0x5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0470*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*0480*/                   IMAD.X R41, RZ, RZ, R17, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0490*/                   SHF.R.S32.HI R32, RZ, 0x1f, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*04a0*/                   SHF.R.S32.HI R39, RZ, 0x1f, R41 ;
        /*04b0*/                   LEA.HI R39, P0, R39, R14, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*04c0*/                   IMAD.SHL.U32 R14, R3, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*04d0*/                   LOP3.LUT R39, R39, 0xfffffffc, RZ, 0xc0, !PT ;
        /*04e0*/                   IADD3 R39, P1, PT, R14, R39, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*04f0*/                   SHF.R.S32.HI R14, RZ, 0x1f, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0500*/                   IADD3 R22, P4, PT, R39, -0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*0510*/                   IADD3.X R41, PT, PT, R14, RZ, R41, P1, P0 ;
        /*0520*/                   LOP3.LUT R14, RZ, R16, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0530*/                   ISETP.LT.U32.AND P0, PT, R0, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0540*/                   SHF.R.S32.HI R16, RZ, 0x1f, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0550*/                   IMNMX R15, RZ, R2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0560*/                   IMAD.WIDE.U32 R6, R15.reuse, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0570*/                   LDCU UR5, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0580*/                   IMAD R27, R15, UR4, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0590*/                   LEA R23, P2, R6.reuse, R20, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 352
        /*05a0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR16 ;
        /*05b0*/                   LOP3.LUT R7, RZ, R17, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*05c0*/                   LEA.HI.X R27, R6, R21, R27, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*05d0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*05e0*/                   IADD3 R17, P1, PT, R9, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*05f0*/                   IADD3 R14, P2, PT, R39, -0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0600*/                   ISETP.LT.AND.EX P0, PT, R6, UR4, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0610*/                   IMAD.X R28, R16, 0x1, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0620*/                   IADD3.X R15, PT, PT, R41, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*0630*/                   IADD3 R20, P2, PT, R39, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0640*/                   SEL R40, R6, UR4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0650*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0660*/                   SEL R29, R0, UR16, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0670*/                   SHF.R.S32.HI R7, RZ, 0x1f, R15.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0680*/                   IADD3 R6, P1, PT, R14, R17.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0690*/                   IADD3 R36, P0, PT, R20, R17, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*06a0*/                   IADD3.X R19, PT, PT, R41, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*06b0*/                   IMAD.X R25, R15, 0x1, R28.reuse, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*06c0*/                   LEA.HI R7, P3, R7, R14, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*06d0*/                   ISETP.GE.U32.AND P2, PT, R6.reuse, R9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*06e0*/                   IMAD.X R35, R19, 0x1, R28, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*06f0*/                   ISETP.GT.U32.AND P0, PT, R6, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0700*/                   IMAD.X R26, RZ, RZ, R15, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0710*/                   IADD3 R39, P5, PT, R39, -0x2, RZ ;
        /*0720*/                   ISETP.GT.U32.AND P3, PT, R29, R6, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*0730*/                   ISETP.GE.AND.EX P2, PT, R25, R16, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0740*/                   LOP3.LUT R7, R7, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0750*/                   ISETP.GT.AND.EX P0, PT, R25, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0760*/                   IADD3 R30, P6, PT, R22, R17.reuse, RZ ;
        /*0770*/                   IADD3 R38, P1, PT, R39, R17, RZ ;
        /*0780*/                   ISETP.GT.AND.EX P3, PT, R40, R25, P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0790*/                   IADD3 R24, P2, PT, -R7, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*07a0*/                   SEL R17, R6, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*07b0*/                   LOP3.LUT R26, R26, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*07c0*/                   LDC.64 R6, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*07d0*/                   IADD3.X R21, PT, PT, R41.reuse, -0x1, RZ, P4, !PT ;
        /*07e0*/                   IADD3.X R41, PT, PT, R41, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*07f0*/                   IMAD.X R26, R15, 0x1, ~R26, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0800*/                   SEL R25, R25, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0810*/                   IMAD.X R34, R21, 0x1, R28.reuse, P6 ;
        /*0820*/                   ISETP.GT.U32.AND P0, PT, R29, R36, PT ;
        /*0830*/                   IMAD.X R37, R41, 0x1, R28, P1 ;
        /*0840*/                   ISETP.GT.U32.AND P2, PT, R29, R30, PT ;
        /*0850*/                   ISETP.GT.U32.AND P4, PT, R29, R38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0860*/                   IMAD R29, R26, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0870*/                   ISETP.GE.U32.AND P5, PT, R36, R9.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*0880*/                   ISETP.GE.U32.AND P6, PT, R30, R9.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0890*/                   IMAD R43, R32, R24, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08a0*/                   ISETP.GE.U32.AND P1, PT, R38, R9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*08b0*/                   ISETP.GE.AND.EX P5, PT, R35, R16.reuse, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08c0*/                   ISETP.GE.AND.EX P6, PT, R34, R16, PT, P6 ;
        /*08d0*/                   ISETP.GE.AND.EX P1, PT, R37, R16, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*08e0*/                   IMAD R16, R25, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*08f0*/                   SHF.R.S32.HI R29, RZ, 0x1f, R41 ;
        /*0900*/                   IMAD.WIDE.U32 R24, R24, R33, RZ ;
        /*0910*/                   ISETP.GT.AND.EX P0, PT, R40.reuse, R35, P5, P0 ;
        /*0920*/                   ISETP.GT.AND.EX P4, PT, R40, R37, P1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0930*/                   IMAD R31, R17, UR4, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0940*/                   LEA R28, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0950*/                   IMAD.IADD R26, R25, 0x1, R43 ;
        /*0960*/                   LEA.HI R25, P1, R29, R39, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0970*/                   IMAD.WIDE.U32 R16, R17, UR5, RZ ;
        /*0980*/                   ISETP.GT.AND.EX P2, PT, R40, R34, P6, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0990*/                   LEA.HI.X R26, R24, R27, R26, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*09a0*/                   IMAD.IADD R31, R17, 0x1, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*09b0*/                   LEA R29, P5, R16.reuse, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*09c0*/                   IMAD.X R17, RZ, RZ, R41, P1 ;
        /*09d0*/                   LOP3.LUT R24, R25, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*09e0*/                   LEA.HI.X R25, R16, R7, R31, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*09f0*/                   IADD3 R24, P5, PT, -R24, R39, RZ ;
        /*0a00*/                   LOP3.LUT R16, R17, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a10*/                   ISETP.GE.U32.AND P1, PT, R14, R13, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a20*/                   ISETP.GT.U32.AND P6, PT, R38, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a30*/                   IMAD.X R16, R41, 0x1, ~R16, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a40*/                   ISETP.GE.AND.EX P1, PT, R15, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a50*/                   ISETP.GT.AND.EX P5, PT, R37.reuse, RZ, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0a60*/                   SEL R26, R26, R25, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a70*/                   SEL R25, R37, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0a80*/                   SEL R28, R28, R29, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a90*/                   IMAD R29, R16, R33.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0aa0*/                   SEL R17, R38, RZ, P5 ;
        /*0ab0*/                   IMAD R16, R25, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ac0*/                   SHF.R.S32.HI R41, RZ, 0x1f, R21 ;
        /*0ad0*/                   IMAD R37, R32, R24, R29 ;
        /*0ae0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0af0*/                   IMAD R29, R17, UR4, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b00*/                   LEA.HI R41, P5, R41, R22, RZ, 0x3 ;
        /*0b10*/                   IMAD.WIDE.U32 R24, R24, R33, RZ ;
        /*0b20*/                   LEA.HI R31, P6, R31, R20, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0b30*/                   ISETP.GT.U32.AND P1, PT, R20, R13, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0b40*/                   IMAD.WIDE.U32 R16, R17, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b50*/                   LOP3.LUT R41, R41, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0b60*/                   LOP3.LUT R31, R31, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0b70*/                   IMAD.X R44, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0b80*/                   LEA R38, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b90*/                   IMAD.X R42, RZ, RZ, R19, P6 ;
        /*0ba0*/                   IMAD.IADD R37, R25, 0x1, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0bb0*/                   LEA R25, P6, R16, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0bc0*/                   IMAD.IADD R17, R17, 0x1, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0bd0*/                   LOP3.LUT R44, R44, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0be0*/                   LEA.HI.X R37, R24, R27, R37, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0bf0*/                   LEA.HI.X R16, R16, R7, R17, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0c00*/                   ISETP.GT.AND.EX P5, PT, R19, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c10*/                   ISETP.GT.U32.AND P6, PT, R30, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0c20*/                   SEL R37, R16, R37, P5 ;
        /*0c30*/                   SEL R38, R25, R38, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0c40*/                   LDC.64 R16, c[0x0][0x410] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c50*/                   ISETP.GT.AND.EX P6, PT, R34, RZ, PT, P6 ;
        /*0c60*/                   ISETP.GT.U32.AND P5, PT, R36, RZ, PT ;
        /*0c70*/                   SEL R34, R34, RZ, P6 ;
        /*0c80*/                   ISETP.GT.AND.EX P5, PT, R35.reuse, RZ, PT, P5 ;
        /*0c90*/                   SEL R29, R30, RZ, P6 ;
        /*0ca0*/                   IMAD R40, R34, UR5, RZ ;
        /*0cb0*/                   SEL R30, R35, RZ, P5 ;
        /*0cc0*/                   SEL R43, R36, RZ, P5 ;
        /*0cd0*/                   IMAD R45, R29, UR4, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ce0*/                   IADD3 R41, P5, PT, -R41, R22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0cf0*/                   IMAD.WIDE.U32 R24, R29, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d00*/                   LOP3.LUT R42, R42, 0x7fffffff, RZ, 0xc0, !PT ;
        /*0d10*/                   IADD3 R40, P6, PT, -R31, R20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d20*/                   IMAD R46, R30, UR5, RZ ;
        /*0d30*/                   ISETP.GT.AND.EX P1, PT, R19, R18, P4, P1 ;
        /*0d40*/                   IMAD.WIDE.U32 R30, R43, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d50*/                   IMAD.X R44, R21, 0x1, ~R44, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0d60*/                   LEA R39, P5, R24, R6.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d70*/                   IMAD.IADD R45, R25, 0x1, R45 ;
        /*0d80*/                   IMAD R25, R43, UR4, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*0d90*/                   LDCU UR4, c[0x0][0x438] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0da0*/                   IMAD.X R42, R19, 0x1, ~R42, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0db0*/                   LEA R43, P6, R30, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0dc0*/                   IMAD R6, R44, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0dd0*/                   LEA.HI.X R45, R24, R7, R45, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0de0*/                   IMAD.IADD R44, R31, 0x1, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0df0*/                   LEA R16, P5, R36, R16, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e00*/                   IMAD.WIDE.U32 R24, R41, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0e10*/                   LEA.HI.X R44, R30, R7, R44, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e20*/                   IMAD R41, R32, R41, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0e30*/                   LEA.HI.X R17, R36, R17, R35, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e40*/                   IMAD R35, R42, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0e50*/                   LEA R6, P6, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e60*/                   IMAD.IADD R7, R25, 0x1, R41 ;
        /*0e70*/                   ISETP.GE.U32.AND P5, PT, R14, R13, PT ;
        /*0e80*/                   IMAD.WIDE.U32 R30, R40, R33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0e90*/                   LEA.HI.X R7, R24, R27, R7, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ea0*/                   IMAD R35, R32, R40, R35 ;
        /*0eb0*/                   ISETP.GE.AND.EX P6, PT, R15, R18.reuse, P3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0ec0*/                   LEA R42, P5, R30, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ed0*/                   IMAD.IADD R23, R31, 0x1, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0ee0*/                   ISETP.GE.U32.AND P3, PT, R20, R13, PT ;
        /*0ef0*/                   P2R R32, PR, RZ, 0x40 ;
        /*0f00*/                   ISETP.GE.AND.EX P3, PT, R19, R18, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0f10*/                   LEA.HI.X R23, R30, R27, R23, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0f20*/                   ISETP.GE.AND P5, PT, R2, R47, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0f30*/                   SEL R42, R42, R43, !P3 ;
        /*0f40*/                   SEL R23, R23, R44, !P3 ;
        /*0f50*/                   ISETP.LT.U32.AND P3, PT, R14, R13, PT ;
        /*0f60*/                   ISETP.GT.AND P5, PT, R2, -0x1, !P5 ;
        /*0f70*/                   ISETP.LT.AND.EX P6, PT, R15, R18.reuse, P5, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*0f80*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x1 ;
        /*0f90*/                   ISETP.LT.U32.AND P3, PT, R22, R13.reuse, PT ;
        /*0fa0*/                   P2R R2, PR, RZ, 0x40 ;
        /*0fb0*/                   ISETP.LE.U32.AND P6, PT, R20, R13, PT ;
        /*0fc0*/                   ISETP.LT.AND.EX P3, PT, R21, R18.reuse, P5, P3 ;
        /*0fd0*/                   ISETP.LE.AND.EX P6, PT, R19, R18, P5, P6 ;
        /*0fe0*/                   P2R R14, PR, RZ, 0x40 ;
        /*0ff0*/                   ISETP.LT.U32.AND P6, PT, R20, R13, PT ;
        /*1000*/                   ISETP.LT.AND.EX P5, PT, R19, R18, P5, P6 ;
        /*1010*/                   P2R R25, PR, RZ, 0x20 ;
        /*1020*/                   ISETP.NE.AND P5, PT, R14, RZ, PT ;
        /*1030*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*1040*/                   UIMAD UR4, UR4, 0x110, URZ ;
        /*1050*/                   P2R R27, PR, RZ, 0x2 ;
        /*1060*/                   IMAD.SHL.U32 R43, R12, 0x2, RZ ;
        /*1070*/                   P2R R24, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*1080*/               @P0 LDG.E.64 R14, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*1090*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR4 ;
        /*10a0*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*10b0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*10c0*/                   ISETP.GE.U32.AND P1, PT, R14, UR4, PT ;
        /*10d0*/                   ISETP.GT.U32.AND P4, PT, R14, -0x1, PT ;
        /*10e0*/                   ISETP.GE.AND.EX P1, PT, R15, UR5, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*10f0*/                   LDCU.64 UR4, c[0x0][0x3b0] ;
        /*1100*/                   ISETP.GT.AND.EX P1, PT, R15, -0x1, !P1, P4 ;
        /*1110*/                   ISETP.GE.U32.AND P4, PT, R20, R13, PT ;
        /*1120*/                   ISETP.GE.AND.EX P4, PT, R19, R18, P0, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 360
        /*1130*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*1140*/                   ISETP.GE.U32.AND P1, PT, R22, R13, PT ;
        /*1150*/                   ISETP.GE.AND.EX P2, PT, R21.reuse, R18.reuse, P2, P1 ;
        /*1160*/                   ISETP.GE.AND.EX P1, PT, R21, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*1170*/                   SEL R18, R39, R6, P1 ;
        /*1180*/                   SEL R2, R45, R7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 423
        /*1190*/                   LDC R39, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*11a0*/                   IADD3 R18, P6, PT, R43, R18, RZ ;
        /*11b0*/                   IMAD.X R19, RZ, RZ, R2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*11c0*/                   PLOP3.LUT P6, PT, P0, P2, P3, 0xe0, 0x0 ;
        /*11d0*/                   P2R R20, PR, RZ, 0x10 ;
        /*11e0*/                   ISETP.NE.AND P4, PT, R32, RZ, PT ;
        /*11f0*/                   PLOP3.LUT P5, PT, P0, P5, P4, 0xe0, 0x0 ;
        /*1200*/                   P2R R2, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1210*/               @P6 LDG.E.64 R16, desc[UR10][R18.64] ;
        /*1220*/                   ISETP.NE.AND P6, PT, R27, RZ, PT ;
        /*1230*/                   ISETP.NE.AND P5, PT, R24, RZ, PT ;
        /*1240*/                   ISETP.NE.AND P4, PT, R20, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*1250*/                   PLOP3.LUT P6, PT, P0, P6, P5, 0xe0, 0x0 ;
        /*1260*/                   ISETP.NE.AND P5, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*1270*/                   LDC.64 R24, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*1280*/                   PLOP3.LUT P4, PT, P0, P5, P4, 0xe0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1290*/                   IADD3 R30, P5, PT, R43, R28, RZ ;
        /*12a0*/                   IMAD.X R31, RZ, RZ, R26, P5 ;
        /*12b0*/                   IADD3 R40, P5, PT, R43, R38, RZ ;
        /*12c0*/                   IMAD.X R41, RZ, RZ, R37, P5 ;
        /*12d0*/                   IADD3 R42, P5, PT, R43, R42, RZ ;
        /*12e0*/                   IMAD.X R43, RZ, RZ, R23, P5 ;
        /*12f0*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
        /*1300*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 444
        /*1310*/                   CS2R R32, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1320*/                   CS2R R22, SRZ ;
        /*1330*/                   CS2R R20, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 427
        /*1340*/                   CS2R R26, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 444
        /*1350*/               @P3 LDG.E.64 R32, desc[UR10][R6.64+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1360*/               @P6 LDG.E.64 R22, desc[UR10][R40.64] ;
        /*1370*/               @P5 LDG.E.64 R18, desc[UR10][R30.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*1380*/                   LEA R24, P5, R29, R24, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1390*/               @P4 LDG.E.64 R20, desc[UR10][R42.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*13a0*/                   LEA.HI.X R25, R29, R25, R34, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*13b0*/                   CS2R R34, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 422
        /*13c0*/                   CS2R R28, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 423
        /*13d0*/                   IMAD.WIDE R36, R39, 0x8, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*13e0*/                   CS2R R30, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*13f0*/               @P2 LDG.E.64 R34, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 428
        /*1400*/                   IMAD.WIDE R38, R39, 0x8, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 422
        /*1410*/               @P2 LDG.E.64 R28, desc[UR10][R36.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*1420*/               @P3 LDG.E.64 R30, desc[UR10][R6.64+0x108] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 446
        /*1430*/                   CS2R R24, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 427
        /*1440*/               @P2 LDG.E.64 R26, desc[UR10][R38.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 446
        /*1450*/               @P3 LDG.E.64 R24, desc[UR10][R6.64+0x110] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*1460*/                   IMAD R2, R11, 0x56, RZ ;
        /*1470*/                   SHF.R.U32.HI R2, RZ, 0x8, R2 ;
        /*1480*/                   PRMT R2, R2, 0x9910, RZ ;
        /*1490*/                   IMAD R2, R2, 0x3, RZ ;
        /*14a0*/                   IMAD.MOV R2, RZ, RZ, -R2 ;
        /*14b0*/                   PRMT R2, R2, 0x7710, RZ ;
        /*14c0*/                   IMAD.IADD R2, R11.reuse, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*14d0*/                   LEA R39, P5, R11, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*14e0*/                   LOP3.LUT P4, R36, R2, 0xff, RZ, 0xc0, !PT ;
        /*14f0*/                   ISETP.NE.U32.AND P3, PT, R36.reuse, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*1500*/                   ISETP.NE.U32.AND P2, PT, R36, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1510*/                   IMAD.U32 R2, R16, 0x10000, RZ ;
        /*1520*/                   IMAD.U32 R6, R17.reuse, 0x10000, RZ ;
        /*1530*/                   PRMT R17, R17, 0x7632, R17 ;
        /*1540*/                   IMAD.U32 R17, R17, 0x10000, RZ ;
        /*1550*/                   IMAD.U32 R13, R19.reuse, 0x10000, RZ ;
        /*1560*/                   PRMT R19, R19, 0x7632, R19 ;
        /*1570*/                   IMAD.U32 R7, R18, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1580*/                   FADD R37, R6, R13 ;
        /*1590*/                   FADD R36, R2, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*15a0*/                   IMAD.U32 R2, R19, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*15b0*/                   LEA.HI.X R19, R11, UR5, RZ, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*15c0*/                   IMAD.U32 R6, R22, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 447
        /*15d0*/                   SEL R40, R34, R32, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*15e0*/                   IMAD.U32 R13, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 447
        /*15f0*/                   SEL R33, R35, R33, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1600*/                   LEA R32, P5, R40, R39, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1610*/                   IMAD.U32 R7, R23, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1620*/                   FADD R38, R17, R2.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1630*/                   IMAD.U32 R34, R21, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*1640*/                   SEL R30, R28, R30, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1650*/                   FADD R35, R6, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1660*/                   LEA.HI.X R33, R40, R19, R33, 0x7, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1670*/                   PRMT R2, RZ, 0x7610, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1680*/                   PRMT R6, RZ, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*1690*/                   SEL R26, R26, R24, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*16a0*/                   SEL R29, R29, R31, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*16b0*/                   FADD R34, R7, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*16c0*/                   LEA R28, P5, R30, R39, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*16d0*/              @!P4 LDG.E.U16 R2, desc[UR10][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*16e0*/                   SEL R25, R27, R25, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*16f0*/                   LEA R24, P1, R26, R39, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1700*/              @!P4 LDG.E.U16 R6, desc[UR10][R32.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1710*/                   PRMT R13, RZ, 0x7610, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1720*/                   PRMT R7, RZ, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1730*/                   LEA.HI.X R29, R30, R19.reuse, R29, 0x7, P5 ;
        /*1740*/                   LEA.HI.X R25, R26, R19, R25, 0x7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1750*/                   PRMT R19, RZ, 0x7610, R19 ;
        /*1760*/              @!P3 LDG.E.U16 R13, desc[UR10][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1770*/                   PRMT R17, RZ, 0x7610, R17 ;
        /*1780*/              @!P3 LDG.E.U16 R7, desc[UR10][R28.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1790*/              @!P2 LDG.E.U16 R19, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*17a0*/              @!P2 LDG.E.U16 R17, desc[UR10][R24.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*17b0*/                   PRMT R23, R23, 0x7632, R23 ;
        /*17c0*/                   PRMT R21, R21, 0x7632, R21 ;
        /*17d0*/                   PRMT R16, R16, 0x7632, R16 ;
        /*17e0*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
        /*17f0*/                   PRMT R18, R18, 0x7632, R18 ;
        /*1800*/                   IMAD.U32 R26, R21, 0x10000, RZ ;
        /*1810*/                   PRMT R22, R22, 0x7632, R22 ;
        /*1820*/                   PRMT R20, R20, 0x7632, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1830*/                   FADD R27, R23, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1840*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
        /*1850*/                   IMAD.U32 R21, R18, 0x10000, RZ ;
        /*1860*/                   IMAD.U32 R22, R22, 0x10000, RZ ;
        /*1870*/                   IMAD.U32 R23, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1880*/                   FADD R34, R37, R34 ;
        /*1890*/                   FADD R16, R16, R21 ;
        /*18a0*/                   FADD R27, R38, R27 ;
        /*18b0*/                   FADD R23, R22, R23 ;
        /*18c0*/                   FADD R35, R36, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*18d0*/                   FMUL R34, R34, 0.25 ;
        /*18e0*/                   FMUL R27, R27, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*18f0*/                   FADD R16, R16, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1900*/                   FMUL R26, R35, 0.25 ;
        /*1910*/                   F2F.BF16.F32 R18, R34 ;
        /*1920*/                   FMUL R24, R16, 0.25 ;
        /*1930*/                   F2F.BF16.F32 R20, R27 ;
        /*1940*/                   F2F.BF16.F32 R26, R26 ;
        /*1950*/                   IMAD.U32 R18, R18, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1960*/                   LDC R27, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1970*/                   F2F.BF16.F32 R16, R24 ;
        /*1980*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1990*/                   FMUL R21, R18, R18 ;
        /*19a0*/                   FMUL R23, R20, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*19b0*/                   IMAD.U32 R26, R26, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19c0*/                   FFMA R21, R26, R26, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*19d0*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19e0*/                   FFMA R22, R16, R16, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*19f0*/                   FADD R21, R21, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a00*/                   SHFL.BFLY PT, R22, R21, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a10*/                   FADD R22, R21, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a20*/                   SHFL.BFLY PT, R23, R22, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a30*/                   FADD R23, R22, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a40*/                   SHFL.BFLY PT, R24, R23, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a50*/                   FADD R24, R23, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a60*/                   SHFL.BFLY PT, R25, R24, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a70*/                   FADD R25, R24, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a80*/                   SHFL.BFLY PT, R28, R25, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1a90*/                   S2UR UR5, SR_CgaCtaId ;
        /*1aa0*/                   IMAD.U32 R23, R4.reuse, 0x10000, RZ ;
        /*1ab0*/                   PRMT R24, R4, 0x7632, R24 ;
        /*1ac0*/                   IMAD.U32 R4, R5, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1ad0*/                   FADD R28, R25, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1ae0*/                   FFMA R28, R28, 0.0078125, R27 ;
        /*1af0*/                   MUFU.RSQ R21, R28 ;
        /*1b00*/                   PRMT R5, R5, 0x7632, R5 ;
        /*1b10*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
        /*1b20*/                   FADD R23, R23, 1 ;
        /*1b30*/                   IMAD.U32 R25, R5, 0x10000, RZ ;
        /*1b40*/                   FADD R5, R24, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1b50*/                   IMAD.SHL.U32 R22, R10, 0x10, RZ ;
        /*1b60*/                   FADD R25, R25, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1b70*/                   FMUL R26, R26, R21.reuse ;
        /*1b80*/                   FMUL R16, R16, R21.reuse ;
        /*1b90*/                   FMUL R18, R18, R21.reuse ;
        /*1ba0*/                   FMUL R20, R20, R21 ;
        /*1bb0*/                   FADD R21, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1bc0*/                   LOP3.LUT R4, R10, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1bd0*/                   FMUL R26, R26, R23 ;
        /*1be0*/                   FMUL R18, R18, R21 ;
        /*1bf0*/                   FMUL R21, R20, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c00*/                   IMAD.MOV R23, RZ, RZ, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1c10*/                   FMUL R5, R16, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c20*/                   SHF.R.U32.HI R27, RZ, 0x2, R10 ;
        /*1c30*/                   UMOV UR4, 0x400 ;
        /*1c40*/                   LOP3.LUT R22, R22, 0x70, RZ, 0xc0, !PT ;
        /*1c50*/                   IMAD.SHL.U32 R4, R10, 0x4, RZ ;
        /*1c60*/                   LOP3.LUT R23, R23, 0x82, RZ, 0xc0, !PT ;
        /*1c70*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1c80*/                   F2FP.BF16.F32.PACK_AB R18, R21, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c90*/                   LOP3.LUT R22, R22, 0x6, R27, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1ca0*/                   F2FP.BF16.F32.PACK_AB R5, R5, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1cb0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1cc0*/                   LOP3.LUT R23, R23, 0x78, R4.reuse, 0xf8, !PT ;
        /*1cd0*/                   PRMT R4, R18, 0x7610, R4 ;
        /*1ce0*/                   LOP3.LUT R16, R22, 0x82, RZ, 0x3c, !PT ;
        /*1cf0*/                   PRMT R24, R5, 0x7632, R24 ;
        /*1d00*/                   PRMT R25, R18.reuse, 0x7632, R25 ;
        /*1d10*/                   LOP3.LUT R20, R23, 0x2, RZ, 0x3c, !PT ;
        /*1d20*/                   PRMT R27, R18.reuse, 0x7610, R27 ;
        /*1d30*/                   PRMT R29, R18, 0x7632, R29 ;
        /*1d40*/                   STS.U16 [R22+UR4], R5 ;
        /*1d50*/                   STS.U16 [R22+UR4+0x8], R4 ;
        /*1d60*/                   STS.U16 [R16+UR4], R24 ;
        /*1d70*/                   STS.U16 [R16+UR4+0x8], R25 ;
        /*1d80*/                   NOP ;
        /*1d90*/                   LDS.U16 R21, [R20+UR4] ;
        /*1da0*/                   LDS.U16 R18, [R23+UR4] ;
        /*1db0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1dc0*/                   PRMT R26, R5.reuse, 0x7610, R26 ;
        /*1dd0*/                   PRMT R28, R5, 0x7632, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1de0*/                   HADD2.BF16_V2 R2, R2.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1df0*/                   HADD2.BF16_V2 R6, R6.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e00*/                   HADD2.BF16_V2 R2, R2.H0_H0, R13.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1e10*/                   HADD2.BF16_V2 R6, R6.H0_H0, R7.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1e20*/                   STS.U16 [R22+UR4], R26 ;
        /*1e30*/                   STS.U16 [R22+UR4+0x8], R27 ;
        /*1e40*/                   STS.U16 [R16+UR4], R28 ;
        /*1e50*/                   STS.U16 [R16+UR4+0x8], R29 ;
        /*1e60*/                   NOP ;
        /*1e70*/                   LDS.U16 R24, [R23+UR4+0x4] ;
        /*1e80*/                   LDS.U16 R20, [R20+UR4+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e90*/                   HADD2.BF16_V2 R2, R2.H0_H0, R19.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1ea0*/                   HADD2.BF16_V2 R17, R6.H0_H0, R17.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1eb0*/                   IMAD.WIDE.U32 R4, R15, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1ec0*/                   PRMT R17, R17, 0x5410, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1ed0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1ee0*/                   IMAD.WIDE.U32 R6, P1, R14, 0x78787878, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1ef0*/                   HMUL2.BF16_V2 R21, R17, R21.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f00*/                   IMAD.WIDE.U32 R4, R14, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*1f10*/                   HFMA2.BF16_V2 R2, R2.H0_H0, R18.reuse.H0_H0, -R21.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*1f20*/                   HFMA2.BF16_V2 R18, R17.H0_H0, R18.H0_H0, R21.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f30*/                   IMAD.X R17, RZ, RZ, RZ, P1 ;
        /*1f40*/                   IADD3 RZ, P1, PT, R5, R6, RZ ;
        /*1f50*/                   IMAD.MOV.U32 R16, RZ, RZ, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*1f60*/                   PRMT R6, R18, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f70*/                   IMAD.WIDE.U32.X R4, R15, 0x78787878, R16, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1f80*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*1f90*/                   IMAD.U32 R7, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1fa0*/                   IADD3 R17, P1, PT, R4, -0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1fb0*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*1fc0*/                   IMAD.U32 R13, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1fd0*/                   ISETP.LT.AND P2, PT, R15, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1fe0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R2, R7, R2, RZ ;
        /*1ff0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R24, R13, R24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2000*/                   IADD3.X R7, PT, PT, R5, -0x78787879, RZ, P1, !PT ;
        /*2010*/                   SEL R17, R17, R4, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2020*/                   PRMT R4, R2, 0x9910, RZ ;
        /*2030*/                   PRMT R16, R24, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2040*/                   SEL R18, R7, R5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2050*/                   LDC.64 R6, c[0x0][0x420] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2060*/                   SHF.R.S32.HI R4, RZ, 0x8, R4 ;
        /*2070*/                   SHF.R.S32.HI R16, RZ, 0x8, R16 ;
        /*2080*/                   STS.U8 [R11+UR4], R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2090*/                   SHF.R.S64 R17, R17, 0x7, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*20a0*/                   STS.U8 [R11+UR4+0x40], R24 ;
        /*20b0*/                   STS.U8 [R11+UR4+0x20], R4 ;
        /*20c0*/                   STS.U8 [R11+UR4+0x60], R16 ;
        /*20d0*/                   NOP ;
        /*20e0*/                   LDS R13, [R12+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*20f0*/                   LEA.HI R17, P1, R18, R17, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*2100*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2110*/                   LEA.HI.X.SX32 R2, R18, RZ, 0x19, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2120*/                   IMAD.MOV.U32 R4, RZ, RZ, R14 ;
        /*2130*/                   IMAD.MOV.U32 R5, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2140*/                   IMAD R18, R2, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2150*/                   IMAD.WIDE.U32 R4, R17, -0x110, R4 ;
        /*2160*/                   IMAD R2, R2, -0x110, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2170*/                   IMAD.WIDE.U32 R6, R17, UR6, R6 ;
        /*2180*/                   IMAD R15, R17, UR4, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2190*/                   IADD3 R2, PT, PT, R5, -R17, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 473
        /*21a0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*21b0*/                   IMAD.IADD R7, R7, 0x1, R15 ;
        /*21c0*/                   IMAD R5, R2, UR7, RZ ;
        /*21d0*/                   IMAD.WIDE.U32 R6, R4, UR7, R6 ;
        /*21e0*/                   IMAD R5, R4, UR4, R5 ;
        /*21f0*/                   IADD3 R4, P1, PT, R12, R6, RZ ;
        /*2200*/                   IMAD.X R5, R7, 0x1, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2210*/               @P0 STG.E desc[UR10][R4.64], R13 ;
.L_x_2:
	// Work item zero synchronizes after reading history and serially writes the retained raw-state ring suffix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 479
        /*2220*/                   ISETP.NE.U32.AND P0, PT, R3, RZ, PT ;
        /*2230*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 482
        /*2240*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2250*/                   ISETP.GE.AND P0, PT, R8, 0x1, PT ;
        /*2260*/              @!P0 EXIT ;
        /*2270*/                   IMAD.SHL.U32 R2, R10.reuse, 0x10, RZ ;
        /*2280*/                   LOP3.LUT R14, R10, 0x1, RZ, 0xc0, !PT ;
        /*2290*/                   LDCU.64 UR20, c[0x0][0x390] ;
        /*22a0*/                   SHF.R.U32.HI R13, RZ, 0x2, R10 ;
        /*22b0*/                   S2UR UR14, SR_CgaCtaId ;
        /*22c0*/                   LOP3.LUT R2, R2, 0x70, RZ, 0xc0, !PT ;
        /*22d0*/                   IMAD.MOV R16, RZ, RZ, -R14 ;
        /*22e0*/                   LDCU.64 UR6, c[0x0][0x3e8] ;
        /*22f0*/                   IMAD.SHL.U32 R10, R10, 0x4, RZ ;
        /*2300*/                   LOP3.LUT R13, R2, 0x6, R13, 0xf8, !PT ;
        /*2310*/                   LDCU UR8, c[0x0][0x434] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*2320*/                   LDC.64 R2, c[0x0][0x3a0] ;
        /*2330*/                   LOP3.LUT R17, R16, 0x82, RZ, 0xc0, !PT ;
        /*2340*/                   LDCU UR13, c[0x0][0x3a8] ;
        /*2350*/                   IMNMX R41, R8, 0x8, PT ;
        /*2360*/                   LOP3.LUT R36, R17, 0x78, R10, 0xf8, !PT ;
        /*2370*/                   LDCU.64 UR4, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*2380*/                   LDC.64 R4, c[0x0][0x3f0] ;
        /*2390*/                   LEA R12, P0, R12, UR20, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*23a0*/                   IMAD.MOV.U32 R10, RZ, RZ, RZ ;
        /*23b0*/                   LDCU UR17, c[0x0][0x398] ;
        /*23c0*/                   IMNMX R33, R0.reuse, UR16, PT ;
        /*23d0*/                   IMAD.IADD R0, R0, 0x1, -R41 ;
        /*23e0*/                   LOP3.LUT R34, R13, 0x82, RZ, 0x3c, !PT ;
        /*23f0*/                   USHF.R.S32.HI UR9, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2400*/                   LDC.64 R6, c[0x0][0x3e0] ;
        /*2410*/                   USHF.L.U32 UR8, UR8, 0x3, URZ ;
        /*2420*/                   IMAD.X R32, RZ, RZ, UR21, P0 ;
        /*2430*/                   UMOV UR6, 0x400 ;
        /*2440*/                   LOP3.LUT R38, R36, 0x2, RZ, 0x3c, !PT ;
        /*2450*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR7 ;
        /*2460*/                   ULEA UR14, UR14, UR6, 0x18 ;
        /*2470*/                   LDC.64 R14, c[0x0][0x3e8] ;
        /*2480*/                   UIMAD.WIDE UR4, UR13, 0x8, UR4 ;
        /*2490*/                   USHF.R.S32.HI UR15, URZ, 0x1f, UR8 ;
        /*24a0*/                   USHF.R.S32.HI UR18, URZ, 0x1f, UR17 ;
        /*24b0*/                   UIMAD.WIDE UR6, UR13, 0x8, UR4 ;
.L_x_3:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 488
        /*24c0*/                   ISETP.GE.AND P0, PT, R0.reuse, R9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*24d0*/                   IMAD.MOV.U32 R16, RZ, RZ, -0x1 ;
        /*24e0*/                   LEA R18, P1, R0.reuse, R4, 0x3 ;
        /*24f0*/                   IMAD.MOV.U32 R17, RZ, RZ, -0x1 ;
        /*2500*/                   ISETP.GT.AND P0, PT, R33, R0, P0 ;
        /*2510*/                   LEA.HI.X.SX32 R19, R0, R5, 0x3, P1 ;
        /*2520*/               @P0 LDG.E.64 R16, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2530*/                   ISETP.GT.U32.AND P3, PT, R0, RZ, PT ;
        /*2540*/                   CS2R R22, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 486
        /*2550*/                   SHF.R.S32.HI R8, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2560*/                   ISETP.GT.AND.EX P3, PT, R8, RZ, PT, P3 ;
        /*2570*/                   SEL R24, R8, RZ, P3 ;
        /*2580*/                   SEL R25, R0, RZ, P3 ;
        /*2590*/                   IMAD R8, R24, UR17, RZ ;
        /*25a0*/                   IMAD.WIDE.U32 R18, R25, UR17, RZ ;
        /*25b0*/                   IMAD R21, R25, UR18, R8 ;
        /*25c0*/                   IMAD.IADD R19, R19, 0x1, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 492
        /*25d0*/                   ISETP.GE.U32.AND P1, PT, R16.reuse, UR8, PT ;
        /*25e0*/                   ISETP.GT.U32.AND P2, PT, R16, -0x1, PT ;
        /*25f0*/                   ISETP.GE.AND.EX P1, PT, R17, UR15, PT, P1 ;
        /*2600*/                   ISETP.GT.AND.EX P1, PT, R17, -0x1, !P1, P2 ;
        /*2610*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2620*/                   LEA R20, P1, R18, R12, 0x1 ;
        /*2630*/                   LEA.HI.X R21, R18, R32, R19, 0x1, P1 ;
        /*2640*/               @P0 LDG.E.64 R22, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2650*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 494
        /*2660*/                   ISETP.GT.U32.AND P1, PT, R16, RZ, PT ;
        /*2670*/                   ISETP.GT.AND.EX P1, PT, R17, RZ, PT, P1 ;
        /*2680*/                   SEL R19, R17, RZ, P1 ;
        /*2690*/                   SEL R8, R16, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*26a0*/                   SHF.R.U32.HI R17, RZ, 0x3, R19.reuse ;
        /*26b0*/                   SHF.R.U64 R19, R8.reuse, 0x3, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*26c0*/                   LOP3.LUT R8, R8, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*26d0*/                   IMAD R18, R17, R14.reuse, RZ ;
        /*26e0*/                   IMAD.WIDE.U32 R16, R19, R14, RZ ;
        /*26f0*/                   IMAD R19, R19, UR9, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2700*/                   LEA R29, P1, R16, R6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2710*/                   IMAD.IADD R17, R17, 0x1, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2720*/                   IMAD.WIDE.U32 R18, R8, R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2730*/                   LEA.HI.X R17, R16, R7, R17, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2740*/                   IMAD R8, R8, UR12, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2750*/                   LEA R28, P1, R18, R29, 0x1 ;
        /*2760*/                   LEA.HI.X R29, R18, R17, R8, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*2770*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2780*/                   LEA R30, P1, R11, R28, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 513
        /*2790*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*27a0*/                   SHF.L.U64.HI R8, R25.reuse, 0x3, R24 ;
        /*27b0*/                   IMAD.SHL.U32 R25, R25, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*27c0*/                   IMAD.X R31, RZ, RZ, R29, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 514
        /*27d0*/                   IADD3 R24, P2, PT, R25, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*27e0*/                   PRMT R26, R22, 0x7632, R26 ;
        /*27f0*/                   STS.U16 [R13+UR14], R22 ;
        /*2800*/                   PRMT R27, R23, 0x7632, R27 ;
        /*2810*/                   STS.U16 [R13+UR14+0x8], R23 ;
        /*2820*/                   STS.U16 [R34+UR14], R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*2830*/                   IADD3 R22, P1, PT, R25, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2840*/                   STS.U16 [R34+UR14+0x8], R27 ;
        /*2850*/                   NOP ;
        /*2860*/                   LDS.U16 R21, [R36+UR14] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 521
        /*2870*/                   IADD3 R26, P3, PT, R25, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*2880*/                   IMAD.X R23, R8.reuse, 0x1, R3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 514
        /*2890*/                   IADD3.X R25, PT, PT, R8.reuse, UR5, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*28a0*/                   LDS.U16 R35, [R36+UR14+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 521
        /*28b0*/                   IADD3.X R27, PT, PT, R8, UR7, RZ, P3, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*28c0*/                   LDS.U16 R37, [R38+UR14] ;
        /*28d0*/                   LDS.U16 R39, [R38+UR14+0x4] ;
        /*28e0*/               @P0 STG.E.U16 desc[UR10][R30.64], R21 ;
        /*28f0*/               @P0 STG.E.U16 desc[UR10][R30.64+0x80], R35 ;
        /*2900*/               @P0 STG.E.U16 desc[UR10][R30.64+0x40], R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 520
        /*2910*/                   CS2R R20, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2920*/               @P0 STG.E.U16 desc[UR10][R30.64+0xc0], R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*2930*/               @P0 LDG.E.64 R16, desc[UR10][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 513
        /*2940*/               @P0 LDG.E.64 R18, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 520
        /*2950*/               @P0 LDG.E.64 R20, desc[UR10][R26.64] ;
        /*2960*/                   ISETP.EQ.U32.AND P0, PT, R11, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2970*/                   IADD3 R0, PT, PT, R0, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 531
        /*2980*/               @P0 STG.E.64 desc[UR10][R28.64+0x100], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 532
        /*2990*/               @P0 STG.E.64 desc[UR10][R28.64+0x108], R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 533
        /*29a0*/               @P0 STG.E.64 desc[UR10][R28.64+0x110], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*29b0*/                   IADD3 R41, P0, PT, R41, -0x1, RZ ;
        /*29c0*/                   IADD3.X R10, PT, PT, R10, -0x1, RZ, P0, !PT ;
        /*29d0*/                   ISETP.NE.U32.AND P0, PT, R41, RZ, PT ;
        /*29e0*/                   ISETP.NE.U32.AND.EX P0, PT, R10, RZ, PT, P0 ;
        /*29f0*/               @P0 BRA `(.L_x_3) ;
        /*2a00*/                   EXIT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2a10*/                   S2R R23, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 267
        /*2a20*/                   UIADD3 UR4, UPT, UPT, UR6, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 280
        /*2a30*/                   LDC R9, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2a40*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
        /*2a50*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 269
        /*2a60*/                   ULEA.HI UR5, UR4, UR4, URZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 279
        /*2a70*/                   CS2R R2, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 284
        /*2a80*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2a90*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2aa0*/                   PRMT R46, RZ, 0x7610, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2ab0*/                   LDC R50, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*2ac0*/                   ULOP3.LUT UR5, UR5, 0xfffffffe, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2ad0*/                   SHF.R.U32.HI R20, RZ, 0x4, R23 ;
        /*2ae0*/                   SGXT.U32 R20, R20, 0x1 ;
        /*2af0*/                   LOP3.LUT R20, R20, UR5, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 273
        /*2b00*/                   ISETP.GE.AND P1, PT, R20.reuse, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2b10*/                   LEA R4, P0, R20.reuse, UR6, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*2b20*/                   LDCU UR6, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2b30*/                   LEA.HI.X.SX32 R5, R20, UR7, 0x3, P0 ;
        /*2b40*/              @!P1 LDG.E.64 R14, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 280
        /*2b50*/                   IMAD.WIDE R6, R9, 0x8, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 279
        /*2b60*/              @!P1 LDG.E.64 R2, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 285
        /*2b70*/                   IMAD.WIDE R8, R9, 0x8, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 284
        /*2b80*/              @!P1 LDG.E.64 R18, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*2b90*/                   UIADD3 UR4, UPT, UPT, UR4, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2ba0*/                   SHF.R.U32.HI R0, RZ, 0x3, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*2bb0*/                   IMAD.WIDE R4, R20, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*2bc0*/                   USHF.L.U32 UR4, UR4, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2bd0*/                   SGXT.U32 R0, R0, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2be0*/                   LEA R11, P0, R4, UR8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*2bf0*/                   IMAD.SHL.U32 R21, R23, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*2c00*/                   LOP3.LUT R0, R0, UR4, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2c10*/                   LEA.HI.X R5, R4, UR9, R5, 0x1, P0 ;
        /*2c20*/                   LEA R16, P0, R0.reuse, R11, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2c30*/                   IMAD.SHL.U32 R4, R0, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*2c40*/                   LOP3.LUT R21, R21, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2c50*/                   CS2R R8, SRZ ;
        /*2c60*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 26
        /*2c70*/                   LOP3.LUT R12, R23, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*2c80*/                   LDCU.64 UR4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2c90*/                   LEA.HI.X.SX32 R4, R4, R5, 0x1, P0 ;
        /*2ca0*/                   LEA R16, P0, R21, R16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2cb0*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2cc0*/                   LEA.HI.X R17, R21, R4, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2cd0*/                   CS2R R4, SRZ ;
        /*2ce0*/              @!P1 LDG.E.128 R8, desc[UR10][R16.64] ;
        /*2cf0*/              @!P1 LDG.E.128 R4, desc[UR10][R16.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 26
        /*2d00*/                   IMAD.SHL.U32 R13, R12, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2d10*/                   IADD3 R22, PT, PT, R13.reuse, 0x1, RZ ;
        /*2d20*/                   IMAD R25, R13, 0x5556, RZ ;
        /*2d30*/                   IMAD R24, R22, 0x5556, RZ ;
        /*2d40*/                   SHF.R.U32.HI R25, RZ, 0x10, R25 ;
        /*2d50*/                   SHF.R.U32.HI R24, RZ, 0x10, R24 ;
        /*2d60*/                   PRMT R24, R24, 0x9910, RZ ;
        /*2d70*/                   PRMT R17, R25, 0x9910, RZ ;
        /*2d80*/                   IMAD R16, R24, 0x3, RZ ;
        /*2d90*/                   IMAD R17, R17, 0x3, RZ ;
        /*2da0*/                   IMAD.MOV R16, RZ, RZ, -R16 ;
        /*2db0*/                   IMAD.MOV R24, RZ, RZ, -R17 ;
        /*2dc0*/                   PRMT R17, R16, 0x7710, RZ ;
        /*2dd0*/                   PRMT R16, R24, 0x7710, RZ ;
        /*2de0*/                   IMAD.IADD R22, R22, 0x1, R17 ;
        /*2df0*/                   IMAD.IADD R16, R13, 0x1, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2e00*/                   IMAD.SHL.U32 R17, R22, 0x100, RZ ;
        /*2e10*/                   LOP3.LUT R17, R16, 0xffff, R17, 0xc8, !PT ;
        /*2e20*/                   SHF.R.U32.HI R17, RZ, 0x8, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2e30*/                   LOP3.LUT R22, R17, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*2e40*/                   LEA R37, P2, R12, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2e50*/                   ISETP.NE.U32.AND P0, PT, R22, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*2e60*/                   LEA.HI.X R27, R13, UR5, RZ, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*2e70*/                   LDCU.64 UR4, c[0x0][0x3b8] ;
        /*2e80*/                   ISETP.NE.U32.AND P0, PT, R12, 0xf, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2e90*/                   LOP3.LUT R17, R16, 0xffff, RZ, 0xc0, !PT ;
        /*2ea0*/                   ISETP.EQ.U32.OR P3, PT, R22.reuse, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 32
        /*2eb0*/                   ISETP.NE.U32.AND P4, PT, R17, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2ec0*/                   PRMT R13, RZ, 0x7610, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2ed0*/                   ISETP.NE.U32.AND P2, PT, R22, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2ee0*/                   PRMT R16, RZ, 0x7610, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2ef0*/                   LOP3.LUT R22, R23, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 275
        /*2f00*/                   IMAD.SHL.U32 R26, R22, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2f10*/                   PRMT R28, RZ, 0x7610, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2f20*/                   LEA R24, P5, R14, R37, 0x7 ;
        /*2f30*/                   LEA.HI.X R25, R14, R27, R15.reuse, 0x7, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2f40*/                   PRMT R15, RZ, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2f50*/                   PRMT R14, RZ, 0x7610, R14 ;
        /*2f60*/              @!P3 LDG.E.U16 R13, desc[UR10][R24.64+0x42] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2f70*/                   LEA R34, P6, R2, R37, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2f80*/              @!P3 LDG.E.U16 R15, desc[UR10][R24.64+0x2] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*2f90*/                   ISETP.NE.U32.AND P3, PT, R17, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2fa0*/                   LEA R36, P5, R18, R37, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*2fb0*/              @!P4 LDG.E.U16 R16, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*2fc0*/                   LEA.HI.X R35, R2, R27, R3, 0x7, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*2fd0*/              @!P4 LDG.E.U16 R14, desc[UR10][R24.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*2fe0*/                   LEA R30, P4, R22, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*2ff0*/                   ISETP.NE.U32.AND P6, PT, R17, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3000*/              @!P2 LDG.E.U16 R46, desc[UR10][R34.64+0x2] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*3010*/                   LEA.HI.X R37, R18, R27, R19.reuse, 0x7, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*3020*/                   LEA.HI.X R31, R26, UR5, RZ, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*3030*/              @!P2 LDG.E.U16 R28, desc[UR10][R34.64+0x42] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3040*/                   PRMT R19, RZ, 0x7610, R19 ;
        /*3050*/                   PRMT R17, RZ, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3060*/                   LDG.E.64 R2, desc[UR10][R30.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3070*/                   PRMT R18, RZ, 0x7610, R18 ;
        /*3080*/              @!P3 LDG.E.U16 R19, desc[UR10][R34.64] ;
        /*3090*/              @!P6 LDG.E.U16 R17, desc[UR10][R36.64] ;
        /*30a0*/               @P0 LDG.E.U16 R18, desc[UR10][R36.64+0x2] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*30b0*/                   PRMT R27, RZ, 0x7610, R27 ;
        /*30c0*/              @!P3 LDG.E.U16 R27, desc[UR10][R34.64+0x40] ;
        /*30d0*/                   PRMT R25, RZ, 0x7610, R25 ;
        /*30e0*/                   PRMT R26, RZ, 0x7610, R26 ;
        /*30f0*/              @!P6 LDG.E.U16 R25, desc[UR10][R36.64+0x40] ;
        /*3100*/               @P0 LDG.E.U16 R26, desc[UR10][R36.64+0x42] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3110*/                   PRMT R40, R11.reuse, 0x7632, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3120*/                   IMAD.U32 R32, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3130*/                   PRMT R38, R9.reuse, 0x7632, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3140*/                   IMAD.U32 R30, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3150*/                   PRMT R43, R5, 0x7632, R43 ;
        /*3160*/                   PRMT R45, R7, 0x7632, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3170*/                   IMAD.U32 R35, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*3180*/                   PRMT R24, R8, 0x7632, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3190*/                   IMAD.U32 R31, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*31a0*/                   PRMT R44, R6, 0x7632, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*31b0*/                   IMAD.U32 R33, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*31c0*/                   PRMT R39, R10, 0x7632, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*31d0*/                   FMUL R6, R32, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*31e0*/                   PRMT R42, R4, 0x7632, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*31f0*/                   IMAD.U32 R29, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3200*/                   FMUL R4, R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3210*/                   IMAD.U32 R40, R40, 0x10000, RZ ;
        /*3220*/                   IMAD.U32 R34, R5, 0x10000, RZ ;
        /*3230*/                   IMAD.U32 R36, R7, 0x10000, RZ ;
        /*3240*/                   IMAD.U32 R38, R38, 0x10000, RZ ;
        /*3250*/                   IMAD.U32 R43, R43, 0x10000, RZ ;
        /*3260*/                   IMAD.U32 R45, R45, 0x10000, RZ ;
        /*3270*/                   IMAD.U32 R37, R24, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3280*/                   FFMA R24, R31, R31, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*3290*/                   IMAD.U32 R39, R39, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*32a0*/                   FFMA R9, R29, R29, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*32b0*/                   FMUL R6, R40, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*32c0*/                   IMAD.U32 R42, R42, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*32d0*/                   FMUL R8, R34, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*32e0*/                   IMAD.U32 R44, R44, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*32f0*/                   FMUL R10, R36, R36 ;
        /*3300*/                   FMUL R4, R38, R38 ;
        /*3310*/                   FMUL R5, R43, R43 ;
        /*3320*/                   FMUL R7, R45, R45 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3330*/                   FFMA R11, R39, R39, R6 ;
        /*3340*/                   FFMA R8, R33, R33, R8 ;
        /*3350*/                   FFMA R41, R35, R35, R10 ;
        /*3360*/                   FFMA R4, R37, R37, R4 ;
        /*3370*/                   FFMA R5, R42, R42, R5 ;
        /*3380*/                   FFMA R6, R44, R44, R7 ;
        /*3390*/                   FADD R9, R9, R24 ;
        /*33a0*/                   FADD R4, R4, R11 ;
        /*33b0*/                   FADD R8, R8, R41 ;
        /*33c0*/                   FADD R5, R5, R6 ;
        /*33d0*/                   FADD R8, R9, R8 ;
        /*33e0*/                   FADD R5, R4, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*33f0*/                   FADD R5, R8, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3400*/                   SHFL.BFLY PT, R4, R5, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3410*/                   FADD R6, R5, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3420*/                   SHFL.BFLY PT, R7, R6, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3430*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3440*/                   IMAD.SHL.U32 R9, R23, 0x10, RZ ;
        /*3450*/                   SHF.R.U32.HI R24, RZ, 0x1, R23 ;
        /*3460*/                   SGXT.U32 R24, R24, 0x4 ;
        /*3470*/                   LOP3.LUT R5, R9, 0x10, RZ, 0xe2, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3480*/                   FADD R7, R6, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3490*/                   SHFL.BFLY PT, R8, R7, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*34a0*/                   LOP3.LUT R24, R24, R5, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*34b0*/                   LOP3.LUT R4, R23.reuse, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*34c0*/                   UMOV UR4, 0x400 ;
        /*34d0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*34e0*/                   ISETP.NE.U32.AND P0, PT, R4.reuse, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*34f0*/                   IMAD.SHL.U32 R6, R4, 0x2, RZ ;
        /*3500*/                   LOP3.LUT R10, R23, 0x18, RZ, 0xc0, !PT ;
        /*3510*/                   IMAD.SHL.U32 R47, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3520*/                   IADD3 R53, PT, PT, R21, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3530*/                   IMAD.SHL.U32 R41, R10.reuse, 0x4, RZ ;
        /*3540*/                   LOP3.LUT R47, R47, R6, RZ, 0x3c, !PT ;
        /*3550*/                   IMAD R10, R10, 0x20, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3560*/                   FADD R7, R7, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3570*/                   FFMA R51, R7, 0.0078125, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3580*/                   LOP3.LUT R41, R10, R41, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3590*/                   MUFU.RSQ R51, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*35a0*/                   IADD3 R41, PT, PT, R41, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*35b0*/                   FMUL R33, R33, R51.reuse ;
        /*35c0*/                   FMUL R36, R36, R51.reuse ;
        /*35d0*/                   FMUL R29, R29, R51.reuse ;
        /*35e0*/                   FMUL R37, R37, R51.reuse ;
        /*35f0*/                   FMUL R32, R32, R51.reuse ;
        /*3600*/                   FMUL R40, R40, R51.reuse ;
        /*3610*/                   FMUL R43, R43, R51.reuse ;
        /*3620*/                   FMUL R44, R44, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3630*/                   PRMT R5, R15, 0x5410, R16 ;
        /*3640*/                   HFMA2.BF16_V2 R5, R5, 1, 1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3650*/                   IMAD.U32 R4, R2.reuse, 0x10000, RZ ;
        /*3660*/                   PRMT R2, R2, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3670*/                   PRMT R46, R46, 0x5410, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3680*/                   FADD R8, R4, 1 ;
        /*3690*/                   IMAD.U32 R4, R2, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*36a0*/                   HADD2.BF16_V2 R5, R5, R46 ;
        /*36b0*/                   PRMT R18, R18, 0x5410, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*36c0*/                   FADD R16, R4, 1 ;
        /*36d0*/                   PRMT R2, R3.reuse, 0x7632, R2 ;
        /*36e0*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*36f0*/                   STSM.16.M88 [R53], R8 ;
        /*3700*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3710*/                   HFMA2.BF16_V2 R49, R5, 1, 1, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3720*/                   FADD R3, R3, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3730*/                   LDS.128 R4, [R21+UR4] ;
        /*3740*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3750*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3760*/                   STSM.16.M88 [R53], R16 ;
        /*3770*/                   NOP ;
        /*3780*/                   LDS.128 R8, [R21+UR4] ;
        /*3790*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*37a0*/                   FADD R46, R2, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*37b0*/                   STSM.16.M88 [R53], R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*37c0*/                   PRMT R48, R13, 0x5410, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*37d0*/                   NOP ;
        /*37e0*/                   LDS.128 R12, [R21+UR4] ;
        /*37f0*/                   NOP ;
        /*3800*/                   STSM.16.M88 [R53], R46 ;
        /*3810*/                   NOP ;
        /*3820*/                   LDS.128 R16, [R21+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3830*/                   HADD2.BF16_V2 R48, R48, RZ.H0_H0 ;
        /*3840*/                   PRMT R27, R28, 0x5410, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3850*/                   IMAD.SHL.U32 R2, R23, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*3860*/                   HFMA2.BF16_V2 R48, R48, 1, 1, R27 ;
        /*3870*/                   PRMT R25, R26, 0x5410, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3880*/                   FMUL R28, R39, R51.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3890*/                   LOP3.LUT R2, R47, 0x300, R2, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*38a0*/                   FMUL R47, R38, R51.reuse ;
        /*38b0*/                   FMUL R26, R31, R51.reuse ;
        /*38c0*/                   FMUL R39, R34, R51.reuse ;
        /*38d0*/                   FMUL R31, R42, R51.reuse ;
        /*38e0*/                   FMUL R34, R45, R51.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*38f0*/                   HADD2.BF16_V2 R48, R48, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3900*/                   FMUL R25, R30, R51.reuse ;
        /*3910*/                   FMUL R30, R35, R51 ;
        /*3920*/                   FMUL R33, R33, R6 ;
        /*3930*/                   FMUL R29, R29, R4 ;
        /*3940*/                   FMUL R26, R26, R5 ;
        /*3950*/                   FMUL R8, R37, R8 ;
        /*3960*/                   FMUL R9, R28, R9 ;
        /*3970*/                   FMUL R36, R36, R15 ;
        /*3980*/                   FMUL R25, R25, R12 ;
        /*3990*/                   FMUL R32, R32, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*39a0*/                   PRMT R50, R49, 0x7632, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*39b0*/                   FMUL R7, R30, R7 ;
        /*39c0*/                   FMUL R10, R31, R10 ;
        /*39d0*/                   FMUL R44, R44, R11 ;
        /*39e0*/                   FMUL R39, R39, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*39f0*/                   PRMT R5, R48, 0x7632, R5 ;
        /*3a00*/                   PRMT R4, R48, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3a10*/                   FMUL R6, R47, R16 ;
        /*3a20*/                   FMUL R15, R40, R17 ;
        /*3a30*/                   FMUL R28, R43, R18 ;
        /*3a40*/                   FMUL R19, R34, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3a50*/                   SEL R3, R49, R50, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3a60*/                   F2FP.BF16.F32.PACK_AB R12, R8, R29 ;
        /*3a70*/                   F2FP.BF16.F32.PACK_AB R14, R9, R26 ;
        /*3a80*/                   F2FP.BF16.F32.PACK_AB R13, R6, R25 ;
        /*3a90*/                   F2FP.BF16.F32.PACK_AB R15, R15, R32 ;
        /*3aa0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3ab0*/                   F2FP.BF16.F32.PACK_AB R16, R10, R33 ;
        /*3ac0*/                   F2FP.BF16.F32.PACK_AB R18, R44, R7 ;
        /*3ad0*/                   F2FP.BF16.F32.PACK_AB R17, R28, R39 ;
        /*3ae0*/                   F2FP.BF16.F32.PACK_AB R19, R19, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3af0*/                   SEL R8, R5, R4, !P0 ;
        /*3b00*/                   SEL R9, R4, R5, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3b10*/                   LOP3.LUT R4, R2, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3b20*/                   LOP3.LUT R26, R3, 0xffff, RZ, 0xc0, !PT ;
        /*3b30*/                   SEL R27, R50, R49, !P0 ;
        /*3b40*/                   PRMT R3, R9, 0x5410, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3b50*/                   STSM.16.MT88.4 [R41], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3b60*/                   LOP3.LUT R27, R27, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3b70*/                   STSM.16.MT88.4 [R41+0x80], R16 ;
        /*3b80*/                   NOP ;
        /*3b90*/                   LDS.128 R4, [R4+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3ba0*/                   LOP3.LUT R29, R8, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3bb0*/                   LOP3.LUT R25, R24, 0x10, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3bc0*/                   LDS.128 R8, [R2+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3bd0*/                   LOP3.LUT R12, R3, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3be0*/                   SHFL.IDX PT, R27, R27, R24, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3bf0*/                   SHFL.IDX PT, R29, R29, R24, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3c00*/                   SHFL.IDX PT, R26, R26, R25, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3c10*/                   SHFL.IDX PT, R12, R12, R25, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3c20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3c30*/                   LOP3.LUT P0, RZ, R23, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3c40*/                   SHF.R.S32.HI R3, RZ, 0x4, R23.reuse ;
        /*3c50*/                   SHF.R.S32.HI R23, RZ, 0x3, R23 ;
        /*3c60*/                   SGXT R3, R3, 0x1 ;
        /*3c70*/                   SGXT R2, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3c80*/                   LOP3.LUT R17, R3, 0x81, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3c90*/                   SEL R13, R27, R26, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3ca0*/                   SEL R14, R29, R12, !P0 ;
        /*3cb0*/                   SEL R16, R12, R29, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3cc0*/                   PRMT R12, R14, 0x5410, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3cd0*/                   SEL R15, R26, R27, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3ce0*/                   LOP3.LUT R2, R17, 0x102, R2, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3cf0*/                   HMUL2.BF16_V2 R3, R12.reuse, R4.H0_H0 ;
        /*3d00*/                   PRMT R17, R16, 0x5410, R15 ;
        /*3d10*/                   HMUL2.BF16_V2 R12, R12, R5.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3d20*/                   PRMT R4, R4, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3d30*/                   HFMA2.BF16_V2 R18, R13.H0_H0, R8.H0_H0, -R3.H0_H0 ;
        /*3d40*/                   HFMA2.BF16_V2 R19, R13.H0_H0, R9.reuse.H0_H0, -R12.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3d50*/                   HFMA2.BF16_V2 R23, R14.reuse.H0_H0, R8.H0_H0, R3.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3d60*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3d70*/                   HMUL2.BF16_V2 R13, R17, R6.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3d80*/                   HFMA2.BF16_V2 R24, R14.H0_H0, R9.H0_H0, R12.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3d90*/                   PRMT R9, R9, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3da0*/                   HFMA2.BF16_V2 R14, R15.H0_H0, R10.reuse.H0_H0, -R13.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3db0*/                   PRMT R5, R5, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3dc0*/                   HFMA2.BF16_V2 R25, R16.H0_H0, R10.H0_H0, R13.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3dd0*/                   PRMT R10, R10, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3de0*/                   HMUL2.BF16_V2 R17, R17, R7.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3df0*/                   PRMT R6, R6, 0x7632, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3e00*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3e10*/                   IMAD.U32 R3, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3e20*/                   HFMA2.BF16_V2 R15, R15.H0_H0, R11.reuse.H0_H0, -R17.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3e30*/                   PRMT R12, R11, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3e40*/                   HFMA2.BF16_V2 R16, R16.H0_H0, R11.H0_H0, R17.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3e50*/                   PRMT R13, R7, 0x7632, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3e60*/                   IMAD.U32 R9, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3e70*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R7, R3, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3e80*/                   IMAD.U32 R11, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3e90*/                   PRMT R3, R18, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3ea0*/                   IMAD.U32 R4, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3eb0*/                   PRMT R5, R23, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3ec0*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3ed0*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3ee0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R10, R4, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3ef0*/                   IMAD.U32 R8, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3f00*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R11, R6, R11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3f10*/                   PRMT R4, R19, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3f20*/                   PRMT R6, R24, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3f30*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3f40*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R5, R8, R3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3f50*/                   IMAD.U32 R9, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3f60*/                   PRMT R3, R14, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3f70*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3f80*/                   PRMT R4, R25, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3f90*/                   IMAD.U32 R13, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3fa0*/                   IMAD.U32 R8, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3fb0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R6, R6, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3fc0*/                   IMAD.U32 R9, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3fd0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R12, R13, R12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3fe0*/                   PRMT R13, R7, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3ff0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R8, R9, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*4000*/                   PRMT R3, R15, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4010*/                   IMAD.MOV.U32 R9, RZ, RZ, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*4020*/                   PRMT R4, R16, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4030*/                   PRMT R13, R5, 0x9910, RZ ;
        /*4040*/                   STS.U8 [R22+UR4+0x40], R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*4050*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4060*/                   SHF.R.S32.HI R9, RZ, 0x8, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*4070*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4080*/                   PRMT R14, R6, 0x9910, RZ ;
        /*4090*/                   IMAD.MOV.U32 R7, RZ, RZ, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*40a0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R3, R4, R3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*40b0*/                   IMAD.MOV.U32 R4, RZ, RZ, R14 ;
        /*40c0*/                   STS.U8 [R22+UR4+0x60], R9 ;
        /*40d0*/                   LOP3.LUT R13, R22, 0x102, RZ, 0x3c, !PT ;
        /*40e0*/                   SHF.R.S32.HI R7, RZ, 0x8, R7 ;
        /*40f0*/                   STS.U8 [R22+UR4], R5 ;
        /*4100*/                   SHF.R.S32.HI R4, RZ, 0x8, R4 ;
        /*4110*/                   PRMT R9, R11, 0x9910, RZ ;
        /*4120*/                   STS.U8 [R22+UR4+0x20], R7 ;
        /*4130*/                   PRMT R14, R10, 0x9910, RZ ;
        /*4140*/                   STS.U8 [R13+UR4], R6 ;
        /*4150*/                   IMAD.MOV.U32 R7, RZ, RZ, R9 ;
        /*4160*/                   STS.U8 [R13+UR4+0x20], R4 ;
        /*4170*/                   PRMT R6, R3, 0x9910, RZ ;
        /*4180*/                   PRMT R16, R8, 0x9910, RZ ;
        /*4190*/                   SHF.R.S32.HI R14, RZ, 0x8, R14 ;
        /*41a0*/                   SHF.R.S32.HI R4, RZ, 0x8, R7 ;
        /*41b0*/                   IMAD.MOV.U32 R7, RZ, RZ, R6 ;
        /*41c0*/                   PRMT R9, R12, 0x9910, RZ ;
        /*41d0*/                   LOP3.LUT R5, R22, 0x81, RZ, 0x3c, !PT ;
        /*41e0*/                   LOP3.LUT R6, R2, R21, RZ, 0xfc, !PT ;
        /*41f0*/                   SHF.R.S32.HI R16, RZ, 0x8, R16 ;
        /*4200*/                   STS.U8 [R13+UR4+0x40], R10 ;
        /*4210*/                   LOP3.LUT R22, R22, 0x183, RZ, 0x3c, !PT ;
        /*4220*/                   SHF.R.S32.HI R7, RZ, 0x8, R7 ;
        /*4230*/                   STS.U8 [R13+UR4+0x60], R14 ;
        /*4240*/                   SHF.R.S32.HI R9, RZ, 0x8, R9 ;
        /*4250*/                   LOP3.LUT R2, R6.reuse, 0x3, RZ, 0x3c, !PT ;
        /*4260*/                   STS.U8 [R5+UR4], R8 ;
        /*4270*/                   LOP3.LUT R10, R6, 0x2, RZ, 0x3c, !PT ;
        /*4280*/                   STS.U8 [R5+UR4+0x20], R16 ;
        /*4290*/                   STS.U8 [R5+UR4+0x40], R11 ;
        /*42a0*/                   LOP3.LUT R8, R6, 0x1, RZ, 0x3c, !PT ;
        /*42b0*/                   STS.U8 [R5+UR4+0x60], R4 ;
        /*42c0*/                   STS.U8 [R22+UR4], R3 ;
        /*42d0*/                   STS.U8 [R22+UR4+0x20], R7 ;
        /*42e0*/                   STS.U8 [R22+UR4+0x40], R12 ;
        /*42f0*/                   STS.U8 [R22+UR4+0x60], R9 ;
        /*4300*/                   NOP ;
        /*4310*/                   LDS.U8 R4, [R2+UR4] ;
        /*4320*/                   LDS.U8 R7, [R10+UR4] ;
        /*4330*/                   LDS.U8 R11, [R2+UR4+0x4] ;
        /*4340*/                   LDS.U8 R15, [R2+UR4+0x8] ;
        /*4350*/                   LDS.U8 R19, [R2+UR4+0xc] ;
        /*4360*/                   LDS.U8 R14, [R10+UR4+0x4] ;
        /*4370*/                   LDS.U8 R18, [R10+UR4+0x8] ;
        /*4380*/                   LDS.U8 R24, [R10+UR4+0xc] ;
        /*4390*/                   LDS.U8 R9, [R8+UR4] ;
        /*43a0*/                   LDS.U8 R12, [R6+UR4] ;
        /*43b0*/                   LDS.U8 R13, [R8+UR4+0x4] ;
        /*43c0*/                   LDS.U8 R16, [R6+UR4+0x4] ;
        /*43d0*/                   LDS.U8 R17, [R8+UR4+0x8] ;
        /*43e0*/                   LDS.U8 R22, [R6+UR4+0x8] ;
        /*43f0*/                   LDS.U8 R23, [R8+UR4+0xc] ;
        /*4400*/                   LDS.U8 R26, [R6+UR4+0xc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4410*/                   LDCU.128 UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4420*/                   PRMT R4, R7, 0x3340, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4430*/                   IMAD.WIDE R2, R20, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*4440*/                   IMAD R5, R0, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4450*/                   IADD3 R2, P0, P2, R5, UR4, R2 ;
        /*4460*/                   SHF.R.S32.HI R5, RZ, 0x1f, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4470*/                   PRMT R9, R12, 0x3340, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4480*/                   IADD3.X R3, PT, PT, R5, UR5, R3, P0, P2 ;
        /*4490*/                   IADD3 R2, P0, PT, R21, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*44a0*/                   PRMT R5, R14, 0x3340, R11 ;
        /*44b0*/                   PRMT R16, R16, 0x3340, R13 ;
        /*44c0*/                   PRMT R6, R18, 0x3340, R15 ;
        /*44d0*/                   PRMT R17, R22, 0x3340, R17 ;
        /*44e0*/                   PRMT R7, R24, 0x3340, R19 ;
        /*44f0*/                   PRMT R26, R26, 0x3340, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*4500*/                   IMAD.X R3, RZ, RZ, R3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*4510*/                   PRMT R4, R9, 0x5410, R4 ;
        /*4520*/                   PRMT R5, R16, 0x5410, R5 ;
        /*4530*/                   PRMT R6, R17, 0x5410, R6 ;
        /*4540*/                   PRMT R7, R26, 0x5410, R7 ;
        /*4550*/               @P1 EXIT ;
        /*4560*/                   STG.E.128 desc[UR10][R2.64], R4 ;
	// Compressor work CTA looks up its request and group; inactive metadata entries return.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 324
        /*4570*/                   EXIT ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 192
        /*4580*/                   UIADD3 UR6, UPT, UPT, -UR4, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 212
        /*4590*/                   LDC R7, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*45a0*/                   LDCU.64 UR14, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*45b0*/                   UIMAD.WIDE UR4, UR6, 0x38e38e39, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*45c0*/                   S2R R0, SR_TID.X ;
	// Reduce the squared input and compute reciprocal RMS. Preserve BF16 rounding on the rotated inputs.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*45d0*/                   LDC R30, c[0x0][0x460] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*45e0*/                   USHF.R.U32.HI UR4, URZ, 0x1f, UR5 ;
        /*45f0*/                   ULEA.HI.SX32 UR7, UR5, UR4, 0x1e ;
        /*4600*/                   USHF.R.S32.HI UR8, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4610*/                   USHF.L.U32 UR9, UR7, 0x3, URZ ;
        /*4620*/                   USHF.L.U64.HI UR12, UR7, 0x3, UR8 ;
        /*4630*/                   UIADD3 UR4, UP0, UPT, UR9, UR14, URZ ;
        /*4640*/                   UIADD3.X UR5, UPT, UPT, UR12, UR15, URZ, UP0, !UPT ;
        /*4650*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4660*/                   LDCU.64 UR14, c[0x0][0x440] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4670*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4680*/                   LDCU UR4, c[0x0][0x448] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 212
        /*4690*/                   IMAD.WIDE R4, R7, 0x8, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*46a0*/                   LDG.E.64 R20, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 213
        /*46b0*/                   LDG.E.64 R22, desc[UR10][R4.64] ;
        /*46c0*/                   IMAD.WIDE R6, R7, 0x8, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*46d0*/                   LDG.E.64 R24, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 194
        /*46e0*/                   UIMAD UR6, UR7, -0x12, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 199
        /*46f0*/                   UISETP.GE.AND UP0, UPT, UR6, 0x10, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4700*/                   UIMAD.WIDE UR4, UR7, UR4, URZ ;
        /*4710*/                   ULEA UR14, UP1, UR4, UR14, 0x1 ;
        /*4720*/                   ULEA.HI.X UR15, UR4, UR15, UR5, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*4730*/                   @UP0 USHF.L.U32 UR4, UR6, 0x8, URZ ;
        /*4740*/                   @UP0 ULEA UR5, UP1, UR6, UR14, 0x9 ;
        /*4750*/                   @UP0 ULEA.HI.X UR13, UR4, UR15, URZ, 0x1, UP1 ;
        /*4760*/                   @UP0 UIADD3 UR4, UP1, UPT, UR5, 0x2000, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*4770*/                   @!UP0 USHF.L.U32 UR16, UR6, 0x9, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*4780*/                   @UP0 UIADD3.X UR5, UPT, UPT, URZ, UR13, URZ, UP1, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*4790*/                   @!UP0 ULEA UR4, UP1, UR6, UR14, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*47a0*/                   LOP3.LUT R0, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*47b0*/                   @!UP0 ULEA.HI.X.SX32 UR5, UR16, UR15, 0x1, UP1 ;
        /*47c0*/                   IMAD.U32 R26, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*47d0*/                   IMAD.SHL.U32 R12, R0, 0x8, RZ ;
        /*47e0*/                   IMAD.U32 R27, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 223
        /*47f0*/                   IMAD.WIDE.U32 R2, R12, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 199
        /*4800*/                   UISETP.GT.AND UP1, UPT, UR6, 0xf, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4810*/                   LDCU.64 UR4, c[0x0][0x458] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4820*/                   LDG.E.128 R4, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4830*/                   IMAD R8, R0, 0x56, RZ ;
        /*4840*/                   SHF.R.U32.HI R8, RZ, 0x8, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4850*/                   @!UP1 LDCU UR4, c[0x0][0x450] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4860*/                   PRMT R10, R8, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4870*/                   @!UP1 LDCU UR5, c[0x0][0x454] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4880*/                   IMAD R13, R10, 0x3, RZ ;
        /*4890*/                   IMAD.MOV R13, RZ, RZ, -R13 ;
        /*48a0*/                   PRMT R13, R13, 0x7710, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*48b0*/                   IMAD.U32 R8, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*48c0*/                   IMAD.IADD R13, R0.reuse, 0x1, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*48d0*/                   IMAD.U32 R9, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*48e0*/                   LDCU.64 UR4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 226
        /*48f0*/                   IMAD.WIDE.U32 R26, R0, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4900*/                   LOP3.LUT R13, R13, 0xff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 208
        /*4910*/                   IMAD.WIDE.U32 R10, R0.reuse, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 215
        /*4920*/                   ISETP.NE.U32.AND P1, PT, R13, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4930*/                   LDG.E.U16 R18, desc[UR10][R26.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 215
        /*4940*/                   ISETP.GE.U32.AND P2, PT, R0, 0x1e, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4950*/                   LDG.E.U16 R17, desc[UR10][R10.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 214
        /*4960*/                   ISETP.NE.U32.AND P0, PT, R13, 0x1, PT ;
	// Read full RMSNorm weights and reload rotated halves under the rotary layout. Main source values are likewise loaded twice at lines 223–227.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 207
        /*4970*/                   IMAD.WIDE.U32 R8, R12, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4980*/                   LDG.E.U16 R16, desc[UR10][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4990*/                   LDG.E.U16 R14, desc[UR10][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*49a0*/                   LDG.E.128 R8, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 217
        /*49b0*/                   SEL R15, R24, R20, !P1 ;
        /*49c0*/                   SEL R25, R25, R21.reuse, !P1 ;
        /*49d0*/                   SEL R13, R15, R20, !P2 ;
        /*49e0*/                   SEL R21, R25, R21, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 216
        /*49f0*/                   SEL R13, R22, R13, !P0 ;
        /*4a00*/                   SEL R22, R23, R21, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*4a10*/                   LEA R20, P0, R13, UR4, 0x7 ;
        /*4a20*/                   LEA.HI.X R21, R13, UR5, R22, 0x7, P0 ;
        /*4a30*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*4a40*/                   LDG.E.U16 R13, desc[UR10][R20.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*4a50*/                   LDG.E.U16 R15, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4a60*/                   PRMT R19, R4.reuse, 0x7632, R19 ;
        /*4a70*/                   IMAD.U32 R22, R4, 0x10000, RZ ;
        /*4a80*/                   PRMT R4, R5.reuse, 0x7632, R4 ;
        /*4a90*/                   IMAD.U32 R23, R5, 0x10000, RZ ;
        /*4aa0*/                   PRMT R5, R6.reuse, 0x7632, R5 ;
        /*4ab0*/                   IMAD.U32 R24, R6, 0x10000, RZ ;
        /*4ac0*/                   PRMT R6, R7.reuse, 0x7632, R6 ;
        /*4ad0*/                   IMAD.U32 R7, R7, 0x10000, RZ ;
        /*4ae0*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
        /*4af0*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4b00*/                   FMUL R25, R7, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4b10*/                   IMAD.U32 R19, R19, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4b20*/                   FMUL R21, R23, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4b30*/                   IMAD.U32 R5, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4b40*/                   FMUL R20, R4, R4 ;
        /*4b50*/                   FMUL R26, R6, R6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4b60*/                   FFMA R28, R24, R24, R25 ;
        /*4b70*/                   FFMA R21, R22, R22, R21 ;
        /*4b80*/                   FFMA R20, R19, R19, R20 ;
        /*4b90*/                   FFMA R25, R5, R5, R26 ;
        /*4ba0*/                   FADD R21, R21, R28 ;
        /*4bb0*/                   FADD R20, R20, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4bc0*/                   FADD R20, R21, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4bd0*/                   SHFL.BFLY PT, R21, R20, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4be0*/                   FADD R21, R20, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4bf0*/                   SHFL.BFLY PT, R26, R21, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c00*/                   FADD R26, R21, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c10*/                   SHFL.BFLY PT, R25, R26, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c20*/                   FADD R25, R26, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c30*/                   SHFL.BFLY PT, R28, R25, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c40*/                   FADD R28, R25, R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c50*/                   SHFL.BFLY PT, R27, R28, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4c60*/                   FADD R27, R28, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4c70*/                   FFMA R27, R27, 0.00390625, R30 ;
        /*4c80*/                   MUFU.RSQ R27, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4c90*/                   IMAD.U32 R17, R17, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4ca0*/                   IMAD.U32 R26, R18, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4cb0*/                   FADD R17, R17, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4cc0*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4cd0*/                   IMAD.U32 R14, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4ce0*/                   FADD R16, R16, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4cf0*/                   FMUL R26, R27, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4d00*/                   FMUL R20, R5, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4d10*/                   FMUL R26, R17, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4d20*/                   FMUL R5, R27, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4d30*/                   FMUL R22, R22, R27.reuse ;
        /*4d40*/                   FMUL R19, R19, R27.reuse ;
        /*4d50*/                   FMUL R23, R23, R27.reuse ;
        /*4d60*/                   FMUL R18, R4, R27.reuse ;
        /*4d70*/                   FMUL R24, R24, R27.reuse ;
        /*4d80*/                   FMUL R21, R7, R27.reuse ;
        /*4d90*/                   FMUL R27, R6, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4da0*/                   F2F.BF16.F32 R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4db0*/                   FMUL R25, R16, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4dc0*/                   IMAD.U32 R6, R9.reuse, 0x10000, RZ ;
        /*4dd0*/                   PRMT R9, R9, 0x7632, R9 ;
        /*4de0*/                   IMAD.U32 R5, R8.reuse, 0x10000, RZ ;
        /*4df0*/                   PRMT R8, R8, 0x7632, R8 ;
        /*4e00*/                   IMAD.U32 R7, R10.reuse, 0x10000, RZ ;
        /*4e10*/                   PRMT R10, R10, 0x7632, R10 ;
        /*4e20*/                   IMAD.U32 R16, R11.reuse, 0x10000, RZ ;
        /*4e30*/                   PRMT R4, R11, 0x7632, R4 ;
        /*4e40*/                   FADD R11, R5, 1 ;
        /*4e50*/                   IMAD.U32 R5, R9, 0x10000, RZ ;
        /*4e60*/                   FADD R6, R6, 1 ;
        /*4e70*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
        /*4e80*/                   IMAD.U32 R10, R10, 0x10000, RZ ;
        /*4e90*/                   FADD R5, R5, 1 ;
        /*4ea0*/                   FADD R14, R8, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4eb0*/                   FMUL R8, R11, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4ec0*/                   FADD R17, R10, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4ed0*/                   FMUL R10, R6, R23 ;
        /*4ee0*/                   FMUL R11, R5, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4ef0*/                   IMAD.U32 R26, R26, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4f00*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4f10*/                   F2FP.BF16.F32.PACK_AB R25, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4f20*/                   FADD R7, R7, 1 ;
        /*4f30*/                   FADD R16, R16, 1 ;
        /*4f40*/                   FADD R4, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4f50*/                   FMUL R9, R14, R19 ;
        /*4f60*/                   FMUL R14, R7, R24 ;
        /*4f70*/                   FMUL R17, R17, R20 ;
        /*4f80*/                   FMUL R16, R16, R21 ;
        /*4f90*/                   FMUL R19, R4, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*4fa0*/                   IMAD.U32 R6, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*4fb0*/                   IMAD.U32 R5, R15, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*4fc0*/                   FMUL R6, R6, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*4fd0*/                   FMUL R26, R5, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*4fe0*/                   FHFMA.BF16 R28, R15, R25.reuse, -R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*4ff0*/                   FHFMA.BF16 R29, R13, R25, R26 ;
        /*5000*/                   BRA.U !UP0, `(.L_x_4) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 233
        /*5010*/                   LDCU.64 UR4, c[0x0][0x490] ;
        /*5020*/                   UIADD3 UR4, UP0, UPT, UR9, UR4, URZ ;
        /*5030*/                   UIADD3.X UR5, UPT, UPT, UR12, UR5, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*5040*/                   IMAD.U32 R20, RZ, RZ, UR4 ;
        /*5050*/                   IMAD.U32 R21, RZ, RZ, UR5 ;
        /*5060*/                   LDG.E.64 R20, desc[UR10][R20.64] ;
        /*5070*/                   ISETP.GE.AND P0, PT, R21, RZ, PT ;
        /*5080*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 245
        /*5090*/                   LDG.E.128 R4, desc[UR10][R2.64+0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*50a0*/                   IMAD.WIDE.U32 R22, R21, -0xf0f0f0f, RZ ;
        /*50b0*/                   LDCU.64 UR8, c[0x0][0x480] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*50c0*/                   LDC R18, c[0x0][0x488] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*50d0*/                   F2FP.BF16.F32.PACK_AB R8, R9, R8 ;
        /*50e0*/                   UIADD3 UR6, UPT, UPT, UR6, -0x10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*50f0*/                   IMAD.WIDE.U32 R24, P0, R20.reuse, -0xf0f0f10, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5100*/                   F2FP.BF16.F32.PACK_AB R9, R11, R10 ;
        /*5110*/                   F2FP.BF16.F32.PACK_AB R10, R17, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5120*/                   IMAD.WIDE.U32 R22, R20, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5130*/                   F2FP.BF16.F32.PACK_AB R11, R19, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5140*/                   IMAD.X R27, RZ, RZ, RZ, P0 ;
        /*5150*/                   IADD3 RZ, P0, PT, R23, R24, RZ ;
        /*5160*/                   IMAD.MOV.U32 R26, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*5170*/                   LDC.64 R24, c[0x0][0x478] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5180*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR8 ;
        /*5190*/                   IMAD.WIDE.U32.X R22, R21, -0xf0f0f10, R26, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*51a0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*51b0*/                   SHF.R.U64 R13, R22, 0xa, R23.reuse ;
        /*51c0*/                   SHF.R.U32.HI R22, RZ, 0xa, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*51d0*/                   IMAD.WIDE.U32 R20, R13, -0x440, R20 ;
        /*51e0*/                   IMAD R2, R22.reuse, -0x440, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*51f0*/                   IMAD R22, R22, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*5200*/                   IADD3 R2, PT, PT, R21, -R13, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5210*/                   IMAD R15, R13, UR4, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*5220*/                   IMAD R21, R2, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*5230*/                   IMAD.WIDE.U32 R2, R13, UR8, RZ ;
        /*5240*/                   IMAD.IADD R15, R3, 0x1, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*5250*/                   LEA R13, P0, R2, R24, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*5260*/                   IMAD R23, R20.reuse, UR5, R21 ;
        /*5270*/                   IMAD.WIDE.U32 R20, R20, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*5280*/                   LEA.HI.X R15, R2, R25, R15, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5290*/                   ISETP.GT.U32.AND P0, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*52a0*/                   IMAD R3, R18, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*52b0*/                   LEA R18, P1, R20, R13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*52c0*/                   IMAD.IADD R2, R21, 0x1, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*52d0*/                   LEA R13, P2, R3.reuse, R18, 0x1 ;
        /*52e0*/                   LEA.HI.X R20, R20, R15, R2, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*52f0*/                   LEA R12, P1, R12, R13.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*5300*/                   LEA.HI.X.SX32 R3, R3, R20, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5310*/                   LEA R2, P3, R0, R13, 0x1 ;
        /*5320*/                   F2FP.BF16.F32.PACK_AB R0, R29, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5330*/                   IMAD.X R13, RZ, RZ, R3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5340*/                   IMAD.X R3, RZ, RZ, R3, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*5350*/                   PRMT R14, R0, 0x7632, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5360*/               @P0 STG.E.128 desc[UR10][R12.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5370*/                   STG.E.U16 desc[UR10][R2.64], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*5380*/                   STG.E.U16 desc[UR10][R2.64+0x40], R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 255
        /*5390*/                   STG.E.128 desc[UR10][R12.64+0x200], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*53a0*/                   EXIT ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*53b0*/                   LDCU.64 UR12, c[0x0][0x468] ;
        /*53c0*/                   IMAD.SHL.U32 R21, R12, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*53d0*/                   ISETP.GT.U32.AND P2, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*53e0*/                   USHF.L.U32 UR9, UR6, 0x8, URZ ;
        /*53f0*/                   F2FP.BF16.F32.PACK_AB R28, R29, R28 ;
        /*5400*/                   UIMAD.WIDE UR4, UR6, 0x100, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5410*/                   F2FP.BF16.F32.PACK_AB R24, R9, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*5420*/                   ULEA UR6, UP0, UR7, UR9, 0xc ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5430*/                   F2FP.BF16.F32.PACK_AB R25, R11, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*5440*/                   LDC.64 R8, c[0x0][0x470] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5450*/                   F2FP.BF16.F32.PACK_AB R26, R17, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*5460*/                   ULEA.HI.X UR5, UR7, UR5, UR8, 0xc, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5470*/                   F2FP.BF16.F32.PACK_AB R27, R19, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*5480*/                   USHF.L.U32 UR7, UR6, 0x1, URZ ;
        /*5490*/                   USHF.L.U64.HI UR6, UR6, 0x1, UR5 ;
        /*54a0*/                   UIADD3 UR4, UP0, UPT, UR7, UR12, URZ ;
        /*54b0*/                   UIADD3.X UR5, UPT, UPT, UR6, UR13, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*54c0*/                   IADD3 R6, P0, PT, R21, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*54d0*/                   LEA R4, P1, R0, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*54e0*/                   PRMT R0, R28, 0x7632, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*54f0*/                   IMAD.X R7, RZ, RZ, UR5, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5500*/                   IMAD.X R5, RZ, RZ, UR5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*5510*/               @P2 STG.E.128 desc[UR10][R6.64], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*5520*/                   STG.E.U16 desc[UR10][R4.64], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*5530*/                   STG.E.U16 desc[UR10][R4.64+0x40], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 264
        /*5540*/                   LDG.E.128 R12, desc[UR10][R2.64+0x200] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*5550*/                   IADD3 R8, P0, P1, R21, UR7, R8 ;
        /*5560*/                   IADD3.X R9, PT, PT, RZ, UR6, R9, P0, P1 ;
        /*5570*/                   STG.E.128 desc[UR10][R8.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 262
        /*5580*/                   EXIT ;
.L_x_5:
        /*5590*/                   BRA `(.L_x_5);
        /*55a0*/                   NOP;
        /*55b0*/                   NOP;
        /*55c0*/                   NOP;
        /*55d0*/                   NOP;
        /*55e0*/                   NOP;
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
