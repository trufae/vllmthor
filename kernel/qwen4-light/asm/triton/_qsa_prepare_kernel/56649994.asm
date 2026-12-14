// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
// PTX ptx/triton/_qsa_prepare_kernel/56649994.ptx
// PTX SHA-256 8107b71388c53f48051df4e463cae2c88e9ba9ee17296ff810012359dbc2cf24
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
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0050*/                   UIADD3 UR4, UPT, UPT, UR12, 0x1, URZ ;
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
        /*0170*/                   LDC.64 R12, c[0x0][0x408] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0180*/                   S2R R8, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0190*/                   LDCU.64 UR4, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 336
        /*01a0*/                   LEA R4, P0, R2, R4, 0x2 ;
        /*01b0*/                   LEA.HI.X R5, R2, R5, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*01c0*/                   LDG.E R0, desc[UR10][R4.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 337
        /*01d0*/                   LDG.E R7, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*01e0*/                   LEA R12, P0, R0, R12, 0x3 ;
        /*01f0*/                   LEA.HI.X.SX32 R13, R0, R13, 0x3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0200*/                   LDG.E.64 R12, desc[UR10][R12.64+-0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 338
        /*0210*/                   IMAD.IADD R6, R0, 0x1, -R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 340
        /*0220*/                   SHF.R.S32.HI R9, RZ, 0x1f, R6 ;
        /*0230*/                   IADD3 R16, P0, PT, -R6, R12, RZ ;
        /*0240*/                   IADD3 R15, P1, PT, R12, 0x1, RZ ;
        /*0250*/                   IMAD.X R19, R13, 0x1, ~R9, P0 ;
        /*0260*/                   IADD3 R11, P0, PT, R16, 0x1, RZ ;
        /*0270*/                   IMAD.X R14, RZ, RZ, R13, P1 ;
        /*0280*/                   IMAD.X R18, RZ, RZ, R19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 341
        /*0290*/                   SHF.R.S32.HI R4, RZ, 0x1f, R14 ;
        /*02a0*/                   SHF.R.S32.HI R10, RZ, 0x1f, R18 ;
        /*02b0*/                   LEA.HI R4, P1, R4, R15, RZ, 0x2 ;
        /*02c0*/                   LEA.HI R9, P0, R10, R11, RZ, 0x2 ;
        /*02d0*/                   IMAD.X R5, RZ, RZ, R14, P1 ;
        /*02e0*/                   IMAD.X R12, RZ, RZ, R18, P0 ;
        /*02f0*/                   SHF.R.S64 R4, R4, 0x2, R5 ;
        /*0300*/                   SHF.R.S64 R9, R9, 0x2, R12.reuse ;
        /*0310*/                   SHF.R.S32.HI R12, RZ, 0x2, R12 ;
        /*0320*/                   IADD3 R4, P0, PT, R4, -R9, RZ ;
        /*0330*/                   LEA.HI.X.SX32 R12, R5, ~R12, 0x1e, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*0340*/                   ISETP.GT.U32.AND P0, PT, R4, R3, PT ;
        /*0350*/                   SHF.R.S32.HI R5, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0360*/                   LOP3.LUT R9, R8, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*0370*/                   ISETP.GT.AND.EX P0, PT, R12, R5, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*0380*/                   LEA R4, P1, R9.reuse, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 327
        /*0390*/                   IMAD.SHL.U32 R10, R9, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 328
        /*03a0*/                   LEA.HI.X R5, R10, UR5, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 343
        /*03b0*/              @!P0 BRA `(.L_x_2) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*03c0*/                   LDC.64 R12, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*03d0*/                   LDCU UR5, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 330
        /*03e0*/                   LDG.E.64 R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*03f0*/                   LDCU.64 UR6, c[0x0][0x428] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0400*/                   LDC.64 R20, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0410*/                   LDC R32, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0420*/                   LEA R12, P0, R2, R12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0430*/                   LDC R49, c[0x0][0x434] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 364
        /*0440*/                   LEA.HI.X R13, R2, R13, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0450*/                   LDG.E R2, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*0460*/                   IADD3 R14, P0, PT, R16, 0x5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0470*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 345
        /*0480*/                   IMAD.X R17, RZ, RZ, R19, P0 ;
        /*0490*/                   SHF.R.S32.HI R39, RZ, 0x1f, R17 ;
        /*04a0*/                   LEA.HI R39, P0, R39, R14, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*04b0*/                   IMAD.SHL.U32 R14, R3, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*04c0*/                   LOP3.LUT R39, R39, 0xfffffffc, RZ, 0xc0, !PT ;
        /*04d0*/                   IADD3 R39, P1, PT, R14, R39, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*04e0*/                   SHF.R.S32.HI R14, RZ, 0x1f, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*04f0*/                   IADD3 R22, P4, PT, R39, -0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 344
        /*0500*/                   IADD3.X R40, PT, PT, R14, RZ, R17, P1, P0 ;
        /*0510*/                   LOP3.LUT R14, RZ, R16, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0520*/                   SHF.R.S32.HI R16, RZ, 0x1f, R7 ;
        /*0530*/                   IADD3 R17, P1, PT, R7, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0540*/                   ISETP.LT.U32.AND P0, PT, R0, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0550*/                   IADD3 R30, P6, PT, R22, R17, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0560*/                   IMNMX R15, RZ, R2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0570*/                   IMAD.WIDE.U32 R12, R15.reuse, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0580*/                   LDCU UR5, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 382
        /*0590*/                   IMAD R27, R15, UR4, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*05a0*/                   LEA R23, P2, R12.reuse, R20, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 352
        /*05b0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR12 ;
        /*05c0*/                   LOP3.LUT R13, RZ, R19, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*05d0*/                   LEA.HI.X R27, R12, R21, R27, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*05e0*/                   IADD3 R14, P2, PT, R39, -0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*05f0*/                   IMAD.X R28, R16, 0x1, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 339
        /*0600*/                   SHF.R.S32.HI R12, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0610*/                   IADD3.X R15, PT, PT, R40, -0x1, RZ, P2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0620*/                   ISETP.LT.AND.EX P0, PT, R12, UR4, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0630*/                   SHF.R.S32.HI R13, RZ, 0x1f, R15.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0640*/                   IADD3 R26, P1, PT, R14, R17, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0650*/                   LEA.HI R13, P3, R13, R14, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0660*/                   SEL R42, R12, UR4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0670*/                   IMAD.X R25, R15, 0x1, R28, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*0680*/                   IADD3 R20, P2, PT, R39, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0690*/                   IMAD.X R12, RZ, RZ, R15, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*06a0*/                   SEL R29, R0, UR12, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*06b0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*06c0*/                   ISETP.GE.U32.AND P3, PT, R26, R7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 347
        /*06d0*/                   IADD3.X R19, PT, PT, R40, -0x1, RZ, P2, !PT ;
        /*06e0*/                   ISETP.GT.U32.AND P2, PT, R29, R26, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*06f0*/                   ISETP.GE.AND.EX P3, PT, R25, R16, PT, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0700*/                   LOP3.LUT R13, R13, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0710*/                   IADD3 R34, P0, PT, R20, R17, RZ ;
        /*0720*/                   ISETP.GT.AND.EX P2, PT, R42, R25, P3, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*0730*/                   IADD3 R39, P5, PT, R39, -0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 348
        /*0740*/                   IMAD.X R33, R19, 0x1, R28, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0750*/                   LOP3.LUT R12, R12, 0x7fffffff, RZ, 0xc0, !PT ;
        /*0760*/                   IADD3 R24, P3, PT, -R13, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0770*/                   IADD3 R38, P1, PT, R39, R17, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0780*/                   ISETP.GT.U32.AND P0, PT, R26, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0790*/                   IMAD.X R17, R15, 0x1, ~R12, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*07a0*/                   IADD3.X R21, PT, PT, R40, -0x1, RZ, P4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*07b0*/                   LDC.64 R12, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*07c0*/                   ISETP.GT.AND.EX P0, PT, R25, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 368
        /*07d0*/                   IADD3.X R40, PT, PT, R40, -0x1, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*07e0*/                   IMAD.X R36, R21, 0x1, R28.reuse, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*07f0*/                   SEL R26, R26, RZ, P0 ;
        /*0800*/                   SEL R25, R25, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 370
        /*0810*/                   IMAD.X R37, R40, 0x1, R28, P1 ;
        /*0820*/                   ISETP.GT.U32.AND P0, PT, R29, R34, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0830*/                   IMAD R28, R17, R32, RZ ;
        /*0840*/                   ISETP.GT.U32.AND P4, PT, R29, R30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0850*/                   IMAD R17, R25, UR5, RZ ;
        /*0860*/                   ISETP.GT.U32.AND P3, PT, R29, R38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0870*/                   SHF.R.S32.HI R29, RZ, 0x1f, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0880*/                   IMAD R35, R26, UR4, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*0890*/                   ISETP.GE.U32.AND P5, PT, R34, R7.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08a0*/                   ISETP.GE.U32.AND P1, PT, R38, R7.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*08b0*/                   IMAD R41, R29, R24, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08c0*/                   ISETP.GE.U32.AND P6, PT, R30, R7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*08d0*/                   IMAD.WIDE.U32 R24, R24, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 350
        /*08e0*/                   ISETP.GE.AND.EX P5, PT, R33, R16.reuse, PT, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*08f0*/                   ISETP.GE.AND.EX P1, PT, R37, R16, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0900*/                   SHF.R.S32.HI R31, RZ, 0x1f, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 372
        /*0910*/                   ISETP.GE.AND.EX P6, PT, R36, R16, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0920*/                   IMAD.WIDE.U32 R16, R26, UR5, RZ ;
        /*0930*/                   ISETP.GT.AND.EX P0, PT, R42.reuse, R33, P5, P0 ;
        /*0940*/                   ISETP.GT.AND.EX P3, PT, R42, R37, P1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0950*/                   IMAD.IADD R26, R25, 0x1, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0960*/                   LEA R28, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0970*/                   IMAD.IADD R35, R17, 0x1, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0980*/                   LEA.HI R25, P1, R31, R39, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0990*/                   LEA.HI.X R26, R24, R27, R26, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*09a0*/                   LEA R31, P5, R16.reuse, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*09b0*/                   IMAD.X R17, RZ, RZ, R40, P1 ;
        /*09c0*/                   LOP3.LUT R24, R25, 0xfffffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*09d0*/                   LEA.HI.X R25, R16, R13, R35, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*09e0*/                   IADD3 R24, P5, PT, -R24, R39, RZ ;
        /*09f0*/                   LOP3.LUT R17, R17, 0x7fffffff, RZ, 0xc0, !PT ;
        /*0a00*/                   ISETP.GT.AND.EX P4, PT, R42, R36, P6, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a10*/                   ISETP.GE.U32.AND P1, PT, R14, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a20*/                   IMAD.X R17, R40, 0x1, ~R17, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a30*/                   ISETP.GT.U32.AND P6, PT, R38, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0a40*/                   ISETP.GE.AND.EX P1, PT, R15, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a50*/                   IMAD R35, R17, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a60*/                   ISETP.GT.AND.EX P5, PT, R37, RZ, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0a70*/                   SEL R26, R26, R25, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0a80*/                   SEL R25, R37, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0a90*/                   IMAD R37, R29, R24, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0aa0*/                   SEL R28, R28, R31, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0ab0*/                   SEL R16, R38, RZ, P5 ;
        /*0ac0*/                   IMAD R17, R25, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ad0*/                   SHF.R.S32.HI R43, RZ, 0x1f, R21 ;
        /*0ae0*/                   IMAD.WIDE.U32 R24, R24, R32, RZ ;
        /*0af0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R19 ;
        /*0b00*/                   LEA.HI R43, P5, R43, R22, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0b10*/                   IMAD R35, R16.reuse, UR4, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b20*/                   LEA.HI R31, P6, R31, R20, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0b30*/                   IMAD.WIDE.U32 R16, R16, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0b40*/                   ISETP.GT.U32.AND P1, PT, R20, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b50*/                   LOP3.LUT R43, R43, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0b60*/                   IMAD.X R39, RZ, RZ, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0b70*/                   LEA R38, P5, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0b80*/                   IMAD.X R42, RZ, RZ, R19, P6 ;
        /*0b90*/                   LOP3.LUT R31, R31, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0ba0*/                   IMAD.IADD R37, R25, 0x1, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0bb0*/                   LEA R25, P6, R16, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0bc0*/                   IMAD.IADD R17, R17, 0x1, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0bd0*/                   LOP3.LUT R42, R42, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0be0*/                   LEA.HI.X R37, R24, R27, R37, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0bf0*/                   LEA.HI.X R16, R16, R13, R17, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0c00*/                   ISETP.GT.AND.EX P5, PT, R19, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c10*/                   ISETP.GT.U32.AND P6, PT, R30, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0c20*/                   SEL R38, R25, R38, P5 ;
        /*0c30*/                   SEL R37, R16, R37, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c40*/                   ISETP.GT.AND.EX P6, PT, R36, RZ, PT, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0c50*/                   LDC.64 R16, c[0x0][0x410] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0c60*/                   ISETP.GT.U32.AND P5, PT, R34, RZ, PT ;
        /*0c70*/                   SEL R36, R36, RZ, P6 ;
        /*0c80*/                   ISETP.GT.AND.EX P5, PT, R33.reuse, RZ, PT, P5 ;
        /*0c90*/                   SEL R35, R30, RZ, P6 ;
        /*0ca0*/                   IMAD R44, R36, UR5, RZ ;
        /*0cb0*/                   SEL R41, R34, RZ, P5 ;
        /*0cc0*/                   SEL R40, R33, RZ, P5 ;
        /*0cd0*/                   IMAD R47, R35, UR4, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ce0*/                   LOP3.LUT R30, R39, 0x7fffffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0cf0*/                   IMAD.WIDE.U32 R24, R35, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d00*/                   IADD3 R43, P5, PT, -R43, R22, RZ ;
        /*0d10*/                   ISETP.GT.AND.EX P1, PT, R19, R18, P3, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d20*/                   IMAD R44, R40, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0d30*/                   IADD3 R40, P6, PT, -R31, R20, RZ ;
        /*0d40*/                   IMAD.X R45, R21, 0x1, ~R30, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0d50*/                   LEA R39, P5, R24, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0d60*/                   IMAD.WIDE.U32 R30, R41, UR5, RZ ;
        /*0d70*/                   IMAD.IADD R47, R25, 0x1, R47 ;
        /*0d80*/                   IMAD R25, R41, UR4, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*0d90*/                   LDCU UR4, c[0x0][0x438] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0da0*/                   IMAD.X R41, R19, 0x1, ~R42, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0db0*/                   LEA R42, P6, R30, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0dc0*/                   IMAD R12, R45, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0dd0*/                   LEA.HI.X R47, R24, R13, R47, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 378
        /*0de0*/                   IMAD.IADD R31, R31, 0x1, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0df0*/                   LEA R16, P5, R34, R16, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e00*/                   IMAD.WIDE.U32 R24, R43, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 377
        /*0e10*/                   LEA.HI.X R31, R30, R13, R31, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e20*/                   IMAD R43, R29, R43, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 355
        /*0e30*/                   LEA.HI.X R17, R34, R17, R33, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e40*/                   IMAD R41, R41, R32.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0e50*/                   LEA R12, P6, R24, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0e60*/                   IMAD.IADD R13, R25, 0x1, R43 ;
        /*0e70*/                   ISETP.GE.U32.AND P5, PT, R14, R11, PT ;
        /*0e80*/                   IMAD.WIDE.U32 R32, R40, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0e90*/                   LEA.HI.X R13, R24, R27, R13, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ea0*/                   IMAD R41, R29, R40, R41 ;
        /*0eb0*/                   ISETP.GE.AND.EX P6, PT, R15, R18.reuse, P2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0ec0*/                   ISETP.GE.U32.AND P2, PT, R20, R11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 383
        /*0ed0*/                   IMAD.IADD R34, R33, 0x1, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0ee0*/                   LEA R23, P5, R32.reuse, R23, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*0ef0*/                   ISETP.GE.AND.EX P2, PT, R19, R18, PT, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 381
        /*0f00*/                   LEA.HI.X R34, R32, R27, R34, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 365
        /*0f10*/                   ISETP.GE.AND P5, PT, R2, R49, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*0f20*/                   SEL R32, R23, R42, !P2 ;
        /*0f30*/                   SEL R34, R34, R31, !P2 ;
        /*0f40*/                   ISETP.LT.U32.AND P2, PT, R14, R11, PT ;
        /*0f50*/                   ISETP.GT.AND P5, PT, R2, -0x1, !P5 ;
        /*0f60*/                   P2R R25, PR, RZ, 0x40 ;
        /*0f70*/                   ISETP.LT.AND.EX P6, PT, R15, R18.reuse, P5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*0f80*/                   IMAD.MOV.U32 R15, RZ, RZ, -0x1 ;
        /*0f90*/                   ISETP.LT.U32.AND P2, PT, R22, R11.reuse, PT ;
        /*0fa0*/                   P2R R2, PR, RZ, 0x40 ;
        /*0fb0*/                   ISETP.LE.U32.AND P6, PT, R20, R11, PT ;
        /*0fc0*/                   ISETP.LT.AND.EX P2, PT, R21, R18.reuse, P5, P2 ;
        /*0fd0*/                   ISETP.LE.AND.EX P6, PT, R19, R18, P5, P6 ;
        /*0fe0*/                   P2R R14, PR, RZ, 0x40 ;
        /*0ff0*/                   ISETP.LT.U32.AND P6, PT, R20, R11, PT ;
        /*1000*/                   ISETP.LT.AND.EX P5, PT, R19, R18, P5, P6 ;
        /*1010*/                   P2R R24, PR, RZ, 0x20 ;
        /*1020*/                   ISETP.NE.AND P5, PT, R14, RZ, PT ;
        /*1030*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*1040*/                   UIMAD UR4, UR4, 0x110, URZ ;
        /*1050*/                   P2R R27, PR, RZ, 0x2 ;
        /*1060*/                   IMAD.SHL.U32 R33, R10, 0x2, RZ ;
        /*1070*/                   P2R R23, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 354
        /*1080*/               @P0 LDG.E.64 R14, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*1090*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR4 ;
        /*10a0*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*10b0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 444
        /*10c0*/                   CS2R R30, SRZ ;
        /*10d0*/               @P2 LDG.E.64 R30, desc[UR10][R12.64+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 362
        /*10e0*/                   ISETP.GE.U32.AND P1, PT, R14.reuse, UR4, PT ;
        /*10f0*/                   ISETP.GT.U32.AND P3, PT, R14, -0x1, PT ;
        /*1100*/                   ISETP.GE.AND.EX P1, PT, R15.reuse, UR5, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*1110*/                   LDCU.64 UR4, c[0x0][0x3b0] ;
        /*1120*/                   ISETP.GT.AND.EX P1, PT, R15, -0x1, !P1, P3 ;
        /*1130*/                   ISETP.GE.U32.AND P3, PT, R20, R11, PT ;
        /*1140*/                   ISETP.GE.AND.EX P3, PT, R19, R18, P0, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 360
        /*1150*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 369
        /*1160*/                   ISETP.GE.U32.AND P1, PT, R22, R11, PT ;
        /*1170*/                   ISETP.GE.AND.EX P4, PT, R21.reuse, R18.reuse, P4, P1 ;
        /*1180*/                   ISETP.GE.AND.EX P1, PT, R21, R18, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 387
        /*1190*/                   SEL R20, R39, R12, P1 ;
        /*11a0*/                   SEL R2, R47, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*11b0*/                   IADD3 R20, P6, PT, R33, R20, RZ ;
        /*11c0*/                   IMAD.X R21, RZ, RZ, R2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*11d0*/                   PLOP3.LUT P6, PT, P0, P4, P2, 0xe0, 0x0 ;
        /*11e0*/                   P2R R19, PR, RZ, 0x8 ;
        /*11f0*/                   ISETP.NE.AND P3, PT, R25, RZ, PT ;
        /*1200*/                   PLOP3.LUT P5, PT, P0, P5, P3, 0xe0, 0x0 ;
        /*1210*/                   P2R R2, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1220*/               @P6 LDG.E.64 R16, desc[UR10][R20.64] ;
        /*1230*/                   ISETP.NE.AND P6, PT, R27, RZ, PT ;
        /*1240*/                   ISETP.NE.AND P5, PT, R23, RZ, PT ;
        /*1250*/                   ISETP.NE.AND P3, PT, R19, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 395
        /*1260*/                   PLOP3.LUT P6, PT, P0, P6, P5, 0xe0, 0x0 ;
        /*1270*/                   ISETP.NE.AND P5, PT, R24, RZ, PT ;
        /*1280*/                   PLOP3.LUT P3, PT, P0, P5, P3, 0xe0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1290*/                   IADD3 R28, P5, PT, R33, R28, RZ ;
        /*12a0*/                   IMAD.X R29, RZ, RZ, R26, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*12b0*/                   LDC.64 R26, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*12c0*/                   IADD3 R38, P5, PT, R33, R38, RZ ;
        /*12d0*/                   IMAD.X R39, RZ, RZ, R37, P5 ;
        /*12e0*/                   ISETP.NE.AND P5, PT, R2, RZ, PT ;
        /*12f0*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*1300*/                   CS2R R24, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1310*/                   CS2R R22, SRZ ;
        /*1320*/                   CS2R R20, SRZ ;
        /*1330*/               @P6 LDG.E.64 R22, desc[UR10][R38.64] ;
        /*1340*/               @P5 LDG.E.64 R18, desc[UR10][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 417
        /*1350*/                   LEA R26, P5, R35, R26, 0x3 ;
        /*1360*/                   LEA.HI.X R27, R35, R27, R36, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1370*/                   IADD3 R32, P5, PT, R33, R32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*1380*/                   CS2R R28, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 416
        /*1390*/               @P4 LDG.E.64 R24, desc[UR10][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*13a0*/                   IMAD.X R33, RZ, RZ, R34, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 445
        /*13b0*/               @P2 LDG.E.64 R28, desc[UR10][R12.64+0x108] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*13c0*/               @P3 LDG.E.64 R20, desc[UR10][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 446
        /*13d0*/                   CS2R R26, SRZ ;
        /*13e0*/               @P2 LDG.E.64 R26, desc[UR10][R12.64+0x110] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*13f0*/                   IMAD R2, R9, 0x56, RZ ;
        /*1400*/                   SHF.R.U32.HI R2, RZ, 0x8, R2 ;
        /*1410*/                   PRMT R2, R2, 0x9910, RZ ;
        /*1420*/                   IMAD R2, R2, 0x3, RZ ;
        /*1430*/                   IMAD.MOV R2, RZ, RZ, -R2 ;
        /*1440*/                   PRMT R2, R2, 0x7710, RZ ;
        /*1450*/                   IMAD.IADD R2, R9, 0x1, R2 ;
        /*1460*/                   LOP3.LUT P4, R32, R2, 0xff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*1470*/                   LEA R36, P5, R9, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 30
        /*1480*/                   ISETP.NE.U32.AND P3, PT, R32.reuse, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 31
        /*1490*/                   ISETP.NE.U32.AND P2, PT, R32, 0x2, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*14a0*/                   IMAD.U32 R2, R16, 0x10000, RZ ;
        /*14b0*/                   IMAD.U32 R11, R17.reuse, 0x10000, RZ ;
        /*14c0*/                   PRMT R17, R17, 0x7632, R17 ;
        /*14d0*/                   IMAD.U32 R17, R17, 0x10000, RZ ;
        /*14e0*/                   IMAD.U32 R13, R18, 0x10000, RZ ;
        /*14f0*/                   IMAD.U32 R12, R19.reuse, 0x10000, RZ ;
        /*1500*/                   PRMT R19, R19, 0x7632, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1510*/                   FADD R33, R2, R13 ;
        /*1520*/                   FADD R34, R11, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1530*/                   IMAD.U32 R12, R23, 0x10000, RZ ;
        /*1540*/                   IMAD.U32 R2, R19, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 33
        /*1550*/                   LEA.HI.X R19, R9, UR5, RZ, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 447
        /*1560*/                   SEL R38, R24, R30, P1 ;
        /*1570*/                   SEL R31, R25, R31, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1580*/                   LEA R30, P5, R38, R36, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1590*/                   IMAD.U32 R13, R21, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*15a0*/                   FADD R37, R12, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*15b0*/                   SEL R12, R24, R28, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*15c0*/                   LEA.HI.X R31, R38, R19, R31, 0x7, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 448
        /*15d0*/                   SEL R29, R25, R29, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*15e0*/                   LEA R28, P5, R12, R36, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*15f0*/                   IMAD.U32 R11, R22, 0x10000, RZ ;
        /*1600*/                   IMAD.U32 R32, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1610*/                   LEA.HI.X R29, R12, R19, R29, 0x7, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1620*/                   FADD R35, R17, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*1630*/                   SEL R12, R24, R26, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1640*/                   FADD R32, R11, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1650*/                   PRMT R2, RZ, 0x7610, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1660*/                   PRMT R11, RZ, 0x7610, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 449
        /*1670*/                   SEL R25, R25, R27, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*1680*/                   LEA R24, P1, R12.reuse, R36, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1690*/              @!P4 LDG.E.U16 R2, desc[UR10][R30.64] ;
        /*16a0*/                   PRMT R17, RZ, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*16b0*/                   PRMT R13, RZ, 0x7610, R13 ;
        /*16c0*/              @!P4 LDG.E.U16 R11, desc[UR10][R30.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 40
        /*16d0*/                   LEA.HI.X R25, R12, R19, R25, 0x7, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*16e0*/                   PRMT R12, R21, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*16f0*/              @!P3 LDG.E.U16 R17, desc[UR10][R28.64] ;
        /*1700*/                   PRMT R21, RZ, 0x7610, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1710*/                   PRMT R19, RZ, 0x7610, R19 ;
        /*1720*/              @!P3 LDG.E.U16 R13, desc[UR10][R28.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1730*/                   PRMT R23, R23, 0x7632, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1740*/              @!P2 LDG.E.U16 R21, desc[UR10][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1750*/              @!P2 LDG.E.U16 R19, desc[UR10][R24.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1760*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
        /*1770*/                   PRMT R16, R16, 0x7632, R16 ;
        /*1780*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*1790*/                   PRMT R18, R18, 0x7632, R18 ;
        /*17a0*/                   PRMT R22, R22, 0x7632, R22 ;
        /*17b0*/                   PRMT R20, R20, 0x7632, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*17c0*/                   FADD R12, R23, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*17d0*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*17e0*/                   FADD R34, R34, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*17f0*/                   IMAD.U32 R23, R18, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1800*/                   FADD R32, R33, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1810*/                   IMAD.U32 R22, R22, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1820*/                   LDC R28, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 394
        /*1830*/                   IMAD.U32 R25, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1840*/                   FADD R16, R16, R23 ;
        /*1850*/                   FADD R12, R35, R12 ;
        /*1860*/                   FADD R25, R22, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1870*/                   FMUL R34, R34, 0.25 ;
        /*1880*/                   FMUL R24, R12, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1890*/                   FADD R16, R16, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*18a0*/                   FMUL R26, R32, 0.25 ;
        /*18b0*/                   F2F.BF16.F32 R18, R34 ;
        /*18c0*/                   FMUL R22, R16, 0.25 ;
        /*18d0*/                   F2F.BF16.F32 R20, R24 ;
        /*18e0*/                   F2F.BF16.F32 R26, R26 ;
        /*18f0*/                   F2F.BF16.F32 R12, R22 ;
        /*1900*/                   IMAD.U32 R18, R18, 0x10000, RZ ;
        /*1910*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1920*/                   FMUL R23, R18, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1930*/                   IMAD.U32 R26, R26, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1940*/                   FMUL R25, R20, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1950*/                   FFMA R23, R26, R26, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 400
        /*1960*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1970*/                   FFMA R16, R12, R12, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1980*/                   FADD R16, R23, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1990*/                   SHFL.BFLY PT, R23, R16, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*19a0*/                   FADD R23, R16, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19b0*/                   SHFL.BFLY PT, R22, R23, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*19c0*/                   FADD R22, R23, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19d0*/                   SHFL.BFLY PT, R25, R22, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*19e0*/                   FADD R25, R22, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19f0*/                   SHFL.BFLY PT, R24, R25, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a00*/                   FADD R24, R25, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a10*/                   SHFL.BFLY PT, R27, R24, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1a20*/                   IMAD.SHL.U32 R16, R8, 0x10, RZ ;
        /*1a30*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a40*/                   FADD R27, R24, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*1a50*/                   FFMA R27, R27, 0.0078125, R28 ;
        /*1a60*/                   MUFU.RSQ R27, R27 ;
        /*1a70*/                   PRMT R24, R4.reuse, 0x7632, R24 ;
        /*1a80*/                   IMAD.U32 R22, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1a90*/                   SHF.R.U32.HI R23, RZ, 0x2, R8 ;
        /*1aa0*/                   LOP3.LUT R16, R16, 0x70, RZ, 0xc0, !PT ;
        /*1ab0*/                   PRMT R4, R5.reuse, 0x7632, R4 ;
        /*1ac0*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
        /*1ad0*/                   LOP3.LUT R16, R16, 0x6, R23, 0xf8, !PT ;
        /*1ae0*/                   IMAD.U32 R28, R5, 0x10000, RZ ;
        /*1af0*/                   FADD R23, R22, 1 ;
        /*1b00*/                   IMAD.U32 R5, R4, 0x10000, RZ ;
        /*1b10*/                   FADD R25, R24, 1 ;
        /*1b20*/                   LOP3.LUT R4, R8, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1b30*/                   FMUL R26, R26, R27.reuse ;
        /*1b40*/                   FMUL R12, R12, R27.reuse ;
        /*1b50*/                   FMUL R18, R18, R27.reuse ;
        /*1b60*/                   FMUL R20, R20, R27 ;
        /*1b70*/                   FMUL R26, R26, R23 ;
        /*1b80*/                   FADD R27, R28, 1 ;
        /*1b90*/                   FADD R23, R5, 1 ;
        /*1ba0*/                   FMUL R5, R12, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1bb0*/                   IMAD.MOV R25, RZ, RZ, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1bc0*/                   FMUL R18, R18, R27 ;
        /*1bd0*/                   FMUL R23, R20, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1be0*/                   UMOV UR4, 0x400 ;
        /*1bf0*/                   IMAD.SHL.U32 R4, R8, 0x4, RZ ;
        /*1c00*/                   LOP3.LUT R25, R25, 0x82, RZ, 0xc0, !PT ;
        /*1c10*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*1c20*/                   F2FP.BF16.F32.PACK_AB R18, R23, R18 ;
        /*1c30*/                   F2FP.BF16.F32.PACK_AB R5, R5, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1c40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1c50*/                   LOP3.LUT R25, R25, 0x78, R4, 0xf8, !PT ;
        /*1c60*/                   PRMT R4, R18, 0x7610, R4 ;
        /*1c70*/                   LOP3.LUT R12, R16, 0x82, RZ, 0x3c, !PT ;
        /*1c80*/                   PRMT R23, R5, 0x7632, R23 ;
        /*1c90*/                   PRMT R24, R18.reuse, 0x7632, R24 ;
        /*1ca0*/                   LOP3.LUT R20, R25, 0x2, RZ, 0x3c, !PT ;
        /*1cb0*/                   PRMT R27, R18, 0x7610, R27 ;
        /*1cc0*/                   PRMT R29, R18, 0x7632, R29 ;
        /*1cd0*/                   STS.U16 [R16+UR4], R5 ;
        /*1ce0*/                   STS.U16 [R16+UR4+0x8], R4 ;
        /*1cf0*/                   STS.U16 [R12+UR4], R23 ;
        /*1d00*/                   STS.U16 [R12+UR4+0x8], R24 ;
        /*1d10*/                   NOP ;
        /*1d20*/                   LDS.U16 R22, [R20+UR4] ;
        /*1d30*/                   LDS.U16 R18, [R25+UR4] ;
        /*1d40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1d50*/                   PRMT R26, R5.reuse, 0x7610, R26 ;
        /*1d60*/                   PRMT R28, R5, 0x7632, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1d70*/                   HADD2.BF16_V2 R2, R2.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1d80*/                   HADD2.BF16_V2 R11, R11.H0_H0, RZ.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1d90*/                   STS.U16 [R16+UR4], R26 ;
        /*1da0*/                   STS.U16 [R16+UR4+0x8], R27 ;
        /*1db0*/                   STS.U16 [R12+UR4], R28 ;
        /*1dc0*/                   STS.U16 [R12+UR4+0x8], R29 ;
        /*1dd0*/                   NOP ;
        /*1de0*/                   LDS.U16 R23, [R25+UR4+0x4] ;
        /*1df0*/                   LDS.U16 R20, [R20+UR4+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e00*/                   HADD2.BF16_V2 R2, R2.H0_H0, R17.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1e10*/                   HADD2.BF16_V2 R11, R11.H0_H0, R13.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1e20*/                   IMAD.WIDE.U32 R4, R15, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 39
        /*1e30*/                   HADD2.BF16_V2 R2, R2.H0_H0, R21.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 44
        /*1e40*/                   HADD2.BF16_V2 R19, R11.H0_H0, R19.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1e50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1e60*/                   IMAD.WIDE.U32 R12, P1, R14, 0x78787878, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1e70*/                   PRMT R19, R19, 0x5410, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1e80*/                   IMAD.WIDE.U32 R4, R14, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*1e90*/                   HMUL2.BF16_V2 R22, R19.reuse, R22.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1ea0*/                   IMAD.X R17, RZ, RZ, RZ, P1 ;
        /*1eb0*/                   IADD3 RZ, P1, PT, R5, R12, RZ ;
        /*1ec0*/                   IMAD.MOV.U32 R16, RZ, RZ, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*1ed0*/                   HFMA2.BF16_V2 R2, R2.H0_H0, R18.reuse.H0_H0, -R22.reuse.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1ee0*/                   ISETP.LT.AND P2, PT, R15.reuse, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*1ef0*/                   HFMA2.BF16_V2 R11, R19.H0_H0, R18.H0_H0, R22.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f00*/                   IMAD.WIDE.U32.X R4, R15, 0x78787878, R16, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*1f10*/                   LDC.64 R12, c[0x0][0x420] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1f20*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*1f30*/                   IMAD.U32 R11, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f40*/                   IADD3 R17, P1, PT, R4, -0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 474
        /*1f50*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 475
        /*1f60*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 476
        /*1f70*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R2, R11, R2, RZ ;
        /*1f80*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R20, R20, R23, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1f90*/                   SEL R17, R17, R4, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*1fa0*/                   PRMT R4, R2, 0x9910, RZ ;
        /*1fb0*/                   PRMT R16, R20, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1fc0*/                   IADD3.X R11, PT, PT, R5, -0x78787879, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*1fd0*/                   SHF.R.S32.HI R4, RZ, 0x8, R4 ;
        /*1fe0*/                   SHF.R.S32.HI R16, RZ, 0x8, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*1ff0*/                   SEL R18, R11, R5, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2000*/                   STS.U8 [R9+UR4], R2 ;
        /*2010*/                   STS.U8 [R9+UR4+0x40], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2020*/                   SHF.R.S64 R17, R17, 0x7, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2030*/                   STS.U8 [R9+UR4+0x20], R4 ;
        /*2040*/                   STS.U8 [R9+UR4+0x60], R16 ;
        /*2050*/                   NOP ;
        /*2060*/                   LDS R11, [R10+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2070*/                   LEA.HI R17, P1, R18, R17, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 472
        /*2080*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 468
        /*2090*/                   LEA.HI.X.SX32 R2, R18, RZ, 0x19, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*20a0*/                   IMAD.MOV.U32 R4, RZ, RZ, R14 ;
        /*20b0*/                   IMAD.MOV.U32 R5, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*20c0*/                   IMAD R18, R2, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*20d0*/                   IMAD.WIDE.U32 R4, R17, -0x110, R4 ;
        /*20e0*/                   IMAD R2, R2, -0x110, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*20f0*/                   IMAD.WIDE.U32 R12, R17, UR6, R12 ;
        /*2100*/                   IMAD R15, R17, UR4, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 469
        /*2110*/                   IADD3 R2, PT, PT, R5, -R17, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 473
        /*2120*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 471
        /*2130*/                   IMAD.IADD R13, R13, 0x1, R15 ;
        /*2140*/                   IMAD R5, R2, UR7, RZ ;
        /*2150*/                   IMAD.WIDE.U32 R12, R4, UR7, R12 ;
        /*2160*/                   IMAD R5, R4, UR4, R5 ;
        /*2170*/                   IADD3 R4, P1, PT, R10, R12, RZ ;
        /*2180*/                   IMAD.X R5, R13, 0x1, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 470
        /*2190*/               @P0 STG.E desc[UR10][R4.64], R11 ;
.L_x_2:
	// Work item zero synchronizes after reading history and serially writes the retained raw-state ring suffix.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 479
        /*21a0*/                   ISETP.NE.U32.AND P0, PT, R3, RZ, PT ;
        /*21b0*/               @P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 482
        /*21c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*21d0*/                   ISETP.GE.AND P0, PT, R6, 0x1, PT ;
        /*21e0*/              @!P0 EXIT ;
        /*21f0*/                   IMAD.SHL.U32 R2, R8, 0x10, RZ ;
        /*2200*/                   SHF.R.U32.HI R3, RZ, 0x2, R8 ;
        /*2210*/                   LDCU.64 UR14, c[0x0][0x390] ;
        /*2220*/                   S2UR UR9, SR_CgaCtaId ;
        /*2230*/                   IMNMX R33, R6, 0x8, PT ;
        /*2240*/                   LOP3.LUT R2, R2, 0x70, RZ, 0xc0, !PT ;
        /*2250*/                   LDCU.64 UR4, c[0x0][0x3e8] ;
        /*2260*/                   IMNMX R23, R0.reuse, UR12, PT ;
        /*2270*/                   IMAD.IADD R0, R0, 0x1, -R33 ;
        /*2280*/                   LOP3.LUT R26, R2, 0x6, R3, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*2290*/                   LDC.64 R14, c[0x0][0x3a0] ;
        /*22a0*/                   LOP3.LUT R2, R8.reuse, 0x1, RZ, 0xc0, !PT ;
        /*22b0*/                   LDCU UR7, c[0x0][0x434] ;
        /*22c0*/                   IMAD.SHL.U32 R8, R8, 0x4, RZ ;
        /*22d0*/                   LOP3.LUT R28, R26, 0x82, RZ, 0x3c, !PT ;
        /*22e0*/                   IMAD.MOV R11, RZ, RZ, -R2 ;
        /*22f0*/                   LDCU UR13, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*2300*/                   LDC.64 R12, c[0x0][0x3f0] ;
        /*2310*/                   LEA R35, P0, R10, UR14, 0x1 ;
        /*2320*/                   LOP3.LUT R11, R11, 0x82, RZ, 0xc0, !PT ;
        /*2330*/                   UMOV UR8, 0x400 ;
        /*2340*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR4 ;
        /*2350*/                   LOP3.LUT R30, R11, 0x78, R8, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2360*/                   LDC.64 R4, c[0x0][0x3e0] ;
        /*2370*/                   IMAD.X R22, RZ, RZ, UR15, P0 ;
        /*2380*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2390*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
        /*23a0*/                   USHF.L.U32 UR4, UR7, 0x3, URZ ;
        /*23b0*/                   LOP3.LUT R32, R30, 0x2, RZ, 0x3c, !PT ;
        /*23c0*/                   ULEA UR8, UR9, UR8, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*23d0*/                   LDC.64 R2, c[0x0][0x3e8] ;
        /*23e0*/                   USHF.R.S32.HI UR14, URZ, 0x1f, UR13 ;
        /*23f0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR4 ;
.L_x_3:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 488
        /*2400*/                   ISETP.GE.AND P0, PT, R0.reuse, R7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 490
        /*2410*/                   IMAD.MOV.U32 R10, RZ, RZ, -0x1 ;
        /*2420*/                   LEA R16, P1, R0.reuse, R12, 0x3 ;
        /*2430*/                   IMAD.MOV.U32 R11, RZ, RZ, -0x1 ;
        /*2440*/                   ISETP.GT.AND P0, PT, R23, R0, P0 ;
        /*2450*/                   LEA.HI.X.SX32 R17, R0, R13, 0x3, P1 ;
        /*2460*/               @P0 LDG.E.64 R10, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2470*/                   ISETP.GT.U32.AND P3, PT, R0, RZ, PT ;
        /*2480*/                   CS2R R20, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 486
        /*2490*/                   SHF.R.S32.HI R6, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*24a0*/                   ISETP.GT.AND.EX P3, PT, R6, RZ, PT, P3 ;
        /*24b0*/                   SEL R24, R6, RZ, P3 ;
        /*24c0*/                   SEL R37, R0, RZ, P3 ;
        /*24d0*/                   IMAD R6, R24, UR13, RZ ;
        /*24e0*/                   IMAD.WIDE.U32 R16, R37, UR13, RZ ;
        /*24f0*/                   IMAD R19, R37, UR14, R6 ;
        /*2500*/                   IMAD.IADD R17, R17, 0x1, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 492
        /*2510*/                   ISETP.GE.U32.AND P1, PT, R10.reuse, UR4, PT ;
        /*2520*/                   ISETP.GT.U32.AND P2, PT, R10, -0x1, PT ;
        /*2530*/                   ISETP.GE.AND.EX P1, PT, R11, UR7, PT, P1 ;
        /*2540*/                   ISETP.GT.AND.EX P1, PT, R11, -0x1, !P1, P2 ;
        /*2550*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 501
        /*2560*/                   LEA R18, P1, R16, R35, 0x1 ;
        /*2570*/                   LEA.HI.X R19, R16, R22, R17, 0x1, P1 ;
        /*2580*/               @P0 LDG.E.64 R20, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2590*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 494
        /*25a0*/                   ISETP.GT.U32.AND P1, PT, R10, RZ, PT ;
        /*25b0*/                   ISETP.GT.AND.EX P1, PT, R11, RZ, PT, P1 ;
        /*25c0*/                   SEL R17, R11, RZ, P1 ;
        /*25d0*/                   SEL R6, R10, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*25e0*/                   SHF.R.U32.HI R11, RZ, 0x3, R17.reuse ;
        /*25f0*/                   SHF.R.U64 R17, R6.reuse, 0x3, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2600*/                   LOP3.LUT R6, R6, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 497
        /*2610*/                   IMAD R16, R11, R2.reuse, RZ ;
        /*2620*/                   IMAD.WIDE.U32 R10, R17, R2, RZ ;
        /*2630*/                   IMAD R17, R17, UR6, R16 ;
        /*2640*/                   IMAD.IADD R11, R11, 0x1, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 498
        /*2650*/                   IMAD.WIDE.U32 R16, R6, R3, RZ ;
        /*2660*/                   IMAD R6, R6, UR5, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2670*/                   PRMT R19, R20, 0x7632, R19 ;
        /*2680*/                   STS.U16 [R26+UR8], R20 ;
        /*2690*/                   PRMT R34, R21, 0x7632, R34 ;
        /*26a0*/                   STS.U16 [R26+UR8+0x8], R21 ;
        /*26b0*/                   STS.U16 [R28+UR8], R19 ;
        /*26c0*/                   STS.U16 [R28+UR8+0x8], R34 ;
        /*26d0*/                   NOP ;
        /*26e0*/                   LDS.U16 R25, [R30+UR8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*26f0*/                   LEA R19, P1, R10, R4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2700*/                   LDS.U16 R27, [R30+UR8+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2710*/                   LEA.HI.X R11, R10, R5, R11, 0x1, P1 ;
        /*2720*/                   LEA R18, P1, R16.reuse, R19, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2730*/                   LDS.U16 R29, [R32+UR8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 496
        /*2740*/                   LEA.HI.X R19, R16, R11, R6, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2750*/                   LDS.U16 R31, [R32+UR8+0x4] ;
        /*2760*/                   LEA R20, P1, R9, R18, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*2770*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*2780*/                   LEA R16, P2, R37, R14, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*2790*/                   IMAD.X R21, RZ, RZ, R19, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 508
        /*27a0*/                   LEA.HI.X R17, R37, R15, R24, 0x3, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 505
        /*27b0*/               @P0 STG.E.U16 desc[UR10][R20.64], R25 ;
        /*27c0*/               @P0 STG.E.U16 desc[UR10][R20.64+0x80], R27 ;
        /*27d0*/               @P0 STG.E.U16 desc[UR10][R20.64+0x40], R29 ;
        /*27e0*/               @P0 STG.E.U16 desc[UR10][R20.64+0xc0], R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 507
        /*27f0*/               @P0 LDG.E.64 R10, desc[UR10][R16.64] ;
        /*2800*/                   ISETP.EQ.U32.AND P0, PT, R9, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2810*/                   IADD3 R0, PT, PT, R0, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 531
        /*2820*/               @P0 STG.E.64 desc[UR10][R18.64+0x100], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 532
        /*2830*/               @P0 STG.E.64 desc[UR10][R18.64+0x108], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 533
        /*2840*/               @P0 STG.E.64 desc[UR10][R18.64+0x110], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 485
        /*2850*/                   IADD3 R33, P0, PT, R33, -0x1, RZ ;
        /*2860*/                   IADD3.X R8, PT, PT, R8, -0x1, RZ, P0, !PT ;
        /*2870*/                   ISETP.NE.U32.AND P0, PT, R33, RZ, PT ;
        /*2880*/                   ISETP.NE.U32.AND.EX P0, PT, R8, RZ, PT, P0 ;
        /*2890*/               @P0 BRA `(.L_x_3) ;
        /*28a0*/                   EXIT ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*28b0*/                   S2R R20, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 267
        /*28c0*/                   UIADD3 UR4, UPT, UPT, UR6, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*28d0*/                   CS2R R16, SRZ ;
        /*28e0*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*28f0*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2900*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2910*/                   LDC R44, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 269
        /*2920*/                   ULEA.HI UR5, UR4, UR4, URZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*2930*/                   ULOP3.LUT UR5, UR5, 0xfffffffe, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2940*/                   SHF.R.U32.HI R0, RZ, 0x4, R20 ;
        /*2950*/                   SGXT.U32 R0, R0, 0x1 ;
        /*2960*/                   LOP3.LUT R0, R0, UR5, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 273
        /*2970*/                   ISETP.GE.AND P0, PT, R0.reuse, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*2980*/                   LEA R6, P1, R0.reuse, UR6, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*2990*/                   LDCU UR6, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 277
        /*29a0*/                   LEA.HI.X.SX32 R7, R0, UR7, 0x3, P1 ;
        /*29b0*/              @!P0 LDG.E.64 R16, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 270
        /*29c0*/                   UIADD3 UR4, UPT, UPT, UR4, -UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*29d0*/                   SHF.R.U32.HI R2, RZ, 0x3, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*29e0*/                   IMAD.SHL.U32 R8, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*29f0*/                   USHF.L.U32 UR4, UR4, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2a00*/                   SGXT.U32 R2, R2, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 308
        /*2a10*/                   IMAD.WIDE R4, R0, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 272
        /*2a20*/                   LOP3.LUT R2, R2, UR4, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2a30*/                   LEA R3, P1, R4.reuse, UR8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2a40*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 50
        /*2a50*/                   LDCU.128 UR4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2a60*/                   LEA.HI.X R5, R4, UR9, R5, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2a70*/                   IMAD.SHL.U32 R4, R2.reuse, 0x80, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2a80*/                   LEA R18, P1, R2, R3, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 310
        /*2a90*/                   LOP3.LUT R3, R8, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2aa0*/                   CS2R R8, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 307
        /*2ab0*/                   LEA.HI.X.SX32 R4, R4, R5, 0x1, P1 ;
        /*2ac0*/                   LEA R18, P1, R3, R18, 0x1 ;
        /*2ad0*/                   LEA.HI.X R19, R3, R4, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2ae0*/                   CS2R R4, SRZ ;
        /*2af0*/              @!P0 LDG.E.128 R8, desc[UR10][R18.64] ;
        /*2b00*/              @!P0 LDG.E.128 R4, desc[UR10][R18.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2b10*/                   LOP3.LUT R21, R20, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*2b20*/                   LEA R12, P1, R21.reuse, UR6, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 275
        /*2b30*/                   IMAD.SHL.U32 R13, R21, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 303
        /*2b40*/                   LEA.HI.X R13, R13, UR7, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*2b50*/                   LDG.E.64 R12, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 50
        /*2b60*/                   LOP3.LUT R14, R20, 0xf, RZ, 0xc0, !PT ;
        /*2b70*/                   IMAD.SHL.U32 R15, R14, 0x2, RZ ;
        /*2b80*/                   LEA R23, P1, R16, UR4, 0x7 ;
        /*2b90*/                   LEA.HI.X R22, R16, UR5, R17, 0x7, P1 ;
        /*2ba0*/                   LEA R16, P1, R14, R23, 0x2 ;
        /*2bb0*/                   LEA.HI.X R17, R15, R22, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 51
        /*2bc0*/                   LDG.E R23, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 52
        /*2bd0*/                   LDG.E R22, desc[UR10][R16.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*2be0*/                   S2UR UR5, SR_CgaCtaId ;
        /*2bf0*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*2c00*/                   LOP3.LUT R40, R20, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*2c10*/                   IMAD.SHL.U32 R14, R14, 0x10, RZ ;
        /*2c20*/                   LOP3.LUT R48, R20.reuse, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*2c30*/                   IMAD.SHL.U32 R43, R20, 0x10, RZ ;
        /*2c40*/                   SHF.R.U32.HI R42, RZ, 0x1, R20 ;
        /*2c50*/                   ISETP.NE.U32.AND P1, PT, R40, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*2c60*/                   IMAD.SHL.U32 R45, R48, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*2c70*/                   SGXT.U32 R42, R42, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*2c80*/                   IMAD R48, R48, 0x20, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*2c90*/                   LOP3.LUT R43, R43, 0x10, RZ, 0xe2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2ca0*/                   PRMT R33, R9.reuse, 0x7632, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2cb0*/                   IMAD.U32 R25, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2cc0*/                   PRMT R35, R11.reuse, 0x7632, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2cd0*/                   IMAD.U32 R27, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2ce0*/                   PRMT R37, R5.reuse, 0x7632, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2cf0*/                   IMAD.U32 R29, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d00*/                   PRMT R39, R7.reuse, 0x7632, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d10*/                   IMAD.U32 R31, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d20*/                   PRMT R32, R8.reuse, 0x7632, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d30*/                   IMAD.U32 R24, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d40*/                   PRMT R34, R10.reuse, 0x7632, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d50*/                   IMAD.U32 R26, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d60*/                   PRMT R36, R4.reuse, 0x7632, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d70*/                   IMAD.U32 R28, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 309
        /*2d80*/                   PRMT R38, R6.reuse, 0x7632, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2d90*/                   IMAD.U32 R30, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2da0*/                   FMUL R5, R25, R25 ;
        /*2db0*/                   FMUL R7, R27, R27 ;
        /*2dc0*/                   FMUL R9, R29, R29 ;
        /*2dd0*/                   FMUL R11, R31, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2de0*/                   IMAD.U32 R33, R33, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2df0*/                   FFMA R4, R24, R24, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2e00*/                   IMAD.U32 R35, R35, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e10*/                   FFMA R15, R26, R26, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2e20*/                   IMAD.U32 R37, R37, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e30*/                   FFMA R8, R28, R28, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2e40*/                   IMAD.U32 R39, R39, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2e50*/                   FFMA R17, R30, R30, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2e60*/                   IMAD.U32 R32, R32, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2e70*/                   FMUL R5, R33, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2e80*/                   IMAD.U32 R34, R34, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2e90*/                   FMUL R7, R35, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2ea0*/                   IMAD.U32 R36, R36, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2eb0*/                   FMUL R9, R37, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 74
        /*2ec0*/                   IMAD.U32 R38, R38, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*2ed0*/                   FMUL R11, R39, R39 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ee0*/                   FFMA R5, R32, R32, R5 ;
        /*2ef0*/                   FFMA R6, R34, R34, R7 ;
        /*2f00*/                   FFMA R9, R36, R36, R9 ;
        /*2f10*/                   FFMA R10, R38, R38, R11 ;
        /*2f20*/                   FADD R4, R4, R15 ;
        /*2f30*/                   FADD R5, R5, R6 ;
        /*2f40*/                   FADD R17, R8, R17 ;
        /*2f50*/                   FADD R10, R9, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*2f60*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*2f70*/                   PRMT R8, R13, 0x7632, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2f80*/                   FADD R4, R4, R17 ;
        /*2f90*/                   FADD R5, R5, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*2fa0*/                   IMAD.U32 R13, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*2fb0*/                   IADD3 R46, PT, PT, R3, UR4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2fc0*/                   FADD R4, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*2fd0*/                   FADD R17, R13, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2fe0*/                   SHFL.BFLY PT, R5, R4, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2ff0*/                   FADD R5, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3000*/                   IMAD.U32 R4, R12.reuse, 0x10000, RZ ;
        /*3010*/                   PRMT R12, R12, 0x7632, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*3020*/                   SHFL.BFLY PT, R6, R5, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3030*/                   FADD R9, R4, 1 ;
        /*3040*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*3050*/                   FADD R16, R12, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3060*/                   STSM.16.M88 [R46], R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3070*/                   IMAD.U32 R12, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3080*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 305
        /*3090*/                   FADD R41, R12, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*30a0*/                   FADD R6, R5, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*30b0*/                   IMAD.SHL.U32 R5, R40, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*30c0*/                   LOP3.LUT R40, R42, R43, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*30d0*/                   LOP3.LUT R42, R48, R45, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*30e0*/                   SHFL.BFLY PT, R7, R6, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*30f0*/                   LOP3.LUT R50, R14, R5, RZ, 0x3c, !PT ;
        /*3100*/                   IADD3 R42, PT, PT, R42, UR4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*3110*/                   FADD R7, R6, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3120*/                   FFMA R44, R7, 0.0078125, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3130*/                   LDS.128 R4, [R3+UR4] ;
        /*3140*/                   NOP ;
        /*3150*/                   STSM.16.M88 [R46], R16 ;
        /*3160*/                   NOP ;
        /*3170*/                   LDS.128 R8, [R3+UR4] ;
        /*3180*/                   NOP ;
        /*3190*/                   STSM.16.M88 [R46], R17 ;
        /*31a0*/                   NOP ;
        /*31b0*/                   LDS.128 R12, [R3+UR4] ;
        /*31c0*/                   NOP ;
        /*31d0*/                   STSM.16.M88 [R46], R41 ;
        /*31e0*/                   NOP ;
        /*31f0*/                   LDS.128 R16, [R3+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 75
        /*3200*/                   MUFU.RSQ R44, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3210*/                   IMAD.SHL.U32 R41, R20, 0x80, RZ ;
        /*3220*/                   LOP3.LUT R41, R50, 0x300, R41, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 76
        /*3230*/                   FMUL R45, R32, R44.reuse ;
        /*3240*/                   FMUL R32, R27, R44.reuse ;
        /*3250*/                   FMUL R27, R28, R44.reuse ;
        /*3260*/                   FMUL R46, R35, R44.reuse ;
        /*3270*/                   FMUL R28, R31, R44.reuse ;
        /*3280*/                   FMUL R43, R24, R44.reuse ;
        /*3290*/                   FMUL R25, R25, R44.reuse ;
        /*32a0*/                   FMUL R33, R33, R44.reuse ;
        /*32b0*/                   FMUL R26, R26, R44.reuse ;
        /*32c0*/                   FMUL R34, R34, R44.reuse ;
        /*32d0*/                   FMUL R35, R36, R44.reuse ;
        /*32e0*/                   FMUL R29, R29, R44.reuse ;
        /*32f0*/                   FMUL R37, R37, R44.reuse ;
        /*3300*/                   FMUL R30, R30, R44.reuse ;
        /*3310*/                   FMUL R38, R38, R44.reuse ;
        /*3320*/                   FMUL R44, R39, R44 ;
        /*3330*/                   FMUL R27, R27, R6 ;
        /*3340*/                   FMUL R28, R28, R15 ;
        /*3350*/                   FMUL R4, R43, R4 ;
        /*3360*/                   FMUL R5, R26, R5 ;
        /*3370*/                   FMUL R45, R45, R8 ;
        /*3380*/                   FMUL R34, R34, R9 ;
        /*3390*/                   FMUL R25, R25, R12 ;
        /*33a0*/                   FMUL R32, R32, R13 ;
        /*33b0*/                   FMUL R6, R33, R16 ;
        /*33c0*/                   FMUL R15, R46, R17 ;
        /*33d0*/                   FMUL R7, R30, R7 ;
        /*33e0*/                   FMUL R10, R35, R10 ;
        /*33f0*/                   FMUL R38, R38, R11 ;
        /*3400*/                   FMUL R29, R29, R14 ;
        /*3410*/                   FMUL R8, R37, R18 ;
        /*3420*/                   FMUL R19, R44, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3430*/                   F2FP.BF16.F32.PACK_AB R12, R45, R4 ;
        /*3440*/                   F2FP.BF16.F32.PACK_AB R14, R34, R5 ;
        /*3450*/                   F2FP.BF16.F32.PACK_AB R13, R6, R25 ;
        /*3460*/                   F2FP.BF16.F32.PACK_AB R15, R15, R32 ;
        /*3470*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3480*/                   F2FP.BF16.F32.PACK_AB R16, R10, R27 ;
        /*3490*/                   F2FP.BF16.F32.PACK_AB R18, R38, R7 ;
        /*34a0*/                   F2FP.BF16.F32.PACK_AB R17, R8, R29 ;
        /*34b0*/                   F2FP.BF16.F32.PACK_AB R19, R19, R28 ;
        /*34c0*/                   LOP3.LUT R4, R41, 0x40, RZ, 0x3c, !PT ;
        /*34d0*/                   STSM.16.MT88.4 [R42], R12 ;
        /*34e0*/                   STSM.16.MT88.4 [R42+0x80], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 52
        /*34f0*/                   PRMT R48, R23, 0x7632, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3500*/                   SHF.R.S32.HI R13, RZ, 0x4, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 52
        /*3510*/                   PRMT R5, R22.reuse, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3520*/                   SEL R24, R23, R48, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3530*/                   SEL R8, R22, R5, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3540*/                   SEL R23, R48, R23, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3550*/                   SEL R26, R5, R22, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3560*/                   NOP ;
        /*3570*/                   LDS.128 R4, [R4+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3580*/                   LOP3.LUT R25, R24, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3590*/                   LOP3.LUT R27, R8, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*35a0*/                   LOP3.LUT R22, R40, 0x10, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*35b0*/                   LDS.128 R8, [R41+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*35c0*/                   LOP3.LUT R23, R23, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*35d0*/                   LOP3.LUT R29, R26, 0xffff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*35e0*/                   SHFL.IDX PT, R25, R25, R40, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*35f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3600*/                   LOP3.LUT P1, RZ, R20, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*3610*/                   SHF.R.S32.HI R20, RZ, 0x3, R20 ;
        /*3620*/                   SGXT R13, R13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3630*/                   SHFL.IDX PT, R27, R27, R40, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3640*/                   LOP3.LUT R19, R13, 0x81, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3650*/                   SHFL.IDX PT, R12, R23, R22, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3660*/                   SHFL.IDX PT, R14, R29, R22, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 67
        /*3670*/                   SEL R15, R25, R12, !P1 ;
        /*3680*/                   SEL R17, R12, R25, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*3690*/                   SEL R16, R27, R14, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 271
        /*36a0*/                   SGXT R12, R20, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*36b0*/                   PRMT R18, R16, 0x5410, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 71
        /*36c0*/                   SEL R14, R14, R27, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*36d0*/                   LOP3.LUT R12, R19, 0x102, R12, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*36e0*/                   HMUL2.BF16_V2 R13, R18.reuse, R4.H0_H0 ;
        /*36f0*/                   PRMT R19, R14, 0x5410, R17 ;
        /*3700*/                   HMUL2.BF16_V2 R18, R18, R5.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3710*/                   PRMT R4, R4, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3720*/                   HFMA2.BF16_V2 R20, R15.reuse.H0_H0, R8.H0_H0, -R13.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3730*/                   LOP3.LUT R12, R12, R3, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3740*/                   HFMA2.BF16_V2 R22, R15.H0_H0, R9.H0_H0, -R18.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3750*/                   HMUL2.BF16_V2 R15, R19.reuse, R6.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3760*/                   PRMT R6, R5, 0x7632, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3770*/                   HFMA2.BF16_V2 R18, R16.reuse.H0_H0, R9.H0_H0, R18.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3780*/                   PRMT R9, R9, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 77
        /*3790*/                   HMUL2.BF16_V2 R19, R19, R7.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*37a0*/                   PRMT R7, R6, 0x7632, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*37b0*/                   HFMA2.BF16_V2 R23, R16.H0_H0, R8.H0_H0, R13.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*37c0*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*37d0*/                   IMAD.U32 R9, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*37e0*/                   HFMA2.BF16_V2 R16, R17.H0_H0, R10.H0_H0, -R15.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*37f0*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3800*/                   HFMA2.BF16_V2 R17, R17.H0_H0, R11.reuse.H0_H0, -R19.H0_H0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3810*/                   IMAD.U32 R13, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3820*/                   HFMA2.BF16_V2 R24, R14.reuse.H0_H0, R10.H0_H0, R15.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3830*/                   PRMT R10, R10, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3840*/                   HFMA2.BF16_V2 R19, R14.H0_H0, R11.H0_H0, R19.H1_H1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3850*/                   PRMT R14, R11, 0x7632, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3860*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3870*/                   PRMT R7, R7, 0x7632, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3880*/                   IMAD.U32 R5, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3890*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R11, R6, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*38a0*/                   IMAD.U32 R10, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*38b0*/                   PRMT R4, R20, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*38c0*/                   IMAD.U32 R15, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*38d0*/                   PRMT R6, R23, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*38e0*/                   IMAD.U32 R14, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*38f0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R8, R5, R8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3900*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3910*/                   PRMT R5, R22, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3920*/                   IMAD.U32 R9, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3930*/                   PRMT R7, R18, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3940*/                   STS.U8 [R21+UR4+0x40], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3950*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R13, R13, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3960*/                   IMAD.U32 R10, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3970*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R6, R9, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3980*/                   IMAD.U32 R7, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3990*/                   PRMT R4, R16, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*39a0*/                   PRMT R5, R24, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*39b0*/                   STS.U8 [R21+UR4], R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*39c0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R7, R7, R10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*39d0*/                   IMAD.U32 R9, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*39e0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R14, R15, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*39f0*/                   IMAD.U32 R10, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3a00*/                   PRMT R15, R8, 0x9910, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 81
        /*3a10*/                   PRMT R4, R17, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3a20*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R9, R10, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3a30*/                   IMAD.MOV.U32 R10, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 82
        /*3a40*/                   PRMT R5, R19, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 319
        /*3a50*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3a60*/                   PRMT R15, R6, 0x9910, RZ ;
        /*3a70*/                   SHF.R.S32.HI R10, RZ, 0x8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 320
        /*3a80*/                   IMAD.U32 R5, R5, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3a90*/                   PRMT R16, R7, 0x9910, RZ ;
        /*3aa0*/                   IMAD.MOV.U32 R8, RZ, RZ, R15 ;
        /*3ab0*/                   PRMT R15, R11, 0x9910, RZ ;
        /*3ac0*/                   STS.U8 [R21+UR4+0x60], R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 321
        /*3ad0*/                   F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R4, R5, R4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3ae0*/                   IMAD.MOV.U32 R5, RZ, RZ, R16 ;
        /*3af0*/                   SHF.R.S32.HI R8, RZ, 0x8, R8 ;
        /*3b00*/                   LOP3.LUT R16, R21, 0x102, RZ, 0x3c, !PT ;
        /*3b10*/                   SHF.R.S32.HI R5, RZ, 0x8, R5 ;
        /*3b20*/                   STS.U8 [R21+UR4+0x20], R8 ;
        /*3b30*/                   PRMT R17, R9, 0x9910, RZ ;
        /*3b40*/                   PRMT R10, R13, 0x9910, RZ ;
        /*3b50*/                   STS.U8 [R16+UR4], R7 ;
        /*3b60*/                   SHF.R.S32.HI R15, RZ, 0x8, R15 ;
        /*3b70*/                   LOP3.LUT R6, R21.reuse, 0x81, RZ, 0x3c, !PT ;
        /*3b80*/                   STS.U8 [R16+UR4+0x20], R5 ;
        /*3b90*/                   SHF.R.S32.HI R17, RZ, 0x8, R17 ;
        /*3ba0*/                   IMAD.MOV.U32 R8, RZ, RZ, R10 ;
        /*3bb0*/                   PRMT R10, R14, 0x9910, RZ ;
        /*3bc0*/                   STS.U8 [R16+UR4+0x40], R11 ;
        /*3bd0*/                   LOP3.LUT R21, R21, 0x183, RZ, 0x3c, !PT ;
        /*3be0*/                   PRMT R7, R4, 0x9910, RZ ;
        /*3bf0*/                   STS.U8 [R16+UR4+0x60], R15 ;
        /*3c00*/                   SHF.R.S32.HI R10, RZ, 0x8, R10 ;
        /*3c10*/                   SHF.R.S32.HI R5, RZ, 0x8, R8 ;
        /*3c20*/                   IMAD.MOV.U32 R8, RZ, RZ, R7 ;
        /*3c30*/                   STS.U8 [R6+UR4], R9 ;
        /*3c40*/                   LOP3.LUT R7, R12.reuse, 0x2, RZ, 0x3c, !PT ;
        /*3c50*/                   LOP3.LUT R11, R12, 0x3, RZ, 0x3c, !PT ;
        /*3c60*/                   STS.U8 [R6+UR4+0x20], R17 ;
        /*3c70*/                   SHF.R.S32.HI R8, RZ, 0x8, R8 ;
        /*3c80*/                   STS.U8 [R6+UR4+0x40], R13 ;
        /*3c90*/                   LOP3.LUT R9, R12, 0x1, RZ, 0x3c, !PT ;
        /*3ca0*/                   STS.U8 [R6+UR4+0x60], R5 ;
        /*3cb0*/                   STS.U8 [R21+UR4], R4 ;
        /*3cc0*/                   STS.U8 [R21+UR4+0x20], R8 ;
        /*3cd0*/                   STS.U8 [R21+UR4+0x40], R14 ;
        /*3ce0*/                   STS.U8 [R21+UR4+0x60], R10 ;
        /*3cf0*/                   NOP ;
        /*3d00*/                   LDS.U8 R6, [R11+UR4] ;
        /*3d10*/                   LDS.U8 R16, [R11+UR4+0x4] ;
        /*3d20*/                   LDS.U8 R18, [R11+UR4+0x8] ;
        /*3d30*/                   LDS.U8 R20, [R11+UR4+0xc] ;
        /*3d40*/                   LDS.U8 R13, [R7+UR4] ;
        /*3d50*/                   LDS.U8 R8, [R9+UR4] ;
        /*3d60*/                   LDS.U8 R15, [R12+UR4] ;
        /*3d70*/                   LDS.U8 R17, [R7+UR4+0x4] ;
        /*3d80*/                   LDS.U8 R21, [R7+UR4+0x8] ;
        /*3d90*/                   LDS.U8 R25, [R7+UR4+0xc] ;
        /*3da0*/                   LDS.U8 R10, [R9+UR4+0x4] ;
        /*3db0*/                   LDS.U8 R19, [R12+UR4+0x4] ;
        /*3dc0*/                   LDS.U8 R14, [R9+UR4+0x8] ;
        /*3dd0*/                   LDS.U8 R23, [R12+UR4+0x8] ;
        /*3de0*/                   LDS.U8 R11, [R9+UR4+0xc] ;
        /*3df0*/                   PRMT R6, R13, 0x3340, R6 ;
        /*3e00*/                   LDS.U8 R22, [R12+UR4+0xc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3e10*/                   LDCU.128 UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3e20*/                   PRMT R15, R15, 0x3340, R8 ;
        /*3e30*/                   PRMT R18, R21, 0x3340, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3e40*/                   IMAD.WIDE R4, R0, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 318
        /*3e50*/                   IMAD R7, R2, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3e60*/                   PRMT R10, R19, 0x3340, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3e70*/                   IADD3 R2, P1, P2, R7, UR4, R4 ;
        /*3e80*/                   SHF.R.S32.HI R7, RZ, 0x1f, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3e90*/                   PRMT R23, R23, 0x3340, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3ea0*/                   IADD3.X R0, PT, PT, R7, UR5, R5, P1, P2 ;
        /*3eb0*/                   IADD3 R2, P1, PT, R3, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3ec0*/                   PRMT R5, R17, 0x3340, R16 ;
        /*3ed0*/                   PRMT R7, R25, 0x3340, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 316
        /*3ee0*/                   IMAD.X R3, RZ, RZ, R0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 315
        /*3ef0*/                   PRMT R22, R22, 0x3340, R11 ;
        /*3f00*/                   PRMT R4, R15, 0x5410, R6 ;
        /*3f10*/                   PRMT R5, R10, 0x5410, R5 ;
        /*3f20*/                   PRMT R6, R23, 0x5410, R18 ;
        /*3f30*/                   PRMT R7, R22, 0x5410, R7 ;
        /*3f40*/               @P0 EXIT ;
        /*3f50*/                   STG.E.128 desc[UR10][R2.64], R4 ;
	// Compressor work CTA looks up its request and group; inactive metadata entries return.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 324
        /*3f60*/                   EXIT ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 192
        /*3f70*/                   UIADD3 UR6, UPT, UPT, -UR4, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*3f80*/                   LDCU.64 UR14, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*3f90*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*3fa0*/                   LDC.64 R24, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*3fb0*/                   UIMAD.WIDE UR4, UR6, 0x38e38e39, URZ ;
        /*3fc0*/                   USHF.R.U32.HI UR4, URZ, 0x1f, UR5 ;
	// Reduce the squared input and compute reciprocal RMS. Preserve BF16 rounding on the rotated inputs.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*3fd0*/                   LDC R28, c[0x0][0x460] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 193
        /*3fe0*/                   ULEA.HI.SX32 UR7, UR5, UR4, 0x1e ;
        /*3ff0*/                   USHF.R.S32.HI UR8, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4000*/                   USHF.L.U32 UR9, UR7, 0x3, URZ ;
        /*4010*/                   USHF.L.U64.HI UR12, UR7, 0x3, UR8 ;
        /*4020*/                   UIADD3 UR4, UP0, UPT, UR9, UR14, URZ ;
        /*4030*/                   UIADD3.X UR5, UPT, UPT, UR12, UR15, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4040*/                   IMAD.U32 R18, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4050*/                   LDCU.64 UR14, c[0x0][0x440] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4060*/                   IMAD.U32 R19, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*4070*/                   LDCU UR4, c[0x0][0x448] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4080*/                   LDG.E.64 R18, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 194
        /*4090*/                   UIMAD UR6, UR7, -0x12, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*40a0*/                   LOP3.LUT R0, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 199
        /*40b0*/                   UISETP.GE.AND UP0, UPT, UR6, 0x10, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 196
        /*40c0*/                   IMAD.SHL.U32 R2, R0, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*40d0*/                   UIMAD.WIDE UR4, UR7, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*40e0*/                   @!UP0 USHF.L.U32 UR16, UR6, 0x9, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 198
        /*40f0*/                   ULEA UR14, UP1, UR4, UR14, 0x1 ;
        /*4100*/                   ULEA.HI.X UR15, UR4, UR15, UR5, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 202
        /*4110*/                   @UP0 USHF.L.U32 UR4, UR6, 0x8, URZ ;
        /*4120*/                   @UP0 ULEA UR5, UP1, UR6, UR14, 0x9 ;
        /*4130*/                   @UP0 ULEA.HI.X UR13, UR4, UR15, URZ, 0x1, UP1 ;
        /*4140*/                   @UP0 UIADD3 UR4, UP1, UPT, UR5, 0x2000, URZ ;
        /*4150*/                   @UP0 UIADD3.X UR5, UPT, UPT, URZ, UR13, URZ, UP1, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 205
        /*4160*/                   @!UP0 ULEA UR4, UP1, UR6, UR14, 0xa ;
        /*4170*/                   @!UP0 ULEA.HI.X.SX32 UR5, UR16, UR15, 0x1, UP1 ;
        /*4180*/                   IMAD.U32 R20, RZ, RZ, UR4 ;
        /*4190*/                   IMAD.U32 R21, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 223
        /*41a0*/                   IMAD.WIDE.U32 R4, R2, 0x2, R20.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 199
        /*41b0*/                   UISETP.GT.AND UP1, UPT, UR6, 0xf, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*41c0*/                   LDCU.64 UR4, c[0x0][0x458] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*41d0*/                   LDG.E.128 R12, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*41e0*/                   @!UP1 LDCU UR4, c[0x0][0x450] ;
        /*41f0*/                   @!UP1 LDCU UR5, c[0x0][0x454] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 226
        /*4200*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4210*/                   LDG.E.U16 R29, desc[UR10][R20.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4220*/                   LDG.E.U16 R27, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 201
        /*4230*/                   IMAD.U32 R6, RZ, RZ, UR4 ;
        /*4240*/                   IMAD.U32 R7, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 208
        /*4250*/                   IMAD.WIDE.U32 R16, R0, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4260*/                   LDG.E.U16 R23, desc[UR10][R16.64+0x40] ;
	// Read full RMSNorm weights and reload rotated halves under the rotary layout. Main source values are likewise loaded twice at lines 223–227.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 207
        /*4270*/                   IMAD.WIDE.U32 R8, R2, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4280*/                   LDG.E.U16 R22, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4290*/                   LDG.E.128 R8, desc[UR10][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 219
        /*42a0*/                   LEA R6, P0, R18, R24, 0x7 ;
        /*42b0*/                   LEA.HI.X R7, R18, R25, R19, 0x7, P0 ;
        /*42c0*/                   IMAD.WIDE.U32 R18, R0, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*42d0*/                   LDG.E.U16 R3, desc[UR10][R18.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*42e0*/                   LDG.E.U16 R7, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*42f0*/                   PRMT R6, R12.reuse, 0x7632, R6 ;
        /*4300*/                   IMAD.U32 R16, R12, 0x10000, RZ ;
        /*4310*/                   PRMT R12, R13.reuse, 0x7632, R12 ;
        /*4320*/                   IMAD.U32 R17, R13, 0x10000, RZ ;
        /*4330*/                   PRMT R13, R14.reuse, 0x7632, R13 ;
        /*4340*/                   IMAD.U32 R20, R14, 0x10000, RZ ;
        /*4350*/                   PRMT R14, R15.reuse, 0x7632, R14 ;
        /*4360*/                   IMAD.U32 R15, R15, 0x10000, RZ ;
        /*4370*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*4380*/                   IMAD.U32 R14, R14, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4390*/                   FMUL R19, R17, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*43a0*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*43b0*/                   FMUL R25, R15, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*43c0*/                   IMAD.U32 R13, R13, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*43d0*/                   FMUL R21, R12, R12 ;
        /*43e0*/                   FMUL R18, R14, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*43f0*/                   FFMA R19, R16, R16, R19 ;
        /*4400*/                   FFMA R24, R20, R20, R25 ;
        /*4410*/                   FFMA R21, R6, R6, R21 ;
        /*4420*/                   FFMA R18, R13, R13, R18 ;
        /*4430*/                   FADD R19, R19, R24 ;
        /*4440*/                   FADD R18, R21, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4450*/                   FADD R18, R19, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4460*/                   SHFL.BFLY PT, R19, R18, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4470*/                   FADD R19, R18, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4480*/                   SHFL.BFLY PT, R24, R19, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4490*/                   FADD R24, R19, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*44a0*/                   SHFL.BFLY PT, R21, R24, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*44b0*/                   FADD R21, R24, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*44c0*/                   SHFL.BFLY PT, R26, R21, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*44d0*/                   FADD R26, R21, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*44e0*/                   SHFL.BFLY PT, R25, R26, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*44f0*/                   FADD R25, R26, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 224
        /*4500*/                   FFMA R25, R25, 0.00390625, R28 ;
        /*4510*/                   MUFU.RSQ R25, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4520*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4530*/                   IMAD.U32 R30, R29, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 210
        /*4540*/                   FADD R23, R23, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*4550*/                   IMAD.U32 R22, R22, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 227
        /*4560*/                   IMAD.U32 R28, R27, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4570*/                   FMUL R30, R25, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4580*/                   FMUL R24, R12, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4590*/                   FMUL R23, R23, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*45a0*/                   IMAD.U32 R12, R8.reuse, 0x10000, RZ ;
        /*45b0*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*45c0*/                   FMUL R18, R17, R25.reuse ;
        /*45d0*/                   FMUL R27, R13, R25.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*45e0*/                   F2F.BF16.F32 R23, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 209
        /*45f0*/                   FADD R22, R22, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4600*/                   FMUL R19, R16, R25.reuse ;
        /*4610*/                   FMUL R21, R6, R25.reuse ;
        /*4620*/                   FMUL R17, R20, R25.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*4630*/                   FMUL R13, R25, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4640*/                   FMUL R29, R15, R25.reuse ;
        /*4650*/                   FMUL R25, R14, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4660*/                   IMAD.U32 R14, R10.reuse, 0x10000, RZ ;
        /*4670*/                   PRMT R10, R10, 0x7632, R10 ;
        /*4680*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
        /*4690*/                   FADD R12, R12, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*46a0*/                   FMUL R22, R22, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*46b0*/                   IMAD.U32 R13, R9.reuse, 0x10000, RZ ;
        /*46c0*/                   PRMT R9, R9, 0x7632, R9 ;
        /*46d0*/                   FADD R16, R8, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*46e0*/                   FMUL R8, R12, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*46f0*/                   PRMT R6, R11.reuse, 0x7632, R6 ;
        /*4700*/                   IMAD.U32 R10, R10, 0x10000, RZ ;
        /*4710*/                   FADD R12, R14, 1 ;
        /*4720*/                   IMAD.U32 R15, R11, 0x10000, RZ ;
        /*4730*/                   FADD R13, R13, 1 ;
        /*4740*/                   IMAD.U32 R11, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4750*/                   FMUL R9, R16, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4760*/                   FADD R14, R10, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4770*/                   FMUL R12, R12, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*4780*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 229
        /*4790*/                   IMAD.U32 R23, R23, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*47a0*/                   FMUL R10, R13, R18 ;
        /*47b0*/                   FMUL R13, R14, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 228
        /*47c0*/                   F2FP.BF16.F32.PACK_AB R22, RZ, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 211
        /*47d0*/                   FADD R11, R11, 1 ;
        /*47e0*/                   FADD R14, R15, 1 ;
        /*47f0*/                   FADD R6, R6, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4800*/                   FMUL R11, R11, R24 ;
        /*4810*/                   FMUL R14, R14, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 221
        /*4820*/                   IMAD.U32 R17, R3, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 220
        /*4830*/                   IMAD.U32 R16, R7, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*4840*/                   FMUL R18, R17, R23.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*4850*/                   FMUL R16, R16, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 225
        /*4860*/                   FMUL R15, R6, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 230
        /*4870*/                   FHFMA.BF16 R26, R7, R22, -R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 231
        /*4880*/                   FHFMA.BF16 R27, R3, R22, R16 ;
        /*4890*/                   BRA.U !UP0, `(.L_x_4) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 233
        /*48a0*/                   LDCU.64 UR4, c[0x0][0x490] ;
        /*48b0*/                   UIADD3 UR4, UP0, UPT, UR9, UR4, URZ ;
        /*48c0*/                   UIADD3.X UR5, UPT, UPT, UR12, UR5, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*48d0*/                   IMAD.U32 R16, RZ, RZ, UR4 ;
        /*48e0*/                   IMAD.U32 R17, RZ, RZ, UR5 ;
        /*48f0*/                   LDG.E.64 R16, desc[UR10][R16.64] ;
        /*4900*/                   ISETP.GE.AND P0, PT, R17, RZ, PT ;
        /*4910*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 245
        /*4920*/                   LDG.E.128 R4, desc[UR10][R4.64+0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4930*/                   IMAD.WIDE.U32 R18, R17, -0xf0f0f0f, RZ ;
        /*4940*/                   LDCU.64 UR8, c[0x0][0x480] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4950*/                   LDC.64 R24, c[0x0][0x478] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4960*/                   F2FP.BF16.F32.PACK_AB R8, R9, R8 ;
        /*4970*/                   UIADD3 UR6, UPT, UPT, UR6, -0x10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4980*/                   IMAD.WIDE.U32 R20, P0, R16.reuse, -0xf0f0f10, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4990*/                   F2FP.BF16.F32.PACK_AB R9, R11, R10 ;
        /*49a0*/                   F2FP.BF16.F32.PACK_AB R10, R13, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*49b0*/                   IMAD.WIDE.U32 R18, R16, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*49c0*/                   F2FP.BF16.F32.PACK_AB R11, R15, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*49d0*/                   IMAD.X R23, RZ, RZ, RZ, P0 ;
        /*49e0*/                   IADD3 RZ, P0, PT, R19, R20, RZ ;
        /*49f0*/                   IMAD.MOV.U32 R22, RZ, RZ, R21 ;
        /*4a00*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR8 ;
        /*4a10*/                   IMAD.WIDE.U32.X R18, R17, -0xf0f0f10, R22, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4a20*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*4a30*/                   LDC R22, c[0x0][0x488] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4a40*/                   SHF.R.U64 R21, R18, 0xa, R19.reuse ;
        /*4a50*/                   SHF.R.U32.HI R20, RZ, 0xa, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4a60*/                   IMAD.WIDE.U32 R18, R21, -0x440, R16 ;
        /*4a70*/                   IMAD R3, R20.reuse, -0x440, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4a80*/                   IMAD R20, R20, UR8, RZ ;
        /*4a90*/                   IMAD.WIDE.U32 R16, R21, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4aa0*/                   IADD3 R3, PT, PT, R19, -R21, R3 ;
        /*4ab0*/                   IMAD R19, R3, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4ac0*/                   IMAD R3, R21, UR4, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4ad0*/                   LEA R21, P0, R16, R24, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4ae0*/                   IMAD R23, R18.reuse, UR5, R19 ;
        /*4af0*/                   IMAD.WIDE.U32 R18, R18, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 237
        /*4b00*/                   IMAD.IADD R17, R17, 0x1, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4b10*/                   LEA R20, P1, R18, R21, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 239
        /*4b20*/                   IMAD R3, R22, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4b30*/                   LEA.HI.X R21, R16, R25, R17, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 238
        /*4b40*/                   IMAD.IADD R16, R19, 0x1, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4b50*/                   LEA R17, P2, R3, R20, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4b60*/                   ISETP.GT.U32.AND P0, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4b70*/                   LEA.HI.X R18, R18, R21, R16, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4b80*/                   LEA R2, P1, R2, R17.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4b90*/                   LEA R16, P3, R0, R17, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 236
        /*4ba0*/                   LEA.HI.X.SX32 R17, R3, R18, 0x1, P2 ;
        /*4bb0*/                   F2FP.BF16.F32.PACK_AB R0, R27, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4bc0*/                   IMAD.X R3, RZ, RZ, R17.reuse, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4bd0*/                   PRMT R12, R0, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4be0*/                   IMAD.X R17, RZ, RZ, R17, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4bf0*/               @P0 STG.E.128 desc[UR10][R2.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4c00*/                   STG.E.U16 desc[UR10][R16.64], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4c10*/                   STG.E.U16 desc[UR10][R16.64+0x40], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 255
        /*4c20*/                   STG.E.128 desc[UR10][R2.64+0x200], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 234
        /*4c30*/                   EXIT ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*4c40*/                   LDCU.64 UR12, c[0x0][0x468] ;
        /*4c50*/                   IMAD.SHL.U32 R17, R2, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4c60*/                   ISETP.GT.U32.AND P2, PT, R0, 0x7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*4c70*/                   USHF.L.U32 UR9, UR6, 0x8, URZ ;
        /*4c80*/                   F2FP.BF16.F32.PACK_AB R26, R27, R26 ;
        /*4c90*/                   UIMAD.WIDE UR4, UR6, 0x100, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4ca0*/                   F2FP.BF16.F32.PACK_AB R20, R9, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*4cb0*/                   ULEA UR6, UP0, UR7, UR9, 0xc ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4cc0*/                   F2FP.BF16.F32.PACK_AB R21, R11, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*4cd0*/                   LDC.64 R8, c[0x0][0x470] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4ce0*/                   F2FP.BF16.F32.PACK_AB R22, R13, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 257
        /*4cf0*/                   ULEA.HI.X UR5, UR7, UR5, UR8, 0xc, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4d00*/                   F2FP.BF16.F32.PACK_AB R23, R15, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 259
        /*4d10*/                   USHF.L.U32 UR7, UR6, 0x1, URZ ;
        /*4d20*/                   USHF.L.U64.HI UR6, UR6, 0x1, UR5 ;
        /*4d30*/                   UIADD3 UR4, UP0, UPT, UR7, UR12, URZ ;
        /*4d40*/                   UIADD3.X UR5, UPT, UPT, UR6, UR13, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4d50*/                   IADD3 R6, P0, PT, R17, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4d60*/                   LEA R2, P1, R0, UR4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4d70*/                   PRMT R0, R26, 0x7632, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4d80*/                   IMAD.X R7, RZ, RZ, UR5, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4d90*/                   IMAD.X R3, RZ, RZ, UR5, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 104
        /*4da0*/               @P2 STG.E.128 desc[UR10][R6.64], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 105
        /*4db0*/                   STG.E.U16 desc[UR10][R2.64], R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 106
        /*4dc0*/                   STG.E.U16 desc[UR10][R2.64+0x40], R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 264
        /*4dd0*/                   LDG.E.128 R12, desc[UR10][R4.64+0x200] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 261
        /*4de0*/                   IADD3 R8, P0, P1, R17, UR7, R8 ;
        /*4df0*/                   IADD3.X R9, PT, PT, RZ, UR6, R9, P0, P1 ;
        /*4e00*/                   STG.E.128 desc[UR10][R8.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py", line 262
        /*4e10*/                   EXIT ;
.L_x_5:
        /*4e20*/                   BRA `(.L_x_5);
        /*4e30*/                   NOP;
        /*4e40*/                   NOP;
        /*4e50*/                   NOP;
        /*4e60*/                   NOP;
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
