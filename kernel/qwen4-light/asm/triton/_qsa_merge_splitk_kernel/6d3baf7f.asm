// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_merge_splitk_kernel/6d3baf7f.ptx
// PTX SHA-256 36c8cac208e9b5f18aa8cfb3938a8041ac28b5641887d218538e45f9b344934c
// Resources are 56 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Triton reserves 0 dynamic shared bytes/CTA at launch.
// Combines FP32 split partials using softmax weights computed from their log2 normalizers, then rounds the merged value and applies the output gate.
//
// Source phases
//   L334  One CTA per output token and query head, with splits laid out as a reduction axis.
//   L342  Read split log-normalizers, subtract the maximum, and compute normalized relative weights.
//   L352  Read every statically configured partial vector, including splits with zero weight. The 64-split archived path spills with this full-tile reduction.
//   L359  Reduce weighted outputs over splits and divide by the summed weights.
//   L361  Preserve the unfused path's BF16 rounding before multiplying by the sigmoid gate and storing.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._qsa_merge_splitk_kernel --------------------------
	.section	.text._qsa_merge_splitk_kernel,"ax",@progbits
	.align	128
        .global         _qsa_merge_splitk_kernel
        .type           _qsa_merge_splitk_kernel,@function
        .size           _qsa_merge_splitk_kernel,(.L_x_1 - _qsa_merge_splitk_kernel)
        .other          _qsa_merge_splitk_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_merge_splitk_kernel:
.text._qsa_merge_splitk_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 318
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*0010*/                   S2R R3, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0020*/                   LDC R0, c[0x0][0x3b0] ;
        /*0030*/                   HFMA2 R33, -RZ, RZ, 0, 0 ;
        /*0040*/                   LDCU.64 UR4, c[0x0][0x358] ;
	// One CTA per output token and query head, with splits laid out as a reduction axis.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 334
        /*0050*/                   S2R R32, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 340
        /*0060*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0070*/                   LDCU.128 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 335
        /*0080*/                   S2R R2, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0090*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*00a0*/                   LDCU.128 UR12, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*00b0*/                   LDC.64 R20, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00c0*/                   SHF.R.S32.HI R35, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*00d0*/                   LOP3.LUT R7, R3, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00e0*/                   IMAD.WIDE.U32 R4, R7, R0, R32 ;
        /*00f0*/                   IMAD R7, R35, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0100*/                   LEA R6, P0, R4, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0110*/                   IADD3 R5, PT, PT, R5, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0120*/                   LEA.HI.X R7, R4, R11, R5, 0x6, P0 ;
        /*0130*/                   IMAD.WIDE.U32 R4, R2, 0x4, R6 ;
	// Read split log-normalizers, subtract the maximum, and compute normalized relative weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0140*/                   LDG.E R9, desc[UR4][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0150*/                   IADD3 R6, P0, PT, R32, R0, RZ ;
        /*0160*/                   IADD3.X R7, PT, PT, RZ, R35, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0170*/                   LEA R12, P0, R6, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0180*/                   IMAD.WIDE R44, R0, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0190*/                   LEA.HI.X R13, R6, R11, R7, 0x6, P0 ;
        /*01a0*/                   LEA R18, P1, R44, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*01b0*/                   IMAD.WIDE R36, R0, 0x2, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*01c0*/                   LEA.HI.X R19, R44, R11, R45, 0x6, P1 ;
        /*01d0*/                   IMAD.WIDE.U32 R12, R2, 0x4, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*01e0*/                   IADD3 R5, P0, PT, R36.reuse, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*01f0*/                   LEA R22, P1, R36, R10.reuse, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0200*/                   IADD3.X R6, PT, PT, R37, R35, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0210*/                   LDG.E R13, desc[UR4][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0220*/                   LEA R4, P2, R5.reuse, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0230*/                   IADD3 R14, P0, PT, R5, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0240*/                   LEA.HI.X R5, R5, R11.reuse, R6, 0x6, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0250*/                   IADD3.X R15, PT, PT, R35, R6, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0260*/                   LEA R6, P0, R14, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0270*/                   IMAD.WIDE R50, R0, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0280*/                   LEA.HI.X R23, R36, R11, R37, 0x6, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0290*/                   LEA R42, P1, R32, R2, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*02a0*/                   IMAD.WIDE.U32 R22, R2, 0x4, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*02b0*/                   LEA.HI.X R43, R32, RZ, RZ, 0x4, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*02c0*/                   LDG.E R31, desc[UR4][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*02d0*/                   IMAD.WIDE.U32 R18, R2, 0x4, R18 ;
        /*02e0*/                   IMAD.WIDE.U32 R16, R2, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*02f0*/                   LDG.E R27, desc[UR4][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*0300*/                   SHF.L.U32 R3, R3, 0x2, RZ ;
        /*0310*/                   LOP3.LUT R3, R3, 0xfc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0320*/                   LDG.E R17, desc[UR4][R16.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0330*/                   SHFL.BFLY PT, R8, R9, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0340*/                   FMNMX R8, R9, R8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0350*/                   SHFL.BFLY PT, R7, R8, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0360*/                   FMNMX R8, R8, R7, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0370*/                   LEA.HI.X R7, R14, R11, R15, 0x6, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0380*/                   SHFL.BFLY PT, R15, R8, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0390*/                   LEA R24, P0, R50, R10, 0x6 ;
        /*03a0*/                   LEA.HI.X R25, R50.reuse, R11, R51, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*03b0*/                   IADD3 R29, P0, PT, R50, R0, RZ ;
        /*03c0*/                   IADD3.X R12, PT, PT, R51, R35, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*03d0*/                   LEA R22, P1, R29.reuse, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*03e0*/                   IADD3 R33, P0, PT, R29.reuse, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*03f0*/                   LEA.HI.X R23, R29, R11, R12, 0x6, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0400*/                   IADD3.X R12, PT, PT, R35, R12, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0410*/                   LEA R14, P1, R33, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0420*/                   IADD3 R29, P0, PT, R33.reuse, R0, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0430*/                   FMNMX R8, R8, R15, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0440*/                   IMAD.WIDE.U32 R4, R2, 0x4, R6 ;
        /*0450*/                   LEA.HI.X R15, R33, R11, R12, 0x6, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0460*/                   IADD3.X R12, PT, PT, R35, R12, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0470*/                   IMAD.WIDE R6, R0, 0x10, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0480*/                   LEA R28, P1, R29.reuse, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0490*/                   LDG.E R19, desc[UR4][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*04a0*/                   IADD3 R39, P0, PT, R29, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*04b0*/                   LEA.HI.X R29, R29, R11.reuse, R12, 0x6, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*04c0*/                   IADD3.X R12, PT, PT, R35, R12, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*04d0*/                   LEA R38, P1, R39.reuse, R10, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*04e0*/                   IADD3 R41, P0, PT, R39.reuse, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*04f0*/                   LEA R4, P2, R6, R20, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0500*/                   LEA.HI.X R39, R39, R11, R12, 0x6, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0510*/                   LEA.HI.X R5, R6, R21, R7, 0xa, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0520*/                   IADD3.X R12, PT, PT, R35, R12, RZ, P0, !PT ;
        /*0530*/                   IADD3 R6, P0, PT, R41, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0540*/                   IMAD.WIDE.U32 R4, R3, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0550*/                   IADD3.X R7, PT, PT, R35, R12, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0560*/                   LEA R46, P0, R6, R10, 0x6 ;
        /*0570*/                   LEA.HI.X R47, R6, R11, R7, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0580*/                   LDG.E.128 R4, desc[UR4][R4.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0590*/                   SHFL.BFLY PT, R33, R8, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*05a0*/                   LEA R48, P0, R32, R10, 0x6 ;
        /*05b0*/                   LEA.HI.X R49, R32, R11, RZ, 0x6, P0 ;
        /*05c0*/                   LEA R34, P1, R41, R10, 0x6 ;
        /*05d0*/                   IMAD.WIDE.U32 R48, R2, 0x4, R48 ;
        /*05e0*/                   LEA.HI.X R35, R41, R11, R12, 0x6, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*05f0*/                   FMNMX R8, R8, R33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 348
        /*0600*/                   FSETP.NE.AND P2, PT, R8, -INF , PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0610*/                   FADD R13, R13, -R8 ;
        /*0620*/                   FSEL R12, R13, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0630*/                   LDG.E R13, desc[UR4][R48.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0640*/                   MUFU.EX2 R10, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0650*/                   LEA R52, P0, R42, R20, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0660*/                   IMAD.WIDE.U32 R14, R2, 0x4, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0670*/                   LEA.HI.X R53, R42, R21, R43, 0xa, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0680*/                   LDG.E R11, desc[UR4][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0690*/                   IMAD.WIDE.U32 R52, R3, 0x4, R52 ;
	// Reduce weighted outputs over splits and divide by the summed weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*06a0*/                   FMUL R15, R10.reuse, R4 ;
        /*06b0*/                   FMUL R41, R10.reuse, R5 ;
        /*06c0*/                   FMUL R33, R10.reuse, R6 ;
        /*06d0*/                   FMUL R10, R10, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*06e0*/                   LDG.E.128 R4, desc[UR4][R52.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*06f0*/                   FADD R13, R13, -R8 ;
        /*0700*/                   FSEL R16, R13, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0710*/                   LEA R13, P0, R44, R2, 0x4 ;
        /*0720*/                   LEA.HI.X R44, R44, RZ, R45, 0x4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0730*/                   MUFU.EX2 R16, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0740*/                   LEA R12, P0, R13, R20, 0xa ;
        /*0750*/                   LEA.HI.X R13, R13, R21, R44, 0xa, P0 ;
        /*0760*/                   IMAD.WIDE.U32 R12, R3, 0x4, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0770*/                   FFMA R4, R16, R4, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0780*/                   LDG.E.128 R12, desc[UR4][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0790*/                   IMAD.WIDE R48, R0, 0x80, R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*07a0*/                   FFMA R7, R16, R7, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*07b0*/                   FADD R10, R27, -R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*07c0*/                   LDG.E R27, desc[UR4][R48.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*07d0*/                   IMAD.WIDE.U32 R24, R2, 0x4, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*07e0*/                   FFMA R5, R16.reuse, R5, R41 ;
        /*07f0*/                   FFMA R6, R16, R6, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0800*/                   FSEL R16, R10, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0810*/                   IMAD.WIDE R42, R0, 0x20, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0820*/                   LDG.E R25, desc[UR4][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0830*/                   LEA R52, P0, R42.reuse, R20, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0840*/                   MUFU.EX2 R24, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0850*/                   LEA.HI.X R53, R42, R21, R43, 0xa, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0860*/                   IMAD.WIDE.U32 R22, R2, 0x4, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0870*/                   IMAD.WIDE.U32 R52, R3, 0x4, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0880*/                   LDG.E R23, desc[UR4][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0890*/                   IMAD.WIDE.U32 R40, R2, 0x4, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*08a0*/                   LDG.E R33, desc[UR4][R40.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*08b0*/                   FMUL R10, R24.reuse, R12 ;
        /*08c0*/                   FMUL R22, R24.reuse, R13 ;
        /*08d0*/                   FMUL R29, R24.reuse, R14 ;
        /*08e0*/                   FMUL R24, R24, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*08f0*/                   LDG.E.128 R12, desc[UR4][R52.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0900*/                   FADD R27, R27, -R8 ;
        /*0910*/                   FSEL R45, R27, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0920*/                   MUFU.EX2 R45, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0930*/                   LEA R40, P0, R36, R2, 0x4 ;
        /*0940*/                   LEA.HI.X R41, R36, RZ, R37, 0x4, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0950*/                   FFMA R27, R45.reuse, R12, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0960*/                   LEA R12, P0, R40, R20, 0xa ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0970*/                   FFMA R22, R45, R13, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0980*/                   LEA.HI.X R13, R40, R21, R41, 0xa, P0 ;
        /*0990*/                   IMAD.WIDE.U32 R12, R3, 0x4, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09a0*/                   FFMA R29, R45.reuse, R14, R29 ;
        /*09b0*/                   FFMA R24, R45, R15, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*09c0*/                   LDG.E.128 R12, desc[UR4][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*09d0*/                   FADD R31, R31, -R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*09e0*/                   IMAD.WIDE R48, R0, 0x80, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*09f0*/                   FSEL R16, R31, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0a00*/                   LDG.E R37, desc[UR4][R48.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0a10*/                   LEA R44, P0, R0.reuse, R48, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0a20*/                   IMAD.WIDE R52, R0, 0x20, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0a30*/                   MUFU.EX2 R16, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0a40*/                   LEA.HI.X.SX32 R45, R0, R49, 0x8, P0 ;
        /*0a50*/                   IMAD.WIDE.U32 R38, R2, 0x4, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0a60*/                   LEA R48, P0, R52, R20, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0a70*/                   LDG.E R43, desc[UR4][R38.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0a80*/                   LEA.HI.X R49, R52, R21, R53, 0xa, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0a90*/                   FADD R19, R19, -R8.reuse ;
        /*0aa0*/                   FADD R17, R17, -R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0ab0*/                   LDG.E R45, desc[UR4][R44.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0ac0*/                   FMUL R39, R16.reuse, R12 ;
        /*0ad0*/                   FMUL R28, R16.reuse, R13 ;
        /*0ae0*/                   FMUL R31, R16.reuse, R14 ;
        /*0af0*/                   FMUL R16, R16, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0b00*/                   IMAD.WIDE.U32 R14, R3, 0x4, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0b10*/                   LDG.E.128 R12, desc[UR4][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0b20*/                   FADD R37, R37, -R8 ;
        /*0b30*/                   FSEL R18, R37, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0b40*/                   MUFU.EX2 R18, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0b50*/                   IMAD.WIDE R36, R0.reuse, 0x10, R40 ;
        /*0b60*/                   LEA R49, P0, R0, R52, 0x6 ;
        /*0b70*/                   LEA.HI.X.SX32 R10, R0, R53, 0x6, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0b80*/                   FFMA R26, R18, R12, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0b90*/                   IMAD.WIDE R38, R0, 0x10, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0ba0*/                   FFMA R28, R18, R13, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0bb0*/                   LEA R12, P0, R38, R20, 0xa ;
        /*0bc0*/                   LEA.HI.X R13, R38, R21, R39, 0xa, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0bd0*/                   FFMA R30, R18, R14, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0be0*/                   IMAD.WIDE.U32 R12, R3, 0x4, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0bf0*/                   FFMA R31, R18, R15, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0c00*/                   LDG.E.128 R12, desc[UR4][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0c10*/                   FSEL R19, R19, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0c20*/                   LEA R38, P0, R36, R20, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0c30*/                   MUFU.EX2 R19, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0c40*/                   LEA.HI.X R39, R36, R21, R37, 0xa, P0 ;
        /*0c50*/                   IMAD.WIDE.U32 R38, R3, 0x4, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0c60*/                   FSEL R17, R17, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0c70*/                   FMUL R18, R19.reuse, R12 ;
        /*0c80*/                   FMUL R16, R19.reuse, R13 ;
        /*0c90*/                   FMUL R37, R19.reuse, R14 ;
        /*0ca0*/                   FMUL R36, R19, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0cb0*/                   LDG.E.128 R12, desc[UR4][R38.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0cc0*/                   MUFU.EX2 R17, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0cd0*/                   LEA R52, P0, R50, R2, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0ce0*/                   IMAD.WIDE.U32 R34, R2, 0x4, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0cf0*/                   LEA.HI.X R53, R50, RZ, R51, 0x4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0d00*/                   IMAD.WIDE.U32 R46, R2, 0x4, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0d10*/                   LDG.E R35, desc[UR4][R34.64] ;
        /*0d20*/                   LDG.E R47, desc[UR4][R46.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d30*/                   FFMA R39, R17.reuse, R12, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0d40*/                   LEA R12, P1, R52, R20, 0xa ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d50*/                   FFMA R41, R17.reuse, R13, R16 ;
        /*0d60*/                   FFMA R37, R17, R14, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0d70*/                   LEA R14, P0, R49, R20, 0xa ;
        /*0d80*/                   LEA.HI.X R13, R52, R21, R53, 0xa, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d90*/                   FFMA R36, R17, R15, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0da0*/                   LEA.HI.X R15, R49, R21, R10, 0xa, P0 ;
        /*0db0*/                   IMAD.WIDE.U32 R16, R3, 0x4, R12 ;
        /*0dc0*/                   IMAD.WIDE.U32 R14, R3, 0x4, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0dd0*/                   LDG.E.128 R16, desc[UR4][R16.64] ;
        /*0de0*/                   LDG.E.128 R12, desc[UR4][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0df0*/                   FADD R25, R25, -R8.reuse ;
        /*0e00*/                   FADD R45, R45, -R8 ;
        /*0e10*/                   FSEL R10, R25, -INF , P2 ;
        /*0e20*/                   FSEL R42, R45, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0e30*/                   MUFU.EX2 R10, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0e40*/                   IMAD.WIDE R52, R0.reuse, 0x10, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0e50*/                   MUFU.EX2 R42, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0e60*/                   FADD R44, R23, -R8.reuse ;
        /*0e70*/                   FADD R23, R35, -R8.reuse ;
        /*0e80*/                   FADD R35, R47, -R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0e90*/                   IMAD.WIDE R46, R0, 0x10, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0ea0*/                   FADD R34, R33, -R8.reuse ;
        /*0eb0*/                   FADD R25, R9, -R8.reuse ;
        /*0ec0*/                   FADD R45, R11, -R8.reuse ;
        /*0ed0*/                   FADD R33, R43, -R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0ee0*/                   FMUL R11, R10.reuse, R16 ;
        /*0ef0*/                   FMUL R40, R10.reuse, R17 ;
        /*0f00*/                   FMUL R9, R10.reuse, R18 ;
        /*0f10*/                   FMUL R43, R10, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0f20*/                   LEA R10, P0, R46, R20, 0xa ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f30*/                   FFMA R38, R42, R12, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0f40*/                   LEA.HI.X R11, R46, R21, R47, 0xa, P0 ;
        /*0f50*/                   LEA R12, P0, R52, R20, 0xa ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f60*/                   FFMA R40, R42, R13, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0f70*/                   IMAD.WIDE.U32 R10, R3.reuse, 0x4, R10 ;
        /*0f80*/                   LEA.HI.X R13, R52, R21, R53, 0xa, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f90*/                   FFMA R14, R42, R14, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0fa0*/                   LDG.E.128 R8, desc[UR4][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0fb0*/                   IMAD.WIDE.U32 R16, R3, 0x4, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0fc0*/                   LDG.E.128 R16, desc[UR4][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0fd0*/                   FSEL R48, R45, -INF , P2 ;
        /*0fe0*/                   FSEL R13, R44, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0ff0*/                   MUFU.EX2 R12, R48 ;
        /*1000*/                   MUFU.EX2 R44, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1010*/                   FFMA R15, R42, R15, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*1020*/                   IMAD.WIDE R46, R0, 0x10, R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1030*/                   FADD R27, R4, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*1040*/                   LEA R48, P0, R46.reuse, R20, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*1050*/                   S2R R4, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*1060*/                   LEA.HI.X R49, R46, R21, R47, 0xa, P0 ;
        /*1070*/                   IMAD.WIDE.U32 R48, R3, 0x4, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*1080*/                   SHF.L.U32 R4, R4, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1090*/                   FADD R22, R5, R22 ;
        /*10a0*/                   FADD R24, R7, R24 ;
        /*10b0*/                   FADD R41, R28, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*10c0*/                   FMUL R43, R12.reuse, R8 ;
        /*10d0*/                   FMUL R8, R12.reuse, R9 ;
        /*10e0*/                   FMUL R9, R12.reuse, R10 ;
        /*10f0*/                   FMUL R12, R12, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1100*/                   FFMA R45, R44.reuse, R17, R8 ;
        /*1110*/                   FFMA R42, R44, R18, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*1120*/                   IMAD.WIDE R8, R0, 0x10, R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1130*/                   FFMA R43, R44.reuse, R16, R43 ;
        /*1140*/                   FFMA R44, R44, R19, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*1150*/                   LEA R10, P0, R8, R20, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*1160*/                   IMAD.WIDE R12, R0, 0x10, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*1170*/                   LEA.HI.X R11, R8, R21.reuse, R9, 0xa, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*1180*/                   IMAD.WIDE R8, R0, 0x10, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*1190*/                   LEA R46, P0, R12, R20.reuse, 0xa ;
        /*11a0*/                   LEA R16, P1, R8, R20, 0xa ;
        /*11b0*/                   LEA.HI.X R47, R12, R21.reuse, R13, 0xa, P0 ;
        /*11c0*/                   LEA.HI.X R17, R8, R21, R9, 0xa, P1 ;
        /*11d0*/                   IMAD.WIDE.U32 R8, R3, 0x4, R10 ;
        /*11e0*/                   IMAD.WIDE.U32 R46, R3, 0x4, R46 ;
        /*11f0*/                   IMAD.WIDE.U32 R16, R3, 0x4, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*1200*/                   IMAD R3, R32, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 367
        /*1210*/                   IMAD R0, R2, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*1220*/                   LDG.E.128 R16, desc[UR4][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*1230*/                   SHF.L.U32 R10, R3.reuse, 0x1, RZ ;
        /*1240*/                   SHF.L.U32 R11, R0, 0x1, RZ ;
        /*1250*/                   IMAD.HI R3, R3, 0x2, RZ ;
        /*1260*/                   IADD3 R10, P0, P1, R11, UR14, R10 ;
        /*1270*/                   IMAD.HI R0, R0, 0x2, RZ ;
        /*1280*/                   IADD3.X R11, PT, PT, R0, UR15, R3, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*1290*/                   LOP3.LUT R0, R4, 0xfc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*12a0*/                   IMAD.WIDE.U32 R12, R0, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*12b0*/                   LDG.E.128 R8, desc[UR4][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*12c0*/                   LDG.E.64 R12, desc[UR4][R12.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*12d0*/                   FADD R3, R6, R29 ;
        /*12e0*/                   FADD R20, R30, R37 ;
        /*12f0*/                   FADD R21, R31, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*1300*/                   LDG.E.128 R4, desc[UR4][R48.64] ;
        /*1310*/                   LDG.E.128 R28, desc[UR4][R46.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1320*/                   FADD R26, R26, R39 ;
        /*1330*/                   FADD R26, R27, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*1340*/                   FSEL R27, R25, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*1350*/                   MUFU.EX2 R27, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1360*/                   SHFL.BFLY PT, R36, R27, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1370*/                   FADD R36, R27, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1380*/                   SHFL.BFLY PT, R25, R36, 0x4, 0x1f ;
        /*1390*/                   FADD R3, R3, R20 ;
        /*13a0*/                   FADD R21, R24, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*13b0*/                   FADD R25, R36, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*13c0*/                   SHFL.BFLY PT, R20, R25, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*13d0*/                   FSEL R35, R35, -INF , P2 ;
        /*13e0*/                   FSEL R34, R34, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*13f0*/                   MUFU.EX2 R35, R35 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1400*/                   FADD R25, R25, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1410*/                   SHFL.BFLY PT, R20, R25, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*1420*/                   MUFU.EX2 R34, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1430*/                   FADD R14, R14, R42 ;
        /*1440*/                   FADD R38, R38, R43 ;
        /*1450*/                   FADD R40, R40, R45 ;
        /*1460*/                   FADD R15, R15, R44 ;
        /*1470*/                   FADD R22, R22, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1480*/                   IMAD R32, R32, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*1490*/                   SHF.L.U32 R37, R12, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*14a0*/                   FMUL R37, R37, -1.4426950216293334961 ;
        /*14b0*/                   FSETP.GEU.AND P1, PT, R37, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*14c0*/                   SHF.L.U32 R24, R13, 0x10, RZ ;
        /*14d0*/                   PRMT R13, R12, 0x7632, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*14e0*/                   FMUL R12, R24, -1.4426950216293334961 ;
        /*14f0*/              @!P1 FMUL R37, R37, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*1500*/                   FSEL R24, R33, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1510*/                   MUFU.EX2 R36, R37 ;
        /*1520*/                   FSETP.GEU.AND P0, PT, R12, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*1530*/                   MUFU.EX2 R24, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*1540*/                   SHF.L.U32 R27, R13.reuse, 0x10, RZ ;
        /*1550*/                   PRMT R13, R13, 0x7632, R13 ;
        /*1560*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1570*/              @!P1 FMUL R36, R36, R36 ;
        /*1580*/                   FMUL R27, R27, -1.4426950216293334961 ;
        /*1590*/                   FADD R33, R36, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*15a0*/                   FSEL R36, R23, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*15b0*/              @!P0 FMUL R12, R12, 0.5 ;
        /*15c0*/                   FMUL R13, R13, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*15d0*/                   FMUL R37, R24.reuse, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*15e0*/                   MUFU.EX2 R8, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*15f0*/                   FSETP.GEU.AND P4, PT, R27, -126, PT ;
        /*1600*/                   FSETP.GEU.AND P3, PT, R13, -126, PT ;
        /*1610*/                   MUFU.EX2 R12, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1620*/                   FADD R23, R25, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1630*/                   FMUL R42, R24.reuse, R9 ;
        /*1640*/                   FMUL R17, R35, R17 ;
        /*1650*/                   FMUL R9, R24, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1660*/                   FFMA R5, R34, R5, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1670*/                   FSETP.GT.AND P2, PT, |R23|, 8.50705917302346158658e+37, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1680*/                   FFMA R10, R8, R29, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1690*/              @!P4 FMUL R27, R27, 0.5 ;
        /*16a0*/              @!P3 FMUL R13, R13, 0.5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*16b0*/                   FFMA R6, R34, R6, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*16c0*/                   FMUL R11, R24, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*16d0*/              @!P0 FMUL R12, R12, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*16e0*/                   FADD R9, R5, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*16f0*/                   FSETP.GEU.AND P0, PT, |R23|, 1.175494350822287508e-38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1700*/                   FMUL R5, R35.reuse, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1710*/                   MUFU.EX2 R27, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1720*/                   FFMA R11, R34.reuse, R7, R11 ;
        /*1730*/                   FFMA R4, R34, R4, R37 ;
        /*1740*/                   FFMA R7, R8, R28, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1750*/                   MUFU.EX2 R13, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1760*/                   FMUL R5, R35.reuse, R18 ;
        /*1770*/                   FMUL R19, R35, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1780*/                   FADD R7, R4, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1790*/               @P2 FMUL R23, R23, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*17a0*/                   FFMA R5, R8.reuse, R30, R5 ;
        /*17b0*/                   FFMA R4, R8, R31, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*17c0*/              @!P0 FMUL R23, R23, 16777216 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*17d0*/                   FADD R5, R6, R5 ;
        /*17e0*/                   FADD R4, R11, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*17f0*/              @!P4 FMUL R27, R27, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1800*/                   FADD R9, R40, R9 ;
        /*1810*/                   FADD R7, R38, R7 ;
        /*1820*/                   FADD R4, R15, R4 ;
        /*1830*/                   FADD R14, R14, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1840*/              @!P3 FMUL R13, R13, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1850*/                   MUFU.RCP R23, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1860*/                   FADD R12, R12, 1 ;
        /*1870*/                   FADD R27, R27, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1880*/                   FADD R22, R22, R9 ;
        /*1890*/                   FADD R26, R26, R7 ;
        /*18a0*/                   FADD R4, R21, R4 ;
        /*18b0*/                   FADD R14, R3, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*18c0*/                   FADD R13, R13, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*18d0*/               @P2 FMUL R22, R22, 0.25 ;
        /*18e0*/               @P2 FMUL R26, R26, 0.25 ;
        /*18f0*/               @P2 FMUL R4, R4, 0.25 ;
        /*1900*/               @P2 FMUL R14, R14, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1910*/                   FSETP.GT.AND P1, PT, R33, 8.50705917302346158658e+37, PT ;
        /*1920*/                   FSETP.GT.AND P4, PT, R12, 8.50705917302346158658e+37, PT ;
        /*1930*/                   FSETP.GT.AND P5, PT, R27, 8.50705917302346158658e+37, PT ;
        /*1940*/                   FSETP.GT.AND P2, PT, R13, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1950*/              @!P0 FMUL R22, R22, 16777216 ;
        /*1960*/              @!P0 FMUL R26, R26, 16777216 ;
        /*1970*/              @!P0 FMUL R14, R14, 16777216 ;
        /*1980*/              @!P0 FMUL R4, R4, 16777216 ;
        /*1990*/                   FMUL R22, R23.reuse, R22 ;
        /*19a0*/                   FMUL R26, R23.reuse, R26 ;
        /*19b0*/                   FMUL R14, R23, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*19c0*/               @P1 FMUL R33, R33, 0.25 ;
        /*19d0*/               @P4 FMUL R12, R12, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*19e0*/                   FMUL R4, R23, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*19f0*/               @P5 FMUL R27, R27, 0.25 ;
        /*1a00*/               @P2 FMUL R13, R13, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*1a10*/                   F2F.BF16.F32 R22, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1a20*/                   IMAD R3, R2, UR9, RZ ;
        /*1a30*/                   SHF.L.U32 R2, R32.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*1a40*/                   F2F.BF16.F32 R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1a50*/                   SHF.L.U32 R5, R3.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*1a60*/                   F2F.BF16.F32 R7, R4 ;
        /*1a70*/                   F2F.BF16.F32 R14, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1a80*/                   IMAD.HI R32, R32, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1a90*/                   MUFU.RCP R33, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1aa0*/                   IMAD.HI R3, R3, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1ab0*/                   MUFU.RCP R12, R12 ;
        /*1ac0*/                   MUFU.RCP R27, R27 ;
        /*1ad0*/                   MUFU.RCP R13, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1ae0*/                   IADD3 R2, P0, P3, R5, UR12, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1af0*/                   MOV R8, 0x3e800000 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1b00*/                   IADD3.X R3, PT, PT, R3, UR13, R32, P0, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1b10*/                   FSEL R4, R8.reuse, 1, P1 ;
        /*1b20*/                   FSEL R5, R8.reuse, 1, P4 ;
        /*1b30*/                   FSEL R6, R8, 1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1b40*/                   FSETP.GT.AND P0, PT, R25, -R20, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1b50*/                   FSEL R8, R8, 1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*1b60*/                   SHF.L.U32 R26, R26, 0x10, RZ ;
        /*1b70*/                   SHF.L.U32 R22, R22, 0x10, RZ ;
        /*1b80*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
        /*1b90*/                   SHF.L.U32 R10, R7, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1ba0*/                   FMUL R4, R33, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1bb0*/                   FSEL R9, R26, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1bc0*/                   FMUL R5, R12, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1bd0*/                   FSEL R7, R22, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1be0*/                   FMUL R6, R27, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1bf0*/                   FSEL R14, R14, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1c00*/                   FMUL R8, R13, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1c10*/                   FSEL R11, R10, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*1c20*/                   FMUL R4, R4, R9 ;
        /*1c30*/                   FMUL R7, R6, R7 ;
        /*1c40*/                   FMUL R5, R5, R14 ;
        /*1c50*/                   FMUL R8, R8, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1c60*/                   IMAD.WIDE.U32 R2, R0, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 371
        /*1c70*/                   F2FP.BF16.F32.PACK_AB R4, R7, R4 ;
        /*1c80*/                   F2FP.BF16.F32.PACK_AB R5, R8, R5 ;
        /*1c90*/                   STG.E.64 desc[UR4][R2.64], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 376
        /*1ca0*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 318
        /*1cb0*/                   EXIT ;
.L_x_0:
        /*1cc0*/                   BRA `(.L_x_0);
        /*1cd0*/                   NOP;
        /*1ce0*/                   NOP;
        /*1cf0*/                   NOP;
        /*1d00*/                   NOP;
        /*1d10*/                   NOP;
        /*1d20*/                   NOP;
        /*1d30*/                   NOP;
        /*1d40*/                   NOP;
        /*1d50*/                   NOP;
        /*1d60*/                   NOP;
        /*1d70*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
