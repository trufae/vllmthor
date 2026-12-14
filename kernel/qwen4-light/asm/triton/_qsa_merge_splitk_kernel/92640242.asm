// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_merge_splitk_kernel/92640242.ptx
// PTX SHA-256 58d818d03c2a65c38491a262ee07836c051912b2c8b3dba917cf41d3e5b63ce9
// Resources are 42 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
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
        /*0010*/                   S2R R2, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0020*/                   LDC R30, c[0x0][0x3b0] ;
        /*0030*/                   HFMA2 R29, -RZ, RZ, 0, 0 ;
        /*0040*/                   LDCU.64 UR4, c[0x0][0x358] ;
	// One CTA per output token and query head, with splits laid out as a reduction axis.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 334
        /*0050*/                   S2R R28, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 340
        /*0060*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0070*/                   LDCU.128 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 335
        /*0080*/                   S2R R0, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0090*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*00a0*/                   LDCU.128 UR12, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*00b0*/                   LDC.64 R22, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00c0*/                   SHF.R.S32.HI R31, RZ, 0x1f, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*00d0*/                   LOP3.LUT R3, R2, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00e0*/                   IMAD.WIDE.U32 R6, R3, R30, R28 ;
        /*00f0*/                   IMAD R3, R31, R3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0100*/                   LEA R8, P0, R6, R4, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0110*/                   IADD3 R3, PT, PT, R7, R3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0120*/                   LEA.HI.X R9, R6, R5, R3, 0x6, P0 ;
        /*0130*/                   IMAD.WIDE.U32 R8, R0, 0x4, R8 ;
	// Read split log-normalizers, subtract the maximum, and compute normalized relative weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0140*/                   LDG.E R3, desc[UR4][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0150*/                   IADD3 R12, P0, PT, R28, R30, RZ ;
        /*0160*/                   IADD3.X R13, PT, PT, RZ, R31, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0170*/                   LEA R6, P1, R12, R4.reuse, 0x6 ;
        /*0180*/                   LEA R38, P0, R28, R4, 0x6 ;
        /*0190*/                   LEA.HI.X R7, R12, R5.reuse, R13, 0x6, P1 ;
        /*01a0*/                   LEA.HI.X R39, R28.reuse, R5, RZ, 0x6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*01b0*/                   LEA R32, P1, R28, R0, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*01c0*/                   IMAD.WIDE.U32 R6, R0, 0x4, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*01d0*/                   LEA.HI.X R33, R28, RZ, RZ, 0x4, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*01e0*/                   IMAD.WIDE.U32 R38, R0, 0x4, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*01f0*/                   LDG.E R21, desc[UR4][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0200*/                   IMAD.WIDE R8, R30, 0x10, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0210*/                   LDG.E R20, desc[UR4][R38.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*0220*/                   SHF.L.U32 R2, R2, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0230*/                   LEA R16, P0, R8, R22, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*0240*/                   LOP3.LUT R2, R2, 0xfc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0250*/                   LEA.HI.X R17, R8, R23, R9, 0xa, P0 ;
        /*0260*/                   LEA R8, P0, R32, R22, 0xa ;
        /*0270*/                   IMAD.WIDE.U32 R16, R2, 0x4, R16 ;
        /*0280*/                   LEA.HI.X R9, R32, R23, R33, 0xa, P0 ;
        /*0290*/                   IMAD.WIDE.U32 R8, R2, 0x4, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*02a0*/                   LDG.E.128 R16, desc[UR4][R16.64] ;
        /*02b0*/                   LDG.E.128 R8, desc[UR4][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*02c0*/                   IMAD.WIDE R12, R30, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*02d0*/                   IMAD.WIDE R38, R30, 0x80, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*02e0*/                   IMAD.WIDE R34, R30, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*02f0*/                   LDG.E R27, desc[UR4][R38.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0300*/                   IADD3 R29, P0, PT, R34, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0310*/                   IMAD.WIDE R6, R30, 0x80, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0320*/                   IADD3.X R26, PT, PT, R35, R31, RZ, P0, !PT ;
        /*0330*/                   IADD3 R24, P0, PT, R29.reuse, R30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0340*/                   LDG.E R25, desc[UR4][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0350*/                   LEA R36, P1, R29, R4, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0360*/                   IADD3.X R31, PT, PT, R31, R26, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0370*/                   LEA.HI.X R37, R29, R5, R26, 0x6, P1 ;
        /*0380*/                   LEA R6, P0, R24, R4, 0x6 ;
        /*0390*/                   LEA.HI.X R7, R24, R5.reuse, R31, 0x6, P0 ;
        /*03a0*/                   LEA R38, P0, R12, R4.reuse, 0x6 ;
        /*03b0*/                   LEA R4, P1, R34, R4, 0x6 ;
        /*03c0*/                   LEA.HI.X R39, R12, R5.reuse, R13, 0x6, P0 ;
        /*03d0*/                   LEA.HI.X R5, R34, R5, R35, 0x6, P1 ;
        /*03e0*/                   IMAD.WIDE.U32 R4, R0, 0x4, R4 ;
        /*03f0*/                   IMAD.WIDE.U32 R38, R0.reuse, 0x4, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0400*/                   LDG.E R24, desc[UR4][R4.64] ;
        /*0410*/                   LDG.E R29, desc[UR4][R38.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0420*/                   IMAD.WIDE.U32 R36, R0, 0x4, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0430*/                   IMAD.WIDE R32, R30, 0x20, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0440*/                   LDG.E R5, desc[UR4][R36.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0450*/                   IMAD.WIDE.U32 R6, R0, 0x4, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0460*/                   LDG.E R6, desc[UR4][R6.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0470*/                   SHFL.BFLY PT, R14, R3, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0480*/                   FMNMX R14, R3, R14, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0490*/                   SHFL.BFLY PT, R15, R14, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*04a0*/                   FMNMX R14, R14, R15, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*04b0*/                   SHFL.BFLY PT, R4, R14, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*04c0*/                   LEA R15, P0, R12, R0, 0x4 ;
        /*04d0*/                   LEA.HI.X R26, R12, RZ, R13, 0x4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*04e0*/                   LEA R12, P0, R15, R22, 0xa ;
        /*04f0*/                   LEA.HI.X R13, R15, R23, R26, 0xa, P0 ;
        /*0500*/                   IMAD.WIDE.U32 R12, R2, 0x4, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0510*/                   FMNMX R4, R14, R4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0520*/                   LDG.E.128 R12, desc[UR4][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 348
        /*0530*/                   FSETP.NE.AND P2, PT, R4, -INF , PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0540*/                   FADD R21, R21, -R4.reuse ;
        /*0550*/                   FADD R20, R20, -R4 ;
        /*0560*/                   FSEL R38, R21, -INF , P2 ;
        /*0570*/                   FSEL R21, R20, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0580*/                   MUFU.EX2 R31, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0590*/                   LEA R36, P0, R32, R22, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*05a0*/                   MUFU.EX2 R21, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*05b0*/                   LEA.HI.X R37, R32, R23, R33, 0xa, P0 ;
        /*05c0*/                   IMAD.WIDE.U32 R36, R2, 0x4, R36 ;
	// Reduce weighted outputs over splits and divide by the summed weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*05d0*/                   FMUL R16, R31.reuse, R16 ;
        /*05e0*/                   FMUL R7, R31.reuse, R17 ;
        /*05f0*/                   FMUL R20, R31.reuse, R18 ;
        /*0600*/                   FMUL R31, R31, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0610*/                   FFMA R26, R21.reuse, R8, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0620*/                   LDG.E.128 R16, desc[UR4][R36.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0630*/                   FFMA R7, R21.reuse, R9, R7 ;
        /*0640*/                   FFMA R20, R21.reuse, R10, R20 ;
        /*0650*/                   FFMA R21, R21, R11, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0660*/                   IMAD.WIDE R10, R30, 0x20, R32 ;
        /*0670*/                   LEA R8, P0, R34, R0, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0680*/                   FADD R29, R29, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0690*/                   LEA R32, P1, R10, R22.reuse, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*06a0*/                   LEA.HI.X R9, R34, RZ, R35, 0x4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*06b0*/                   LEA.HI.X R33, R10, R23.reuse, R11, 0xa, P1 ;
        /*06c0*/                   LEA R10, P0, R8, R22, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*06d0*/                   FSEL R29, R29, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*06e0*/                   IMAD.WIDE R38, R30, 0x10, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*06f0*/                   LEA.HI.X R11, R8, R23, R9, 0xa, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0700*/                   MUFU.EX2 R9, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0710*/                   IMAD.WIDE R30, R30, 0x10, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0720*/                   LEA R34, P0, R38, R22.reuse, 0xa ;
        /*0730*/                   LEA R36, P1, R30, R22, 0xa ;
        /*0740*/                   LEA.HI.X R35, R38, R23.reuse, R39, 0xa, P0 ;
        /*0750*/                   LEA.HI.X R37, R30, R23, R31, 0xa, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0760*/                   IMAD R23, R28, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*0770*/                   SHF.L.U32 R22, R23, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0780*/                   FADD R27, R27, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*0790*/                   IMAD.HI R23, R23, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*07a0*/                   FSEL R38, R27, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*07b0*/                   IMAD.WIDE.U32 R10, R2, 0x4, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*07c0*/                   FADD R5, R5, -R4.reuse ;
        /*07d0*/                   FADD R6, R6, -R4.reuse ;
        /*07e0*/                   FADD R3, R3, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*07f0*/                   FMUL R8, R9.reuse, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 367
        /*0800*/                   IMAD R12, R0, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0810*/                   FMUL R13, R9.reuse, R13 ;
        /*0820*/                   FMUL R14, R9.reuse, R14 ;
        /*0830*/                   FMUL R15, R9, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*0840*/                   SHF.L.U32 R9, R12, 0x1, RZ ;
        /*0850*/                   IADD3 R22, P0, P1, R9, UR14, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*0860*/                   S2R R9, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*0870*/                   IMAD.HI R12, R12, 0x2, RZ ;
        /*0880*/                   IADD3.X R23, PT, PT, R12, UR15, R23, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0890*/                   MUFU.EX2 R12, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*08a0*/                   SHF.L.U32 R9, R9, 0x2, RZ ;
        /*08b0*/                   LOP3.LUT R29, R9, 0xfc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*08c0*/                   IMAD.WIDE.U32 R22, R29, 0x2, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*08d0*/                   FFMA R27, R12.reuse, R16, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*08e0*/                   LDG.E.128 R8, desc[UR4][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*08f0*/                   LDG.E.64 R22, desc[UR4][R22.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0900*/                   FFMA R30, R12, R17, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0910*/                   IMAD.WIDE.U32 R16, R2, 0x4, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0920*/                   FFMA R31, R12.reuse, R18, R14 ;
        /*0930*/                   FFMA R32, R12, R19, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0940*/                   LDG.E.128 R12, desc[UR4][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0950*/                   FADD R33, R24, -R4.reuse ;
        /*0960*/                   FADD R4, R25, -R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0970*/                   IMAD.WIDE.U32 R24, R2, 0x4, R34 ;
        /*0980*/                   IMAD.WIDE.U32 R16, R2, 0x4, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0990*/                   FADD R2, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*09a0*/                   LDG.E.128 R24, desc[UR4][R24.64] ;
        /*09b0*/                   LDG.E.128 R16, desc[UR4][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*09c0*/                   FSEL R34, R3, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*09d0*/                   MUFU.EX2 R34, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09e0*/                   SHFL.BFLY PT, R3, R34, 0x4, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*09f0*/                   FSEL R33, R33, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0a00*/                   FADD R7, R7, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0a10*/                   MUFU.EX2 R33, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0a20*/                   FADD R20, R20, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0a30*/                   FADD R3, R34, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0a40*/                   SHFL.BFLY PT, R30, R3, 0x2, 0x1f ;
        /*0a50*/                   FADD R32, R21, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0a60*/                   FADD R30, R3, R30 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0a70*/                   SHFL.BFLY PT, R3, R30, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0a80*/                   IMAD R28, R28, UR8, RZ ;
        /*0a90*/                   IMAD R0, R0, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0aa0*/                   SHF.L.U32 R31, R22.reuse, 0x10, RZ ;
        /*0ab0*/                   PRMT R22, R22, 0x7632, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0ac0*/                   FMUL R21, R31, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0ad0*/                   FMUL R31, R33.reuse, R8 ;
        /*0ae0*/                   FMUL R8, R33.reuse, R9 ;
        /*0af0*/                   FMUL R9, R33.reuse, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0b00*/                   SHF.L.U32 R22, R22, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0b10*/                   FMUL R10, R33, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0b20*/                   SHF.L.U32 R33, R23.reuse, 0x10, RZ ;
        /*0b30*/                   PRMT R11, R23, 0x7632, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0b40*/                   FMUL R34, R22, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0b50*/                   FSEL R22, R4, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0b60*/                   FMUL R23, R33, -1.4426950216293334961 ;
        /*0b70*/                   FSETP.GEU.AND P0, PT, R23, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0b80*/                   MUFU.EX2 R22, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0b90*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0ba0*/                   FSETP.GEU.AND P4, PT, R34, -126, PT ;
        /*0bb0*/                   FMUL R33, R11, -1.4426950216293334961 ;
        /*0bc0*/              @!P0 FMUL R23, R23, 0.5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0bd0*/                   FFMA R8, R22, R13, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0be0*/                   FSEL R13, R6, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0bf0*/                   FFMA R12, R22, R12, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0c00*/                   FSETP.GEU.AND P1, PT, R21, -126, PT ;
        /*0c10*/                   MUFU.EX2 R23, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0c20*/                   FSEL R31, R5, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0c30*/                   FSETP.GEU.AND P3, PT, R33, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0c40*/                   MUFU.EX2 R13, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0c50*/                   FADD R5, R30, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0c60*/                   MUFU.EX2 R6, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0c70*/              @!P4 FMUL R34, R34, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0c80*/                   FSETP.GT.AND P2, PT, |R5|, 8.50705917302346158658e+37, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0c90*/              @!P1 FMUL R21, R21, 0.5 ;
        /*0ca0*/                   MUFU.EX2 R4, R34 ;
        /*0cb0*/              @!P0 FMUL R23, R23, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0cc0*/                   FSETP.GEU.AND P0, PT, |R5|, 1.175494350822287508e-38, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0cd0*/              @!P3 FMUL R33, R33, 0.5 ;
        /*0ce0*/                   MUFU.EX2 R11, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0cf0*/                   FMUL R17, R13.reuse, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0d00*/                   MUFU.EX2 R21, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d10*/                   FFMA R25, R6.reuse, R25, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0d20*/                   FMUL R17, R13, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0d30*/               @P2 FMUL R5, R5, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0d40*/                   FMUL R19, R13.reuse, R19 ;
        /*0d50*/                   FMUL R13, R13, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d60*/                   FFMA R17, R6, R24, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0d70*/              @!P4 FMUL R4, R4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0d80*/              @!P0 FMUL R5, R5, 16777216 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0d90*/                   FFMA R9, R22, R14, R9 ;
        /*0da0*/                   FADD R17, R12, R17 ;
        /*0db0*/                   FFMA R15, R22, R15, R10 ;
        /*0dc0*/                   FFMA R12, R6.reuse, R27, R19 ;
        /*0dd0*/                   FFMA R26, R6, R26, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0de0*/              @!P1 FMUL R11, R11, R11 ;
        /*0df0*/                   FADD R4, R4, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e00*/                   FADD R8, R8, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0e10*/                   MUFU.RCP R5, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e20*/                   FADD R15, R15, R12 ;
        /*0e30*/                   FADD R9, R9, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0e40*/              @!P3 FMUL R21, R21, R21 ;
        /*0e50*/                   FADD R11, R11, 1 ;
        /*0e60*/                   FSETP.GT.AND P5, PT, R4, 8.50705917302346158658e+37, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e70*/                   FADD R10, R7, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0e80*/                   FADD R23, R23, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0e90*/                   FADD R8, R2, R17 ;
        /*0ea0*/                   FADD R32, R32, R15 ;
        /*0eb0*/                   FADD R20, R20, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0ec0*/                   FADD R21, R21, 1 ;
        /*0ed0*/                   FSETP.GT.AND P1, PT, R11, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0ee0*/               @P2 FMUL R10, R10, 0.25 ;
        /*0ef0*/               @P2 FMUL R8, R8, 0.25 ;
        /*0f00*/               @P2 FMUL R32, R32, 0.25 ;
        /*0f10*/               @P2 FMUL R20, R20, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0f20*/                   FSETP.GT.AND P4, PT, R23, 8.50705917302346158658e+37, PT ;
        /*0f30*/                   FSETP.GT.AND P2, PT, R21, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0f40*/              @!P0 FMUL R10, R10, 16777216 ;
        /*0f50*/              @!P0 FMUL R8, R8, 16777216 ;
        /*0f60*/              @!P0 FMUL R32, R32, 16777216 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0f70*/               @P5 FMUL R4, R4, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0f80*/              @!P0 FMUL R20, R20, 16777216 ;
        /*0f90*/                   FMUL R2, R5.reuse, R10 ;
        /*0fa0*/                   FMUL R8, R5.reuse, R8 ;
        /*0fb0*/                   FMUL R32, R5, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0fc0*/               @P1 FMUL R11, R11, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0fd0*/                   FMUL R5, R5, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0fe0*/                   MUFU.RCP R4, R4 ;
        /*0ff0*/               @P4 FMUL R23, R23, 0.25 ;
        /*1000*/               @P2 FMUL R21, R21, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1010*/                   SHF.L.U32 R6, R28, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1020*/                   MUFU.RCP R11, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1030*/                   SHF.L.U32 R7, R0, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1040*/                   MOV R10, 0x3e800000 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*1050*/                   F2F.BF16.F32 R2, R2 ;
        /*1060*/                   F2F.BF16.F32 R12, R8 ;
        /*1070*/                   F2F.BF16.F32 R5, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1080*/                   IADD3 R6, P0, P3, R7, UR12, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*1090*/                   F2F.BF16.F32 R32, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*10a0*/                   IMAD.HI R28, R28, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*10b0*/                   FSEL R9, R10, 1, P5 ;
        /*10c0*/                   MUFU.RCP R23, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*10d0*/                   IMAD.HI R7, R0, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*10e0*/                   MUFU.RCP R21, R21 ;
        /*10f0*/                   FSEL R0, R10, 1, P1 ;
        /*1100*/                   FMUL R4, R4, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1110*/                   IADD3.X R7, PT, PT, R7, UR13, R28, P0, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1120*/                   FSEL R8, R10, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*1130*/                   FSETP.GT.AND P0, PT, R30, -R3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*1140*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
        /*1150*/                   SHF.L.U32 R2, R2, 0x10, RZ ;
        /*1160*/                   SHF.L.U32 R9, R5, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1170*/                   FSEL R10, R10, 1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*1180*/                   SHF.L.U32 R32, R32, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1190*/                   FMUL R0, R11, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*11a0*/                   FSEL R5, R12, RZ, P0 ;
        /*11b0*/                   FSEL R3, R2, RZ, P0 ;
        /*11c0*/                   FSEL R11, R9, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*11d0*/                   FMUL R8, R23, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*11e0*/                   FSEL R9, R32, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*11f0*/                   FMUL R10, R21, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*1200*/                   FMUL R0, R0, R5 ;
        /*1210*/                   FMUL R3, R4, R3 ;
        /*1220*/                   FMUL R8, R8, R11 ;
        /*1230*/                   FMUL R9, R10, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*1240*/                   IMAD.WIDE.U32 R6, R29, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 371
        /*1250*/                   F2FP.BF16.F32.PACK_AB R2, R3, R0 ;
        /*1260*/                   F2FP.BF16.F32.PACK_AB R3, R9, R8 ;
        /*1270*/                   STG.E.64 desc[UR4][R6.64], R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 376
        /*1280*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 318
        /*1290*/                   EXIT ;
.L_x_0:
        /*12a0*/                   BRA `(.L_x_0);
        /*12b0*/                   NOP;
        /*12c0*/                   NOP;
        /*12d0*/                   NOP;
        /*12e0*/                   NOP;
        /*12f0*/                   NOP;
        /*1300*/                   NOP;
        /*1310*/                   NOP;
        /*1320*/                   NOP;
        /*1330*/                   NOP;
        /*1340*/                   NOP;
        /*1350*/                   NOP;
        /*1360*/                   NOP;
        /*1370*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
