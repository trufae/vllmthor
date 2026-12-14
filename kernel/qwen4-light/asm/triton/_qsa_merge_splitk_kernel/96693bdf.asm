// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_merge_splitk_kernel/96693bdf.ptx
// PTX SHA-256 8b188ac07f152cd0522e6decf809c9cfe52e0c624004815509e8db0e4a49cebf
// Resources are 38 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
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
        /*0010*/                   S2R R12, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0020*/                   LDC R7, c[0x0][0x3b0] ;
        /*0030*/                   HFMA2 R3, -RZ, RZ, 0, 0 ;
        /*0040*/                   LDCU.64 UR4, c[0x0][0x358] ;
	// One CTA per output token and query head, with splits laid out as a reduction axis.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 334
        /*0050*/                   S2R R2, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 340
        /*0060*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0070*/                   LDCU.128 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 335
        /*0080*/                   S2R R21, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0090*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*00a0*/                   LDCU.128 UR12, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00b0*/                   SHF.R.S32.HI R13, RZ, 0x1f, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*00c0*/                   LOP3.LUT R0, R12, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00d0*/                   IMAD.WIDE.U32 R8, R0, R7, R2 ;
        /*00e0*/                   IMAD R3, R13, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*00f0*/                   LEA R10, P0, R8, R4, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0100*/                   IADD3 R0, PT, PT, R9, R3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0110*/                   LEA.HI.X R11, R8, R5, R0, 0x6, P0 ;
        /*0120*/                   IMAD.WIDE.U32 R8, R21, 0x4, R10 ;
	// Read split log-normalizers, subtract the maximum, and compute normalized relative weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0130*/                   LDG.E R27, desc[UR4][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0140*/                   IMAD R0, R2, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 367
        /*0150*/                   IMAD R6, R21, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*0160*/                   IMAD.HI R3, R0.reuse, 0x2, RZ ;
        /*0170*/                   SHF.L.U32 R22, R0, 0x1, RZ ;
        /*0180*/                   SHF.L.U32 R23, R6.reuse, 0x1, RZ ;
        /*0190*/                   IMAD.HI R6, R6, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*01a0*/                   SHF.L.U32 R0, R12, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*01b0*/                   IADD3 R22, P0, P1, R23, UR14, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*01c0*/                   LOP3.LUT R0, R0, 0xfc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*01d0*/                   IADD3.X R23, PT, PT, R6, UR15, R3, P0, P1 ;
        /*01e0*/                   IMAD.WIDE.U32 R22, R0, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*01f0*/                   IADD3 R8, P0, PT, R2, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0200*/                   LDG.E.64 R22, desc[UR4][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0210*/                   IADD3.X R14, PT, PT, RZ, R13, RZ, P0, !PT ;
        /*0220*/                   LEA R6, P0, R7.reuse, R8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0230*/                   LEA R12, P2, R8, R4, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0240*/                   LEA.HI.X.SX32 R9, R7, R14, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0250*/                   LEA R10, P1, R2, R4.reuse, 0x6 ;
        /*0260*/                   LEA R16, P0, R6, R4, 0x6 ;
        /*0270*/                   LEA.HI.X R13, R8, R5.reuse, R14, 0x6, P2 ;
        /*0280*/                   LEA.HI.X R11, R2, R5.reuse, RZ, 0x6, P1 ;
        /*0290*/                   LEA.HI.X R17, R6, R5, R9, 0x6, P0 ;
        /*02a0*/                   IMAD.WIDE.U32 R12, R21.reuse, 0x4, R12 ;
        /*02b0*/                   LDC.64 R4, c[0x0][0x380] ;
        /*02c0*/                   IMAD.WIDE.U32 R10, R21.reuse, 0x4, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*02d0*/                   LDG.E R25, desc[UR4][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*02e0*/                   IMAD.WIDE.U32 R16, R21, 0x4, R16 ;
        /*02f0*/                   LEA R18, P0, R7.reuse, R10, 0x7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0300*/                   LDG.E R20, desc[UR4][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0310*/                   LEA.HI.X.SX32 R19, R7, R11, 0x7, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0320*/                   LDG.E R24, desc[UR4][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0330*/                   LEA R28, P0, R2, R21, 0x4 ;
        /*0340*/                   LEA R8, P1, R6, R21, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0350*/                   LDG.E R3, desc[UR4][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*0360*/                   LEA.HI.X R30, R2, RZ, RZ, 0x4, P0 ;
        /*0370*/                   LEA R15, P0, R7.reuse, R28, 0x4 ;
        /*0380*/                   LEA.HI.X R6, R6, RZ, R9, 0x4, P1 ;
        /*0390*/                   LEA.HI.X.SX32 R26, R7, R30, 0x4, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*03a0*/                   LEA R14, P1, R15, R4, 0xa ;
        /*03b0*/                   LEA R12, P2, R8.reuse, R4, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*03c0*/                   LEA R9, P0, R7, R28, 0x5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*03d0*/                   LEA.HI.X R15, R15, R5.reuse, R26, 0xa, P1 ;
        /*03e0*/                   LEA.HI.X R13, R8, R5, R6, 0xa, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 354
        /*03f0*/                   LEA.HI.X.SX32 R16, R7, R30, 0x5, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0400*/                   LEA R10, P1, R28, R4, 0xa ;
        /*0410*/                   LEA R8, P0, R9.reuse, R4, 0xa ;
        /*0420*/                   IMAD.WIDE.U32 R6, R0, 0x4, R14 ;
        /*0430*/                   LEA.HI.X R11, R28, R5.reuse, R30, 0xa, P1 ;
        /*0440*/                   LEA.HI.X R9, R9, R5, R16, 0xa, P0 ;
        /*0450*/                   IMAD.WIDE.U32 R30, R0.reuse, 0x4, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0460*/                   LDG.E.128 R4, desc[UR4][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0470*/                   IMAD.WIDE.U32 R12, R0, 0x4, R10 ;
        /*0480*/                   IMAD.WIDE.U32 R16, R0, 0x4, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0490*/                   LDG.E.128 R8, desc[UR4][R30.64] ;
        /*04a0*/                   LDG.E.128 R12, desc[UR4][R12.64] ;
        /*04b0*/                   LDG.E.128 R16, desc[UR4][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*04c0*/                   IMAD R21, R21, UR9, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*04d0*/                   SHFL.BFLY PT, R26, R27, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*04e0*/                   FMNMX R32, R27, R26, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*04f0*/                   SHFL.BFLY PT, R29, R32, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0500*/                   FMNMX R26, R32, R29, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 348
        /*0510*/                   FSETP.NE.AND P2, PT, R26, -INF , PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0520*/                   FADD R28, R27, -R26 ;
        /*0530*/                   FSEL R29, R28, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0540*/                   MUFU.EX2 R29, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0550*/                   SHF.L.U32 R30, R22.reuse, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0560*/                   SHFL.BFLY PT, R28, R29, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*0570*/                   PRMT R22, R22, 0x7632, R22 ;
        /*0580*/                   SHF.L.U32 R27, R23.reuse, 0x10, RZ ;
        /*0590*/                   SHF.L.U32 R22, R22, 0x10, RZ ;
        /*05a0*/                   PRMT R23, R23, 0x7632, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*05b0*/                   FMUL R32, R27, -1.4426950216293334961 ;
        /*05c0*/                   FMUL R35, R22, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*05d0*/                   SHF.L.U32 R23, R23, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*05e0*/                   FSETP.GEU.AND P3, PT, R32, -126, PT ;
        /*05f0*/                   FMUL R27, R23, -1.4426950216293334961 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0600*/                   FADD R22, R29, R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0610*/                   SHFL.BFLY PT, R23, R22, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0620*/                   FSETP.GEU.AND P0, PT, R27, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0630*/                   FADD R29, R25, -R26.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0640*/                   FMUL R30, R30, -1.4426950216293334961 ;
        /*0650*/              @!P3 FMUL R32, R32, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0660*/                   FADD R31, R24, -R26.reuse ;
        /*0670*/                   FSEL R33, R29, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0680*/                   MUFU.EX2 R28, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*0690*/                   FADD R29, R20, -R26.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*06a0*/                   FSETP.GEU.AND P1, PT, R30, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*06b0*/                   FADD R3, R3, -R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*06c0*/                   FSETP.GEU.AND P4, PT, R35, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*06d0*/                   FSEL R34, R31, -INF , P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*06e0*/              @!P0 FMUL R27, R27, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*06f0*/                   FSEL R3, R3, -INF , P2 ;
        /*0700*/                   FSEL R32, R29, -INF , P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0710*/                   MUFU.EX2 R20, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0720*/                   FADD R29, R22, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0730*/                   MUFU.EX2 R26, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0740*/              @!P1 FMUL R30, R30, 0.5 ;
        /*0750*/                   MUFU.EX2 R24, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0760*/                   FSETP.GT.AND P2, PT, |R29|, 8.50705917302346158658e+37, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0770*/              @!P4 FMUL R35, R35, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0780*/                   MUFU.EX2 R27, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0790*/              @!P3 FMUL R28, R28, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*07a0*/                   MUFU.EX2 R3, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*07b0*/                   FSETP.GEU.AND P3, PT, |R29|.reuse, 1.175494350822287508e-38, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*07c0*/                   MUFU.EX2 R25, R35 ;
	// Reduce weighted outputs over splits and divide by the summed weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*07d0*/                   FMUL R4, R20, R4 ;
        /*07e0*/                   FMUL R8, R26, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*07f0*/                   MUFU.EX2 R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0800*/               @P2 FMUL R29, R29, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0810*/                   FMUL R32, R20.reuse, R5 ;
        /*0820*/                   FMUL R6, R20, R6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0830*/                   FFMA R4, R27, R12, R4 ;
        /*0840*/                   FFMA R5, R3, R16, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0850*/              @!P3 FMUL R29, R29, 16777216 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0860*/                   FFMA R14, R27, R14, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0870*/                   FMUL R34, R26, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0880*/                   FADD R6, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0890*/                   FMUL R4, R26.reuse, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*08a0*/              @!P4 FMUL R25, R25, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*08b0*/                   FMUL R10, R26, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*08c0*/              @!P0 FMUL R24, R24, R24 ;
        /*08d0*/              @!P1 FMUL R30, R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*08e0*/                   MUFU.RCP R29, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*08f0*/                   FMUL R20, R20, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0900*/                   FFMA R34, R3.reuse, R17, R34 ;
        /*0910*/                   FFMA R4, R3, R19, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0920*/                   FADD R31, R28, 1 ;
        /*0930*/                   FADD R25, R25, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0940*/                   FFMA R3, R3, R18, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0950*/                   FADD R24, R24, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0960*/                   FFMA R13, R27.reuse, R13, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0970*/                   FADD R30, R30, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0980*/                   FFMA R15, R27, R15, R20 ;
        /*0990*/                   FADD R14, R14, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*09a0*/                   FSETP.GT.AND P4, PT, R31, 8.50705917302346158658e+37, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09b0*/                   FADD R34, R13, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*09c0*/                   FSETP.GT.AND P5, PT, R25, 8.50705917302346158658e+37, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09d0*/                   FADD R8, R15, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*09e0*/                   FSETP.GT.AND P0, PT, R24, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*09f0*/               @P2 FMUL R6, R6, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0a00*/                   FSETP.GT.AND P1, PT, R30, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0a10*/               @P2 FMUL R14, R14, 0.25 ;
        /*0a20*/               @P2 FMUL R34, R34, 0.25 ;
        /*0a30*/               @P2 FMUL R8, R8, 0.25 ;
        /*0a40*/              @!P3 FMUL R6, R6, 16777216 ;
        /*0a50*/              @!P3 FMUL R14, R14, 16777216 ;
        /*0a60*/              @!P3 FMUL R34, R34, 16777216 ;
        /*0a70*/              @!P3 FMUL R8, R8, 16777216 ;
        /*0a80*/                   FMUL R6, R29.reuse, R6 ;
        /*0a90*/                   FMUL R14, R29.reuse, R14 ;
        /*0aa0*/                   FMUL R34, R29, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0ab0*/               @P4 FMUL R31, R31, 0.25 ;
        /*0ac0*/               @P5 FMUL R25, R25, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0ad0*/                   FMUL R8, R29, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0ae0*/               @P0 FMUL R24, R24, 0.25 ;
        /*0af0*/               @P1 FMUL R30, R30, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*0b00*/                   F2F.BF16.F32 R9, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0b10*/                   IMAD R3, R2, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*0b20*/                   F2F.BF16.F32 R4, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0b30*/                   SHF.L.U32 R2, R3, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*0b40*/                   F2F.BF16.F32 R11, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0b50*/                   SHF.L.U32 R5, R21, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*0b60*/                   F2F.BF16.F32 R14, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0b70*/                   MOV R7, 0x3e800000 ;
        /*0b80*/                   MUFU.RCP R28, R30 ;
        /*0b90*/                   MUFU.RCP R31, R31 ;
        /*0ba0*/                   MUFU.RCP R25, R25 ;
        /*0bb0*/                   MUFU.RCP R24, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0bc0*/                   IADD3 R2, P2, P3, R5, UR12, R2 ;
        /*0bd0*/                   IMAD.HI R3, R3, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0be0*/                   FSEL R5, R7, 1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0bf0*/                   IMAD.HI R10, R21, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0c00*/                   FSETP.GT.AND P1, PT, R22, -R23, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*0c10*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0c20*/                   FSEL R8, R7.reuse, 1, P4 ;
        /*0c30*/                   FSEL R6, R7.reuse, 1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*0c40*/                   SHF.L.U32 R4, R4, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0c50*/                   FSEL R7, R7, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*0c60*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
        /*0c70*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0c80*/                   IADD3.X R3, PT, PT, R10, UR13, R3, P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0c90*/                   FSEL R10, R9, RZ, P1 ;
        /*0ca0*/                   FSEL R9, R4, RZ, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0cb0*/                   FMUL R5, R28, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0cc0*/                   FSEL R13, R14, RZ, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0cd0*/                   FMUL R8, R31, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*0ce0*/                   FSEL R4, R11, RZ, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*0cf0*/                   FMUL R6, R25, R6 ;
        /*0d00*/                   FMUL R7, R24, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*0d10*/                   FMUL R5, R5, R10 ;
        /*0d20*/                   FMUL R8, R8, R13 ;
        /*0d30*/                   FMUL R6, R6, R9 ;
        /*0d40*/                   FMUL R7, R7, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*0d50*/                   IMAD.WIDE.U32 R2, R0, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 371
        /*0d60*/                   F2FP.BF16.F32.PACK_AB R6, R6, R5 ;
        /*0d70*/                   F2FP.BF16.F32.PACK_AB R7, R7, R8 ;
        /*0d80*/                   STG.E.64 desc[UR4][R2.64], R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 376
        /*0d90*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 318
        /*0da0*/                   EXIT ;
.L_x_0:
        /*0db0*/                   BRA `(.L_x_0);
        /*0dc0*/                   NOP;
        /*0dd0*/                   NOP;
        /*0de0*/                   NOP;
        /*0df0*/                   NOP;
        /*0e00*/                   NOP;
        /*0e10*/                   NOP;
        /*0e20*/                   NOP;
        /*0e30*/                   NOP;
        /*0e40*/                   NOP;
        /*0e50*/                   NOP;
        /*0e60*/                   NOP;
        /*0e70*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
