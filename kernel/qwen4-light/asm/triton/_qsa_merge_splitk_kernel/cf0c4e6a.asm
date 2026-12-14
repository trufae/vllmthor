// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_merge_splitk_kernel/cf0c4e6a.ptx
// PTX SHA-256 b6284014429f6e596bd177c14c178b2bf07425fe20fd80400b321080f2e524ee
// Resources are 255 registers/thread, 56 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 256 dynamic shared bytes/CTA at launch.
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
        /*0010*/                   S2R R88, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0020*/                   LDC R245, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0030*/                   LDCU.64 UR6, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 340
        /*0040*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 335
        /*0050*/                   S2R R0, SR_CTAID.Y ;
        /*0060*/                   IADD3 R1, PT, PT, R1, -0x38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0070*/                   UMOV UR5, URZ ;
        /*0080*/                   LDCU.64 UR12, c[0x0][0x358] ;
	// One CTA per output token and query head, with splits laid out as a reduction axis.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 334
        /*0090*/                   S2UR UR4, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*00a0*/                   LDCU.128 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00b0*/                   SHF.R.S32.HI R13, RZ, 0x1f, R245 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*00c0*/                   LOP3.LUT R6, R88, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*00d0*/                   IMAD R5, R13, R6, RZ ;
        /*00e0*/                   IMAD.WIDE.U32 R2, R6, R245, UR4 ;
        /*00f0*/                   IADD3 R5, PT, PT, R3, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 343
        /*0100*/                   LEA R3, P0, R2, UR6, 0x6 ;
        /*0110*/                   LEA.HI.X R5, R2, UR7, R5, 0x6, P0 ;
        /*0120*/                   LEA R2, P0, R0, R3, 0x2 ;
        /*0130*/                   LEA.HI.X R3, R0, R5, RZ, 0x2, P0 ;
	// Read split log-normalizers, subtract the maximum, and compute normalized relative weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 342
        /*0140*/                   LDG.E R2, desc[UR12][R2.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0150*/                   S2UR UR6, SR_CgaCtaId ;
        /*0160*/                   UMOV UR5, 0x400 ;
        /*0170*/                   STL [R1+0x18], R0 ;
        /*0180*/                   SHF.R.U32.HI R3, RZ, 0x3, R88 ;
        /*0190*/                   LOP3.LUT R18, R3, 0x4, RZ, 0xc0, !PT ;
        /*01a0*/                   ULEA UR5, UR6, UR5, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*01b0*/                   LDCU.64 UR6, c[0x0][0x380] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*01c0*/                   SHFL.BFLY PT, R5, R2, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*01d0*/                   FMNMX R5, R2, R5, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*01e0*/                   SHFL.BFLY PT, R4, R5, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*01f0*/                   FMNMX R4, R5, R4, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0200*/                   SHF.L.U32 R5, R88, 0x2, RZ ;
        /*0210*/                   SHFL.BFLY PT, R7, R4, 0x4, 0x1f ;
        /*0220*/                   LOP3.LUT R3, R5, 0x4, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0230*/                   FMNMX R7, R4, R7, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0240*/                   SHFL.BFLY PT, R8, R7, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0250*/                   FMNMX R8, R7, R8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0260*/                   SHFL.BFLY PT, R9, R8, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*0270*/                   FMNMX R9, R8, R9, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0280*/                   STS [R18+UR5], R9 ;
        /*0290*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*02a0*/                   LDS R4, [R3+UR5] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*02b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*02c0*/                   SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*02d0*/                   FMNMX R5, R4, R5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 348
        /*02e0*/                   FSETP.NE.AND P0, PT, R5, -INF , PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 349
        /*02f0*/                   FADD R2, R2, -R5 ;
        /*0300*/                   FSEL R2, R2, -INF , P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 350
        /*0310*/                   MUFU.EX2 R2, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0320*/                   SHFL.BFLY PT, R5, R2, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0330*/                   FADD R7, R2, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0340*/                   SHFL.BFLY PT, R8, R7, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0350*/                   FADD R8, R7, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0360*/                   SHFL.BFLY PT, R5, R8, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0370*/                   FADD R9, R8, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*0380*/                   IADD3 R5, P0, PT, R245, UR4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0390*/                   SHFL.BFLY PT, R4, R9, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 341
        /*03a0*/                   IADD3.X R12, PT, PT, RZ, R13, RZ, P0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*03b0*/                   SHF.L.U32 R13, R6, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*03c0*/                   FADD R10, R9, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*03d0*/                   LEA R4, P0, R5, UR6, 0xe ;
        /*03e0*/                   ULEA UR6, UP0, UR4, UR6, 0xe ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*03f0*/                   SHFL.BFLY PT, R11, R10, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0400*/                   LEA.HI.X R5, R5, UR7, R12, 0xe, P0 ;
        /*0410*/                   ULEA.HI.X UR7, UR4, UR7, URZ, 0xe, UP0 ;
        /*0420*/                   MOV R6, UR6 ;
        /*0430*/                   IMAD.WIDE.U32 R4, R0, 0x400, R4 ;
        /*0440*/                   MOV R7, UR7 ;
        /*0450*/                   IMAD.WIDE.U32 R8, R13, 0x4, R4 ;
        /*0460*/                   IMAD.WIDE.U32 R4, R0, 0x400, R6 ;
        /*0470*/                   IMAD.WIDE R14, R245, 0x8000, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0480*/                   FADD R19, R10, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0490*/                   STS [R18+UR5], R19 ;
        /*04a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*04b0*/                   IMAD.WIDE.U32 R12, R13, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*04c0*/                   LDG.E.128 R20, desc[UR12][R8.64] ;
        /*04d0*/                   LDG.E.128 R4, desc[UR12][R14.64] ;
	// Reduce weighted outputs over splits and divide by the summed weights.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*04e0*/                   SHF.R.U32.HI R89, RZ, 0x2, R88 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*04f0*/                   LDS R3, [R3+UR5] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0500*/                   LDG.E.128 R8, desc[UR12][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0510*/                   IMAD.WIDE R24, R245, 0x8000, R12 ;
        /*0520*/                   MOV R34, R21 ;
        /*0530*/                   MOV R30, R20 ;
        /*0540*/                   MOV R31, R23 ;
        /*0550*/                   MOV R252, R22 ;
        /*0560*/                   MOV R35, R10 ;
        /*0570*/                   STL [R1], R11 ;
        /*0580*/                   MOV R38, R8 ;
        /*0590*/                   MOV R0, R9 ;
        /*05a0*/                   IMAD.WIDE R10, R245.reuse, 0x8000, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*05b0*/                   LDG.E.128 R12, desc[UR12][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*05c0*/                   IMAD.WIDE R16, R245, 0x8000, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*05d0*/                   LDG.E.128 R8, desc[UR12][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*05e0*/                   IMAD.WIDE R26, R245, 0x8000, R24 ;
        /*05f0*/                   IMAD.WIDE R20, R245, 0x8000, R26 ;
        /*0600*/                   IMAD.WIDE R32, R245.reuse, 0x8000, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0610*/                   LDG.E.128 R20, desc[UR12][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0620*/                   IMAD.WIDE R40, R245, 0x8000, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0630*/                   LOP3.LUT R89, R89, 0x8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0640*/                   LDG.E.128 R16, desc[UR12][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0650*/                   IMAD.WIDE R36, R245, 0x8000, R32 ;
        /*0660*/                   IMAD.WIDE R28, R245, 0x8000, R40 ;
        /*0670*/                   IMAD.WIDE R48, R245, 0x8000, R36 ;
        /*0680*/                   IMAD.WIDE R42, R245, 0x8000, R28 ;
        /*0690*/                   IMAD.WIDE R52, R245.reuse, 0x8000, R48 ;
        /*06a0*/                   STL [R1+0x2c], R8 ;
        /*06b0*/                   STL [R1+0x28], R9 ;
        /*06c0*/                   STL [R1+0x24], R10 ;
        /*06d0*/                   STL [R1+0x20], R11 ;
        /*06e0*/                   STL.64 [R1+0x8], R12 ;
        /*06f0*/                   STL.64 [R1+0x10], R14 ;
        /*0700*/                   LDL.LU R11, [R1+0x14] ;
        /*0710*/                   IMAD.WIDE R44, R245, 0x8000, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0720*/                   LOP3.LUT R248, R89, 0xf, R88, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0730*/                   LDG.E.128 R48, desc[UR12][R48.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0740*/                   IMAD.WIDE R64, R245.reuse, 0x8000, R52 ;
        /*0750*/                   MOV R9, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0760*/                   LDG.E.128 R12, desc[UR12][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0770*/                   IMAD.WIDE R56, R245.reuse, 0x8000, R44 ;
        /*0780*/                   MOV R8, R31 ;
        /*0790*/                   MOV R10, R30 ;
        /*07a0*/                   IMAD.WIDE R68, R245.reuse, 0x8000, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*07b0*/                   LDG.E.128 R28, desc[UR12][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*07c0*/                   IMAD.WIDE R60, R245.reuse, 0x8000, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*07d0*/                   LDG.E.128 R24, desc[UR12][R40.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*07e0*/                   IMAD.WIDE R80, R245.reuse, 0x8000, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*07f0*/                   LDG.E.128 R44, desc[UR12][R44.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0800*/                   IMAD.WIDE R72, R245.reuse, 0x8000, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0810*/                   LDG.E.128 R52, desc[UR12][R52.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0820*/                   IMAD.WIDE R84, R245.reuse, 0x8000, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0830*/                   LDG.E.128 R40, desc[UR12][R42.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0840*/                   IMAD.WIDE R76, R245.reuse, 0x8000, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0850*/                   LDG.E.128 R56, desc[UR12][R56.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0860*/                   IMAD.WIDE R96, R245.reuse, 0x8000, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0870*/                   LDG.E.128 R60, desc[UR12][R60.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0880*/                   IMAD.WIDE R90, R245.reuse, 0x8000, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0890*/                   LDG.E.128 R64, desc[UR12][R64.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*08a0*/                   IMAD.WIDE R100, R245.reuse, 0x8000, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*08b0*/                   LDG.E.128 R68, desc[UR12][R68.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*08c0*/                   IMAD.WIDE R92, R245.reuse, 0x8000, R90 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*08d0*/                   LDG.E.128 R72, desc[UR12][R72.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*08e0*/                   IMAD.WIDE R104, R245.reuse, 0x8000, R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*08f0*/                   LDG.E.128 R76, desc[UR12][R76.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0900*/                   IMAD.WIDE R108, R245.reuse, 0x8000, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0910*/                   LDG.E.128 R80, desc[UR12][R80.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0920*/                   IMAD.WIDE R112, R245.reuse, 0x8000, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0930*/                   LDG.E.128 R84, desc[UR12][R84.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0940*/                   IMAD.WIDE R116, R245.reuse, 0x8000, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0950*/                   LDG.E.128 R88, desc[UR12][R90.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0960*/                   IMAD.WIDE R120, R245.reuse, 0x8000, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0970*/                   LDG.E.128 R92, desc[UR12][R92.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0980*/                   IMAD.WIDE R124, R245.reuse, 0x8000, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0990*/                   LDG.E.128 R96, desc[UR12][R96.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*09a0*/                   IMAD.WIDE R128, R245.reuse, 0x8000, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*09b0*/                   LDG.E.128 R100, desc[UR12][R100.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*09c0*/                   IMAD.WIDE R132, R245.reuse, 0x8000, R124 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*09d0*/                   LDG.E.128 R104, desc[UR12][R104.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*09e0*/                   IMAD.WIDE R136, R245.reuse, 0x8000, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*09f0*/                   LDG.E.128 R108, desc[UR12][R108.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0a00*/                   IMAD.WIDE R140, R245.reuse, 0x8000, R132 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0a10*/                   LDG.E.128 R112, desc[UR12][R112.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0a20*/                   IMAD.WIDE R144, R245.reuse, 0x8000, R136 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0a30*/                   LDG.E.128 R116, desc[UR12][R116.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0a40*/                   IMAD.WIDE R148, R245.reuse, 0x8000, R140 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0a50*/                   LDG.E.128 R120, desc[UR12][R120.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0a60*/                   IMAD.WIDE R152, R245.reuse, 0x8000, R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0a70*/                   LDG.E.128 R124, desc[UR12][R124.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0a80*/                   IMAD.WIDE R156, R245.reuse, 0x8000, R148 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0a90*/                   LDG.E.128 R128, desc[UR12][R128.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0aa0*/                   IMAD.WIDE R160, R245.reuse, 0x8000, R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0ab0*/                   LDG.E.128 R132, desc[UR12][R132.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0ac0*/                   IMAD.WIDE R164, R245.reuse, 0x8000, R156 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0ad0*/                   LDG.E.128 R136, desc[UR12][R136.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0ae0*/                   IMAD.WIDE R168, R245.reuse, 0x8000, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0af0*/                   LDG.E.128 R140, desc[UR12][R140.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0b00*/                   IMAD.WIDE R172, R245.reuse, 0x8000, R164 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0b10*/                   LDG.E.128 R144, desc[UR12][R144.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0b20*/                   IMAD.WIDE R176, R245.reuse, 0x8000, R168 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0b30*/                   LDG.E.128 R148, desc[UR12][R148.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0b40*/                   IMAD.WIDE R180, R245.reuse, 0x8000, R172 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0b50*/                   LDG.E.128 R152, desc[UR12][R152.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0b60*/                   IMAD.WIDE R184, R245.reuse, 0x8000, R176 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0b70*/                   LDG.E.128 R156, desc[UR12][R156.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0b80*/                   IMAD.WIDE R188, R245.reuse, 0x8000, R180 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0b90*/                   LDG.E.128 R160, desc[UR12][R160.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0ba0*/                   IMAD.WIDE R192, R245.reuse, 0x8000, R184 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0bb0*/                   LDG.E.128 R164, desc[UR12][R164.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0bc0*/                   IMAD.WIDE R196, R245.reuse, 0x8000, R188 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0bd0*/                   LDG.E.128 R168, desc[UR12][R168.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0be0*/                   IMAD.WIDE R200, R245.reuse, 0x8000, R192 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0bf0*/                   LDG.E.128 R172, desc[UR12][R172.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0c00*/                   IMAD.WIDE R204, R245.reuse, 0x8000, R196 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0c10*/                   LDG.E.128 R176, desc[UR12][R176.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0c20*/                   IMAD.WIDE R208, R245.reuse, 0x8000, R200 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0c30*/                   LDG.E.128 R180, desc[UR12][R180.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0c40*/                   IMAD.WIDE R212, R245.reuse, 0x8000, R204 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0c50*/                   LDG.E.128 R184, desc[UR12][R184.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0c60*/                   IMAD.WIDE R216, R245.reuse, 0x8000, R208 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0c70*/                   LDG.E.128 R188, desc[UR12][R188.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0c80*/                   IMAD.WIDE R220, R245.reuse, 0x8000, R212 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0c90*/                   LDG.E.128 R192, desc[UR12][R192.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0ca0*/                   IMAD.WIDE R224, R245.reuse, 0x8000, R216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0cb0*/                   LDG.E.128 R196, desc[UR12][R196.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0cc0*/                   IMAD.WIDE R228, R245.reuse, 0x8000, R220 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0cd0*/                   LDG.E.128 R200, desc[UR12][R200.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0ce0*/                   IMAD.WIDE R232, R245.reuse, 0x8000, R224 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0cf0*/                   LDG.E.128 R204, desc[UR12][R204.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0d00*/                   IMAD.WIDE R236, R245.reuse, 0x8000, R228 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0d10*/                   LDG.E.128 R208, desc[UR12][R208.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0d20*/                   IMAD.WIDE R240, R245.reuse, 0x8000, R232 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0d30*/                   LDG.E.128 R212, desc[UR12][R212.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 353
        /*0d40*/                   IMAD.WIDE R244, R245, 0x8000, R236 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0d50*/                   LDG.E.128 R216, desc[UR12][R216.64] ;
        /*0d60*/                   LDG.E.128 R220, desc[UR12][R220.64] ;
        /*0d70*/                   LDG.E.128 R224, desc[UR12][R224.64] ;
        /*0d80*/                   LDG.E.128 R228, desc[UR12][R228.64] ;
        /*0d90*/                   LDG.E.128 R232, desc[UR12][R232.64] ;
        /*0da0*/                   LDG.E.128 R236, desc[UR12][R236.64] ;
        /*0db0*/                   LDG.E.128 R240, desc[UR12][R240.64] ;
        /*0dc0*/                   LDG.E.128 R244, desc[UR12][R244.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0dd0*/                   LEA R248, R248, UR5, 0x4 ;
        /*0de0*/                   STL [R1+0x30], R11 ;
        /*0df0*/                   STL [R1+0x1c], R23 ;
        /*0e00*/                   MOV R11, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 355
        /*0e10*/                   LDG.E.128 R32, desc[UR12][R32.64] ;
        /*0e20*/                   MOV R23, R38 ;
        /*0e30*/                   LDG.E.128 R36, desc[UR12][R36.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0e40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0e50*/                   STSM.16.M88 [R248], R2 ;
        /*0e60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0e70*/                   LDS.128 R248, [UR5] ;
        /*0e80*/                   FMUL R10, R10, R249.reuse ;
        /*0e90*/                   FMUL R2, R11, R249.reuse ;
        /*0ea0*/                   FMUL R252, R252, R249.reuse ;
        /*0eb0*/                   FMUL R249, R8, R249 ;
        /*0ec0*/                   FMUL R8, R5, R251 ;
        /*0ed0*/                   MOV R5, R9 ;
        /*0ee0*/                   FMUL R9, R6, R251.reuse ;
        /*0ef0*/                   FMUL R11, R4, R251.reuse ;
        /*0f00*/                   MOV R6, R10 ;
        /*0f10*/                   LDL.LU R4, [R1] ;
        /*0f20*/                   FMUL R10, R7, R251 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0f30*/                   FFMA R0, R0, R248, R2 ;
        /*0f40*/                   LDL.LU R251, [R1+0x10] ;
        /*0f50*/                   LDL.LU R2, [R1+0x8] ;
        /*0f60*/                   FFMA R23, R23, R248.reuse, R6 ;
        /*0f70*/                   FFMA R252, R5, R248.reuse, R252 ;
        /*0f80*/                   FFMA R248, R4, R248, R249 ;
        /*0f90*/                   LDL.LU R249, [R1+0xc] ;
        /*0fa0*/                   FFMA R251, R251, R250, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*0fb0*/                   LDS.128 R4, [UR5+0x10] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0fc0*/                   FFMA R2, R2, R250, R11 ;
        /*0fd0*/                   LDL.LU R11, [R1+0x30] ;
        /*0fe0*/                   FADD R2, R23, R2 ;
        /*0ff0*/                   FFMA R249, R249, R250.reuse, R8 ;
        /*1000*/                   LDL.LU R8, [R1+0x2c] ;
        /*1010*/                   LDL.LU R9, [R1+0x28] ;
        /*1020*/                   FFMA R250, R11, R250, R10 ;
        /*1030*/                   LDL.LU R10, [R1+0x24] ;
        /*1040*/                   LDL.LU R11, [R1+0x20] ;
        /*1050*/                   FADD R249, R0, R249 ;
        /*1060*/                   LDL.LU R23, [R1+0x1c] ;
        /*1070*/                   LDL.LU R0, [R1+0x18] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*1080*/                   UIMAD UR6, UR4, UR10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*1090*/                   USHF.L.U32 UR7, UR6, 0x1, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*10a0*/                   FADD R251, R252, R251 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*10b0*/                   FMUL R8, R8, R5.reuse ;
        /*10c0*/                   FMUL R10, R10, R5.reuse ;
        /*10d0*/                   FMUL R9, R9, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*10e0*/                   FFMA R10, R14, R4.reuse, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*10f0*/                   S2R R14, SR_TID.X ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1100*/                   FFMA R8, R12, R4.reuse, R8 ;
        /*1110*/                   FFMA R9, R13, R4.reuse, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1120*/                   FMUL R11, R11, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*1130*/                   LDC.64 R12, c[0x0][0x398] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1140*/                   FFMA R11, R15, R4, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1150*/                   FMUL R15, R16, R7.reuse ;
        /*1160*/                   FMUL R16, R17, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1170*/                   FFMA R15, R20, R6.reuse, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1180*/                   FMUL R4, R19, R7.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1190*/                   FFMA R16, R21, R6.reuse, R16 ;
        /*11a0*/                   FADD R19, R8, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 367
        /*11b0*/                   IMAD R15, R0, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*11c0*/                   FMUL R5, R18, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*11d0*/                   FADD R8, R9, R16 ;
        /*11e0*/                   FFMA R20, R23, R6.reuse, R4 ;
        /*11f0*/                   FFMA R17, R22, R6, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*1200*/                   SHF.L.U32 R9, R15, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1210*/                   FADD R2, R2, R19 ;
        /*1220*/                   FADD R18, R248, R250 ;
        /*1230*/                   FADD R16, R10, R17 ;
        /*1240*/                   FADD R17, R11, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*1250*/                   IADD3 R12, P0, P1, R9, UR7, R12 ;
        /*1260*/                   UIMAD.WIDE UR6, UR6, 0x2, URZ ;
        /*1270*/                   IMAD.HI R20, R15, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 336
        /*1280*/                   LOP3.LUT R14, R14, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1290*/                   LDS.128 R4, [UR5+0x20] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*12a0*/                   IADD3.X R13, PT, PT, R20, UR7, R13, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 337
        /*12b0*/                   SHF.L.U32 R19, R14, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*12c0*/                   FADD R251, R251, R16 ;
        /*12d0*/                   FADD R18, R18, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*12e0*/                   IMAD.WIDE.U32 R16, R19, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*12f0*/                   LDG.E.64 R16, desc[UR12][R16.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1300*/                   FADD R249, R249, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1310*/                   LDS.128 R8, [UR5+0x30] ;
        /*1320*/                   FMUL R13, R24, R5.reuse ;
        /*1330*/                   FMUL R12, R25, R5 ;
        /*1340*/                   FMUL R22, R29, R7 ;
        /*1350*/                   FMUL R21, R26, R5.reuse ;
        /*1360*/                   FMUL R20, R27, R5 ;
        /*1370*/                   FMUL R23, R30, R7.reuse ;
        /*1380*/                   FMUL R5, R28, R7.reuse ;
        /*1390*/                   FMUL R24, R31, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*13a0*/                   FFMA R32, R32, R4.reuse, R13 ;
        /*13b0*/                   FFMA R33, R33, R4, R12 ;
        /*13c0*/                   FFMA R22, R37, R6, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*13d0*/                   LDS.128 R12, [UR5+0x40] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*13e0*/                   FFMA R34, R34, R4, R21 ;
        /*13f0*/                   FFMA R23, R38, R6, R23 ;
        /*1400*/                   FFMA R35, R35, R4, R20 ;
        /*1410*/                   FFMA R5, R36, R6.reuse, R5 ;
        /*1420*/                   FFMA R24, R39, R6, R24 ;
        /*1430*/                   FADD R21, R33, R22 ;
        /*1440*/                   FADD R22, R34, R23 ;
        /*1450*/                   FADD R20, R32, R5 ;
        /*1460*/                   FADD R23, R35, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1470*/                   FMUL R5, R40, R9.reuse ;
        /*1480*/                   FMUL R4, R41, R9.reuse ;
        /*1490*/                   FMUL R25, R42, R9.reuse ;
        /*14a0*/                   FMUL R24, R43, R9 ;
        /*14b0*/                   FMUL R9, R44, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*14c0*/                   FFMA R48, R48, R8, R5 ;
        /*14d0*/                   FFMA R9, R52, R10, R9 ;
        /*14e0*/                   FFMA R49, R49, R8.reuse, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*14f0*/                   FMUL R26, R45, R11.reuse ;
        /*1500*/                   LDS.128 R4, [UR5+0x50] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1510*/                   FADD R9, R48, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1520*/                   FMUL R27, R46, R11.reuse ;
        /*1530*/                   FMUL R28, R47, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1540*/                   FADD R9, R20, R9 ;
        /*1550*/                   FFMA R25, R50, R8.reuse, R25 ;
        /*1560*/                   FFMA R24, R51, R8, R24 ;
        /*1570*/                   FFMA R26, R53, R10.reuse, R26 ;
        /*1580*/                   FFMA R54, R54, R10.reuse, R27 ;
        /*1590*/                   FFMA R55, R55, R10, R28 ;
        /*15a0*/                   FADD R2, R2, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*15b0*/                   LDS.128 R8, [UR5+0x60] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*15c0*/                   FADD R25, R25, R54 ;
        /*15d0*/                   FADD R24, R24, R55 ;
        /*15e0*/                   FADD R26, R49, R26 ;
        /*15f0*/                   FADD R22, R22, R25 ;
        /*1600*/                   FADD R23, R23, R24 ;
        /*1610*/                   FADD R26, R21, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1620*/                   FMUL R21, R56, R13.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1630*/                   FADD R251, R251, R22 ;
        /*1640*/                   FADD R18, R18, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1650*/                   FMUL R20, R57, R13.reuse ;
        /*1660*/                   FMUL R23, R58, R13.reuse ;
        /*1670*/                   FMUL R22, R59, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1680*/                   FADD R249, R249, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1690*/                   FMUL R13, R60, R15.reuse ;
        /*16a0*/                   FMUL R24, R61, R15.reuse ;
        /*16b0*/                   FMUL R25, R62, R15.reuse ;
        /*16c0*/                   FMUL R26, R63, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*16d0*/                   FFMA R21, R64, R12.reuse, R21 ;
        /*16e0*/                   FFMA R20, R65, R12.reuse, R20 ;
        /*16f0*/                   FFMA R23, R66, R12.reuse, R23 ;
        /*1700*/                   FFMA R22, R67, R12, R22 ;
        /*1710*/                   FFMA R68, R68, R14.reuse, R13 ;
        /*1720*/                   FFMA R69, R69, R14.reuse, R24 ;
        /*1730*/                   FFMA R70, R70, R14.reuse, R25 ;
        /*1740*/                   FFMA R71, R71, R14, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1750*/                   LDS.128 R12, [UR5+0x70] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1760*/                   FADD R68, R21, R68 ;
        /*1770*/                   FADD R69, R20, R69 ;
        /*1780*/                   FADD R70, R23, R70 ;
        /*1790*/                   FADD R71, R22, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*17a0*/                   FMUL R21, R72, R5.reuse ;
        /*17b0*/                   FMUL R20, R73, R5.reuse ;
        /*17c0*/                   FMUL R23, R74, R5.reuse ;
        /*17d0*/                   FMUL R22, R75, R5 ;
        /*17e0*/                   FMUL R5, R76, R7.reuse ;
        /*17f0*/                   FMUL R24, R77, R7.reuse ;
        /*1800*/                   FMUL R25, R78, R7.reuse ;
        /*1810*/                   FMUL R26, R79, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1820*/                   FFMA R21, R80, R4.reuse, R21 ;
        /*1830*/                   FFMA R20, R81, R4.reuse, R20 ;
        /*1840*/                   FFMA R23, R82, R4.reuse, R23 ;
        /*1850*/                   FFMA R22, R83, R4, R22 ;
        /*1860*/                   FFMA R84, R84, R6.reuse, R5 ;
        /*1870*/                   FFMA R85, R85, R6.reuse, R24 ;
        /*1880*/                   FFMA R86, R86, R6.reuse, R25 ;
        /*1890*/                   FFMA R87, R87, R6, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*18a0*/                   FMUL R5, R88, R9.reuse ;
        /*18b0*/                   FMUL R4, R89, R9.reuse ;
        /*18c0*/                   FMUL R7, R90, R9.reuse ;
        /*18d0*/                   FMUL R6, R91, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*18e0*/                   FFMA R96, R96, R8.reuse, R5 ;
        /*18f0*/                   FFMA R97, R97, R8.reuse, R4 ;
        /*1900*/                   FFMA R98, R98, R8.reuse, R7 ;
        /*1910*/                   FFMA R99, R99, R8, R6 ;
        /*1920*/                   FADD R20, R20, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1930*/                   LDS.128 R4, [UR5+0x80] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1940*/                   FADD R21, R21, R84 ;
        /*1950*/                   FADD R22, R22, R87 ;
        /*1960*/                   FADD R69, R69, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1970*/                   FMUL R9, R92, R11.reuse ;
        /*1980*/                   FMUL R20, R93, R11.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1990*/                   FADD R68, R68, R21 ;
        /*19a0*/                   FADD R71, R71, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*19b0*/                   FMUL R21, R94, R11.reuse ;
        /*19c0*/                   FMUL R22, R95, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19d0*/                   FFMA R9, R100, R10.reuse, R9 ;
        /*19e0*/                   FFMA R20, R101, R10.reuse, R20 ;
        /*19f0*/                   FFMA R21, R102, R10.reuse, R21 ;
        /*1a00*/                   FFMA R22, R103, R10, R22 ;
        /*1a10*/                   FADD R96, R96, R9 ;
        /*1a20*/                   FADD R97, R97, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1a30*/                   FMUL R9, R108, R13.reuse ;
        /*1a40*/                   FMUL R8, R109, R13.reuse ;
        /*1a50*/                   FMUL R11, R110, R13.reuse ;
        /*1a60*/                   FMUL R10, R111, R13 ;
        /*1a70*/                   FMUL R13, R116, R15.reuse ;
        /*1a80*/                   FMUL R20, R117, R15.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a90*/                   FFMA R104, R104, R12.reuse, R9 ;
        /*1aa0*/                   FFMA R105, R105, R12, R8 ;
        /*1ab0*/                   FFMA R13, R112, R14.reuse, R13 ;
        /*1ac0*/                   FFMA R20, R113, R14, R20 ;
        /*1ad0*/                   FFMA R106, R106, R12.reuse, R11 ;
        /*1ae0*/                   FFMA R107, R107, R12, R10 ;
        /*1af0*/                   FADD R98, R98, R21 ;
        /*1b00*/                   FADD R99, R99, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1b10*/                   LDS.128 R8, [UR5+0x90] ;
        /*1b20*/                   FMUL R21, R118, R15.reuse ;
        /*1b30*/                   FMUL R22, R119, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1b40*/                   FADD R13, R104, R13 ;
        /*1b50*/                   FADD R20, R105, R20 ;
        /*1b60*/                   FFMA R21, R114, R14.reuse, R21 ;
        /*1b70*/                   FFMA R22, R115, R14, R22 ;
        /*1b80*/                   FADD R13, R96, R13 ;
        /*1b90*/                   FADD R20, R97, R20 ;
        /*1ba0*/                   FADD R23, R23, R86 ;
        /*1bb0*/                   FADD R22, R107, R22 ;
        /*1bc0*/                   FADD R21, R106, R21 ;
        /*1bd0*/                   FADD R13, R68, R13 ;
        /*1be0*/                   FADD R12, R69, R20 ;
        /*1bf0*/                   FADD R23, R70, R23 ;
        /*1c00*/                   FADD R22, R99, R22 ;
        /*1c10*/                   FADD R98, R98, R21 ;
        /*1c20*/                   FADD R2, R2, R13 ;
        /*1c30*/                   FADD R249, R249, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1c40*/                   LDS.128 R12, [UR5+0xa0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1c50*/                   FADD R71, R71, R22 ;
        /*1c60*/                   FADD R20, R23, R98 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1c70*/                   FMUL R21, R124, R5.reuse ;
        /*1c80*/                   FMUL R22, R125, R5.reuse ;
        /*1c90*/                   FMUL R23, R126, R5.reuse ;
        /*1ca0*/                   FMUL R24, R127, R5 ;
        /*1cb0*/                   FMUL R5, R132, R7.reuse ;
        /*1cc0*/                   FMUL R26, R133, R7.reuse ;
        /*1cd0*/                   FMUL R25, R134, R7.reuse ;
        /*1ce0*/                   FMUL R28, R135, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1cf0*/                   FFMA R21, R120, R4.reuse, R21 ;
        /*1d00*/                   FFMA R22, R121, R4.reuse, R22 ;
        /*1d10*/                   FFMA R23, R122, R4.reuse, R23 ;
        /*1d20*/                   FFMA R24, R123, R4, R24 ;
        /*1d30*/                   FFMA R128, R128, R6.reuse, R5 ;
        /*1d40*/                   FFMA R129, R129, R6.reuse, R26 ;
        /*1d50*/                   FFMA R130, R130, R6.reuse, R25 ;
        /*1d60*/                   FFMA R131, R131, R6, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1d70*/                   LDS.128 R4, [UR5+0xb0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1d80*/                   FADD R128, R21, R128 ;
        /*1d90*/                   FADD R129, R22, R129 ;
        /*1da0*/                   FADD R130, R23, R130 ;
        /*1db0*/                   FADD R131, R24, R131 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1dc0*/                   FMUL R21, R140, R9.reuse ;
        /*1dd0*/                   FMUL R22, R141, R9.reuse ;
        /*1de0*/                   FMUL R23, R142, R9.reuse ;
        /*1df0*/                   FMUL R24, R143, R9 ;
        /*1e00*/                   FMUL R9, R148, R11.reuse ;
        /*1e10*/                   FMUL R26, R149, R11.reuse ;
        /*1e20*/                   FMUL R25, R150, R11.reuse ;
        /*1e30*/                   FMUL R28, R151, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1e40*/                   FFMA R21, R136, R8, R21 ;
        /*1e50*/                   FFMA R144, R144, R10, R9 ;
        /*1e60*/                   FFMA R22, R137, R8.reuse, R22 ;
        /*1e70*/                   FFMA R23, R138, R8.reuse, R23 ;
        /*1e80*/                   FFMA R24, R139, R8, R24 ;
        /*1e90*/                   FFMA R145, R145, R10.reuse, R26 ;
        /*1ea0*/                   FFMA R146, R146, R10.reuse, R25 ;
        /*1eb0*/                   FFMA R147, R147, R10, R28 ;
        /*1ec0*/                   FADD R21, R21, R144 ;
        /*1ed0*/                   FADD R22, R22, R145 ;
        /*1ee0*/                   FADD R23, R23, R146 ;
        /*1ef0*/                   FADD R24, R24, R147 ;
        /*1f00*/                   FADD R128, R128, R21 ;
        /*1f10*/                   FADD R129, R129, R22 ;
        /*1f20*/                   FADD R21, R130, R23 ;
        /*1f30*/                   FADD R131, R131, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1f40*/                   FMUL R9, R156, R13.reuse ;
        /*1f50*/                   FMUL R22, R157, R13.reuse ;
        /*1f60*/                   FMUL R23, R158, R13.reuse ;
        /*1f70*/                   FMUL R24, R159, R13 ;
        /*1f80*/                   FMUL R13, R164, R15.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1f90*/                   FFMA R152, R152, R12, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1fa0*/                   FMUL R26, R165, R15.reuse ;
        /*1fb0*/                   FMUL R25, R166, R15.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1fc0*/                   FFMA R13, R160, R14, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*1fd0*/                   FMUL R28, R167, R15 ;
        /*1fe0*/                   LDS.128 R8, [UR5+0xc0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1ff0*/                   FADD R152, R152, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2000*/                   FMUL R13, R172, R5.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2010*/                   FFMA R22, R153, R12.reuse, R22 ;
        /*2020*/                   FFMA R23, R154, R12.reuse, R23 ;
        /*2030*/                   FFMA R24, R155, R12, R24 ;
        /*2040*/                   FFMA R161, R161, R14.reuse, R26 ;
        /*2050*/                   FFMA R162, R162, R14.reuse, R25 ;
        /*2060*/                   FFMA R163, R163, R14, R28 ;
        /*2070*/                   FFMA R168, R168, R4, R13 ;
        /*2080*/                   FADD R161, R22, R161 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2090*/                   LDS.128 R12, [UR5+0xd0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*20a0*/                   FADD R162, R23, R162 ;
        /*20b0*/                   FADD R163, R24, R163 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*20c0*/                   FMUL R22, R173, R5.reuse ;
        /*20d0*/                   FMUL R23, R174, R5.reuse ;
        /*20e0*/                   FMUL R24, R175, R5 ;
        /*20f0*/                   FMUL R5, R180, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2100*/                   FFMA R5, R176, R6, R5 ;
        /*2110*/                   FADD R5, R168, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2120*/                   FMUL R26, R181, R7.reuse ;
        /*2130*/                   FMUL R25, R182, R7.reuse ;
        /*2140*/                   FMUL R28, R183, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2150*/                   FADD R5, R152, R5 ;
        /*2160*/                   FFMA R22, R169, R4.reuse, R22 ;
        /*2170*/                   FFMA R23, R170, R4.reuse, R23 ;
        /*2180*/                   FFMA R24, R171, R4, R24 ;
        /*2190*/                   FFMA R177, R177, R6.reuse, R26 ;
        /*21a0*/                   FFMA R179, R179, R6.reuse, R28 ;
        /*21b0*/                   FFMA R178, R178, R6, R25 ;
        /*21c0*/                   FADD R128, R128, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*21d0*/                   LDS.128 R4, [UR5+0xe0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*21e0*/                   FADD R22, R22, R177 ;
        /*21f0*/                   FADD R24, R24, R179 ;
        /*2200*/                   FADD R23, R23, R178 ;
        /*2210*/                   FADD R22, R161, R22 ;
        /*2220*/                   FADD R24, R163, R24 ;
        /*2230*/                   FADD R162, R162, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2240*/                   FMUL R23, R188, R9.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2250*/                   FADD R129, R129, R22 ;
        /*2260*/                   FADD R131, R131, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2270*/                   FMUL R22, R189, R9.reuse ;
        /*2280*/                   FMUL R25, R190, R9.reuse ;
        /*2290*/                   FMUL R24, R191, R9 ;
        /*22a0*/                   FMUL R9, R196, R11.reuse ;
        /*22b0*/                   FMUL R26, R197, R11.reuse ;
        /*22c0*/                   FMUL R28, R199, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*22d0*/                   FFMA R192, R192, R10, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*22e0*/                   FMUL R9, R204, R13 ;
        /*22f0*/                   FMUL R27, R198, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2300*/                   FFMA R23, R184, R8.reuse, R23 ;
        /*2310*/                   FFMA R22, R185, R8.reuse, R22 ;
        /*2320*/                   FFMA R24, R187, R8, R24 ;
        /*2330*/                   FFMA R193, R193, R10.reuse, R26 ;
        /*2340*/                   FFMA R195, R195, R10, R28 ;
        /*2350*/                   FFMA R25, R186, R8, R25 ;
        /*2360*/                   FFMA R194, R194, R10, R27 ;
        /*2370*/                   FFMA R200, R200, R12.reuse, R9 ;
        /*2380*/                   FADD R192, R23, R192 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2390*/                   LDS.128 R8, [UR5+0xf0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*23a0*/                   FADD R193, R22, R193 ;
        /*23b0*/                   FADD R195, R24, R195 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*23c0*/                   FMUL R22, R205, R13.reuse ;
        /*23d0*/                   FMUL R23, R206, R13.reuse ;
        /*23e0*/                   FMUL R24, R207, R13 ;
        /*23f0*/                   FMUL R26, R213, R15.reuse ;
        /*2400*/                   FMUL R13, R212, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2410*/                   FFMA R22, R201, R12, R22 ;
        /*2420*/                   FFMA R209, R209, R14.reuse, R26 ;
        /*2430*/                   FFMA R13, R208, R14, R13 ;
        /*2440*/                   FADD R194, R25, R194 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2450*/                   FMUL R25, R214, R15.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2460*/                   FADD R22, R22, R209 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2470*/                   FMUL R28, R215, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2480*/                   FADD R13, R200, R13 ;
        /*2490*/                   FFMA R23, R202, R12.reuse, R23 ;
        /*24a0*/                   FFMA R24, R203, R12, R24 ;
        /*24b0*/                   FADD R193, R193, R22 ;
        /*24c0*/                   FFMA R210, R210, R14.reuse, R25 ;
        /*24d0*/                   FFMA R211, R211, R14, R28 ;
        /*24e0*/                   FADD R192, R192, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*24f0*/                   FMUL R12, R221, R5 ;
        /*2500*/                   FMUL R22, R229, R7 ;
        /*2510*/                   FMUL R13, R220, R5.reuse ;
        /*2520*/                   FMUL R15, R222, R5.reuse ;
        /*2530*/                   FMUL R14, R223, R5 ;
        /*2540*/                   FMUL R5, R228, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2550*/                   FFMA R12, R217, R4, R12 ;
        /*2560*/                   FFMA R225, R225, R6, R22 ;
        /*2570*/                   FFMA R13, R216, R4.reuse, R13 ;
        /*2580*/                   FFMA R15, R218, R4.reuse, R15 ;
        /*2590*/                   FFMA R14, R219, R4, R14 ;
        /*25a0*/                   FFMA R224, R224, R6, R5 ;
        /*25b0*/                   SHFL.BFLY PT, R4, R3, 0x1, 0x1f ;
        /*25c0*/                   FADD R23, R23, R210 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*25d0*/                   SHF.L.U32 R5, R16, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*25e0*/                   FADD R225, R12, R225 ;
        /*25f0*/                   FADD R24, R24, R211 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*2600*/                   SHF.L.U32 R12, R17, 0x10, RZ ;
        /*2610*/                   PRMT R16, R16, 0x7632, R16 ;
        /*2620*/                   PRMT R17, R17, 0x7632, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2630*/                   FADD R194, R194, R23 ;
        /*2640*/                   FADD R195, R195, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2650*/                   FMUL R23, R230, R7.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*2660*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2670*/                   FMUL R24, R231, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 366
        /*2680*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2690*/                   FFMA R226, R226, R6.reuse, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*26a0*/                   FMUL R23, R5, -1.4426950216293334961 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*26b0*/                   FFMA R227, R227, R6, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*26c0*/                   FMUL R16, R16, -1.4426950216293334961 ;
        /*26d0*/                   FMUL R24, R12, -1.4426950216293334961 ;
        /*26e0*/                   FMUL R17, R17, -1.4426950216293334961 ;
        /*26f0*/                   FSETP.GEU.AND P0, PT, R23, -126, PT ;
        /*2700*/                   FSETP.GEU.AND P3, PT, R16, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2710*/                   FMUL R5, R236, R9.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2720*/                   FSETP.GEU.AND P1, PT, R24, -126, PT ;
        /*2730*/                   FSETP.GEU.AND P5, PT, R17, -126, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2740*/                   FFMA R232, R232, R8.reuse, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2750*/                   FADD R5, R3, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2760*/                   FADD R224, R13, R224 ;
        /*2770*/                   FADD R227, R14, R227 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*2780*/                   FMUL R6, R237, R9.reuse ;
        /*2790*/                   FMUL R7, R238, R9.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*27a0*/                   FSETP.GT.AND P4, PT, |R5|, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*27b0*/                   FMUL R12, R239, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*27c0*/              @!P0 FMUL R23, R23, 0.5 ;
        /*27d0*/              @!P3 FMUL R16, R16, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 359
        /*27e0*/                   FMUL R9, R244, R11.reuse ;
        /*27f0*/                   FMUL R14, R245, R11.reuse ;
        /*2800*/                   FMUL R13, R246, R11.reuse ;
        /*2810*/                   FMUL R22, R247, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2820*/              @!P1 FMUL R24, R24, 0.5 ;
        /*2830*/              @!P5 FMUL R17, R17, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2840*/                   FSETP.GEU.AND P2, PT, |R5|, 1.175494350822287508e-38, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2850*/                   FFMA R6, R233, R8.reuse, R6 ;
        /*2860*/                   FFMA R7, R234, R8.reuse, R7 ;
        /*2870*/                   FFMA R12, R235, R8, R12 ;
        /*2880*/                   FFMA R9, R240, R10.reuse, R9 ;
        /*2890*/                   FFMA R241, R241, R10.reuse, R14 ;
        /*28a0*/                   FFMA R242, R242, R10.reuse, R13 ;
        /*28b0*/                   FFMA R243, R243, R10, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*28c0*/                   MUFU.EX2 R23, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*28d0*/                   FADD R15, R15, R226 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*28e0*/                   MUFU.EX2 R16, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*28f0*/                   FADD R6, R6, R241 ;
        /*2900*/                   FADD R9, R232, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2910*/                   MUFU.EX2 R24, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2920*/                   FADD R242, R7, R242 ;
        /*2930*/                   FADD R12, R12, R243 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2940*/                   MUFU.EX2 R17, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2950*/               @P4 FMUL R5, R5, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2960*/                   FADD R6, R225, R6 ;
        /*2970*/                   FADD R9, R224, R9 ;
        /*2980*/                   FADD R12, R227, R12 ;
        /*2990*/                   FADD R15, R15, R242 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*29a0*/              @!P2 FMUL R5, R5, 16777216 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*29b0*/                   FADD R6, R193, R6 ;
        /*29c0*/                   FADD R9, R192, R9 ;
        /*29d0*/                   FADD R12, R195, R12 ;
        /*29e0*/                   FADD R21, R21, R162 ;
        /*29f0*/                   FADD R194, R194, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2a00*/              @!P0 FMUL R23, R23, R23 ;
        /*2a10*/              @!P3 FMUL R16, R16, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a20*/                   FADD R18, R18, R71 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2a30*/              @!P1 FMUL R24, R24, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a40*/                   FADD R6, R129, R6 ;
        /*2a50*/                   FADD R9, R128, R9 ;
        /*2a60*/                   FADD R131, R131, R12 ;
        /*2a70*/                   FADD R20, R251, R20 ;
        /*2a80*/                   FADD R21, R21, R194 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2a90*/              @!P5 FMUL R17, R17, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2aa0*/                   MUFU.RCP R5, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2ab0*/                   FADD R23, R23, 1 ;
        /*2ac0*/                   FADD R16, R16, 1 ;
        /*2ad0*/                   FADD R24, R24, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ae0*/                   FADD R6, R249, R6 ;
        /*2af0*/                   FADD R2, R2, R9 ;
        /*2b00*/                   FADD R18, R18, R131 ;
        /*2b10*/                   FADD R20, R20, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2b20*/                   FADD R17, R17, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 365
        /*2b30*/                   LDC.64 R10, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2b40*/                   FSETP.GT.AND P0, PT, R23, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2b50*/               @P4 FMUL R6, R6, 0.25 ;
        /*2b60*/               @P4 FMUL R2, R2, 0.25 ;
        /*2b70*/               @P4 FMUL R18, R18, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2b80*/                   FSETP.GT.AND P3, PT, R16, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2b90*/               @P4 FMUL R20, R20, 0.25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2ba0*/                   FSETP.GT.AND P1, PT, R24, 8.50705917302346158658e+37, PT ;
        /*2bb0*/                   FSETP.GT.AND P4, PT, R17, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2bc0*/              @!P2 FMUL R6, R6, 16777216 ;
        /*2bd0*/              @!P2 FMUL R2, R2, 16777216 ;
        /*2be0*/              @!P2 FMUL R18, R18, 16777216 ;
        /*2bf0*/              @!P2 FMUL R20, R20, 16777216 ;
        /*2c00*/                   FMUL R6, R5.reuse, R6 ;
        /*2c10*/                   FMUL R2, R5.reuse, R2 ;
        /*2c20*/                   FMUL R18, R5.reuse, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2c30*/                   UIMAD UR4, UR4, UR8, URZ ;
        /*2c40*/                   IMAD R0, R0, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2c50*/                   FMUL R5, R5, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2c60*/               @P0 FMUL R23, R23, 0.25 ;
        /*2c70*/               @P3 FMUL R16, R16, 0.25 ;
        /*2c80*/               @P1 FMUL R24, R24, 0.25 ;
        /*2c90*/               @P4 FMUL R17, R17, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2ca0*/                   USHF.L.U32 UR5, UR4, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*2cb0*/                   F2F.BF16.F32 R6, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2cc0*/                   SHF.L.U32 R7, R0.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*2cd0*/                   F2F.BF16.F32 R8, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2ce0*/                   FSETP.GT.AND P2, PT, R3, -R4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*2cf0*/                   F2F.BF16.F32 R18, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2d00*/                   IADD3 R2, P5, P6, R7, UR5, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2d10*/                   HFMA2 R10, -RZ, RZ, 1.625, 0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 363
        /*2d20*/                   F2F.BF16.F32 R5, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2d30*/                   UIMAD.WIDE UR4, UR4, 0x2, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2d40*/                   MUFU.RCP R23, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2d50*/                   IMAD.HI R4, R0, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2d60*/                   MUFU.RCP R16, R16 ;
        /*2d70*/                   MUFU.RCP R24, R24 ;
        /*2d80*/                   MUFU.RCP R17, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2d90*/                   IADD3.X R3, PT, PT, R4, UR5, R11, P5, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2da0*/                   FSEL R0, R10.reuse, 1, P0 ;
        /*2db0*/                   FSEL R9, R10.reuse, 1, P1 ;
        /*2dc0*/                   FSEL R7, R10.reuse, 1, P3 ;
        /*2dd0*/                   FSEL R4, R10, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*2de0*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
        /*2df0*/                   SHF.L.U32 R6, R6, 0x10, RZ ;
        /*2e00*/                   SHF.L.U32 R10, R5, 0x10, RZ ;
        /*2e10*/                   SHF.L.U32 R18, R18, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2e20*/                   FMUL R0, R23, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2e30*/                   FSEL R5, R8, RZ, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2e40*/                   FMUL R7, R16, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2e50*/                   FSEL R6, R6, RZ, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2e60*/                   FMUL R9, R24, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2e70*/                   FSEL R10, R10, RZ, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2e80*/                   FMUL R4, R17, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 360
        /*2e90*/                   FSEL R11, R18, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 370
        /*2ea0*/                   FMUL R0, R0, R5 ;
        /*2eb0*/                   FMUL R7, R7, R6 ;
        /*2ec0*/                   FMUL R5, R9, R10 ;
        /*2ed0*/                   FMUL R6, R4, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 372
        /*2ee0*/                   IMAD.WIDE.U32 R2, R19, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 371
        /*2ef0*/                   F2FP.BF16.F32.PACK_AB R4, R7, R0 ;
        /*2f00*/                   F2FP.BF16.F32.PACK_AB R5, R6, R5 ;
        /*2f10*/                   STG.E.64 desc[UR12][R2.64], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 376
        /*2f20*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 318
        /*2f30*/                   EXIT ;
.L_x_0:
        /*2f40*/                   BRA `(.L_x_0);
        /*2f50*/                   NOP;
        /*2f60*/                   NOP;
        /*2f70*/                   NOP;
        /*2f80*/                   NOP;
        /*2f90*/                   NOP;
        /*2fa0*/                   NOP;
        /*2fb0*/                   NOP;
        /*2fc0*/                   NOP;
        /*2fd0*/                   NOP;
        /*2fe0*/                   NOP;
        /*2ff0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
