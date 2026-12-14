// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_grouped_gemma_rmsnorm_kernel/79dd6dc8.ptx
// PTX SHA-256 c4a69acc383e4161fb18d3cc3c4d7365640e14c915b828c47d44f8cb3d4dc935
// Resources are 39 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 16 dynamic shared bytes/CTA at launch.
// Map CTA to token and HC stream and load contiguous BF16 input and shared/per-stream weights. Shuffle and shared-memory exchange reduce the squared values. MUFU.RSQ produces inv-RMS, then FMA applies the Gemma affine before the BF16 global store.
//
// Source phases
//   L46  Compute the row and stream offsets. Weights can be stream-local or shared.
//   L55  Load the activation and affine weights with vectorized accesses.
//   L58  Reduce x squared across the CTA and compute reciprocal RMS.
//   L61  Apply the scale using an FMA and store the normalized row.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._grouped_gemma_rmsnorm_kernel --------------------------
	.section	.text._grouped_gemma_rmsnorm_kernel,"ax",@progbits
	.align	128
        .global         _grouped_gemma_rmsnorm_kernel
        .type           _grouped_gemma_rmsnorm_kernel,@function
        .size           _grouped_gemma_rmsnorm_kernel,(.L_x_1 - _grouped_gemma_rmsnorm_kernel)
        .other          _grouped_gemma_rmsnorm_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_grouped_gemma_rmsnorm_kernel:
.text._grouped_gemma_rmsnorm_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 26
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 41
        /*0010*/                   S2R R4, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 43
        /*0020*/                   LDCU.64 UR8, c[0x0][0x398] ;
	// Load the activation and affine weights with vectorized accesses.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 55
        /*0030*/                   LDC.64 R14, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 53
        /*0040*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 45
        /*0050*/                   S2R R13, SR_TID.X ;
        /*0060*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 43
        /*0070*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR8 ;
        /*0080*/                   SHF.R.U32.HI R0, RZ, 0x2, R4 ;
	// Compute the row and stream offsets. Weights can be stream-local or shared.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 46
        /*0090*/                   SHF.L.U32 R4, R4, 0xb, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 45
        /*00a0*/                   SHF.L.U32 R12, R13, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 55
        /*00b0*/                   IMAD R5, R0.reuse, UR4, RZ ;
        /*00c0*/                   IMAD.WIDE.U32 R2, R0, UR8, RZ ;
        /*00d0*/                   IADD3 R5, PT, PT, R3, R5, RZ ;
        /*00e0*/                   LEA R14, P0, R2, R14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 46
        /*00f0*/                   LOP3.LUT R3, R4, 0x1800, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 55
        /*0100*/                   LEA.HI.X R15, R2, R15, R5, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 46
        /*0110*/                   LOP3.LUT R12, R3, 0x3f8, R12, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 56
        /*0120*/                   LDC.64 R2, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 55
        /*0130*/                   IMAD.WIDE.U32 R14, R12, 0x2, R14 ;
	// Reduce x squared across the CTA and compute reciprocal RMS.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 58
        /*0140*/                   LDG.E.128 R8, desc[UR6][R14.64] ;
        /*0150*/                   LDG.E.128 R4, desc[UR6][R14.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0160*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 56
        /*0170*/                   IMAD.WIDE.U32 R2, R12, 0x2, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0180*/                   UMOV UR4, 0x400 ;
        /*0190*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 58
        /*01a0*/                   PRMT R17, R8, 0x7632, R17 ;
        /*01b0*/                   SHF.L.U32 R18, R8, 0x10, RZ ;
        /*01c0*/                   SHF.L.U32 R22, R9, 0x10, RZ ;
        /*01d0*/                   SHF.L.U32 R30, R11, 0x10, RZ ;
        /*01e0*/                   SHF.L.U32 R21, R5, 0x10, RZ ;
        /*01f0*/                   PRMT R8, R9, 0x7632, R8 ;
        /*0200*/                   PRMT R34, R11, 0x7632, R34 ;
        /*0210*/                   FMUL R9, R21, R21 ;
        /*0220*/                   PRMT R28, R5, 0x7632, R28 ;
        /*0230*/                   FMUL R5, R22, R22 ;
        /*0240*/                   PRMT R26, R7, 0x7632, R26 ;
        /*0250*/                   SHF.L.U32 R16, R10, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0260*/                   FFMA R19, R18, R18, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 58
        /*0270*/                   SHF.L.U32 R14, R4, 0x10, RZ ;
        /*0280*/                   SHF.L.U32 R25, R7, 0x10, RZ ;
        /*0290*/                   FMUL R7, R30, R30 ;
        /*02a0*/                   SHF.L.U32 R15, R17, 0x10, RZ ;
        /*02b0*/                   PRMT R36, R10, 0x7632, R36 ;
        /*02c0*/                   FMUL R11, R25, R25 ;
        /*02d0*/                   PRMT R32, R4, 0x7632, R32 ;
        /*02e0*/                   PRMT R20, R6, 0x7632, R20 ;
        /*02f0*/                   SHF.L.U32 R17, R8, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0300*/                   FFMA R8, R14, R14, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 58
        /*0310*/                   SHF.L.U32 R34, R34, 0x10, RZ ;
        /*0320*/                   SHF.L.U32 R28, R28, 0x10, RZ ;
        /*0330*/                   FMUL R4, R17, R17 ;
        /*0340*/                   SHF.L.U32 R26, R26, 0x10, RZ ;
        /*0350*/                   FMUL R5, R34, R34 ;
        /*0360*/                   SHF.L.U32 R24, R6, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0370*/                   FFMA R6, R16, R16, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 58
        /*0380*/                   SHF.L.U32 R36, R36, 0x10, RZ ;
        /*0390*/                   FMUL R7, R28, R28 ;
        /*03a0*/                   SHF.L.U32 R32, R32, 0x10, RZ ;
        /*03b0*/                   FMUL R9, R26, R26 ;
        /*03c0*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*03d0*/                   FFMA R11, R24, R24, R11 ;
        /*03e0*/                   FFMA R4, R15, R15, R4 ;
        /*03f0*/                   FFMA R5, R36, R36, R5 ;
        /*0400*/                   FFMA R7, R32, R32, R7 ;
        /*0410*/                   FFMA R10, R20, R20, R9 ;
        /*0420*/                   FADD R19, R19, R6 ;
        /*0430*/                   FADD R23, R4, R5 ;
        /*0440*/                   FADD R27, R8, R11 ;
        /*0450*/                   FADD R29, R7, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 59
        /*0460*/                   LDG.E.128 R8, desc[UR6][R2.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0470*/                   FADD R19, R19, R27 ;
        /*0480*/                   FADD R23, R23, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 59
        /*0490*/                   LDG.E.128 R4, desc[UR6][R2.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*04a0*/                   FADD R19, R19, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*04b0*/                   SHFL.BFLY PT, R23, R19, 0x10, 0x1f ;
        /*04c0*/                   SHF.R.U32.HI R3, RZ, 0x3, R13 ;
        /*04d0*/                   SHF.L.U32 R13, R13, 0x2, RZ ;
        /*04e0*/                   LOP3.LUT R3, R3, 0xc, RZ, 0xc0, !PT ;
        /*04f0*/                   LOP3.LUT R13, R13, 0xc, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0500*/                   FADD R23, R19, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0510*/                   SHFL.BFLY PT, R27, R23, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0520*/                   FADD R27, R23, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0530*/                   SHFL.BFLY PT, R29, R27, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0540*/                   FADD R29, R27, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 58
        /*0550*/                   HFMA2 R27, -RZ, RZ, 0.75, 0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0560*/                   SHFL.BFLY PT, R31, R29, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0570*/                   FADD R31, R29, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0580*/                   SHFL.BFLY PT, R2, R31, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0590*/                   FADD R2, R31, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*05a0*/                   STS [R3+UR4], R2 ;
        /*05b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*05c0*/                   LDS R13, [R13+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 43
        /*05d0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*05e0*/                   SHFL.BFLY PT, R19, R13, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*05f0*/                   FADD R19, R13, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0600*/                   SHFL.BFLY PT, R23, R19, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0610*/                   FADD R23, R19, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 58
        /*0620*/                   FFMA R27, R23, R27, 9.9999999747524270788e-07 ;
        /*0630*/                   MUFU.RSQ R27, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 60
        /*0640*/                   FMUL R23, R18, R27.reuse ;
        /*0650*/                   FMUL R18, R15, R27.reuse ;
        /*0660*/                   FMUL R3, R16, R27.reuse ;
        /*0670*/                   FMUL R19, R14, R27.reuse ;
        /*0680*/                   FMUL R22, R22, R27.reuse ;
        /*0690*/                   FMUL R17, R17, R27.reuse ;
        /*06a0*/                   FMUL R16, R36, R27.reuse ;
        /*06b0*/                   FMUL R2, R30, R27.reuse ;
        /*06c0*/                   FMUL R15, R34, R27.reuse ;
        /*06d0*/                   FMUL R14, R32, R27.reuse ;
        /*06e0*/                   FMUL R21, R21, R27.reuse ;
        /*06f0*/                   FMUL R13, R28, R27.reuse ;
        /*0700*/                   FMUL R24, R24, R27.reuse ;
        /*0710*/                   FMUL R20, R20, R27.reuse ;
        /*0720*/                   FMUL R25, R25, R27.reuse ;
        /*0730*/                   FMUL R26, R26, R27 ;
	// Apply the scale using an FMA and store the normalized row.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*0740*/                   SHF.L.U32 R28, R8, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 64
        /*0750*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*0760*/                   SHF.L.U32 R30, R10, 0x10, RZ ;
        /*0770*/                   SHF.L.U32 R31, R11, 0x10, RZ ;
        /*0780*/                   FFMA R23, R23, R28, R23 ;
        /*0790*/                   PRMT R27, R8, 0x7632, R27 ;
        /*07a0*/                   PRMT R8, R9.reuse, 0x7632, R8 ;
        /*07b0*/                   FFMA R28, R2, R31, R2 ;
        /*07c0*/                   SHF.L.U32 R29, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 65
        /*07d0*/                   IMAD R31, R0, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*07e0*/                   PRMT R9, R10, 0x7632, R9 ;
        /*07f0*/                   PRMT R10, R11, 0x7632, R10 ;
        /*0800*/                   FFMA R11, R3, R30, R3 ;
        /*0810*/                   SHF.L.U32 R32, R4, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 65
        /*0820*/                   LDC.64 R2, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*0830*/                   FFMA R22, R22, R29, R22 ;
        /*0840*/                   PRMT R30, R4, 0x7632, R30 ;
        /*0850*/                   PRMT R29, R5, 0x7632, R29 ;
        /*0860*/                   FFMA R19, R19, R32, R19 ;
        /*0870*/                   SHF.L.U32 R4, R5, 0x10, RZ ;
        /*0880*/                   SHF.L.U32 R5, R6, 0x10, RZ ;
        /*0890*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
        /*08a0*/                   FFMA R21, R21, R4, R21 ;
        /*08b0*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
        /*08c0*/                   FFMA R24, R24, R5, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 65
        /*08d0*/                   IMAD.WIDE.U32 R4, R0, UR9, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*08e0*/                   SHF.L.U32 R32, R7, 0x10, RZ ;
        /*08f0*/                   FFMA R17, R17, R8, R17 ;
        /*0900*/                   PRMT R6, R6, 0x7632, R6 ;
        /*0910*/                   FFMA R16, R16, R9, R16 ;
        /*0920*/                   PRMT R7, R7, 0x7632, R7 ;
        /*0930*/                   FFMA R25, R25, R32, R25 ;
        /*0940*/                   SHF.L.U32 R27, R27, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 65
        /*0950*/                   IADD3 R8, PT, PT, R5, R31, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*0960*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
        /*0970*/                   FFMA R18, R18, R27, R18 ;
        /*0980*/                   SHF.L.U32 R5, R30, 0x10, RZ ;
        /*0990*/                   SHF.L.U32 R0, R29, 0x10, RZ ;
        /*09a0*/                   FFMA R15, R15, R10, R15 ;
        /*09b0*/                   SHF.L.U32 R9, R6, 0x10, RZ ;
        /*09c0*/                   FFMA R14, R14, R5, R14 ;
        /*09d0*/                   SHF.L.U32 R7, R7, 0x10, RZ ;
        /*09e0*/                   FFMA R0, R13, R0, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 65
        /*09f0*/                   LEA R2, P0, R4, R2, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*0a00*/                   FFMA R9, R20, R9, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 65
        /*0a10*/                   F2FP.BF16.F32.PACK_AB R5, R17, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 61
        /*0a20*/                   FFMA R26, R26, R7, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 65
        /*0a30*/                   LEA.HI.X R3, R4, R3, R8, 0x1, P0 ;
        /*0a40*/                   F2FP.BF16.F32.PACK_AB R4, R18, R23 ;
        /*0a50*/                   F2FP.BF16.F32.PACK_AB R6, R16, R11 ;
        /*0a60*/                   IMAD.WIDE.U32 R2, R12, 0x2, R2 ;
        /*0a70*/                   F2FP.BF16.F32.PACK_AB R7, R15, R28 ;
        /*0a80*/                   F2FP.BF16.F32.PACK_AB R20, R14, R19 ;
        /*0a90*/                   F2FP.BF16.F32.PACK_AB R21, R0, R21 ;
        /*0aa0*/                   STG.E.128 desc[UR6][R2.64], R4 ;
        /*0ab0*/                   F2FP.BF16.F32.PACK_AB R22, R9, R24 ;
        /*0ac0*/                   F2FP.BF16.F32.PACK_AB R23, R26, R25 ;
        /*0ad0*/                   STG.E.128 desc[UR6][R2.64+0x800], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 26
        /*0ae0*/                   EXIT ;
.L_x_0:
        /*0af0*/                   BRA `(.L_x_0);
        /*0b00*/                   NOP;
        /*0b10*/                   NOP;
        /*0b20*/                   NOP;
        /*0b30*/                   NOP;
        /*0b40*/                   NOP;
        /*0b50*/                   NOP;
        /*0b60*/                   NOP;
        /*0b70*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
