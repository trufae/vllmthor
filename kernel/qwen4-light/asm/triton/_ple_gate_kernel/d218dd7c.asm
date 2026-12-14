// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_gate_kernel/d218dd7c.ptx
// PTX SHA-256 3e2ccbc9107514442dcdc5d2ee3a7099eec204dacb5eee10a93a0c43ec3d7bbd
// Resources are 64 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 16 dynamic shared bytes/CTA at launch.
// One CTA gates a single token and hyperconnection stream. It reduces key/query squares and applies separate Gemma-style RMSNorm weights.
//
// Source phases
//   L212  One CTA gates a single token and hyperconnection stream. It reduces key/query squares and applies separate Gemma-style RMSNorm weights.
//   L221  A reduction of the rounded normalized products feeds the signed square root and sigmoid. Shuffle, shared memory and barrier instructions implement the reductions.
//   L234  The final RMS reduction normalizes the gated value for convolution. Store both gated value and normalized convolution input with the source dtype boundaries.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._ple_gate_kernel    --------------------------
	.section	.text._ple_gate_kernel,"ax",@progbits
	.align	128
        .global         _ple_gate_kernel
        .type           _ple_gate_kernel,@function
        .size           _ple_gate_kernel,(.L_x_1 - _ple_gate_kernel)
        .other          _ple_gate_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_ple_gate_kernel:
.text._ple_gate_kernel:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 185
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 202
        /*0010*/                   S2R R0, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 206
        /*0020*/                   LDCU UR5, c[0x0][0x3c0] ;
	// One CTA gates a single token and hyperconnection stream. It reduces key/query squares and applies separate Gemma-style RMSNorm weights.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 212
        /*0030*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 210
        /*0040*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 204
        /*0050*/                   S2R R51, SR_TID.X ;
        /*0060*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 203
        /*0070*/                   S2R R5, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 210
        /*0080*/                   LDCU UR8, c[0x0][0x3c4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 206
        /*0090*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 212
        /*00a0*/                   IMAD.WIDE.U32 R2, R0, UR5, RZ ;
        /*00b0*/                   IMAD R7, R0, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 204
        /*00c0*/                   SHF.L.U32 R4, R51, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 212
        /*00d0*/                   LEA R8, P0, R2, R8, 0x1 ;
        /*00e0*/                   IADD3 R3, PT, PT, R3, R7, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 204
        /*00f0*/                   LOP3.LUT R4, R4, 0x3f8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 212
        /*0100*/                   LEA.HI.X R9, R2, R9, R3, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 206
        /*0110*/                   LEA R2, R5, R4, 0xb ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 213
        /*0120*/                   LDC.64 R4, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 212
        /*0130*/                   IMAD.WIDE.U32 R8, R2, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0140*/                   LDG.E.128 R24, desc[UR6][R8.64] ;
        /*0150*/                   LDG.E.128 R28, desc[UR6][R8.64+0x800] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 213
        /*0160*/                   LDC.64 R8, c[0x0][0x398] ;
        /*0170*/                   IMAD.WIDE.U32 R4, R0, 0x4000, R4 ;
        /*0180*/                   IMAD.WIDE.U32 R10, R2, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0190*/                   LDG.E.128 R16, desc[UR6][R10.64] ;
        /*01a0*/                   LDG.E.128 R4, desc[UR6][R10.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*01b0*/                   S2UR UR5, SR_CgaCtaId ;
        /*01c0*/                   UMOV UR4, 0x400 ;
        /*01d0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*01e0*/                   PRMT R35, R24.reuse, 0x7632, R35 ;
        /*01f0*/                   SHF.L.U32 R38, R24, 0x10, RZ ;
        /*0200*/                   PRMT R3, R25.reuse, 0x7632, R3 ;
        /*0210*/                   SHF.L.U32 R25, R25, 0x10, RZ ;
        /*0220*/                   PRMT R12, R26.reuse, 0x7632, R12 ;
        /*0230*/                   SHF.L.U32 R24, R26, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0240*/                   FMUL R11, R25, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0250*/                   PRMT R13, R27.reuse, 0x7632, R13 ;
        /*0260*/                   SHF.L.U32 R37, R27, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0270*/                   FFMA R20, R38, R38, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0280*/                   PRMT R26, R29, 0x7632, R26 ;
        /*0290*/                   PRMT R33, R31, 0x7632, R33 ;
        /*02a0*/                   SHF.L.U32 R27, R29, 0x10, RZ ;
        /*02b0*/                   PRMT R32, R30.reuse, 0x7632, R32 ;
        /*02c0*/                   SHF.L.U32 R29, R30, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*02d0*/                   FMUL R15, R27, R27 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*02e0*/                   SHF.L.U32 R30, R13, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*02f0*/                   FMUL R13, R37, R37 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0300*/                   PRMT R36, R28, 0x7632, R36 ;
        /*0310*/                   SHF.L.U32 R34, R31, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0320*/                   FFMA R21, R24, R24, R13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0330*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
        /*0340*/                   SHF.L.U32 R26, R26, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0350*/                   FMUL R14, R34, R34 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0360*/                   SHF.L.U32 R33, R33, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0370*/                   FMUL R10, R3, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0380*/                   SHF.L.U32 R28, R28, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0390*/                   FMUL R11, R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*03a0*/                   SHF.L.U32 R31, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*03b0*/                   FMUL R12, R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*03c0*/                   SHF.L.U32 R35, R35, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*03d0*/                   FMUL R13, R33, R33 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*03e0*/                   SHF.L.U32 R36, R36, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*03f0*/                   FFMA R22, R28, R28, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0400*/                   SHF.L.U32 R32, R32, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0410*/                   FFMA R15, R31, R31, R12 ;
        /*0420*/                   FFMA R23, R29, R29, R14 ;
        /*0430*/                   FFMA R10, R35, R35, R10 ;
        /*0440*/                   FFMA R11, R36, R36, R11 ;
        /*0450*/                   FFMA R12, R32, R32, R13 ;
        /*0460*/                   FADD R20, R20, R21 ;
        /*0470*/                   FADD R10, R10, R15 ;
        /*0480*/                   FADD R23, R22, R23 ;
        /*0490*/                   FADD R11, R11, R12 ;
        /*04a0*/                   FADD R20, R20, R23 ;
        /*04b0*/                   FADD R11, R10, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 214
        /*04c0*/                   IMAD.WIDE.U32 R22, R2, 0x2, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*04d0*/                   FADD R40, R20, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*04e0*/                   LDG.E.128 R8, desc[UR6][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*04f0*/                   PRMT R48, R19.reuse, 0x7632, R48 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*0500*/                   LDC.64 R20, c[0x0][0x3a0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0510*/                   SHFL.BFLY PT, R13, R40, 0x10, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0520*/                   SHF.L.U32 R49, R19, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0530*/                   FADD R43, R40, R13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0540*/                   SHF.L.U32 R40, R17, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0550*/                   LDG.E.128 R12, desc[UR6][R22.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0560*/                   SHFL.BFLY PT, R42, R43, 0x8, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0570*/                   SHF.L.U32 R39, R16, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0580*/                   FMUL R46, R40, R40 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0590*/                   PRMT R50, R18.reuse, 0x7632, R50 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*05a0*/                   FMUL R52, R49, R49 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*05b0*/                   SHF.L.U32 R41, R18, 0x10, RZ ;
        /*05c0*/                   SHF.L.U32 R48, R48, 0x10, RZ ;
        /*05d0*/                   PRMT R44, R17, 0x7632, R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*05e0*/                   FFMA R46, R39, R39, R46 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*05f0*/                   SHF.L.U32 R50, R50, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0600*/                   FFMA R55, R41, R41, R52 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0610*/                   SHF.L.U32 R44, R44, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0620*/                   FADD R55, R46, R55 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0630*/                   SHF.L.U32 R46, R5, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0640*/                   FMUL R23, R44, R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0650*/                   FADD R57, R43, R42.reuse ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0660*/                   PRMT R42, R16, 0x7632, R42 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0670*/                   FMUL R43, R48, R48 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0680*/                   SHF.L.U32 R42, R42, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0690*/                   FFMA R56, R50, R50, R43 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*06a0*/                   SHF.L.U32 R43, R7, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*06b0*/                   FMUL R52, R46, R46 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*06c0*/                   SHF.L.U32 R47, R4, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*06d0*/                   FFMA R23, R42, R42, R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*06e0*/                   SHF.L.U32 R45, R6, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*06f0*/                   FMUL R54, R43, R43 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0700*/                   SHFL.BFLY PT, R22, R57, 0x4, 0x1f ;
        /*0710*/                   FADD R56, R23, R56 ;
        /*0720*/                   FFMA R52, R47, R47, R52 ;
        /*0730*/                   FFMA R23, R45, R45, R54 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0740*/                   PRMT R53, R5, 0x7632, R53 ;
        /*0750*/                   PRMT R7, R7, 0x7632, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0760*/                   FADD R58, R52, R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*0770*/                   PRMT R54, R4, 0x7632, R54 ;
        /*0780*/                   PRMT R52, R6, 0x7632, R52 ;
        /*0790*/                   SHF.L.U32 R53, R53, 0x10, RZ ;
        /*07a0*/                   SHF.L.U32 R7, R7, 0x10, RZ ;
        /*07b0*/                   SHF.L.U32 R54, R54, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*07c0*/                   FMUL R5, R53, R53 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 216
        /*07d0*/                   SHF.L.U32 R52, R52, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*07e0*/                   FMUL R59, R7, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 215
        /*07f0*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0800*/                   FFMA R5, R54, R54, R5 ;
        /*0810*/                   FFMA R6, R52, R52, R59 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0820*/                   LDG.E.128 R16, desc[UR6][R20.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0830*/                   FADD R5, R5, R6 ;
        /*0840*/                   FADD R55, R55, R58 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0850*/                   FADD R57, R57, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0860*/                   FADD R56, R56, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0870*/                   LDG.E.128 R20, desc[UR6][R20.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0880*/                   FADD R56, R55, R56 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0890*/                   SHFL.BFLY PT, R4, R57, 0x2, 0x1f ;
        /*08a0*/                   SHFL.BFLY PT, R55, R56, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*08b0*/                   FADD R4, R57, R4 ;
        /*08c0*/                   FADD R57, R56, R55 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*08d0*/                   SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
        /*08e0*/                   SHFL.BFLY PT, R58, R57, 0x8, 0x1f ;
        /*08f0*/                   SHF.R.U32.HI R6, RZ, 0x3, R51 ;
        /*0900*/                   LOP3.LUT R6, R6, 0xc, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0910*/                   FADD R55, R4, R5 ;
        /*0920*/                   FADD R58, R57, R58 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0930*/                   STS [R6+UR4], R55 ;
        /*0940*/                   SHFL.BFLY PT, R57, R58, 0x4, 0x1f ;
        /*0950*/                   SHF.L.U32 R5, R51, 0x2, RZ ;
        /*0960*/                   LOP3.LUT R5, R5, 0xc, RZ, 0xc0, !PT ;
        /*0970*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0980*/                   FADD R59, R58, R57 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0990*/                   LDS R51, [R5+UR4] ;
        /*09a0*/                   SHFL.BFLY PT, R60, R59, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*09b0*/                   FADD R60, R59, R60 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09c0*/                   SHFL.BFLY PT, R55, R60, 0x1, 0x1f ;
        /*09d0*/                   SHFL.BFLY PT, R4, R51, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*09e0*/                   FADD R61, R60, R55 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*09f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0a00*/                   FADD R56, R51, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0a10*/                   LDC R4, c[0x0][0x3c8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0a20*/                   SHFL.BFLY PT, R57, R56, 0x1, 0x1f ;
        /*0a30*/                   STS [R6+UR4], R61 ;
        /*0a40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0a50*/                   FADD R57, R56, R57 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0a60*/                   FFMA R57, R57, 0.00048828125, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0a70*/                   LDS R55, [R5+UR4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0a80*/                   MUFU.RSQ R51, R57 ;
        /*0a90*/                   FMUL R38, R38, R51.reuse ;
        /*0aa0*/                   FMUL R35, R35, R51.reuse ;
        /*0ab0*/                   FMUL R25, R25, R51.reuse ;
        /*0ac0*/                   FMUL R3, R3, R51.reuse ;
        /*0ad0*/                   FMUL R24, R24, R51.reuse ;
        /*0ae0*/                   FMUL R31, R31, R51.reuse ;
        /*0af0*/                   FMUL R37, R37, R51.reuse ;
        /*0b00*/                   FMUL R30, R30, R51.reuse ;
        /*0b10*/                   FMUL R28, R28, R51.reuse ;
        /*0b20*/                   FMUL R36, R36, R51.reuse ;
        /*0b30*/                   FMUL R27, R27, R51.reuse ;
        /*0b40*/                   FMUL R26, R26, R51.reuse ;
        /*0b50*/                   FMUL R29, R29, R51.reuse ;
        /*0b60*/                   FMUL R32, R32, R51.reuse ;
        /*0b70*/                   FMUL R34, R34, R51.reuse ;
        /*0b80*/                   FMUL R33, R33, R51 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0b90*/                   PRMT R51, R8, 0x7632, R51 ;
        /*0ba0*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
        /*0bb0*/                   SHF.L.U32 R51, R51, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0bc0*/                   SHFL.BFLY PT, R56, R55, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0bd0*/                   FADD R57, R8, 1 ;
        /*0be0*/                   FADD R8, R51, 1 ;
        /*0bf0*/                   FMUL R35, R35, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0c00*/                   SHF.L.U32 R8, R9.reuse, 0x10, RZ ;
        /*0c10*/                   PRMT R9, R9, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0c20*/                   FADD R8, R8, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0c30*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0c40*/                   FMUL R25, R25, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0c50*/                   PRMT R8, R10.reuse, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0c60*/                   FADD R58, R9, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0c70*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
        /*0c80*/                   SHF.L.U32 R9, R8, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0c90*/                   FADD R55, R55, R56 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0ca0*/                   FADD R51, R10, 1 ;
        /*0cb0*/                   FADD R10, R9, 1 ;
        /*0cc0*/                   FMUL R31, R31, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*0cd0*/                   SHFL.BFLY PT, R10, R55, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0ce0*/                   SHF.L.U32 R9, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0cf0*/                   FMUL R8, R3, R58 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0d00*/                   PRMT R3, R11, 0x7632, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0d10*/                   FADD R9, R9, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0d20*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
        /*0d30*/                   PRMT R12, R12, 0x7632, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0d40*/                   FMUL R28, R28, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0d50*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
        /*0d60*/                   PRMT R9, R13, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0d70*/                   FADD R3, R3, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0d80*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0d90*/                   FADD R56, R11, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0da0*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0db0*/                   FMUL R24, R24, R51 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0dc0*/                   SHF.L.U32 R11, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0dd0*/                   FMUL R30, R30, R3 ;
        /*0de0*/                   FADD R51, R12, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0df0*/                   PRMT R3, R14, 0x7632, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0e00*/                   FADD R12, R13, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*0e10*/                   FADD R55, R55, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0e20*/                   FADD R13, R11, 1 ;
        /*0e30*/                   FMUL R11, R36, R51 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0e40*/                   SHF.L.U32 R51, R3, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0e50*/                   FFMA R3, R55, 0.00048828125, R4 ;
        /*0e60*/                   MUFU.RSQ R3, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0e70*/                   FMUL R27, R27, R12 ;
        /*0e80*/                   PRMT R12, R17.reuse, 0x7632, R12 ;
        /*0e90*/                   FMUL R26, R26, R13 ;
        /*0ea0*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
        /*0eb0*/                   FADD R51, R51, 1 ;
        /*0ec0*/                   PRMT R13, R18, 0x7632, R13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0ed0*/                   PRMT R9, R15, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0ee0*/                   PRMT R10, R16, 0x7632, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0ef0*/                   SHF.L.U32 R15, R15, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0f00*/                   FADD R17, R17, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0f10*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
        /*0f20*/                   FMUL R32, R32, R51 ;
        /*0f30*/                   SHF.L.U32 R36, R18, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0f40*/                   FMUL R40, R40, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0f50*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
        /*0f60*/                   PRMT R18, R19, 0x7632, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0f70*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*0f80*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
        /*0f90*/                   FADD R15, R15, 1 ;
        /*0fa0*/                   PRMT R51, R23, 0x7632, R51 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0fb0*/                   FMUL R39, R39, R3.reuse ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 217
        /*0fc0*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*0fd0*/                   FMUL R42, R42, R3.reuse ;
        /*0fe0*/                   FMUL R44, R44, R3.reuse ;
        /*0ff0*/                   FMUL R41, R41, R3.reuse ;
        /*1000*/                   FMUL R50, R50, R3.reuse ;
        /*1010*/                   FMUL R49, R49, R3.reuse ;
        /*1020*/                   FMUL R48, R48, R3.reuse ;
        /*1030*/                   FMUL R47, R47, R3.reuse ;
        /*1040*/                   FMUL R54, R54, R3.reuse ;
        /*1050*/                   FMUL R46, R46, R3.reuse ;
        /*1060*/                   FMUL R53, R53, R3.reuse ;
        /*1070*/                   FMUL R45, R45, R3.reuse ;
        /*1080*/                   FMUL R52, R52, R3.reuse ;
        /*1090*/                   FMUL R43, R43, R3 ;
        /*10a0*/                   FMUL R40, R40, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*10b0*/                   FMUL R37, R37, R56 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*10c0*/                   FADD R16, R16, 1 ;
        /*10d0*/                   FMUL R3, R7, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*10e0*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*10f0*/                   FADD R17, R13, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1100*/                   SHF.L.U32 R18, R18, 0x10, RZ ;
        /*1110*/                   FADD R56, R9, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1120*/                   FADD R7, R10, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1130*/                   SHF.L.U32 R51, R51, 0x10, RZ ;
        /*1140*/                   FMUL R34, R34, R15 ;
        /*1150*/                   PRMT R9, R20, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1160*/                   FADD R36, R36, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1170*/                   SHF.L.U32 R19, R19, 0x10, RZ ;
        /*1180*/                   FADD R14, R14, 1 ;
        /*1190*/                   PRMT R15, R22, 0x7632, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*11a0*/                   FMUL R16, R39, R16 ;
        /*11b0*/                   FMUL R50, R50, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*11c0*/                   FMUL R38, R38, R57 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*11d0*/                   FMUL R7, R42, R7 ;
        /*11e0*/                   FADD R39, R12, 1 ;
        /*11f0*/                   FADD R17, R18, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1200*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1210*/                   FMUL R41, R41, R36 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1220*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1230*/                   FADD R12, R51, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1240*/                   SHF.L.U32 R15, R15, 0x10, RZ ;
        /*1250*/                   FMUL R29, R29, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1260*/                   FADD R10, R19, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1270*/                   PRMT R14, R21, 0x7632, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1280*/                   FMUL R48, R48, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1290*/                   SHF.L.U32 R22, R22, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*12a0*/                   FMUL R17, R3, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*12b0*/                   F2FP.BF16.F32.PACK_AB R35, R35, R38 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*12c0*/                   FMUL R13, R44, R39 ;
        /*12d0*/                   F2FP.BF16.F32.PACK_AB R7, R7, R16 ;
        /*12e0*/                   FADD R20, R20, 1 ;
        /*12f0*/                   FADD R9, R9, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1300*/                   F2FP.BF16.F32.PACK_AB R24, R31, R24 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1310*/                   FMUL R49, R49, R10 ;
        /*1320*/                   F2FP.BF16.F32.PACK_AB R12, R50, R41 ;
        /*1330*/                   FADD R15, R15, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1340*/                   SHF.L.U32 R21, R21, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1350*/                   FADD R22, R22, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1360*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1370*/                   FMUL R47, R47, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1380*/                   SHF.L.U32 R23, R23, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1390*/                   FMUL R54, R54, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*13a0*/                   F2FP.BF16.F32.PACK_AB R8, R8, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*13b0*/                   HFMA2.BF16_V2 R35, R35, R7, -RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*13c0*/                   F2FP.BF16.F32.PACK_AB R13, R13, R40 ;
        /*13d0*/                   FMUL R52, R52, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*13e0*/                   F2FP.BF16.F32.PACK_AB R30, R30, R37 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*13f0*/                   HFMA2.BF16_V2 R24, R24, R12, -RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1400*/                   F2FP.BF16.F32.PACK_AB R15, R48, R49 ;
        /*1410*/                   FADD R21, R21, 1 ;
        /*1420*/                   FADD R14, R14, 1 ;
        /*1430*/                   FMUL R45, R45, R22 ;
        /*1440*/                   FADD R10, R23, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1450*/                   F2FP.BF16.F32.PACK_AB R11, R11, R28 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*1460*/                   HMUL2.BF16_V2 R8, R8, R13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1470*/                   F2FP.BF16.F32.PACK_AB R47, R54, R47 ;
        /*1480*/                   FMUL R46, R46, R21 ;
        /*1490*/                   FMUL R53, R53, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*14a0*/                   HMUL2.BF16_V2 R15, R30, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*14b0*/                   F2FP.BF16.F32.PACK_AB R29, R32, R29 ;
        /*14c0*/                   FMUL R33, R33, R56 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*14d0*/                   F2FP.BF16.F32.PACK_AB R45, R52, R45 ;
        /*14e0*/                   FMUL R10, R43, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*14f0*/                   PRMT R7, R35, 0x7632, R7 ;
        /*1500*/                   HFMA2.BF16_V2 R47, R11, R47, -RZ ;
        /*1510*/                   PRMT R9, R8, 0x7632, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1520*/                   F2FP.BF16.F32.PACK_AB R26, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1530*/                   F2FP.BF16.F32.PACK_AB R13, R53, R46 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*1540*/                   PRMT R11, R24, 0x7632, R11 ;
        /*1550*/                   PRMT R12, R15, 0x7632, R12 ;
        /*1560*/                   HFMA2.BF16_V2 R29, R29, R45, -RZ ;
        /*1570*/                   PRMT R3, R35, 0x7610, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 218
        /*1580*/                   F2FP.BF16.F32.PACK_AB R33, R33, R34 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 219
        /*1590*/                   F2FP.BF16.F32.PACK_AB R17, R17, R10 ;
	// A reduction of the rounded normalized products feeds the signed square root and sigmoid. Shuffle, shared memory and barrier instructions implement the reductions.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 221
        /*15a0*/                   SHF.L.U32 R7, R7, 0x10, RZ ;
        /*15b0*/                   SHF.L.U32 R10, R9, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*15c0*/                   HMUL2.BF16_V2 R13, R26, R13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 221
        /*15d0*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
        /*15e0*/                   SHF.L.U32 R12, R12, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*15f0*/                   HMUL2.BF16_V2 R33, R33, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 221
        /*1600*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
        /*1610*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1620*/                   FADD R19, R7, R10 ;
        /*1630*/                   FADD R20, R11, R12.reuse ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*1640*/                   PRMT R7, R15, 0x7610, R7 ;
        /*1650*/                   PRMT R12, R13, 0x7632, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1660*/                   FADD R17, R3, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*1670*/                   PRMT R11, R13, 0x7610, R11 ;
        /*1680*/                   PRMT R3, R24, 0x7610, R3 ;
        /*1690*/                   PRMT R10, R47, 0x7632, R10 ;
        /*16a0*/                   PRMT R9, R47, 0x7610, R9 ;
        /*16b0*/                   PRMT R14, R29, 0x7632, R14 ;
        /*16c0*/                   PRMT R16, R33, 0x7632, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*16d0*/                   FADD R19, R19, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*16e0*/                   PRMT R13, R29, 0x7610, R13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 210
        /*16f0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 220
        /*1700*/                   PRMT R15, R33, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*1710*/                   LDC.64 R24, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 221
        /*1720*/                   SHF.L.U32 R8, R7, 0x10, RZ ;
        /*1730*/                   SHF.L.U32 R7, R12, 0x10, RZ ;
        /*1740*/                   SHF.L.U32 R12, R11, 0x10, RZ ;
        /*1750*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
        /*1760*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
        /*1770*/                   SHF.L.U32 R9, R9, 0x10, RZ ;
        /*1780*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
        /*1790*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
        /*17a0*/                   SHF.L.U32 R18, R15, 0x10, RZ ;
        /*17b0*/                   SHF.L.U32 R11, R16, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*17c0*/                   FADD R8, R3, R8 ;
        /*17d0*/                   FADD R7, R10, R7 ;
        /*17e0*/                   FADD R9, R9, R12 ;
        /*17f0*/                   FADD R18, R13, R18 ;
        /*1800*/                   FADD R14, R14, R11 ;
        /*1810*/                   FADD R8, R17, R8 ;
        /*1820*/                   FADD R9, R9, R18 ;
        /*1830*/                   FADD R14, R7, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 230
        /*1840*/                   LDC.64 R16, c[0x0][0x388] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1850*/                   FADD R8, R8, R9 ;
        /*1860*/                   FADD R19, R19, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1870*/                   FADD R8, R8, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1880*/                   SHFL.BFLY PT, R3, R8, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1890*/                   FADD R3, R8, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*18a0*/                   SHFL.BFLY PT, R10, R3, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*18b0*/                   FADD R10, R3, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*18c0*/                   SHFL.BFLY PT, R7, R10, 0x4, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 204
        /*18d0*/                   S2R R9, SR_TID.X ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*18e0*/                   FADD R7, R10, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*18f0*/                   SHFL.BFLY PT, R12, R7, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 230
        /*1900*/                   IMAD R3, R0.reuse, UR5, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1910*/                   FADD R12, R7, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1920*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1930*/                   SHFL.BFLY PT, R11, R12, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 204
        /*1940*/                   SHF.L.U32 R13, R9, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 230
        /*1950*/                   IMAD.WIDE.U32 R8, R0, UR8, RZ ;
        /*1960*/                   LEA R16, P0, R8, R16, 0x1 ;
        /*1970*/                   IADD3 R3, PT, PT, R9, R3, RZ ;
        /*1980*/                   LEA.HI.X R8, R8, R17, R3, 0x1, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1990*/                   FADD R3, R12, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*19a0*/                   STS [R6+UR4], R3 ;
        /*19b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 204
        /*19c0*/                   LOP3.LUT R13, R13, 0x3f8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 230
        /*19d0*/                   LEA R16, P1, R13, R16, 0x1 ;
        /*19e0*/                   LEA.HI.X R17, R13, R8, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*19f0*/                   LDG.E.128 R8, desc[UR6][R16.64] ;
        /*1a00*/                   LDG.E.128 R12, desc[UR6][R16.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a10*/                   LDS R7, [R5+UR4] ;
        /*1a20*/                   SHFL.BFLY PT, R18, R7, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a30*/                   FADD R18, R7, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a40*/                   SHFL.BFLY PT, R19, R18, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1a50*/                   FADD R19, R18, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 221
        /*1a60*/                   F2F.BF16.F32 R19, R19 ;
        /*1a70*/                   SHF.L.U32 R20, R19, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 222
        /*1a80*/                   FMUL R20, R20, 0.022097086533904075623 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 223
        /*1a90*/                   F2FP.BF16.F32.PACK_AB R3, RZ, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 226
        /*1aa0*/                   HFMA2.BF16_V2 R3, -RZ.H0_H0, RZ.H0_H0, |R3|.H0_H0 ;
        /*1ab0*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
        /*1ac0*/                   FMNMX R7, R3, 9.9999999747524270788e-07, !PT ;
        /*1ad0*/                   MUFU.SQRT R7, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 224
        /*1ae0*/                   FSETP.LT.AND P0, PT, R20, -4.591774807899560578e-41, PT ;
        /*1af0*/                   SEL R3, RZ, 0xffffffff, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 225
        /*1b00*/                   FSETP.GT.AND P0, PT, R20, 4.591774807899560578e-41, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 226
        /*1b10*/                   F2F.BF16.F32 R16, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 224
        /*1b20*/                   I2FP.F32.S32 R3, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 225
        /*1b30*/                   FSEL R3, R3, 1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 227
        /*1b40*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1b50*/                   FMUL R3, R3, R16 ;
        /*1b60*/                   FMUL R3, R3, -1.4426950216293334961 ;
        /*1b70*/                   FSETP.GEU.AND P0, PT, R3, -126, PT ;
        /*1b80*/              @!P0 FMUL R3, R3, 0.5 ;
        /*1b90*/                   MUFU.EX2 R7, R3 ;
        /*1ba0*/              @!P0 FMUL R7, R7, R7 ;
        /*1bb0*/                   FADD R7, R7, 1 ;
        /*1bc0*/                   FSETP.GT.AND P0, PT, R7, 8.50705917302346158658e+37, PT ;
        /*1bd0*/               @P0 FMUL R7, R7, 0.25 ;
        /*1be0*/                   MUFU.RCP R7, R7 ;
        /*1bf0*/                   MOV R16, 0x3e800000 ;
        /*1c00*/                   FSEL R16, R16, 1, P0 ;
        /*1c10*/                   FMUL R16, R7, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 228
        /*1c20*/                   F2FP.BF16.F32.PACK_AB R16, RZ, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 231
        /*1c30*/                   HMUL2.BF16_V2 R9, R16.reuse.H0_H0, R9 ;
        /*1c40*/                   HMUL2.BF16_V2 R11, R16.reuse.H0_H0, R11 ;
        /*1c50*/                   HMUL2.BF16_V2 R7, R16.reuse.H0_H0, R13 ;
        /*1c60*/                   HMUL2.BF16_V2 R19, R16.reuse.H0_H0, R15 ;
        /*1c70*/                   PRMT R26, R9, 0x7632, R26 ;
        /*1c80*/                   HMUL2.BF16_V2 R10, R16.reuse.H0_H0, R10 ;
        /*1c90*/                   PRMT R28, R11, 0x7632, R28 ;
        /*1ca0*/                   HMUL2.BF16_V2 R8, R16.reuse.H0_H0, R8 ;
        /*1cb0*/                   PRMT R30, R7, 0x7632, R30 ;
        /*1cc0*/                   HMUL2.BF16_V2 R18, R16.reuse.H0_H0, R14 ;
        /*1cd0*/                   PRMT R20, R19, 0x7632, R20 ;
        /*1ce0*/                   HMUL2.BF16_V2 R17, R16.H0_H0, R12 ;
        /*1cf0*/                   PRMT R27, R10, 0x7632, R27 ;
        /*1d00*/                   PRMT R13, R9, 0x5410, R26 ;
        /*1d10*/                   PRMT R3, R8, 0x7632, R3 ;
        /*1d20*/                   PRMT R31, R18, 0x7632, R31 ;
        /*1d30*/                   PRMT R15, R11, 0x5410, R28 ;
        /*1d40*/                   PRMT R9, R7, 0x5410, R30 ;
        /*1d50*/                   PRMT R16, R17, 0x7632, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1d60*/                   SHF.L.U32 R26, R26, 0x10, RZ ;
        /*1d70*/                   SHF.L.U32 R28, R28, 0x10, RZ ;
        /*1d80*/                   SHF.L.U32 R30, R30, 0x10, RZ ;
        /*1d90*/                   SHF.L.U32 R7, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 231
        /*1da0*/                   PRMT R11, R19, 0x5410, R20 ;
        /*1db0*/                   PRMT R14, R10, 0x5410, R27 ;
        /*1dc0*/                   PRMT R12, R8, 0x5410, R3 ;
        /*1dd0*/                   PRMT R10, R18, 0x5410, R31 ;
	// The final RMS reduction normalizes the gated value for convolution. Store both gated value and normalized convolution input with the source dtype boundaries.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*1de0*/                   FMUL R18, R28, R28 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1df0*/                   SHF.L.U32 R3, R3, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*1e00*/                   FMUL R20, R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1e10*/                   SHF.L.U32 R27, R27, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*1e20*/                   FMUL R22, R7, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 231
        /*1e30*/                   PRMT R8, R17, 0x5410, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1e40*/                   SHF.L.U32 R29, R16, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*1e50*/                   FMUL R16, R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1e60*/                   SHF.L.U32 R31, R31, 0x10, RZ ;
        /*1e70*/                   SHF.L.U32 R38, R13, 0x10, RZ ;
        /*1e80*/                   SHF.L.U32 R36, R15, 0x10, RZ ;
        /*1e90*/                   SHF.L.U32 R34, R9, 0x10, RZ ;
        /*1ea0*/                   SHF.L.U32 R32, R11, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1eb0*/                   FFMA R17, R3, R3, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1ec0*/                   SHF.L.U32 R39, R12, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1ed0*/                   FFMA R40, R27, R27, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1ee0*/                   SHF.L.U32 R37, R14, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1ef0*/                   FFMA R21, R29, R29, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1f00*/                   SHF.L.U32 R35, R8, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1f10*/                   FFMA R42, R31, R31, R22 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 232
        /*1f20*/                   SHF.L.U32 R33, R10, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*1f30*/                   FMUL R16, R38, R38 ;
        /*1f40*/                   FMUL R18, R36, R36 ;
        /*1f50*/                   FMUL R20, R34, R34 ;
        /*1f60*/                   FMUL R22, R32, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1f70*/                   FFMA R16, R39, R39, R16 ;
        /*1f80*/                   FFMA R19, R37, R37, R18 ;
        /*1f90*/                   FFMA R20, R35, R35, R20 ;
        /*1fa0*/                   FFMA R23, R33, R33, R22 ;
        /*1fb0*/                   FADD R41, R17, R40 ;
        /*1fc0*/                   FADD R40, R16, R19 ;
        /*1fd0*/                   FADD R42, R21, R42 ;
        /*1fe0*/                   FADD R43, R20, R23 ;
        /*1ff0*/                   FADD R41, R41, R42 ;
        /*2000*/                   FADD R40, R40, R43 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2010*/                   FADD R40, R40, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2020*/                   SHFL.BFLY PT, R41, R40, 0x10, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2030*/                   FADD R41, R40, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2040*/                   SHFL.BFLY PT, R42, R41, 0x8, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2050*/                   FADD R42, R41, R42 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2060*/                   SHFL.BFLY PT, R43, R42, 0x4, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2070*/                   FADD R43, R42, R43 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2080*/                   SHFL.BFLY PT, R44, R43, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2090*/                   IMAD.WIDE.U32 R24, R2, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 236
        /*20a0*/                   LDG.E.128 R20, desc[UR6][R24.64] ;
        /*20b0*/                   LDG.E.128 R16, desc[UR6][R24.64+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20c0*/                   FADD R44, R43, R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*20d0*/                   SHFL.BFLY PT, R25, R44, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*20e0*/                   FADD R25, R44, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*20f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2100*/                   STS [R6+UR4], R25 ;
        /*2110*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2120*/                   LDS R5, [R5+UR4] ;
        /*2130*/                   SHFL.BFLY PT, R24, R5, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2140*/                   FADD R40, R5, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2150*/                   SHFL.BFLY PT, R41, R40, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2160*/                   FADD R41, R40, R41 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2170*/                   FFMA R41, R41, 0.00048828125, R4 ;
        /*2180*/                   MUFU.RSQ R4, R41 ;
        /*2190*/                   FMUL R24, R26, R4.reuse ;
        /*21a0*/                   FMUL R25, R27, R4.reuse ;
        /*21b0*/                   FMUL R26, R28, R4.reuse ;
        /*21c0*/                   FMUL R27, R29, R4.reuse ;
        /*21d0*/                   FMUL R39, R39, R4.reuse ;
        /*21e0*/                   FMUL R3, R3, R4.reuse ;
        /*21f0*/                   FMUL R38, R38, R4.reuse ;
        /*2200*/                   FMUL R37, R37, R4.reuse ;
        /*2210*/                   FMUL R36, R36, R4.reuse ;
        /*2220*/                   FMUL R35, R35, R4.reuse ;
        /*2230*/                   FMUL R34, R34, R4.reuse ;
        /*2240*/                   FMUL R28, R30, R4.reuse ;
        /*2250*/                   FMUL R33, R33, R4.reuse ;
        /*2260*/                   FMUL R31, R31, R4.reuse ;
        /*2270*/                   FMUL R32, R32, R4.reuse ;
        /*2280*/                   FMUL R29, R7, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2290*/                   SHF.L.U32 R4, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 238
        /*22a0*/                   LDC.64 R6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*22b0*/                   SHF.L.U32 R5, R21, 0x10, RZ ;
        /*22c0*/                   PRMT R40, R22, 0x7632, R40 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*22d0*/                   FADD R4, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*22e0*/                   SHF.L.U32 R22, R22, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*22f0*/                   FADD R5, R5, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2300*/                   PRMT R41, R20, 0x7632, R41 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2310*/                   FMUL R39, R39, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2320*/                   PRMT R20, R16, 0x7632, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2330*/                   FMUL R38, R38, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2340*/                   SHF.L.U32 R42, R16, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 238
        /*2350*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2360*/                   PRMT R16, R17.reuse, 0x7632, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2370*/                   FADD R22, R22, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2380*/                   SHF.L.U32 R43, R17, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2390*/                   FADD R42, R42, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*23a0*/                   PRMT R30, R21, 0x7632, R30 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*23b0*/                   FMUL R37, R37, R22 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*23c0*/                   PRMT R17, R18.reuse, 0x7632, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*23d0*/                   FADD R43, R43, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*23e0*/                   SHF.L.U32 R44, R18, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*23f0*/                   FMUL R35, R35, R42 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2400*/                   PRMT R21, R23, 0x7632, R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 239
        /*2410*/                   IMAD.WIDE.U32 R6, R0, 0x4000, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2420*/                   PRMT R18, R19, 0x7632, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2430*/                   FADD R44, R44, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2440*/                   SHF.L.U32 R41, R41, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2450*/                   FMUL R34, R34, R43 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2460*/                   SHF.L.U32 R19, R19, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2470*/                   FMUL R33, R33, R44 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2480*/                   SHF.L.U32 R23, R23, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2490*/                   FADD R22, R41, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*24a0*/                   SHF.L.U32 R21, R21, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*24b0*/                   FADD R19, R19, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*24c0*/                   SHF.L.U32 R16, R16, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*24d0*/                   FADD R23, R23, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*24e0*/                   SHF.L.U32 R30, R30, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*24f0*/                   FADD R21, R21, 1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2500*/                   SHF.L.U32 R40, R40, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2510*/                   FMUL R22, R3, R22 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2520*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2530*/                   FMUL R32, R32, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2540*/                   SHF.L.U32 R17, R17, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 238
        /*2550*/                   IMAD.WIDE.U32 R4, R0, 0x4000, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 233
        /*2560*/                   SHF.L.U32 R18, R18, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 234
        /*2570*/                   FADD R3, R16, 1 ;
        /*2580*/                   FADD R19, R30, 1 ;
        /*2590*/                   FADD R40, R40, 1 ;
        /*25a0*/                   FADD R20, R20, 1 ;
        /*25b0*/                   FADD R0, R17, 1 ;
        /*25c0*/                   FADD R18, R18, 1 ;
        /*25d0*/                   FMUL R36, R36, R23 ;
        /*25e0*/                   FMUL R21, R26, R21 ;
        /*25f0*/                   FMUL R23, R28, R3 ;
        /*2600*/                   FMUL R19, R24, R19 ;
        /*2610*/                   FMUL R40, R25, R40 ;
        /*2620*/                   FMUL R20, R27, R20 ;
        /*2630*/                   FMUL R0, R31, R0 ;
        /*2640*/                   FMUL R29, R29, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 238
        /*2650*/                   IMAD.WIDE.U32 R16, R2, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 239
        /*2660*/                   F2FP.BF16.F32.PACK_AB R4, R22, R39 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 237
        /*2670*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 239
        /*2680*/                   F2FP.BF16.F32.PACK_AB R5, R19, R38 ;
        /*2690*/                   IMAD.WIDE.U32 R2, R2, 0x2, R6 ;
        /*26a0*/                   F2FP.BF16.F32.PACK_AB R7, R21, R36 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 238
        /*26b0*/                   STG.E.128 desc[UR6][R16.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 239
        /*26c0*/                   F2FP.BF16.F32.PACK_AB R21, R23, R34 ;
        /*26d0*/                   F2FP.BF16.F32.PACK_AB R6, R40, R37 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 238
        /*26e0*/                   STG.E.128 desc[UR6][R16.64+0x800], R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 239
        /*26f0*/                   F2FP.BF16.F32.PACK_AB R20, R20, R35 ;
        /*2700*/                   F2FP.BF16.F32.PACK_AB R22, R0, R33 ;
        /*2710*/                   STG.E.128 desc[UR6][R2.64], R4 ;
        /*2720*/                   F2FP.BF16.F32.PACK_AB R23, R29, R32 ;
        /*2730*/                   STG.E.128 desc[UR6][R2.64+0x800], R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 185
        /*2740*/                   EXIT ;
.L_x_0:
        /*2750*/                   BRA `(.L_x_0);
        /*2760*/                   NOP;
        /*2770*/                   NOP;
        /*2780*/                   NOP;
        /*2790*/                   NOP;
        /*27a0*/                   NOP;
        /*27b0*/                   NOP;
        /*27c0*/                   NOP;
        /*27d0*/                   NOP;
        /*27e0*/                   NOP;
        /*27f0*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
