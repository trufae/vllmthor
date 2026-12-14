// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_conv_kernel/abeccd41.ptx
// PTX SHA-256 1e4c8faaa498ce7e084fd3c60de31b248dfafffcef166d27c4f1d1dae8200af3
// Resources are 40 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Triton reserves 0 dynamic shared bytes/CTA at launch.
// One CTA handles one token and 512 channels. Prefill/spec find the request by cumulative-boundary search and derive the state address; decode maps directly.
//
// Source phases
//   L337  One CTA handles one token and 512 channels. Prefill/spec find the request by cumulative-boundary search and derive the state address; decode maps directly.
//   L404  Four dilated BF16 taps read saved state or current inputs, depending on token position. The FP32 accumulation is rounded before SiLU and optional residual adds.
//   L440  Ordinary decode shifts its own state slice after computing the output. Prefill and spec use a separate launch for writeback.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._ple_conv_kernel    --------------------------
	.section	.text._ple_conv_kernel,"ax",@progbits
	.align	128
        .global         _ple_conv_kernel
        .type           _ple_conv_kernel,@function
        .size           _ple_conv_kernel,(.L_x_15 - _ple_conv_kernel)
        .other          _ple_conv_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_ple_conv_kernel:
.text._ple_conv_kernel:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 315
        /*0010*/                   S2UR UR8, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0020*/                   LDCU.U8 UR6, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 321
        /*0030*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0040*/                   LDCU.64 UR4, c[0x0][0x3c0] ;
        /*0050*/                   LDCU.64 UR14, c[0x0][0x358] ;
        /*0060*/                   LDCU UR9, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0070*/                   ULOP3.LUT UP2, URZ, UR6, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0080*/                   ULEA UR4, UP0, UR8, UR4, 0x2 ;
        /*0090*/                   PLOP3.LUT P0, PT, PT, PT, UP2, 0x80, 0x8 ;
        /*00a0*/                   ULEA.HI.X UR5, UR8, UR5, URZ, 0x2, UP0 ;
        /*00b0*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*00c0*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
	// One CTA handles one token and 512 channels. Prefill/spec find the request by cumulative-boundary search and derive the state address; decode maps directly.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*00d0*/                   LDCU UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*00e0*/               @P0 LDG.E R0, desc[UR14][R4.64] ;
        /*00f0*/                   UMOV UR5, UR8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0100*/                   UISETP.GE.AND UP0, UPT, UR4, 0x1, UPT ;
        /*0110*/                   UMOV UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0120*/               @P0 R2UR UR5, R0 ;
        /*0130*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0140*/                   LDCU UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 336
        /*0150*/                   IMAD.MOV.U32 R7, RZ, RZ, 0x1 ;
        /*0160*/                   UIADD3 UR6, UPT, UPT, UR9, 0x1, URZ ;
        /*0170*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*0180*/                   IMAD.U32 R0, RZ, RZ, UR6 ;
        /*0190*/                   UISETP.GT.U32.AND UP1, UPT, UR4, URZ, UPT ;
        /*01a0*/                   BRA.U UP1, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*01b0*/                   LDC.64 R8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*01c0*/                   IMAD.IADD R2, R0, 0x1, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*01d0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*01e0*/                   LEA.HI R2, R2, R2, RZ, 0x1 ;
        /*01f0*/                   SHF.R.S32.HI R11, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0200*/                   ISETP.GT.AND P0, PT, R11.reuse, UR9, PT ;
        /*0210*/                   LEA R2, P1, R11, R8, 0x2 ;
        /*0220*/                   LEA.HI.X.SX32 R3, R11, R9, 0x2, P1 ;
        /*0230*/               @P0 BRA `(.L_x_2) ;
        /*0240*/                   LDG.E R6, desc[UR14][R2.64] ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0250*/                   ISETP.GT.AND P0, PT, R6, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0260*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*0270*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0280*/                   SEL R0, R11, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0290*/              @!P0 IADD3 R7, PT, PT, R11, 0x1, RZ ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*02a0*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
        /*02b0*/                   BRA.U !UP1, `(.L_x_3) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*02c0*/                   LDC.64 R2, c[0x0][0x3b0] ;
        /*02d0*/                   LDCU UR9, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*02e0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
.L_x_8:
        /*02f0*/                   IMAD.MOV.U32 R9, RZ, RZ, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0300*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0310*/                   IMAD.IADD R6, R9, 0x1, R0 ;
        /*0320*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0330*/                   SHF.R.S32.HI R11, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0340*/                   ISETP.GT.AND P0, PT, R11.reuse, UR9, PT ;
        /*0350*/                   LEA R6, P1, R11, R2, 0x2 ;
        /*0360*/                   LEA.HI.X.SX32 R7, R11, R3, 0x2, P1 ;
        /*0370*/               @P0 BRA `(.L_x_4) ;
        /*0380*/                   LDG.E R8, desc[UR14][R6.64] ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0390*/                   ISETP.GT.AND P0, PT, R8, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*03a0*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*03b0*/              @!P0 IADD3 R9, PT, PT, R11.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*03c0*/                   SEL R11, R11, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*03d0*/                   IMAD.MOV.U32 R0, RZ, RZ, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*03e0*/                   IMAD.IADD R6, R0, 0x1, R11 ;
        /*03f0*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0400*/                   SHF.R.S32.HI R10, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0410*/                   ISETP.GT.AND P0, PT, R10.reuse, UR9, PT ;
        /*0420*/                   LEA R6, P1, R10, R2, 0x2 ;
        /*0430*/                   LEA.HI.X.SX32 R7, R10, R3, 0x2, P1 ;
        /*0440*/               @P0 BRA `(.L_x_5) ;
        /*0450*/                   LDG.E R8, desc[UR14][R6.64] ;
.L_x_5:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0460*/                   ISETP.GT.AND P0, PT, R8, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0470*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0480*/                   SEL R11, R10, R11, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0490*/              @!P0 IADD3 R0, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*04a0*/                   IMAD.IADD R6, R0, 0x1, R11 ;
        /*04b0*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*04c0*/                   SHF.R.S32.HI R10, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*04d0*/                   ISETP.GT.AND P0, PT, R10.reuse, UR9, PT ;
        /*04e0*/                   LEA R6, P1, R10, R2, 0x2 ;
        /*04f0*/                   LEA.HI.X.SX32 R7, R10, R3, 0x2, P1 ;
        /*0500*/               @P0 BRA `(.L_x_6) ;
        /*0510*/                   LDG.E R8, desc[UR14][R6.64] ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0520*/                   ISETP.GT.AND P0, PT, R8, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0530*/                   SEL R11, R10, R11, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0540*/              @!P0 IADD3 R0, PT, PT, R10, 0x1, RZ ;
        /*0550*/                   IMAD.MOV.U32 R8, RZ, RZ, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0560*/                   IMAD.IADD R0, R8, 0x1, R11 ;
        /*0570*/                   LEA.HI R0, R0, R0, RZ, 0x1 ;
        /*0580*/                   SHF.R.S32.HI R10, RZ, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0590*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
        /*05a0*/                   ISETP.GT.AND P0, PT, R10.reuse, UR9, PT ;
        /*05b0*/                   LEA R6, P1, R10, R2, 0x2 ;
        /*05c0*/                   LEA.HI.X.SX32 R7, R10, R3, 0x2, P1 ;
        /*05d0*/               @P0 BRA `(.L_x_7) ;
        /*05e0*/                   LDG.E R0, desc[UR14][R6.64] ;
.L_x_7:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*05f0*/                   ISETP.GT.AND P0, PT, R0, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0600*/                   UIADD3 UR4, UPT, UPT, UR4, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0610*/                   SEL R0, R10, R11, P0 ;
        /*0620*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0630*/              @!P0 IADD3 R8, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0640*/                   IMAD.MOV.U32 R7, RZ, RZ, R8 ;
        /*0650*/                   BRA.U UP1, `(.L_x_8) ;
.L_x_3:
        /*0660*/                   UISETP.GT.AND UP1, UPT, UR4, 0x1, UPT ;
        /*0670*/                   BRA.U !UP1, `(.L_x_9) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0680*/                   LDC.64 R12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0690*/                   IMAD.IADD R2, R0, 0x1, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*06a0*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*06b0*/                   LEA.HI R2, R2, R2, RZ, 0x1 ;
        /*06c0*/                   SHF.R.S32.HI R9, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*06d0*/                   ISETP.GT.AND P0, PT, R9.reuse, UR9, PT ;
        /*06e0*/                   LEA R2, P1, R9, R12, 0x2 ;
        /*06f0*/                   LEA.HI.X.SX32 R3, R9, R13, 0x2, P1 ;
        /*0700*/              @!P0 LDG.E R8, desc[UR14][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0710*/                   IADD3 R6, PT, PT, R9, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0720*/                   ISETP.GT.AND P0, PT, R8, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0730*/                   SEL R8, R7, R6, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0740*/                   SEL R9, R9, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0750*/                   IMAD.IADD R0, R8, 0x1, R9 ;
        /*0760*/                   LEA.HI R0, R0, R0, RZ, 0x1 ;
        /*0770*/                   SHF.R.S32.HI R10, RZ, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0780*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
        /*0790*/                   ISETP.GT.AND P0, PT, R10.reuse, UR9, PT ;
        /*07a0*/                   LEA R6, P1, R10, R12, 0x2 ;
        /*07b0*/                   LEA.HI.X.SX32 R7, R10, R13, 0x2, P1 ;
        /*07c0*/               @P0 BRA `(.L_x_10) ;
        /*07d0*/                   LDG.E R0, desc[UR14][R6.64] ;
.L_x_10:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*07e0*/                   ISETP.GT.AND P0, PT, R0, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*07f0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*0800*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0810*/                   SEL R0, R10, R9, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0820*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0830*/              @!P0 IADD3 R8, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0840*/                   IMAD.MOV.U32 R7, RZ, RZ, R8 ;
.L_x_9:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0850*/                   LDC.64 R10, c[0x0][0x3b0] ;
        /*0860*/                   UISETP.NE.U32.OR UP0, UPT, UR4, URZ, UP0 ;
        /*0870*/                   LDCU UR6, c[0x0][0x3cc] ;
        /*0880*/                   BRA.U !UP0, `(.L_x_11) ;
.L_x_13:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0890*/                   IMAD.IADD R2, R7, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*08a0*/                   UMOV UR9, UR6 ;
        /*08b0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*08c0*/                   LEA.HI R2, R2, R2, RZ, 0x1 ;
        /*08d0*/                   SHF.R.S32.HI R9, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*08e0*/                   ISETP.GT.AND P0, PT, R9.reuse, UR9, PT ;
        /*08f0*/                   LEA R2, P1, R9, R10, 0x2 ;
        /*0900*/                   LEA.HI.X.SX32 R3, R9, R11, 0x2, P1 ;
        /*0910*/               @P0 BRA `(.L_x_12) ;
        /*0920*/                   LDG.E R6, desc[UR14][R2.64] ;
.L_x_12:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0930*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0940*/                   ISETP.GT.AND P0, PT, R6, UR8, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0950*/                   UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0960*/                   SEL R0, R9, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0970*/              @!P0 IADD3 R7, PT, PT, R9, 0x1, RZ ;
        /*0980*/                   BRA.U UP0, `(.L_x_13) ;
.L_x_11:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*0990*/                   IADD3 R7, PT, PT, R7, -0x1, RZ ;
        /*09a0*/                   R2UR UR4, R7 ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*09b0*/                   LDCU UR7, c[0x0][0x3d4] ;
        /*09c0*/                   LDCU.64 UR10, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*09d0*/                   UIADD3 UR6, UPT, UPT, UR9, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*09e0*/                   LDCU.128 UR16, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*09f0*/                   UISETP.LT.AND UP0, UPT, UR6, UR4, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0a00*/                   PRMT R0, RZ, 0x7610, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0a10*/                   LDCU.64 UR12, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*0a20*/                   USEL UR4, UR6, UR4, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*0a30*/                   UIMAD UR6, UR4, UR7, URZ ;
        /*0a40*/                   ULEA UR7, UP0, UR6, UR10, 0x2 ;
        /*0a50*/                   ULEA.HI.X.SX32 UR6, UR6, UR11, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0a60*/                   IMAD.U32 R8, RZ, RZ, UR7 ;
        /*0a70*/                   IMAD.U32 R9, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0a80*/                   ULEA UR10, UP1, UR9, UR16, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0a90*/                   LDG.E R8, desc[UR14][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0aa0*/                   ULEA UR7, UP0, UR4, UR16, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0ab0*/                   IMAD.U32 R6, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0ac0*/                   ULEA.HI.X.SX32 UR6, UR9, UR17, 0x2, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0ad0*/                   ULEA.HI.X.SX32 UR9, UR4, UR17, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0ae0*/                   IMAD.U32 R2, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0af0*/                   LDCU.64 UR10, c[0x0][0x3d8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0b00*/                   IMAD.U32 R7, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0b10*/                   IMAD.U32 R3, RZ, RZ, UR9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0b20*/                   LDG.E R6, desc[UR14][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0b30*/                   LDG.E R2, desc[UR14][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0b40*/                   UIADD3 UR6, UP1, UPT, UR4, UR18, URZ ;
        /*0b50*/                   ULEA.HI.X.SX32 UR7, UR4, UR19, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0b60*/                   R2UR UR20, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0b70*/                   IMAD.U32 R8, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 316
        /*0b80*/                   S2UR UR17, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0b90*/                   IMAD.U32 R9, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0ba0*/                   S2R R33, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0bb0*/                   LDCU.64 UR18, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0bc0*/                   UISETP.NE.U32.AND UP0, UPT, UR20, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0bd0*/                   R2UR UR9, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0be0*/                   R2UR UR4, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0bf0*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0c00*/                   UISETP.LT.AND UP0, UPT, UR8, UR9, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0c10*/                   UIADD3 UR16, UPT, UPT, -UR4, UR8, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0c20*/               @P0 LDG.E.U8 R0, desc[UR14][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 387
        /*0c30*/                   UPLOP3.LUT UP2, UPT, UP2, UP0, UPT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*0c40*/                   UIADD3 UR4, UPT, UPT, UR8, -0x9, URZ ;
        /*0c50*/                   UISETP.GT.AND UP1, UPT, UR16, 0x8, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0c60*/                   IMAD.U32 R6, RZ, RZ, UR4 ;
        /*0c70*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*0c80*/                   UIADD3 UR21, UPT, UPT, UR16, 0x3, URZ ;
        /*0c90*/                   UISETP.GT.AND UP1, UPT, UR21, 0x8, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0ca0*/               @P0 LDG.E R6, desc[UR14][R4.64+-0x24] ;
        /*0cb0*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*0cc0*/                   UIADD3 UR4, UPT, UPT, UR8, -0x6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0cd0*/                   IMAD.U32 R20, RZ, RZ, UR4 ;
        /*0ce0*/               @P0 LDG.E R20, desc[UR14][R4.64+-0x18] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0cf0*/                   UIMAD.WIDE UR6, UR20, UR10, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0d00*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d10*/                   UIMAD UR4, UR16, UR11, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0d20*/                   S2R R2, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d30*/                   ULEA UR9, UP1, UR6, UR12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d40*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d50*/                   ULEA.HI.X UR7, UR6, UR13, UR7, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0d60*/                   LDCU.64 UR12, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d70*/                   ULEA UR6, UP4, UR4, UR9, 0x1 ;
        /*0d80*/                   ULEA.HI.X.SX32 UR4, UR4, UR7, 0x1, UP4 ;
        /*0d90*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
        /*0da0*/                   UIMAD UR4, UR11, UR21, URZ ;
        /*0db0*/                   CS2R R12, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*0dc0*/                   PRMT R25, RZ, 0x7610, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0dd0*/                   LOP3.LUT P0, RZ, R0, 0xff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0de0*/                   IMAD.SHL.U32 R0, R2, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0df0*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0e00*/                   LOP3.LUT R0, R0, 0x1fc, RZ, 0xc0, !PT ;
        /*0e10*/                   IMAD R33, R33, 0x200, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0e20*/                   VOTEU.ANY UP1, P0 ;
        /*0e30*/                   UISETP.NE.U32.AND UP3, UPT, UR20, URZ, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0e40*/                   IMAD.WIDE.U32 R10, R33.reuse, 0x2, R2 ;
        /*0e50*/                   UISETP.LT.U32.AND UP1, UPT, UR17, 0x10, UP0 ;
        /*0e60*/                   UISETP.LT.U32.AND UP3, UPT, UR17, 0x10, UP3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0e70*/                   IMAD.SHL.U32 R0, R33, 0x4, RZ ;
        /*0e80*/                   UISETP.GT.AND UP5, UPT, UR16, 0x8, UP1 ;
        /*0e90*/                   UISETP.LT.AND UP4, UPT, UR16, 0x9, UP3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0ea0*/                   LEA R8, P0, R6, UR12, 0xe ;
        /*0eb0*/                   PLOP3.LUT P2, PT, PT, PT, UP5, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0ec0*/                   ULEA UR6, UP5, UR4, UR9, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0ed0*/                   LEA.HI.X.SX32 R9, R6, UR13, 0xe, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0ee0*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*0ef0*/                   UISETP.LT.AND UP6, UPT, UR21, 0x9, UP3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0f00*/                   LEA R6, P0, R33.reuse, UR18, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f10*/                   IMAD.WIDE.U32 R18, R33, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0f20*/                   ULEA.HI.X.SX32 UR10, UR4, UR7, 0x1, UP5 ;
        /*0f30*/                   UISETP.LT.U32.AND UP5, UPT, UR16, 0x7ffffff7, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0f40*/                   LEA.HI.X R7, R0, UR19, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 318
        /*0f50*/                   UISETP.GE.U32.AND UP4, UPT, UR17, 0x10, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f60*/               @P2 LDG.E.64 R14, desc[UR14][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0f70*/                   PLOP3.LUT P2, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*0f80*/                   UISETP.GT.AND UP6, UPT, UR21, 0x8, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0f90*/                   PLOP3.LUT P5, PT, PT, PT, UP5, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0fa0*/               @P1 LDG.E.64 R16, desc[UR14][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*0fb0*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0fc0*/                   PLOP3.LUT P3, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*0fd0*/                   LEA R18, P0, R20.reuse, UR12, 0xe ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*0fe0*/                   UIADD3 UR18, UPT, UPT, UR16, 0x6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*0ff0*/                   PRMT R9, RZ, 0x7610, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1000*/                   LEA.HI.X.SX32 R19, R20, UR13, 0xe, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1010*/                   IMAD.U32 R10, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1020*/                   CS2R R2, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1030*/                   IMAD.U32 R11, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1040*/                   PLOP3.LUT P4, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*1050*/               @P5 LDG.E R8, desc[UR14][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1060*/                   IMAD.WIDE.U32 R18, R33, 0x2, R18 ;
        /*1070*/                   UISETP.GT.AND UP2, UPT, UR18, 0x8, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1080*/              @!P1 LDG.E.U16 R9, desc[UR14][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1090*/                   IMAD.WIDE.U32 R20, R33, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*10a0*/                   UIADD3 UR6, UPT, UPT, UR8, -0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*10b0*/               @P3 LDG.E.64 R2, desc[UR14][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*10c0*/                   PLOP3.LUT P0, PT, PT, PT, UP2, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*10d0*/               @P2 LDG.E.64 R12, desc[UR14][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*10e0*/                   IMAD.U32 R11, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*10f0*/              @!P4 LDG.E.U16 R25, desc[UR14][R6.64+0x2] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*1100*/               @P0 LDG.E R11, desc[UR14][R4.64+-0xc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1110*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1120*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1130*/                   PRMT R22, RZ, 0x7610, R22 ;
        /*1140*/                   PRMT R31, RZ, 0x7610, R31 ;
        /*1150*/                   PLOP3.LUT P4, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1160*/              @!P1 LDG.E.U16 R22, desc[UR14][R6.64+0x8] ;
        /*1170*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1180*/                   PLOP3.LUT P3, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1190*/              @!P0 LDG.E.U16 R31, desc[UR14][R6.64+0xa] ;
        /*11a0*/                   PLOP3.LUT P6, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*11b0*/                   PLOP3.LUT P5, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*11c0*/                   PLOP3.LUT P2, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*11d0*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*11e0*/                   PRMT R27, RZ, 0x7610, R27 ;
        /*11f0*/                   PRMT R21, RZ, 0x7610, R21 ;
        /*1200*/                   PRMT R23, RZ, 0x7610, R23 ;
        /*1210*/                   PRMT R30, RZ, 0x7610, R30 ;
        /*1220*/              @!P1 LDG.E.U16 R27, desc[UR14][R6.64+0xc] ;
        /*1230*/                   PRMT R29, RZ, 0x7610, R29 ;
        /*1240*/                   PRMT R28, RZ, 0x7610, R28 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1250*/                   UIMAD UR4, UR11, 0x3, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1260*/                   PRMT R0, RZ, 0x7610, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1270*/                   UISETP.GE.AND UP2, UPT, UR16, 0x9, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*1280*/                   PLOP3.LUT P1, PT, PT, PT, UP5, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*1290*/                   UIADD3 UR6, UPT, UPT, UR16, 0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*12a0*/              @!P4 LDG.E.U16 R21, desc[UR14][R6.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*12b0*/                   ULEA UR17, UP5, UR4, UR9, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*12c0*/                   PLOP3.LUT P4, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*12d0*/              @!P3 LDG.E.U16 R23, desc[UR14][R6.64+0x18] ;
        /*12e0*/                   PLOP3.LUT P3, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*12f0*/                   UIMAD UR10, UR11, UR6, URZ ;
        /*1300*/              @!P6 LDG.E.U16 R30, desc[UR14][R6.64+0x12] ;
        /*1310*/                   PLOP3.LUT P6, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1320*/              @!P5 LDG.E.U16 R29, desc[UR14][R6.64+0x1a] ;
        /*1330*/                   PLOP3.LUT P5, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1340*/              @!P2 LDG.E.U16 R28, desc[UR14][R6.64+0x4] ;
        /*1350*/                   PLOP3.LUT P2, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1360*/                   ULEA.HI.X.SX32 UR6, UR4, UR7, 0x1, UP5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1370*/              @!P0 LDG.E.U16 R0, desc[UR14][R6.64+0x6] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1380*/                   PLOP3.LUT P0, PT, PT, PT, UP2, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1390*/                   UISETP.GE.AND UP5, UPT, UR21, 0x9, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*13a0*/                   UIMAD UR4, UR11, 0x3, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*13b0*/                   PRMT R26, RZ, 0x7610, R26 ;
        /*13c0*/                   UISETP.LT.AND UP6, UPT, UR18, 0x9, UP3 ;
        /*13d0*/                   PRMT R24, RZ, 0x7610, R24 ;
        /*13e0*/                   PRMT R18, RZ, 0x7610, R18 ;
        /*13f0*/                   PRMT R19, RZ, 0x7610, R19 ;
        /*1400*/                   PRMT R20, RZ, 0x7610, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1410*/                   UIMAD UR4, UR11, 0x3, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1420*/              @!P4 LDG.E.U16 R26, desc[UR14][R6.64+0x14] ;
        /*1430*/                   UISETP.GT.U32.AND UP3, UPT, UR16, 0x7ffffff6, UP3 ;
        /*1440*/              @!P3 LDG.E.U16 R24, desc[UR14][R6.64+0x1c] ;
        /*1450*/              @!P6 LDG.E.U16 R18, desc[UR14][R6.64+0xe] ;
        /*1460*/              @!P5 LDG.E.U16 R19, desc[UR14][R6.64+0x16] ;
        /*1470*/              @!P2 LDG.E.U16 R20, desc[UR14][R6.64+0x1e] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1480*/                   IMAD.MOV.U32 R34, RZ, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1490*/                   SEL R4, R16, R14, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*14a0*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*14b0*/               @P1 R2UR UR8, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*14c0*/                   PLOP3.LUT P1, PT, PT, PT, UP5, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*14d0*/                   FHFMA.BF16 R35, R4, R9, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*14e0*/                   IMAD.U32 R9, RZ, RZ, UR6 ;
        /*14f0*/                   ULEA UR6, UP6, UR4, UR9, 0x1 ;
        /*1500*/                   IMAD.U32 R8, RZ, RZ, UR17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1510*/                   SEL R6, R12, R2, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1520*/                   PLOP3.LUT P1, PT, PT, PT, UP3, 0x80, 0x8 ;
        /*1530*/                   ULEA.HI.X.SX32 UR7, UR4, UR7, 0x1, UP6 ;
        /*1540*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1550*/                   FHFMA.BF16 R25, R6, R25, R35 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1560*/                   IMAD.WIDE.U32 R8, R33, 0x2, R8 ;
        /*1570*/                   CS2R R6, SRZ ;
        /*1580*/                   UISETP.GT.AND UP3, UPT, UR18, 0x8, UP1 ;
        /*1590*/                   IMAD.WIDE.U32 R34, R33, R34, UR6 ;
        /*15a0*/               @P0 LDG.E.64 R4, desc[UR14][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*15b0*/                   LEA R10, P0, R11, UR12, 0xe ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*15c0*/               @P1 LDG.E.64 R6, desc[UR14][R34.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*15d0*/                   PLOP3.LUT P1, PT, PT, PT, UP3, 0x80, 0x8 ;
        /*15e0*/                   LEA.HI.X.SX32 R11, R11, UR13, 0xe, P0 ;
        /*15f0*/                   CS2R R8, SRZ ;
        /*1600*/                   IMAD.WIDE.U32 R36, R33, 0x2, R10 ;
        /*1610*/                   UISETP.LT.U32.AND UP1, UPT, UR16, 0x7ffffff7, UP1 ;
        /*1620*/               @P1 LDG.E.64 R8, desc[UR14][R36.64] ;
        /*1630*/                   ULEA UR6, UP3, UR8, UR12, 0xe ;
        /*1640*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
        /*1650*/                   IMAD.MOV.U32 R34, RZ, RZ, 0x2 ;
        /*1660*/                   ULEA.HI.X.SX32 UR7, UR8, UR13, 0xe, UP3 ;
        /*1670*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1680*/                   LDCU.64 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1690*/                   IMAD.WIDE.U32 R34, R33, R34, UR6 ;
        /*16a0*/               @P0 LDG.E.64 R10, desc[UR14][R34.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*16b0*/                   PLOP3.LUT P1, PT, PT, PT, UP2, 0x80, 0x8 ;
        /*16c0*/                   PLOP3.LUT P2, PT, PT, PT, UP2, 0x80, 0x8 ;
        /*16d0*/                   PRMT R36, R17, 0x7632, R36 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*16e0*/                   UIMAD.WIDE UR6, UR5, 0x4000, UR8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*16f0*/                   LDCU.64 UR8, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1700*/                   PLOP3.LUT P0, PT, PT, PT, UP2, 0x40, 0x4 ;
        /*1710*/               @P1 PRMT R36, R15, 0x7632, R36 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1720*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1730*/                   PRMT R21, R21, 0x7610, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1740*/                   IMAD.U32 R16, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1750*/                   SEL R32, R17, R15, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1760*/                   IMAD.U32 R17, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1770*/                   PLOP3.LUT P0, PT, PT, PT, UP5, 0x80, 0x8 ;
        /*1780*/               @P2 PRMT R21, R21, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1790*/                   CS2R R14, SRZ ;
        /*17a0*/                   IMAD.WIDE.U32 R16, R33, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*17b0*/                   UIMAD.WIDE UR4, UR5, 0x4000, UR8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*17c0*/              @!P1 LDG.E.64 R14, desc[UR14][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*17d0*/                   PLOP3.LUT P1, PT, PT, PT, UP5, 0x40, 0x4 ;
        /*17e0*/                   PRMT R2, R12, 0x7632, R2 ;
        /*17f0*/                   PRMT R17, R13.reuse, 0x7632, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1800*/                   IMAD.U32 R12, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1810*/                   SEL R37, R13, R3, P1 ;
        /*1820*/               @P0 PRMT R17, R3, 0x7632, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1830*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1840*/                   IMAD.U32 R13, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1850*/                   PLOP3.LUT P1, PT, PT, PT, UP5, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1860*/                   UISETP.GE.AND UP1, UPT, UR18, 0x9, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1870*/                   IMAD.WIDE.U32 R34, R33, 0x2, R12 ;
        /*1880*/                   CS2R R12, SRZ ;
        /*1890*/              @!P0 LDG.E.64 R12, desc[UR14][R34.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*18a0*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*18b0*/               @P1 PRMT R2, R2, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*18c0*/                   PLOP3.LUT P2, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*18d0*/                   PLOP3.LUT P1, PT, PT, PT, UP1, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*18e0*/                   FHFMA.BF16 R36, R36, R23, RZ ;
        /*18f0*/                   FHFMA.BF16 R32, R32, R21, RZ ;
        /*1900*/                   FHFMA.BF16 R21, R21.H1, R22, RZ ;
        /*1910*/                   FHFMA.BF16 R17, R17, R29, R36 ;
        /*1920*/                   FHFMA.BF16 R30, R37, R30, R32 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*1930*/                   PRMT R2, R2, 0x7610, R5 ;
        /*1940*/                   PRMT R3, R4, 0x7632, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1950*/               @P0 PRMT R2, R2, 0x7610, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1960*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1970*/                   UISETP.GT.U32.AND UP1, UPT, UR16, 0x7ffffff6, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1980*/                   SEL R4, R4, R8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1990*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
        /*19a0*/                   PLOP3.LUT P3, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*19b0*/                   FHFMA.BF16 R25, R4, R28, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*19c0*/               @P2 PRMT R3, R8, 0x7632, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*19d0*/                   FHFMA.BF16 R8, R2.reuse, R31, R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*19e0*/                   SEL R5, R5, R9, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*19f0*/                   FHFMA.BF16 R17, R2.H1, R24, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1a00*/                   PLOP3.LUT P2, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*1a10*/                   PRMT R4, R4, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1a20*/                   PLOP3.LUT P1, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*1a30*/                   PRMT R2, R2, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1a40*/                   FHFMA.BF16 R3, R3, R27, R8 ;
        /*1a50*/                   FHFMA.BF16 R26, R5, R26, R30 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1a60*/              @!P0 PRMT R4, R4, 0x7610, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1a70*/                   SEL R7, R7, R11, P2 ;
        /*1a80*/                   SEL R6, R6, R10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1a90*/              @!P3 PRMT R2, R2, 0x7610, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1aa0*/                   FHFMA.BF16 R0, R6, R0, R25 ;
        /*1ab0*/                   FHFMA.BF16 R18, R2.H1, R18, R3 ;
        /*1ac0*/                   FHFMA.BF16 R20, R4.H1, R20, R17 ;
        /*1ad0*/                   FHFMA.BF16 R19, R7, R19, R26 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 425
        /*1ae0*/                   PREEXIT ;
	// Four dilated BF16 taps read saved state or current inputs, depending on token position. The FP32 accumulation is rounded before SiLU and optional residual adds.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1af0*/                   F2F.BF16.F32 R3, R18 ;
        /*1b00*/                   F2F.BF16.F32 R0, R0 ;
        /*1b10*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
        /*1b20*/                   F2F.BF16.F32 R2, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1b30*/                   FMUL R7, R3, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1b40*/                   IMAD.U32 R4, R0, 0x10000, RZ ;
        /*1b50*/                   F2F.BF16.F32 R20, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1b60*/                   FSETP.GEU.AND P1, PT, R7, -126, PT ;
        /*1b70*/                   FMUL R5, R4, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1b80*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1b90*/                   FSETP.GEU.AND P0, PT, R5, -126, PT ;
        /*1ba0*/                   FMUL R9, R2, -1.4426950216293334961 ;
        /*1bb0*/              @!P1 FMUL R7, R7, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1bc0*/                   IMAD.U32 R0, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1bd0*/                   FSETP.GEU.AND P2, PT, R9, -126, PT ;
        /*1be0*/                   MUFU.EX2 R8, R7 ;
        /*1bf0*/                   FMUL R11, R0, -1.4426950216293334961 ;
        /*1c00*/              @!P0 FMUL R5, R5, 0.5 ;
        /*1c10*/                   FSETP.GEU.AND P3, PT, R11, -126, PT ;
        /*1c20*/                   MUFU.EX2 R6, R5 ;
        /*1c30*/              @!P2 FMUL R9, R9, 0.5 ;
        /*1c40*/              @!P1 FMUL R8, R8, R8 ;
        /*1c50*/                   MUFU.EX2 R10, R9 ;
        /*1c60*/                   FADD R8, R8, 1 ;
        /*1c70*/              @!P3 FMUL R11, R11, 0.5 ;
        /*1c80*/              @!P0 FMUL R6, R6, R6 ;
        /*1c90*/                   MUFU.EX2 R16, R11 ;
        /*1ca0*/                   FSETP.GT.AND P1, PT, R8, 8.50705917302346158658e+37, PT ;
        /*1cb0*/                   FADD R6, R6, 1 ;
        /*1cc0*/              @!P2 FMUL R10, R10, R10 ;
        /*1cd0*/                   FSETP.GT.AND P0, PT, R6, 8.50705917302346158658e+37, PT ;
        /*1ce0*/                   IMAD.MOV.U32 R11, RZ, RZ, 0x3e800000 ;
        /*1cf0*/                   FADD R10, R10, 1 ;
        /*1d00*/              @!P3 FMUL R16, R16, R16 ;
        /*1d10*/                   FSETP.GT.AND P2, PT, R10, 8.50705917302346158658e+37, PT ;
        /*1d20*/               @P1 FMUL R8, R8, 0.25 ;
        /*1d30*/                   FSEL R5, R11.reuse, 1, P0 ;
        /*1d40*/                   FADD R16, R16, 1 ;
        /*1d50*/                   FSEL R7, R11.reuse, 1, P1 ;
        /*1d60*/               @P0 FMUL R6, R6, 0.25 ;
        /*1d70*/                   FSEL R9, R11, 1, P2 ;
        /*1d80*/                   MUFU.RCP R8, R8 ;
        /*1d90*/                   FSETP.GT.AND P3, PT, R16, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1da0*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1db0*/                   FSEL R11, R11, 1, P3 ;
        /*1dc0*/               @P2 FMUL R10, R10, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1dd0*/                   PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1de0*/                   MUFU.RCP R6, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1df0*/                   PLOP3.LUT P2, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1e00*/               @P3 FMUL R16, R16, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1e10*/                   PLOP3.LUT P3, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1e20*/                   MUFU.RCP R10, R10 ;
        /*1e30*/                   FMUL R8, R8, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1e40*/                   FMUL R8, R3, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1e50*/                   MUFU.RCP R16, R16 ;
        /*1e60*/                   FMUL R5, R6, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1e70*/                   FMUL R5, R4, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1e80*/                   FMUL R9, R10, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1e90*/                   F2FP.BF16.F32.PACK_AB R5, R8, R5 ;
        /*1ea0*/                   FMUL R9, R2, R9 ;
        /*1eb0*/                   PRMT R2, R5, 0x7632, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1ec0*/                   FMUL R11, R16, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1ed0*/                   SEL R2, R2, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 426
        /*1ee0*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1ef0*/                   FMUL R0, R0, R11 ;
        /*1f00*/                   F2FP.BF16.F32.PACK_AB R4, R0, R9 ;
        /*1f10*/                   PRMT R0, R5, 0x7610, R0 ;
        /*1f20*/                   PRMT R5, R4, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1f30*/                   SEL R3, R0, RZ, P1 ;
        /*1f40*/                   SEL R5, R5, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 417
        /*1f50*/                   PRMT R3, R3, 0x5410, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1f60*/                   SEL R4, R4, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 417
        /*1f70*/                   HFMA2.BF16_V2 R7, R3, 1, 1, R12 ;
        /*1f80*/                   PRMT R4, R4, 0x5410, R5 ;
        /*1f90*/                   HADD2.BF16_V2 R13, R4, R13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 426
        /*1fa0*/                   HFMA2.BF16_V2 R12, R7, 1, 1, R14 ;
        /*1fb0*/                   HADD2.BF16_V2 R13, R13, R15 ;
        /*1fc0*/              @!P0 EXIT ;
        /*1fd0*/                   STG.E.64 desc[UR14][R34.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*1fe0*/                   EXIT ;
.L_x_14:
        /*1ff0*/                   BRA `(.L_x_14);
        /*2000*/                   NOP;
        /*2010*/                   NOP;
        /*2020*/                   NOP;
        /*2030*/                   NOP;
        /*2040*/                   NOP;
        /*2050*/                   NOP;
        /*2060*/                   NOP;
        /*2070*/                   NOP;
.L_x_15:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
