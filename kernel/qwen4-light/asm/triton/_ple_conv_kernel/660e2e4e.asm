// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_conv_kernel/660e2e4e.ptx
// PTX SHA-256 c419d12a88cd88743c8813ae12818cefb9716a9cd36315e744de0eda1c3046bb
// Resources are 33 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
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
        /*0010*/                   S2R R12, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0020*/                   LDC.U8 R0, c[0x0][0x3c8] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 321
        /*0040*/                   ACQBULK ;
	// One CTA handles one token and 512 channels. Prefill/spec find the request by cumulative-boundary search and derive the state address; decode maps directly.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0050*/                   LDCU UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0060*/                   LDC.64 R2, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0070*/                   LOP3.LUT P0, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*0080*/                   LDC R0, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0090*/                   IMAD.MOV.U32 R21, RZ, RZ, R12 ;
        /*00a0*/                   LEA R2, P1, R12, R2, 0x2 ;
        /*00b0*/                   LEA.HI.X R3, R12, R3, RZ, 0x2, P1 ;
        /*00c0*/               @P0 LDG.E R21, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*00d0*/                   UISETP.GE.AND UP0, UPT, UR4, 0x1, UPT ;
        /*00e0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
        /*00f0*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0100*/                   LDCU UR4, c[0x0][0x3d0] ;
        /*0110*/                   IADD3 R6, PT, PT, R0, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 336
        /*0120*/                   IMAD.MOV.U32 R7, RZ, RZ, 0x1 ;
        /*0130*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*0140*/                   UISETP.GT.U32.AND UP1, UPT, UR4, URZ, UPT ;
        /*0150*/                   BRA.U UP1, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0160*/                   LDC.64 R10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0170*/                   IMAD.IADD R4, R6, 0x1, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0180*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0190*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*01a0*/                   SHF.R.S32.HI R13, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*01b0*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*01c0*/                   LEA R4, P2, R13, R10, 0x2 ;
        /*01d0*/                   LEA.HI.X.SX32 R5, R13, R11, 0x2, P2 ;
        /*01e0*/               @P1 BRA `(.L_x_2) ;
        /*01f0*/                   LDG.E R9, desc[UR6][R4.64] ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0200*/                   ISETP.GT.AND P1, PT, R9, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0210*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*0220*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0230*/                   SEL R6, R13, R6, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0240*/              @!P1 IADD3 R7, PT, PT, R13, 0x1, RZ ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0250*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
        /*0260*/                   BRA.U !UP1, `(.L_x_3) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0270*/                   LDC R0, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0280*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0290*/                   LDC.64 R4, c[0x0][0x3b0] ;
.L_x_8:
        /*02a0*/                   IMAD.MOV.U32 R11, RZ, RZ, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*02b0*/                   IMAD.IADD R7, R11, 0x1, R6 ;
        /*02c0*/                   LEA.HI R7, R7, R7, RZ, 0x1 ;
        /*02d0*/                   SHF.R.S32.HI R13, RZ, 0x1, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*02e0*/                   IMAD.MOV.U32 R7, RZ, RZ, RZ ;
        /*02f0*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*0300*/                   LEA R8, P2, R13, R4, 0x2 ;
        /*0310*/                   LEA.HI.X.SX32 R9, R13, R5, 0x2, P2 ;
        /*0320*/               @P1 BRA `(.L_x_4) ;
        /*0330*/                   LDG.E R7, desc[UR6][R8.64] ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0340*/                   ISETP.GT.AND P1, PT, R7, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0350*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0360*/              @!P1 IADD3 R11, PT, PT, R13.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0370*/                   SEL R13, R13, R6, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0380*/                   IMAD.MOV.U32 R8, RZ, RZ, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0390*/                   IMAD.IADD R6, R8, 0x1, R13 ;
        /*03a0*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*03b0*/                   SHF.R.S32.HI R10, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*03c0*/                   ISETP.GT.AND P1, PT, R10.reuse, R0, PT ;
        /*03d0*/                   LEA R6, P2, R10, R4, 0x2 ;
        /*03e0*/                   LEA.HI.X.SX32 R7, R10, R5, 0x2, P2 ;
        /*03f0*/               @P1 BRA `(.L_x_5) ;
        /*0400*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_5:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0410*/                   ISETP.GT.AND P1, PT, R9, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0420*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0430*/                   SEL R13, R10, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0440*/              @!P1 IADD3 R8, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0450*/                   IMAD.IADD R6, R8, 0x1, R13 ;
        /*0460*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0470*/                   SHF.R.S32.HI R10, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0480*/                   ISETP.GT.AND P1, PT, R10.reuse, R0, PT ;
        /*0490*/                   LEA R6, P2, R10, R4, 0x2 ;
        /*04a0*/                   LEA.HI.X.SX32 R7, R10, R5, 0x2, P2 ;
        /*04b0*/               @P1 BRA `(.L_x_6) ;
        /*04c0*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*04d0*/                   ISETP.GT.AND P1, PT, R9, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*04e0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*04f0*/                   SEL R13, R10, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0500*/              @!P1 IADD3 R8, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0510*/                   IMAD.IADD R6, R8, 0x1, R13 ;
        /*0520*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0530*/                   SHF.R.S32.HI R10, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0540*/                   ISETP.GT.AND P1, PT, R10.reuse, R0, PT ;
        /*0550*/                   LEA R6, P2, R10, R4, 0x2 ;
        /*0560*/                   LEA.HI.X.SX32 R7, R10, R5, 0x2, P2 ;
        /*0570*/               @P1 BRA `(.L_x_7) ;
        /*0580*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_7:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0590*/                   ISETP.GT.AND P1, PT, R9, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*05a0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*05b0*/                   SEL R6, R10, R13, P1 ;
        /*05c0*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*05d0*/              @!P1 IADD3 R8, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*05e0*/                   IMAD.MOV.U32 R7, RZ, RZ, R8 ;
        /*05f0*/                   BRA.U UP1, `(.L_x_8) ;
.L_x_3:
        /*0600*/                   UISETP.GT.AND UP1, UPT, UR4, 0x1, UPT ;
        /*0610*/                   BRA.U !UP1, `(.L_x_9) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0620*/                   LDC.64 R4, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0630*/                   IMAD.IADD R8, R6, 0x1, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0640*/                   IMAD.MOV.U32 R11, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0650*/                   LEA.HI R8, R8, R8, RZ, 0x1 ;
        /*0660*/                   SHF.R.S32.HI R13, RZ, 0x1, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0670*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*0680*/                   LEA R8, P2, R13, R4, 0x2 ;
        /*0690*/                   LEA.HI.X.SX32 R9, R13, R5, 0x2, P2 ;
        /*06a0*/              @!P1 LDG.E R11, desc[UR6][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*06b0*/                   IADD3 R10, PT, PT, R13, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*06c0*/                   ISETP.GT.AND P1, PT, R11, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*06d0*/                   IMAD.MOV.U32 R11, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*06e0*/                   SEL R7, R7, R10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*06f0*/                   SEL R10, R13, R6, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0700*/                   IMAD.IADD R6, R7, 0x1, R10 ;
        /*0710*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0720*/                   SHF.R.S32.HI R13, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0730*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*0740*/                   LEA R4, P2, R13, R4, 0x2 ;
        /*0750*/                   LEA.HI.X.SX32 R5, R13, R5, 0x2, P2 ;
        /*0760*/               @P1 BRA `(.L_x_10) ;
        /*0770*/                   LDG.E R11, desc[UR6][R4.64] ;
.L_x_10:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0780*/                   ISETP.GT.AND P1, PT, R11, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0790*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*07a0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*07b0*/                   SEL R6, R13, R10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*07c0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*07d0*/              @!P1 IADD3 R7, PT, PT, R13, 0x1, RZ ;
.L_x_9:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*07e0*/                   LDC R8, c[0x0][0x3cc] ;
        /*07f0*/                   UISETP.NE.U32.OR UP0, UPT, UR4, URZ, UP0 ;
        /*0800*/                   LDC.64 R14, c[0x0][0x3b0] ;
        /*0810*/                   BRA.U !UP0, `(.L_x_11) ;
.L_x_13:
        /*0820*/                   IMAD.MOV.U32 R9, RZ, RZ, R7 ;
        /*0830*/                   IMAD.MOV.U32 R7, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0840*/                   IMAD.IADD R0, R9, 0x1, R6 ;
        /*0850*/                   LEA.HI R4, R0, R0, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0860*/                   IMAD.MOV.U32 R0, RZ, RZ, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0870*/                   SHF.R.S32.HI R11, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0880*/                   ISETP.GT.AND P1, PT, R11.reuse, R0, PT ;
        /*0890*/                   LEA R4, P2, R11, R14, 0x2 ;
        /*08a0*/                   LEA.HI.X.SX32 R5, R11, R15, 0x2, P2 ;
        /*08b0*/               @P1 BRA `(.L_x_12) ;
        /*08c0*/                   LDG.E R7, desc[UR6][R4.64] ;
.L_x_12:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*08d0*/                   ISETP.GT.AND P1, PT, R7, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*08e0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*08f0*/                   SEL R6, R11, R6, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0900*/                   UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0910*/              @!P1 IADD3 R9, PT, PT, R11, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0920*/                   IMAD.MOV.U32 R7, RZ, RZ, R9 ;
        /*0930*/                   BRA.U UP0, `(.L_x_13) ;
.L_x_11:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*0940*/                   IADD3 R6, PT, PT, R7, -0x1, RZ ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0950*/                   LDC.64 R14, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*0960*/                   IADD3 R7, PT, PT, R0, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0970*/                   LDC.64 R4, c[0x0][0x3b0] ;
        /*0980*/                   IMNMX R9, R7, R6, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*0990*/                   LDC.64 R10, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*09a0*/                   IADD3 R8, PT, PT, R12.reuse, -0x9, RZ ;
        /*09b0*/                   IADD3 R22, PT, PT, R12, -0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*09c0*/                   IMAD.MOV.U32 R20, RZ, RZ, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*09d0*/                   S2R R19, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*09e0*/                   LDCU UR4, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*09f0*/                   LEA R14, P1, R0.reuse, R14, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0a00*/                   LDC.64 R6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0a10*/                   LEA.HI.X.SX32 R15, R0, R15, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0a20*/                   IMAD.WIDE R4, R9, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0a30*/                   LDG.E R15, desc[UR6][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0a40*/                   LDG.E R5, desc[UR6][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*0a50*/                   IMAD.WIDE R10, R9, 0x4, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0a60*/                   LDG.E R17, desc[UR6][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 349
        /*0a70*/                   IMAD.WIDE R6, R9, 0x4, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 350
        /*0a80*/                   LDG.E R6, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*0a90*/                   IADD3 R9, PT, PT, R12.reuse, -0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0aa0*/                   LDC R11, c[0x0][0x3d8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 316
        /*0ab0*/                   S2R R14, SR_CTAID.Y ;
        /*0ac0*/                   ISETP.LT.AND P0, PT, R12.reuse, R15, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0ad0*/                   IMAD.IADD R0, R12, 0x1, -R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0ae0*/                   LDC.64 R4, c[0x0][0x388] ;
        /*0af0*/                   ISETP.GT.AND P1, PT, R0.reuse, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*0b00*/                   IADD3 R18, PT, PT, R0.reuse, 0x3, RZ ;
        /*0b10*/                   IADD3 R16, PT, PT, R0, 0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0b20*/               @P1 LDG.E R8, desc[UR6][R2.64+-0x24] ;
        /*0b30*/                   ISETP.GT.AND P1, PT, R18, 0x8, P0 ;
        /*0b40*/                   ISETP.GT.AND P2, PT, R16, 0x8, P0 ;
        /*0b50*/                   ISETP.LT.U32.AND P0, PT, R0, 0x7ffffff7, P0 ;
        /*0b60*/               @P1 LDG.E R9, desc[UR6][R2.64+-0x18] ;
        /*0b70*/               @P2 LDG.E R22, desc[UR6][R2.64+-0xc] ;
        /*0b80*/               @P0 LDG.E R20, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 351
        /*0b90*/                   IADD3 R10, PT, PT, R6, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0ba0*/                   IMNMX R10, RZ, R10, !PT ;
        /*0bb0*/                   IMAD.WIDE R6, R17, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 318
        /*0bc0*/                   ISETP.GE.U32.AND P2, PT, R14, 0x10, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0bd0*/                   LDCU.64 UR4, c[0x0][0x390] ;
        /*0be0*/                   IMNMX R13, R10, 0x3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0bf0*/                   LDC.64 R2, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0c00*/                   LEA R23, P0, R6, R4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0c10*/                   IMAD.IADD R10, R13, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0c20*/                   LEA.HI.X R7, R6, R5, R7, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0c30*/                   IMAD.SHL.U32 R4, R19, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0c40*/                   IADD3 R6, PT, PT, R10, 0x3, RZ ;
        /*0c50*/                   ISETP.NE.U32.AND P1, PT, R17, RZ, !P2 ;
        /*0c60*/                   IMAD R6, R6, R11.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0c70*/                   LOP3.LUT R19, R4, 0x1fe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0c80*/                   IMAD R26, R10.reuse, R11, RZ ;
        /*0c90*/                   IADD3 R4, PT, PT, R10, 0x6, RZ ;
        /*0ca0*/                   LEA R10, P5, R6, R23, 0x1 ;
        /*0cb0*/                   ISETP.LT.AND P4, PT, R18, 0x9, P1 ;
        /*0cc0*/                   IMAD R28, R4, R11, RZ ;
        /*0cd0*/                   LEA R24, P3, R26, R23, 0x1 ;
        /*0ce0*/                   IMAD R30, R11, 0x9, R26 ;
        /*0cf0*/                   LEA.HI.X.SX32 R11, R6, R7.reuse, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0d00*/                   IMAD R19, R14, 0x200, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d10*/                   LEA.HI.X.SX32 R25, R26, R7, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0d20*/                   IMAD.MOV.U32 R13, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d30*/                   IMAD.WIDE.U32 R26, R19.reuse, 0x2, R10 ;
        /*0d40*/                   ISETP.LT.AND P0, PT, R0, 0x9, P1 ;
        /*0d50*/                   LEA R4, P3, R28, R23.reuse, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0d60*/               @P4 LDG.E R13, desc[UR6][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d70*/                   LEA R6, P5, R30, R23, 0x1 ;
        /*0d80*/                   ISETP.LT.AND P4, PT, R16, 0x9, P1 ;
        /*0d90*/                   ISETP.GT.U32.AND P1, PT, R0, 0x7ffffff6, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0da0*/                   IMAD.MOV.U32 R17, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0db0*/                   LEA.HI.X.SX32 R5, R28, R7.reuse, 0x1, P3 ;
        /*0dc0*/                   IMAD.WIDE.U32 R24, R19, 0x2, R24 ;
        /*0dd0*/                   LEA.HI.X.SX32 R7, R30, R7, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0de0*/                   ISETP.GE.AND P3, PT, R12, R15, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0df0*/                   IMAD.MOV.U32 R12, RZ, RZ, RZ ;
        /*0e00*/               @P0 LDG.E R17, desc[UR6][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0e10*/                   IMAD.WIDE.U32 R28, R19.reuse, 0x2, R6 ;
        /*0e20*/                   ISETP.LT.U32.AND P0, PT, R14, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*0e30*/                   LDC.64 R6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0e40*/               @P1 LDG.E R12, desc[UR6][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0e50*/                   IMAD.WIDE.U32 R24, R19, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*0e60*/                   LDC.64 R4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0e70*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0e80*/               @P4 LDG.E R15, desc[UR6][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0e90*/                   IMAD.MOV.U32 R24, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0ea0*/                   IMAD.SHL.U32 R25, R19, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*0eb0*/                   IMAD.WIDE R6, R21, 0x4000, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*0ec0*/                   IMAD.WIDE R4, R21, 0x4000, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*0ed0*/                   PRMT R29, RZ, 0x7610, R29 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*0ee0*/                   IMAD.WIDE.U32 R6, R19, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*0ef0*/                   IMAD.WIDE.U32 R4, R19, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f00*/                   LEA R10, P5, R8, R2, 0xe ;
        /*0f10*/                   LEA.HI.X.SX32 R11, R8, R3, 0xe, P5 ;
        /*0f20*/                   ISETP.GT.AND P5, PT, R0, 0x8, P0 ;
        /*0f30*/                   IMAD.WIDE.U32 R26, R19, 0x2, R10 ;
        /*0f40*/                   LEA R10, P1, R9, R2, 0xe ;
        /*0f50*/                   LEA.HI.X.SX32 R11, R9, R3, 0xe, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0f60*/               @P5 LDG.E R14, desc[UR6][R26.64] ;
        /*0f70*/                   ISETP.GT.AND P1, PT, R18, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f80*/                   LEA R8, P4, R22, R2.reuse, 0xe ;
        /*0f90*/                   IMAD.WIDE.U32 R10, R19, 0x2, R10 ;
        /*0fa0*/                   LEA R2, P5, R20, R2, 0xe ;
        /*0fb0*/                   LEA.HI.X.SX32 R9, R22, R3.reuse, 0xe, P4 ;
        /*0fc0*/                   ISETP.GT.AND P4, PT, R16, 0x8, P0 ;
        /*0fd0*/                   LEA.HI.X.SX32 R3, R20, R3, 0xe, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0fe0*/               @P1 LDG.E R24, desc[UR6][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0ff0*/                   LEA R20, P1, R19.reuse, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1000*/                   CS2R R22, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1010*/                   PRMT R27, RZ, 0x7610, R27 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1020*/                   IMAD.WIDE.U32 R8, R19, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*1030*/                   LEA.HI.X R21, R25, UR5, RZ, 0x1, P1 ;
        /*1040*/                   ISETP.LT.U32.AND P0, PT, R0, 0x7ffffff7, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1050*/               @P4 LDG.E R22, desc[UR6][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1060*/              @!P2 LDG.E.U16 R27, desc[UR6][R20.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1070*/                   IMAD.WIDE.U32 R2, R19, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1080*/                   PRMT R25, RZ, 0x7610, R25 ;
        /*1090*/                   PRMT R10, RZ, 0x7610, R10 ;
        /*10a0*/              @!P2 LDG.E.U16 R29, desc[UR6][R20.64] ;
        /*10b0*/                   PRMT R26, RZ, 0x7610, R26 ;
        /*10c0*/                   PRMT R19, RZ, 0x7610, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*10d0*/               @P0 LDG.E R23, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*10e0*/                   PRMT R11, RZ, 0x7610, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 409
        /*10f0*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1100*/              @!P2 LDG.E.U16 R25, desc[UR6][R20.64+0x2] ;
        /*1110*/                   PRMT R9, RZ, 0x7610, R9 ;
        /*1120*/              @!P2 LDG.E.U16 R10, desc[UR6][R20.64+0xa] ;
        /*1130*/              @!P2 LDG.E.U16 R26, desc[UR6][R20.64+0x4] ;
        /*1140*/              @!P2 LDG.E.U16 R19, desc[UR6][R20.64+0xc] ;
        /*1150*/              @!P2 LDG.E.U16 R11, desc[UR6][R20.64+0x6] ;
        /*1160*/              @!P2 LDG.E.U16 R9, desc[UR6][R20.64+0xe] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 409
        /*1170*/              @!P2 LDG.E R8, desc[UR6][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1180*/                   ISETP.GE.AND P4, PT, R0, 0x9, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1190*/                   PRMT R2, R17, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*11a0*/                   ISETP.GE.AND P0, PT, R16, 0x9, PT ;
        /*11b0*/                   ISETP.GE.AND P1, PT, R18, 0x9, PT ;
        /*11c0*/                   ISETP.GT.U32.AND P5, PT, R0, 0x7ffffff6, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 418
        /*11d0*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
        /*11e0*/              @!P2 LDG.E R3, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*11f0*/               @P4 PRMT R2, R14, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*1200*/                   PRMT R2, R2, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1210*/                   SEL R0, R17, R14, !P4 ;
        /*1220*/                   SEL R14, R13.reuse, R24, !P1 ;
        /*1230*/               @P1 PRMT R13, R13, 0x7610, R24 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1240*/                   FHFMA.BF16 R27, R2.reuse, R27, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1250*/               @P0 PRMT R2, R2, 0x7610, R22 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*1260*/                   PRMT R2, R12, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1270*/                   FHFMA.BF16 R29, R0, R29, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1280*/                   SEL R0, R15, R22, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1290*/              @!P5 PRMT R2, R23, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*12a0*/                   FHFMA.BF16 R25, R14, R25, R29 ;
        /*12b0*/                   FHFMA.BF16 R10, R13.H1, R10, R27 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*12c0*/                   SEL R7, R12, R23, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*12d0*/                   FHFMA.BF16 R0, R0, R26, R25 ;
        /*12e0*/                   FHFMA.BF16 R19, R2.H1, R19, R10 ;
        /*12f0*/                   FHFMA.BF16 R11, R7, R11, R0 ;
        /*1300*/                   FHFMA.BF16 R9, R2, R9, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 425
        /*1310*/                   PREEXIT ;
	// Four dilated BF16 taps read saved state or current inputs, depending on token position. The FP32 accumulation is rounded before SiLU and optional residual adds.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1320*/                   F2F.BF16.F32 R11, R11 ;
        /*1330*/                   F2F.BF16.F32 R9, R9 ;
        /*1340*/                   IMAD.U32 R0, R11, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1350*/                   FMUL R6, R0, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1360*/                   IMAD.U32 R2, R9, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1370*/                   FSETP.GEU.AND P0, PT, R6, -126, PT ;
        /*1380*/                   FMUL R10, R2, -1.4426950216293334961 ;
        /*1390*/                   FSETP.GEU.AND P1, PT, R10, -126, PT ;
        /*13a0*/              @!P0 FMUL R6, R6, 0.5 ;
        /*13b0*/                   MUFU.EX2 R7, R6 ;
        /*13c0*/              @!P1 FMUL R10, R10, 0.5 ;
        /*13d0*/                   MUFU.EX2 R11, R10 ;
        /*13e0*/              @!P0 FMUL R7, R7, R7 ;
        /*13f0*/                   IMAD.MOV.U32 R10, RZ, RZ, 0x3e800000 ;
        /*1400*/                   FADD R7, R7, 1 ;
        /*1410*/              @!P1 FMUL R11, R11, R11 ;
        /*1420*/                   FSETP.GT.AND P0, PT, R7, 8.50705917302346158658e+37, PT ;
        /*1430*/                   FADD R11, R11, 1 ;
        /*1440*/                   FSEL R6, R10, 1, P0 ;
        /*1450*/                   FSETP.GT.AND P1, PT, R11, 8.50705917302346158658e+37, PT ;
        /*1460*/                   FSEL R10, R10, 1, P1 ;
        /*1470*/               @P0 FMUL R7, R7, 0.25 ;
        /*1480*/                   MUFU.RCP R7, R7 ;
        /*1490*/               @P1 FMUL R11, R11, 0.25 ;
        /*14a0*/                   MUFU.RCP R11, R11 ;
        /*14b0*/                   FMUL R9, R7, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*14c0*/                   FMUL R9, R0, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*14d0*/                   FMUL R13, R11, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*14e0*/                   FMUL R2, R2, R13 ;
        /*14f0*/                   F2FP.BF16.F32.PACK_AB R0, R2, R9 ;
        /*1500*/                   PRMT R2, R0.reuse, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1510*/                   SEL R7, R0, RZ, !P3 ;
        /*1520*/                   SEL R2, R2, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 417
        /*1530*/                   PRMT R7, R7, 0x5410, R2 ;
        /*1540*/                   HFMA2.BF16_V2 R8, R7, 1, 1, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 426
        /*1550*/                   HADD2.BF16_V2 R3, R8, R3 ;
        /*1560*/               @P2 EXIT ;
        /*1570*/                   STG.E desc[UR6][R4.64], R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*1580*/                   EXIT ;
.L_x_14:
        /*1590*/                   BRA `(.L_x_14);
        /*15a0*/                   NOP;
        /*15b0*/                   NOP;
        /*15c0*/                   NOP;
        /*15d0*/                   NOP;
        /*15e0*/                   NOP;
        /*15f0*/                   NOP;
        /*1600*/                   NOP;
        /*1610*/                   NOP;
        /*1620*/                   NOP;
        /*1630*/                   NOP;
        /*1640*/                   NOP;
        /*1650*/                   NOP;
        /*1660*/                   NOP;
        /*1670*/                   NOP;
.L_x_15:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
