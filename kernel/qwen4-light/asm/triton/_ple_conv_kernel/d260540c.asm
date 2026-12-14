// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_conv_kernel/d260540c.ptx
// PTX SHA-256 cde07cb64db08e217dc596b9b9e5d555a7ec8a0d32362271a5ecce49f6f62a94
// Resources are 34 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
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
        /*0010*/                   S2R R18, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0020*/                   LDC.U8 R0, c[0x0][0x3c8] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0040*/                   IMAD.MOV.U32 R15, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 321
        /*0050*/                   ACQBULK ;
	// One CTA handles one token and 512 channels. Prefill/spec find the request by cumulative-boundary search and derive the state address; decode maps directly.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0060*/                   LDCU UR4, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0070*/                   LDC.64 R10, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0080*/                   LOP3.LUT P0, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*0090*/                   LDC R0, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*00a0*/                   IMAD.MOV.U32 R14, RZ, RZ, R18 ;
        /*00b0*/                   LEA R10, P1, R18, R10, 0x3 ;
        /*00c0*/                   LEA.HI.X R11, R18, R11, RZ, 0x3, P1 ;
        /*00d0*/               @P0 LDG.E.64 R14, desc[UR6][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*00e0*/                   UISETP.GE.AND UP0, UPT, UR4, 0x1, UPT ;
        /*00f0*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
        /*0100*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0110*/                   LDCU UR4, c[0x0][0x3d0] ;
        /*0120*/                   IADD3 R4, PT, PT, R0, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 336
        /*0130*/                   IMAD.MOV.U32 R5, RZ, RZ, 0x1 ;
        /*0140*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*0150*/                   UISETP.GT.U32.AND UP1, UPT, UR4, URZ, UPT ;
        /*0160*/                   BRA.U UP1, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0170*/                   LDC.64 R8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0180*/                   IMAD.IADD R2, R4, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0190*/                   IMAD.MOV.U32 R7, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*01a0*/                   LEA.HI R2, R2, R2, RZ, 0x1 ;
        /*01b0*/                   SHF.R.S32.HI R13, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*01c0*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*01d0*/                   LEA R2, P2, R13, R8, 0x2 ;
        /*01e0*/                   LEA.HI.X.SX32 R3, R13, R9, 0x2, P2 ;
        /*01f0*/               @P1 BRA `(.L_x_2) ;
        /*0200*/                   LDG.E R7, desc[UR6][R2.64] ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0210*/                   ISETP.GT.AND P1, PT, R7, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0220*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*0230*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0240*/                   SEL R4, R13, R4, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0250*/              @!P1 IADD3 R5, PT, PT, R13, 0x1, RZ ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0260*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
        /*0270*/                   BRA.U !UP1, `(.L_x_3) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0280*/                   LDC R0, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0290*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*02a0*/                   LDC.64 R2, c[0x0][0x3b0] ;
.L_x_8:
        /*02b0*/                   IMAD.MOV.U32 R9, RZ, RZ, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*02c0*/                   IMAD.IADD R5, R9, 0x1, R4 ;
        /*02d0*/                   LEA.HI R5, R5, R5, RZ, 0x1 ;
        /*02e0*/                   SHF.R.S32.HI R13, RZ, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*02f0*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
        /*0300*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*0310*/                   LEA R6, P2, R13, R2, 0x2 ;
        /*0320*/                   LEA.HI.X.SX32 R7, R13, R3, 0x2, P2 ;
        /*0330*/               @P1 BRA `(.L_x_4) ;
        /*0340*/                   LDG.E R5, desc[UR6][R6.64] ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0350*/                   ISETP.GT.AND P1, PT, R5, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0360*/                   IMAD.MOV.U32 R7, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0370*/              @!P1 IADD3 R9, PT, PT, R13.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0380*/                   SEL R13, R13, R4, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0390*/                   IMAD.MOV.U32 R6, RZ, RZ, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*03a0*/                   IMAD.IADD R4, R6, 0x1, R13 ;
        /*03b0*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*03c0*/                   SHF.R.S32.HI R8, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*03d0*/                   ISETP.GT.AND P1, PT, R8.reuse, R0, PT ;
        /*03e0*/                   LEA R4, P2, R8, R2, 0x2 ;
        /*03f0*/                   LEA.HI.X.SX32 R5, R8, R3, 0x2, P2 ;
        /*0400*/               @P1 BRA `(.L_x_5) ;
        /*0410*/                   LDG.E R7, desc[UR6][R4.64] ;
.L_x_5:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0420*/                   ISETP.GT.AND P1, PT, R7, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0430*/                   IMAD.MOV.U32 R7, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0440*/                   SEL R13, R8, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0450*/              @!P1 IADD3 R6, PT, PT, R8, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0460*/                   IMAD.IADD R4, R6, 0x1, R13 ;
        /*0470*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*0480*/                   SHF.R.S32.HI R8, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0490*/                   ISETP.GT.AND P1, PT, R8.reuse, R0, PT ;
        /*04a0*/                   LEA R4, P2, R8, R2, 0x2 ;
        /*04b0*/                   LEA.HI.X.SX32 R5, R8, R3, 0x2, P2 ;
        /*04c0*/               @P1 BRA `(.L_x_6) ;
        /*04d0*/                   LDG.E R7, desc[UR6][R4.64] ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*04e0*/                   ISETP.GT.AND P1, PT, R7, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*04f0*/                   IMAD.MOV.U32 R7, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0500*/                   SEL R13, R8, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0510*/              @!P1 IADD3 R6, PT, PT, R8, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0520*/                   IMAD.IADD R4, R6, 0x1, R13 ;
        /*0530*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*0540*/                   SHF.R.S32.HI R8, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0550*/                   ISETP.GT.AND P1, PT, R8.reuse, R0, PT ;
        /*0560*/                   LEA R4, P2, R8, R2, 0x2 ;
        /*0570*/                   LEA.HI.X.SX32 R5, R8, R3, 0x2, P2 ;
        /*0580*/               @P1 BRA `(.L_x_7) ;
        /*0590*/                   LDG.E R7, desc[UR6][R4.64] ;
.L_x_7:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*05a0*/                   ISETP.GT.AND P1, PT, R7, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*05b0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*05c0*/                   SEL R4, R8, R13, P1 ;
        /*05d0*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*05e0*/              @!P1 IADD3 R6, PT, PT, R8, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*05f0*/                   IMAD.MOV.U32 R5, RZ, RZ, R6 ;
        /*0600*/                   BRA.U UP1, `(.L_x_8) ;
.L_x_3:
        /*0610*/                   UISETP.GT.AND UP1, UPT, UR4, 0x1, UPT ;
        /*0620*/                   BRA.U !UP1, `(.L_x_9) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0630*/                   LDC.64 R2, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0640*/                   IMAD.IADD R6, R4, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0650*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0660*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0670*/                   SHF.R.S32.HI R13, RZ, 0x1, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0680*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*0690*/                   LEA R6, P2, R13, R2, 0x2 ;
        /*06a0*/                   LEA.HI.X.SX32 R7, R13, R3, 0x2, P2 ;
        /*06b0*/              @!P1 LDG.E R9, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*06c0*/                   IADD3 R8, PT, PT, R13, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*06d0*/                   ISETP.GT.AND P1, PT, R9, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*06e0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*06f0*/                   SEL R5, R5, R8, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0700*/                   SEL R8, R13, R4, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0710*/                   IMAD.IADD R4, R5, 0x1, R8 ;
        /*0720*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*0730*/                   SHF.R.S32.HI R13, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0740*/                   ISETP.GT.AND P1, PT, R13.reuse, R0, PT ;
        /*0750*/                   LEA R2, P2, R13, R2, 0x2 ;
        /*0760*/                   LEA.HI.X.SX32 R3, R13, R3, 0x2, P2 ;
        /*0770*/               @P1 BRA `(.L_x_10) ;
        /*0780*/                   LDG.E R9, desc[UR6][R2.64] ;
.L_x_10:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0790*/                   ISETP.GT.AND P1, PT, R9, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*07a0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*07b0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*07c0*/                   SEL R4, R13, R8, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*07d0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*07e0*/              @!P1 IADD3 R5, PT, PT, R13, 0x1, RZ ;
.L_x_9:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*07f0*/                   LDC R6, c[0x0][0x3cc] ;
        /*0800*/                   UISETP.NE.U32.OR UP0, UPT, UR4, URZ, UP0 ;
        /*0810*/                   LDC.64 R12, c[0x0][0x3b0] ;
        /*0820*/                   BRA.U !UP0, `(.L_x_11) ;
.L_x_13:
        /*0830*/                   IMAD.MOV.U32 R7, RZ, RZ, R5 ;
        /*0840*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0850*/                   IMAD.IADD R0, R7, 0x1, R4 ;
        /*0860*/                   LEA.HI R2, R0, R0, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0870*/                   IMAD.MOV.U32 R0, RZ, RZ, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0880*/                   SHF.R.S32.HI R9, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0890*/                   ISETP.GT.AND P1, PT, R9.reuse, R0, PT ;
        /*08a0*/                   LEA R2, P2, R9, R12, 0x2 ;
        /*08b0*/                   LEA.HI.X.SX32 R3, R9, R13, 0x2, P2 ;
        /*08c0*/               @P1 BRA `(.L_x_12) ;
        /*08d0*/                   LDG.E R5, desc[UR6][R2.64] ;
.L_x_12:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*08e0*/                   ISETP.GT.AND P1, PT, R5, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*08f0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0900*/                   SEL R4, R9, R4, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0910*/                   UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0920*/              @!P1 IADD3 R7, PT, PT, R9, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0930*/                   IMAD.MOV.U32 R5, RZ, RZ, R7 ;
        /*0940*/                   BRA.U UP0, `(.L_x_13) ;
.L_x_11:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*0950*/                   IADD3 R4, PT, PT, R5, -0x1, RZ ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0960*/                   LDC.64 R6, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*0970*/                   IADD3 R5, PT, PT, R0, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0980*/                   LDC.64 R2, c[0x0][0x3b0] ;
        /*0990*/                   IMNMX R9, R5, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*09a0*/                   LDC.64 R20, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*09b0*/                   IADD3 R16, PT, PT, R18.reuse, -0x9, RZ ;
        /*09c0*/                   IADD3 R8, PT, PT, R18, -0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*09d0*/                   S2R R26, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*09e0*/                   LDCU UR4, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*09f0*/                   LEA R6, P1, R0.reuse, R6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0a00*/                   LDC.64 R4, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 316
        /*0a10*/                   S2R R22, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*0a20*/                   LDCU.64 UR8, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0a30*/                   LEA.HI.X.SX32 R7, R0, R7, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*0a40*/                   LDCU.64 UR10, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0a50*/                   IMAD.WIDE R2, R9, 0x4, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0a60*/                   LDG.E R23, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0a70*/                   LDC.64 R12, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0a80*/                   LDG.E R3, desc[UR6][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 386
        /*0a90*/                   SHF.R.S32.HI R17, RZ, 0x1f, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*0aa0*/                   IMAD.WIDE R20, R9, 0x4, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0ab0*/                   LDC.64 R6, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0ac0*/                   LDG.E R20, desc[UR6][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 349
        /*0ad0*/                   IMAD.WIDE R4, R9, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 350
        /*0ae0*/                   LDG.E R25, desc[UR6][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*0af0*/                   IADD3 R2, PT, PT, R18.reuse, -0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0b00*/                   LDC R21, c[0x0][0x3d8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 386
        /*0b10*/                   SHF.R.S32.HI R9, RZ, 0x1f, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0b20*/                   IMAD.MOV.U32 R4, RZ, RZ, R18 ;
        /*0b30*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
        /*0b40*/                   ISETP.LT.AND P0, PT, R18.reuse, R23, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0b50*/                   IMAD.IADD R24, R18, 0x1, -R3 ;
        /*0b60*/                   ISETP.GT.AND P1, PT, R24, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0b70*/               @P1 LDG.E.64 R16, desc[UR6][R10.64+-0x48] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*0b80*/                   IADD3 R0, PT, PT, R24.reuse, 0x3, RZ ;
        /*0b90*/                   IADD3 R19, PT, PT, R24, 0x6, RZ ;
        /*0ba0*/                   ISETP.GT.AND P1, PT, R0, 0x8, P0 ;
        /*0bb0*/                   ISETP.GT.AND P2, PT, R19, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 386
        /*0bc0*/                   SHF.R.S32.HI R3, RZ, 0x1f, R2 ;
        /*0bd0*/                   ISETP.LT.U32.AND P0, PT, R24, 0x7ffffff7, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0be0*/               @P1 LDG.E.64 R2, desc[UR6][R10.64+-0x30] ;
        /*0bf0*/               @P2 LDG.E.64 R8, desc[UR6][R10.64+-0x18] ;
        /*0c00*/               @P0 LDG.E.64 R4, desc[UR6][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 351
        /*0c10*/                   IADD3 R25, PT, PT, R25, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0c20*/                   ISETP.GE.AND P2, PT, R18, R23, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0c30*/                   IMAD.SHL.U32 R18, R26, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0c40*/                   IMNMX R25, RZ, R25, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 351
        /*0c50*/                   ISETP.LT.U32.AND P0, PT, R22, 0x10, !P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0c60*/                   LOP3.LUT R23, R18, 0x1fe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0c70*/                   IMNMX R25, R25, 0x3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 351
        /*0c80*/                   ISETP.GT.AND P1, PT, R24, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0c90*/                   IMAD R23, R22, 0x200, R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0ca0*/                   IMAD.IADD R28, R25, 0x1, R24 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0cb0*/                   IMAD.MOV.U32 R10, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0cc0*/                   IADD3 R18, PT, PT, R28, 0x3, RZ ;
        /*0cd0*/                   IMAD R18, R18, R21, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0ce0*/                   LEA R26, P3, R16, R6, 0xe ;
        /*0cf0*/                   LEA.HI.X R27, R16, R7, R17, 0xe, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d00*/                   IMAD.WIDE R16, R20, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 318
        /*0d10*/                   ISETP.GE.U32.AND P3, PT, R22, 0x10, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0d20*/                   LDCU.64 UR4, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0d30*/                   IMAD.WIDE.U32 R26, R23, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d40*/                   LEA R25, P4, R16, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d50*/                   IMAD R22, R28.reuse, R21, RZ ;
        /*0d60*/                   IADD3 R12, PT, PT, R28, 0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0d70*/               @P1 LDG.E R10, desc[UR6][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d80*/                   LEA.HI.X R17, R16, R13, R17, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d90*/                   LEA R28, P4, R22, R25, 0x1 ;
        /*0da0*/                   ISETP.NE.U32.AND P1, PT, R20, RZ, !P3 ;
        /*0db0*/                   LEA.HI.X.SX32 R29, R22, R17, 0x1, P4 ;
        /*0dc0*/                   IMAD R12, R12, R21, RZ ;
        /*0dd0*/                   ISETP.LT.AND P4, PT, R24, 0x9, P1 ;
        /*0de0*/                   LEA R20, P5, R18, R25, 0x1 ;
        /*0df0*/                   IMAD R11, R21, 0x9, R22 ;
        /*0e00*/                   LEA.HI.X.SX32 R21, R18, R17, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0e10*/                   IMAD.MOV.U32 R13, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0e20*/                   LEA R26, P5, R12, R25, 0x1 ;
        /*0e30*/                   IMAD.WIDE.U32 R30, R23, 0x2, R28 ;
        /*0e40*/                   LEA.HI.X.SX32 R27, R12, R17, 0x1, P5 ;
        /*0e50*/                   LEA R16, P5, R11.reuse, R25, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0e60*/               @P4 LDG.E R13, desc[UR6][R30.64] ;
        /*0e70*/                   ISETP.LT.AND P4, PT, R0, 0x9, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0e80*/                   LEA.HI.X.SX32 R17, R11, R17, 0x1, P5 ;
        /*0e90*/                   ISETP.LT.AND P5, PT, R19, 0x9, P1 ;
        /*0ea0*/                   ISETP.GT.U32.AND P1, PT, R24, 0x7ffffff6, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*0eb0*/                   IMAD.SHL.U32 R25, R14.reuse, 0x4000, RZ ;
        /*0ec0*/                   SHF.L.U64.HI R28, R14, 0xe, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0ed0*/                   IMAD.MOV.U32 R11, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0ee0*/                   IMAD.WIDE.U32 R14, R23, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0ef0*/                   IMAD.MOV.U32 R12, RZ, RZ, RZ ;
        /*0f00*/               @P4 LDG.E R11, desc[UR6][R14.64] ;
        /*0f10*/                   IMAD.MOV.U32 R22, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0f20*/                   IMAD.WIDE.U32 R26, R23, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f30*/                   LEA R18, P4, R2, R6, 0xe ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0f40*/                   IMAD.WIDE.U32 R16, R23, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0f50*/               @P5 LDG.E R12, desc[UR6][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f60*/                   LEA R20, P5, R8, R6, 0xe ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*0f70*/               @P1 LDG.E R22, desc[UR6][R16.64] ;
        /*0f80*/                   ISETP.GT.AND P1, PT, R19, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f90*/                   LEA.HI.X R19, R2, R7.reuse, R3, 0xe, P4 ;
        /*0fa0*/                   ISETP.GT.AND P4, PT, R0, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*0fb0*/                   IADD3 R2, P6, PT, R25, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0fc0*/                   LEA.HI.X R21, R8, R7, R9, 0xe, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0fd0*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*0fe0*/                   IADD3.X R3, PT, PT, R28, UR9, RZ, P6, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*0ff0*/                   IMAD.MOV.U32 R30, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1000*/                   LEA R6, P6, R4, R6, 0xe ;
        /*1010*/                   IMAD.WIDE.U32 R26, R23, 0x2, R20 ;
        /*1020*/                   IMAD.WIDE.U32 R18, R23.reuse, 0x2, R18 ;
        /*1030*/                   LEA.HI.X R7, R4, R7, R5, 0xe, P6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1040*/               @P1 LDG.E R15, desc[UR6][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1050*/                   IMAD.WIDE.U32 R4, R23.reuse, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*1060*/                   LEA R16, P1, R23.reuse, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1070*/               @P4 LDG.E R30, desc[UR6][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*1080*/                   IMAD.SHL.U32 R2, R23, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1090*/                   IADD3 R8, P5, PT, R25, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*10a0*/                   PRMT R29, RZ, 0x7610, R29 ;
        /*10b0*/                   ISETP.LT.U32.AND P0, PT, R24, 0x7ffffff7, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*10c0*/                   IMAD.WIDE.U32 R6, R23.reuse, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*10d0*/                   PRMT R27, RZ, 0x7610, R27 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 409
        /*10e0*/              @!P3 LDG.E R14, desc[UR6][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*10f0*/                   LEA.HI.X R17, R2, UR5, RZ, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1100*/                   IADD3.X R9, PT, PT, R28, UR11, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1110*/                   PRMT R26, RZ, 0x7610, R26 ;
        /*1120*/              @!P3 LDG.E.U16 R29, desc[UR6][R16.64] ;
        /*1130*/                   PRMT R19, RZ, 0x7610, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1140*/                   IMAD.WIDE.U32 R8, R23, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1150*/              @!P3 LDG.E.U16 R27, desc[UR6][R16.64+0x8] ;
        /*1160*/                   PRMT R25, RZ, 0x7610, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1170*/                   IMAD.MOV.U32 R21, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1180*/                   PRMT R23, RZ, 0x7610, R23 ;
        /*1190*/              @!P3 LDG.E.U16 R26, desc[UR6][R16.64+0x2] ;
        /*11a0*/                   PRMT R20, RZ, 0x7610, R20 ;
        /*11b0*/              @!P3 LDG.E.U16 R19, desc[UR6][R16.64+0xa] ;
        /*11c0*/                   PRMT R18, RZ, 0x7610, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*11d0*/               @P0 LDG.E R21, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*11e0*/              @!P3 LDG.E.U16 R25, desc[UR6][R16.64+0x4] ;
        /*11f0*/              @!P3 LDG.E.U16 R23, desc[UR6][R16.64+0xc] ;
        /*1200*/              @!P3 LDG.E.U16 R20, desc[UR6][R16.64+0x6] ;
        /*1210*/              @!P3 LDG.E.U16 R18, desc[UR6][R16.64+0xe] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1220*/                   ISETP.GE.AND P1, PT, R0, 0x9, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 418
        /*1230*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1240*/                   ISETP.GE.AND P4, PT, R24, 0x9, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*1250*/                   IADD3 R0, PT, PT, R24, 0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 418
        /*1260*/              @!P3 LDG.E R3, desc[UR6][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1270*/                   ISETP.GE.AND P0, PT, R0, 0x9, PT ;
        /*1280*/                   ISETP.GT.U32.AND P5, PT, R24, 0x7ffffff6, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1290*/                   PRMT R2, R13.reuse, 0x7632, R2 ;
        /*12a0*/                   SEL R0, R13, R10, !P4 ;
        /*12b0*/               @P4 PRMT R2, R10, 0x7632, R2 ;
        /*12c0*/                   PRMT R9, R9, 0x7610, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*12d0*/                   PRMT R6, R6, 0x7610, R22 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*12e0*/                   SEL R11, R11, R30, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*12f0*/                   PRMT R11, R11, 0x7610, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1300*/               @P1 PRMT R9, R9, 0x7610, R30 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1310*/               @P0 PRMT R11, R11, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1320*/                   SEL R7, R12, R15, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1330*/                   FHFMA.BF16 R0, R0, R29, RZ ;
        /*1340*/                   FHFMA.BF16 R2, R2, R27, RZ ;
        /*1350*/                   FHFMA.BF16 R0, R11, R26, R0 ;
        /*1360*/                   FHFMA.BF16 R2, R9.H1, R19, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1370*/                   SEL R22, R22, R21, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1380*/              @!P5 PRMT R6, R6, 0x7610, R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1390*/                   FHFMA.BF16 R7, R7, R25, R0 ;
        /*13a0*/                   FHFMA.BF16 R11, R11.H1, R23, R2 ;
        /*13b0*/                   FHFMA.BF16 R20, R22, R20, R7 ;
        /*13c0*/                   FHFMA.BF16 R18, R6.H1, R18, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 425
        /*13d0*/                   PREEXIT ;
	// Four dilated BF16 taps read saved state or current inputs, depending on token position. The FP32 accumulation is rounded before SiLU and optional residual adds.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*13e0*/                   F2F.BF16.F32 R20, R20 ;
        /*13f0*/                   F2F.BF16.F32 R18, R18 ;
        /*1400*/                   IMAD.U32 R0, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1410*/                   FMUL R6, R0, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1420*/                   IMAD.U32 R2, R18, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1430*/                   FSETP.GEU.AND P0, PT, R6, -126, PT ;
        /*1440*/                   FMUL R8, R2, -1.4426950216293334961 ;
        /*1450*/                   FSETP.GEU.AND P1, PT, R8, -126, PT ;
        /*1460*/              @!P0 FMUL R6, R6, 0.5 ;
        /*1470*/                   MUFU.EX2 R7, R6 ;
        /*1480*/              @!P1 FMUL R8, R8, 0.5 ;
        /*1490*/                   MUFU.EX2 R9, R8 ;
        /*14a0*/              @!P0 FMUL R7, R7, R7 ;
        /*14b0*/                   IMAD.MOV.U32 R8, RZ, RZ, 0x3e800000 ;
        /*14c0*/                   FADD R7, R7, 1 ;
        /*14d0*/              @!P1 FMUL R9, R9, R9 ;
        /*14e0*/                   FSETP.GT.AND P0, PT, R7, 8.50705917302346158658e+37, PT ;
        /*14f0*/                   FADD R9, R9, 1 ;
        /*1500*/                   FSEL R6, R8, 1, P0 ;
        /*1510*/                   FSETP.GT.AND P1, PT, R9, 8.50705917302346158658e+37, PT ;
        /*1520*/                   FSEL R8, R8, 1, P1 ;
        /*1530*/               @P0 FMUL R7, R7, 0.25 ;
        /*1540*/                   MUFU.RCP R7, R7 ;
        /*1550*/               @P1 FMUL R9, R9, 0.25 ;
        /*1560*/                   MUFU.RCP R9, R9 ;
        /*1570*/                   FMUL R11, R7, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1580*/                   FMUL R11, R0, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1590*/                   FMUL R13, R9, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*15a0*/                   FMUL R2, R2, R13 ;
        /*15b0*/                   F2FP.BF16.F32.PACK_AB R0, R2, R11 ;
        /*15c0*/                   PRMT R2, R0.reuse, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*15d0*/                   SEL R7, R0, RZ, !P2 ;
        /*15e0*/                   SEL R2, R2, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 417
        /*15f0*/                   PRMT R7, R7, 0x5410, R2 ;
        /*1600*/                   HFMA2.BF16_V2 R14, R7, 1, 1, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 426
        /*1610*/                   HADD2.BF16_V2 R3, R14, R3 ;
        /*1620*/               @P3 EXIT ;
        /*1630*/                   STG.E desc[UR6][R4.64], R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*1640*/                   EXIT ;
.L_x_14:
        /*1650*/                   BRA `(.L_x_14);
        /*1660*/                   NOP;
        /*1670*/                   NOP;
        /*1680*/                   NOP;
        /*1690*/                   NOP;
        /*16a0*/                   NOP;
        /*16b0*/                   NOP;
        /*16c0*/                   NOP;
        /*16d0*/                   NOP;
        /*16e0*/                   NOP;
        /*16f0*/                   NOP;
.L_x_15:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
