// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_conv_kernel/55fc5362.ptx
// PTX SHA-256 a070b18de6a5c47792fe2e25a753c53465e0847b647aef3d747ba03cdbb41525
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
        /*0010*/                   S2UR UR4, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0020*/                   LDCU.U8 UR5, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 321
        /*0030*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0040*/                   LDCU.64 UR6, c[0x0][0x3c0] ;
        /*0050*/                   LDCU.64 UR16, c[0x0][0x358] ;
        /*0060*/                   LDCU UR14, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0070*/                   ULOP3.LUT UP1, URZ, UR5, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0080*/                   ULEA UR5, UP0, UR4, UR6, 0x3 ;
        /*0090*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
        /*00a0*/                   ULEA.HI.X UR6, UR4, UR7, URZ, 0x3, UP0 ;
        /*00b0*/                   IMAD.U32 R10, RZ, RZ, UR5 ;
        /*00c0*/                   IMAD.U32 R11, RZ, RZ, UR6 ;
        /*00d0*/               @P0 LDG.E.64 R2, desc[UR16][R10.64] ;
	// One CTA handles one token and 512 channels. Prefill/spec find the request by cumulative-boundary search and derive the state address; decode maps directly.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*00e0*/                   LDCU UR6, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*00f0*/                   UMOV UR5, URZ ;
        /*0100*/                   UMOV UR8, UR4 ;
        /*0110*/                   UMOV UR9, UR5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0120*/                   UISETP.GE.AND UP0, UPT, UR6, 0x1, UPT ;
        /*0130*/                   UMOV UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 325
        /*0140*/               @P0 R2UR UR8, R2 ;
        /*0150*/               @P0 R2UR UR9, R3 ;
        /*0160*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*0170*/                   LDCU UR6, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 336
        /*0180*/                   IMAD.MOV.U32 R5, RZ, RZ, 0x1 ;
        /*0190*/                   UIADD3 UR7, UPT, UPT, UR14, 0x1, URZ ;
        /*01a0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*01b0*/                   IMAD.U32 R0, RZ, RZ, UR7 ;
        /*01c0*/                   UISETP.GT.U32.AND UP2, UPT, UR6, URZ, UPT ;
        /*01d0*/                   BRA.U UP2, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*01e0*/                   LDC.64 R6, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*01f0*/                   IMAD.IADD R2, R0, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0200*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0210*/                   LEA.HI R2, R2, R2, RZ, 0x1 ;
        /*0220*/                   SHF.R.S32.HI R9, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0230*/                   ISETP.GT.AND P0, PT, R9.reuse, UR14, PT ;
        /*0240*/                   LEA R2, P1, R9, R6, 0x2 ;
        /*0250*/                   LEA.HI.X.SX32 R3, R9, R7, 0x2, P1 ;
        /*0260*/               @P0 BRA `(.L_x_2) ;
        /*0270*/                   LDG.E R4, desc[UR16][R2.64] ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0280*/                   ISETP.GT.AND P0, PT, R4, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0290*/                   UIADD3 UR6, UPT, UPT, UR6, -0x1, URZ ;
        /*02a0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*02b0*/                   SEL R0, R9, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*02c0*/              @!P0 IADD3 R5, PT, PT, R9, 0x1, RZ ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*02d0*/                   UISETP.GT.AND UP2, UPT, UR6, 0x3, UPT ;
        /*02e0*/                   BRA.U !UP2, `(.L_x_3) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*02f0*/                   LDC.64 R2, c[0x0][0x3b0] ;
        /*0300*/                   LDCU UR14, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0310*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
.L_x_8:
        /*0320*/                   IMAD.MOV.U32 R7, RZ, RZ, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0330*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0340*/                   IMAD.IADD R4, R7, 0x1, R0 ;
        /*0350*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*0360*/                   SHF.R.S32.HI R9, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0370*/                   ISETP.GT.AND P0, PT, R9.reuse, UR14, PT ;
        /*0380*/                   LEA R4, P1, R9, R2, 0x2 ;
        /*0390*/                   LEA.HI.X.SX32 R5, R9, R3, 0x2, P1 ;
        /*03a0*/               @P0 BRA `(.L_x_4) ;
        /*03b0*/                   LDG.E R6, desc[UR16][R4.64] ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*03c0*/                   ISETP.GT.AND P0, PT, R6, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*03d0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*03e0*/              @!P0 IADD3 R7, PT, PT, R9.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*03f0*/                   SEL R9, R9, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0400*/                   IMAD.MOV.U32 R0, RZ, RZ, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0410*/                   IMAD.IADD R4, R0, 0x1, R9 ;
        /*0420*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*0430*/                   SHF.R.S32.HI R8, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0440*/                   ISETP.GT.AND P0, PT, R8.reuse, UR14, PT ;
        /*0450*/                   LEA R4, P1, R8, R2, 0x2 ;
        /*0460*/                   LEA.HI.X.SX32 R5, R8, R3, 0x2, P1 ;
        /*0470*/               @P0 BRA `(.L_x_5) ;
        /*0480*/                   LDG.E R6, desc[UR16][R4.64] ;
.L_x_5:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0490*/                   ISETP.GT.AND P0, PT, R6, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*04a0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*04b0*/                   SEL R9, R8, R9, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*04c0*/              @!P0 IADD3 R0, PT, PT, R8, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*04d0*/                   IMAD.IADD R4, R0, 0x1, R9 ;
        /*04e0*/                   LEA.HI R4, R4, R4, RZ, 0x1 ;
        /*04f0*/                   SHF.R.S32.HI R8, RZ, 0x1, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0500*/                   ISETP.GT.AND P0, PT, R8.reuse, UR14, PT ;
        /*0510*/                   LEA R4, P1, R8, R2, 0x2 ;
        /*0520*/                   LEA.HI.X.SX32 R5, R8, R3, 0x2, P1 ;
        /*0530*/               @P0 BRA `(.L_x_6) ;
        /*0540*/                   LDG.E R6, desc[UR16][R4.64] ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0550*/                   ISETP.GT.AND P0, PT, R6, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0560*/                   SEL R9, R8, R9, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0570*/              @!P0 IADD3 R0, PT, PT, R8, 0x1, RZ ;
        /*0580*/                   IMAD.MOV.U32 R6, RZ, RZ, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0590*/                   IMAD.IADD R0, R6, 0x1, R9 ;
        /*05a0*/                   LEA.HI R0, R0, R0, RZ, 0x1 ;
        /*05b0*/                   SHF.R.S32.HI R8, RZ, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*05c0*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
        /*05d0*/                   ISETP.GT.AND P0, PT, R8.reuse, UR14, PT ;
        /*05e0*/                   LEA R4, P1, R8, R2, 0x2 ;
        /*05f0*/                   LEA.HI.X.SX32 R5, R8, R3, 0x2, P1 ;
        /*0600*/               @P0 BRA `(.L_x_7) ;
        /*0610*/                   LDG.E R0, desc[UR16][R4.64] ;
.L_x_7:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0620*/                   ISETP.GT.AND P0, PT, R0, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0630*/                   UIADD3 UR6, UPT, UPT, UR6, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0640*/                   SEL R0, R8, R9, P0 ;
        /*0650*/                   UISETP.GT.AND UP2, UPT, UR6, 0x3, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0660*/              @!P0 IADD3 R6, PT, PT, R8, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0670*/                   IMAD.MOV.U32 R5, RZ, RZ, R6 ;
        /*0680*/                   BRA.U UP2, `(.L_x_8) ;
.L_x_3:
        /*0690*/                   UISETP.GT.AND UP2, UPT, UR6, 0x1, UPT ;
        /*06a0*/                   BRA.U !UP2, `(.L_x_9) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*06b0*/                   LDC.64 R12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*06c0*/                   IMAD.IADD R2, R0, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*06d0*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*06e0*/                   LEA.HI R2, R2, R2, RZ, 0x1 ;
        /*06f0*/                   SHF.R.S32.HI R7, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0700*/                   ISETP.GT.AND P0, PT, R7.reuse, UR14, PT ;
        /*0710*/                   LEA R2, P1, R7, R12, 0x2 ;
        /*0720*/                   LEA.HI.X.SX32 R3, R7, R13, 0x2, P1 ;
        /*0730*/              @!P0 LDG.E R6, desc[UR16][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0740*/                   IADD3 R4, PT, PT, R7, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0750*/                   ISETP.GT.AND P0, PT, R6, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0760*/                   SEL R6, R5, R4, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0770*/                   SEL R7, R7, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*0780*/                   IMAD.IADD R0, R6, 0x1, R7 ;
        /*0790*/                   LEA.HI R0, R0, R0, RZ, 0x1 ;
        /*07a0*/                   SHF.R.S32.HI R8, RZ, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*07b0*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
        /*07c0*/                   ISETP.GT.AND P0, PT, R8.reuse, UR14, PT ;
        /*07d0*/                   LEA R4, P1, R8, R12, 0x2 ;
        /*07e0*/                   LEA.HI.X.SX32 R5, R8, R13, 0x2, P1 ;
        /*07f0*/               @P0 BRA `(.L_x_10) ;
        /*0800*/                   LDG.E R0, desc[UR16][R4.64] ;
.L_x_10:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0810*/                   ISETP.GT.AND P0, PT, R0, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0820*/                   UIADD3 UR6, UPT, UPT, UR6, -0x1, URZ ;
        /*0830*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0840*/                   SEL R0, R8, R7, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0850*/                   UIADD3 UR6, UPT, UPT, UR6, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*0860*/              @!P0 IADD3 R6, PT, PT, R8, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0870*/                   IMAD.MOV.U32 R5, RZ, RZ, R6 ;
.L_x_9:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0880*/                   LDC.64 R8, c[0x0][0x3b0] ;
        /*0890*/                   UISETP.NE.U32.OR UP0, UPT, UR6, URZ, UP0 ;
        /*08a0*/                   LDCU UR7, c[0x0][0x3cc] ;
        /*08b0*/                   BRA.U !UP0, `(.L_x_11) ;
.L_x_13:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*08c0*/                   IMAD.IADD R2, R5, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*08d0*/                   UMOV UR14, UR7 ;
        /*08e0*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 338
        /*08f0*/                   LEA.HI R2, R2, R2, RZ, 0x1 ;
        /*0900*/                   SHF.R.S32.HI R7, RZ, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 339
        /*0910*/                   ISETP.GT.AND P0, PT, R7.reuse, UR14, PT ;
        /*0920*/                   LEA R2, P1, R7, R8, 0x2 ;
        /*0930*/                   LEA.HI.X.SX32 R3, R7, R9, 0x2, P1 ;
        /*0940*/               @P0 BRA `(.L_x_12) ;
        /*0950*/                   LDG.E R4, desc[UR16][R2.64] ;
.L_x_12:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0960*/                   UIADD3 UR6, UPT, UPT, UR6, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 340
        /*0970*/                   ISETP.GT.AND P0, PT, R4, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 337
        /*0980*/                   UISETP.NE.U32.AND UP0, UPT, UR6, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 342
        /*0990*/                   SEL R0, R7, R0, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 341
        /*09a0*/              @!P0 IADD3 R5, PT, PT, R7, 0x1, RZ ;
        /*09b0*/                   BRA.U UP0, `(.L_x_13) ;
.L_x_11:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*09c0*/                   IADD3 R5, PT, PT, R5, -0x1, RZ ;
        /*09d0*/                   R2UR UR6, R5 ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*09e0*/                   LDCU.64 UR10, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*09f0*/                   UIADD3 UR7, UPT, UPT, UR14, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0a00*/                   LDCU.128 UR20, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 343
        /*0a10*/                   UISETP.LT.AND UP0, UPT, UR7, UR6, UPT ;
        /*0a20*/                   USEL UR12, UR7, UR6, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 357
        /*0a30*/                   UIMAD.WIDE UR6, UR12, 0x4, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0a40*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0a50*/                   IMAD.U32 R6, RZ, RZ, UR6 ;
        /*0a60*/                   IMAD.U32 R7, RZ, RZ, UR7 ;
        /*0a70*/                   LDG.E R6, desc[UR16][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 346
        /*0a80*/                   ULEA UR13, UP0, UR14, UR20, 0x2 ;
        /*0a90*/                   ULEA.HI.X.SX32 UR14, UR14, UR21, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 344
        /*0aa0*/                   UIMAD.WIDE UR6, UR12, 0x4, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0ab0*/                   IMAD.U32 R2, RZ, RZ, UR13 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0ac0*/                   PRMT R0, RZ, 0x7610, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 316
        /*0ad0*/                   S2UR UR19, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0ae0*/                   IMAD.U32 R3, RZ, RZ, UR14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0af0*/                   S2R R33, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0b00*/                   IMAD.U32 R4, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0b10*/                   LDCU.64 UR20, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0b20*/                   IMAD.U32 R5, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0b30*/                   LDG.E R2, desc[UR16][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0b40*/                   LDCU.64 UR14, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0b50*/                   LDG.E R4, desc[UR16][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0b60*/                   UIADD3 UR6, UP2, UPT, UR12, UR22, URZ ;
        /*0b70*/                   ULEA.HI.X.SX32 UR7, UR12, UR23, 0x1, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0b80*/                   LDCU UR12, c[0x0][0x3d8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0b90*/                   IMAD.U32 R7, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 358
        /*0ba0*/                   R2UR UR24, R6 ;
        /*0bb0*/                   UISETP.NE.U32.AND UP0, UPT, UR24, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0bc0*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*0bd0*/                   IMAD.U32 R6, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0be0*/                   R2UR UR10, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 347
        /*0bf0*/                   R2UR UR11, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0c00*/               @P0 LDG.E.U8 R0, desc[UR16][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 345
        /*0c10*/                   UIADD3 UR18, UPT, UPT, -UR10, UR4, URZ ;
        /*0c20*/                   UISETP.LT.AND UP0, UPT, UR4, UR11, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*0c30*/                   UIADD3 UR22, UPT, UPT, UR18, 0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 387
        /*0c40*/                   UPLOP3.LUT UP1, UPT, UP1, UP0, UPT, 0x80, 0x8 ;
        /*0c50*/                   UISETP.GT.AND UP3, UPT, UR22, 0x8, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*0c60*/                   UIADD3 UR10, UPT, UPT, UR4, -0x6, URZ ;
        /*0c70*/                   UISETP.GT.AND UP2, UPT, UR18, 0x8, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0c80*/                   PLOP3.LUT P1, PT, PT, PT, UP3, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 386
        /*0c90*/                   USHF.R.S32.HI UR11, URZ, 0x1f, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*0ca0*/                   UIADD3 UR6, UPT, UPT, UR4, -0x9, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0cb0*/                   PLOP3.LUT P0, PT, PT, PT, UP2, 0x80, 0x8 ;
        /*0cc0*/                   IMAD.U32 R2, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 386
        /*0cd0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0ce0*/                   IMAD.U32 R3, RZ, RZ, UR11 ;
        /*0cf0*/                   IMAD.U32 R12, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0d00*/                   S2R R4, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d10*/                   LDCU.64 UR10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0d20*/                   IMAD.U32 R13, RZ, RZ, UR7 ;
        /*0d30*/               @P1 LDG.E.64 R2, desc[UR16][R10.64+-0x30] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d40*/                   LDCU UR6, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*0d50*/               @P0 LDG.E.64 R12, desc[UR16][R10.64+-0x48] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 374
        /*0d60*/                   UIMAD.WIDE UR6, UR24, UR6, URZ ;
        /*0d70*/                   ULEA UR13, UP3, UR6, UR10, 0x1 ;
        /*0d80*/                   ULEA.HI.X UR11, UR6, UR11, UR7, 0x1, UP3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0d90*/                   UIMAD UR10, UR18, UR12, URZ ;
        /*0da0*/                   ULEA UR6, UP4, UR10, UR13, 0x1 ;
        /*0db0*/                   ULEA.HI.X.SX32 UR10, UR10, UR11, 0x1, UP4 ;
        /*0dc0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 318
        /*0dd0*/                   UISETP.GE.U32.AND UP4, UPT, UR19, 0x10, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0de0*/                   IMAD.U32 R5, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 377
        /*0df0*/                   UIADD3 UR23, UPT, UPT, UR18, 0x6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*0e00*/                   PLOP3.LUT P4, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0e10*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*0e20*/                   PRMT R25, RZ, 0x7610, R25 ;
        /*0e30*/                   PRMT R32, RZ, 0x7610, R32 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0e40*/                   LOP3.LUT P0, RZ, R0, 0xff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0e50*/                   IMAD.SHL.U32 R0, R4, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 361
        /*0e60*/                   VOTEU.ANY UP2, P0 ;
        /*0e70*/                   UISETP.NE.U32.AND UP2, UPT, UR24, URZ, UP2 ;
        /*0e80*/                   UISETP.LT.U32.AND UP3, UPT, UR19, 0x10, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 317
        /*0e90*/                   LOP3.LUT R0, R0, 0x1fc, RZ, 0xc0, !PT ;
        /*0ea0*/                   UISETP.LT.AND UP2, UPT, UR18, 0x9, UP3 ;
        /*0eb0*/                   IMAD R33, R33, 0x200, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0ec0*/                   PLOP3.LUT P3, PT, PT, PT, UP2, 0x80, 0x8 ;
        /*0ed0*/                   UISETP.LT.U32.AND UP2, UPT, UR19, 0x10, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0ee0*/                   IMAD.SHL.U32 R0, R33.reuse, 0x4, RZ ;
        /*0ef0*/                   LEA R6, P0, R33.reuse, UR20, 0x3 ;
        /*0f00*/                   UISETP.GT.AND UP5, UPT, UR18, 0x8, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0f10*/                   IMAD.U32 R4, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 397
        /*0f20*/                   LEA.HI.X R7, R0, UR21, RZ, 0x1, P0 ;
        /*0f30*/                   UIMAD UR6, UR12, UR22, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f40*/                   LEA R18, P2, R2.reuse, UR14, 0xe ;
        /*0f50*/                   PLOP3.LUT P0, PT, PT, PT, UP5, 0x80, 0x8 ;
        /*0f60*/                   UISETP.LT.AND UP5, UPT, UR22, 0x9, UP3 ;
        /*0f70*/                   LEA.HI.X R19, R2, UR15, R3, 0xe, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0f80*/                   ULEA UR7, UP6, UR6, UR13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*0f90*/                   LEA R8, P1, R12.reuse, UR14, 0xe ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0fa0*/                   IMAD.WIDE.U32 R4, R33.reuse, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 384
        /*0fb0*/                   UIADD3 UR20, UPT, UPT, UR4, -0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0fc0*/                   PLOP3.LUT P2, PT, PT, PT, UP5, 0x80, 0x8 ;
        /*0fd0*/                   UISETP.LT.U32.AND UP5, UPT, UR18, 0x7ffffff7, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*0fe0*/              @!P4 LDG.E.U16 R32, desc[UR16][R6.64+0x2] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*0ff0*/                   ULEA.HI.X.SX32 UR10, UR6, UR11, 0x1, UP6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1000*/                   LEA.HI.X R9, R12, UR15, R13, 0xe, P1 ;
        /*1010*/                   UISETP.GT.AND UP6, UPT, UR22, 0x8, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1020*/               @P3 LDG.E.64 R16, desc[UR16][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*1030*/                   PLOP3.LUT P5, PT, PT, PT, UP5, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1040*/                   CS2R R12, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1050*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1060*/                   IMAD.WIDE.U32 R8, R33, 0x2, R8 ;
        /*1070*/                   PLOP3.LUT P3, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*1080*/                   UISETP.GT.AND UP1, UPT, UR23, 0x8, UP1 ;
        /*1090*/                   CS2R R2, SRZ ;
        /*10a0*/               @P0 LDG.E.64 R12, desc[UR16][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*10b0*/                   IMAD.U32 R4, RZ, RZ, UR7 ;
        /*10c0*/                   IMAD.U32 R5, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*10d0*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 386
        /*10e0*/                   USHF.R.S32.HI UR21, URZ, 0x1f, UR20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*10f0*/                   IMAD.WIDE.U32 R18, R33.reuse, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1100*/              @!P1 LDG.E.U16 R25, desc[UR16][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1110*/                   IMAD.WIDE.U32 R20, R33, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1120*/               @P3 LDG.E.64 R2, desc[UR16][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*1130*/               @P5 LDG.E.64 R4, desc[UR16][R10.64] ;
        /*1140*/                   IMAD.U32 R8, RZ, RZ, UR20 ;
        /*1150*/                   IMAD.U32 R9, RZ, RZ, UR21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1160*/               @P2 LDG.E.64 R14, desc[UR16][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*1170*/               @P0 LDG.E.64 R8, desc[UR16][R10.64+-0x18] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1180*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1190*/                   PLOP3.LUT P2, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*11a0*/                   PRMT R22, RZ, 0x7610, R22 ;
        /*11b0*/                   PRMT R21, RZ, 0x7610, R21 ;
        /*11c0*/                   PLOP3.LUT P3, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*11d0*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*11e0*/              @!P1 LDG.E.U16 R22, desc[UR16][R6.64+0x8] ;
        /*11f0*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1200*/                   PRMT R23, RZ, 0x7610, R23 ;
        /*1210*/              @!P2 LDG.E.U16 R21, desc[UR16][R6.64+0x10] ;
        /*1220*/                   PRMT R29, RZ, 0x7610, R29 ;
        /*1230*/                   PLOP3.LUT P2, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1240*/                   PRMT R28, RZ, 0x7610, R28 ;
        /*1250*/              @!P3 LDG.E.U16 R23, desc[UR16][R6.64+0x18] ;
        /*1260*/                   PLOP3.LUT P5, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1270*/                   PLOP3.LUT P6, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1280*/              @!P0 LDG.E.U16 R29, desc[UR16][R6.64+0x1a] ;
        /*1290*/                   PRMT R27, RZ, 0x7610, R27 ;
        /*12a0*/                   PLOP3.LUT P3, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*12b0*/              @!P1 LDG.E.U16 R28, desc[UR16][R6.64+0x4] ;
        /*12c0*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*12d0*/                   PRMT R31, RZ, 0x7610, R31 ;
        /*12e0*/                   PRMT R30, RZ, 0x7610, R30 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*12f0*/                   UIMAD UR6, UR12, 0x3, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1300*/                   PLOP3.LUT P1, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*1310*/              @!P2 LDG.E.U16 R27, desc[UR16][R6.64+0xc] ;
        /*1320*/                   PRMT R26, RZ, 0x7610, R26 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1330*/                   UISETP.GE.AND UP6, UPT, UR18, 0x9, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1340*/                   PRMT R19, RZ, 0x7610, R19 ;
        /*1350*/              @!P5 LDG.E.U16 R31, desc[UR16][R6.64+0xa] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*1360*/                   PLOP3.LUT P2, PT, PT, PT, UP5, 0x80, 0x8 ;
        /*1370*/                   UISETP.LT.AND UP5, UPT, UR23, 0x9, UP3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1380*/                   PRMT R20, RZ, 0x7610, R20 ;
        /*1390*/              @!P6 LDG.E.U16 R30, desc[UR16][R6.64+0x12] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*13a0*/                   ULEA UR10, UP1, UR6, UR13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*13b0*/                   PLOP3.LUT P4, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*13c0*/                   UIMAD UR7, UR12, 0x3, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*13d0*/                   PLOP3.LUT P5, PT, PT, PT, UP4, 0x80, 0x8 ;
        /*13e0*/                   UISETP.GT.U32.AND UP3, UPT, UR18, 0x7ffffff6, UP3 ;
        /*13f0*/                   PLOP3.LUT P6, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1400*/                   ULEA.HI.X.SX32 UR19, UR6, UR11, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1410*/              @!P3 LDG.E.U16 R26, desc[UR16][R6.64+0x14] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1420*/                   UISETP.GE.AND UP1, UPT, UR22, 0x9, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1430*/                   PLOP3.LUT P3, PT, PT, PT, UP6, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1440*/              @!P0 LDG.E.U16 R19, desc[UR16][R6.64+0x16] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1450*/                   PLOP3.LUT P0, PT, PT, PT, UP5, 0x80, 0x8 ;
        /*1460*/                   ULEA UR6, UP5, UR7, UR13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1470*/                   PRMT R24, RZ, 0x7610, R24 ;
        /*1480*/              @!P1 LDG.E.U16 R20, desc[UR16][R6.64+0x1e] ;
        /*1490*/                   PRMT R0, RZ, 0x7610, R0 ;
        /*14a0*/                   PRMT R18, RZ, 0x7610, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*14b0*/                   PLOP3.LUT P1, PT, PT, PT, UP3, 0x80, 0x8 ;
        /*14c0*/                   ULEA.HI.X.SX32 UR7, UR7, UR11, 0x1, UP5 ;
        /*14d0*/                   IMAD.U32 R36, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*14e0*/              @!P4 LDG.E.U16 R24, desc[UR16][R6.64+0x1c] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*14f0*/                   IMAD.U32 R37, RZ, RZ, UR19 ;
        /*1500*/                   IMAD.MOV.U32 R34, RZ, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1510*/              @!P5 LDG.E.U16 R0, desc[UR16][R6.64+0x6] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1520*/                   IMAD.WIDE.U32 R36, R33.reuse, 0x2, R36 ;
        /*1530*/                   UISETP.GT.AND UP3, UPT, UR23, 0x8, UP2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 396
        /*1540*/              @!P6 LDG.E.U16 R18, desc[UR16][R6.64+0xe] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1550*/                   IMAD.WIDE.U32 R34, R33, R34, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1560*/                   LDCU.64 UR10, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1570*/                   CS2R R6, SRZ ;
        /*1580*/               @P1 LDG.E.64 R6, desc[UR16][R34.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1590*/                   PLOP3.LUT P1, PT, PT, PT, UP3, 0x80, 0x8 ;
        /*15a0*/                   UISETP.LT.U32.AND UP2, UPT, UR18, 0x7ffffff7, UP2 ;
        /*15b0*/                   IMAD.MOV.U32 R34, RZ, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*15c0*/                   SEL R10, R16, R12, P3 ;
        /*15d0*/                   PLOP3.LUT P3, PT, PT, PT, UP1, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*15e0*/                   FHFMA.BF16 R10, R10, R25, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 385
        /*15f0*/               @P2 R2UR UR4, R4 ;
        /*1600*/               @P2 R2UR UR5, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1610*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1620*/                   SEL R25, R14, R2, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1630*/                   FHFMA.BF16 R25, R25, R32, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 380
        /*1640*/               @P0 LDG.E.64 R4, desc[UR16][R36.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*1650*/                   LEA R10, P0, R8, UR14, 0xe ;
        /*1660*/                   LEA.HI.X R11, R8, UR15, R9, 0xe, P0 ;
        /*1670*/                   CS2R R8, SRZ ;
        /*1680*/                   IMAD.WIDE.U32 R36, R33, 0x2, R10 ;
        /*1690*/               @P1 LDG.E.64 R8, desc[UR16][R36.64] ;
        /*16a0*/                   ULEA UR6, UP5, UR4, UR14, 0xe ;
        /*16b0*/                   PLOP3.LUT P0, PT, PT, PT, UP2, 0x80, 0x8 ;
        /*16c0*/                   ULEA.HI.X UR7, UR4, UR15, UR5, 0xe, UP5 ;
        /*16d0*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*16e0*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 391
        /*16f0*/                   IMAD.WIDE.U32 R34, R33, R34, UR6 ;
        /*1700*/               @P0 LDG.E.64 R10, desc[UR16][R34.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1710*/                   PLOP3.LUT P0, PT, PT, PT, UP6, 0x80, 0x8 ;
        /*1720*/                   PRMT R37, R17, 0x7632, R37 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1730*/                   USHF.L.U32 UR7, UR8, 0xe, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1740*/                   PLOP3.LUT P2, PT, PT, PT, UP6, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1750*/                   USHF.L.U64.HI UR8, UR8, 0xe, UR9 ;
        /*1760*/                   UIADD3 UR6, UP2, UPT, UR7, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1770*/               @P0 PRMT R37, R13, 0x7632, R37 ;
        /*1780*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1790*/                   UIADD3 UR4, UP3, UPT, UR7, UR10, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*17a0*/                   UIADD3.X UR7, UPT, UPT, UR8, UR5, URZ, UP2, !UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*17b0*/                   PRMT R21, R21, 0x7610, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*17c0*/                   UIADD3.X UR5, UPT, UPT, UR8, UR11, URZ, UP3, !UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*17d0*/                   PLOP3.LUT P1, PT, PT, PT, UP6, 0x40, 0x4 ;
        /*17e0*/                   PRMT R36, R15, 0x7632, R36 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*17f0*/                   IMAD.U32 R34, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1800*/                   SEL R32, R17, R13, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1810*/                   IMAD.U32 R13, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1820*/               @P2 PRMT R21, R21, 0x7610, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1830*/                   IMAD.U32 R12, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1840*/               @P0 PRMT R36, R3, 0x7632, R36 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1850*/                   IMAD.U32 R35, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1860*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1870*/                   PLOP3.LUT P1, PT, PT, PT, UP1, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1880*/                   IMAD.WIDE.U32 R12, R33, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1890*/                   PRMT R2, R14, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*18a0*/                   IMAD.WIDE.U32 R34, R33, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*18b0*/                   SEL R33, R15, R3, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*18c0*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*18d0*/                   PLOP3.LUT P1, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*18e0*/                   UISETP.GE.AND UP1, UPT, UR23, 0x9, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*18f0*/                   PLOP3.LUT P2, PT, PT, PT, UP4, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 410
        /*1900*/              @!P0 LDG.E.64 R14, desc[UR16][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1910*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1920*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1930*/               @P1 PRMT R2, R2, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 419
        /*1940*/              @!P2 LDG.E.64 R16, desc[UR16][R34.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1950*/                   PLOP3.LUT P2, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1960*/                   PLOP3.LUT P1, PT, PT, PT, UP1, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1970*/                   FHFMA.BF16 R23, R37, R23, RZ ;
        /*1980*/                   FHFMA.BF16 R32, R32, R21, RZ ;
        /*1990*/                   FHFMA.BF16 R21, R21.H1, R22, RZ ;
        /*19a0*/                   FHFMA.BF16 R23, R36, R29, R23 ;
        /*19b0*/                   FHFMA.BF16 R30, R33, R30, R32 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*19c0*/                   PRMT R2, R2, 0x7610, R5 ;
        /*19d0*/                   PRMT R3, R4, 0x7632, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*19e0*/               @P0 PRMT R2, R2, 0x7610, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*19f0*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 378
        /*1a00*/                   UISETP.GT.U32.AND UP1, UPT, UR18, 0x7ffffff6, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1a10*/                   SEL R4, R4, R8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1a20*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x80, 0x8 ;
        /*1a30*/                   PLOP3.LUT P3, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1a40*/                   FHFMA.BF16 R25, R4, R28, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1a50*/               @P2 PRMT R3, R8, 0x7632, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1a60*/                   FHFMA.BF16 R8, R2.reuse, R31, R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1a70*/                   SEL R5, R5, R9, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1a80*/                   FHFMA.BF16 R23, R2.H1, R24, R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1a90*/                   PLOP3.LUT P2, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*1aa0*/                   PRMT R4, R4, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1ab0*/                   PLOP3.LUT P1, PT, PT, PT, UP1, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 379
        /*1ac0*/                   PRMT R2, R2, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1ad0*/                   FHFMA.BF16 R3, R3, R27, R8 ;
        /*1ae0*/                   FHFMA.BF16 R26, R5, R26, R30 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1af0*/              @!P0 PRMT R4, R4, 0x7610, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 395
        /*1b00*/                   SEL R7, R7, R11, P2 ;
        /*1b10*/                   SEL R6, R6, R10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 390
        /*1b20*/              @!P3 PRMT R2, R2, 0x7610, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 401
        /*1b30*/                   FHFMA.BF16 R0, R6, R0, R25 ;
        /*1b40*/                   FHFMA.BF16 R18, R2.H1, R18, R3 ;
        /*1b50*/                   FHFMA.BF16 R20, R4.H1, R20, R23 ;
        /*1b60*/                   FHFMA.BF16 R19, R7, R19, R26 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 425
        /*1b70*/                   PREEXIT ;
	// Four dilated BF16 taps read saved state or current inputs, depending on token position. The FP32 accumulation is rounded before SiLU and optional residual adds.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1b80*/                   F2F.BF16.F32 R3, R18 ;
        /*1b90*/                   F2F.BF16.F32 R0, R0 ;
        /*1ba0*/                   IMAD.U32 R3, R3, 0x10000, RZ ;
        /*1bb0*/                   F2F.BF16.F32 R2, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1bc0*/                   FMUL R7, R3, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1bd0*/                   IMAD.U32 R4, R0, 0x10000, RZ ;
        /*1be0*/                   F2F.BF16.F32 R20, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1bf0*/                   FSETP.GEU.AND P1, PT, R7, -126, PT ;
        /*1c00*/                   FMUL R5, R4, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1c10*/                   IMAD.U32 R2, R2, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1c20*/                   FSETP.GEU.AND P0, PT, R5, -126, PT ;
        /*1c30*/                   FMUL R9, R2, -1.4426950216293334961 ;
        /*1c40*/              @!P1 FMUL R7, R7, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 404
        /*1c50*/                   IMAD.U32 R0, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1c60*/                   FSETP.GEU.AND P2, PT, R9, -126, PT ;
        /*1c70*/                   MUFU.EX2 R8, R7 ;
        /*1c80*/                   FMUL R11, R0, -1.4426950216293334961 ;
        /*1c90*/              @!P0 FMUL R5, R5, 0.5 ;
        /*1ca0*/                   FSETP.GEU.AND P3, PT, R11, -126, PT ;
        /*1cb0*/                   MUFU.EX2 R6, R5 ;
        /*1cc0*/              @!P2 FMUL R9, R9, 0.5 ;
        /*1cd0*/              @!P1 FMUL R8, R8, R8 ;
        /*1ce0*/                   MUFU.EX2 R10, R9 ;
        /*1cf0*/                   FADD R8, R8, 1 ;
        /*1d00*/              @!P3 FMUL R11, R11, 0.5 ;
        /*1d10*/              @!P0 FMUL R6, R6, R6 ;
        /*1d20*/                   MUFU.EX2 R18, R11 ;
        /*1d30*/                   FSETP.GT.AND P1, PT, R8, 8.50705917302346158658e+37, PT ;
        /*1d40*/                   FADD R6, R6, 1 ;
        /*1d50*/              @!P2 FMUL R10, R10, R10 ;
        /*1d60*/                   FSETP.GT.AND P0, PT, R6, 8.50705917302346158658e+37, PT ;
        /*1d70*/                   IMAD.MOV.U32 R11, RZ, RZ, 0x3e800000 ;
        /*1d80*/                   FADD R10, R10, 1 ;
        /*1d90*/              @!P3 FMUL R18, R18, R18 ;
        /*1da0*/                   FSETP.GT.AND P2, PT, R10, 8.50705917302346158658e+37, PT ;
        /*1db0*/               @P1 FMUL R8, R8, 0.25 ;
        /*1dc0*/                   FSEL R5, R11.reuse, 1, P0 ;
        /*1dd0*/                   FADD R18, R18, 1 ;
        /*1de0*/                   FSEL R7, R11.reuse, 1, P1 ;
        /*1df0*/               @P0 FMUL R6, R6, 0.25 ;
        /*1e00*/                   FSEL R9, R11, 1, P2 ;
        /*1e10*/                   MUFU.RCP R8, R8 ;
        /*1e20*/                   FSETP.GT.AND P3, PT, R18, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1e30*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1e40*/                   FSEL R11, R11, 1, P3 ;
        /*1e50*/               @P2 FMUL R10, R10, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1e60*/                   PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1e70*/                   MUFU.RCP R6, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1e80*/                   PLOP3.LUT P2, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1e90*/               @P3 FMUL R18, R18, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1ea0*/                   PLOP3.LUT P3, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1eb0*/                   MUFU.RCP R10, R10 ;
        /*1ec0*/                   FMUL R8, R8, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1ed0*/                   FMUL R8, R3, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1ee0*/                   MUFU.RCP R18, R18 ;
        /*1ef0*/                   FMUL R5, R6, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1f00*/                   FMUL R5, R4, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1f10*/                   FMUL R9, R10, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1f20*/                   F2FP.BF16.F32.PACK_AB R5, R8, R5 ;
        /*1f30*/                   FMUL R9, R2, R9 ;
        /*1f40*/                   PRMT R2, R5, 0x7632, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1f50*/                   FMUL R11, R18, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1f60*/                   SEL R2, R2, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 426
        /*1f70*/                   PLOP3.LUT P0, PT, PT, PT, UP4, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 405
        /*1f80*/                   FMUL R0, R0, R11 ;
        /*1f90*/                   F2FP.BF16.F32.PACK_AB R4, R0, R9 ;
        /*1fa0*/                   PRMT R0, R5, 0x7610, R0 ;
        /*1fb0*/                   PRMT R5, R4, 0x7632, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1fc0*/                   SEL R3, R0, RZ, P1 ;
        /*1fd0*/                   SEL R5, R5, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 417
        /*1fe0*/                   PRMT R3, R3, 0x5410, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 406
        /*1ff0*/                   SEL R4, R4, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 417
        /*2000*/                   HFMA2.BF16_V2 R8, R3, 1, 1, R14 ;
        /*2010*/                   PRMT R4, R4, 0x5410, R5 ;
        /*2020*/                   HADD2.BF16_V2 R15, R4, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 426
        /*2030*/                   HFMA2.BF16_V2 R8, R8, 1, 1, R16 ;
        /*2040*/                   HADD2.BF16_V2 R9, R15, R17 ;
        /*2050*/              @!P0 EXIT ;
        /*2060*/                   STG.E.64 desc[UR16][R12.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 285
        /*2070*/                   EXIT ;
.L_x_14:
        /*2080*/                   BRA `(.L_x_14);
        /*2090*/                   NOP;
        /*20a0*/                   NOP;
        /*20b0*/                   NOP;
        /*20c0*/                   NOP;
        /*20d0*/                   NOP;
        /*20e0*/                   NOP;
        /*20f0*/                   NOP;
        /*2100*/                   NOP;
        /*2110*/                   NOP;
        /*2120*/                   NOP;
        /*2130*/                   NOP;
        /*2140*/                   NOP;
        /*2150*/                   NOP;
        /*2160*/                   NOP;
        /*2170*/                   NOP;
.L_x_15:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
