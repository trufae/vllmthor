// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_conv_writeback_kernel/dc876765.ptx
// PTX SHA-256 e65d7a29d488f7098ca148f4d99924c5f842f05889c58d3f4563ed2c7544a4dd
// Resources are 28 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Triton reserves 0 dynamic shared bytes/CTA at launch.
// One CTA maps a request to its channel state tile and skips missing slots.
//
// Source phases
//   L480  One CTA maps a request to its channel state tile and skips missing slots.
//   L511  Choose old-window entries or new input entries. Spec rolls back to the last accepted token and masks off unused tail positions.
//   L533  The separate launch puts writeback after the output kernel's reads.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._ple_conv_writeback_kernel --------------------------
	.section	.text._ple_conv_writeback_kernel,"ax",@progbits
	.align	128
        .global         _ple_conv_writeback_kernel
        .type           _ple_conv_writeback_kernel,@function
        .size           _ple_conv_writeback_kernel,(.L_x_5 - _ple_conv_writeback_kernel)
        .other          _ple_conv_writeback_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_ple_conv_writeback_kernel:
.text._ple_conv_writeback_kernel:
	// One CTA maps a request to its channel state tile and skips missing slots.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 480
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2UR UR4, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 485
        /*0020*/                   LDCU.64 UR6, c[0x0][0x390] ;
        /*0030*/                   LDCU.64 UR8, c[0x0][0x358] ;
        /*0040*/                   ULEA UR5, UP0, UR4, UR6, 0x2 ;
        /*0050*/                   ULEA.HI.X UR6, UR4, UR7, URZ, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 486
        /*0060*/                   IMAD.U32 R2, RZ, RZ, UR5 ;
        /*0070*/                   IMAD.U32 R3, RZ, RZ, UR6 ;
        /*0080*/                   LDG.E R3, desc[UR8][R2.64] ;
        /*0090*/                   ISETP.NE.U32.AND P0, PT, R3, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 487
        /*00a0*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 494
        /*00b0*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
        /*00c0*/                   USHF.L.U32 UR5, UR4, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 482
        /*00d0*/                   S2R R10, SR_TID.X ;
        /*00e0*/                   USHF.R.U32.HI UR4, URZ, 0x1e, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*00f0*/                   LDC.64 R12, c[0x0][0x388] ;
        /*0100*/                   LDCU UR10, c[0x0][0x3b4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 481
        /*0110*/                   S2R R0, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0120*/                   LDC R2, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 494
        /*0130*/                   UIADD3 UR6, UP0, UPT, UR5, UR6, URZ ;
        /*0140*/                   UIADD3.X UR7, UPT, UPT, UR4, UR7, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 495
        /*0150*/                   IMAD.U32 R4, RZ, RZ, UR6 ;
        /*0160*/                   IMAD.U32 R5, RZ, RZ, UR7 ;
        /*0170*/                   LDG.E R4, desc[UR8][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 490
        /*0180*/                   LDCU.64 UR6, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*0190*/                   IMAD.WIDE R8, R3, UR10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 482
        /*01a0*/                   IMAD.SHL.U32 R10, R10, 0x2, RZ ;
        /*01b0*/                   LOP3.LUT R3, R10, 0x1fe, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*01c0*/                   LEA R10, P0, R8, R12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 490
        /*01d0*/                   UIADD3 UR5, UP0, UPT, UR5, UR6, URZ ;
        /*01e0*/                   UIADD3.X UR4, UPT, UPT, UR4, UR7, URZ, UP0, !UPT ;
        /*01f0*/                   IMAD.U32 R6, RZ, RZ, UR5 ;
        /*0200*/                   IMAD.U32 R7, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*0210*/                   LEA.HI.X R11, R8, R13, R9, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 482
        /*0220*/                   LEA R3, R0.reuse, R3, 0x9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 483
        /*0230*/                   ISETP.GE.U32.AND P1, PT, R0, 0x10, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0240*/                   IMAD.WIDE.U32 R8, R3, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0250*/                   IMAD.MOV.U32 R19, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 496
        /*0260*/                   IADD3 R5, PT, PT, R4, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 491
        /*0270*/                   LDG.E R4, desc[UR8][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 490
        /*0280*/                   IMNMX R12, RZ, R5, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 492
        /*0290*/                   LDG.E R5, desc[UR8][R6.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 490
        /*02a0*/                   IMNMX R13, R12, 0x3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*02b0*/                   IMAD R13, R13, R2, R2 ;
        /*02c0*/                   LEA R14, P0, R13, R8, 0x1 ;
        /*02d0*/                   LEA.HI.X.SX32 R15, R13, R9, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*02e0*/              @!P1 LDG.E R19, desc[UR8][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*02f0*/                   IMAD.IADD R7, R13, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0300*/                   IMAD.MOV.U32 R21, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0310*/                   IMAD.WIDE R10, R7, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 492
        /*0320*/                   IMAD.IADD R6, R5, 0x1, -R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 515
        /*0330*/                   IADD3 R5, PT, PT, R6, 0x8, RZ ;
        /*0340*/                   ISETP.GT.AND P0, PT, R5, RZ, !P1 ;
	// The separate launch puts writeback after the output kernel's reads.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0350*/               @P0 STG.E desc[UR8][R8.64], R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0360*/              @!P1 LDG.E R21, desc[UR8][R10.64] ;
        /*0370*/                   ISETP.GT.AND P0, PT, R5, 0x1, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0380*/                   IMAD.WIDE R12, R2, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0390*/                   IMAD.MOV.U32 R23, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*03a0*/                   IMAD.WIDE R14, R7, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*03b0*/               @P0 STG.E desc[UR8][R12.64], R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*03c0*/              @!P1 LDG.E R23, desc[UR8][R14.64] ;
        /*03d0*/                   ISETP.GT.AND P0, PT, R5, 0x2, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*03e0*/                   IMAD.WIDE R16, R2, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*03f0*/                   HFMA2 R25, -RZ, RZ, 0, 0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0400*/                   IMAD.WIDE R8, R7, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0410*/               @P0 STG.E desc[UR8][R16.64], R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0420*/              @!P1 LDG.E R25, desc[UR8][R8.64] ;
        /*0430*/                   ISETP.GT.AND P0, PT, R5, 0x3, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0440*/                   IMAD.WIDE R10, R2, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0450*/                   IMAD.MOV.U32 R19, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0460*/                   IMAD.WIDE R12, R7, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0470*/               @P0 STG.E desc[UR8][R10.64], R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0480*/              @!P1 LDG.E R19, desc[UR8][R12.64] ;
        /*0490*/                   ISETP.GT.AND P0, PT, R5, 0x4, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*04a0*/                   IMAD.WIDE R14, R2, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*04b0*/                   IMAD.MOV.U32 R21, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*04c0*/                   IMAD.WIDE R16, R7, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*04d0*/               @P0 STG.E desc[UR8][R14.64], R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*04e0*/              @!P1 LDG.E R21, desc[UR8][R16.64] ;
        /*04f0*/                   ISETP.GT.AND P0, PT, R5, 0x5, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0500*/                   IMAD.WIDE R8, R2, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0510*/                   IMAD.MOV.U32 R23, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0520*/                   IMAD.WIDE R10, R7, 0x2, R8.reuse ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0530*/                   LDC.64 R18, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0540*/               @P0 STG.E desc[UR8][R8.64], R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0550*/              @!P1 LDG.E R23, desc[UR8][R10.64] ;
        /*0560*/                   ISETP.GT.AND P0, PT, R5, 0x6, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0570*/                   IMAD.WIDE R12, R2, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*0580*/                   IMAD.MOV.U32 R25, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0590*/                   IMAD.WIDE R14, R7, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*05a0*/                   SHF.R.S32.HI R17, RZ, 0x1f, R4.reuse ;
        /*05b0*/                   LDC.U8 R7, c[0x0][0x3b0] ;
        /*05c0*/                   IMAD.MOV.U32 R16, RZ, RZ, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*05d0*/                   LDC.64 R8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*05e0*/               @P0 STG.E desc[UR8][R12.64], R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 516
        /*05f0*/              @!P1 LDG.E R25, desc[UR8][R14.64] ;
        /*0600*/                   LOP3.LUT P0, RZ, R7, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0610*/                   IMAD.WIDE R10, R2, 0x2, R12 ;
        /*0620*/                   ISETP.LT.U32.AND P1, PT, R6, 0x7ffffff8, !P1 ;
        /*0630*/                   ISETP.GT.AND P2, PT, R5, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0640*/                   LEA R6, P3, R4, R18, 0x3 ;
        /*0650*/                   LEA.HI.X.SX32 R7, R4, R19, 0x3, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0660*/               @P1 STG.E desc[UR8][R10.64], R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0670*/               @P2 LDG.E.64 R16, desc[UR8][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 515
        /*0680*/                   ISETP.GT.AND P1, PT, R5.reuse, 0x8, PT ;
        /*0690*/                   IADD3 R14, PT, PT, R4, 0x1, RZ ;
        /*06a0*/                   ISETP.LT.U32.AND P1, PT, R0, 0x10, P1 ;
        /*06b0*/                   ISETP.GT.AND P3, PT, R5, 0x9, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*06c0*/                   IMAD.WIDE R10, R2, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*06d0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*06e0*/                   LEA R12, P2, R16, R8, 0xe ;
        /*06f0*/                   LEA.HI.X R13, R16, R9, R17, 0xe, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0700*/                   MOV R17, RZ ;
        /*0710*/              @!P1 BRA `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0720*/                   IMAD.WIDE.U32 R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0730*/                   LDG.E R17, desc[UR8][R12.64] ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0740*/                   IMAD.MOV.U32 R12, RZ, RZ, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0750*/               @P1 STG.E desc[UR8][R10.64], R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0760*/                   IMAD.MOV.U32 R13, RZ, RZ, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0770*/               @P3 LDG.E.64 R12, desc[UR8][R6.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 515
        /*0780*/                   ISETP.GT.AND P1, PT, R5.reuse, 0x9, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0790*/                   IMAD.MOV.U32 R19, RZ, RZ, RZ ;
        /*07a0*/                   IADD3 R16, PT, PT, R4, 0x2, RZ ;
        /*07b0*/                   ISETP.LT.U32.AND P1, PT, R0, 0x10, P1 ;
        /*07c0*/                   ISETP.GT.AND P3, PT, R5, 0xa, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*07d0*/                   SHF.R.S32.HI R21, RZ, 0x1f, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*07e0*/                   LEA R14, P2, R12, R8, 0xe ;
        /*07f0*/                   LEA.HI.X R15, R12, R9, R13, 0xe, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0800*/                   IMAD.WIDE R12, R2, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0810*/              @!P1 BRA `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0820*/                   IMAD.WIDE.U32 R14, R3, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0830*/                   LDG.E R19, desc[UR8][R14.64] ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0840*/                   IMAD.MOV.U32 R10, RZ, RZ, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0850*/               @P1 STG.E desc[UR8][R12.64], R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0860*/                   IMAD.MOV.U32 R11, RZ, RZ, R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0870*/               @P3 LDG.E.64 R10, desc[UR8][R6.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 515
        /*0880*/                   ISETP.GT.AND P1, PT, R5.reuse, 0xa, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0890*/                   HFMA2 R17, -RZ, RZ, 0, 0 ;
        /*08a0*/                   IADD3 R4, PT, PT, R4, 0x3, RZ ;
        /*08b0*/                   ISETP.LT.U32.AND P1, PT, R0, 0x10, P1 ;
        /*08c0*/                   ISETP.GT.AND P0, PT, R5, 0xb, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*08d0*/                   SHF.R.S32.HI R21, RZ, 0x1f, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*08e0*/                   LEA R14, P2, R10, R8, 0xe ;
        /*08f0*/                   LEA.HI.X R15, R10, R9, R11, 0xe, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0900*/                   IMAD.WIDE R10, R2, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0910*/              @!P1 BRA `(.L_x_2) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0920*/                   IMAD.WIDE.U32 R14, R3, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*0930*/                   LDG.E R17, desc[UR8][R14.64] ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0940*/                   IMAD.MOV.U32 R12, RZ, RZ, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0950*/               @P1 STG.E desc[UR8][R10.64], R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0960*/                   IMAD.MOV.U32 R13, RZ, RZ, R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0970*/               @P0 LDG.E.64 R12, desc[UR8][R6.64+0x18] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 515
        /*0980*/                   ISETP.GT.AND P0, PT, R5, 0xb, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0990*/                   IMAD.WIDE R4, R2, 0x2, R10 ;
        /*09a0*/                   ISETP.LT.U32.AND P0, PT, R0, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*09b0*/                   LEA R8, P1, R12, R8, 0xe ;
        /*09c0*/                   LEA.HI.X R9, R12, R9, R13, 0xe, P1 ;
        /*09d0*/                   IMAD.WIDE.U32 R8, R3, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 527
        /*09e0*/                   IMAD.MOV.U32 R3, RZ, RZ, RZ ;
        /*09f0*/              @!P0 BRA `(.L_x_3) ;
        /*0a00*/                   LDG.E R3, desc[UR8][R8.64] ;
.L_x_3:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0a10*/              @!P0 EXIT ;
        /*0a20*/                   STG.E desc[UR8][R4.64], R3 ;
        /*0a30*/                   EXIT ;
.L_x_4:
        /*0a40*/                   BRA `(.L_x_4);
        /*0a50*/                   NOP;
        /*0a60*/                   NOP;
        /*0a70*/                   NOP;
        /*0a80*/                   NOP;
        /*0a90*/                   NOP;
        /*0aa0*/                   NOP;
        /*0ab0*/                   NOP;
        /*0ac0*/                   NOP;
        /*0ad0*/                   NOP;
        /*0ae0*/                   NOP;
        /*0af0*/                   NOP;
.L_x_5:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
