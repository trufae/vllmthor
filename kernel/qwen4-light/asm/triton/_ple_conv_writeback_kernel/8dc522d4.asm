// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_conv_writeback_kernel/8dc522d4.ptx
// PTX SHA-256 c2d56f53c7fe47b61d122227721db423b615990b0a73b0586c162a599a3b66dc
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
        .size           _ple_conv_writeback_kernel,(.L_x_1 - _ple_conv_writeback_kernel)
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
        /*0080*/                   LDG.E R0, desc[UR8][R2.64] ;
        /*0090*/                   ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 487
        /*00a0*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 490
        /*00b0*/                   LDCU.64 UR6, c[0x0][0x398] ;
        /*00c0*/                   ULEA UR5, UP0, UR4, UR6, 0x2 ;
        /*00d0*/                   ULEA.HI.X UR6, UR4, UR7, URZ, 0x2, UP0 ;
        /*00e0*/                   IMAD.U32 R2, RZ, RZ, UR5 ;
        /*00f0*/                   IMAD.U32 R3, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 491
        /*0100*/                   LDG.E R7, desc[UR8][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 492
        /*0110*/                   LDG.E R10, desc[UR8][R2.64+0x4] ;
        /*0120*/                   IMAD.IADD R7, R10, 0x1, -R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 503
        /*0130*/                   ISETP.GE.AND P0, PT, R7, 0x1, PT ;
        /*0140*/              @!P0 EXIT ;
        /*0150*/                   LDC.U8 R2, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 506
        /*0160*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0170*/                   IADD3 R16, PT, PT, R10, -0x9, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0180*/                   SHF.R.S32.HI R17, RZ, 0x1f, R16 ;
        /*0190*/                   LDC.64 R4, c[0x0][0x3a8] ;
        /*01a0*/                   S2R R11, SR_TID.X ;
        /*01b0*/                   S2R R9, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*01c0*/                   LDC.64 R12, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 506
        /*01d0*/                   UIADD3 UR4, UP0, UPT, UR4, UR6, URZ ;
        /*01e0*/                   UIADD3.X UR5, UPT, UPT, URZ, UR7, URZ, UP0, !UPT ;
        /*01f0*/                   LOP3.LUT P0, RZ, R2, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 507
        /*0200*/                   IMAD.U32 R14, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0210*/                   LDC R8, c[0x0][0x3b8] ;
        /*0220*/                   ISETP.GT.U32.AND P1, PT, R7, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 507
        /*0230*/                   IMAD.U32 R15, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0240*/                   LEA R4, P2, R16, R4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 507
        /*0250*/                   LDG.E.U8 R6, desc[UR8][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*0260*/                   LDCU UR5, c[0x0][0x3b4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0270*/                   LEA.HI.X.SX32 R5, R16, R5, 0x3, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0280*/                   LDC.64 R2, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0290*/               @P1 LDG.E.64 R16, desc[UR8][R4.64] ;
        /*02a0*/                   SHF.R.S32.HI R18, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*02b0*/                   USHF.R.S32.HI UR4, URZ, 0x1f, UR5 ;
        /*02c0*/                   IMAD R21, R18, UR5, RZ ;
        /*02d0*/                   IMAD.WIDE.U32 R18, R0, UR5, RZ ;
        /*02e0*/                   IMAD R21, R0, UR4, R21 ;
        /*02f0*/                   IMAD.SHL.U32 R0, R11, 0x4, RZ ;
        /*0300*/                   LEA R12, P1, R18, R12, 0x1 ;
        /*0310*/                   IMAD.IADD R11, R19, 0x1, R21 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0320*/                   ISETP.GE.U32.AND P4, PT, R7.reuse, 0x9, PT ;
        /*0330*/                   LOP3.LUT R0, R0, 0x1fc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*0340*/                   LEA.HI.X R13, R18, R13, R11, 0x1, P1 ;
        /*0350*/                   ISETP.GT.U32.AND P2, PT, R7, 0x8, PT ;
        /*0360*/                   IMAD R0, R9.reuse, 0x200, R0 ;
        /*0370*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0380*/                   IMAD R11, R7, R8, RZ ;
        /*0390*/                   ISETP.LT.U32.AND P2, PT, R9, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*03a0*/                   IMAD.WIDE.U32 R12, R0, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*03b0*/                   CS2R R18, SRZ ;
        /*03c0*/                   LEA R14, P5, R11, R12, 0x1 ;
        /*03d0*/                   LEA.HI.X.SX32 R15, R11, R13, 0x1, P5 ;
        /*03e0*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*03f0*/                   LEA R20, P3, R16, R2, 0xe ;
        /*0400*/                   LEA.HI.X R21, R16, R3, R17, 0xe, P3 ;
        /*0410*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0420*/               @P1 LDG.E.64 R18, desc[UR8][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0430*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
        /*0440*/               @P2 LDG.E.64 R16, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0450*/                   IADD3 R22, PT, PT, R7, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 483
        /*0460*/                   ISETP.GE.U32.AND P3, PT, R9, 0x10, PT ;
        /*0470*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0480*/                   IADD3 R25, PT, PT, R10, -0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0490*/                   SEL R23, R18.reuse, R16, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*04a0*/               @P4 PRMT R18, R18, 0x7610, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*04b0*/                   SEL R16, R19.reuse, R17, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*04c0*/               @P4 PRMT R19, R19, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*04d0*/                   SHF.R.S32.HI R17, RZ, 0x1f, R25 ;
	// The separate launch puts writeback after the output kernel's reads.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*04e0*/                   PRMT R19, R16, 0x7610, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*04f0*/                   IMAD.MOV.U32 R16, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0500*/                   PRMT R18, R23, 0x7610, R18 ;
        /*0510*/              @!P3 STG.E.64 desc[UR8][R12.64], R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0520*/               @P1 LDG.E.64 R16, desc[UR8][R4.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0530*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0540*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0550*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0560*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0570*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0580*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0590*/                   IMAD.WIDE R14, R8, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*05a0*/                   LEA R20, P5, R16, R2, 0xe ;
        /*05b0*/                   LEA.HI.X R21, R16, R3, R17, 0xe, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*05c0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*05d0*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*05e0*/               @P2 LDG.E.64 R16, desc[UR8][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*05f0*/               @P1 LDG.E.64 R18, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0600*/                   IADD3 R22, PT, PT, R7, 0x2, RZ ;
        /*0610*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0620*/                   IADD3 R14, PT, PT, R10, -0x7, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0630*/                   IMAD.WIDE R12, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0640*/                   SHF.R.S32.HI R15, RZ, 0x1f, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0650*/                   SEL R23, R16.reuse, R18, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0660*/               @P4 PRMT R16, R16, 0x7610, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0670*/                   SEL R18, R17.reuse, R19, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0680*/               @P4 PRMT R17, R17, 0x7610, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0690*/                   PRMT R16, R23, 0x7610, R16 ;
        /*06a0*/                   PRMT R17, R18, 0x7610, R17 ;
        /*06b0*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*06c0*/               @P1 LDG.E.64 R14, desc[UR8][R4.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*06d0*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*06e0*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*06f0*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0700*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0710*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0720*/                   IMAD.IADD R11, R11, 0x1, R8 ;
        /*0730*/                   CS2R R16, SRZ ;
        /*0740*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0750*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0760*/                   LEA R20, P5, R14, R2, 0xe ;
        /*0770*/                   LEA.HI.X R21, R14, R3, R15, 0xe, P5 ;
        /*0780*/                   CS2R R14, SRZ ;
        /*0790*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
        /*07a0*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*07b0*/                   IADD3 R22, PT, PT, R7, 0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*07c0*/                   IADD3 R25, PT, PT, R10, -0x6, RZ ;
        /*07d0*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*07e0*/                   IMAD.WIDE R12, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*07f0*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0800*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0810*/                   SEL R14, R17, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0820*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0830*/                   SHF.R.S32.HI R15, RZ, 0x1f, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0840*/                   PRMT R17, R14, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0850*/                   IMAD.MOV.U32 R14, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0860*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0870*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0880*/               @P1 LDG.E.64 R14, desc[UR8][R4.64+0x18] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0890*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*08a0*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*08b0*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*08c0*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*08d0*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*08e0*/                   CS2R R16, SRZ ;
        /*08f0*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0900*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0910*/                   LEA R20, P5, R14, R2, 0xe ;
        /*0920*/                   LEA.HI.X R21, R14, R3, R15, 0xe, P5 ;
        /*0930*/                   CS2R R14, SRZ ;
        /*0940*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
        /*0950*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0960*/                   IADD3 R22, PT, PT, R7, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0970*/                   IADD3 R25, PT, PT, R10, -0x5, RZ ;
        /*0980*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0990*/                   IMAD.WIDE R12, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*09a0*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*09b0*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*09c0*/                   SEL R14, R17, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*09d0*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*09e0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*09f0*/                   PRMT R17, R14, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0a00*/                   IMAD.MOV.U32 R14, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0a10*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0a20*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0a30*/               @P1 LDG.E.64 R14, desc[UR8][R4.64+0x20] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0a40*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0a50*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0a60*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0a70*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0a80*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0a90*/                   CS2R R16, SRZ ;
        /*0aa0*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0ab0*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0ac0*/                   LEA R20, P5, R14, R2, 0xe ;
        /*0ad0*/                   LEA.HI.X R21, R14, R3, R15, 0xe, P5 ;
        /*0ae0*/                   CS2R R14, SRZ ;
        /*0af0*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
        /*0b00*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0b10*/                   IADD3 R22, PT, PT, R7, 0x5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0b20*/                   IADD3 R25, PT, PT, R10, -0x4, RZ ;
        /*0b30*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0b40*/                   IMAD.WIDE R12, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0b50*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0b60*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0b70*/                   SEL R14, R17, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0b80*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0b90*/                   SHF.R.S32.HI R15, RZ, 0x1f, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0ba0*/                   PRMT R17, R14, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0bb0*/                   IMAD.MOV.U32 R14, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0bc0*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0bd0*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0be0*/               @P1 LDG.E.64 R14, desc[UR8][R4.64+0x28] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0bf0*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0c00*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0c10*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0c20*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0c30*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0c40*/                   CS2R R16, SRZ ;
        /*0c50*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0c60*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0c70*/                   LEA R20, P5, R14, R2, 0xe ;
        /*0c80*/                   LEA.HI.X R21, R14, R3, R15, 0xe, P5 ;
        /*0c90*/                   CS2R R14, SRZ ;
        /*0ca0*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
        /*0cb0*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0cc0*/                   IADD3 R22, PT, PT, R7, 0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0cd0*/                   IADD3 R25, PT, PT, R10, -0x3, RZ ;
        /*0ce0*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0cf0*/                   IMAD.WIDE R12, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0d00*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0d10*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0d20*/                   SEL R14, R17, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0d30*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0d40*/                   SHF.R.S32.HI R15, RZ, 0x1f, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0d50*/                   PRMT R17, R14, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0d60*/                   IMAD.MOV.U32 R14, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0d70*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0d80*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0d90*/               @P1 LDG.E.64 R14, desc[UR8][R4.64+0x30] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0da0*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0db0*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0dc0*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0dd0*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0de0*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0df0*/                   CS2R R16, SRZ ;
        /*0e00*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0e10*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0e20*/                   LEA R20, P5, R14, R2, 0xe ;
        /*0e30*/                   LEA.HI.X R21, R14, R3, R15, 0xe, P5 ;
        /*0e40*/                   CS2R R14, SRZ ;
        /*0e50*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
        /*0e60*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0e70*/                   IADD3 R22, PT, PT, R7, 0x7, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0e80*/                   IADD3 R25, PT, PT, R10, -0x2, RZ ;
        /*0e90*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0ea0*/                   IMAD.WIDE R12, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0eb0*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0ec0*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0ed0*/                   SEL R14, R17, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0ee0*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0ef0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0f00*/                   PRMT R17, R14, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0f10*/                   IMAD.MOV.U32 R14, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0f20*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0f30*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0f40*/               @P1 LDG.E.64 R14, desc[UR8][R4.64+0x38] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0f50*/                   ISETP.GE.AND P4, PT, R22, 0x9, PT ;
        /*0f60*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0f70*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0f80*/                   ISETP.NE.U32.AND P2, PT, R6, RZ, P2 ;
        /*0f90*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0fa0*/                   CS2R R16, SRZ ;
        /*0fb0*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0fc0*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0fd0*/                   LEA R20, P5, R14, R2, 0xe ;
        /*0fe0*/                   LEA.HI.X R21, R14, R3, R15, 0xe, P5 ;
        /*0ff0*/                   CS2R R14, SRZ ;
        /*1000*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
        /*1010*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*1020*/                   IADD3 R22, PT, PT, R7.reuse, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*1030*/                   IADD3 R23, PT, PT, R10, -0x1, RZ ;
        /*1040*/                   ISETP.GT.AND P0, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*1050*/                   PRMT R7, R7, 0x7610, R16 ;
        /*1060*/                   PRMT R10, R10, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*1070*/                   IMAD.WIDE R12, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*1080*/                   SEL R16, R16, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*1090*/               @P4 PRMT R7, R7, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*10a0*/                   SEL R17, R17, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*10b0*/               @P4 PRMT R10, R10, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*10c0*/                   IMAD.MOV.U32 R14, RZ, RZ, R23.reuse ;
        /*10d0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*10e0*/                   PRMT R18, R16, 0x7610, R7 ;
        /*10f0*/                   PRMT R19, R17, 0x7610, R10 ;
        /*1100*/              @!P3 STG.E.64 desc[UR8][R12.64], R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*1110*/               @P0 LDG.E.64 R14, desc[UR8][R4.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*1120*/                   ISETP.GE.AND P2, PT, R22, 0x9, PT ;
        /*1130*/                   ISETP.LT.U32.AND P0, PT, R9.reuse, 0x10, !P2 ;
        /*1140*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*1150*/                   ISETP.NE.U32.AND P0, PT, R6, RZ, P0 ;
        /*1160*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*1170*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*1180*/                   CS2R R4, SRZ ;
        /*1190*/                   LEA R16, P4, R14, R2, 0xe ;
        /*11a0*/                   LEA.HI.X R17, R14, R3, R15, 0xe, P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*11b0*/                   IMAD.WIDE R2, R11, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*11c0*/                   IMAD.WIDE.U32 R16, R0, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*11d0*/               @P0 LDG.E.64 R6, desc[UR8][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*11e0*/               @P1 LDG.E.64 R4, desc[UR8][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*11f0*/                   IMAD.WIDE R8, R8, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*1200*/                   PRMT R0, R0, 0x7610, R6 ;
        /*1210*/                   PRMT R3, R3, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*1220*/                   SEL R11, R6, R4, !P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*1230*/               @P2 PRMT R0, R0, 0x7610, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*1240*/                   SEL R4, R7, R5, !P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*1250*/               @P2 PRMT R3, R3, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*1260*/                   PRMT R2, R11, 0x7610, R0 ;
        /*1270*/                   PRMT R3, R4, 0x7610, R3 ;
        /*1280*/               @P3 EXIT ;
        /*1290*/                   STG.E.64 desc[UR8][R8.64], R2 ;
        /*12a0*/                   EXIT ;
.L_x_0:
        /*12b0*/                   BRA `(.L_x_0);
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
