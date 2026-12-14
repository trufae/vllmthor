// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_conv_writeback_kernel/f2bb777e.ptx
// PTX SHA-256 5c449524244bd5fdf419fd935781c44e05674c2704edc457438e35be76934a88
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
        /*0010*/                   S2UR UR5, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 485
        /*0020*/                   LDCU UR4, c[0x0][0x3b4] ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x390] ;
        /*0040*/                   LDCU.64 UR8, c[0x0][0x358] ;
        /*0050*/                   UIMAD UR4, UR5, UR4, URZ ;
        /*0060*/                   ULEA UR6, UP0, UR4, UR6, 0x2 ;
        /*0070*/                   ULEA.HI.X.SX32 UR4, UR4, UR7, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 486
        /*0080*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*0090*/                   IMAD.U32 R3, RZ, RZ, UR4 ;
        /*00a0*/                   LDG.E R11, desc[UR8][R2.64] ;
        /*00b0*/                   ISETP.NE.U32.AND P0, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 487
        /*00c0*/              @!P0 EXIT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 490
        /*00d0*/                   LDCU.64 UR6, c[0x0][0x398] ;
        /*00e0*/                   ULEA UR4, UP0, UR5, UR6, 0x2 ;
        /*00f0*/                   ULEA.HI.X UR6, UR5, UR7, URZ, 0x2, UP0 ;
        /*0100*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
        /*0110*/                   IMAD.U32 R3, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 491
        /*0120*/                   LDG.E R5, desc[UR8][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 492
        /*0130*/                   LDG.E R8, desc[UR8][R2.64+0x4] ;
        /*0140*/                   IMAD.IADD R10, R8, 0x1, -R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 503
        /*0150*/                   ISETP.GE.AND P0, PT, R10, 0x1, PT ;
        /*0160*/              @!P0 EXIT ;
        /*0170*/                   LDC.U8 R0, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 506
        /*0180*/                   LDCU.64 UR6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0190*/                   IADD3 R17, PT, PT, R8, -0x9, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*01a0*/                   LDC.64 R6, c[0x0][0x3a8] ;
        /*01b0*/                   S2R R16, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*01c0*/                   LDC.64 R2, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 506
        /*01d0*/                   UIADD3 UR5, UP0, UPT, UR5, UR6, URZ ;
        /*01e0*/                   UIADD3.X UR4, UPT, UPT, URZ, UR7, URZ, UP0, !UPT ;
        /*01f0*/                   LOP3.LUT P0, RZ, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 507
        /*0200*/                   IMAD.U32 R18, RZ, RZ, UR5 ;
        /*0210*/                   S2R R9, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*0220*/                   LDC.64 R12, c[0x0][0x388] ;
        /*0230*/                   ISETP.GT.U32.AND P1, PT, R10, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 507
        /*0240*/                   IMAD.U32 R19, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0250*/                   LEA R6, P2, R17, R6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 507
        /*0260*/                   LDG.E.U8 R0, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0270*/                   LDC.64 R4, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 523
        /*0280*/                   LEA.HI.X.SX32 R7, R17, R7, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0290*/               @P1 LDG.E R17, desc[UR8][R6.64] ;
        /*02a0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*02b0*/                   SHF.R.S32.HI R20, RZ, 0x1f, R2 ;
        /*02c0*/                   IMAD R21, R15, R2.reuse, RZ ;
        /*02d0*/                   IMAD.WIDE.U32 R14, R11, R2, RZ ;
        /*02e0*/                   IMAD R11, R11, R20, R21 ;
        /*02f0*/                   IMAD.SHL.U32 R2, R16, 0x4, RZ ;
        /*0300*/                   LEA R12, P1, R14, R12, 0x1 ;
        /*0310*/                   IMAD.IADD R11, R15, 0x1, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0320*/                   ISETP.GE.U32.AND P4, PT, R10, 0x9, PT ;
        /*0330*/                   LOP3.LUT R2, R2, 0x1fc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 510
        /*0340*/                   LEA.HI.X R13, R14, R13, R11, 0x1, P1 ;
        /*0350*/                   ISETP.GT.U32.AND P2, PT, R10.reuse, 0x8, PT ;
        /*0360*/                   IMAD R2, R9.reuse, 0x200, R2 ;
        /*0370*/                   ISETP.LT.U32.AND P1, PT, R9.reuse, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0380*/                   IMAD R11, R10, R3, RZ ;
        /*0390*/                   ISETP.LT.U32.AND P2, PT, R9, 0x10, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*03a0*/                   IMAD.WIDE.U32 R12, R2, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*03b0*/                   CS2R R18, SRZ ;
        /*03c0*/                   LEA R14, P5, R11, R12, 0x1 ;
        /*03d0*/                   LEA.HI.X.SX32 R15, R11, R13, 0x1, P5 ;
        /*03e0*/                   ISETP.NE.U32.AND P1, PT, R0, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*03f0*/                   LEA R20, P3, R17, R4, 0xe ;
        /*0400*/                   LEA.HI.X.SX32 R21, R17, R5, 0xe, P3 ;
        /*0410*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0420*/               @P1 LDG.E.64 R18, desc[UR8][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0430*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
        /*0440*/               @P2 LDG.E.64 R16, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0450*/                   IADD3 R22, PT, PT, R10, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 483
        /*0460*/                   ISETP.GE.U32.AND P3, PT, R9, 0x10, PT ;
        /*0470*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0480*/                   SEL R23, R18.reuse, R16, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0490*/               @P4 PRMT R18, R18, 0x7610, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*04a0*/                   SEL R16, R19, R17, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*04b0*/               @P4 PRMT R19, R19, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*04c0*/                   IADD3 R17, PT, PT, R8, -0x8, RZ ;
	// The separate launch puts writeback after the output kernel's reads.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*04d0*/                   PRMT R18, R23, 0x7610, R18 ;
        /*04e0*/                   PRMT R19, R16, 0x7610, R19 ;
        /*04f0*/              @!P3 STG.E.64 desc[UR8][R12.64], R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0500*/               @P1 LDG.E R17, desc[UR8][R6.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0510*/                   ISETP.GE.AND P4, PT, R22, 0x9, PT ;
        /*0520*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0530*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0540*/                   ISETP.NE.U32.AND P2, PT, R0, RZ, P2 ;
        /*0550*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0560*/                   IMAD.WIDE R14, R3, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0570*/                   CS2R R18, SRZ ;
        /*0580*/                   LEA R20, P5, R17, R4, 0xe ;
        /*0590*/                   LEA.HI.X.SX32 R21, R17, R5, 0xe, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*05a0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*05b0*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*05c0*/               @P2 LDG.E.64 R16, desc[UR8][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*05d0*/               @P1 LDG.E.64 R18, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*05e0*/                   IADD3 R23, PT, PT, R10, 0x2, RZ ;
        /*05f0*/                   ISETP.GT.AND P1, PT, R23, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0600*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0610*/                   PRMT R15, R15, 0x7610, R16 ;
        /*0620*/                   PRMT R16, R16, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0630*/               @P4 PRMT R15, R15, 0x7610, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0640*/                   SEL R22, R16, R18, !P4 ;
        /*0650*/                   SEL R17, R17, R19, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0660*/               @P4 PRMT R16, R16, 0x7610, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0670*/                   IADD3 R18, PT, PT, R8, -0x7, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0680*/                   PRMT R24, R22, 0x7610, R15 ;
        /*0690*/                   PRMT R25, R17, 0x7610, R16 ;
        /*06a0*/              @!P3 STG.E.64 desc[UR8][R12.64], R24 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*06b0*/               @P1 LDG.E R18, desc[UR8][R6.64+0x8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*06c0*/                   ISETP.GE.AND P4, PT, R23.reuse, 0x9, PT ;
        /*06d0*/                   ISETP.GT.AND P1, PT, R23, 0x8, PT ;
        /*06e0*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*06f0*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0700*/                   ISETP.NE.U32.AND P2, PT, R0, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0710*/                   IMAD.IADD R11, R11, 0x1, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0720*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0730*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0740*/                   LEA R20, P5, R18, R4, 0xe ;
        /*0750*/                   LEA.HI.X.SX32 R21, R18, R5, 0xe, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0760*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0770*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0780*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0790*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*07a0*/                   IADD3 R22, PT, PT, R10, 0x3, RZ ;
        /*07b0*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*07c0*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*07d0*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*07e0*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*07f0*/                   SEL R14, R17.reuse, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0800*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0810*/                   IADD3 R15, PT, PT, R8, -0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0820*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0830*/                   PRMT R17, R14, 0x7610, R17 ;
        /*0840*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0850*/               @P1 LDG.E R15, desc[UR8][R6.64+0xc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0860*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0870*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0880*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0890*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*08a0*/                   ISETP.NE.U32.AND P2, PT, R0, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*08b0*/                   CS2R R16, SRZ ;
        /*08c0*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*08d0*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*08e0*/                   LEA R20, P5, R15, R4, 0xe ;
        /*08f0*/                   LEA.HI.X.SX32 R21, R15, R5, 0xe, P5 ;
        /*0900*/                   CS2R R14, SRZ ;
        /*0910*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
        /*0920*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0930*/                   IADD3 R22, PT, PT, R10, 0x4, RZ ;
        /*0940*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0950*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0960*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0970*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0980*/                   SEL R14, R17.reuse, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0990*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*09a0*/                   IADD3 R15, PT, PT, R8, -0x5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*09b0*/                   PRMT R16, R23, 0x7610, R16 ;
        /*09c0*/                   PRMT R17, R14, 0x7610, R17 ;
        /*09d0*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*09e0*/               @P1 LDG.E R15, desc[UR8][R6.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*09f0*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0a00*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0a10*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0a20*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0a30*/                   ISETP.NE.U32.AND P2, PT, R0, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0a40*/                   CS2R R16, SRZ ;
        /*0a50*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0a60*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0a70*/                   LEA R20, P5, R15, R4, 0xe ;
        /*0a80*/                   LEA.HI.X.SX32 R21, R15, R5, 0xe, P5 ;
        /*0a90*/                   CS2R R14, SRZ ;
        /*0aa0*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
        /*0ab0*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0ac0*/                   IADD3 R22, PT, PT, R10, 0x5, RZ ;
        /*0ad0*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0ae0*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0af0*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0b00*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0b10*/                   SEL R14, R17.reuse, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0b20*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0b30*/                   IADD3 R15, PT, PT, R8, -0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0b40*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0b50*/                   PRMT R17, R14, 0x7610, R17 ;
        /*0b60*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0b70*/               @P1 LDG.E R15, desc[UR8][R6.64+0x14] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0b80*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0b90*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0ba0*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0bb0*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0bc0*/                   ISETP.NE.U32.AND P2, PT, R0, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0bd0*/                   CS2R R16, SRZ ;
        /*0be0*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0bf0*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0c00*/                   LEA R20, P5, R15, R4, 0xe ;
        /*0c10*/                   LEA.HI.X.SX32 R21, R15, R5, 0xe, P5 ;
        /*0c20*/                   CS2R R14, SRZ ;
        /*0c30*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
        /*0c40*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0c50*/                   IADD3 R22, PT, PT, R10, 0x6, RZ ;
        /*0c60*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0c70*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0c80*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0c90*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0ca0*/                   SEL R14, R17.reuse, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0cb0*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0cc0*/                   IADD3 R15, PT, PT, R8, -0x3, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0cd0*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0ce0*/                   PRMT R17, R14, 0x7610, R17 ;
        /*0cf0*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0d00*/               @P1 LDG.E R15, desc[UR8][R6.64+0x18] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0d10*/                   ISETP.GE.AND P4, PT, R22.reuse, 0x9, PT ;
        /*0d20*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0d30*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0d40*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
        /*0d50*/                   ISETP.NE.U32.AND P2, PT, R0, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0d60*/                   CS2R R16, SRZ ;
        /*0d70*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0d80*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0d90*/                   LEA R20, P5, R15, R4, 0xe ;
        /*0da0*/                   LEA.HI.X.SX32 R21, R15, R5, 0xe, P5 ;
        /*0db0*/                   CS2R R14, SRZ ;
        /*0dc0*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
        /*0dd0*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0de0*/                   IADD3 R22, PT, PT, R10, 0x7, RZ ;
        /*0df0*/                   ISETP.GT.AND P1, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0e00*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0e10*/                   SEL R23, R16.reuse, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0e20*/               @P4 PRMT R16, R16, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0e30*/                   SEL R14, R17.reuse, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0e40*/               @P4 PRMT R17, R17, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*0e50*/                   IADD3 R15, PT, PT, R8, -0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*0e60*/                   PRMT R16, R23, 0x7610, R16 ;
        /*0e70*/                   PRMT R17, R14, 0x7610, R17 ;
        /*0e80*/              @!P3 STG.E.64 desc[UR8][R12.64], R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0e90*/               @P1 LDG.E R15, desc[UR8][R6.64+0x1c] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*0ea0*/                   ISETP.GE.AND P4, PT, R22, 0x9, PT ;
        /*0eb0*/                   ISETP.LT.U32.AND P2, PT, R9.reuse, 0x10, !P4 ;
        /*0ec0*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*0ed0*/                   ISETP.NE.U32.AND P2, PT, R0, RZ, P2 ;
        /*0ee0*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*0ef0*/                   CS2R R16, SRZ ;
        /*0f00*/                   IMAD.WIDE R18, R11, 0x2, R12 ;
        /*0f10*/               @P2 LDG.E.64 R16, desc[UR8][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0f20*/                   LEA R20, P5, R15, R4, 0xe ;
        /*0f30*/                   LEA.HI.X.SX32 R21, R15, R5, 0xe, P5 ;
        /*0f40*/                   CS2R R14, SRZ ;
        /*0f50*/                   IMAD.WIDE.U32 R20, R2, 0x2, R20 ;
        /*0f60*/               @P1 LDG.E.64 R14, desc[UR8][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 512
        /*0f70*/                   IADD3 R22, PT, PT, R10, 0x8, RZ ;
        /*0f80*/                   ISETP.GT.AND P0, PT, R22, 0x8, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*0f90*/                   PRMT R10, R10, 0x7610, R16 ;
        /*0fa0*/                   PRMT R16, R16, 0x7610, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*0fb0*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0fc0*/                   SEL R23, R16, R14, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0fd0*/               @P4 PRMT R10, R10, 0x7610, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*0fe0*/                   SEL R17, R17, R15, !P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*0ff0*/               @P4 PRMT R16, R16, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 521
        /*1000*/                   IADD3 R14, PT, PT, R8, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*1010*/                   PRMT R18, R23, 0x7610, R10 ;
        /*1020*/                   PRMT R19, R17, 0x7610, R16 ;
        /*1030*/              @!P3 STG.E.64 desc[UR8][R12.64], R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*1040*/               @P0 LDG.E R14, desc[UR8][R6.64+0x20] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 513
        /*1050*/                   ISETP.GE.AND P2, PT, R22, 0x9, PT ;
        /*1060*/                   ISETP.LT.U32.AND P0, PT, R9.reuse, 0x10, !P2 ;
        /*1070*/                   ISETP.GT.AND P1, PT, R22, 0x8, PT ;
        /*1080*/                   ISETP.NE.U32.AND P0, PT, R0, RZ, P0 ;
        /*1090*/                   ISETP.LT.U32.AND P1, PT, R9, 0x10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*10a0*/                   CS2R R6, SRZ ;
        /*10b0*/                   LEA R8, P4, R14, R4, 0xe ;
        /*10c0*/                   LEA.HI.X.SX32 R9, R14, R5, 0xe, P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*10d0*/                   CS2R R14, SRZ ;
        /*10e0*/                   IMAD.WIDE R4, R11, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*10f0*/                   IMAD.WIDE.U32 R8, R2, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 517
        /*1100*/               @P0 LDG.E.64 R14, desc[UR8][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*1110*/               @P1 LDG.E.64 R6, desc[UR8][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 534
        /*1120*/                   IMAD.WIDE R12, R3, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 522
        /*1130*/                   PRMT R0, R0, 0x7610, R14 ;
        /*1140*/                   PRMT R2, R2, 0x7610, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*1150*/                   SEL R11, R14, R6, !P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*1160*/               @P2 PRMT R0, R0, 0x7610, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 532
        /*1170*/                   SEL R15, R15, R7, !P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 528
        /*1180*/               @P2 PRMT R2, R2, 0x7610, R7 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 533
        /*1190*/                   PRMT R14, R11, 0x7610, R0 ;
        /*11a0*/                   PRMT R15, R15, 0x7610, R2 ;
        /*11b0*/               @P3 EXIT ;
        /*11c0*/                   STG.E.64 desc[UR8][R12.64], R14 ;
        /*11d0*/                   EXIT ;
.L_x_0:
        /*11e0*/                   BRA `(.L_x_0);
        /*11f0*/                   NOP;
        /*1200*/                   NOP;
        /*1210*/                   NOP;
        /*1220*/                   NOP;
        /*1230*/                   NOP;
        /*1240*/                   NOP;
        /*1250*/                   NOP;
        /*1260*/                   NOP;
        /*1270*/                   NOP;
.L_x_1:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
