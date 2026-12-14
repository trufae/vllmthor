// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/ops/ple.py
// PTX ptx/triton/_ple_ngram_ids_kernel/731ac9d6.ptx
// PTX SHA-256 acc4decc392d996e0c14d60545f64871ff57524cb724cd0cc9323ea42bb78553
// Resources are 32 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 64 dynamic shared bytes/CTA at launch.
// One CTA hashes up to eight tokens. Search cumulative request boundaries, then pick predecessor IDs from the current chunk or saved context.
//
// Source phases
//   L54  One CTA hashes up to eight tokens. Search cumulative request boundaries, then pick predecessor IDs from the current chunk or saved context.
//   L92  Mask history after EOS and combine int64 products with XOR for each n-gram order.
//   L103  Reduce into per-head vocabulary partitions. The captured signed remainder calls __cuda_sm20_rem_s64, then adjusts negatives before adding the partition offset.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._ple_ngram_ids_kernel --------------------------
	.section	.text._ple_ngram_ids_kernel,"ax",@progbits
	.align	128
        .global         _ple_ngram_ids_kernel
        .type           _ple_ngram_ids_kernel,@function
        .size           _ple_ngram_ids_kernel,(.L_x_22 - _ple_ngram_ids_kernel)
        .other          _ple_ngram_ids_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_ple_ngram_ids_kernel:
.text._ple_ngram_ids_kernel:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 24
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 43
        /*0010*/                   S2R R0, SR_CTAID.X ;
	// One CTA hashes up to eight tokens. Search cumulative request boundaries, then pick predecessor IDs from the current chunk or saved context.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*0020*/                   LDCU UR4, c[0x0][0x3c4] ;
        /*0030*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 48
        /*0040*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 44
        /*0050*/                   S2R R3, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*0060*/                   LDCU.64 UR8, c[0x0][0x3b8] ;
        /*0070*/                   LDCU.64 UR6, c[0x0][0x358] ;
        /*0080*/                   UISETP.GE.AND UP0, UPT, UR4, 0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 44
        /*0090*/                   IMAD.SHL.U32 R0, R0, 0x8, RZ ;
        /*00a0*/                   LOP3.LUT R4, R3, 0x7, RZ, 0xc0, !PT ;
        /*00b0*/                   LOP3.LUT R2, R0, 0x7, R3, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*00c0*/                   ISETP.GE.AND P0, PT, R2, UR8, PT ;
        /*00d0*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 24
        /*00e0*/                   LDCU UR4, c[0x0][0x3c4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 53
        /*00f0*/                   IMAD.MOV.U32 R8, RZ, RZ, 0x1 ;
        /*0100*/                   UIADD3 UR5, UPT, UPT, UR9, 0x1, URZ ;
        /*0110*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*0120*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
        /*0130*/                   UISETP.GT.U32.AND UP1, UPT, UR4, URZ, UPT ;
        /*0140*/                   BRA.U UP1, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0150*/                   LDC.64 R10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*0160*/                   IMAD.IADD R6, R5, 0x1, R8 ;
        /*0170*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0180*/                   BSSY.RECONVERGENT B0, `(.L_x_2) ;
        /*0190*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*01a0*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*01b0*/                   SHF.R.S32.HI R12, RZ, 0x1, R6 ;
        /*01c0*/                   ISETP.LE.AND P1, PT, R12.reuse, UR9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*01d0*/                   LEA R6, P2, R12, R10, 0x2 ;
        /*01e0*/                   LEA.HI.X.SX32 R7, R12, R11, 0x2, P2 ;
        /*01f0*/              @!P1 BRA `(.L_x_3) ;
        /*0200*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_3:
        /*0210*/                   NOP ;
        /*0220*/                   BSYNC.RECONVERGENT B0 ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*0230*/                   ISETP.GT.AND P1, PT, R9, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*0240*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*0250*/                   SEL R5, R12, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*0260*/              @!P1 IADD3 R8, PT, PT, R12, 0x1, RZ ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*0270*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
        /*0280*/                   BRA.U !UP1, `(.L_x_4) ;
        /*0290*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*02a0*/                   LDCU.64 UR10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*02b0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
.L_x_13:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*02c0*/                   IMAD.IADD R6, R8, 0x1, R5 ;
        /*02d0*/                   UMOV UR9, UR5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*02e0*/                   BSSY.RECONVERGENT B0, `(.L_x_5) ;
        /*02f0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*0300*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0310*/                   SHF.R.S32.HI R10, RZ, 0x1, R6 ;
        /*0320*/                   ISETP.LE.AND P1, PT, R10.reuse, UR9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0330*/                   LEA R6, P2, R10, UR10, 0x2 ;
        /*0340*/                   LEA.HI.X.SX32 R7, R10, UR11, 0x2, P2 ;
        /*0350*/              @!P1 BRA `(.L_x_6) ;
        /*0360*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_6:
        /*0370*/                   NOP ;
        /*0380*/                   BSYNC.RECONVERGENT B0 ;
.L_x_5:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*0390*/                   ISETP.GT.AND P1, PT, R9, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*03a0*/                   BSSY.RECONVERGENT B0, `(.L_x_7) ;
        /*03b0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*03c0*/              @!P1 IADD3 R8, PT, PT, R10.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*03d0*/                   SEL R10, R10, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*03e0*/                   IMAD.MOV.U32 R5, RZ, RZ, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*03f0*/                   IMAD.IADD R6, R5, 0x1, R10 ;
        /*0400*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0410*/                   SHF.R.S32.HI R11, RZ, 0x1, R6 ;
        /*0420*/                   ISETP.LE.AND P1, PT, R11.reuse, UR9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0430*/                   LEA R6, P2, R11, UR10, 0x2 ;
        /*0440*/                   LEA.HI.X.SX32 R7, R11, UR11, 0x2, P2 ;
        /*0450*/              @!P1 BRA `(.L_x_8) ;
        /*0460*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_8:
        /*0470*/                   NOP ;
        /*0480*/                   BSYNC.RECONVERGENT B0 ;
.L_x_7:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*0490*/                   ISETP.GT.AND P1, PT, R9, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*04a0*/                   BSSY.RECONVERGENT B0, `(.L_x_9) ;
        /*04b0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*04c0*/                   SEL R10, R11, R10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*04d0*/              @!P1 IADD3 R5, PT, PT, R11, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*04e0*/                   IMAD.IADD R6, R5, 0x1, R10 ;
        /*04f0*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0500*/                   SHF.R.S32.HI R11, RZ, 0x1, R6 ;
        /*0510*/                   ISETP.LE.AND P1, PT, R11.reuse, UR9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0520*/                   LEA R6, P2, R11, UR10, 0x2 ;
        /*0530*/                   LEA.HI.X.SX32 R7, R11, UR11, 0x2, P2 ;
        /*0540*/              @!P1 BRA `(.L_x_10) ;
        /*0550*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_10:
        /*0560*/                   NOP ;
        /*0570*/                   BSYNC.RECONVERGENT B0 ;
.L_x_9:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*0580*/                   ISETP.GT.AND P1, PT, R9, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0590*/                   BSSY.RECONVERGENT B0, `(.L_x_11) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*05a0*/              @!P1 IADD3 R5, PT, PT, R11.reuse, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*05b0*/                   SEL R11, R11, R10, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*05c0*/                   IMAD.MOV.U32 R8, RZ, RZ, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*05d0*/                   IMAD.IADD R5, R8, 0x1, R11 ;
        /*05e0*/                   LEA.HI R5, R5, R5, RZ, 0x1 ;
        /*05f0*/                   SHF.R.S32.HI R10, RZ, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0600*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
        /*0610*/                   ISETP.LE.AND P1, PT, R10.reuse, UR9, !P0 ;
        /*0620*/                   LEA R6, P2, R10, UR10, 0x2 ;
        /*0630*/                   LEA.HI.X.SX32 R7, R10, UR11, 0x2, P2 ;
        /*0640*/              @!P1 BRA `(.L_x_12) ;
        /*0650*/                   LDG.E R5, desc[UR6][R6.64] ;
.L_x_12:
        /*0660*/                   NOP ;
        /*0670*/                   BSYNC.RECONVERGENT B0 ;
.L_x_11:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*0680*/                   UIADD3 UR4, UPT, UPT, UR4, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*0690*/                   ISETP.GT.AND P1, PT, R5, R2, PT ;
        /*06a0*/                   UISETP.GT.AND UP1, UPT, UR4, 0x3, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*06b0*/                   SEL R5, R10, R11, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*06c0*/              @!P1 IADD3 R8, PT, PT, R10, 0x1, RZ ;
        /*06d0*/                   BRA.U UP1, `(.L_x_13) ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*06e0*/                   UISETP.GT.AND UP1, UPT, UR4, 0x1, UPT ;
        /*06f0*/                   BRA.U !UP1, `(.L_x_14) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0700*/                   LDCU.64 UR10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*0710*/                   IMAD.IADD R6, R5, 0x1, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0720*/                   IMAD.MOV.U32 R11, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*0730*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0740*/                   SHF.R.S32.HI R12, RZ, 0x1, R6 ;
        /*0750*/                   ISETP.LE.AND P1, PT, R12.reuse, UR9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0760*/                   LEA R6, P2, R12, UR10, 0x2 ;
        /*0770*/                   LEA.HI.X.SX32 R7, R12, UR11, 0x2, P2 ;
        /*0780*/               @P1 LDG.E R11, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*0790*/                   IADD3 R9, PT, PT, R12, 0x1, RZ ;
        /*07a0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*07b0*/                   BSSY.RECONVERGENT B0, `(.L_x_15) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*07c0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*07d0*/                   ISETP.GT.AND P1, PT, R11, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*07e0*/                   SEL R10, R8, R9, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*07f0*/                   SEL R11, R12, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*0800*/                   IMAD.IADD R5, R10, 0x1, R11 ;
        /*0810*/                   LEA.HI R5, R5, R5, RZ, 0x1 ;
        /*0820*/                   SHF.R.S32.HI R12, RZ, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0830*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
        /*0840*/                   ISETP.LE.AND P1, PT, R12.reuse, UR9, !P0 ;
        /*0850*/                   LEA R8, P2, R12, UR10, 0x2 ;
        /*0860*/                   LEA.HI.X.SX32 R9, R12, UR11, 0x2, P2 ;
        /*0870*/              @!P1 BRA `(.L_x_16) ;
        /*0880*/                   LDG.E R5, desc[UR6][R8.64] ;
.L_x_16:
        /*0890*/                   NOP ;
        /*08a0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_15:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*08b0*/                   ISETP.GT.AND P1, PT, R5, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*08c0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*08d0*/                   SEL R5, R12, R11, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*08e0*/              @!P1 IADD3 R10, PT, PT, R12, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*08f0*/                   IMAD.MOV.U32 R8, RZ, RZ, R10 ;
.L_x_14:
        /*0900*/                   UISETP.NE.U32.OR UP0, UPT, UR4, URZ, UP0 ;
        /*0910*/                   LDCU UR5, c[0x0][0x3bc] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0920*/                   LDCU.64 UR10, c[0x0][0x388] ;
        /*0930*/                   BRA.U !UP0, `(.L_x_17) ;
.L_x_20:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*0940*/                   IMAD.IADD R6, R8, 0x1, R5 ;
        /*0950*/                   UMOV UR9, UR5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*0960*/                   BSSY.RECONVERGENT B0, `(.L_x_18) ;
        /*0970*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 55
        /*0980*/                   LEA.HI R6, R6, R6, RZ, 0x1 ;
        /*0990*/                   SHF.R.S32.HI R10, RZ, 0x1, R6 ;
        /*09a0*/                   ISETP.LE.AND P1, PT, R10.reuse, UR9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 56
        /*09b0*/                   LEA R6, P2, R10, UR10, 0x2 ;
        /*09c0*/                   LEA.HI.X.SX32 R7, R10, UR11, 0x2, P2 ;
        /*09d0*/              @!P1 BRA `(.L_x_19) ;
        /*09e0*/                   LDG.E R9, desc[UR6][R6.64] ;
.L_x_19:
        /*09f0*/                   NOP ;
        /*0a00*/                   BSYNC.RECONVERGENT B0 ;
.L_x_18:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*0a10*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 57
        /*0a20*/                   ISETP.GT.AND P1, PT, R9, R2, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 54
        /*0a30*/                   UISETP.NE.U32.AND UP0, UPT, UR4, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 59
        /*0a40*/                   SEL R5, R10, R5, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 58
        /*0a50*/              @!P1 IADD3 R8, PT, PT, R10, 0x1, RZ ;
        /*0a60*/                   BRA.U UP0, `(.L_x_20) ;
.L_x_17:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 60
        /*0a70*/                   IADD3 R5, PT, PT, R8, -0x1, RZ ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 61
        /*0a80*/                   LDCU.64 UR10, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 60
        /*0a90*/                   UIADD3 UR4, UPT, UPT, UR9, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 81
        /*0aa0*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 65
        /*0ab0*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 86
        /*0ac0*/                   IMAD.MOV.U32 R17, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 94
        /*0ad0*/                   LDC R29, c[0x0][0x3c0] ;
        /*0ae0*/                   IMNMX R8, R5, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 61
        /*0af0*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 87
        /*0b00*/                   LDCU.64 UR4, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 61
        /*0b10*/                   LEA R6, P1, R8.reuse, UR10, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 45
        /*0b20*/                   LDCU UR10, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 61
        /*0b30*/                   LEA.HI.X.SX32 R7, R8, UR11, 0x2, P1 ;
        /*0b40*/              @!P0 LDG.E R5, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 65
        /*0b50*/                   LEA R12, P4, R2, UR8, 0x2 ;
        /*0b60*/                   LEA.HI.X.SX32 R13, R2, UR9, 0x2, P4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 87
        /*0b70*/                   LEA R20, P5, R8, UR4, 0x3 ;
        /*0b80*/                   LEA.HI.X.SX32 R18, R8, UR5, 0x3, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 62
        /*0b90*/                   IMAD.IADD R16, R2, 0x1, -R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 79
        /*0ba0*/                   ISETP.GT.AND P2, PT, R16.reuse, RZ, PT ;
        /*0bb0*/                   ISETP.LT.AND P1, PT, R16, 0x1, !P0 ;
        /*0bc0*/                   ISETP.LT.AND P3, PT, R2, UR10, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 80
        /*0bd0*/                   IADD3 R5, PT, PT, R16, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 87
        /*0be0*/                   LEA R10, P5, R5, R20, 0x2 ;
        /*0bf0*/                   LEA.HI.X.SX32 R11, R5, R18, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 81
        /*0c00*/               @P3 LDG.E R14, desc[UR6][R12.64+-0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 86
        /*0c10*/               @P1 LDG.E R17, desc[UR6][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0c20*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 44
        /*0c30*/                   SHF.R.U32.HI R5, RZ, 0x4, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0c40*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 79
        /*0c50*/                   ISETP.GT.AND P3, PT, R16, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 44
        /*0c60*/                   SGXT.U32 R5, R5, 0x3 ;
        /*0c70*/                   ISETP.LT.AND P4, PT, R2, UR10, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 69
        /*0c80*/                   LDC.64 R8, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 44
        /*0c90*/                   LOP3.LUT R0, R5, R0, RZ, 0xfc, !PT ;
        /*0ca0*/                   ISETP.LT.AND P0, PT, R16, 0x2, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 45
        /*0cb0*/                   ISETP.GE.AND P1, PT, R0.reuse, UR10, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 65
        /*0cc0*/                   LEA R6, P5, R0, UR8, 0x2 ;
        /*0cd0*/                   LEA.HI.X.SX32 R7, R0, UR9, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 87
        /*0ce0*/                   LEA R20, P5, R16, R20, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0cf0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 65
        /*0d00*/              @!P1 LDG.E R15, desc[UR6][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 81
        /*0d10*/                   IMAD.MOV.U32 R2, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 87
        /*0d20*/                   LEA.HI.X.SX32 R21, R16, R18, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 86
        /*0d30*/                   IMAD.MOV.U32 R25, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0d40*/                   LEA R5, R4, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 100
        /*0d50*/                   LDC.64 R18, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 69
        /*0d60*/                   LDG.E.64 R8, desc[UR6][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 91
        /*0d70*/                   SEL R14, R14, R17, P2 ;
        /*0d80*/                   LDC.64 R22, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0d90*/                   STS [R5], R14 ;
        /*0da0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0db0*/                   IMAD R27, R4, 0x4, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 100
        /*0dc0*/                   LDC.64 R16, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 81
        /*0dd0*/               @P4 LDG.E R2, desc[UR6][R12.64+-0x8] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 86
        /*0de0*/               @P0 LDG.E R25, desc[UR6][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 94
        /*0df0*/                   ISETP.NE.U32.AND P0, PT, R14, R29, PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 44
        /*0e00*/                   LOP3.LUT R14, R3, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 96
        /*0e10*/                   LDG.E.64 R10, desc[UR6][R22.64+0x8] ;
        /*0e20*/                   LDG.E.64 R6, desc[UR6][R22.64+0x10] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 91
        /*0e30*/               @P0 SEL R29, R2, R25, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 71
        /*0e40*/                   LOP3.LUT R2, R3, 0xf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0e50*/                   LEA.HI R25, R14, UR4, RZ, 0x1e ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 100
        /*0e60*/                   IMAD.WIDE.U32 R4, R2.reuse, 0x8, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0e70*/                   LDS R19, [R25] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 93
        /*0e80*/                   SHF.R.S32.HI R21, RZ, 0x1f, R29.reuse ;
        /*0e90*/                   IMAD.MOV.U32 R20, RZ, RZ, R29 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0ea0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 101
        /*0eb0*/                   IMAD.WIDE.U32 R12, R2, 0x8, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0ec0*/                   STS.64 [R27], R20 ;
        /*0ed0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 100
        /*0ee0*/                   LDG.E.64 R4, desc[UR6][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 101
        /*0ef0*/                   LDG.E.64 R12, desc[UR6][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0f00*/                   LEA.HI R16, R14, R25, RZ, 0x1e ;
        /*0f10*/                   LDS.64 R16, [R16] ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 65
        /*0f20*/                   SHF.R.S32.HI R23, RZ, 0x1f, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 69
        /*0f30*/                   IMAD R9, R9, R15, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0f40*/                   SHF.R.S32.HI R25, RZ, 0x1f, R19 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 96
        /*0f50*/                   IMAD R11, R11, R19, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 69
        /*0f60*/                   IMAD.WIDE.U32 R14, R8, R15, RZ ;
        /*0f70*/                   IMAD R23, R8, R23, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 96
        /*0f80*/                   IMAD.WIDE.U32 R8, R10, R19, RZ ;
        /*0f90*/                   IMAD R25, R10, R25, R11 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0fa0*/                   LOP3.LUT P0, RZ, R3, 0x8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 69
        /*0fb0*/                   IMAD.IADD R23, R15, 0x1, R23 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*0fc0*/                   LOP3.LUT R8, R8, R14, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 96
        /*0fd0*/                   IMAD R17, R17, R6.reuse, RZ ;
        /*0fe0*/                   IMAD.WIDE.U32 R10, R16, R6, RZ ;
        /*0ff0*/                   IMAD R17, R7, R16, R17 ;
        /*1000*/                   IMAD.IADD R6, R9, 0x1, R25 ;
        /*1010*/                   IMAD.IADD R3, R11, 0x1, R17 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 97
        /*1020*/                   SEL R9, R10, RZ, P0 ;
        /*1030*/                   LOP3.LUT R6, R6, R23, RZ, 0x3c, !PT ;
        /*1040*/                   SEL R3, R3, RZ, P0 ;
        /*1050*/                   LOP3.LUT R9, R8, R9, RZ, 0x3c, !PT ;
        /*1060*/                   LOP3.LUT R3, R6, R3, RZ, 0x3c, !PT ;
	// Reduce into per-head vocabulary partitions. The captured signed remainder calls __cuda_sm20_rem_s64, then adjusts negatives before adding the partition offset.
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 103
        /*1070*/                   MOV R8, 0x1090 ;
        /*1080*/                   CALL.REL.NOINC `($__internal_0_$__cuda_sm20_rem_s64) ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 104
        /*1090*/                   SHF.R.S32.HI R9, RZ, 0x1f, R3 ;
        /*10a0*/                   LOP3.LUT R6, R9, R4, RZ, 0xc0, !PT ;
        /*10b0*/                   SHF.R.S32.HI R4, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 105
        /*10c0*/                   IADD3 R6, P0, P2, R6, R7, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 104
        /*10d0*/                   LOP3.LUT R12, R4, R5, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 105
        /*10e0*/                   IADD3.X R7, PT, PT, R12, R3, R13, P0, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 109
        /*10f0*/                   LDCU.64 UR4, c[0x0][0x3b0] ;
        /*1100*/                   IMAD.SHL.U32 R3, R0.reuse, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 107
        /*1110*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 109
        /*1120*/                   LEA R4, P0, R0, UR4, 0x7 ;
        /*1130*/                   LEA.HI.X.SX32 R5, R3, UR5, 0x3, P0 ;
        /*1140*/                   IMAD.WIDE.U32 R2, R2, 0x8, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 108
        /*1150*/               @P1 EXIT ;
        /*1160*/                   STG.E.64 desc[UR6][R2.64], R6 ;
	//## File "py/vllm/models/qwen4_exp/common/ops/ple.py", line 24
        /*1170*/                   EXIT ;
        .type           $__internal_0_$__cuda_sm20_rem_s64,@function
        .size           $__internal_0_$__cuda_sm20_rem_s64,(.L_x_22 - $__internal_0_$__cuda_sm20_rem_s64)
$__internal_0_$__cuda_sm20_rem_s64:
        /*1180*/                   IADD3 R7, P2, PT, RZ, -R4, RZ ;
        /*1190*/                   ISETP.GE.AND P0, PT, R5, RZ, PT ;
        /*11a0*/                   IMAD.X R11, RZ, RZ, ~R5, P2 ;
        /*11b0*/                   SEL R6, R7, R4, !P0 ;
        /*11c0*/                   SEL R7, R11, R5, !P0 ;
        /*11d0*/                   I2F.U64.RP R16, R6 ;
        /*11e0*/                   MUFU.RCP R16, R16 ;
        /*11f0*/                   IADD3 R10, PT, PT, R16, 0x1ffffffe, RZ ;
        /*1200*/                   NOP ;
        /*1210*/                   NOP ;
        /*1220*/                   NOP ;
        /*1230*/                   F2I.U64.TRUNC R10, R10 ;
        /*1240*/                   IMAD.WIDE.U32 R14, R10, R6, RZ ;
        /*1250*/                   IMAD R15, R10, R7, R15 ;
        /*1260*/                   IADD3 R17, P0, PT, RZ, -R14, RZ ;
        /*1270*/                   IMAD R15, R11, R6, R15 ;
        /*1280*/                   IMAD.HI.U32 R14, R10, R17, RZ ;
        /*1290*/                   IMAD.X R19, RZ, RZ, ~R15, P0 ;
        /*12a0*/                   IMAD.MOV.U32 R15, RZ, RZ, R10 ;
        /*12b0*/                   IMAD R21, R11, R19.reuse, RZ ;
        /*12c0*/                   IMAD.WIDE.U32 R14, P0, R10, R19, R14 ;
        /*12d0*/                   IMAD.HI.U32 R19, R11, R19, RZ ;
        /*12e0*/                   IMAD.HI.U32 R14, P2, R11, R17, R14 ;
        /*12f0*/                   IADD3 R15, P3, PT, R21, R14, RZ ;
        /*1300*/                   IMAD.X R14, R19, 0x1, R11, P0 ;
        /*1310*/                   IMAD.WIDE.U32 R10, R15, R6, RZ ;
        /*1320*/                   IADD3.X R17, PT, PT, RZ, RZ, R14, P3, P2 ;
        /*1330*/                   ISETP.GE.AND P2, PT, R3, RZ, PT ;
        /*1340*/                   IMAD R11, R15, R7, R11 ;
        /*1350*/                   IADD3 R19, P0, PT, RZ, -R10, RZ ;
        /*1360*/                   IADD3 R10, P5, PT, RZ, -R9, RZ ;
        /*1370*/                   IMAD R11, R17, R6, R11 ;
        /*1380*/                   IMAD.HI.U32 R14, R15, R19, RZ ;
        /*1390*/                   IMAD.X R16, RZ, RZ, ~R11, P0 ;
        /*13a0*/                   IMAD.WIDE.U32 R14, P0, R15, R16, R14 ;
        /*13b0*/                   IMAD R11, R17.reuse, R16, RZ ;
        /*13c0*/                   IMAD.HI.U32 R14, P3, R17, R19, R14 ;
        /*13d0*/                   SEL R15, R10, R9, !P2 ;
        /*13e0*/                   IMAD.HI.U32 R16, R17, R16, RZ ;
        /*13f0*/                   IADD3 R9, P4, PT, R11, R14, RZ ;
        /*1400*/                   IMAD.X R14, RZ, RZ, ~R3, P5 ;
        /*1410*/                   IMAD.HI.U32 R10, R9, R15, RZ ;
        /*1420*/                   SEL R14, R14, R3, !P2 ;
        /*1430*/                   IMAD.X R17, R16, 0x1, R17, P0 ;
        /*1440*/                   IMAD.MOV.U32 R11, RZ, RZ, RZ ;
        /*1450*/                   IADD3.X R17, PT, PT, RZ, RZ, R17, P4, P3 ;
        /*1460*/                   IMAD.WIDE.U32 R10, R9, R14, R10 ;
        /*1470*/                   IMAD R16, R17.reuse, R14, RZ ;
        /*1480*/                   IMAD.HI.U32 R9, P0, R17, R15, R10 ;
        /*1490*/                   IMAD.HI.U32 R3, R17, R14, RZ ;
        /*14a0*/                   IADD3 R9, P3, PT, R16, R9, RZ ;
        /*14b0*/                   IMAD.X R3, RZ, RZ, R3, P0 ;
        /*14c0*/                   IMAD.WIDE.U32 R10, R9, R6, RZ ;
        /*14d0*/                   IMAD.X R3, RZ, RZ, R3, P3 ;
        /*14e0*/                   IADD3 R15, P3, PT, -R10, R15, RZ ;
        /*14f0*/                   IMAD R9, R9, R7, R11 ;
        /*1500*/                   ISETP.GE.U32.AND P0, PT, R15, R6.reuse, PT ;
        /*1510*/                   IMAD R3, R3, R6, R9 ;
        /*1520*/                   IMAD.X R3, R14, 0x1, ~R3, P3 ;
        /*1530*/                   IADD3 R9, P3, PT, R15, -R6, RZ ;
        /*1540*/                   ISETP.GE.U32.AND.EX P0, PT, R3.reuse, R7, PT, P0 ;
        /*1550*/                   IMAD.X R11, R3, 0x1, ~R7, P3 ;
        /*1560*/                   SEL R9, R9, R15, P0 ;
        /*1570*/                   SEL R11, R11, R3, P0 ;
        /*1580*/                   ISETP.GE.U32.AND P0, PT, R9.reuse, R6.reuse, PT ;
        /*1590*/                   IADD3 R3, P3, PT, R9, -R6, RZ ;
        /*15a0*/                   ISETP.GE.U32.AND.EX P0, PT, R11, R7, PT, P0 ;
        /*15b0*/                   IMAD.X R6, R11, 0x1, ~R7, P3 ;
        /*15c0*/                   SEL R7, R3, R9, P0 ;
        /*15d0*/                   IMAD.MOV.U32 R9, RZ, RZ, 0x0 ;
        /*15e0*/                   SEL R3, R6, R11, P0 ;
        /*15f0*/                   IADD3 R6, P3, PT, RZ, -R7.reuse, RZ ;
        /*1600*/                   ISETP.NE.U32.AND P0, PT, R4, RZ, PT ;
        /*1610*/                   SEL R7, R6, R7, !P2 ;
        /*1620*/                   IMAD.X R10, RZ, RZ, ~R3, P3 ;
        /*1630*/                   ISETP.NE.AND.EX P0, PT, R5, RZ, PT, P0 ;
        /*1640*/                   SEL R3, R10, R3, !P2 ;
        /*1650*/                   SEL R7, R7, 0xffffffff, P0 ;
        /*1660*/                   SEL R3, R3, 0xffffffff, P0 ;
        /*1670*/                   RET.REL.NODEC R8 `(_ple_ngram_ids_kernel) ;
.L_x_21:
        /*1680*/                   BRA `(.L_x_21);
        /*1690*/                   NOP;
        /*16a0*/                   NOP;
        /*16b0*/                   NOP;
        /*16c0*/                   NOP;
        /*16d0*/                   NOP;
        /*16e0*/                   NOP;
        /*16f0*/                   NOP;
        /*1700*/                   NOP;
        /*1710*/                   NOP;
        /*1720*/                   NOP;
        /*1730*/                   NOP;
        /*1740*/                   NOP;
        /*1750*/                   NOP;
        /*1760*/                   NOP;
        /*1770*/                   NOP;
.L_x_22:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
