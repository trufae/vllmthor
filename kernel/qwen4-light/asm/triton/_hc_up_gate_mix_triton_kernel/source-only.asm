// Triton AOT example for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/hc.py
// PTX ptx/triton/_hc_up_gate_mix_triton_kernel/source-only.ptx
// PTX SHA-256 57c4d835a92f108d27f130d24297b81ae2baa6e0629c33d35dbb160a049159bb
// Resources are 125 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Map CTA to grouped M/feature tiles and accumulate an up GEMM from BF16 low-rank activations and four stream weight blocks. Round the gate to BF16 before the sigmoid, rearrange matching stream features, then reduce four gated values and write the mixed output.
//
// Source phases
//   L275  Map stream-major gate weights into matching 32-feature groups.
//   L279  Accumulate a masked 64-row BF16 projection over the rank in chunks of 32.
//   L296  Round the projected gate to the output dtype before applying sigmoid.
//   L310  Rearrange gate/X fragments and accumulate the four streams in defined order.
//   L312  Store only live token rows. On a skinny batch the dot still uses the tile shape.
//   L304  Move the gate and activation fragments through shared memory to group matching stream features. The two layout-conversion lines account for 35 static CTA-barrier instructions.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._hc_up_gate_mix_triton_kernel --------------------------
	.section	.text._hc_up_gate_mix_triton_kernel,"ax",@progbits
	.align	128
        .global         _hc_up_gate_mix_triton_kernel
        .type           _hc_up_gate_mix_triton_kernel,@function
        .size           _hc_up_gate_mix_triton_kernel,(.L_x_19 - _hc_up_gate_mix_triton_kernel)
        .other          _hc_up_gate_mix_triton_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_hc_up_gate_mix_triton_kernel:
.text._hc_up_gate_mix_triton_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R84, SR_TID.X ;
        /*0020*/                   ISETP.GE.U32.AND P1, PT, R84, 0x20, PT ;
        /*0030*/               @P1 BRA `(.L_x_0) ;
        /*0040*/                   S2UR UR6, SR_CgaCtaId ;
        /*0050*/                   UMOV UR4, 0xc0 ;
        /*0060*/                   NOP ;
        /*0070*/                   ULEA UR5, UR6, UR4, 0x18 ;
        /*0080*/                   UMOV UR4, 0x400 ;
        /*0090*/                   ULEA UR4, UR6, UR4, 0x18 ;
        /*00a0*/                   LDS.U8 R0, [UR5+0x1c] ;
        /*00b0*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;
        /*00c0*/               @P0 BRA `(.L_x_1) ;
        /*00d0*/                   ELECT P0, URZ, PT ;
        /*00e0*/              @!P0 BRA `(.L_x_2) ;
        /*00f0*/                   UMOV UR6, 0x4 ;
        /*0100*/                   HFMA2 R3, -RZ, RZ, 0, 8.94069671630859375e-07 ;
        /*0110*/                   MOV R5, 0x1 ;
        /*0120*/                   DEPBAR.LE SB1, 0x36 ;
        /*0130*/                   UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6 ;
        /*0140*/                   IMAD.U32 R0, RZ, RZ, UR6 ;
        /*0150*/                   BRA.U UP0, `(.L_x_3) ;
.L_x_4:
        /*0160*/                   NANOSLEEP 0x64 ;
        /*0170*/                   UMOV UR6, 0x4 ;
        /*0180*/                   DEPBAR.LE SB1, 0x36 ;
        /*0190*/                   UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6 ;
        /*01a0*/                   MOV R0, UR6 ;
        /*01b0*/                   BRA.U !UP0, `(.L_x_4) ;
.L_x_3:
        /*01c0*/                   SHF.L.U32 R2, R3, R0.reuse, RZ ;
        /*01d0*/                   SHF.L.U32 R3, R5, R0, RZ ;
        /*01e0*/                   SHF.L.U32 R0, R0, 0x5, RZ ;
        /*01f0*/                   ATOMS.OR RZ, [UR5+0x14], R2 ;
        /*0200*/                   ATOMS.OR RZ, [UR5+0x18], R3 ;
        /*0210*/                   STS [UR4], R0 ;
        /*0220*/                   BRA `(.L_x_2) ;
.L_x_1:
        /*0230*/                   IMAD.MOV.U32 R0, RZ, RZ, -0x1 ;
        /*0240*/                   MOV R2, 0x270 ;
        /*0250*/                   STS [UR4], R0 ;
        /*0260*/                   CALL.REL.NOINC `($__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc) ;
.L_x_2:
        /*0270*/                   WARPSYNC.ALL ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 264
        /*0280*/                   S2R R7, SR_CTAID.X ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0290*/                   LDC R8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*02a0*/                   UMOV UR4, 0x400 ;
        /*02b0*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02c0*/                   IADD3 R0, PT, PT, R8, 0x3f, RZ ;
        /*02d0*/                   SHF.R.S32.HI R3, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 267
        /*02e0*/                   SHF.R.U32.HI R2, RZ, 0x6, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*02f0*/                   ULEA UR18, UR5, UR4, 0x18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0300*/                   LEA.HI R3, R3, R0, RZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 267
        /*0310*/                   LOP3.LUT R4, R2, 0x1fffff8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 269
        /*0320*/                   LOP3.LUT R5, R7, 0x1ff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 268
        /*0330*/                   LEA.HI.SX32 R3, R3, -R4, 0x1a ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*0340*/                   IMNMX R0, R3, 0x8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 271
        /*0350*/                   IABS R9, R0 ;
        /*0360*/                   I2F.RP R6, R9 ;
        /*0370*/                   MUFU.RCP R6, R6 ;
        /*0380*/                   IADD3 R2, PT, PT, R6, 0xffffffe, RZ ;
        /*0390*/                   IABS R6, R5 ;
        /*03a0*/                   F2I.FTZ.U32.TRUNC.NTZ R3, R2 ;
        /*03b0*/                   HFMA2 R2, -RZ, RZ, 0, 0 ;
        /*03c0*/                   IADD3 R10, PT, PT, RZ, -R3, RZ ;
        /*03d0*/                   IMAD R11, R10, R9, RZ ;
        /*03e0*/                   IABS R10, R0 ;
        /*03f0*/                   IMAD.HI.U32 R3, R3, R11, R2 ;
        /*0400*/                   IMAD.MOV R2, RZ, RZ, -R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*0410*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 271
        /*0420*/                   IMAD.HI.U32 R3, R3, R6, RZ ;
        /*0430*/                   IMAD R2, R3, R2, R6 ;
        /*0440*/                   ISETP.GT.U32.AND P2, PT, R9, R2, PT ;
        /*0450*/              @!P2 IADD3 R2, PT, PT, R2, -R9.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*0460*/                   LDS R10, [UR18] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 271
        /*0470*/              @!P2 IADD3 R3, PT, PT, R3, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*0480*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 271
        /*0490*/                   ISETP.GE.U32.AND P0, PT, R2, R9, PT ;
        /*04a0*/                   LOP3.LUT R2, R0.reuse, 0x1ff, R7, 0x78, !PT ;
        /*04b0*/                   ISETP.NE.AND P2, PT, R0, RZ, PT ;
        /*04c0*/                   ISETP.GE.AND P3, PT, R2, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*04d0*/                   SHF.R.U32.HI R2, RZ, 0x5, R84 ;
        /*04e0*/                   R2UR UR19, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 271
        /*04f0*/               @P0 IADD3 R3, PT, PT, R3, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*0500*/                   SHF.R.U32.HI R2, RZ, 0x2, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 271
        /*0510*/                   MOV R9, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*0520*/                   SGXT.U32 R2, R2, 0x5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 271
        /*0530*/              @!P3 IMAD.MOV R9, RZ, RZ, -R9 ;
        /*0540*/              @!P2 LOP3.LUT R9, RZ, R0, RZ, 0x33, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*0550*/               @P1 BRA `(.L_x_5) ;
        /*0560*/                   ELECT P0, URZ, PT ;
        /*0570*/                   MOV R3, 0x1 ;
        /*0580*/                   UMOV UR4, 0xc0 ;
        /*0590*/                   UVIRTCOUNT.DEALLOC.SMPOOL 0x80 ;
        /*05a0*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*05b0*/               @P0 STS.U8 [UR4+0x1c], R3 ;
.L_x_5:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 270
        /*05c0*/                   IADD3 R7, PT, PT, RZ, -R9, RZ ;
	// Accumulate a masked 64-row BF16 projection over the rank in chunks of 32.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*05d0*/                   ELECT P0, URZ, PT ;
        /*05e0*/                   IMAD.SHL.U32 R6, R2, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*05f0*/                   LDCU.128 UR20, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0600*/                   SHF.L.U32 R3, R9, 0xd, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 270
        /*0610*/                   IMAD R5, R0, R7, R5 ;
        /*0620*/                   ISETP.EQ.U32.AND P0, PT, RZ, UR19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*0630*/                   USHF.L.U32 UR4, UR19, 0x15, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0640*/                   LOP3.LUT R20, R3, R6, RZ, 0xfc, !PT ;
        /*0650*/                   LDCU.64 UR24, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 270
        /*0660*/                   IADD3 R5, PT, PT, R4, R5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 277
        /*0670*/                   IMAD.SHL.U32 R4, R84, 0x8, RZ ;
	// Map stream-major gate weights into matching 32-feature groups.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 275
        /*0680*/                   SHF.L.U32 R34, R9, 0x5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*0690*/                   ULOP3.LUT UR4, UR4, 0x600000, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*06a0*/                   SHF.L.U32 R35, R5, 0x6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*06b0*/                   UMOV UR5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 275
        /*06c0*/                   LOP3.LUT R12, R34, R2.reuse, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*06d0*/                   UIADD3 UR10, UPT, UPT, UR18, 0xc000, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*06e0*/                   LOP3.LUT R3, R35.reuse, R2, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*06f0*/                   VOTEU.ANY UP0, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*0700*/                   R2UR UR14, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0710*/                   IMAD.IADD R2, R35, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*0720*/                   LOP3.LUT R0, R3.reuse, 0x20, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*0730*/                   UISETP.NE.U32.AND UP1, UPT, UR19, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 285
        /*0740*/                   ISETP.GE.AND P0, PT, R3, R8.reuse, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0750*/                   UMOV UR16, UR10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 285
        /*0760*/                   ISETP.GE.AND P2, PT, R0, R8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 290
        /*0770*/                   SHF.L.U32 R8, R12.reuse, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0780*/                   LEA R12, P3, R12, UR22, 0x9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 290
        /*0790*/                   IADD3 R10, PT, PT, R8.reuse, 0x80000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*07a0*/                   UIADD3 UR15, UPT, UPT, UR14, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 290
        /*07b0*/                   IADD3 R11, PT, PT, R8, 0x100000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*07c0*/                   @UP0 UIADD3 UR4, UPT, UPT, -UR5, 0x100000, URZ ;
        /*07d0*/                   @UP0 USHF.L.U32 UR5, UR4, 0xb, URZ ;
        /*07e0*/                   @UP0 USHF.L.U32 UR4, UR4, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*07f0*/                   LEA.HI.X.SX32 R13, R8, UR23, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0800*/                   LOP3.LUT R21, R84, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 290
        /*0810*/                   IADD3 R9, PT, PT, R8, 0x180000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0820*/                   LEA R14, P3, R10.reuse, UR22, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0830*/                   IMAD.SHL.U32 R6, R21, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0840*/                   LEA R16, P4, R11, UR22, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*0850*/                   STTM.16dp32bit_t0_t15.x64 tmem[UR15], RZ ;
        /*0860*/                   STTM.16dp32bit_t16_t31.x64 tmem[UR15+0x40], RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0870*/                   LEA R18, P5, R9, UR22, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*0880*/                   FENCE.VIEW.ASYNC.T ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0890*/                   LEA.HI.X.SX32 R15, R10, UR23, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*08a0*/                   FENCE.VIEW.ASYNC.S ;
        /*08b0*/                   @UP0 SYNCS.EXCH.64 URZ, [UR16], UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*08c0*/                   LEA.HI.X.SX32 R17, R11, UR23, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*08d0*/                   LEA R8, P3, R3, UR20, 0x9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*08e0*/                   SHF.L.U32 R93, R84, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*08f0*/                   LEA R10, P4, R0, UR20, 0x9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 277
        /*0900*/                   LOP3.LUT R27, R4, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0910*/                   LEA.HI.X.SX32 R19, R9, UR23, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*0920*/                   LEA.HI.X.SX32 R9, R3, UR21, 0x9, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0930*/                   IMAD.WIDE.U32 R24, R27.reuse, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0940*/                   LOP3.LUT R4, R6, 0x7f0, R93, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0950*/                   @UP0 SYNCS.EXCH.64 URZ, [UR18+0xc008], UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*0960*/                   LEA.HI.X.SX32 R11, R0, UR21, 0x9, P4 ;
        /*0970*/                   IMAD.WIDE.U32 R12, R27, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0980*/                   IADD3 R29, PT, PT, R4, UR18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0990*/                   LOP3.LUT R7, R84, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*09a0*/                   IMAD.WIDE.U32 R22, R27.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*09b0*/                   IADD3 R26, PT, PT, R20.reuse, 0x80000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*09c0*/              @!PT LDS RZ, [RZ] ;
        /*09d0*/              @!PT LDS RZ, [RZ] ;
        /*09e0*/              @!PT LDS RZ, [RZ] ;
        /*09f0*/                   LDGSTS.E.BYPASS.128 [R29+0x8000], desc[UR24][R12.64], !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0a00*/                   IADD3 R28, PT, PT, R20.reuse, 0x100000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0a10*/                   IMAD.WIDE.U32 R14, R27.reuse, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0a20*/                   IADD3 R10, PT, PT, R20, 0x180000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0a30*/                   LDGSTS.E.BYPASS.128 [R29+0x8800], desc[UR24][R22.64], !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0a40*/                   IMAD.WIDE.U32 R16, R27.reuse, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0a50*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*0a60*/                   IMAD.WIDE.U32 R18, R27, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*0a70*/                   LDGSTS.E.BYPASS.128 [R29], desc[UR24][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0a80*/                   IMAD.WIDE.U32 R6, R7, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*0a90*/                   LDGSTS.E.BYPASS.128 [R29+0x800], desc[UR24][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0aa0*/                   IMAD.WIDE R4, R20, 0x2, RZ ;
        /*0ab0*/                   IADD3 R20, PT, PT, R2, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*0ac0*/                   LDGSTS.E.BYPASS.128 [R29+0x1000], desc[UR24][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0ad0*/                   IMAD.WIDE R8, R26, 0x2, RZ ;
        /*0ae0*/                   LOP3.LUT R32, R6, R4, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*0af0*/                   LDGSTS.E.BYPASS.128 [R29+0x1800], desc[UR24][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0b00*/                   LOP3.LUT R33, R7.reuse, R5, RZ, 0xfc, !PT ;
        /*0b10*/                   IMAD.WIDE R4, R28, 0x2, RZ ;
        /*0b20*/                   LOP3.LUT R30, R6, R8, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*0b30*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0b40*/                   LOP3.LUT R31, R7.reuse, R9, RZ, 0xfc, !PT ;
        /*0b50*/                   IMAD.WIDE R8, R10, 0x2, RZ ;
        /*0b60*/                   LOP3.LUT R26, R6, R4, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0b70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0b80*/                   LOP3.LUT R28, R7, R5, RZ, 0xfc, !PT ;
        /*0b90*/                   IMAD.WIDE R10, R2, 0x200, RZ ;
        /*0ba0*/                   LOP3.LUT R8, R6, R8, RZ, 0xfc, !PT ;
        /*0bb0*/                   LOP3.LUT R9, R7, R9, RZ, 0xfc, !PT ;
        /*0bc0*/                   IMAD.WIDE R4, R20, 0x200, RZ ;
        /*0bd0*/                   LOP3.LUT R2, R10, R6.reuse, RZ, 0xfc, !PT ;
        /*0be0*/                   LOP3.LUT R10, R11, R7.reuse, RZ, 0xfc, !PT ;
        /*0bf0*/                   LOP3.LUT R6, R4, R6, RZ, 0xfc, !PT ;
        /*0c00*/                   LOP3.LUT R7, R5, R7, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0c10*/              @!PT LDS RZ, [RZ] ;
        /*0c20*/              @!PT LDS RZ, [RZ] ;
        /*0c30*/              @!PT LDS RZ, [RZ] ;
        /*0c40*/                   LDGSTS.E.BYPASS.128 [R29+0x9000], desc[UR24][R12.64+0x40], !P0 ;
        /*0c50*/                   LDGSTS.E.BYPASS.128 [R29+0x9800], desc[UR24][R22.64+0x40], !P2 ;
        /*0c60*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*0c70*/                   LDGSTS.E.BYPASS.128 [R29+0x2000], desc[UR24][R24.64+0x40] ;
        /*0c80*/                   LDGSTS.E.BYPASS.128 [R29+0x2800], desc[UR24][R14.64+0x40] ;
        /*0c90*/                   LDGSTS.E.BYPASS.128 [R29+0x3000], desc[UR24][R16.64+0x40] ;
        /*0ca0*/                   LDGSTS.E.BYPASS.128 [R29+0x3800], desc[UR24][R18.64+0x40] ;
        /*0cb0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0cc0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0cd0*/              @!PT LDS RZ, [RZ] ;
        /*0ce0*/              @!PT LDS RZ, [RZ] ;
        /*0cf0*/              @!PT LDS RZ, [RZ] ;
        /*0d00*/                   LDGSTS.E.BYPASS.128 [R29+0xa000], desc[UR24][R12.64+0x80], !P0 ;
        /*0d10*/                   LDGSTS.E.BYPASS.128 [R29+0xa800], desc[UR24][R22.64+0x80], !P2 ;
        /*0d20*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*0d30*/                   LDGSTS.E.BYPASS.128 [R29+0x4000], desc[UR24][R24.64+0x80] ;
        /*0d40*/                   LDGSTS.E.BYPASS.128 [R29+0x4800], desc[UR24][R14.64+0x80] ;
        /*0d50*/                   LDGSTS.E.BYPASS.128 [R29+0x5000], desc[UR24][R16.64+0x80] ;
        /*0d60*/                   LDGSTS.E.BYPASS.128 [R29+0x5800], desc[UR24][R18.64+0x80] ;
        /*0d70*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0d80*/                   DEPBAR.LE SB0, 0x4 ;
        /*0d90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*0da0*/              @!PT LDS RZ, [RZ] ;
        /*0db0*/              @!PT LDS RZ, [RZ] ;
        /*0dc0*/              @!PT LDS RZ, [RZ] ;
        /*0dd0*/              @!PT LDS RZ, [RZ] ;
        /*0de0*/                   MEMBAR.ALL.CTA ;
        /*0df0*/                   FENCE.VIEW.ASYNC.S ;
        /*0e00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0e10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0e20*/                   BRA.U UP1, `(.L_x_6) ;
        /*0e30*/                   UIADD3 UR4, UPT, UPT, UR18, 0x8000, URZ ;
        /*0e40*/                   USHF.R.U32.HI UR6, URZ, 0x4, UR18 ;
        /*0e50*/                   USHF.R.U32.HI UR4, URZ, 0x4, UR4 ;
        /*0e60*/                   USGXT.U32 UR6, UR6, 0xf ;
        /*0e70*/                   USGXT.U32 UR4, UR4, 0xf ;
        /*0e80*/                   UMOV UR8, 0xfffffffe ;
        /*0e90*/                   UMOV UR9, 0x7fffbfdf ;
        /*0ea0*/                   UMOV UR7, URZ ;
        /*0eb0*/                   UMOV UR5, URZ ;
        /*0ec0*/                   UIADD3.64 UR12, UPT, UPT, UR6, -UR8, URZ ;
        /*0ed0*/                   UIADD3.64 UR8, UPT, UPT, UR4, -UR8, URZ ;
        /*0ee0*/                   UMOV UR26, 0x0 ;
        /*0ef0*/                   UMOV UR27, 0x4200490 ;
        /*0f00*/                   UMOV UR7, 0x80004020 ;
        /*0f10*/                   UMOV UR5, 0x80004020 ;
        /*0f20*/                   UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR14], tmem[UR26], idesc[UR27], !UPT ;
        /*0f30*/                   UTCHMMA gdesc[UR8], gdesc[UR12], tmem[UR14], tmem[UR26], idesc[UR27], UPT ;
        /*0f40*/                   UTCBAR [UR10], URZ ;
        /*0f50*/                   NOP ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*0f60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0f70*/                   IADD3 R5, P3, PT, R32, UR22, RZ ;
        /*0f80*/                   IMAD.MOV.U32 R36, RZ, RZ, RZ ;
        /*0f90*/                   IADD3 R4, P4, PT, R30, UR22, RZ ;
        /*0fa0*/                   IADD3 R30, P6, PT, R5, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 285
        /*0fb0*/                   LDCU UR30, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0fc0*/                   IADD3.X R33, PT, PT, RZ, UR23, R33, P6, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*0fd0*/                   UMOV UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*0fe0*/                   UMOV UR9, 0x1 ;
        /*0ff0*/                   UMOV UR7, URZ ;
        /*1000*/                   UMOV UR8, URZ ;
        /*1010*/                   UMOV UR5, URZ ;
        /*1020*/                   UMOV UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1030*/              @!PT LDS RZ, [RZ] ;
        /*1040*/              @!PT LDS RZ, [RZ] ;
        /*1050*/              @!PT LDS RZ, [RZ] ;
        /*1060*/                   LDGSTS.E.BYPASS.128 [R29+0xb000], desc[UR24][R12.64+0xc0], !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1070*/                   IADD3 R5, P0, PT, R26, UR22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1080*/                   LDGSTS.E.BYPASS.128 [R29+0xb800], desc[UR24][R22.64+0xc0], !P2 ;
        /*1090*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*10a0*/                   LDGSTS.E.BYPASS.128 [R29+0x6000], desc[UR24][R24.64+0xc0] ;
        /*10b0*/                   LDGSTS.E.BYPASS.128 [R29+0x6800], desc[UR24][R14.64+0xc0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*10c0*/                   IADD3 R22, P5, PT, R4, 0x100, RZ ;
        /*10d0*/                   IADD3 R23, P3, PT, R5, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*10e0*/                   LDGSTS.E.BYPASS.128 [R29+0x7000], desc[UR24][R16.64+0xc0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*10f0*/                   IADD3.X R31, PT, PT, RZ, UR23, R31, P5, P4 ;
        /*1100*/                   IADD3 R4, P2, PT, R8, UR22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*1110*/                   LDGSTS.E.BYPASS.128 [R29+0x7800], desc[UR24][R18.64+0xc0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1120*/                   IADD3 R2, P5, PT, R2, UR20, RZ ;
        /*1130*/                   IADD3 R5, P4, PT, R6, UR20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*1140*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1150*/                   IADD3.X R28, PT, PT, RZ, UR23, R28, P3, P0 ;
        /*1160*/                   IADD3 R24, P6, PT, R4, 0x100, RZ ;
        /*1170*/                   IADD3 R26, P3, PT, R2, 0x100, RZ ;
        /*1180*/                   HFMA2 R2, -RZ, RZ, 0, 1.78813934326171875e-07 ;
        /*1190*/                   IADD3.X R25, PT, PT, RZ, UR23, R9, P6, P2 ;
        /*11a0*/                   IADD3 R18, P0, PT, R5, 0x100, RZ ;
        /*11b0*/                   IADD3.X R32, PT, PT, RZ, UR21, R10, P3, P5 ;
        /*11c0*/                   IADD3.X R20, PT, PT, RZ, UR21, R7, P0, P4 ;
        /*11d0*/                   MOV R16, RZ ;
.L_x_9:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*11e0*/                   DEPBAR.LE SB0, 0x4 ;
        /*11f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1200*/                   UIADD3 UR5, UPT, UPT, UR5, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*1210*/                   MOV R4, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1220*/                   ULEA UR20, UR9, UR18, 0x3 ;
        /*1230*/                   UISETP.GT.AND UP0, UPT, UR5, 0x3, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*1240*/                   SHF.L.U32 R4, R4, 0x1f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1250*/                   UIADD3 UR17, UPT, UPT, UR20, 0xc000, URZ ;
        /*1260*/                   USEL UR5, UR5, URZ, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*1270*/              @!PT LDS RZ, [RZ] ;
        /*1280*/              @!PT LDS RZ, [RZ] ;
        /*1290*/              @!PT LDS RZ, [RZ] ;
        /*12a0*/              @!PT LDS RZ, [RZ] ;
        /*12b0*/                   MEMBAR.ALL.CTA ;
        /*12c0*/                   FENCE.VIEW.ASYNC.S ;
        /*12d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*12e0*/                   BRA.U UP1, `(.L_x_7) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*12f0*/                   ULEA UR10, UR5, UR18, 0xc ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*1300*/                   ULEA UR4, UR5, UR18, 0xd ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1310*/                   UIADD3 UR10, UPT, UPT, UR10, 0x8000, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*1320*/                   USHF.R.U32.HI UR4, URZ, 0x4, UR4 ;
        /*1330*/                   USHF.R.U32.HI UR10, URZ, 0x4, UR10 ;
        /*1340*/                   USGXT.U32 UR12, UR4, 0xf ;
        /*1350*/                   USGXT.U32 UR10, UR10, 0xf ;
        /*1360*/                   UIADD3 UR26, UP2, UPT, UR12, 0x2, URZ ;
        /*1370*/                   UIADD3 UR22, UP0, UPT, UR10, 0x2, URZ ;
        /*1380*/                   UMOV UR4, URZ ;
        /*1390*/                   UMOV UR28, 0x0 ;
        /*13a0*/                   UIADD3.X UR27, UPT, UPT, UR4, -0x7fffbfe0, URZ, UP2, !UPT ;
        /*13b0*/                   UIADD3.X UR23, UPT, UPT, UR4, -0x7fffbfe0, URZ, UP0, !UPT ;
        /*13c0*/                   UMOV UR29, 0x4200490 ;
        /*13d0*/                   UMOV UR13, 0x80004020 ;
        /*13e0*/                   UMOV UR11, 0x80004020 ;
        /*13f0*/                   UTCHMMA gdesc[UR10], gdesc[UR12], tmem[UR14], tmem[UR28], idesc[UR29], UPT ;
        /*1400*/                   UTCHMMA gdesc[UR22], gdesc[UR26], tmem[UR14], tmem[UR28], idesc[UR29], UPT ;
        /*1410*/                   UTCBAR [UR17], URZ ;
        /*1420*/                   NOP ;
.L_x_7:
        /*1430*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1440*/                   ISETP.GE.U32.AND P0, PT, R16, 0x4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 285
        /*1450*/                   ISETP.GE.AND P2, PT, R0, UR30, PT ;
        /*1460*/                   ISETP.GE.AND P3, PT, R3, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1470*/                   ISETP.GE.U32.AND.EX P0, PT, R36, RZ, PT, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*1480*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P4, [UR16], R4 ;
        /*1490*/              @!P4 BRA `(.L_x_8) ;
.L_x_14:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*14a0*/                   SEL R4, RZ, 0x10, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*14b0*/                   UIADD3 UR9, UPT, UPT, UR9, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*14c0*/                   IADD3 R2, PT, PT, R2, 0x1, RZ ;
        /*14d0*/                   UMOV UR16, UR17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*14e0*/                   SEL R5, R4, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*14f0*/                   UISETP.GT.AND UP2, UPT, UR9, 0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1500*/                   ISETP.GT.AND P4, PT, R2, 0x3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1510*/                   ISETP.NE.U32.AND P6, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*1520*/                   USEL UR4, URZ, 0x1, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1530*/                   SEL R5, R4, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*1540*/                   USEL UR9, UR9, URZ, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*1550*/                   IADD3 R4, P5, PT, R26, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*1560*/                   ULOP3.LUT UR10, UR6, UR4, URZ, 0x3c, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1570*/                   SEL R2, R2, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1580*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1590*/                   UMOV UR4, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 282
        /*15a0*/                   IADD3.X R5, PT, PT, R32, UR8, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*15b0*/                   LEA R17, R2, R29, 0xc ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*15c0*/                   UMOV UR6, UR10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*15d0*/                   IADD3 R6, P5, PT, R18, UR7, RZ ;
        /*15e0*/              @!PT LDS RZ, [RZ] ;
        /*15f0*/              @!PT LDS RZ, [RZ] ;
        /*1600*/              @!PT LDS RZ, [RZ] ;
        /*1610*/                   LDGSTS.E.BYPASS.128 [R17+0x8000], desc[UR24][R4.64], P6 ;
        /*1620*/                   IADD3.X R7, PT, PT, R20, UR8, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*1630*/                   IMAD R19, R2, 0x1000, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*1640*/                   IADD3 R8, P6, PT, R30, UR7, RZ ;
        /*1650*/                   IADD3 R10, P5, PT, R22, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1660*/                   LDGSTS.E.BYPASS.128 [R17+0x8800], desc[UR24][R6.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*1670*/                   IADD3.X R9, PT, PT, R33, UR8, RZ, P6, !PT ;
        /*1680*/                   IADD3 R12, P4, PT, R23, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 281
        /*1690*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*16a0*/                   IADD3 R14, P6, PT, R24, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*16b0*/                   UIADD3 UR7, UP0, UPT, UR7, 0x40, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*16c0*/                   IADD3.X R11, PT, PT, R31, UR8, RZ, P5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*16d0*/                   LDGSTS.E.BYPASS.128 [R19], desc[UR24][R8.64], !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 289
        /*16e0*/                   IADD3.X R13, PT, PT, R28, UR8, RZ, P4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*16f0*/                   IADD3.X R15, PT, PT, R25, UR8, RZ, P6, !PT ;
        /*1700*/                   LDGSTS.E.BYPASS.128 [R19+0x800], desc[UR24][R10.64], !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1710*/                   UIADD3.X UR8, UPT, UPT, URZ, UR8, URZ, UP0, !UPT ;
        /*1720*/                   UISETP.NE.U32.AND UP0, UPT, UR7, 0x1c0, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*1730*/                   LDGSTS.E.BYPASS.128 [R19+0x1000], desc[UR24][R12.64], !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1740*/                   UISETP.NE.U32.AND.EX UP0, UPT, UR8, URZ, UPT, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*1750*/                   LDGSTS.E.BYPASS.128 [R19+0x1800], desc[UR24][R14.64], !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1760*/                   IADD3 R16, P0, PT, R16, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 288
        /*1770*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1780*/                   IADD3.X R36, PT, PT, RZ, R36, RZ, P0, !PT ;
        /*1790*/                   BRA.U UP0, `(.L_x_9) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*17a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*17b0*/                   HFMA2 R5, -RZ, RZ, 0, 5.9604644775390625e-08 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*17c0*/                   SHF.R.U32.HI R4, RZ, 0x4, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 275
        /*17d0*/                   LOP3.LUT R2, R34, R27, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*17e0*/                   SGXT.U32 R4, R4, 0x3 ;
        /*17f0*/                   LOP3.LUT R20, R4, R35, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*1800*/                   SHF.L.U32 R5, R5, 0x1f, RZ ;
        /*1810*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR20+0xc000], R5 ;
        /*1820*/              @!P0 BRA `(.L_x_10) ;
.L_x_15:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1830*/                   LDCU.64 UR4, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 276
        /*1840*/                   IMAD.SHL.U32 R5, R84, 0x200, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*1850*/                   LOP3.LUT R25, R20, 0x8, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1860*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 276
        /*1870*/                   LOP3.LUT R23, R5, 0x1800, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1880*/                   CS2R R12, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*1890*/                   LOP3.LUT R27, R20.reuse, 0x10, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*18a0*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*18b0*/                   LOP3.LUT R29, R20.reuse, 0x18, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*18c0*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 276
        /*18d0*/                   IADD3 R39, PT, PT, R23, R2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*18e0*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*18f0*/                   ISETP.GE.AND P4, PT, R25.reuse, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1900*/                   CS2R R8, SRZ ;
        /*1910*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1920*/                   LEA R22, P5, R20, UR4, 0xe ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1930*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1940*/                   LEA R24, P0, R25, UR4, 0xe ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1950*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1960*/                   LEA R26, P6, R27, UR4, 0xe ;
        /*1970*/                   LEA.HI.X.SX32 R23, R20, UR5, 0xe, P5 ;
        /*1980*/                   LEA R28, P5, R29, UR4, 0xe ;
        /*1990*/                   LEA.HI.X.SX32 R25, R25, UR5, 0xe, P0 ;
        /*19a0*/                   IMAD.WIDE R30, R39, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*19b0*/                   ISETP.GE.AND P0, PT, R27.reuse, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*19c0*/                   LEA.HI.X.SX32 R27, R27, UR5, 0xe, P6 ;
        /*19d0*/                   IMAD.WIDE R32, R39, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*19e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*19f0*/                   ISETP.GE.AND P6, PT, R29, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1a00*/                   LEA.HI.X.SX32 R29, R29, UR5, 0xe, P5 ;
        /*1a10*/                   IMAD.WIDE R34, R39, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*1a20*/                   ISETP.GE.AND P5, PT, R20, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1a30*/                   IMAD.WIDE R36, R39, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1a40*/              @!P5 LDG.E.128 R12, desc[UR24][R30.64] ;
        /*1a50*/              @!P4 LDG.E.128 R16, desc[UR24][R32.64] ;
        /*1a60*/              @!P0 LDG.E.128 R8, desc[UR24][R34.64] ;
        /*1a70*/              @!P6 LDG.E.128 R4, desc[UR24][R36.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*1a80*/                   LOP3.LUT R23, R20.reuse, 0x20, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1a90*/                   CS2R R96, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*1aa0*/                   LOP3.LUT R27, R20.reuse, 0x28, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1ab0*/                   CS2R R98, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*1ac0*/                   LOP3.LUT R38, R20.reuse, 0x38, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1ad0*/                   CS2R R100, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1ae0*/                   LEA R22, P5, R23.reuse, UR4, 0xe ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1af0*/                   CS2R R102, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*1b00*/                   LOP3.LUT R20, R20, 0x30, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1b10*/                   CS2R R104, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*1b20*/                   ISETP.GE.AND P0, PT, R23, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1b30*/                   CS2R R106, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1b40*/                   LEA R24, P6, R27, UR4, 0xe ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1b50*/                   CS2R R108, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1b60*/                   LEA.HI.X.SX32 R23, R23, UR5, 0xe, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1b70*/                   CS2R R110, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1b80*/                   LEA R26, P4, R20, UR4, 0xe ;
        /*1b90*/                   LEA R28, P5, R38, UR4, 0xe ;
        /*1ba0*/                   IMAD.WIDE R22, R39, 0x2, R22 ;
        /*1bb0*/                   LEA.HI.X.SX32 R25, R27.reuse, UR5, 0xe, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*1bc0*/                   ISETP.GE.AND P6, PT, R27, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1bd0*/                   LEA.HI.X.SX32 R27, R20, UR5, 0xe, P4 ;
        /*1be0*/                   IMAD.WIDE R24, R39.reuse, 0x2, R24 ;
        /*1bf0*/                   LEA.HI.X.SX32 R29, R38, UR5, 0xe, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1c00*/              @!P0 LDG.E.128 R96, desc[UR24][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*1c10*/                   ISETP.GE.AND P4, PT, R20, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1c20*/                   IMAD.WIDE R26, R39.reuse, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 299
        /*1c30*/                   ISETP.GE.AND P5, PT, R38, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 313
        /*1c40*/                   LDCU.64 UR4, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 298
        /*1c50*/                   IMAD.WIDE R28, R39, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 300
        /*1c60*/              @!P6 LDG.E.128 R100, desc[UR24][R24.64] ;
        /*1c70*/              @!P4 LDG.E.128 R104, desc[UR24][R26.64] ;
        /*1c80*/              @!P5 LDG.E.128 R108, desc[UR24][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1c90*/                   ELECT P0, URZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*1ca0*/                   LOP3.LUT R94, R93, 0x70, RZ, 0xc0, !PT ;
        /*1cb0*/                   ISETP.EQ.U32.AND P0, PT, RZ, UR19, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 273
        /*1cc0*/                   LOP3.LUT R20, R84, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*1cd0*/                   IMAD R21, R21, 0x100, R94 ;
        /*1ce0*/                   SHF.L.U32 R20, R20, 0x2, RZ ;
        /*1cf0*/                   LOP3.LUT R88, R21, R20, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1d00*/               @P0 SYNCS.CCTL.IV [UR18+0xc000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*1d10*/                   SHF.R.S32.HI R30, RZ, 0x2, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 279
        /*1d20*/               @P0 SYNCS.CCTL.IV [UR18+0xc008] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*1d30*/                   SGXT R30, R30, 0x1 ;
        /*1d40*/                   LOP3.LUT R30, R30, 0x1040, RZ, 0xc0, !PT ;
        /*1d50*/                   LOP3.LUT R86, R30, 0x7b0, R93, 0xf8, !PT ;
        /*1d60*/                   LOP3.LUT R85, R86, 0x40, RZ, 0x3c, !PT ;
        /*1d70*/                   STS.128 [R88+UR18], R12 ;
        /*1d80*/                   STS.128 [R88+UR18+0x200], R16 ;
        /*1d90*/                   STS.128 [R88+UR18+0x400], R8 ;
        /*1da0*/                   STS.128 [R88+UR18+0x600], R4 ;
        /*1db0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1dc0*/                   LDS.128 R76, [R86+UR18] ;
        /*1dd0*/                   LDS.128 R72, [R86+UR18+0x800] ;
        /*1de0*/                   LDS.128 R68, [R85+UR18] ;
        /*1df0*/                   LDS.128 R80, [R85+UR18+0x800] ;
        /*1e00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1e10*/                   STS.128 [R88+UR18], R96 ;
        /*1e20*/                   STS.128 [R88+UR18+0x200], R100 ;
        /*1e30*/                   STS.128 [R88+UR18+0x400], R104 ;
        /*1e40*/                   STS.128 [R88+UR18+0x600], R108 ;
        /*1e50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*1e60*/                   LDTM.16dp32bit_t0_t15.x64 R4, tmem[UR15] ;
        /*1e70*/                   LDTM.16dp32bit_t16_t31.x64 R4, tmem[UR15+0x40] ;
	// Round the projected gate to the output dtype before applying sigmoid.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*1e80*/                   F2F.BF16.F32 R5, R5 ;
        /*1e90*/                   F2F.BF16.F32 R4, R4 ;
        /*1ea0*/                   F2F.BF16.F32 R7, R7 ;
        /*1eb0*/                   F2F.BF16.F32 R6, R6 ;
        /*1ec0*/                   F2F.BF16.F32 R89, R46 ;
        /*1ed0*/                   SHF.L.U32 R46, R5, 0x10, RZ ;
        /*1ee0*/                   F2F.BF16.F32 R92, R60 ;
        /*1ef0*/                   F2F.BF16.F32 R91, R59 ;
        /*1f00*/                   SHF.L.U32 R60, R4, 0x10, RZ ;
        /*1f10*/                   SHF.L.U32 R4, R7, 0x10, RZ ;
        /*1f20*/                   F2F.BF16.F32 R59, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1f30*/                   FMUL R4, R4, -1.4426950216293334961 ;
        /*1f40*/                   FMUL R60, R60, -1.4426950216293334961 ;
        /*1f50*/                   FMUL R16, R46, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*1f60*/                   IMAD.U32 R5, R6, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1f70*/                   FSETP.GEU.AND P6, PT, R16, -126, PT ;
        /*1f80*/                   FSETP.GEU.AND P4, PT, R4, -126, PT ;
        /*1f90*/                   FSETP.GEU.AND P5, PT, R60, -126, PT ;
        /*1fa0*/                   FMUL R6, R5, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*1fb0*/                   F2F.BF16.F32 R9, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1fc0*/                   FSETP.GEU.AND P0, PT, R6, -126, PT ;
        /*1fd0*/              @!P6 FMUL R16, R16, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*1fe0*/                   F2F.BF16.F32 R8, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*1ff0*/              @!P4 FMUL R4, R4, 0.5 ;
        /*2000*/              @!P5 FMUL R60, R60, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2010*/                   F2F.BF16.F32 R11, R11 ;
        /*2020*/                   IMAD.U32 R9, R9, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2030*/              @!P0 FMUL R6, R6, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2040*/                   F2F.BF16.F32 R10, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2050*/                   MUFU.EX2 R16, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2060*/                   F2F.BF16.F32 R88, R54 ;
        /*2070*/                   SHF.L.U32 R8, R8, 0x10, RZ ;
        /*2080*/                   F2F.BF16.F32 R54, R18 ;
        /*2090*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*20a0*/                   FMUL R7, R9, -1.4426950216293334961 ;
        /*20b0*/                   MUFU.EX2 R4, R4 ;
        /*20c0*/                   MUFU.EX2 R18, R60 ;
        /*20d0*/                   FMUL R8, R8, -1.4426950216293334961 ;
        /*20e0*/                   MUFU.EX2 R5, R6 ;
        /*20f0*/              @!P6 FMUL R16, R16, R16 ;
        /*2100*/                   FMUL R9, R11, -1.4426950216293334961 ;
        /*2110*/                   FSETP.GEU.AND P6, PT, R7, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2120*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2130*/              @!P4 FMUL R4, R4, R4 ;
        /*2140*/                   FSETP.GEU.AND P4, PT, R9, -126, PT ;
        /*2150*/              @!P5 FMUL R18, R18, R18 ;
        /*2160*/                   FSETP.GEU.AND P5, PT, R8, -126, PT ;
        /*2170*/                   FMUL R60, R10, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2180*/                   F2F.BF16.F32 R13, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2190*/              @!P0 FMUL R5, R5, R5 ;
        /*21a0*/                   FSETP.GEU.AND P0, PT, R60, -126, PT ;
        /*21b0*/              @!P6 FMUL R7, R7, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*21c0*/                   F2F.BF16.F32 R12, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*21d0*/              @!P4 FMUL R9, R9, 0.5 ;
        /*21e0*/              @!P5 FMUL R8, R8, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*21f0*/                   F2F.BF16.F32 R15, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2200*/              @!P0 FMUL R60, R60, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2210*/                   F2F.BF16.F32 R14, R14 ;
        /*2220*/                   SHF.L.U32 R13, R13, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2230*/                   MUFU.EX2 R7, R7 ;
        /*2240*/                   MUFU.EX2 R6, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2250*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2260*/                   MUFU.EX2 R9, R9 ;
        /*2270*/                   FMUL R13, R13, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2280*/                   IMAD.U32 R15, R15, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2290*/                   MUFU.EX2 R8, R60 ;
        /*22a0*/                   FMUL R46, R12, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*22b0*/                   SHF.L.U32 R14, R14, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*22c0*/              @!P6 FMUL R7, R7, R7 ;
        /*22d0*/                   FMUL R11, R15, -1.4426950216293334961 ;
        /*22e0*/                   FSETP.GEU.AND P6, PT, R13, -126, PT ;
        /*22f0*/              @!P5 FMUL R6, R6, R6 ;
        /*2300*/                   FSETP.GEU.AND P5, PT, R46, -126, PT ;
        /*2310*/                   FMUL R14, R14, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2320*/                   F2F.BF16.F32 R10, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2330*/              @!P4 FMUL R9, R9, R9 ;
        /*2340*/                   FSETP.GEU.AND P4, PT, R11, -126, PT ;
        /*2350*/              @!P0 FMUL R8, R8, R8 ;
        /*2360*/                   FSETP.GEU.AND P0, PT, R14, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2370*/                   F2F.BF16.F32 R19, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2380*/              @!P6 FMUL R13, R13, 0.5 ;
        /*2390*/              @!P5 FMUL R46, R46, 0.5 ;
        /*23a0*/              @!P4 FMUL R11, R11, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*23b0*/                   F2F.BF16.F32 R95, R61 ;
        /*23c0*/                   SHF.L.U32 R10, R10, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*23d0*/              @!P0 FMUL R14, R14, 0.5 ;
        /*23e0*/                   MUFU.EX2 R17, R46 ;
        /*23f0*/                   MUFU.EX2 R61, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2400*/                   SHF.L.U32 R59, R59, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2410*/                   FMUL R12, R10, -1.4426950216293334961 ;
        /*2420*/                   MUFU.EX2 R11, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2430*/                   SHF.L.U32 R19, R19, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2440*/                   MUFU.EX2 R10, R14 ;
        /*2450*/                   FMUL R59, R59, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2460*/                   IMAD.U32 R54, R54, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2470*/              @!P5 FMUL R17, R17, R17 ;
        /*2480*/                   FMUL R15, R19, -1.4426950216293334961 ;
        /*2490*/              @!P6 FMUL R61, R61, R61 ;
        /*24a0*/                   FSETP.GEU.AND P6, PT, R12, -126, PT ;
        /*24b0*/                   FSETP.GEU.AND P5, PT, R59, -126, PT ;
        /*24c0*/                   FMUL R54, R54, -1.4426950216293334961 ;
        /*24d0*/              @!P4 FMUL R11, R11, R11 ;
        /*24e0*/                   FSETP.GEU.AND P4, PT, R15, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*24f0*/                   F2F.BF16.F32 R20, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2500*/              @!P0 FMUL R10, R10, R10 ;
        /*2510*/                   FSETP.GEU.AND P0, PT, R54, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2520*/                   F2F.BF16.F32 R21, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2530*/              @!P6 FMUL R12, R12, 0.5 ;
        /*2540*/              @!P5 FMUL R59, R59, 0.5 ;
        /*2550*/              @!P4 FMUL R15, R15, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2560*/                   F2F.BF16.F32 R28, R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2570*/              @!P0 FMUL R54, R54, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2580*/                   F2F.BF16.F32 R29, R29 ;
        /*2590*/                   SHF.L.U32 R20, R20, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*25a0*/                   MUFU.EX2 R13, R59 ;
        /*25b0*/                   MUFU.EX2 R12, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*25c0*/                   IMAD.U32 R21, R21, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*25d0*/                   MUFU.EX2 R14, R54 ;
        /*25e0*/                   FMUL R19, R20, -1.4426950216293334961 ;
        /*25f0*/                   MUFU.EX2 R15, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2600*/                   SHF.L.U32 R28, R28, 0x10, RZ ;
        /*2610*/                   F2F.BF16.F32 R87, R64 ;
        /*2620*/                   SHF.L.U32 R29, R29, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2630*/              @!P5 FMUL R13, R13, R13 ;
        /*2640*/                   FSETP.GEU.AND P5, PT, R19, -126, PT ;
        /*2650*/              @!P6 FMUL R12, R12, R12 ;
        /*2660*/                   FMUL R64, R21, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2670*/                   F2F.BF16.F32 R90, R66 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2680*/                   FMUL R28, R28, -1.4426950216293334961 ;
        /*2690*/                   FSETP.GEU.AND P6, PT, R64, -126, PT ;
        /*26a0*/              @!P0 FMUL R14, R14, R14 ;
        /*26b0*/                   FMUL R66, R29, -1.4426950216293334961 ;
        /*26c0*/              @!P4 FMUL R15, R15, R15 ;
        /*26d0*/                   FSETP.GEU.AND P0, PT, R28, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*26e0*/                   F2F.BF16.F32 R36, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*26f0*/                   FSETP.GEU.AND P4, PT, R66, -126, PT ;
        /*2700*/              @!P5 FMUL R19, R19, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2710*/                   F2F.BF16.F32 R37, R37 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2720*/              @!P6 FMUL R64, R64, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2730*/                   F2F.BF16.F32 R38, R38 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2740*/              @!P0 FMUL R28, R28, 0.5 ;
        /*2750*/              @!P4 FMUL R66, R66, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2760*/                   F2F.BF16.F32 R39, R39 ;
        /*2770*/                   IMAD.U32 R36, R36, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2780*/                   MUFU.EX2 R20, R19 ;
        /*2790*/                   MUFU.EX2 R64, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*27a0*/                   SHF.L.U32 R37, R37, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*27b0*/                   MUFU.EX2 R60, R28 ;
        /*27c0*/                   FMUL R36, R36, -1.4426950216293334961 ;
        /*27d0*/                   MUFU.EX2 R66, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*27e0*/                   SHF.L.U32 R38, R38, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*27f0*/                   FMUL R21, R37, -1.4426950216293334961 ;
        /*2800*/              @!P5 FMUL R20, R20, R20 ;
        /*2810*/                   FSETP.GEU.AND P5, PT, R36, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2820*/                   IMAD.U32 R39, R39, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2830*/              @!P6 FMUL R64, R64, R64 ;
        /*2840*/                   FMUL R38, R38, -1.4426950216293334961 ;
        /*2850*/                   FSETP.GEU.AND P6, PT, R21, -126, PT ;
        /*2860*/                   FMUL R29, R39, -1.4426950216293334961 ;
        /*2870*/              @!P0 FMUL R60, R60, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2880*/                   F2F.BF16.F32 R40, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2890*/                   FSETP.GEU.AND P0, PT, R38, -126, PT ;
        /*28a0*/              @!P4 FMUL R66, R66, R66 ;
        /*28b0*/                   FSETP.GEU.AND P4, PT, R29, -126, PT ;
        /*28c0*/              @!P5 FMUL R36, R36, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*28d0*/                   F2F.BF16.F32 R41, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*28e0*/              @!P6 FMUL R21, R21, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*28f0*/                   F2F.BF16.F32 R42, R42 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2900*/              @!P0 FMUL R38, R38, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2910*/                   SHF.L.U32 R40, R40, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2920*/              @!P4 FMUL R29, R29, 0.5 ;
        /*2930*/                   MUFU.EX2 R19, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2940*/                   F2F.BF16.F32 R43, R43 ;
        /*2950*/                   SHF.L.U32 R41, R41, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2960*/                   FMUL R40, R40, -1.4426950216293334961 ;
        /*2970*/                   MUFU.EX2 R21, R21 ;
        /*2980*/                   MUFU.EX2 R36, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2990*/                   IMAD.U32 R42, R42, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*29a0*/                   MUFU.EX2 R29, R29 ;
        /*29b0*/              @!P5 FMUL R19, R19, R19 ;
        /*29c0*/                   FMUL R28, R41, -1.4426950216293334961 ;
        /*29d0*/                   FSETP.GEU.AND P5, PT, R40, -126, PT ;
        /*29e0*/                   FMUL R42, R42, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*29f0*/                   SHF.L.U32 R43, R43, 0x10, RZ ;
        /*2a00*/                   F2F.BF16.F32 R45, R45 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2a10*/              @!P6 FMUL R21, R21, R21 ;
        /*2a20*/                   FSETP.GEU.AND P6, PT, R28, -126, PT ;
        /*2a30*/                   FMUL R43, R43, -1.4426950216293334961 ;
        /*2a40*/              @!P0 FMUL R36, R36, R36 ;
        /*2a50*/                   FSETP.GEU.AND P0, PT, R42, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2a60*/                   F2F.BF16.F32 R44, R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2a70*/              @!P4 FMUL R29, R29, R29 ;
        /*2a80*/                   FSETP.GEU.AND P4, PT, R43, -126, PT ;
        /*2a90*/              @!P5 FMUL R40, R40, 0.5 ;
        /*2aa0*/              @!P6 FMUL R28, R28, 0.5 ;
        /*2ab0*/                   MUFU.EX2 R54, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2ac0*/                   IMAD.U32 R45, R45, 0x10000, RZ ;
        /*2ad0*/                   F2F.BF16.F32 R47, R47 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2ae0*/              @!P0 FMUL R42, R42, 0.5 ;
        /*2af0*/                   FMUL R38, R45, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2b00*/                   SHF.L.U32 R44, R44, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2b10*/              @!P4 FMUL R43, R43, 0.5 ;
        /*2b20*/                   MUFU.EX2 R28, R28 ;
        /*2b30*/                   FMUL R44, R44, -1.4426950216293334961 ;
        /*2b40*/                   MUFU.EX2 R45, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2b50*/                   SHF.L.U32 R89, R89, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2b60*/                   MUFU.EX2 R46, R43 ;
        /*2b70*/              @!P5 FMUL R54, R54, R54 ;
        /*2b80*/                   FSETP.GEU.AND P5, PT, R44, -126, PT ;
        /*2b90*/                   FMUL R89, R89, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2ba0*/                   SHF.L.U32 R47, R47, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2bb0*/              @!P6 FMUL R28, R28, R28 ;
        /*2bc0*/                   FSETP.GEU.AND P6, PT, R38, -126, PT ;
        /*2bd0*/                   FMUL R40, R47, -1.4426950216293334961 ;
        /*2be0*/              @!P0 FMUL R45, R45, R45 ;
        /*2bf0*/                   FSETP.GEU.AND P0, PT, R89.reuse, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2c00*/                   F2F.BF16.F32 R48, R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2c10*/              @!P4 FMUL R46, R46, R46 ;
        /*2c20*/                   FSETP.GEU.AND P4, PT, R40, -126, PT ;
        /*2c30*/              @!P5 FMUL R44, R44, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2c40*/                   F2F.BF16.F32 R50, R50 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2c50*/              @!P6 FMUL R38, R38, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2c60*/                   F2F.BF16.F32 R49, R49 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2c70*/              @!P0 FMUL R89, R89, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2c80*/                   IMAD.U32 R48, R48, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2c90*/                   MUFU.EX2 R37, R44 ;
        /*2ca0*/              @!P4 FMUL R40, R40, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2cb0*/                   F2F.BF16.F32 R51, R51 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2cc0*/                   FMUL R48, R48, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2cd0*/                   SHF.L.U32 R50, R50, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2ce0*/                   MUFU.EX2 R47, R38 ;
        /*2cf0*/                   MUFU.EX2 R42, R89 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2d00*/                   SHF.L.U32 R49, R49, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2d10*/              @!P5 FMUL R37, R37, R37 ;
        /*2d20*/                   MUFU.EX2 R40, R40 ;
        /*2d30*/                   FSETP.GEU.AND P5, PT, R48, -126, PT ;
        /*2d40*/                   FMUL R49, R49, -1.4426950216293334961 ;
        /*2d50*/                   FMUL R38, R50, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2d60*/                   IMAD.U32 R51, R51, 0x10000, RZ ;
        /*2d70*/                   F2F.BF16.F32 R52, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2d80*/              @!P6 FMUL R47, R47, R47 ;
        /*2d90*/                   FSETP.GEU.AND P6, PT, R49, -126, PT ;
        /*2da0*/                   FMUL R50, R51, -1.4426950216293334961 ;
        /*2db0*/              @!P0 FMUL R42, R42, R42 ;
        /*2dc0*/                   FSETP.GEU.AND P0, PT, R38, -126, PT ;
        /*2dd0*/              @!P4 FMUL R40, R40, R40 ;
        /*2de0*/              @!P5 FMUL R48, R48, 0.5 ;
        /*2df0*/                   FSETP.GEU.AND P4, PT, R50, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2e00*/                   F2F.BF16.F32 R53, R53 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2e10*/              @!P6 FMUL R49, R49, 0.5 ;
        /*2e20*/                   MUFU.EX2 R44, R48 ;
        /*2e30*/              @!P0 FMUL R38, R38, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2e40*/                   SHF.L.U32 R52, R52, 0x10, RZ ;
        /*2e50*/                   F2F.BF16.F32 R55, R55 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2e60*/              @!P4 FMUL R50, R50, 0.5 ;
        /*2e70*/                   FMUL R52, R52, -1.4426950216293334961 ;
        /*2e80*/                   MUFU.EX2 R48, R38 ;
        /*2e90*/                   MUFU.EX2 R49, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2ea0*/                   IMAD.U32 R88, R88, 0x10000, RZ ;
        /*2eb0*/                   SHF.L.U32 R53, R53, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2ec0*/              @!P5 FMUL R44, R44, R44 ;
        /*2ed0*/                   FSETP.GEU.AND P5, PT, R52, -126, PT ;
        /*2ee0*/                   MUFU.EX2 R50, R50 ;
        /*2ef0*/                   FMUL R39, R88, -1.4426950216293334961 ;
        /*2f00*/                   FMUL R53, R53, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2f10*/                   SHF.L.U32 R55, R55, 0x10, RZ ;
        /*2f20*/                   F2F.BF16.F32 R56, R56 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2f30*/              @!P0 FMUL R48, R48, R48 ;
        /*2f40*/                   FSETP.GEU.AND P0, PT, R39, -126, PT ;
        /*2f50*/              @!P6 FMUL R49, R49, R49 ;
        /*2f60*/                   FSETP.GEU.AND P6, PT, R53, -126, PT ;
        /*2f70*/                   FMUL R43, R55, -1.4426950216293334961 ;
        /*2f80*/              @!P5 FMUL R52, R52, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2f90*/                   F2F.BF16.F32 R58, R58 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2fa0*/              @!P4 FMUL R50, R50, R50 ;
        /*2fb0*/                   FSETP.GEU.AND P4, PT, R43, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2fc0*/                   F2F.BF16.F32 R57, R57 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*2fd0*/              @!P0 FMUL R39, R39, 0.5 ;
        /*2fe0*/              @!P6 FMUL R53, R53, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*2ff0*/                   SHF.L.U32 R56, R56, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3000*/                   MUFU.EX2 R38, R52 ;
        /*3010*/                   FMUL R56, R56, -1.4426950216293334961 ;
        /*3020*/                   MUFU.EX2 R41, R39 ;
        /*3030*/              @!P4 FMUL R43, R43, 0.5 ;
        /*3040*/                   MUFU.EX2 R59, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3050*/                   SHF.L.U32 R58, R58, 0x10, RZ ;
        /*3060*/                   IMAD.U32 R57, R57, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3070*/              @!P5 FMUL R38, R38, R38 ;
        /*3080*/                   FSETP.GEU.AND P5, PT, R56, -126, PT ;
        /*3090*/                   MUFU.EX2 R43, R43 ;
        /*30a0*/                   FMUL R58, R58, -1.4426950216293334961 ;
        /*30b0*/                   FMUL R55, R57, -1.4426950216293334961 ;
        /*30c0*/              @!P0 FMUL R41, R41, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*30d0*/                   F2F.BF16.F32 R88, R30 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*30e0*/                   FSETP.GEU.AND P0, PT, R58, -126, PT ;
        /*30f0*/              @!P6 FMUL R59, R59, R59 ;
        /*3100*/                   FSETP.GEU.AND P6, PT, R55, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3110*/                   SHF.L.U32 R30, R91, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3120*/              @!P5 FMUL R56, R56, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3130*/                   F2F.BF16.F32 R62, R62 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3140*/                   FMUL R57, R30, -1.4426950216293334961 ;
        /*3150*/              @!P4 FMUL R43, R43, R43 ;
        /*3160*/              @!P0 FMUL R58, R58, 0.5 ;
        /*3170*/                   MUFU.EX2 R51, R56 ;
        /*3180*/                   FSETP.GEU.AND P4, PT, R57, -126, PT ;
        /*3190*/              @!P6 FMUL R55, R55, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*31a0*/                   IMAD.U32 R92, R92, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*31b0*/                   MUFU.EX2 R52, R58 ;
        /*31c0*/                   FMUL R30, R92, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*31d0*/                   F2F.BF16.F32 R63, R63 ;
        /*31e0*/                   SHF.L.U32 R62, R62, 0x10, RZ ;
        /*31f0*/                   SHF.L.U32 R95, R95, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3200*/              @!P4 FMUL R57, R57, 0.5 ;
        /*3210*/                   MUFU.EX2 R55, R55 ;
        /*3220*/              @!P5 FMUL R51, R51, R51 ;
        /*3230*/                   FSETP.GEU.AND P5, PT, R30, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3240*/                   F2F.BF16.F32 R91, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3250*/              @!P0 FMUL R52, R52, R52 ;
        /*3260*/                   FMUL R26, R62, -1.4426950216293334961 ;
        /*3270*/                   MUFU.EX2 R57, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3280*/                   F2F.BF16.F32 R89, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3290*/                   FSETP.GEU.AND P0, PT, R26, -126, PT ;
        /*32a0*/              @!P6 FMUL R55, R55, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*32b0*/                   IMAD.U32 R63, R63, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*32c0*/                   FMUL R31, R95, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*32d0*/                   F2F.BF16.F32 R92, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*32e0*/              @!P5 FMUL R30, R30, 0.5 ;
        /*32f0*/                   FSETP.GEU.AND P6, PT, R31, -126, PT ;
        /*3300*/              @!P4 FMUL R57, R57, R57 ;
        /*3310*/                   FMUL R27, R63, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3320*/                   F2F.BF16.F32 R65, R65 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3330*/              @!P0 FMUL R26, R26, 0.5 ;
        /*3340*/                   FSETP.GEU.AND P4, PT, R27, -126, PT ;
        /*3350*/                   MUFU.EX2 R30, R30 ;
        /*3360*/              @!P6 FMUL R31, R31, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3370*/                   SHF.L.U32 R87, R87, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3380*/                   MUFU.EX2 R109, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3390*/                   F2F.BF16.F32 R97, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*33a0*/              @!P4 FMUL R27, R27, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*33b0*/                   SHF.L.U32 R65, R65, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*33c0*/                   MUFU.EX2 R62, R31 ;
        /*33d0*/                   FMUL R24, R87, -1.4426950216293334961 ;
        /*33e0*/              @!P5 FMUL R30, R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*33f0*/                   F2F.BF16.F32 R95, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3400*/                   FSETP.GEU.AND P5, PT, R24, -126, PT ;
        /*3410*/                   FMUL R65, R65, -1.4426950216293334961 ;
        /*3420*/              @!P0 FMUL R109, R109, R109 ;
        /*3430*/                   FADD R25, R19, 1 ;
        /*3440*/                   MUFU.EX2 R63, R27 ;
        /*3450*/              @!P6 FMUL R62, R62, R62 ;
        /*3460*/                   FSETP.GT.AND P0, PT, R25, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3470*/                   F2F.BF16.F32 R67, R67 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3480*/                   FSETP.GEU.AND P6, PT, R65, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3490*/                   IMAD.U32 R19, R90, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*34a0*/                   FADD R37, R37, 1 ;
        /*34b0*/              @!P5 FMUL R24, R24, 0.5 ;
        /*34c0*/                   MOV R90, 0x3e800000 ;
        /*34d0*/                   FMUL R19, R19, -1.4426950216293334961 ;
        /*34e0*/                   MUFU.EX2 R104, R24 ;
        /*34f0*/              @!P4 FMUL R63, R63, R63 ;
        /*3500*/                   FSETP.GT.AND P4, PT, R37, 8.50705917302346158658e+37, PT ;
        /*3510*/               @P0 FMUL R25, R25, 0.25 ;
        /*3520*/                   FSEL R24, R90, 1, P0 ;
        /*3530*/                   FSETP.GEU.AND P0, PT, R19, -126, PT ;
        /*3540*/              @!P6 FMUL R65, R65, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3550*/                   SHF.L.U32 R67, R67, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3560*/                   MUFU.EX2 R103, R65 ;
        /*3570*/                   FMUL R58, R67, -1.4426950216293334961 ;
        /*3580*/               @P4 FMUL R37, R37, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3590*/                   F2F.BF16.F32 R87, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*35a0*/              @!P0 FMUL R19, R19, 0.5 ;
        /*35b0*/                   FSEL R22, R90, 1, P4 ;
        /*35c0*/                   FSETP.GEU.AND P4, PT, R58, -126, PT ;
        /*35d0*/                   FADD R38, R38, 1 ;
        /*35e0*/                   FADD R30, R30, 1 ;
        /*35f0*/                   MUFU.EX2 R53, R19 ;
        /*3600*/              @!P5 FMUL R104, R104, R104 ;
        /*3610*/              @!P6 FMUL R103, R103, R103 ;
        /*3620*/                   FSETP.GT.AND P5, PT, R38, 8.50705917302346158658e+37, PT ;
        /*3630*/                   FSETP.GT.AND P6, PT, R30, 8.50705917302346158658e+37, PT ;
        /*3640*/                   FADD R100, R17, 1 ;
        /*3650*/              @!P4 FMUL R58, R58, 0.5 ;
        /*3660*/              @!P0 FMUL R53, R53, R53 ;
        /*3670*/                   FSETP.GT.AND P0, PT, R100, 8.50705917302346158658e+37, PT ;
        /*3680*/                   MUFU.EX2 R58, R58 ;
        /*3690*/               @P5 FMUL R38, R38, 0.25 ;
        /*36a0*/               @P6 FMUL R30, R30, 0.25 ;
        /*36b0*/                   MUFU.RCP R25, R25 ;
        /*36c0*/                   FADD R67, R20, 1 ;
        /*36d0*/                   FADD R56, R36, 1 ;
        /*36e0*/                   FADD R102, R18, 1 ;
        /*36f0*/                   MUFU.RCP R37, R37 ;
        /*3700*/               @P0 FMUL R100, R100, 0.25 ;
        /*3710*/              @!P4 FMUL R58, R58, R58 ;
        /*3720*/                   MUFU.RCP R26, R38 ;
        /*3730*/                   FSEL R99, R90, 1, P0 ;
        /*3740*/                   MUFU.RCP R27, R30 ;
        /*3750*/                   FSETP.GT.AND P4, PT, R67, 8.50705917302346158658e+37, PT ;
        /*3760*/                   FSETP.GT.AND P0, PT, R56, 8.50705917302346158658e+37, PT ;
	// Move the gate and activation fragments through shared memory to group matching stream features. The two layout-conversion lines account for 35 static CTA-barrier instructions.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3770*/                   LOP3.LUT R93, R93, 0xf0, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*3780*/                   F2F.BF16.F32 R98, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3790*/                   FADD R96, R16, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*37a0*/                   LOP3.LUT R111, R84, 0x10, RZ, 0xc0, !PT ;
        /*37b0*/                   IADD3 R18, PT, PT, R93, UR18, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*37c0*/                   FSEL R23, R90, 1, P5 ;
        /*37d0*/                   FSETP.GT.AND P5, PT, R102, 8.50705917302346158658e+37, PT ;
        /*37e0*/                   FSEL R16, R90, 1, P6 ;
        /*37f0*/                   FADD R108, R29, 1 ;
        /*3800*/                   FADD R116, R28, 1 ;
        /*3810*/                   FMUL R24, R25, R24 ;
        /*3820*/                   FMUL R25, R37, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3830*/                   IMAD R93, R111, 0x40, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3840*/                   FMUL R26, R26, R23 ;
        /*3850*/                   FMUL R27, R27, R16 ;
        /*3860*/                   FADD R115, R21, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*3870*/                   LDS.128 R16, [R86+UR18] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3880*/               @P4 FMUL R67, R67, 0.25 ;
        /*3890*/               @P0 FMUL R56, R56, 0.25 ;
        /*38a0*/                   FSEL R110, R90, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*38b0*/                   LDS.128 R20, [R86+UR18+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*38c0*/                   FSETP.GT.AND P0, PT, R116, 8.50705917302346158658e+37, PT ;
        /*38d0*/               @P5 FMUL R102, R102, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*38e0*/                   LDS.128 R36, [R85+UR18] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*38f0*/                   FSEL R101, R90.reuse, 1, P5 ;
        /*3900*/                   FSEL R86, R90, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 305
        /*3910*/                   LDS.128 R28, [R85+UR18+0x800] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3920*/                   FSETP.GT.AND P4, PT, R108, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 293
        /*3930*/                   NOP ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3940*/                   FSETP.GT.AND P5, PT, R115, 8.50705917302346158658e+37, PT ;
        /*3950*/                   FADD R113, R45, 1 ;
        /*3960*/                   FADD R47, R47, 1 ;
        /*3970*/                   FADD R105, R54, 1 ;
        /*3980*/                   MUFU.RCP R45, R56 ;
        /*3990*/                   FSEL R107, R90, 1, P4 ;
        /*39a0*/               @P0 FMUL R116, R116, 0.25 ;
        /*39b0*/                   FSEL R114, R90, 1, P5 ;
        /*39c0*/               @P4 FMUL R108, R108, 0.25 ;
        /*39d0*/                   FSETP.GT.AND P4, PT, R113, 8.50705917302346158658e+37, PT ;
        /*39e0*/                   FSEL R56, R90, 1, P0 ;
        /*39f0*/                   FSETP.GT.AND P0, PT, R47, 8.50705917302346158658e+37, PT ;
        /*3a00*/               @P5 FMUL R115, R115, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3a10*/                   LOP3.LUT R112, R84, 0x60, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3a20*/                   FSETP.GT.AND P5, PT, R105, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3a30*/                   LEA R93, R112, R93, 0x3 ;
        /*3a40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3a50*/                   FADD R85, R59, 1 ;
        /*3a60*/                   FADD R118, R62, 1 ;
        /*3a70*/                   FADD R106, R46, 1 ;
        /*3a80*/               @P4 FMUL R113, R113, 0.25 ;
        /*3a90*/                   FSEL R62, R90, 1, P4 ;
        /*3aa0*/               @P0 FMUL R47, R47, 0.25 ;
        /*3ab0*/                   FSETP.GT.AND P4, PT, R85, 8.50705917302346158658e+37, PT ;
        /*3ac0*/                   FSEL R54, R90, 1, P5 ;
        /*3ad0*/               @P5 FMUL R105, R105, 0.25 ;
        /*3ae0*/                   FSETP.GT.AND P5, PT, R106, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3af0*/                   SHF.L.U32 R84, R84, 0x7, RZ ;
        /*3b00*/                   STS.128 [R93], R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3b10*/                   FADD R42, R42, 1 ;
        /*3b20*/               @P4 FMUL R85, R85, 0.25 ;
        /*3b30*/                   FSEL R24, R90, 1, P0 ;
        /*3b40*/                   FSETP.GT.AND P0, PT, R118, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3b50*/                   LOP3.LUT R84, R84, 0x400, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3b60*/               @P5 FMUL R106, R106, 0.25 ;
        /*3b70*/                   FSEL R65, R90, 1, P5 ;
        /*3b80*/                   MUFU.RCP R25, R47 ;
        /*3b90*/                   FSETP.GT.AND P5, PT, R42, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3ba0*/                   IADD3 R84, PT, PT, R84, UR18, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3bb0*/               @P0 FMUL R118, R118, 0.25 ;
        /*3bc0*/                   MUFU.RCP R26, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3bd0*/                   IMAD R111, R111, 0x20, R84 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3be0*/                   MUFU.RCP R27, R118 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3bf0*/                   LEA R111, R112, R111, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3c00*/               @P5 FMUL R42, R42, 0.25 ;
        /*3c10*/                   FSEL R121, R90.reuse, 1, P4 ;
        /*3c20*/                   FSEL R112, R90, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3c30*/                   IADD3 R94, PT, PT, R94, R111, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3c40*/                   MUFU.RCP R59, R116 ;
        /*3c50*/                   FADD R119, R109, 1 ;
        /*3c60*/                   FADD R117, R41, 1 ;
        /*3c70*/                   FMUL R41, R25, R24 ;
        /*3c80*/                   MUFU.RCP R109, R42 ;
        /*3c90*/                   FADD R116, R43, 1 ;
        /*3ca0*/                   FMUL R43, R27, R112 ;
        /*3cb0*/                   FMUL R42, R26, R121 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3cc0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3cd0*/                   MUFU.RCP R115, R115 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3ce0*/                   LDSM.16.M88.4 R24, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3cf0*/                   FADD R84, R40, 1 ;
        /*3d00*/                   FMUL R40, R115, R114 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3d10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3d20*/                   FSEL R46, R90, 1, P5 ;
        /*3d30*/                   FSETP.GT.AND P5, PT, R117, 8.50705917302346158658e+37, PT ;
        /*3d40*/                   FSETP.GT.AND P4, PT, R119, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3d50*/                   STS.128 [R93], R40 ;
        /*3d60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3d70*/               @P5 FMUL R117, R117, 0.25 ;
        /*3d80*/               @P4 FMUL R119, R119, 0.25 ;
        /*3d90*/                   MUFU.RCP R47, R117 ;
        /*3da0*/                   FSETP.GT.AND P0, PT, R84, 8.50705917302346158658e+37, PT ;
        /*3db0*/                   MUFU.RCP R111, R119 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3dc0*/                   LDSM.16.M88.4 R40, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3dd0*/                   FADD R112, R44, 1 ;
        /*3de0*/                   FSEL R120, R90.reuse, 1, P5 ;
        /*3df0*/                   FMUL R44, R45, R110 ;
        /*3e00*/                   FSEL R110, R90, 1, P4 ;
        /*3e10*/                   FMUL R45, R109, R46 ;
        /*3e20*/                   FMUL R46, R47, R120 ;
        /*3e30*/                   FMUL R47, R111, R110 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3e40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3e50*/               @P0 FMUL R84, R84, 0.25 ;
        /*3e60*/                   FSEL R85, R90, 1, P0 ;
        /*3e70*/                   FSETP.GT.AND P0, PT, R116, 8.50705917302346158658e+37, PT ;
        /*3e80*/                   FADD R114, R63, 1 ;
        /*3e90*/                   FSETP.GT.AND P4, PT, R112, 8.50705917302346158658e+37, PT ;
        /*3ea0*/                   MUFU.RCP R108, R108 ;
        /*3eb0*/                   FSETP.GT.AND P5, PT, R114, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3ec0*/                   STS.128 [R93], R44 ;
        /*3ed0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3ee0*/               @P0 FMUL R116, R116, 0.25 ;
        /*3ef0*/                   MUFU.RCP R117, R116 ;
        /*3f00*/                   FADD R115, R48, 1 ;
        /*3f10*/               @P5 FMUL R114, R114, 0.25 ;
        /*3f20*/               @P4 FMUL R112, R112, 0.25 ;
        /*3f30*/                   MUFU.RCP R63, R113 ;
        /*3f40*/                   FSEL R109, R90.reuse, 1, P4 ;
        /*3f50*/                   FSEL R122, R90.reuse, 1, P5 ;
        /*3f60*/                   FADD R113, R49, 1 ;
        /*3f70*/                   FSEL R120, R90, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*3f80*/                   LDSM.16.M88.4 R44, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3f90*/                   FSETP.GT.AND P5, PT, R115, 8.50705917302346158658e+37, PT ;
        /*3fa0*/                   FSETP.GT.AND P4, PT, R113, 8.50705917302346158658e+37, PT ;
        /*3fb0*/                   MUFU.RCP R118, R84 ;
        /*3fc0*/                   SHF.R.S32.HI R48, RZ, 0x1f, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 313
        /*3fd0*/                   LEA R110, P0, R3.reuse, UR4, 0xc ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*3fe0*/                   MUFU.RCP R119, R114 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 313
        /*3ff0*/                   LEA.HI.X R111, R3, UR5, R48, 0xc, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4000*/                   FMUL R48, R108, R107 ;
        /*4010*/                   FADD R107, R50, 1 ;
        /*4020*/                   FMUL R50, R117, R120 ;
        /*4030*/                   FADD R116, R51, 1 ;
        /*4040*/                   FADD R117, R104, 1 ;
        /*4050*/               @P4 FMUL R113, R113, 0.25 ;
        /*4060*/                   FSEL R3, R90.reuse, 1, P4 ;
        /*4070*/               @P5 FMUL R115, R115, 0.25 ;
        /*4080*/                   FSEL R108, R90, 1, P5 ;
        /*4090*/                   FSETP.GT.AND P5, PT, R116, 8.50705917302346158658e+37, PT ;
        /*40a0*/                   FSETP.GT.AND P4, PT, R117, 8.50705917302346158658e+37, PT ;
        /*40b0*/                   FMUL R49, R118, R85 ;
        /*40c0*/                   FMUL R51, R119, R122 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*40d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*40e0*/               @P5 FMUL R116, R116, 0.25 ;
        /*40f0*/               @P4 FMUL R117, R117, 0.25 ;
        /*4100*/                   MUFU.RCP R105, R105 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4110*/                   STS.128 [R93], R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4120*/                   MUFU.RCP R84, R106 ;
        /*4130*/                   FADD R118, R103, 1 ;
        /*4140*/                   FADD R103, R52, 1 ;
        /*4150*/                   MUFU.RCP R50, R116 ;
        /*4160*/                   MUFU.RCP R51, R117 ;
        /*4170*/                   FADD R106, R55, 1 ;
        /*4180*/                   FSEL R55, R90.reuse, 1, P5 ;
        /*4190*/                   FSEL R52, R90, 1, P4 ;
        /*41a0*/                   FMUL R48, R105, R54 ;
        /*41b0*/                   FADD R116, R53, 1 ;
        /*41c0*/                   FMUL R50, R50, R55 ;
        /*41d0*/                   MUFU.RCP R114, R112 ;
        /*41e0*/                   FMUL R51, R51, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*41f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4200*/                   FSETP.GT.AND P0, PT, R107, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4210*/                   LDSM.16.M88.4 R52, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4220*/                   FMUL R49, R114, R109 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4230*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*4240*/                   SHF.R.S32.HI R119, RZ, 0x1f, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 313
        /*4250*/                   LEA R112, P5, R0, UR4, 0xc ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4260*/               @P0 FMUL R107, R107, 0.25 ;
        /*4270*/                   FSEL R85, R90, 1, P0 ;
        /*4280*/                   MUFU.RCP R104, R113 ;
        /*4290*/                   FSETP.GT.AND P0, PT, R106, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 313
        /*42a0*/                   LEA.HI.X R113, R0, UR5, R119, 0xc, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*42b0*/                   STS.128 [R93], R48 ;
        /*42c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*42d0*/                   FSETP.GT.AND P5, PT, R118, 8.50705917302346158658e+37, PT ;
        /*42e0*/               @P0 FMUL R106, R106, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 313
        /*42f0*/                   IMAD.WIDE R110, R2, 0x2, R110 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4300*/                   MUFU.RCP R0, R106 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 313
        /*4310*/                   IMAD.WIDE R112, R2, 0x2, R112 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4320*/               @P5 FMUL R118, R118, 0.25 ;
        /*4330*/                   MUFU.RCP R2, R118 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4340*/                   LDSM.16.M88.4 R48, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4350*/                   FMUL R56, R59, R56 ;
        /*4360*/                   FSEL R105, R90.reuse, 1, P0 ;
        /*4370*/                   FSEL R59, R90, 1, P5 ;
        /*4380*/                   FADD R119, R57, 1 ;
        /*4390*/                   FADD R118, R58, 1 ;
        /*43a0*/                   FMUL R57, R104, R3 ;
        /*43b0*/                   FMUL R58, R0, R105 ;
        /*43c0*/                   FMUL R59, R2, R59 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*43d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*43e0*/                   FSETP.GT.AND P0, PT, R116, 8.50705917302346158658e+37, PT ;
        /*43f0*/                   FSETP.GT.AND P4, PT, R103, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4400*/                   STS.128 [R93], R56 ;
        /*4410*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4420*/               @P0 FMUL R116, R116, 0.25 ;
        /*4430*/               @P4 FMUL R103, R103, 0.25 ;
        /*4440*/                   MUFU.RCP R115, R115 ;
        /*4450*/                   MUFU.RCP R114, R103 ;
        /*4460*/                   MUFU.RCP R116, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4470*/                   LDSM.16.M88.4 R56, [R94] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4480*/                   PRMT R2, R77, 0x7632, R2 ;
        /*4490*/                   SHF.L.U32 R3, R77, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*44a0*/                   FADD R77, R60, 1 ;
        /*44b0*/                   FMUL R60, R63, R62 ;
        /*44c0*/                   FSEL R117, R90.reuse, 1, P4 ;
        /*44d0*/                   FSEL R63, R90, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*44e0*/                   PRMT R103, R78.reuse, 0x7632, R103 ;
        /*44f0*/                   SHF.L.U32 R105, R78, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4500*/                   FADD R78, R61, 1 ;
        /*4510*/                   FMUL R61, R115, R108 ;
        /*4520*/                   FMUL R62, R114, R117 ;
        /*4530*/                   FMUL R63, R116, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4540*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4550*/                   FSETP.GT.AND P4, PT, R118, 8.50705917302346158658e+37, PT ;
        /*4560*/                   FSETP.GT.AND P5, PT, R119, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4570*/                   STS.128 [R93], R60 ;
        /*4580*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4590*/               @P4 FMUL R118, R118, 0.25 ;
        /*45a0*/               @P5 FMUL R119, R119, 0.25 ;
        /*45b0*/                   MUFU.RCP R106, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*45c0*/                   PRMT R0, R76, 0x7632, R0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*45d0*/                   MUFU.RCP R118, R118 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*45e0*/                   IMAD.U32 R107, R76, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*45f0*/                   MUFU.RCP R76, R119 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4600*/                   LDSM.16.M88.4 R60, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4610*/                   FADD R108, R64, 1 ;
        /*4620*/                   FMUL R64, R84, R65 ;
        /*4630*/                   FMUL R65, R106, R85 ;
        /*4640*/                   FSEL R115, R90.reuse, 1, P5 ;
        /*4650*/                   FSEL R85, R90, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4660*/                   IMAD.U32 R109, R79.reuse, 0x10000, RZ ;
        /*4670*/                   PRMT R104, R79, 0x7632, R104 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4680*/                   FADD R106, R66, 1 ;
        /*4690*/                   FSETP.GT.AND P0, PT, R77.reuse, 8.50705917302346158658e+37, PT ;
        /*46a0*/                   MUFU.RCP R79, R67 ;
        /*46b0*/                   FMUL R66, R76, R115 ;
        /*46c0*/                   FMUL R67, R118, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*46d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*46e0*/               @P0 FMUL R77, R77, 0.25 ;
        /*46f0*/                   FSETP.GT.AND P6, PT, R96, 8.50705917302346158658e+37, PT ;
        /*4700*/                   MUFU.RCP R100, R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4710*/                   STS.128 [R93], R64 ;
        /*4720*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4730*/                   MUFU.RCP R77, R77 ;
        /*4740*/                   FSETP.GT.AND P5, PT, R78, 8.50705917302346158658e+37, PT ;
        /*4750*/               @P6 FMUL R96, R96, 0.25 ;
        /*4760*/                   FSEL R114, R90, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4770*/                   SHF.L.U32 R76, R87, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4780*/                   FSETP.GT.AND P0, PT, R106, 8.50705917302346158658e+37, PT ;
        /*4790*/                   FSETP.GT.AND P4, PT, R108, 8.50705917302346158658e+37, PT ;
        /*47a0*/                   FMUL R85, R100, R99 ;
        /*47b0*/                   MUFU.RCP R102, R102 ;
        /*47c0*/                   FMUL R100, R76, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*47d0*/                   LDSM.16.M88.4 R64, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*47e0*/                   MUFU.RCP R96, R96 ;
        /*47f0*/                   FMUL R87, R77, R114 ;
        /*4800*/                   FSEL R77, R90, 1, P6 ;
        /*4810*/                   FSETP.GEU.AND P6, PT, R100, -126, PT ;
        /*4820*/               @P5 FMUL R78, R78, 0.25 ;
        /*4830*/               @P0 FMUL R106, R106, 0.25 ;
        /*4840*/               @P4 FMUL R108, R108, 0.25 ;
        /*4850*/                   FMUL R86, R79, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4860*/                   SHF.L.U32 R95, R95, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4870*/                   MUFU.RCP R78, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4880*/                   SHF.L.U32 R98, R98, 0x10, RZ ;
        /*4890*/                   IMAD.U32 R97, R97, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*48a0*/                   FMUL R84, R102, R101 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*48b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*48c0*/              @!P6 FMUL R100, R100, 0.5 ;
        /*48d0*/                   MUFU.RCP R79, R108 ;
        /*48e0*/                   FMUL R76, R96, R77 ;
        /*48f0*/                   FMUL R101, R97, -1.4426950216293334961 ;
        /*4900*/                   FMUL R96, R95, -1.4426950216293334961 ;
        /*4910*/                   MUFU.RCP R106, R106 ;
        /*4920*/                   FMUL R108, R98, -1.4426950216293334961 ;
        /*4930*/                   FSEL R98, R90.reuse, 1, P4 ;
        /*4940*/                   FSEL R77, R90, 1, P5 ;
        /*4950*/                   FSETP.GEU.AND P4, PT, R101, -126, PT ;
        /*4960*/                   MUFU.EX2 R100, R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4970*/                   STS.128 [R93], R84 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4980*/                   FSETP.GEU.AND P5, PT, R108, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4990*/                   SHF.L.U32 R91, R91, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*49a0*/                   FMUL R77, R78, R77 ;
        /*49b0*/                   FMUL R78, R79, R98 ;
        /*49c0*/                   FSEL R85, R90, 1, P0 ;
        /*49d0*/                   FSETP.GEU.AND P0, PT, R96, -126, PT ;
        /*49e0*/                   FMUL R79, R106, R85 ;
        /*49f0*/                   FMUL R106, R91, -1.4426950216293334961 ;
        /*4a00*/              @!P4 FMUL R101, R101, 0.5 ;
        /*4a10*/              @!P6 FMUL R100, R100, R100 ;
        /*4a20*/              @!P5 FMUL R108, R108, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4a30*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4a40*/                   FSETP.GEU.AND P6, PT, R106, -126, PT ;
        /*4a50*/              @!P0 FMUL R96, R96, 0.5 ;
        /*4a60*/                   MUFU.EX2 R95, R101 ;
        /*4a70*/                   MUFU.EX2 R91, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4a80*/                   SHF.L.U32 R84, R88, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4a90*/                   MUFU.EX2 R96, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4aa0*/                   IMAD.U32 R92, R92, 0x10000, RZ ;
        /*4ab0*/                   F2F.BF16.F32 R32, R32 ;
        /*4ac0*/                   IMAD.U32 R89, R89, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4ad0*/                   FMUL R116, R84, -1.4426950216293334961 ;
        /*4ae0*/              @!P6 FMUL R106, R106, 0.5 ;
        /*4af0*/                   FMUL R99, R92, -1.4426950216293334961 ;
        /*4b00*/                   FMUL R101, R89, -1.4426950216293334961 ;
        /*4b10*/              @!P4 FMUL R95, R95, R95 ;
        /*4b20*/              @!P5 FMUL R91, R91, R91 ;
        /*4b30*/                   MUFU.EX2 R89, R106 ;
        /*4b40*/                   FSETP.GEU.AND P4, PT, R116, -126, PT ;
        /*4b50*/              @!P0 FMUL R96, R96, R96 ;
        /*4b60*/                   FSETP.GEU.AND P5, PT, R99, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4b70*/                   LDSM.16.M88.4 R84, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4b80*/                   FSETP.GEU.AND P0, PT, R101, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4b90*/                   SHF.L.U32 R32, R32, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4ba0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4bb0*/                   FMUL R108, R32, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4bc0*/                   F2F.BF16.F32 R34, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4bd0*/              @!P4 FMUL R116, R116, 0.5 ;
        /*4be0*/              @!P6 FMUL R89, R89, R89 ;
        /*4bf0*/              @!P5 FMUL R99, R99, 0.5 ;
        /*4c00*/                   FSETP.GEU.AND P6, PT, R108, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4c10*/                   F2F.BF16.F32 R33, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4c20*/              @!P0 FMUL R101, R101, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4c30*/                   F2F.BF16.F32 R35, R35 ;
        /*4c40*/                   SHF.L.U32 R34, R34, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4c50*/                   MUFU.EX2 R116, R116 ;
        /*4c60*/                   MUFU.EX2 R99, R99 ;
        /*4c70*/                   MUFU.EX2 R101, R101 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4c80*/                   SHF.L.U32 R32, R33, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4c90*/              @!P6 FMUL R108, R108, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 296
        /*4ca0*/                   SHF.L.U32 R35, R35, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4cb0*/                   FMUL R34, R34, -1.4426950216293334961 ;
        /*4cc0*/                   FMUL R114, R32, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4cd0*/                   STS.128 [R93], R76 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4ce0*/                   FMUL R32, R35, -1.4426950216293334961 ;
        /*4cf0*/              @!P4 FMUL R116, R116, R116 ;
        /*4d00*/                   MUFU.EX2 R108, R108 ;
        /*4d10*/              @!P5 FMUL R99, R99, R99 ;
        /*4d20*/                   FSETP.GEU.AND P4, PT, R34, -126, PT ;
        /*4d30*/                   FSETP.GEU.AND P5, PT, R114, -126, PT ;
        /*4d40*/              @!P0 FMUL R101, R101, R101 ;
        /*4d50*/                   FSETP.GEU.AND P0, PT, R32, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4d60*/                   SHF.L.U32 R35, R16, 0x10, RZ ;
        /*4d70*/                   IMAD.U32 R33, R68.reuse, 0x10000, RZ ;
        /*4d80*/                   PRMT R106, R68, 0x7632, R106 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4d90*/                   FADD R76, R5, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4da0*/                   PRMT R88, R75.reuse, 0x7632, R88 ;
        /*4db0*/                   SHF.L.U32 R92, R75, 0x10, RZ ;
        /*4dc0*/                   IMAD.U32 R75, R70, 0x10000, RZ ;
        /*4dd0*/                   PRMT R68, R69, 0x7632, R68 ;
        /*4de0*/                   SHF.L.U32 R115, R69, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4df0*/              @!P4 FMUL R34, R34, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4e00*/                   PRMT R69, R70, 0x7632, R69 ;
	// Rearrange gate/X fragments and accumulate the four streams in defined order.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*4e10*/                   FMUL R70, R35, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4e20*/                   SHF.L.U32 R5, R36, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4e30*/              @!P6 FMUL R108, R108, R108 ;
        /*4e40*/              @!P5 FMUL R114, R114, 0.5 ;
        /*4e50*/                   FSETP.GT.AND P6, PT, R76, 8.50705917302346158658e+37, PT ;
        /*4e60*/              @!P0 FMUL R32, R32, 0.5 ;
        /*4e70*/                   MUFU.EX2 R86, R34 ;
        /*4e80*/                   FADD R78, R4, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*4e90*/                   FFMA R35, R5, R26, R70 ;
        /*4ea0*/                   FMUL R84, R107, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4eb0*/                   IMAD.U32 R4, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4ec0*/                   MUFU.EX2 R26, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*4ed0*/                   FFMA R77, R33, R24, R84 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4ee0*/                   MUFU.EX2 R114, R114 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*4ef0*/                   FFMA R87, R4, R87, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4f00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4f10*/                   FADD R5, R10, 1 ;
        /*4f20*/               @P6 FMUL R76, R76, 0.25 ;
        /*4f30*/                   FADD R100, R100, 1 ;
        /*4f40*/                   FADD R116, R116, 1 ;
        /*4f50*/              @!P4 FMUL R86, R86, R86 ;
        /*4f60*/                   MUFU.RCP R4, R76 ;
        /*4f70*/                   FSETP.GT.AND P4, PT, R5, 8.50705917302346158658e+37, PT ;
        /*4f80*/              @!P0 FMUL R26, R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4f90*/                   PRMT R36, R83, 0x7632, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4fa0*/                   FSETP.GT.AND P0, PT, R100, 8.50705917302346158658e+37, PT ;
        /*4fb0*/              @!P5 FMUL R114, R114, R114 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*4fc0*/                   SHF.L.U32 R76, R83, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*4fd0*/                   LDSM.16.M88.4 R32, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*4fe0*/                   FSEL R83, R90, 1, P6 ;
        /*4ff0*/                   FSETP.GT.AND P6, PT, R116, 8.50705917302346158658e+37, PT ;
        /*5000*/                   FSETP.GT.AND P5, PT, R78, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5010*/                   SHF.L.U32 R102, R72, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5020*/               @P4 FMUL R5, R5, 0.25 ;
        /*5030*/               @P0 FMUL R100, R100, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5040*/                   PRMT R79, R81.reuse, 0x7632, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5050*/                   FFMA R102, R102, R85, R77 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5060*/                   IMAD.U32 R85, R80, 0x10000, RZ ;
        /*5070*/                   SHF.L.U32 R24, R81, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5080*/               @P6 FMUL R116, R116, 0.25 ;
        /*5090*/               @P5 FMUL R78, R78, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*50a0*/                   PRMT R16, R71, 0x7632, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*50b0*/                   FADD R84, R6, 1 ;
        /*50c0*/                   FADD R81, R7, 1 ;
        /*50d0*/                   MUFU.RCP R5, R5 ;
        /*50e0*/                   MUFU.RCP R6, R100 ;
        /*50f0*/                   MUFU.RCP R7, R116 ;
        /*5100*/                   MUFU.RCP R10, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5110*/                   FFMA R78, R85, R25, R102 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5120*/                   PRMT R25, R16, 0x7632, R25 ;
        /*5130*/                   SHF.L.U32 R85, R25, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5140*/                   FSEL R102, R90.reuse, 1, P4 ;
        /*5150*/                   FSEL R107, R90.reuse, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5160*/                   FMUL R85, R85, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5170*/                   FSEL R34, R90, 1, P6 ;
        /*5180*/                   FMUL R4, R4, R83 ;
        /*5190*/                   FMUL R5, R5, R102 ;
        /*51a0*/                   FMUL R6, R6, R107 ;
        /*51b0*/                   FMUL R7, R7, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*51c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*51d0*/                   SHF.L.U32 R70, R28, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*51e0*/                   FADD R8, R8, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*51f0*/                   STS.128 [R93], R4 ;
        /*5200*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5210*/                   FSETP.GT.AND P4, PT, R81, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5220*/                   FFMA R70, R70, R27, R87 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5230*/                   SHF.L.U32 R87, R0, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5240*/                   FSETP.GT.AND P0, PT, R8, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5250*/                   IMAD.U32 R106, R106, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5260*/                   FMUL R87, R87, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5270*/                   FADD R102, R13, 1 ;
        /*5280*/                   FSEL R27, R90, 1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5290*/                   FFMA R87, R106, R40, R87 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*52a0*/                   FADD R40, R12, 1 ;
        /*52b0*/               @P4 FMUL R81, R81, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*52c0*/                   LDSM.16.M88.4 R4, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*52d0*/                   FSETP.GT.AND P5, PT, R84, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*52e0*/                   PRMT R20, R80, 0x7632, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*52f0*/                   FSEL R83, R90, 1, P4 ;
        /*5300*/                   MUFU.RCP R80, R81 ;
        /*5310*/                   FSETP.GT.AND P4, PT, R102, 8.50705917302346158658e+37, PT ;
        /*5320*/               @P0 FMUL R8, R8, 0.25 ;
        /*5330*/                   FADD R0, R9, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5340*/                   PRMT R9, R36, 0x7632, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5350*/                   FSEL R81, R90, 1, P0 ;
        /*5360*/                   FSETP.GT.AND P0, PT, R40, 8.50705917302346158658e+37, PT ;
        /*5370*/                   FADD R32, R11, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5380*/                   SHF.L.U32 R118, R9, 0x10, RZ ;
        /*5390*/                   PRMT R11, R20, 0x7632, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*53a0*/                   FADD R91, R91, 1 ;
        /*53b0*/               @P5 FMUL R84, R84, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*53c0*/                   PRMT R28, R28, 0x7632, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*53d0*/                   FFMA R118, R118, R42, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*53e0*/                   SHF.L.U32 R11, R11, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*53f0*/               @P4 FMUL R102, R102, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5400*/                   PRMT R97, R72, 0x7632, R97 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5410*/                   FSEL R106, R90, 1, P4 ;
        /*5420*/                   MUFU.RCP R25, R84 ;
        /*5430*/                   FSETP.GT.AND P4, PT, R91, 8.50705917302346158658e+37, PT ;
        /*5440*/               @P0 FMUL R40, R40, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5450*/                   SHF.L.U32 R28, R28, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5460*/                   FFMA R35, R11, R35, R118 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5470*/                   SHF.L.U32 R42, R23, 0x10, RZ ;
        /*5480*/                   SHF.L.U32 R84, R97, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5490*/                   MUFU.RCP R85, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*54a0*/                   FFMA R43, R28, R43, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*54b0*/                   IMAD.U32 R35, R20, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*54c0*/                   FFMA R84, R84, R33, R87 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*54d0*/                   FADD R28, R101, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*54e0*/                   PRMT R40, R23, 0x7632, R40 ;
        /*54f0*/                   SHF.L.U32 R23, R17, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5500*/                   FFMA R41, R35, R41, R84 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5510*/               @P4 FMUL R91, R91, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5520*/                   FMUL R84, R23, R6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5530*/                   FSEL R6, R90, 1, P4 ;
        /*5540*/                   FSETP.GT.AND P4, PT, R28, 8.50705917302346158658e+37, PT ;
        /*5550*/                   FSEL R100, R90, 1, P5 ;
        /*5560*/                   FSETP.GT.AND P5, PT, R32, 8.50705917302346158658e+37, PT ;
        /*5570*/                   MUFU.RCP R11, R91 ;
        /*5580*/               @P4 FMUL R28, R28, 0.25 ;
        /*5590*/               @P5 FMUL R32, R32, 0.25 ;
        /*55a0*/                   MUFU.RCP R28, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*55b0*/                   SHF.L.U32 R23, R37, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*55c0*/                   MUFU.RCP R9, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*55d0*/                   FMUL R118, R3, R4 ;
        /*55e0*/                   FFMA R101, R23, R46, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*55f0*/                   PRMT R35, R29.reuse, 0x7632, R35 ;
        /*5600*/                   SHF.L.U32 R4, R29, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5610*/                   MUFU.RCP R34, R8 ;
        /*5620*/                   FSEL R116, R90.reuse, 1, P5 ;
        /*5630*/                   FADD R95, R95, 1 ;
        /*5640*/                   FSEL R29, R90, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5650*/                   SHF.L.U32 R8, R21, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5660*/                   MUFU.RCP R87, R102 ;
        /*5670*/                   FMUL R9, R9, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5680*/                   FFMA R7, R8, R7, R101 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5690*/                   FMUL R8, R10, R27 ;
        /*56a0*/                   FMUL R10, R11, R6 ;
        /*56b0*/                   FMUL R11, R28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*56c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*56d0*/                   FSEL R102, R90, 1, P0 ;
        /*56e0*/                   FSETP.GT.AND P0, PT, R95, 8.50705917302346158658e+37, PT ;
        /*56f0*/                   FADD R108, R108, 1 ;
        /*5700*/                   FSEL R91, R90, 1, P0 ;
        /*5710*/                   FSETP.GT.AND P6, PT, R0, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5720*/                   STS.128 [R93], R8 ;
        /*5730*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5740*/               @P0 FMUL R95, R95, 0.25 ;
        /*5750*/                   FSETP.GT.AND P0, PT, R108, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5760*/                   FFMA R115, R115, R44, R118 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5770*/                   SHF.L.U32 R98, R73, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5780*/                   FADD R97, R14, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5790*/                   FFMA R5, R98, R5, R115 ;
        /*57a0*/                   FFMA R47, R4, R47, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*57b0*/               @P6 FMUL R0, R0, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*57c0*/                   FFMA R45, R24, R45, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*57d0*/               @P0 FMUL R108, R108, 0.25 ;
        /*57e0*/                   FSEL R12, R90, 1, P6 ;
        /*57f0*/                   MUFU.RCP R20, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5800*/                   PRMT R3, R31.reuse, 0x7632, R3 ;
        /*5810*/                   SHF.L.U32 R46, R31, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5820*/                   FSETP.GT.AND P6, PT, R97.reuse, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5830*/                   LDSM.16.M88.4 R4, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5840*/                   MUFU.RCP R31, R108 ;
        /*5850*/                   FADD R96, R96, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5860*/                   IMAD.U32 R32, R22, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5870*/                   FADD R95, R86, 1 ;
        /*5880*/                   FSEL R86, R90, 1, P0 ;
        /*5890*/                   MUFU.RCP R13, R0 ;
        /*58a0*/               @P6 FMUL R97, R97, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*58b0*/                   PRMT R17, R30.reuse, 0x7632, R17 ;
        /*58c0*/                   IMAD.U32 R84, R30, 0x10000, RZ ;
        /*58d0*/                   PRMT R0, R22, 0x7632, R0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*58e0*/                   FSEL R22, R90, 1, P6 ;
        /*58f0*/                   FSETP.GT.AND P6, PT, R96, 8.50705917302346158658e+37, PT ;
        /*5900*/                   FMUL R28, R25, R100 ;
        /*5910*/                   FMUL R29, R87, R106 ;
        /*5920*/                   FMUL R30, R20, R91 ;
        /*5930*/                   FMUL R31, R31, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5940*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5950*/                   PRMT R33, R21, 0x7632, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5960*/                   FADD R114, R114, 1 ;
        /*5970*/                   FADD R14, R15, 1 ;
        /*5980*/                   MUFU.RCP R21, R97 ;
        /*5990*/               @P6 FMUL R96, R96, 0.25 ;
        /*59a0*/                   FSETP.GT.AND P5, PT, R14, 8.50705917302346158658e+37, PT ;
        /*59b0*/                   FADD R97, R89, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*59c0*/                   STS.128 [R93], R28 ;
        /*59d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*59e0*/                   MUFU.RCP R89, R96 ;
        /*59f0*/                   FSEL R96, R90, 1, P6 ;
        /*5a00*/                   FSETP.GT.AND P6, PT, R114, 8.50705917302346158658e+37, PT ;
        /*5a10*/               @P5 FMUL R14, R14, 0.25 ;
        /*5a20*/                   FSEL R15, R90, 1, P5 ;
        /*5a30*/                   FSETP.GT.AND P5, PT, R97, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5a40*/                   LDSM.16.M88.4 R8, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5a50*/               @P6 FMUL R114, R114, 0.25 ;
        /*5a60*/                   MUFU.RCP R27, R114 ;
        /*5a70*/               @P5 FMUL R97, R97, 0.25 ;
        /*5a80*/                   FSEL R98, R90, 1, P6 ;
        /*5a90*/                   FMUL R24, R80, R83 ;
        /*5aa0*/                   FMUL R25, R85, R102 ;
        /*5ab0*/                   MUFU.RCP R23, R97 ;
        /*5ac0*/                   FADD R97, R26, 1 ;
        /*5ad0*/                   FMUL R26, R89, R96 ;
        /*5ae0*/                   FMUL R27, R27, R98 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5af0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5b00*/                   FSETP.GT.AND P0, PT, R95, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5b10*/                   STS.128 [R93], R24 ;
        /*5b20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5b30*/               @P0 FMUL R95, R95, 0.25 ;
        /*5b40*/                   MUFU.RCP R95, R95 ;
        /*5b50*/                   FMUL R21, R21, R22 ;
        /*5b60*/                   FMUL R20, R34, R81 ;
        /*5b70*/                   FSEL R22, R90.reuse, 1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5b80*/                   LDSM.16.M88.4 R24, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5b90*/                   FSEL R34, R90, 1, P0 ;
        /*5ba0*/                   FMUL R22, R23, R22 ;
        /*5bb0*/                   FMUL R23, R95, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5bc0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5bd0*/                   FADD R99, R99, 1 ;
        /*5be0*/                   FSETP.GT.AND P6, PT, R97, 8.50705917302346158658e+37, PT ;
        /*5bf0*/                   FSETP.GT.AND P4, PT, R99, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5c00*/                   STS.128 [R93], R20 ;
        /*5c10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5c20*/               @P6 FMUL R97, R97, 0.25 ;
        /*5c30*/               @P4 FMUL R99, R99, 0.25 ;
        /*5c40*/                   MUFU.RCP R14, R14 ;
        /*5c50*/                   MUFU.RCP R44, R99 ;
        /*5c60*/                   MUFU.RCP R97, R97 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5c70*/                   LDSM.16.M88.4 R28, [R94] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*5c80*/                   FSEL R81, R90.reuse, 1, P4 ;
        /*5c90*/                   FSEL R90, R90, 1, P6 ;
        /*5ca0*/                   FMUL R12, R13, R12 ;
        /*5cb0*/                   FMUL R13, R14, R15 ;
        /*5cc0*/                   FMUL R14, R44, R81 ;
        /*5cd0*/                   FMUL R15, R97, R90 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5ce0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*5cf0*/                   STS.128 [R93], R12 ;
        /*5d00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5d10*/                   PRMT R37, R17, 0x7632, R37 ;
        /*5d20*/                   SHF.L.U32 R83, R2, 0x10, RZ ;
        /*5d30*/                   PRMT R34, R18.reuse, 0x7632, R34 ;
        /*5d40*/                   SHF.L.U32 R81, R18, 0x10, RZ ;
        /*5d50*/                   PRMT R18, R37.reuse, 0x7632, R18 ;
        /*5d60*/                   SHF.L.U32 R37, R37, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5d70*/                   FMUL R22, R83, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5d80*/                   PRMT R72, R73, 0x7632, R72 ;
        /*5d90*/                   SHF.L.U32 R21, R68, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 304
        /*5da0*/                   LDSM.16.M88.4 R12, [R94] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5db0*/                   PRMT R20, R38.reuse, 0x7632, R20 ;
        /*5dc0*/                   SHF.L.U32 R23, R38, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5dd0*/                   FMUL R38, R37, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5de0*/                   SHF.L.U32 R72, R72, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5df0*/                   FFMA R37, R21, R52, R22 ;
        /*5e00*/                   FFMA R37, R72, R5, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5e10*/                   SHF.L.U32 R5, R34, 0x10, RZ ;
        /*5e20*/                   SHF.L.U32 R21, R18, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5e30*/                   FMUL R26, R5, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5e40*/                   IMAD.U32 R5, R20, 0x10000, RZ ;
        /*5e50*/                   SHF.L.U32 R6, R33, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5e60*/                   FFMA R21, R21, R54, R38 ;
        /*5e70*/                   FMUL R8, R105, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5e80*/                   SHF.L.U32 R0, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5e90*/                   FFMA R5, R5, R58, R26 ;
        /*5ea0*/                   FMUL R18, R81, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5eb0*/                   PRMT R73, R74, 0x7632, R73 ;
        /*5ec0*/                   IMAD.U32 R10, R35, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5ed0*/                   FFMA R7, R6, R7, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5ee0*/                   SHF.L.U32 R74, R74, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5ef0*/                   FFMA R75, R75, R48, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5f00*/                   SHF.L.U32 R103, R103, 0x10, RZ ;
        /*5f10*/                   IMAD.U32 R8, R17, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5f20*/                   FFMA R5, R0, R27, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5f30*/                   PRMT R2, R19, 0x7632, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5f40*/                   FFMA R55, R10, R55, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5f50*/                   SHF.L.U32 R6, R79, 0x10, RZ ;
        /*5f60*/                   PRMT R77, R82, 0x7632, R77 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5f70*/                   FFMA R9, R74, R9, R75 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5f80*/                   SHF.L.U32 R82, R82, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5f90*/                   FMUL R24, R103, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5fa0*/                   SHF.L.U32 R69, R69, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5fb0*/                   FFMA R8, R8, R59, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*5fc0*/                   SHF.L.U32 R7, R104, 0x10, RZ ;
        /*5fd0*/                   IMAD.U32 R19, R19, 0x10000, RZ ;
        /*5fe0*/                   PRMT R4, R39, 0x7632, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*5ff0*/                   FFMA R37, R6, R53, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*6000*/                   SHF.L.U32 R5, R2, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*6010*/                   FFMA R49, R82, R49, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*6020*/                   SHF.L.U32 R6, R73, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*6030*/                   FFMA R69, R69, R56, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*6040*/                   SHF.L.U32 R71, R71, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*6050*/                   FMUL R12, R7, R12 ;
        /*6060*/                   FMUL R28, R109, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*6070*/                   IMAD.U32 R9, R16, 0x10000, RZ ;
        /*6080*/                   SHF.L.U32 R7, R4, 0x10, RZ ;
        /*6090*/                   IMAD.U32 R39, R39, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*60a0*/                   FMUL R30, R19, R30 ;
        /*60b0*/                   FMUL R14, R5, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*60c0*/                   SHF.L.U32 R0, R77, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*60d0*/                   FFMA R25, R6, R25, R69 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*60e0*/                   SHF.L.U32 R88, R88, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*60f0*/                   FFMA R71, R71, R60, R28 ;
        /*6100*/                   FFMA R9, R9, R64, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*6110*/                   SHF.L.U32 R40, R40, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*6120*/                   FFMA R23, R23, R50, R18 ;
        /*6130*/                   FFMA R39, R39, R62, R30 ;
        /*6140*/                   FFMA R7, R7, R66, R14 ;
        /*6150*/                   FFMA R25, R0, R57, R25 ;
        /*6160*/                   FFMA R29, R92, R29, R71 ;
        /*6170*/                   FFMA R9, R88, R13, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*6180*/                   IMAD.U32 R36, R36, 0x10000, RZ ;
        /*6190*/                   SHF.L.U32 R0, R3, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*61a0*/                   FFMA R11, R32, R11, R23 ;
        /*61b0*/                   FFMA R31, R42, R31, R39 ;
        /*61c0*/                   FFMA R7, R40, R15, R7 ;
        /*61d0*/                   FMUL R45, R45, 0.25 ;
        /*61e0*/                   FMUL R2, R37, 0.25 ;
        /*61f0*/                   FFMA R29, R76, R61, R29 ;
        /*6200*/                   FFMA R9, R36, R65, R9 ;
        /*6210*/                   FFMA R11, R84, R51, R11 ;
        /*6220*/                   FFMA R31, R46, R63, R31 ;
        /*6230*/                   FFMA R0, R0, R67, R7 ;
	// Store only live token rows. On a skinny batch the dot still uses the tile shape.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 312
        /*6240*/                   F2FP.BF16.F32.PACK_AB R45, R2, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 310
        /*6250*/                   FMUL R47, R47, 0.25 ;
        /*6260*/                   FMUL R6, R55, 0.25 ;
        /*6270*/                   FMUL R78, R78, 0.25 ;
        /*6280*/                   FMUL R41, R41, 0.25 ;
        /*6290*/                   FMUL R49, R49, 0.25 ;
        /*62a0*/                   FMUL R2, R25, 0.25 ;
        /*62b0*/                   FMUL R29, R29, 0.25 ;
        /*62c0*/                   FMUL R4, R9, 0.25 ;
        /*62d0*/                   FMUL R70, R70, 0.25 ;
        /*62e0*/                   FMUL R43, R43, 0.25 ;
        /*62f0*/                   FMUL R11, R11, 0.25 ;
        /*6300*/                   FMUL R8, R8, 0.25 ;
        /*6310*/                   FMUL R31, R31, 0.25 ;
        /*6320*/                   FMUL R0, R0, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 312
        /*6330*/                   F2FP.BF16.F32.PACK_AB R13, R6, R47 ;
        /*6340*/                   F2FP.BF16.F32.PACK_AB R44, R41, R78 ;
        /*6350*/                   F2FP.BF16.F32.PACK_AB R46, R2, R49 ;
        /*6360*/                   F2FP.BF16.F32.PACK_AB R47, R4, R29 ;
        /*6370*/                   F2FP.BF16.F32.PACK_AB R12, R43, R70 ;
        /*6380*/                   F2FP.BF16.F32.PACK_AB R14, R8, R11 ;
        /*6390*/                   F2FP.BF16.F32.PACK_AB R15, R0, R31 ;
        /*63a0*/              @!P3 STG.E.128 desc[UR24][R110.64], R44 ;
        /*63b0*/              @!P2 STG.E.128 desc[UR24][R112.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 243
        /*63c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*63d0*/               @P1 BRA `(.L_x_11) ;
        /*63e0*/                   S2UR UR5, SR_CgaCtaId ;
        /*63f0*/                   UMOV UR4, 0xc0 ;
        /*6400*/                   NOP ;
        /*6410*/                   ULOP3.LUT UR14, UR14, 0xffff, URZ, 0xc0, !UPT ;
        /*6420*/                   USHF.R.U32.HI UR14, URZ, 0x5, UR14 ;
        /*6430*/                   ULEA UR6, UR5, UR4, 0x18 ;
        /*6440*/                   UMOV UR4, 0xf ;
        /*6450*/                   UMOV UR5, 0x1 ;
        /*6460*/                   USHF.L.U32 UR4, UR4, UR14, URZ ;
        /*6470*/                   USHF.L.U32 UR14, UR5, UR14, URZ ;
        /*6480*/                   LDS R0, [UR6+0x14] ;
        /*6490*/                   LOP3.LUT R0, R0, UR4, RZ, 0xc0, !PT ;
        /*64a0*/                   ISETP.NE.AND P0, PT, R0, UR4, PT ;
        /*64b0*/               @P0 BRA `(.L_x_12) ;
        /*64c0*/                   LDS R0, [UR6+0x18] ;
        /*64d0*/                   LOP3.LUT R0, R0, UR14, RZ, 0xc0, !PT ;
        /*64e0*/                   ISETP.NE.AND P0, PT, R0, UR14, PT ;
        /*64f0*/               @P0 BRA `(.L_x_13) ;
        /*6500*/                   S2R R2, SR_LANEID ;
        /*6510*/                   ULOP3.LUT UR4, URZ, UR4, URZ, 0x33, !UPT ;
        /*6520*/                   LOP3.LUT R0, RZ, UR14, RZ, 0x33, !PT ;
        /*6530*/                   VOTEU.ANY UR5, UPT, PT ;
        /*6540*/                   UFLO.U32 UR5, UR5 ;
        /*6550*/                   REDUX UR8, R0 ;
        /*6560*/                   MOV R4, UR4 ;
        /*6570*/                   UTCATOMSWS.AND URZ, UR4 ;
        /*6580*/                   REDUX UR7, R4 ;
        /*6590*/                   IMAD.U32 R3, RZ, RZ, UR8 ;
        /*65a0*/                   ISETP.EQ.U32.AND P0, PT, R2, UR5, PT ;
        /*65b0*/                   MOV R2, UR7 ;
        /*65c0*/               @P0 ATOMS.AND RZ, [UR6+0x14], R2 ;
        /*65d0*/               @P0 ATOMS.AND RZ, [UR6+0x18], R3 ;
        /*65e0*/                   BRA `(.L_x_11) ;
.L_x_13:
        /*65f0*/                   MOV R2, 0x6610 ;
        /*6600*/                   CALL.REL.NOINC `($__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc) ;
        /*6610*/                   BRA `(.L_x_11) ;
.L_x_12:
        /*6620*/                   MOV R2, 0x6640 ;
        /*6630*/                   CALL.REL.NOINC `($__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced) ;
.L_x_11:
        /*6640*/                   NOP ;
        /*6650*/                   EXIT ;
.L_x_8:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/hc.py", line 297
        /*6660*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P4, [UR16], R4 ;
        /*6670*/              @!P4 BRA `(.L_x_8) ;
        /*6680*/                   BRA `(.L_x_14) ;
.L_x_10:
        /*6690*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR20+0xc000], R5 ;
        /*66a0*/              @!P0 BRA `(.L_x_10) ;
        /*66b0*/                   BRA `(.L_x_15) ;
        .type           $__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc,@function
        .size           $__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc,($__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc - $__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc)
$__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc:
        /*66c0*/                   BPT.TRAP 0x1 ;
        /*66d0*/                   HFMA2 R3, -RZ, RZ, 0, 0 ;
        /*66e0*/                   RET.REL.NODEC R2 `(_hc_up_gate_mix_triton_kernel) ;
        .type           $__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc,@function
        .size           $__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc,($__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced - $__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc)
$__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc:
        /*66f0*/                   BPT.TRAP 0x1 ;
        /*6700*/                   MOV R3, 0x0 ;
        /*6710*/                   RET.REL.NODEC R2 `(_hc_up_gate_mix_triton_kernel) ;
        .type           $__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced,@function
        .size           $__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced,(.L_x_19 - $__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced)
$__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced:
        /*6720*/                   BPT.TRAP 0x1 ;
        /*6730*/                   HFMA2 R3, -RZ, RZ, 0, 0 ;
        /*6740*/                   RET.REL.NODEC R2 `(_hc_up_gate_mix_triton_kernel) ;
.L_x_16:
        /*6750*/                   BRA `(.L_x_16);
        /*6760*/                   NOP;
        /*6770*/                   NOP;
        /*6780*/                   NOP;
        /*6790*/                   NOP;
        /*67a0*/                   NOP;
        /*67b0*/                   NOP;
        /*67c0*/                   NOP;
        /*67d0*/                   NOP;
        /*67e0*/                   NOP;
        /*67f0*/                   NOP;
.L_x_19:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
