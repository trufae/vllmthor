// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
// PTX ptx/triton/_qsa_mqa_paged_prefill_kernel/32d5e71f.ptx
// PTX SHA-256 c9af3d9c709278da8cac9a945304bfa8f0984d1381d4cf452e9ed1f830dff046
// Resources are 52 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 40976 dynamic shared bytes/CTA at launch.
// Scores paged compressed keys for request-local ragged query tiles. The captured FP8 path uses Blackwell tcgen05 tensor memory and writes FP32 logits for a later top-k launch.
//
// Source phases
//   L125  Compiler-inserted tensor-memory allocation and synchronization can precede the ragged-grid early return.
//   L153  Clip request bounds to the current prefill workspace chunk. Empty or exhausted request tiles return.
//   L170  Reduce per-query visibility to limit the shared K loop; rows still have distinct causal write masks.
//   L187  Stage the request's tiled Q rows and indexer heads for reuse across K tiles.
//   L198  Loop over up to 16 key tiles per program, including page-table lookup and gathered key loads.
//   L220  FP8 QK dot, then ReLU and indexer head reduction. The captured code runs UTCQMMA and waits on barriers before consuming results.
//   L228  Store the visible FP32 scores. Top-k reads this materialized workspace.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._qsa_mqa_paged_prefill_kernel --------------------------
	.section	.text._qsa_mqa_paged_prefill_kernel,"ax",@progbits
	.align	128
        .global         _qsa_mqa_paged_prefill_kernel
        .type           _qsa_mqa_paged_prefill_kernel,@function
        .size           _qsa_mqa_paged_prefill_kernel,(.L_x_25 - _qsa_mqa_paged_prefill_kernel)
        .other          _qsa_mqa_paged_prefill_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_mqa_paged_prefill_kernel:
.text._qsa_mqa_paged_prefill_kernel:
	// Compiler-inserted tensor-memory allocation and synchronization can precede the ragged-grid early return.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 125
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   ISETP.GE.U32.AND P0, PT, R0, 0x20, PT ;
        /*0030*/                   VOTEU.ANY UP1, P0 ;
        /*0040*/                   BRA.U UP1, `(.L_x_0) ;
        /*0050*/                   S2UR UR6, SR_CgaCtaId ;
        /*0060*/                   UMOV UR4, 0xc0 ;
        /*0070*/                   NOP ;
        /*0080*/                   ULEA UR5, UR6, UR4, 0x18 ;
        /*0090*/                   UMOV UR4, 0x400 ;
        /*00a0*/                   ULEA UR4, UR6, UR4, 0x18 ;
        /*00b0*/                   LDS.U8 R2, [UR5+0x1c] ;
        /*00c0*/                   ISETP.NE.AND P0, PT, R2, RZ, PT ;
        /*00d0*/               @P0 BRA `(.L_x_1) ;
        /*00e0*/                   ELECT P0, URZ, PT ;
        /*00f0*/              @!P0 BRA `(.L_x_2) ;
        /*0100*/                   UMOV UR6, 0x4 ;
        /*0110*/                   IMAD.MOV.U32 R3, RZ, RZ, 0xf ;
        /*0120*/                   IMAD.MOV.U32 R5, RZ, RZ, 0x1 ;
        /*0130*/                   DEPBAR.LE SB1, 0x36 ;
        /*0140*/                   UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6 ;
        /*0150*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*0160*/                   BRA.U UP0, `(.L_x_3) ;
.L_x_4:
        /*0170*/                   NANOSLEEP 0x64 ;
        /*0180*/                   UMOV UR6, 0x4 ;
        /*0190*/                   DEPBAR.LE SB1, 0x36 ;
        /*01a0*/                   UTCATOMSWS.FIND_AND_SET.ALIGN UP0, UR6, UR6 ;
        /*01b0*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
        /*01c0*/                   BRA.U !UP0, `(.L_x_4) ;
.L_x_3:
        /*01d0*/                   SHF.L.U32 R3, R3, R2.reuse, RZ ;
        /*01e0*/                   SHF.L.U32 R4, R5, R2, RZ ;
        /*01f0*/                   IMAD.SHL.U32 R2, R2, 0x20, RZ ;
        /*0200*/                   ATOMS.OR RZ, [UR5+0x14], R3 ;
        /*0210*/                   ATOMS.OR RZ, [UR5+0x18], R4 ;
        /*0220*/                   STS [UR4], R2 ;
        /*0230*/                   BRA `(.L_x_2) ;
.L_x_1:
        /*0240*/                   IMAD.MOV.U32 R2, RZ, RZ, -0x1 ;
        /*0250*/                   STS [UR4], R2 ;
        /*0260*/                   MOV R2, 0x280 ;
        /*0270*/                   CALL.REL.NOINC `($__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc) ;
.L_x_2:
        /*0280*/                   WARPSYNC.ALL ;
.L_x_0:
        /*0290*/                   S2UR UR10, SR_CgaCtaId ;
        /*02a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*02b0*/                   UMOV UR7, 0x400 ;
	// Clip request bounds to the current prefill workspace chunk. Empty or exhausted request tiles return.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 153
        /*02c0*/                   S2UR UR9, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 157
        /*02d0*/                   LDCU.64 UR4, c[0x0][0x398] ;
        /*02e0*/                   LDCU.64 UR18, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 155
        /*02f0*/                   LDC.64 R2, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 125
        /*0300*/                   ULEA UR7, UR10, UR7, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 157
        /*0310*/                   ULEA UR4, UP0, UR9, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 125
        /*0320*/                   LDS R10, [UR7] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 157
        /*0330*/                   ULEA.HI.X UR5, UR9, UR5, URZ, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 125
        /*0340*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 157
        /*0350*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*0360*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 162
        /*0370*/                   S2R R6, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 155
        /*0380*/                   LDCU.64 UR4, c[0x0][0x3c8] ;
        /*0390*/                   LDG.E R2, desc[UR18][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 158
        /*03a0*/                   LDG.E R7, desc[UR18][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 161
        /*03b0*/                   LDG.E R9, desc[UR18][R4.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 155
        /*03c0*/                   UIADD3 UR4, UPT, UPT, UR5, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 125
        /*03d0*/                   R2UR UR8, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 158
        /*03e0*/                   IMAD.IADD R7, R7, 0x1, -R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 161
        /*03f0*/                   IMAD.IADD R8, R9, 0x1, -R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 155
        /*0400*/                   IMNMX R7, R7, UR5, !PT ;
        /*0410*/                   IMNMX R8, R8, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 162
        /*0420*/                   IMAD R6, R6, 0x20, R7 ;
        /*0430*/                   R2UR UR16, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 163
        /*0440*/                   ISETP.LE.AND P1, PT, R8, UR16, PT ;
        /*0450*/                   BRA.U UP1, `(.L_x_5) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 125
        /*0460*/                   ELECT P0, URZ, PT ;
        /*0470*/                   IMAD.MOV.U32 R2, RZ, RZ, 0x1 ;
        /*0480*/                   UMOV UR4, 0xc0 ;
        /*0490*/                   UVIRTCOUNT.DEALLOC.SMPOOL 0x80 ;
        /*04a0*/                   ULEA UR4, UR10, UR4, 0x18 ;
        /*04b0*/               @P0 STS.U8 [UR4+0x1c], R2 ;
.L_x_5:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 163
        /*04c0*/               @P1 BRA `(.L_x_6) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 171
        /*04d0*/                   LDCU.64 UR12, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 166
        /*04e0*/                   LOP3.LUT R2, R0, 0x1f, RZ, 0xc0, !PT ;
	// Reduce per-query visibility to limit the shared K loop; rows still have distinct causal write masks.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 170
        /*04f0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 167
        /*0500*/                   IADD3 R3, PT, PT, R2, UR16, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 169
        /*0510*/                   ISETP.GE.AND P0, PT, R3.reuse, R8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 171
        /*0520*/                   LEA R6, P1, R3, UR12, 0x2 ;
        /*0530*/                   LEA.HI.X.SX32 R7, R3, UR13, 0x2, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 170
        /*0540*/              @!P0 LDG.E R9, desc[UR18][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 166
        /*0550*/                   SHF.R.U32.HI R23, RZ, 0x4, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 170
        /*0560*/                   CS2R R2, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 166
        /*0570*/                   SGXT.U32 R23, R23, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 167
        /*0580*/                   IADD3 R23, PT, PT, R23, UR16, RZ ;
        /*0590*/                   IADD3 R22, PT, PT, R23.reuse, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 169
        /*05a0*/                   ISETP.GE.AND P1, PT, R23.reuse, R8.reuse, PT ;
        /*05b0*/                   ISETP.GE.AND P5, PT, R22, R8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 171
        /*05c0*/                   LEA R4, P0, R23, UR12, 0x2 ;
        /*05d0*/                   LEA.HI.X.SX32 R5, R23, UR13, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 170
        /*05e0*/              @!P1 LDG.E R3, desc[UR18][R4.64] ;
        /*05f0*/              @!P5 LDG.E R2, desc[UR18][R4.64+0x40] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 176
        /*0600*/                   S2UR UR6, SR_CTAID.Z ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 177
        /*0610*/                   USHF.L.U32 UR17, UR6, 0xa, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*0620*/                   REDUX.MAX.S32 UR29, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 177
        /*0630*/                   UISETP.GE.AND UP0, UPT, UR17, UR29, UPT ;
        /*0640*/                   BRA.U UP0, `(.L_x_6) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*0650*/                   LDCU.64 UR10, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 166
        /*0660*/                   SHF.R.U32.HI R4, RZ, 0x5, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 194
        /*0670*/                   IMAD.SHL.U32 R20, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 182
        /*0680*/                   SHF.R.U32.HI R6, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*0690*/                   LDCU.64 UR12, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 166
        /*06a0*/                   R2UR UR38, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 177
        /*06b0*/                   IMAD.U32 R21, RZ, RZ, UR17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*06c0*/                   LDC.64 R4, c[0x0][0x380] ;
        /*06d0*/                   LDCU UR15, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 182
        /*06e0*/                   SHF.R.U32.HI R40, RZ, 0x3, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 186
        /*06f0*/                   SHF.R.U32.HI R9, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 189
        /*0700*/                   LDCU.64 UR24, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 184
        /*0710*/                   SHF.R.U32.HI R6, RZ, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 182
        /*0720*/                   SGXT.U32 R40, R40, 0x5 ;
        /*0730*/                   USHF.L.U32 UR22, UR6, 0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 186
        /*0740*/                   SGXT.U32 R9, R9, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*0750*/                   UIMAD UR10, UR9, UR10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 184
        /*0760*/                   SGXT.U32 R7, R6, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 185
        /*0770*/                   UIADD3 UR20, UPT, UPT, UR16, 0x18, UR38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 182
        /*0780*/                   LOP3.LUT R6, R40, 0x20, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*0790*/                   ULEA UR9, UP0, UR10, UR12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 185
        /*07a0*/                   IADD3 R7, PT, PT, R7, UR16, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*07b0*/                   UIADD3 UR12, UPT, UPT, UR29, 0x3f, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 194
        /*07c0*/                   LOP3.LUT R41, R20, 0x70, RZ, 0xc0, !PT ;
        /*07d0*/                   UIMAD UR39, UR15, 0x110, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 185
        /*07e0*/                   IADD3 R13, PT, PT, R7.reuse, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*07f0*/                   USHF.R.S32.HI UR14, URZ, 0x1f, UR12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 193
        /*0800*/                   ISETP.GE.AND P0, PT, R7, R8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0810*/                   IMAD R17, R9, UR25, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 185
        /*0820*/                   LEA.HI R9, R6, UR16, RZ, 0x1e ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*0830*/                   ULEA.HI.X.SX32 UR10, UR10, UR13, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 189
        /*0840*/                   IMAD R7, R7, UR24, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0850*/                   UIADD3 UR13, UPT, UPT, UR39, 0x3f, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 189
        /*0860*/                   IMAD R15, R13, UR24, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0870*/                   ULEA.HI UR14, UR14, UR12, URZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 189
        /*0880*/                   IMAD R11, R9, UR24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 179
        /*0890*/                   UIADD3 UR4, UPT, UPT, UR22, 0x10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*08a0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*08b0*/                   USHF.R.S32.HI UR12, URZ, 0x1f, UR13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*08c0*/                   SHF.R.S32.HI R6, RZ, 0x1f, R7.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*08d0*/                   USHF.R.S32.HI UR14, URZ, 0x6, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*08e0*/                   IADD3 R14, P2, P6, R17.reuse, R4.reuse, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 189
        /*08f0*/                   UIMAD UR16, UR20, UR24, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0900*/                   SHF.R.S32.HI R10, RZ, 0x1f, R11.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0910*/                   ULEA.HI UR12, UR12, UR13, URZ, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0920*/                   IADD3 R24, P3, P4, R17.reuse, R4.reuse, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 179
        /*0930*/                   UISETP.LT.AND UP0, UPT, UR4, UR14, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0940*/                   IADD3.X R11, PT, PT, R12.reuse, R5.reuse, R6, P2, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0950*/                   USHF.R.S32.HI UR12, URZ, 0x6, UR12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0960*/                   IADD3.X R16, PT, PT, R12, R5, R10, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 179
        /*0970*/                   USEL UR4, UR4, UR14, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0980*/                   IADD3 R28, P2, P6, R17.reuse, UR16, R4 ;
        /*0990*/                   USHF.R.S32.HI UR21, URZ, 0x1f, UR16 ;
        /*09a0*/                   IADD3 R26, P3, P4, R17, R4, R15.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 180
        /*09b0*/                   UISETP.LT.AND UP0, UPT, UR12, UR4, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*09c0*/                   SHF.R.S32.HI R4, RZ, 0x1f, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*09d0*/                   CS2R R6, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*09e0*/                   LOP3.LUT R32, R40, R21, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*09f0*/                   CS2R R36, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0a00*/                   IADD3.X R27, PT, PT, R12.reuse, R5, R4, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0a10*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0a20*/                   IADD3.X R29, PT, PT, R12, UR21, R5, P2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 180
        /*0a30*/                   USEL UR21, UR12, UR4, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0a40*/                   IADD3 R10, P3, PT, R41, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0a50*/                   CS2R R4, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*0a60*/                   LOP3.LUT R33, R21, 0x20, R40, 0xfe, !PT ;
	// Loop over up to 16 key tiles per program, including page-table lookup and gathered key loads.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*0a70*/                   UISETP.GE.AND UP0, UPT, UR22, UR21, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0a80*/                   IADD3 R24, P4, PT, R41, R24, RZ ;
        /*0a90*/                   IMAD.X R11, RZ, RZ, R11, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*0aa0*/                   UIADD3 UR12, UPT, UPT, UR15, -0x1, URZ ;
        /*0ab0*/                   IMAD.HI.U32 R35, R32.reuse, 0xf0f0f1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 193
        /*0ac0*/                   ISETP.GE.AND P2, PT, R9, R8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*0ad0*/                   LDCU.64 UR24, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0ae0*/              @!P0 LDG.E.128 R4, desc[UR18][R10.64] ;
        /*0af0*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*0b00*/                   IMAD.HI.U32 R34, R33, 0xf0f0f1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*0b10*/                   IMNMX R9, R35, UR12, PT ;
        /*0b20*/                   LDCU.64 UR16, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0b30*/                   IMAD.X R25, RZ, RZ, R16, P4 ;
        /*0b40*/                   ISETP.LT.U32.AND P4, PT, R32, UR29, !P0 ;
        /*0b50*/                   LDCU.64 UR42, c[0x0][0x3a8] ;
        /*0b60*/                   IMNMX R12, R34, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*0b70*/                   LEA R14, P3, R9, UR9, 0x2 ;
        /*0b80*/                   ISETP.LT.U32.AND P0, PT, R33, UR29, !P0 ;
        /*0b90*/                   LEA R30, P6, R12.reuse, UR9, 0x2 ;
        /*0ba0*/                   LEA.HI.X.SX32 R15, R9, UR10, 0x2, P3 ;
        /*0bb0*/                   LEA.HI.X.SX32 R31, R12, UR10, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0bc0*/                   CS2R R10, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 193
        /*0bd0*/                   ISETP.LE.AND P3, PT, R8, UR20, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*0be0*/               @P4 LDG.E R36, desc[UR18][R14.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 193
        /*0bf0*/                   ISETP.GE.AND P6, PT, R13, R8, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0c00*/                   CS2R R8, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*0c10*/               @P0 LDG.E R37, desc[UR18][R30.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0c20*/              @!P2 LDG.E.128 R8, desc[UR18][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0c30*/                   IADD3 R26, P2, PT, R41, R26, RZ ;
        /*0c40*/                   IMAD.X R27, RZ, RZ, R27, P2 ;
        /*0c50*/                   IADD3 R28, P2, PT, R41, R28, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0c60*/                   CS2R R16, SRZ ;
        /*0c70*/                   CS2R R12, SRZ ;
        /*0c80*/                   CS2R R14, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 188
        /*0c90*/                   IMAD.X R29, RZ, RZ, R29, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0ca0*/              @!P6 LDG.E.128 R16, desc[UR18][R26.64] ;
        /*0cb0*/              @!P3 LDG.E.128 R12, desc[UR18][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*0cc0*/                   ELECT P2, URZ, PT ;
        /*0cd0*/                   ISETP.EQ.U32.AND P2, PT, RZ, UR38, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 202
        /*0ce0*/                   IMAD R32, R35, -0x110, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0cf0*/                   LOP3.LUT R25, R20, 0xff0, RZ, 0xc0, !PT ;
        /*0d00*/                   IMAD.SHL.U32 R24, R0, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 211
        /*0d10*/                   IMAD R29, R32, UR25, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 202
        /*0d20*/                   IMAD R31, R34, -0x110, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0d30*/                   LOP3.LUT R25, R25, 0x70, R24, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*0d40*/                   SHF.R.S32.HI R33, RZ, 0x1f, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 211
        /*0d50*/                   IMAD R31, R31, UR25, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*0d60*/                   VOTEU.ANY UP0, P2 ;
        /*0d70*/                   UMOV UR14, 0x1 ;
        /*0d80*/                   UIADD3 UR13, UPT, UPT, UR7, 0xa000, URZ ;
        /*0d90*/                   @UP0 UIADD3 UR14, UPT, UPT, -UR14, 0x100000, URZ ;
        /*0da0*/                   @UP0 USHF.L.U32 UR15, UR14, 0xb, URZ ;
        /*0db0*/                   @UP0 USHF.L.U32 UR14, UR14, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*0dc0*/                   IADD3 R42, PT, PT, R25, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*0dd0*/                   UIADD3 UR4, UPT, UPT, UR22, 0x1, URZ ;
	// Stage the request's tiled Q rows and indexer heads for reuse across K tiles.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 187
        /*0de0*/                   STS.128 [R25+UR7], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*0df0*/                   IMAD.WIDE R26, R36, UR24, RZ ;
        /*0e00*/                   IADD3 R26, P2, P3, R29, UR16, R26 ;
        /*0e10*/                   IMAD.WIDE R28, R37, UR24, RZ ;
        /*0e20*/                   SHF.R.S32.HI R5, RZ, 0x1f, R31 ;
        /*0e30*/                   IADD3.X R33, PT, PT, R33, UR17, R27, P2, P3 ;
        /*0e40*/                   IADD3 R6, P2, P3, R31, UR16, R28 ;
        /*0e50*/                   IADD3.X R28, PT, PT, R5, UR17, R29, P2, P3 ;
        /*0e60*/                   IADD3 R4, P2, PT, R41.reuse, R26, RZ ;
        /*0e70*/                   IADD3 R6, P3, PT, R41, R6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 187
        /*0e80*/                   STS.128 [R25+UR7+0x1000], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*0e90*/                   IMAD.X R5, RZ, RZ, R33, P2 ;
        /*0ea0*/                   IMAD.X R7, RZ, RZ, R28, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 187
        /*0eb0*/                   STS.128 [R25+UR7+0x2000], R16 ;
        /*0ec0*/                   STS.128 [R25+UR7+0x3000], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*0ed0*/                   FENCE.VIEW.ASYNC.S ;
        /*0ee0*/                   @UP0 SYNCS.EXCH.64 URZ, [UR13], UR14 ;
        /*0ef0*/                   @UP0 SYNCS.EXCH.64 URZ, [UR7+0xa008], UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*0f00*/              @!PT LDS RZ, [RZ] ;
        /*0f10*/              @!PT LDS RZ, [RZ] ;
        /*0f20*/              @!PT LDS RZ, [RZ] ;
        /*0f30*/                   LDGSTS.E.BYPASS.128 [R42+0x4000], desc[UR18][R4.64], P4 ;
        /*0f40*/                   LDGSTS.E.BYPASS.128 [R42+0x5000], desc[UR18][R6.64], P0 ;
        /*0f50*/                   LDGDEPBAR ;
        /*0f60*/                   DEPBAR.LE SB0, 0x0 ;
        /*0f70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*0f80*/                   USHF.L.U32 UR16, UR4, 0x6, URZ ;
	// FP8 QK dot, then ReLU and indexer head reduction. The captured code runs UTCQMMA and waits on barriers before consuming results.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*0f90*/              @!PT LDS RZ, [RZ] ;
        /*0fa0*/              @!PT LDS RZ, [RZ] ;
        /*0fb0*/              @!PT LDS RZ, [RZ] ;
        /*0fc0*/              @!PT LDS RZ, [RZ] ;
        /*0fd0*/                   MEMBAR.ALL.CTA ;
        /*0fe0*/                   FENCE.VIEW.ASYNC.S ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*0ff0*/                   LOP3.LUT R10, R40, UR16, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*1000*/                   UISETP.GE.AND UP0, UPT, UR4, UR21, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*1010*/                   IMAD.U32 R9, RZ, RZ, UR16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*1020*/                   IMAD.HI.U32 R11, R10.reuse, 0xf0f0f1, RZ ;
        /*1030*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*1040*/                   LOP3.LUT R12, R9, 0x20, R40, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*1050*/                   IMNMX R9, R11, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*1060*/                   ISETP.LT.U32.AND P2, PT, R10, UR29, !P0 ;
        /*1070*/                   IMAD.HI.U32 R13, R12, 0xf0f0f1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*1080*/                   LEA R8, P3, R9, UR9, 0x2 ;
        /*1090*/                   ISETP.LT.U32.AND P0, PT, R12, UR29, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*10a0*/                   IMAD.MOV.U32 R15, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*10b0*/                   IMNMX R4, R13, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*10c0*/                   LEA.HI.X.SX32 R9, R9, UR10, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*10d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*10e0*/                   LEA R6, P3, R4, UR9, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*10f0*/                   IMAD.MOV.U32 R17, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*1100*/                   LEA.HI.X.SX32 R7, R4, UR10, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*1110*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*1120*/               @P2 LDG.E R15, desc[UR18][R8.64] ;
        /*1130*/               @P0 LDG.E R17, desc[UR18][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 202
        /*1140*/                   IMAD R10, R11, -0x110, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 210
        /*1150*/                   USHF.R.S32.HI UR40, URZ, 0x1f, UR24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 202
        /*1160*/                   IMAD R12, R13, -0x110, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*1170*/                   UISETP.NE.U32.AND UP2, UPT, UR38, URZ, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 211
        /*1180*/                   IMAD R12, R12, UR25, RZ ;
        /*1190*/                   UISETP.GE.OR UP0, UPT, UR22, UR21, UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 168
        /*11a0*/                   IADD3 R23, PT, PT, R23, -UR5, RZ ;
        /*11b0*/                   IADD3 R22, PT, PT, R22, -UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*11c0*/                   IMAD R23, R23, UR11, RZ ;
        /*11d0*/                   IMAD R22, R22, UR11, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 210
        /*11e0*/                   SHF.R.S32.HI R14, RZ, 0x1f, R15 ;
        /*11f0*/                   SHF.R.S32.HI R8, RZ, 0x1f, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*1200*/                   IMAD R16, R14, UR24, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 211
        /*1210*/                   IMAD R14, R10, UR25, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*1220*/                   IMAD.WIDE.U32 R10, R15, UR24, R4 ;
        /*1230*/                   IMAD R15, R15, UR40, R16 ;
        /*1240*/                   IMAD R8, R8, UR24, RZ ;
        /*1250*/                   IADD3 R6, P3, P4, R41, R10, R14.reuse ;
        /*1260*/                   IMAD.IADD R11, R11, 0x1, R15 ;
        /*1270*/                   SHF.R.S32.HI R14, RZ, 0x1f, R14 ;
        /*1280*/                   IMAD.WIDE.U32 R4, R17, UR24, R4 ;
        /*1290*/                   IMAD R17, R17, UR40, R8 ;
        /*12a0*/                   IADD3.X R7, PT, PT, RZ, R11, R14, P3, P4 ;
        /*12b0*/                   IADD3 R4, P3, P4, R41, R4, R12.reuse ;
        /*12c0*/                   IMAD.IADD R5, R5, 0x1, R17 ;
        /*12d0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R12 ;
        /*12e0*/                   IADD3.X R5, PT, PT, RZ, R5, R12, P3, P4 ;
        /*12f0*/                   BRA.U UP0, `(.L_x_7) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*1300*/                   UIADD3 UR4, UPT, UPT, UR7, 0x4000, URZ ;
        /*1310*/                   USHF.R.U32.HI UR16, URZ, 0x4, UR7 ;
        /*1320*/                   USHF.R.U32.HI UR4, URZ, 0x4, UR4 ;
        /*1330*/                   USGXT.U32 UR16, UR16, 0xf ;
        /*1340*/                   USGXT.U32 UR14, UR4, 0xf ;
        /*1350*/                   UIADD3 UR32, UP3, UPT, UR16, 0x2, URZ ;
        /*1360*/                   UIADD3 UR34, UP0, UPT, UR14, 0x2, URZ ;
        /*1370*/                   UMOV UR4, URZ ;
        /*1380*/                   UMOV UR36, 0x0 ;
        /*1390*/                   UIADD3.X UR33, UPT, UPT, UR4, 0x40004040, URZ, UP3, !UPT ;
        /*13a0*/                   UIADD3.X UR35, UPT, UPT, UR4, 0x40004040, URZ, UP0, !UPT ;
        /*13b0*/                   UIADD3.64 UR24, UPT, UPT, UR32, 0x2, URZ ;
        /*13c0*/                   UIADD3.64 UR4, UPT, UPT, UR34, 0x2, URZ ;
        /*13d0*/                   UIADD3.64 UR30, UPT, UPT, UR32, 0x4, URZ ;
        /*13e0*/                   UIADD3.64 UR26, UPT, UPT, UR34, 0x4, URZ ;
        /*13f0*/                   UMOV UR37, 0x4200010 ;
        /*1400*/                   UMOV UR17, 0x40004040 ;
        /*1410*/                   UMOV UR15, 0x40004040 ;
        /*1420*/                   UTCQMMA gdesc[UR14], gdesc[UR16], tmem[UR8], tmem[UR36], idesc[UR37], !UPT ;
        /*1430*/                   UTCQMMA gdesc[UR34], gdesc[UR32], tmem[UR8], tmem[UR36], idesc[UR37], UPT ;
        /*1440*/                   UTCQMMA gdesc[UR4], gdesc[UR24], tmem[UR8], tmem[UR36], idesc[UR37], UPT ;
        /*1450*/                   UTCQMMA gdesc[UR26], gdesc[UR30], tmem[UR8], tmem[UR36], idesc[UR37], UPT ;
        /*1460*/                   UTCBAR [UR13], URZ ;
        /*1470*/                   NOP ;
.L_x_7:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*1480*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*1490*/                   UIADD3 UR41, UPT, UPT, UR21, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 197
        /*14a0*/                   IMAD.SHL.U32 R43, R0, 0x4, RZ ;
        /*14b0*/                   LEA R36, P3, R22.reuse, UR42, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*14c0*/                   USHF.L.U32 UR11, UR38, 0x15, URZ ;
        /*14d0*/                   SHF.R.S32.HI R8, RZ, 0x5, R0.reuse ;
        /*14e0*/                   UISETP.GE.AND UP0, UPT, UR22, UR41, UPT ;
        /*14f0*/                   LEA.HI.X.SX32 R37, R22, UR43, 0x2, P3 ;
        /*1500*/                   USHF.L.U32 UR20, UR38, 0x4, URZ ;
        /*1510*/                   SHF.R.U32.HI R44, RZ, 0x1, R0 ;
        /*1520*/                   UISETP.GE.AND UP3, UPT, UR22, UR21, UPT ;
        /*1530*/                   LOP3.LUT R45, R24, 0x80, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*1540*/                   UMOV UR4, URZ ;
        /*1550*/                   LOP3.LUT R43, R43, 0x3c, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*1560*/              @!PT LDS RZ, [RZ] ;
        /*1570*/              @!PT LDS RZ, [RZ] ;
        /*1580*/              @!PT LDS RZ, [RZ] ;
        /*1590*/                   LDGSTS.E.BYPASS.128 [R42+0x6000], desc[UR18][R6.64], P2 ;
        /*15a0*/                   LEA R38, P2, R23, UR42, 0x2 ;
        /*15b0*/                   LDGSTS.E.BYPASS.128 [R42+0x7000], desc[UR18][R4.64], P0 ;
        /*15c0*/                   LEA.HI.X.SX32 R39, R23, UR43, 0x2, P2 ;
        /*15d0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*15e0*/              @!PT LDS RZ, [RZ] ;
        /*15f0*/                   MEMBAR.ALL.CTA ;
        /*1600*/                   FENCE.VIEW.ASYNC.S ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*1610*/                   SHF.R.S32.HI R6, RZ, 0x2, R0 ;
        /*1620*/                   IMAD.SHL.U32 R4, R0, 0x20, RZ ;
        /*1630*/                   SGXT R5, R8, 0x1 ;
        /*1640*/                   SGXT R6, R6, 0x1 ;
        /*1650*/                   BRA.U UP0, `(.L_x_8) ;
        /*1660*/                   USHF.R.U32.HI UR28, URZ, 0x4, UR7 ;
        /*1670*/                   LOP3.LUT R7, R4, 0x300, RZ, 0xc0, !PT ;
        /*1680*/                   ULOP3.LUT UR22, UR20, 0x40, URZ, 0xc0, !UPT ;
        /*1690*/                   LOP3.LUT R9, R6, 0x1040, RZ, 0xc0, !PT ;
        /*16a0*/                   USGXT.U32 UR28, UR28, 0xf ;
        /*16b0*/                   LOP3.LUT R4, R7, 0x870, R20.reuse, 0xf8, !PT ;
        /*16c0*/                   UMOV UR4, URZ ;
        /*16d0*/                   UIMAD.WIDE.U32 UR14, UR6, 0x400, URZ ;
        /*16e0*/                   LOP3.LUT R9, R9, 0x7b0, R20, 0xf8, !PT ;
        /*16f0*/                   UIADD3 UR30, UP0, UPT, UR28, 0x2, URZ ;
        /*1700*/                   LOP3.LUT R4, R4, 0x1040, R5, 0x78, !PT ;
        /*1710*/                   UIMAD.WIDE.U32 UR16, UR6, 0x10, URZ ;
        /*1720*/                   LOP3.LUT R44, R9, 0x40, R44, 0x78, !PT ;
        /*1730*/                   UIADD3 UR27, UPT, UPT, UR21, -0x2, URZ ;
        /*1740*/                   IADD3 R45, PT, PT, R4, UR7, R45 ;
        /*1750*/                   ULOP3.LUT UR21, UR11, 0x600000, URZ, 0xc0, !UPT ;
        /*1760*/                   LOP3.LUT R46, R0, 0xf, RZ, 0xc0, !PT ;
        /*1770*/                   UIADD3.X UR31, UPT, UPT, UR4, 0x40004040, URZ, UP0, !UPT ;
        /*1780*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
        /*1790*/                   UIADD3 UR34, UP0, UPT, UR30, 0x2, URZ ;
        /*17a0*/                   UIADD3 UR36, UP4, UPT, UR30, 0x4, URZ ;
        /*17b0*/                   UIADD3 UR21, UPT, UPT, UR22, UR21, UR8 ;
        /*17c0*/                   UMOV UR23, 0x1 ;
        /*17d0*/                   UMOV UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*17e0*/                   LDCU.64 UR32, c[0x0][0x3b8] ;
        /*17f0*/                   UIADD3.X UR35, UPT, UPT, UR31, URZ, URZ, UP0, !UPT ;
        /*1800*/                   UIADD3.X UR37, UPT, UPT, UR31, URZ, URZ, UP4, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*1810*/                   UMOV UR6, URZ ;
        /*1820*/                   UMOV UR25, UR14 ;
        /*1830*/                   UMOV UR26, UR15 ;
        /*1840*/                   UMOV UR22, UR16 ;
        /*1850*/                   UMOV UR24, UR17 ;
.L_x_11:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*1860*/                   SHF.L.U32 R6, R6, 0x1f, RZ ;
        /*1870*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR13], R6 ;
        /*1880*/              @!P0 BRA `(.L_x_9) ;
.L_x_20:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*1890*/                   LDTM.16dp32bit_t0_t15.x32 R4, tmem[UR21] ;
        /*18a0*/                   LDTM.16dp32bit_t16_t31.x32 R4, tmem[UR21+0x20] ;
        /*18b0*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*18c0*/                   UIADD3 UR5, UPT, UPT, UR5, 0x1, URZ ;
        /*18d0*/                   ULEA UR13, UR23, UR7, 0x3 ;
        /*18e0*/                   UISETP.GT.AND UP0, UPT, UR5, 0x1, UPT ;
        /*18f0*/                   UIADD3 UR13, UPT, UPT, UR13, 0xa000, URZ ;
        /*1900*/                   USEL UR5, UR5, URZ, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*1910*/                   UMOV UR4, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1920*/                   FMNMX R47, RZ, R6, !PT ;
        /*1930*/                   FMNMX R6, RZ, R7, !PT ;
        /*1940*/                   FMNMX R7, RZ, R10, !PT ;
        /*1950*/                   FMNMX R10, RZ, R11, !PT ;
        /*1960*/                   FMNMX R11, RZ, R14, !PT ;
        /*1970*/                   FMNMX R14, RZ, R15, !PT ;
        /*1980*/                   FMNMX R15, RZ, R18, !PT ;
        /*1990*/                   FMNMX R18, RZ, R19, !PT ;
        /*19a0*/                   FMNMX R19, RZ, R22, !PT ;
        /*19b0*/                   FMNMX R22, RZ, R23, !PT ;
        /*19c0*/                   FMNMX R23, RZ, R26, !PT ;
        /*19d0*/                   FMNMX R26, RZ, R27, !PT ;
        /*19e0*/                   FMNMX R27, RZ, R30, !PT ;
        /*19f0*/                   FMNMX R16, RZ, R16, !PT ;
        /*1a00*/                   FMNMX R30, RZ, R31, !PT ;
        /*1a10*/                   FMNMX R4, RZ, R4, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a20*/                   FADD R15, R16, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1a30*/                   FMNMX R5, RZ, R5, !PT ;
        /*1a40*/                   FMNMX R8, RZ, R8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a50*/                   FADD R4, R4, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1a60*/                   FMNMX R9, RZ, R9, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a70*/                   FADD R5, R5, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1a80*/                   FMNMX R12, RZ, R12, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1a90*/                   FADD R7, R8, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1aa0*/                   FMNMX R13, RZ, R13, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1ab0*/                   FADD R10, R9, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1ac0*/                   FMNMX R17, RZ, R17, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1ad0*/                   FADD R11, R12, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1ae0*/                   FMNMX R20, RZ, R20, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1af0*/                   FADD R14, R13, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1b00*/                   FMNMX R31, RZ, R34, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1b10*/                   FADD R18, R17, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1b20*/                   FMNMX R21, RZ, R21, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1b30*/                   FADD R16, R20, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1b40*/                   FMNMX R24, RZ, R24, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1b50*/                   FADD R12, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1b60*/                   FMNMX R25, RZ, R25, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1b70*/                   FADD R21, R21, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1b80*/                   FMNMX R28, RZ, R28, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1b90*/                   FADD R17, R24, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1ba0*/                   FMNMX R29, RZ, R29, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1bb0*/                   FADD R26, R25, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1bc0*/                   FMNMX R32, RZ, R32, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1bd0*/                   FADD R27, R28, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1be0*/                   FMNMX R33, RZ, R33, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1bf0*/                   FADD R30, R29, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*1c00*/                   FMNMX R34, RZ, R35, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1c10*/                   FADD R19, R32, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1c20*/                   FADD R13, R7, R10 ;
        /*1c30*/                   FADD R14, R11, R14 ;
        /*1c40*/                   FADD R15, R15, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1c50*/                   FADD R34, R33, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1c60*/                   FADD R16, R16, R21 ;
        /*1c70*/                   FADD R17, R17, R26 ;
        /*1c80*/                   FADD R18, R27, R30 ;
        /*1c90*/                   FADD R19, R19, R34 ;
	// Store the visible FP32 scores. Top-k reads this materialized workspace.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*1ca0*/                   STSM.16.M88.4 [R45+0x8000], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*1cb0*/                   IMAD.MOV.U32 R23, RZ, RZ, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*1cc0*/                   IADD3 R22, P0, PT, R43, UR25, RZ ;
        /*1cd0*/                   IMAD.U32 R21, RZ, RZ, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*1ce0*/                   STSM.16.M88.4 [R45+0x8400], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*1cf0*/                   IMAD R23, R46, R23, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*1d00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*1d10*/                   LEA.HI.X.SX32 R21, R21, RZ, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 225
        /*1d20*/                   IADD3 R20, PT, PT, R23.reuse, 0x1, RZ ;
        /*1d30*/                   ISETP.LT.AND P3, PT, R23.reuse, R3.reuse, !P1 ;
        /*1d40*/                   ISETP.LT.AND P4, PT, R20, R3, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*1d50*/                   IMAD.WIDE R12, R23.reuse, 0x4, R38 ;
        /*1d60*/                   ISETP.LT.AND P3, PT, R23.reuse, UR39, P3 ;
        /*1d70*/                   ISETP.LT.AND P4, PT, R23.reuse, UR39, P4 ;
        /*1d80*/                   IMAD.SHL.U32 R19, R22, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 225
        /*1d90*/                   IADD3 R16, PT, PT, R23, 0x2, RZ ;
        /*1da0*/                   IADD3 R17, PT, PT, R23.reuse, 0x3, RZ ;
        /*1db0*/                   ISETP.LT.AND P0, PT, R16, R3.reuse, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*1dc0*/                   SHF.L.U64.HI R21, R22, 0x2, R21 ;
        /*1dd0*/                   ISETP.LT.AND P0, PT, R23, UR39, P0 ;
        /*1de0*/                   IADD3 R14, P6, PT, R19, R38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*1df0*/                   LDS.128 R8, [R44+UR7+0x8000] ;
        /*1e00*/                   ISETP.LT.AND P2, PT, R17, R3, !P1 ;
        /*1e10*/                   LDS.128 R4, [R44+UR7+0x8800] ;
        /*1e20*/                   ISETP.LT.AND P2, PT, R23, UR39, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*1e30*/                   IMAD.X R15, R21, 0x1, R39, P6 ;
        /*1e40*/                   ISETP.LT.AND P6, PT, R23, R2, !P5 ;
        /*1e50*/                   ISETP.LT.AND P6, PT, R23, UR39, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*1e60*/               @P3 STG.E desc[UR18][R12.64], R8 ;
        /*1e70*/                   ISETP.LT.AND P3, PT, R20, R2, !P5 ;
        /*1e80*/               @P4 STG.E desc[UR18][R14.64+0x4], R9 ;
        /*1e90*/                   ISETP.LT.AND P4, PT, R16, R2.reuse, !P5 ;
        /*1ea0*/                   ISETP.LT.AND P3, PT, R23, UR39, P3 ;
        /*1eb0*/               @P0 STG.E desc[UR18][R14.64+0x8], R10 ;
        /*1ec0*/                   ISETP.LT.AND P0, PT, R17, R2, !P5 ;
        /*1ed0*/                   ISETP.LT.AND P4, PT, R23.reuse, UR39, P4 ;
        /*1ee0*/               @P2 STG.E desc[UR18][R14.64+0xc], R11 ;
        /*1ef0*/                   ISETP.LT.AND P0, PT, R23, UR39, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*1f00*/                   IADD3 R12, P2, PT, R19, R36, RZ ;
        /*1f10*/                   IMAD.WIDE R8, R23, 0x4, R36 ;
        /*1f20*/                   IMAD.X R13, R21, 0x1, R37, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*1f30*/               @P6 STG.E desc[UR18][R8.64], R4 ;
        /*1f40*/               @P3 STG.E desc[UR18][R12.64+0x4], R5 ;
        /*1f50*/               @P4 STG.E desc[UR18][R12.64+0x8], R6 ;
        /*1f60*/               @P0 STG.E desc[UR18][R12.64+0xc], R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*1f70*/                   DEPBAR.LE SB0, 0x0 ;
        /*1f80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*1f90*/              @!PT LDS RZ, [RZ] ;
        /*1fa0*/              @!PT LDS RZ, [RZ] ;
        /*1fb0*/              @!PT LDS RZ, [RZ] ;
        /*1fc0*/              @!PT LDS RZ, [RZ] ;
        /*1fd0*/                   MEMBAR.ALL.CTA ;
        /*1fe0*/                   FENCE.VIEW.ASYNC.S ;
        /*1ff0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2000*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2010*/                   BRA.U UP2, `(.L_x_10) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*2020*/                   ULEA UR6, UR5, UR7, 0xd ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2030*/                   UMOV UR16, UR28 ;
        /*2040*/                   UMOV UR17, 0x40004040 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*2050*/                   UIADD3 UR6, UPT, UPT, UR6, 0x4000, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2060*/                   UMOV UR48, 0x0 ;
        /*2070*/                   UMOV UR49, 0x4200010 ;
        /*2080*/                   USHF.R.U32.HI UR6, URZ, 0x4, UR6 ;
        /*2090*/                   UMOV UR15, 0x40004040 ;
        /*20a0*/                   USGXT.U32 UR14, UR6, 0xf ;
        /*20b0*/                   UMOV UR6, URZ ;
        /*20c0*/                   UIADD3 UR42, UP0, UPT, UR14, 0x2, URZ ;
        /*20d0*/                   UIADD3.X UR43, UPT, UPT, UR6, 0x40004040, URZ, UP0, !UPT ;
        /*20e0*/                   UTCQMMA gdesc[UR14], gdesc[UR16], tmem[UR8], tmem[UR48], idesc[UR49], !UPT ;
        /*20f0*/                   UIADD3 UR44, UP0, UPT, UR42, 0x2, URZ ;
        /*2100*/                   UIADD3 UR46, UP4, UPT, UR42, 0x4, URZ ;
        /*2110*/                   UIADD3.X UR45, UPT, UPT, UR43, URZ, URZ, UP0, !UPT ;
        /*2120*/                   UIADD3.X UR47, UPT, UPT, UR43, URZ, URZ, UP4, !UPT ;
        /*2130*/                   UTCQMMA gdesc[UR42], gdesc[UR30], tmem[UR8], tmem[UR48], idesc[UR49], UPT ;
        /*2140*/                   UTCQMMA gdesc[UR44], gdesc[UR34], tmem[UR8], tmem[UR48], idesc[UR49], UPT ;
        /*2150*/                   UTCQMMA gdesc[UR46], gdesc[UR36], tmem[UR8], tmem[UR48], idesc[UR49], UPT ;
        /*2160*/                   UTCBAR [UR13], URZ ;
        /*2170*/                   NOP ;
.L_x_10:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*2180*/                   IADD3 R17, P0, PT, R40, UR25, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2190*/                   UISETP.GE.U32.AND UP0, UPT, UR22, UR27, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*21a0*/                   IMAD.MOV.U32 R13, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*21b0*/                   IADD3 R19, P3, PT, R17, 0x80, RZ ;
        /*21c0*/                   IMAD.X R5, RZ, RZ, UR26, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*21d0*/                   UISETP.GE.U32.AND.EX UP0, UPT, UR24, URZ, UPT, UP0 ;
        /*21e0*/                   ISETP.LT.U32.AND P0, PT, R19.reuse, UR29, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*21f0*/                   IMAD.HI.U32 R4, R19, -0xf0f0f0f, RZ ;
        /*2200*/                   PLOP3.LUT P2, PT, PT, PT, UP0, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*2210*/                   IMAD.X R6, RZ, RZ, R5.reuse, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 200
        /*2220*/                   IADD3 R17, P3, PT, R17, 0xa0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*2230*/                   SHF.R.U32.HI R10, RZ, 0x8, R4 ;
        /*2240*/                   ISETP.LT.AND.EX P0, PT, R6, RZ, P2, P0 ;
        /*2250*/                   IMAD.HI.U32 R4, R17.reuse, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2260*/                   IMNMX R7, R10, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*2270*/                   ISETP.LT.U32.AND P2, PT, R17, UR29, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 200
        /*2280*/                   IMAD.X R5, RZ, RZ, R5, P3 ;
        /*2290*/                   PLOP3.LUT P3, PT, PT, PT, UP0, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 201
        /*22a0*/                   SHF.R.U32.HI R12, RZ, 0x8, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*22b0*/                   LEA R6, P4, R7, UR9, 0x2 ;
        /*22c0*/                   ISETP.LT.AND.EX P2, PT, R5, RZ, P3, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*22d0*/                   IMNMX R4, R12, UR12, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*22e0*/                   LEA.HI.X.SX32 R7, R7, UR10, 0x2, P4 ;
        /*22f0*/                   LEA R8, P3, R4, UR9, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*2300*/                   IMAD.MOV.U32 R15, RZ, RZ, RZ ;
        /*2310*/               @P0 LDG.E R13, desc[UR18][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 204
        /*2320*/                   LEA.HI.X.SX32 R9, R4, UR10, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*2330*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 203
        /*2340*/               @P2 LDG.E R15, desc[UR18][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 202
        /*2350*/                   IMAD R14, R10, -0x110, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2360*/                   UIADD3 UR23, UPT, UPT, UR23, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 202
        /*2370*/                   IMAD R12, R12, -0x110, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2380*/                   UIADD3 UR22, UP5, UPT, UR22, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 211
        /*2390*/                   IMAD R14, R14, UR33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*23a0*/                   UISETP.GT.AND UP0, UPT, UR23, 0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*23b0*/                   UIADD3.X UR24, UPT, UPT, URZ, UR24, URZ, UP5, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*23c0*/                   USEL UR23, UR23, URZ, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 211
        /*23d0*/                   IMAD R8, R12, UR33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*23e0*/                   USEL UR6, URZ, 0x1, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*23f0*/                   UISETP.NE.U32.AND UP0, UPT, UR41, UR22, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*2400*/                   IMAD.U32 R9, RZ, RZ, UR23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2410*/                   UIADD3 UR25, UP4, UPT, UR25, 0x40, URZ ;
        /*2420*/                   UISETP.NE.U32.AND.EX UP0, UPT, URZ, UR24, UPT, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*2430*/                   IMAD R9, R9, 0x2000, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2440*/                   UIADD3.X UR26, UPT, UPT, URZ, UR26, URZ, UP4, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2450*/                   ULOP3.LUT UR6, UR4, UR6, URZ, 0x3c, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*2460*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 210
        /*2470*/                   SHF.R.S32.HI R11, RZ, 0x1f, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*2480*/                   IMAD R16, R11, UR32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 210
        /*2490*/                   SHF.R.S32.HI R7, RZ, 0x1f, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*24a0*/                   IMAD.WIDE.U32 R10, R13, UR32, R4 ;
        /*24b0*/                   IMAD R13, R13, UR40, R16 ;
        /*24c0*/                   IADD3 R6, P3, P4, R41, R10, R14.reuse ;
        /*24d0*/                   IMAD R10, R7, UR32, RZ ;
        /*24e0*/                   SHF.R.S32.HI R14, RZ, 0x1f, R14 ;
        /*24f0*/                   IMAD.IADD R11, R11, 0x1, R13 ;
        /*2500*/                   IMAD.WIDE.U32 R4, R15, UR32, R4 ;
        /*2510*/                   IADD3.X R7, PT, PT, RZ, R11, R14, P3, P4 ;
        /*2520*/                   IMAD R15, R15, UR40, R10 ;
        /*2530*/                   IADD3 R4, P3, P4, R41, R4, R8.reuse ;
        /*2540*/                   SHF.R.S32.HI R8, RZ, 0x1f, R8 ;
        /*2550*/                   IMAD.IADD R5, R5, 0x1, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*2560*/              @!PT LDS RZ, [RZ] ;
        /*2570*/              @!PT LDS RZ, [RZ] ;
        /*2580*/              @!PT LDS RZ, [RZ] ;
        /*2590*/                   LDGSTS.E.BYPASS.128 [R9+0x4000], desc[UR18][R6.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 209
        /*25a0*/                   IADD3.X R5, PT, PT, RZ, R5, R8, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*25b0*/                   LDGSTS.E.BYPASS.128 [R9+0x5000], desc[UR18][R4.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*25c0*/                   IMAD.U32 R6, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 208
        /*25d0*/                   LDGDEPBAR ;
        /*25e0*/                   BRA.U UP0, `(.L_x_11) ;
        /*25f0*/                   IMAD.U32 R21, RZ, RZ, UR25 ;
.L_x_8:
        /*2600*/                   BRA.U UP3, `(.L_x_12) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 199
        /*2610*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*2620*/                   IMAD.IADD R40, R43, 0x1, R21 ;
        /*2630*/                   SHF.L.U32 R4, R4, 0x1f, RZ ;
        /*2640*/                   IADD3 R41, PT, PT, R40.reuse, 0x1, RZ ;
        /*2650*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR13], R4 ;
        /*2660*/                   IADD3 R45, PT, PT, R40.reuse, 0x2, RZ ;
        /*2670*/                   IADD3 R43, PT, PT, R40, 0x3, RZ ;
        /*2680*/              @!P0 BRA `(.L_x_13) ;
.L_x_21:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2690*/                   ULOP3.LUT UR11, UR11, 0x600000, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*26a0*/                   IMAD.SHL.U32 R42, R0.reuse, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*26b0*/                   ULOP3.LUT UR20, UR20, 0x40, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 194
        /*26c0*/                   IMAD.SHL.U32 R49, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*26d0*/                   SHF.R.S32.HI R47, RZ, 0x5, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*26e0*/                   UIADD3 UR11, UPT, UPT, UR20, UR11, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*26f0*/                   LOP3.LUT R42, R42, 0x300, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2700*/                   SHF.R.S32.HI R44, RZ, 0x2, R0 ;
        /*2710*/                   SGXT R47, R47, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2720*/                   LOP3.LUT R42, R42, 0x870, R49, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2730*/                   LDTM.16dp32bit_t0_t15.x32 R4, tmem[UR11] ;
        /*2740*/                   LDTM.16dp32bit_t16_t31.x32 R4, tmem[UR11+0x20] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2750*/                   SGXT R44, R44, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 220
        /*2760*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2770*/                   LOP3.LUT R47, R42, 0x1040, R47, 0x78, !PT ;
        /*2780*/                   LOP3.LUT R42, R44, 0x1040, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 190
        /*2790*/                   IMAD.SHL.U32 R44, R0, 0x2, RZ ;
        /*27a0*/                   ISETP.LT.AND P2, PT, R41, R3, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*27b0*/                   LOP3.LUT R42, R42, 0x7b0, R49, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*27c0*/                   LOP3.LUT R44, R44, 0x80, RZ, 0xc0, !PT ;
        /*27d0*/                   ISETP.LT.AND P0, PT, R40.reuse, R3, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*27e0*/                   IADD3 R44, PT, PT, R47, UR7, R44 ;
        /*27f0*/                   ISETP.LT.AND P2, PT, R40.reuse, UR39, P2 ;
        /*2800*/                   ISETP.LT.AND P3, PT, R40, UR39, P0 ;
        /*2810*/                   ISETP.LT.AND P0, PT, R45, R3.reuse, !P1 ;
        /*2820*/                   ISETP.LT.AND P1, PT, R43, R3, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2830*/                   FMNMX R49, RZ, R6, !PT ;
        /*2840*/                   FMNMX R6, RZ, R7, !PT ;
        /*2850*/                   FMNMX R7, RZ, R10, !PT ;
        /*2860*/                   FMNMX R10, RZ, R11, !PT ;
        /*2870*/                   FMNMX R11, RZ, R14, !PT ;
        /*2880*/                   FMNMX R14, RZ, R15, !PT ;
        /*2890*/                   FMNMX R15, RZ, R18, !PT ;
        /*28a0*/                   FMNMX R18, RZ, R19, !PT ;
        /*28b0*/                   FMNMX R19, RZ, R22, !PT ;
        /*28c0*/                   FMNMX R22, RZ, R23, !PT ;
        /*28d0*/                   FMNMX R23, RZ, R26, !PT ;
        /*28e0*/                   FMNMX R26, RZ, R27, !PT ;
        /*28f0*/                   FMNMX R27, RZ, R30, !PT ;
        /*2900*/                   FMNMX R16, RZ, R16, !PT ;
        /*2910*/                   FMNMX R30, RZ, R31, !PT ;
        /*2920*/                   FMNMX R4, RZ, R4, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2930*/                   FADD R15, R16, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2940*/                   FMNMX R5, RZ, R5, !PT ;
        /*2950*/                   FMNMX R8, RZ, R8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2960*/                   FADD R4, R4, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2970*/                   FMNMX R9, RZ, R9, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2980*/                   FADD R5, R5, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2990*/                   FMNMX R12, RZ, R12, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*29a0*/                   FADD R7, R8, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*29b0*/                   FMNMX R13, RZ, R13, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*29c0*/                   FADD R10, R9, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*29d0*/                   FMNMX R17, RZ, R17, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*29e0*/                   FADD R11, R12, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*29f0*/                   FMNMX R20, RZ, R20, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a00*/                   FADD R14, R13, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2a10*/                   FMNMX R31, RZ, R34, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a20*/                   FADD R18, R17, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2a30*/                   FMNMX R21, RZ, R21, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a40*/                   FADD R16, R20, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2a50*/                   FMNMX R24, RZ, R24, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2a60*/                   FADD R12, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2a70*/                   FMNMX R25, RZ, R25, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2a80*/                   FADD R21, R21, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2a90*/                   FMNMX R28, RZ, R28, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2aa0*/                   FADD R17, R24, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2ab0*/                   FMNMX R29, RZ, R29, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ac0*/                   FADD R26, R25, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2ad0*/                   FMNMX R32, RZ, R32, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2ae0*/                   FADD R27, R28, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2af0*/                   FMNMX R33, RZ, R33, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b00*/                   FADD R30, R29, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 222
        /*2b10*/                   FMNMX R34, RZ, R35, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b20*/                   FADD R19, R32, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b30*/                   FADD R13, R7, R10 ;
        /*2b40*/                   FADD R14, R11, R14 ;
        /*2b50*/                   FADD R15, R15, R18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*2b60*/                   FADD R34, R33, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*2b70*/                   FADD R16, R16, R21 ;
        /*2b80*/                   FADD R17, R17, R26 ;
        /*2b90*/                   FADD R18, R27, R30 ;
        /*2ba0*/                   FADD R19, R19, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2bb0*/                   STSM.16.M88.4 [R44], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2bc0*/                   SHF.R.U32.HI R5, RZ, 0x1, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*2bd0*/                   IMAD.MOV.U32 R20, RZ, RZ, R38 ;
        /*2be0*/                   ISETP.LT.AND P4, PT, R45, R2, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2bf0*/                   STSM.16.M88.4 [R44+0x400], R16 ;
        /*2c00*/                   LOP3.LUT R42, R42, 0x40, R5, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*2c10*/                   IMAD.MOV.U32 R21, RZ, RZ, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2c20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2c30*/                   ISETP.LT.AND P0, PT, R40.reuse, UR39, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*2c40*/                   IMAD.WIDE R20, R40.reuse, 0x4, R20 ;
        /*2c50*/                   ISETP.LT.AND P1, PT, R40, UR39, P1 ;
        /*2c60*/                   ISETP.LT.AND P4, PT, R40.reuse, UR39, P4 ;
        /*2c70*/                   LEA R12, P6, R41.reuse, R36, 0x2 ;
        /*2c80*/                   IMAD.MOV.U32 R14, RZ, RZ, R36 ;
        /*2c90*/                   IMAD.MOV.U32 R15, RZ, RZ, R37 ;
        /*2ca0*/                   LEA.HI.X.SX32 R13, R41, R37, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2cb0*/                   LDS.128 R8, [R42+UR7] ;
        /*2cc0*/                   LDS.128 R4, [R42+UR7+0x800] ;
        /*2cd0*/               @P2 STG.E desc[UR18][R20.64+0x4], R9 ;
        /*2ce0*/                   ISETP.LT.AND P2, PT, R40, R2, !P5 ;
        /*2cf0*/               @P3 STG.E desc[UR18][R20.64], R8 ;
        /*2d00*/                   ISETP.LT.AND P3, PT, R41, R2.reuse, !P5 ;
        /*2d10*/                   ISETP.LT.AND P5, PT, R43, R2, !P5 ;
        /*2d20*/               @P0 STG.E desc[UR18][R20.64+0x8], R10 ;
        /*2d30*/                   ISETP.LT.AND P2, PT, R40.reuse, UR39, P2 ;
        /*2d40*/                   ISETP.LT.AND P3, PT, R40.reuse, UR39, P3 ;
        /*2d50*/               @P1 STG.E desc[UR18][R20.64+0xc], R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*2d60*/                   LEA R2, P6, R45.reuse, R36, 0x2 ;
        /*2d70*/                   ISETP.LT.AND P5, PT, R40.reuse, UR39, P5 ;
        /*2d80*/                   IMAD.WIDE R40, R40, 0x4, R14 ;
        /*2d90*/                   LEA.HI.X.SX32 R3, R45, R37, 0x2, P6 ;
        /*2da0*/                   LEA R8, P6, R43, R36, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2db0*/               @P2 STG.E desc[UR18][R40.64], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 229
        /*2dc0*/                   LEA.HI.X.SX32 R9, R43, R37, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 228
        /*2dd0*/               @P3 STG.E desc[UR18][R12.64], R5 ;
        /*2de0*/               @P4 STG.E desc[UR18][R2.64], R6 ;
        /*2df0*/               @P5 STG.E desc[UR18][R8.64], R7 ;
.L_x_12:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 198
        /*2e00*/                   DEPBAR.LE SB0, 0x0 ;
        /*2e10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2e20*/                   ELECT P0, URZ, PT ;
        /*2e30*/                   ISETP.EQ.U32.AND P0, PT, RZ, UR38, P0 ;
        /*2e40*/               @P0 SYNCS.CCTL.IV [UR7+0xa000] ;
        /*2e50*/               @P0 SYNCS.CCTL.IV [UR7+0xa008] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 125
        /*2e60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*2e70*/                   BRA.U UP1, `(.L_x_14) ;
        /*2e80*/                   S2UR UR5, SR_CgaCtaId ;
        /*2e90*/                   UMOV UR4, 0xc0 ;
        /*2ea0*/                   NOP ;
        /*2eb0*/                   ULOP3.LUT UR8, UR8, 0xffff, URZ, 0xc0, !UPT ;
        /*2ec0*/                   USHF.R.U32.HI UR8, URZ, 0x5, UR8 ;
        /*2ed0*/                   ULEA UR6, UR5, UR4, 0x18 ;
        /*2ee0*/                   UMOV UR4, 0xf ;
        /*2ef0*/                   UMOV UR5, 0x1 ;
        /*2f00*/                   USHF.L.U32 UR4, UR4, UR8, URZ ;
        /*2f10*/                   USHF.L.U32 UR8, UR5, UR8, URZ ;
        /*2f20*/                   LDS R0, [UR6+0x14] ;
        /*2f30*/                   LOP3.LUT R0, R0, UR4, RZ, 0xc0, !PT ;
        /*2f40*/                   ISETP.NE.AND P0, PT, R0, UR4, PT ;
        /*2f50*/               @P0 BRA `(.L_x_15) ;
        /*2f60*/                   LDS R0, [UR6+0x18] ;
        /*2f70*/                   LOP3.LUT R0, R0, UR8, RZ, 0xc0, !PT ;
        /*2f80*/                   ISETP.NE.AND P0, PT, R0, UR8, PT ;
        /*2f90*/               @P0 BRA `(.L_x_16) ;
        /*2fa0*/                   S2R R2, SR_LANEID ;
        /*2fb0*/                   ULOP3.LUT UR4, URZ, UR4, URZ, 0x33, !UPT ;
        /*2fc0*/                   LOP3.LUT R0, RZ, UR8, RZ, 0x33, !PT ;
        /*2fd0*/                   VOTEU.ANY UR5, UPT, PT ;
        /*2fe0*/                   UFLO.U32 UR5, UR5 ;
        /*2ff0*/                   REDUX UR8, R0 ;
        /*3000*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*3010*/                   UTCATOMSWS.AND URZ, UR4 ;
        /*3020*/                   REDUX UR7, R4 ;
        /*3030*/                   IMAD.U32 R3, RZ, RZ, UR8 ;
        /*3040*/                   ISETP.EQ.U32.AND P0, PT, R2, UR5, PT ;
        /*3050*/                   IMAD.U32 R2, RZ, RZ, UR7 ;
        /*3060*/               @P0 ATOMS.AND RZ, [UR6+0x14], R2 ;
        /*3070*/               @P0 ATOMS.AND RZ, [UR6+0x18], R3 ;
        /*3080*/                   BRA `(.L_x_14) ;
.L_x_16:
        /*3090*/                   MOV R2, 0x30b0 ;
        /*30a0*/                   CALL.REL.NOINC `($__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc) ;
        /*30b0*/                   BRA `(.L_x_14) ;
.L_x_15:
        /*30c0*/                   MOV R2, 0x30e0 ;
        /*30d0*/                   CALL.REL.NOINC `($__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced) ;
.L_x_14:
        /*30e0*/                   NOP ;
        /*30f0*/                   EXIT ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 164
        /*3100*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3110*/                   BRA.U UP1, `(.L_x_17) ;
        /*3120*/                   UMOV UR4, 0xc0 ;
        /*3130*/                   NOP ;
        /*3140*/                   ULEA UR10, UR10, UR4, 0x18 ;
        /*3150*/                   ULOP3.LUT UR8, UR8, 0xffff, URZ, 0xc0, !UPT ;
        /*3160*/                   UMOV UR4, 0xf ;
        /*3170*/                   UMOV UR5, 0x1 ;
        /*3180*/                   USHF.R.U32.HI UR8, URZ, 0x5, UR8 ;
        /*3190*/                   LDS R0, [UR10+0x14] ;
        /*31a0*/                   USHF.L.U32 UR4, UR4, UR8, URZ ;
        /*31b0*/                   USHF.L.U32 UR5, UR5, UR8, URZ ;
        /*31c0*/                   LOP3.LUT R0, R0, UR4, RZ, 0xc0, !PT ;
        /*31d0*/                   ISETP.NE.AND P0, PT, R0, UR4, PT ;
        /*31e0*/               @P0 BRA `(.L_x_18) ;
        /*31f0*/                   LDS R0, [UR10+0x18] ;
        /*3200*/                   LOP3.LUT R0, R0, UR5, RZ, 0xc0, !PT ;
        /*3210*/                   ISETP.NE.AND P0, PT, R0, UR5, PT ;
        /*3220*/               @P0 BRA `(.L_x_19) ;
        /*3230*/                   S2R R0, SR_LANEID ;
        /*3240*/                   ULOP3.LUT UR6, URZ, UR4, URZ, 0x33, !UPT ;
        /*3250*/                   LOP3.LUT R3, RZ, UR5, RZ, 0x33, !PT ;
        /*3260*/                   VOTEU.ANY UR4, UPT, PT ;
        /*3270*/                   REDUX UR5, R3 ;
        /*3280*/                   IMAD.U32 R4, RZ, RZ, UR6 ;
        /*3290*/                   UFLO.U32 UR4, UR4 ;
        /*32a0*/                   UTCATOMSWS.AND URZ, UR6 ;
        /*32b0*/                   REDUX UR7, R4 ;
        /*32c0*/                   IMAD.U32 R2, RZ, RZ, UR5 ;
        /*32d0*/                   ISETP.EQ.U32.AND P0, PT, R0, UR4, PT ;
        /*32e0*/                   IMAD.U32 R0, RZ, RZ, UR7 ;
        /*32f0*/               @P0 ATOMS.AND RZ, [UR10+0x14], R0 ;
        /*3300*/               @P0 ATOMS.AND RZ, [UR10+0x18], R2 ;
        /*3310*/                   BRA `(.L_x_17) ;
.L_x_19:
        /*3320*/                   MOV R2, 0x3340 ;
        /*3330*/                   CALL.REL.NOINC `($__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc) ;
        /*3340*/                   BRA `(.L_x_17) ;
.L_x_18:
        /*3350*/                   MOV R2, 0x3370 ;
        /*3360*/                   CALL.REL.NOINC `($__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced) ;
.L_x_17:
        /*3370*/                   NOP ;
        /*3380*/                   EXIT ;
.L_x_9:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 224
        /*3390*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR13], R6 ;
        /*33a0*/              @!P0 BRA `(.L_x_9) ;
        /*33b0*/                   BRA `(.L_x_20) ;
.L_x_13:
        /*33c0*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR13], R4 ;
        /*33d0*/              @!P0 BRA `(.L_x_13) ;
        /*33e0*/                   BRA `(.L_x_21) ;
        .type           $__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc,@function
        .size           $__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc,($__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc - $__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc)
$__internal_0_$__cuda_sm10x_tcgen05_guardrail_trap_col_being_dealloced_not_returned_by_alloc:
        /*33f0*/                   BPT.TRAP 0x1 ;
        /*3400*/                   IMAD.MOV.U32 R3, RZ, RZ, 0x0 ;
        /*3410*/                   RET.REL.NODEC R2 `(_qsa_mqa_paged_prefill_kernel) ;
        .type           $__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc,@function
        .size           $__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc,($__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced - $__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc)
$__internal_1_$__cuda_sm10x_tcgen05_guardrail_trap_phase_invalid_during_alloc:
        /*3420*/                   BPT.TRAP 0x1 ;
        /*3430*/                   IMAD.MOV.U32 R3, RZ, RZ, 0x0 ;
        /*3440*/                   RET.REL.NODEC R2 `(_qsa_mqa_paged_prefill_kernel) ;
        .type           $__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced,@function
        .size           $__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced,(.L_x_25 - $__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced)
$__internal_2_$__cuda_sm10x_tcgen05_guardrail_trap_unallocated_columns_being_dealloced:
        /*3450*/                   BPT.TRAP 0x1 ;
        /*3460*/                   IMAD.MOV.U32 R3, RZ, RZ, 0x0 ;
        /*3470*/                   RET.REL.NODEC R2 `(_qsa_mqa_paged_prefill_kernel) ;
.L_x_22:
        /*3480*/                   BRA `(.L_x_22);
        /*3490*/                   NOP;
        /*34a0*/                   NOP;
        /*34b0*/                   NOP;
        /*34c0*/                   NOP;
        /*34d0*/                   NOP;
        /*34e0*/                   NOP;
        /*34f0*/                   NOP;
        /*3500*/                   NOP;
        /*3510*/                   NOP;
        /*3520*/                   NOP;
        /*3530*/                   NOP;
        /*3540*/                   NOP;
        /*3550*/                   NOP;
        /*3560*/                   NOP;
        /*3570*/                   NOP;
.L_x_25:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
