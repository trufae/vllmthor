// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_sparse_paged_gqa_splitk_kernel/8595edea.ptx
// PTX SHA-256 7c9ad512bcead6939e96e386c0f080bf99592305ce31b6357fddc7f4a31f63b5
// Resources are 255 registers/thread, 96 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 37120 dynamic shared bytes/CTA at launch.
// Runs score and value tensor-core dots over paged selected tokens using per-head online softmax, then either applies the output gate locally or emits FP32 split partials and log-normalizers.
//
// Source phases
//   L141  Resolve request and live selected-token count. Physical-selection and logical-selection specializations have different addressing.
//   L154  Read one grouped query per split. This load precedes the tile loop even when a split has no live tiles.
//   L174  Bound the tile loop from runtime visibility. The launch still covers the static TOPK split count.
//   L185  Expand selected compressed IDs and append the current causal tail. Resolve logical tokens through the block table.
//   L213  Read K, then V, at selected physical addresses. Permuted addresses, shared-layout staging and wide accumulators increase resource pressure.
//   L241  Compute QK with tensor cores and update max, scale and exponentials for online softmax.
//   L252  Compute PV with tensor cores and rescale the accumulated values using the new running maximum.
//   L272  A one-split specialization rounds the normalized value, applies the sigmoid gate and writes final attention.
//   L294  Multi-split specializations store FP32 partial values plus log2 normalizers for a second launch. Empty splits emit neutral partials.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._qsa_sparse_paged_gqa_splitk_kernel --------------------------
	.section	.text._qsa_sparse_paged_gqa_splitk_kernel,"ax",@progbits
	.align	128
        .global         _qsa_sparse_paged_gqa_splitk_kernel
        .type           _qsa_sparse_paged_gqa_splitk_kernel,@function
        .size           _qsa_sparse_paged_gqa_splitk_kernel,(.L_x_3 - _qsa_sparse_paged_gqa_splitk_kernel)
        .other          _qsa_sparse_paged_gqa_splitk_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_sparse_paged_gqa_splitk_kernel:
.text._qsa_sparse_paged_gqa_splitk_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 136
        /*0010*/                   S2UR UR4, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0020*/                   LDCU.128 UR12, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 140
        /*0030*/                   ACQBULK ;
        /*0040*/                   IADD3 R1, PT, PT, R1, -0x60, RZ ;
        /*0050*/                   LDCU.64 UR28, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*0060*/                   S2UR UR11, SR_CTAID.Z ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*0070*/                   S2R R76, SR_TID.X ;
	// Resolve request and live selected-token count. Physical-selection and logical-selection specializations have different addressing.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0080*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0090*/                   LDCU.64 UR18, c[0x0][0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*00a0*/                   LDC.64 R18, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*00b0*/                   LDC.64 R16, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*00c0*/                   ULEA UR12, UP0, UR4, UR12, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*00d0*/                   IMAD.MOV.U32 R54, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*00e0*/                   LDCU.64 UR30, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*00f0*/                   ULEA.HI.X UR13, UR4, UR13, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*0100*/                   IMAD.U32 R2, RZ, RZ, UR12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0110*/                   LDCU UR37, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*0120*/                   IMAD.U32 R3, RZ, RZ, UR13 ;
        /*0130*/                   LDG.E R2, desc[UR28][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0140*/                   LDCU.64 UR12, c[0x0][0x398] ;
        /*0150*/                   STL [R1+0x54], R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0160*/                   USHF.L.U32 UR32, UR11, 0x5, URZ ;
        /*0170*/                   IMAD.U32 R0, RZ, RZ, UR32 ;
        /*0180*/                   LOP3.LUT R0, R0, 0x1f, R76, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0190*/                   SHF.R.U32.HI R4, RZ, 0x2, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*01a0*/                   IMNMX.U32 R5, R4, 0x1ff, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*01b0*/                   R2UR UR5, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*01c0*/                   UIADD3 UR5, UPT, UPT, UR5, 0x1, URZ ;
        /*01d0*/                   UISETP.LT.AND UP0, UPT, URZ, UR5, UPT ;
        /*01e0*/                   USEL UR5, URZ, UR5, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*01f0*/                   ULEA UR7, UP0, UR4, UR8, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0200*/                   USHF.R.U32.HI UR6, URZ, 0x2, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0210*/                   ULEA.HI.X UR8, UR4, UR9, URZ, 0x2, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0220*/                   UISETP.LT.U32.AND UP1, UPT, UR6, 0x200, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0230*/                   IMAD.U32 R2, RZ, RZ, UR7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0240*/                   USEL UR10, UR6, 0x200, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0250*/                   IMAD.U32 R3, RZ, RZ, UR8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0260*/                   USHF.L.U32 UR10, UR10, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0270*/                   UIMAD UR7, UR4, UR18, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0280*/                   LDG.E R3, desc[UR28][R2.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0290*/                   ULOP3.LUT UR6, UR10, 0x3, UR5, 0xf8, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*02a0*/                   LDCU UR18, c[0x0][0x420] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*02b0*/                   UIADD3 UR6, UPT, UPT, UR6, 0x1f, URZ ;
        /*02c0*/                   USHF.R.U32.HI UR9, URZ, 0x5, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*02d0*/                   UISETP.GE.U32.AND UP1, UPT, UR11, UR9, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*02e0*/                   ULEA UR8, UP0, UR7, UR12, 0x2 ;
        /*02f0*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x40, 0x4 ;
        /*0300*/                   ULEA.HI.X.SX32 UR7, UR7, UR13, 0x2, UP0 ;
        /*0310*/                   ISETP.LT.U32.AND P0, PT, R0, UR10, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0320*/                   LEA R4, P1, R5.reuse, UR8, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0330*/                   MOV R2, 0xffffffff ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0340*/                   LEA.HI.X R5, R5, UR7, RZ, 0x2, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0350*/               @P0 LDG.E R2, desc[UR28][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*0360*/                   S2UR UR6, SR_CTAID.Y ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*0370*/                   ISETP.GE.U32.AND P1, PT, R0, UR10, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 266
        /*0380*/                   ULOP3.LUT UR17, UR5, 0x7ffffffc, URZ, 0xc0, !UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*0390*/                   ULOP3.LUT UR5, UR5, 0x3, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*03a0*/                   UIADD3 UR13, UPT, UPT, UR18, -0x1, URZ ;
        /*03b0*/                   R2UR UR16, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*03c0*/                   LOP3.LUT R3, R76, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*03d0*/                   UISETP.LT.AND UP0, UPT, URZ, UR16, UPT ;
        /*03e0*/                   USEL UR12, URZ, UR16, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 193
        /*03f0*/                   UISETP.GE.AND UP0, UPT, UR16, UR18, UPT ;
        /*0400*/                   UISETP.GT.AND UP0, UPT, UR16, -0x1, !UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0410*/                   IMAD R3, R2, 0x4, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*0420*/                   IADD3 R2, PT, PT, R0, -UR10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*0430*/               @P1 IADD3 R3, PT, PT, R2.reuse, UR17, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*0440*/                   ISETP.GE.AND P2, PT, R2, UR5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*0450*/                   IMNMX R4, R3, -0x1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*0460*/                   USHF.L.U32 UR16, UR6, 0x3, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*0470*/               @P1 SEL R4, R4, 0xffffffff, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0480*/                   IMAD R0, R18, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0490*/                   UISETP.LT.AND UP2, UPT, UR12, UR13, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*04a0*/                   IMNMX R52, RZ, R4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*04b0*/                   IMAD R6, R19.reuse, UR16, RZ ;
        /*04c0*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*04d0*/                   USEL UR12, UR12, UR13, UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*04e0*/                   LEA R16, P3, R0, R16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*04f0*/                   IMAD.HI.U32 R7, R52, -0xf0f0f0f, RZ ;
        /*0500*/                   ISETP.LT.U32.AND P0, PT, R4, 0x100100, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0510*/                   UIMAD UR13, UR12, UR19, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0520*/                   LEA.HI.X.SX32 R22, R0, R17, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0530*/                   IMAD R9, R19, 0x3, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0540*/                   LEA R4, P2, R6.reuse, R16, 0x1 ;
        /*0550*/                   IMAD.U32 R0, RZ, RZ, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0560*/                   SHF.R.U32.HI R53, RZ, 0xa, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0570*/                   ULEA UR12, UP2, UR13, UR14, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0580*/                   LEA.HI.X.SX32 R5, R6, R22, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*0590*/                   LDCU UR16, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*05a0*/                   LEA R8, P2, R9, R16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*05b0*/                   LOP3.LUT R2, R76, 0x1f, RZ, 0xc0, !PT ;
        /*05c0*/                   ISETP.LT.U32.AND P1, PT, R0, UR9, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*05d0*/                   IMNMX.U32 R18, R53, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*05e0*/                   ULEA.HI.X.SX32 UR13, UR13, UR15, 0x2, UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*05f0*/                   LEA.HI.X.SX32 R9, R9, R22, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*0600*/                   IMAD.SHL.U32 R0, R2, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0610*/                   LEA R20, P2, R18.reuse, UR12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0620*/                   IMAD R3, R19.reuse, 0x2, R6.reuse ;
        /*0630*/                   LEA R11, R19.reuse, R6, 0x2 ;
        /*0640*/                   IMAD R13, R19.reuse, 0x5, R6.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0650*/                   LEA.HI.X R21, R18, UR13, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0660*/                   IMAD R15, R19, 0x6, R6 ;
        /*0670*/                   IMAD R17, R19, 0x7, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0680*/                   LEA R6, P6, R3, R16.reuse, 0x1 ;
        /*0690*/                   IMAD.WIDE.U32 R4, R0.reuse, 0x2, R4 ;
        /*06a0*/                   LEA R10, P3, R11, R16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*06b0*/               @P1 LDG.E R54, desc[UR28][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*06c0*/                   LEA R18, P2, R19, R4, 0x1 ;
        /*06d0*/                   IMAD.WIDE.U32 R8, R0, 0x2, R8 ;
        /*06e0*/                   LEA R12, P4, R13.reuse, R16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*06f0*/                   LDG.E.128 R24, desc[UR28][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0700*/                   LEA.HI.X.SX32 R13, R13, R22, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0710*/                   LDG.E.128 R36, desc[UR28][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0720*/                   LEA R14, P5, R15, R16, 0x1 ;
        /*0730*/                   LEA.HI.X.SX32 R7, R3, R22, 0x1, P6 ;
        /*0740*/                   LEA R16, P6, R17, R16, 0x1 ;
        /*0750*/                   LEA.HI.X.SX32 R11, R11, R22.reuse, 0x1, P3 ;
        /*0760*/                   IMAD.WIDE.U32 R6, R0.reuse, 0x2, R6 ;
        /*0770*/                   LEA.HI.X.SX32 R15, R15, R22.reuse, 0x1, P5 ;
        /*0780*/                   LEA.HI.X.SX32 R19, R19, R5, 0x1, P2 ;
        /*0790*/                   LEA.HI.X.SX32 R17, R17, R22, 0x1, P6 ;
        /*07a0*/                   IMAD.WIDE.U32 R10, R0.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07b0*/                   LDG.E.128 R32, desc[UR28][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*07c0*/                   IMAD.WIDE.U32 R12, R0.reuse, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07d0*/                   LDG.E.128 R28, desc[UR28][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*07e0*/                   IMAD.WIDE.U32 R14, R0.reuse, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07f0*/                   LDG.E.128 R20, desc[UR28][R10.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0800*/                   IMAD.WIDE.U32 R16, R0, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0810*/                   LDG.E.128 R40, desc[UR28][R12.64] ;
        /*0820*/                   LDG.E.128 R44, desc[UR28][R14.64] ;
        /*0830*/                   LDG.E.128 R48, desc[UR28][R16.64] ;
        /*0840*/                   S2UR UR15, SR_CgaCtaId ;
        /*0850*/                   UMOV UR14, 0x400 ;
        /*0860*/                   IMAD.SHL.U32 R3, R2, 0x10, RZ ;
	// Read one grouped query per split. This load precedes the tile loop even when a split has no live tiles.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0870*/                   LOP3.LUT R68, R3.reuse, 0x210, RZ, 0x3c, !PT ;
        /*0880*/                   LOP3.LUT R69, R3.reuse, 0x420, RZ, 0x3c, !PT ;
        /*0890*/                   LOP3.LUT R70, R3.reuse, 0x630, RZ, 0x3c, !PT ;
        /*08a0*/                   LOP3.LUT R71, R3.reuse, 0x840, RZ, 0x3c, !PT ;
        /*08b0*/                   LOP3.LUT R72, R3.reuse, 0xa50, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*08c0*/                   ULEA UR14, UR15, UR14, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*08d0*/                   LOP3.LUT R73, R3.reuse, 0xc60, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*08e0*/                   LDCU UR15, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*08f0*/                   LOP3.LUT R252, R3, 0xe70, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*0900*/                   IMAD R74, R53, -0x440, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0910*/                   USHF.R.S32.HI UR49, URZ, 0x1f, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0920*/                   IADD3 R84, PT, PT, R3, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0930*/                   IADD3 R83, PT, PT, R68, UR14, RZ ;
        /*0940*/                   IADD3 R82, PT, PT, R69, UR14, RZ ;
        /*0950*/                   IADD3 R81, PT, PT, R70, UR14, RZ ;
        /*0960*/                   IADD3 R80, PT, PT, R71, UR14, RZ ;
        /*0970*/                   IADD3 R79, PT, PT, R72, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*0980*/                   ISETP.GE.AND P1, PT, R54.reuse, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0990*/                   LDCU UR16, c[0x0][0x3f0] ;
        /*09a0*/                   ISETP.GT.AND P1, PT, R54, -0x1, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*09b0*/                   STS.128 [R3+UR14+0x8000], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*09c0*/                   PLOP3.LUT P0, PT, P1, P0, PT, 0x80, 0x8 ;
	// Read K, then V, at selected physical addresses. Permuted addresses, shared-layout staging and wide accumulators increase resource pressure.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*09d0*/                   SEL R77, RZ, 0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*09e0*/                   STS.128 [R68+UR14+0x8000], R28 ;
        /*09f0*/                   STS.128 [R69+UR14+0x8000], R32 ;
        /*0a00*/                   STS.128 [R70+UR14+0x8000], R36 ;
        /*0a10*/                   STS.128 [R71+UR14+0x8000], R20 ;
        /*0a20*/                   STS.128 [R72+UR14+0x8000], R40 ;
        /*0a30*/                   STS.128 [R73+UR14+0x8000], R44 ;
        /*0a40*/                   STS.128 [R252+UR14+0x8000], R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0a50*/                   STS.U8 [R2+UR14+0x9000], R77 ;
        /*0a60*/                   NOP ;
        /*0a70*/                   LDS.128 R4, [UR14+0x9000] ;
        /*0a80*/                   LDS.128 R8, [UR14+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0a90*/                   IMNMX R75, RZ, R54, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0aa0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0ab0*/                   UIMAD UR16, UR6, UR16, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0ac0*/                   USHF.L.U32 UR50, UR16, 0x1, URZ ;
        /*0ad0*/                   UIMAD.WIDE UR22, UR16, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0ae0*/                   R2UR UR18, R4 ;
        /*0af0*/                   R2UR UR19, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*0b00*/                   IMAD.WIDE.U32 R4, R75, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0b10*/                   R2UR UR25, R9 ;
        /*0b20*/                   R2UR UR27, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*0b30*/                   IMAD R9, R75, UR49, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0b40*/                   LEA R7, P1, R4, UR30, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0b50*/                   IMAD R5, R74, UR37, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0b60*/                   R2UR UR26, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0b70*/                   LEA.HI.X R6, R4, UR31, R9, 0x1, P1 ;
        /*0b80*/                   IMAD.SHL.U32 R4, R5.reuse, 0x2, RZ ;
        /*0b90*/                   IMAD.HI R5, R5, 0x2, RZ ;
        /*0ba0*/                   IADD3 R4, P1, P2, R4, UR50, R7 ;
        /*0bb0*/                   IADD3.X R5, PT, PT, R5, UR23, R6, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0bc0*/                   STS.64 [R0+UR14+0x9000], R4 ;
        /*0bd0*/                   NOP ;
        /*0be0*/                   LDS.128 R20, [UR14+0x9000] ;
        /*0bf0*/                   LDS.128 R32, [UR14+0x9040] ;
        /*0c00*/                   LDS.128 R44, [UR14+0x9080] ;
        /*0c10*/                   R2UR UR24, R8 ;
        /*0c20*/                   LDS.128 R56, [UR14+0x90c0] ;
        /*0c30*/                   USHF.R.U32.HI UR34, URZ, 0x18, UR18 ;
        /*0c40*/                   ULOP3.LUT UP6, URZ, UR18, 0x1, URZ, 0xc0, !UPT ;
        /*0c50*/                   LDS.128 R24, [UR14+0x9010] ;
        /*0c60*/                   USHF.R.U32.HI UR33, URZ, 0x8, UR18 ;
        /*0c70*/                   USHF.R.U32.HI UR40, URZ, 0x10, UR18 ;
        /*0c80*/                   R2UR UR18, R10 ;
        /*0c90*/                   ULOP3.LUT UP5, URZ, UR26, 0x1, URZ, 0xc0, !UPT ;
        /*0ca0*/                   LDS.128 R36, [UR14+0x9050] ;
        /*0cb0*/                   USHF.R.U32.HI UR38, URZ, 0x18, UR27 ;
        /*0cc0*/                   ULOP3.LUT UP3, URZ, UR27, 0x1, URZ, 0xc0, !UPT ;
        /*0cd0*/                   LDS.128 R48, [UR14+0x9090] ;
        /*0ce0*/                   USHF.R.U32.HI UR42, URZ, 0x8, UR27 ;
        /*0cf0*/                   USHF.R.U32.HI UR20, URZ, 0x10, UR27 ;
        /*0d00*/                   LDS.128 R60, [UR14+0x90d0] ;
        /*0d10*/                   ULOP3.LUT UP4, URZ, UR24, 0x1, URZ, 0xc0, !UPT ;
        /*0d20*/                   USHF.R.U32.HI UR43, URZ, 0x18, UR24 ;
        /*0d30*/                   LDS.128 R28, [UR14+0x9020] ;
        /*0d40*/                   USHF.R.U32.HI UR27, URZ, 0x8, UR24 ;
        /*0d50*/                   USHF.R.U32.HI UR48, URZ, 0x10, UR24 ;
        /*0d60*/                   LDS.128 R16, [UR14+0x9030] ;
        /*0d70*/                   USEL UR24, URZ, 0x10, !UP6 ;
        /*0d80*/                   USEL UR22, URZ, 0x10, !UP5 ;
        /*0d90*/                   LDS.128 R40, [UR14+0x9060] ;
        /*0da0*/                   ULOP3.LUT UP5, URZ, UR18, 0x1, URZ, 0xc0, !UPT ;
        /*0db0*/                   USEL UR23, URZ, 0x10, !UP4 ;
        /*0dc0*/                   LDS.128 R12, [UR14+0x9070] ;
        /*0dd0*/                   USHF.R.U32.HI UR35, URZ, 0x18, UR19 ;
        /*0de0*/                   ULOP3.LUT UP2, URZ, UR19, 0x1, URZ, 0xc0, !UPT ;
        /*0df0*/                   LDS.128 R52, [UR14+0x90a0] ;
        /*0e00*/                   USHF.R.U32.HI UR41, URZ, 0x8, UR19 ;
        /*0e10*/                   USHF.R.U32.HI UR21, URZ, 0x10, UR19 ;
        /*0e20*/                   R2UR UR19, R11 ;
        /*0e30*/                   USHF.R.U32.HI UR46, URZ, 0x8, UR26 ;
        /*0e40*/                   USHF.R.U32.HI UR36, URZ, 0x18, UR25 ;
        /*0e50*/                   USHF.R.U32.HI UR39, URZ, 0x8, UR25 ;
        /*0e60*/                   USHF.R.U32.HI UR15, URZ, 0x10, UR25 ;
        /*0e70*/                   USHF.R.U32.HI UR44, URZ, 0x18, UR26 ;
        /*0e80*/                   USHF.R.U32.HI UR47, URZ, 0x10, UR26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0e90*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0ea0*/                   ULOP3.LUT UP6, URZ, UR25, 0x1, URZ, 0xc0, !UPT ;
        /*0eb0*/                   LDS.128 R8, [UR14+0x90b0] ;
        /*0ec0*/                   USEL UR24, UR24, URZ, !UP1 ;
        /*0ed0*/                   USEL UR25, URZ, 0x10, !UP5 ;
        /*0ee0*/                   LDS.128 R64, [UR14+0x90e0] ;
        /*0ef0*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*0f00*/                   ULOP3.LUT UP4, URZ, UR33, 0x1, URZ, 0xc0, !UPT ;
        /*0f10*/                   LDS.128 R4, [UR14+0x90f0] ;
        /*0f20*/                   USEL UR23, UR23, URZ, !UP1 ;
        /*0f30*/                   ULOP3.LUT UP5, URZ, UR46, 0x1, URZ, 0xc0, !UPT ;
        /*0f40*/                   ISETP.NE.U32.AND P1, PT, RZ, UR24, PT ;
        /*0f50*/                   USEL UR25, UR25, URZ, !UP1 ;
        /*0f60*/                   ISETP.NE.U32.AND P2, PT, RZ, UR22, PT ;
        /*0f70*/                   USEL UR26, URZ, 0x10, !UP4 ;
        /*0f80*/                   ISETP.NE.U32.AND P3, PT, RZ, UR23, PT ;
        /*0f90*/                   USHF.R.U32.HI UR51, URZ, 0x8, UR18 ;
        /*0fa0*/                   ULOP3.LUT UP4, URZ, UR27, 0x1, URZ, 0xc0, !UPT ;
        /*0fb0*/                   USEL UR27, URZ, 0x10, !UP5 ;
        /*0fc0*/                   ULOP3.LUT UP5, URZ, UR40, 0x1, URZ, 0xc0, !UPT ;
        /*0fd0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR25, PT ;
        /*0fe0*/                   USEL UR24, URZ, 0x10, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0ff0*/                   IMAD.WIDE.U32 R32, R0, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1000*/                   ULOP3.LUT UP2, URZ, UR51, 0x1, URZ, 0xc0, !UPT ;
        /*1010*/              @!PT LDS RZ, [RZ] ;
        /*1020*/              @!PT LDS RZ, [RZ] ;
        /*1030*/              @!PT LDS RZ, [RZ] ;
        /*1040*/                   LDGSTS.E.BYPASS.128 [R84], desc[UR28][R20.64], P1 ;
        /*1050*/                   USEL UR30, URZ, 0x10, !UP4 ;
        /*1060*/                   USHF.R.U32.HI UR45, URZ, 0x18, UR18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1070*/                   IMAD.WIDE.U32 R44, R0.reuse, 0x2, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1080*/                   USHF.R.U32.HI UR52, URZ, 0x10, UR18 ;
        /*1090*/                   LDGSTS.E.BYPASS.128 [R84+0x1000], desc[UR28][R32.64], P2 ;
        /*10a0*/                   USEL UR31, URZ, 0x10, !UP5 ;
        /*10b0*/                   USHF.R.U32.HI UR37, URZ, 0x18, UR19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*10c0*/                   IMAD.WIDE.U32 R56, R0, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*10d0*/                   ULOP3.LUT UP5, URZ, UR19, 0x1, URZ, 0xc0, !UPT ;
        /*10e0*/                   LDGSTS.E.BYPASS.128 [R84+0x2000], desc[UR28][R44.64], P3 ;
        /*10f0*/                   USHF.R.U32.HI UR40, URZ, 0x8, UR19 ;
        /*1100*/                   USHF.R.U32.HI UR18, URZ, 0x10, UR19 ;
        /*1110*/                   LDGSTS.E.BYPASS.128 [R84+0x3000], desc[UR28][R56.64], P4 ;
        /*1120*/                   USEL UR26, UR26, URZ, !UP1 ;
        /*1130*/                   USEL UR27, UR27, URZ, !UP1 ;
        /*1140*/                   USEL UR19, URZ, 0x10, !UP2 ;
        /*1150*/                   USEL UR30, UR30, URZ, !UP1 ;
        /*1160*/                   ULOP3.LUT UP4, URZ, UR47, 0x1, URZ, 0xc0, !UPT ;
        /*1170*/                   ISETP.NE.U32.AND P1, PT, RZ, UR26, PT ;
        /*1180*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*1190*/                   ISETP.NE.U32.AND P2, PT, RZ, UR27, PT ;
        /*11a0*/                   USEL UR33, URZ, 0x10, !UP4 ;
        /*11b0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR30, PT ;
        /*11c0*/                   ULOP3.LUT UP2, URZ, UR48, 0x1, URZ, 0xc0, !UPT ;
        /*11d0*/                   ULOP3.LUT UP4, URZ, UR34, 0x1, URZ, 0xc0, !UPT ;
        /*11e0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR19, PT ;
        /*11f0*/                   USEL UR19, URZ, 0x10, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1200*/                   IMAD.WIDE.U32 R22, R0.reuse, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1210*/                   USEL UR34, URZ, 0x10, !UP4 ;
        /*1220*/                   ULOP3.LUT UP4, URZ, UR44, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1230*/                   IMAD.WIDE.U32 R34, R0.reuse, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1240*/                   USEL UR31, UR31, URZ, !UP1 ;
        /*1250*/                   LDGSTS.E.BYPASS.128 [R83], desc[UR28][R22.64], P1 ;
        /*1260*/                   USEL UR33, UR33, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1270*/                   IMAD.WIDE.U32 R46, R0.reuse, 0x2, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1280*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*1290*/                   LDGSTS.E.BYPASS.128 [R83+0x1000], desc[UR28][R34.64], P2 ;
        /*12a0*/                   USEL UR23, URZ, 0x10, !UP4 ;
        /*12b0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR31, PT ;
        /*12c0*/                   ULOP3.LUT UP4, URZ, UR52, 0x1, URZ, 0xc0, !UPT ;
        /*12d0*/                   LDGSTS.E.BYPASS.128 [R83+0x2000], desc[UR28][R46.64], P3 ;
        /*12e0*/                   USEL UR25, URZ, 0x10, !UP3 ;
        /*12f0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR33, PT ;
        /*1300*/                   ULOP3.LUT UP3, URZ, UR43, 0x1, URZ, 0xc0, !UPT ;
        /*1310*/                   ISETP.NE.U32.AND P3, PT, RZ, UR19, PT ;
        /*1320*/                   USEL UR22, URZ, 0x10, !UP4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1330*/                   IMAD.WIDE.U32 R58, R0, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1340*/                   USEL UR19, URZ, 0x10, !UP3 ;
        /*1350*/                   USEL UR22, UR22, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1360*/                   IMAD.WIDE.U32 R24, R0.reuse, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1370*/                   USEL UR34, UR34, URZ, !UP1 ;
        /*1380*/                   LDGSTS.E.BYPASS.128 [R83+0x3000], desc[UR28][R58.64], P4 ;
        /*1390*/                   USEL UR23, UR23, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*13a0*/                   IMAD.WIDE.U32 R36, R0, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*13b0*/                   USEL UR19, UR19, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*13c0*/                   IMAD.WIDE.U32 R48, R0.reuse, 0x2, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*13d0*/                   ULOP3.LUT UP2, URZ, UR45, 0x1, URZ, 0xc0, !UPT ;
        /*13e0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR22, PT ;
        /*13f0*/                   LDGSTS.E.BYPASS.128 [R82], desc[UR28][R24.64], P1 ;
        /*1400*/                   ISETP.NE.U32.AND P1, PT, RZ, UR34, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1410*/                   IMAD.WIDE.U32 R60, R0, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*1420*/                   IADD3 R78, PT, PT, R73, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1430*/                   LDGSTS.E.BYPASS.128 [R82+0x1000], desc[UR28][R36.64], P2 ;
        /*1440*/                   ISETP.NE.U32.AND P2, PT, RZ, UR23, PT ;
        /*1450*/                   USEL UR22, URZ, 0x10, !UP2 ;
        /*1460*/                   LDGSTS.E.BYPASS.128 [R82+0x2000], desc[UR28][R48.64], P3 ;
        /*1470*/                   ISETP.NE.U32.AND P3, PT, RZ, UR19, PT ;
        /*1480*/                   ULOP3.LUT UP4, URZ, UR21, 0x1, URZ, 0xc0, !UPT ;
        /*1490*/                   USEL UR21, URZ, 0x10, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*14a0*/                   IMAD.WIDE.U32 R26, R0.reuse, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*14b0*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*14c0*/                   LDGSTS.E.BYPASS.128 [R82+0x3000], desc[UR28][R60.64], P4 ;
        /*14d0*/                   USEL UR24, UR24, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*14e0*/                   IMAD.WIDE.U32 R38, R0.reuse, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*14f0*/                   USEL UR25, UR25, URZ, !UP1 ;
        /*1500*/                   LDGSTS.E.BYPASS.128 [R81], desc[UR28][R26.64], P1 ;
        /*1510*/                   USEL UR21, UR21, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1520*/                   IMAD.WIDE.U32 R50, R0, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1530*/                   ULOP3.LUT UP3, URZ, UR41, 0x1, URZ, 0xc0, !UPT ;
        /*1540*/                   ISETP.NE.U32.AND P4, PT, RZ, UR22, PT ;
        /*1550*/                   LDGSTS.E.BYPASS.128 [R81+0x1000], desc[UR28][R38.64], P2 ;
        /*1560*/                   ISETP.NE.U32.AND P1, PT, RZ, UR24, PT ;
        /*1570*/                   ULOP3.LUT UP2, URZ, UR42, 0x1, URZ, 0xc0, !UPT ;
        /*1580*/                   ISETP.NE.U32.AND P2, PT, RZ, UR25, PT ;
        /*1590*/                   USEL UR19, URZ, 0x10, !UP3 ;
        /*15a0*/                   LDGSTS.E.BYPASS.128 [R81+0x2000], desc[UR28][R50.64], P3 ;
        /*15b0*/                   ULOP3.LUT UP6, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
        /*15c0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR21, PT ;
        /*15d0*/                   ULOP3.LUT UP3, URZ, UR39, 0x1, URZ, 0xc0, !UPT ;
        /*15e0*/                   USEL UR20, URZ, 0x10, !UP5 ;
        /*15f0*/                   USEL UR22, URZ, 0x10, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1600*/                   IMAD.WIDE.U32 R62, R0.reuse, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1610*/                   USEL UR21, URZ, 0x10, !UP3 ;
        /*1620*/                   USEL UR20, UR20, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1630*/                   IMAD.WIDE.U32 R28, R0.reuse, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1640*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*1650*/                   LDGSTS.E.BYPASS.128 [R81+0x3000], desc[UR28][R62.64], P4 ;
        /*1660*/                   USEL UR22, UR22, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1670*/                   IMAD.WIDE.U32 R40, R0, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1680*/                   USEL UR21, UR21, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1690*/                   IMAD.WIDE.U32 R52, R0, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*16a0*/                   ULOP3.LUT UP2, URZ, UR40, 0x1, URZ, 0xc0, !UPT ;
        /*16b0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR20, PT ;
        /*16c0*/                   LDGSTS.E.BYPASS.128 [R80], desc[UR28][R28.64], P1 ;
        /*16d0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*16e0*/                   USEL UR20, URZ, 0x10, !UP2 ;
        /*16f0*/                   LDGSTS.E.BYPASS.128 [R80+0x1000], desc[UR28][R40.64], P2 ;
        /*1700*/                   ISETP.NE.U32.AND P2, PT, RZ, UR22, PT ;
        /*1710*/                   ULOP3.LUT UP2, URZ, UR15, 0x1, URZ, 0xc0, !UPT ;
        /*1720*/                   LDGSTS.E.BYPASS.128 [R80+0x2000], desc[UR28][R52.64], P3 ;
        /*1730*/                   ISETP.NE.U32.AND P3, PT, RZ, UR21, PT ;
        /*1740*/                   USEL UR15, URZ, 0x10, !UP4 ;
        /*1750*/                   ULOP3.LUT UP4, URZ, UR18, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1760*/                   IMAD.WIDE.U32 R64, R0.reuse, 0x2, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1770*/                   USEL UR18, URZ, 0x10, !UP6 ;
        /*1780*/                   USEL UR20, UR20, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1790*/                   IMAD.WIDE.U32 R30, R0.reuse, 0x2, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*17a0*/                   USEL UR15, UR15, URZ, !UP1 ;
        /*17b0*/                   LDGSTS.E.BYPASS.128 [R80+0x3000], desc[UR28][R64.64], P4 ;
        /*17c0*/                   USEL UR18, UR18, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*17d0*/                   IMAD.WIDE.U32 R42, R0.reuse, 0x2, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*17e0*/                   ULOP3.LUT UP3, URZ, UR35, 0x1, URZ, 0xc0, !UPT ;
        /*17f0*/                   LDGSTS.E.BYPASS.128 [R79], desc[UR28][R30.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1800*/                   IMAD.WIDE.U32 R54, R0, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1810*/                   ISETP.NE.U32.AND P4, PT, RZ, UR20, PT ;
        /*1820*/                   LDGSTS.E.BYPASS.128 [R79+0x1000], desc[UR28][R42.64], P2 ;
        /*1830*/                   ISETP.NE.U32.AND P2, PT, RZ, UR15, PT ;
        /*1840*/                   ULOP3.LUT UP5, URZ, UR38, 0x1, URZ, 0xc0, !UPT ;
        /*1850*/                   LDGSTS.E.BYPASS.128 [R79+0x2000], desc[UR28][R54.64], P3 ;
        /*1860*/                   ISETP.NE.U32.AND P3, PT, RZ, UR18, PT ;
        /*1870*/                   USEL UR21, URZ, 0x10, !UP3 ;
        /*1880*/                   ULOP3.LUT UP3, URZ, UR36, 0x1, URZ, 0xc0, !UPT ;
        /*1890*/                   USEL UR19, URZ, 0x10, !UP2 ;
        /*18a0*/                   ULOP3.LUT UP6, URZ, UR37, 0x1, URZ, 0xc0, !UPT ;
        /*18b0*/                   USEL UR20, URZ, 0x10, !UP4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*18c0*/                   IMAD.WIDE.U32 R66, R0, 0x2, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*18d0*/                   USEL UR22, URZ, 0x10, !UP5 ;
        /*18e0*/                   USEL UR15, URZ, 0x10, !UP3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*18f0*/                   IMAD.WIDE.U32 R16, R0.reuse, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1900*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*1910*/                   LDGSTS.E.BYPASS.128 [R79+0x3000], desc[UR28][R66.64], P4 ;
        /*1920*/                   USEL UR18, URZ, 0x10, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1930*/                   IMAD.WIDE.U32 R12, R0, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1940*/                   USEL UR20, UR20, URZ, !UP1 ;
        /*1950*/                   LDGSTS.E.BYPASS.128 [R78], desc[UR28][R16.64], P2 ;
        /*1960*/                   USEL UR21, UR21, URZ, !UP1 ;
        /*1970*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*1980*/                   USEL UR15, UR15, URZ, !UP1 ;
        /*1990*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*19a0*/                   USEL UR18, UR18, URZ, !UP1 ;
        /*19b0*/                   LDGSTS.E.BYPASS.128 [R78+0x1000], desc[UR28][R12.64], P3 ;
        /*19c0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR20, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*19d0*/                   IMAD.WIDE.U32 R8, R0.reuse, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*19e0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR21, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*19f0*/                   LDCU UR46, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a00*/                   ISETP.NE.U32.AND P4, PT, RZ, UR22, PT ;
        /*1a10*/                   ISETP.NE.U32.AND P5, PT, RZ, UR15, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a20*/                   IMAD.WIDE.U32 R4, R0, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a30*/                   ISETP.NE.U32.AND P6, PT, RZ, UR18, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*1a40*/                   LDCU UR15, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*1a50*/                   IADD3 R252, PT, PT, R252, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a60*/                   IMAD.WIDE.U32 R18, R0.reuse, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a70*/                   LDGSTS.E.BYPASS.128 [R78+0x2000], desc[UR28][R8.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*1a80*/                   LDCU UR18, c[0x0][0x3fc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a90*/                   IMAD.WIDE.U32 R14, R0.reuse, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1aa0*/                   LDGSTS.E.BYPASS.128 [R78+0x3000], desc[UR28][R4.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ab0*/                   LDCU.64 UR34, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1ac0*/                   IMAD.WIDE.U32 R10, R0.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1ad0*/                   LDGSTS.E.BYPASS.128 [R252], desc[UR28][R18.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1ae0*/                   IMAD.WIDE.U32 R6, R0, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1af0*/                   LDGSTS.E.BYPASS.128 [R252+0x1000], desc[UR28][R14.64], P4 ;
        /*1b00*/                   LDGSTS.E.BYPASS.128 [R252+0x2000], desc[UR28][R10.64], P5 ;
        /*1b10*/                   LDGSTS.E.BYPASS.128 [R252+0x3000], desc[UR28][R6.64], P6 ;
        /*1b20*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1b30*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*1b40*/                   USHF.R.S32.HI UR54, URZ, 0x1f, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*1b50*/                   IMAD.WIDE.U32 R4, R75, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*1b60*/                   UIMAD UR18, UR6, UR18, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1b70*/                   STS.U8 [R2+UR14+0x9000], R77 ;
        /*1b80*/                   NOP ;
        /*1b90*/                   LDS.128 R20, [UR14+0x9000] ;
        /*1ba0*/                   LDS.128 R24, [UR14+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*1bb0*/                   IMAD R3, R74, UR46, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1bc0*/                   USHF.L.U32 UR55, UR18, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*1bd0*/                   IMAD R75, R75, UR54, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1be0*/                   LEA R9, P1, R4.reuse, UR34, 0x1 ;
        /*1bf0*/                   IMAD.SHL.U32 R8, R3.reuse, 0x2, RZ ;
        /*1c00*/                   UIMAD.WIDE UR22, UR18, 0x2, URZ ;
        /*1c10*/                   IMAD.HI R3, R3, 0x2, RZ ;
        /*1c20*/                   LEA.HI.X R4, R4, UR35, R75, 0x1, P1 ;
        /*1c30*/                   IADD3 R8, P1, P2, R8, UR55, R9 ;
        /*1c40*/                   IADD3.X R9, PT, PT, R3, UR23, R4, P1, P2 ;
        /*1c50*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1c60*/                   STS.64 [R0+UR14+0x9000], R8 ;
        /*1c70*/                   NOP ;
        /*1c80*/                   LDS.128 R4, [UR14+0x9000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1c90*/                   R2UR UR20, R20 ;
        /*1ca0*/                   R2UR UR21, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1cb0*/                   LDS.128 R36, [UR14+0x9080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1cc0*/                   R2UR UR30, R22 ;
        /*1cd0*/                   R2UR UR31, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ce0*/                   LDS.128 R52, [UR14+0x90c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1cf0*/                   R2UR UR24, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d00*/                   LDS.128 R20, [UR14+0x9040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d10*/                   R2UR UR25, R25 ;
        /*1d20*/                   USHF.R.U32.HI UR33, URZ, 0x18, UR20 ;
        /*1d30*/                   ULOP3.LUT UP6, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d40*/                   LDS.128 R8, [UR14+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d50*/                   USHF.R.U32.HI UR36, URZ, 0x8, UR20 ;
        /*1d60*/                   USHF.R.U32.HI UR37, URZ, 0x10, UR20 ;
        /*1d70*/                   R2UR UR20, R26 ;
        /*1d80*/                   USHF.R.U32.HI UR38, URZ, 0x18, UR24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d90*/                   LDS.128 R40, [UR14+0x9090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1da0*/                   ULOP3.LUT UP2, URZ, UR24, 0x1, URZ, 0xc0, !UPT ;
        /*1db0*/                   USHF.R.U32.HI UR52, URZ, 0x8, UR24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1dc0*/                   LDS.128 R12, [UR14+0x9020] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1dd0*/                   USHF.R.U32.HI UR53, URZ, 0x10, UR24 ;
        /*1de0*/                   USEL UR24, URZ, 0x10, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1df0*/                   LDS.128 R16, [UR14+0x9030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e00*/                   ULOP3.LUT UP5, URZ, UR30, 0x1, URZ, 0xc0, !UPT ;
        /*1e10*/                   USHF.R.U32.HI UR41, URZ, 0x18, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1e20*/                   LDS.128 R28, [UR14+0x9060] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e30*/                   ULOP3.LUT UP6, URZ, UR25, 0x1, URZ, 0xc0, !UPT ;
        /*1e40*/                   USHF.R.U32.HI UR44, URZ, 0x8, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1e50*/                   LDS.128 R32, [UR14+0x9070] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e60*/                   USHF.R.U32.HI UR15, URZ, 0x10, UR25 ;
        /*1e70*/                   USEL UR24, UR24, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1e80*/                   LDS.128 R44, [UR14+0x90a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e90*/                   USEL UR25, URZ, 0x10, !UP5 ;
        /*1ea0*/                   USHF.R.U32.HI UR43, URZ, 0x18, UR21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1eb0*/                   LDS.128 R48, [UR14+0x90b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1ec0*/                   ULOP3.LUT UP4, URZ, UR21, 0x1, URZ, 0xc0, !UPT ;
        /*1ed0*/                   USHF.R.U32.HI UR47, URZ, 0x8, UR21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ee0*/                   LDS.128 R56, [UR14+0x90d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1ef0*/                   USHF.R.U32.HI UR27, URZ, 0x10, UR21 ;
        /*1f00*/                   R2UR UR21, R27 ;
        /*1f10*/                   ULOP3.LUT UP5, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f20*/                   LDS.128 R60, [UR14+0x90e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f30*/                   USHF.R.U32.HI UR39, URZ, 0x8, UR30 ;
        /*1f40*/                   ISETP.NE.U32.AND P1, PT, RZ, UR24, PT ;
        /*1f50*/                   USEL UR25, UR25, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f60*/                   IMAD.WIDE.U32 R4, R0, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f70*/                   USHF.R.U32.HI UR45, URZ, 0x18, UR31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f80*/                   LDS.128 R24, [UR14+0x9050] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f90*/                   ULOP3.LUT UP3, URZ, UR31, 0x1, URZ, 0xc0, !UPT ;
        /*1fa0*/                   USHF.R.U32.HI UR48, URZ, 0x8, UR31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1fb0*/                   LDS.128 R64, [UR14+0x90f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1fc0*/                   USHF.R.U32.HI UR26, URZ, 0x10, UR31 ;
        /*1fd0*/                   USEL UR31, URZ, 0x10, !UP5 ;
        /*1fe0*/                   ULOP3.LUT UP5, URZ, UR39, 0x1, URZ, 0xc0, !UPT ;
        /*1ff0*/                   USHF.R.U32.HI UR19, URZ, 0x18, UR30 ;
        /*2000*/                   USHF.R.U32.HI UR40, URZ, 0x10, UR30 ;
        /*2010*/                   ISETP.NE.U32.AND P2, PT, RZ, UR25, PT ;
        /*2020*/                   USEL UR30, URZ, 0x10, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2030*/                   IMAD.WIDE.U32 R20, R0, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2040*/                   ULOP3.LUT UP2, URZ, UR36, 0x1, URZ, 0xc0, !UPT ;
        /*2050*/              @!PT LDS RZ, [RZ] ;
        /*2060*/              @!PT LDS RZ, [RZ] ;
        /*2070*/              @!PT LDS RZ, [RZ] ;
        /*2080*/                   LDGSTS.E.BYPASS.128 [R84+0x4000], desc[UR28][R4.64], P1 ;
        /*2090*/                   USEL UR23, URZ, 0x10, !UP5 ;
        /*20a0*/                   ULOP3.LUT UP5, URZ, UR37, 0x1, URZ, 0xc0, !UPT ;
        /*20b0*/                   USEL UR30, UR30, URZ, !UP1 ;
        /*20c0*/                   USHF.R.U32.HI UR51, URZ, 0x18, UR20 ;
        /*20d0*/                   USHF.R.U32.HI UR34, URZ, 0x8, UR20 ;
        /*20e0*/                   LDGSTS.E.BYPASS.128 [R84+0x5000], desc[UR28][R20.64], P2 ;
        /*20f0*/                   USHF.R.U32.HI UR56, URZ, 0x10, UR20 ;
        /*2100*/                   USEL UR22, URZ, 0x10, !UP2 ;
        /*2110*/                   USHF.R.U32.HI UR42, URZ, 0x18, UR21 ;
        /*2120*/                   ULOP3.LUT UP2, URZ, UR21, 0x1, URZ, 0xc0, !UPT ;
        /*2130*/                   USHF.R.U32.HI UR46, URZ, 0x8, UR21 ;
        /*2140*/                   USHF.R.U32.HI UR20, URZ, 0x10, UR21 ;
        /*2150*/                   USEL UR35, URZ, 0x10, !UP5 ;
        /*2160*/                   USEL UR21, URZ, 0x10, !UP4 ;
        /*2170*/                   ULOP3.LUT UP5, URZ, UR40, 0x1, URZ, 0xc0, !UPT ;
        /*2180*/                   ULOP3.LUT UP4, URZ, UR19, 0x1, URZ, 0xc0, !UPT ;
        /*2190*/                   ISETP.NE.U32.AND P1, PT, RZ, UR30, PT ;
        /*21a0*/                   USEL UR19, URZ, 0x10, !UP3 ;
        /*21b0*/                   USEL UR31, UR31, URZ, !UP1 ;
        /*21c0*/                   ULOP3.LUT UP3, URZ, UR52, 0x1, URZ, 0xc0, !UPT ;
        /*21d0*/                   USEL UR36, URZ, 0x10, !UP5 ;
        /*21e0*/                   ULOP3.LUT UP5, URZ, UR33, 0x1, URZ, 0xc0, !UPT ;
        /*21f0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR31, PT ;
        /*2200*/                   USEL UR40, URZ, 0x10, !UP4 ;
        /*2210*/                   USEL UR33, URZ, 0x10, !UP3 ;
        /*2220*/                   ULOP3.LUT UP4, URZ, UR34, 0x1, URZ, 0xc0, !UPT ;
        /*2230*/                   USEL UR22, UR22, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2240*/                   IMAD.WIDE.U32 R36, R0, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2250*/                   USEL UR23, UR23, URZ, !UP1 ;
        /*2260*/                   USEL UR33, UR33, URZ, !UP1 ;
        /*2270*/                   USEL UR34, URZ, 0x10, !UP4 ;
        /*2280*/                   ISETP.NE.U32.AND P3, PT, RZ, UR22, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2290*/                   IMAD.WIDE.U32 R52, R0, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*22a0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR23, PT ;
        /*22b0*/                   LDGSTS.E.BYPASS.128 [R84+0x6000], desc[UR28][R36.64], P1 ;
        /*22c0*/                   USEL UR34, UR34, URZ, !UP1 ;
        /*22d0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR33, PT ;
        /*22e0*/                   ULOP3.LUT UP3, URZ, UR53, 0x1, URZ, 0xc0, !UPT ;
        /*22f0*/                   LDGSTS.E.BYPASS.128 [R84+0x7000], desc[UR28][R52.64], P2 ;
        /*2300*/                   ULOP3.LUT UP4, URZ, UR56, 0x1, URZ, 0xc0, !UPT ;
        /*2310*/                   USEL UR37, URZ, 0x10, !UP3 ;
        /*2320*/                   ISETP.NE.U32.AND P2, PT, RZ, UR34, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2330*/                   IMAD.WIDE.U32 R6, R0.reuse, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2340*/                   USEL UR35, UR35, URZ, !UP1 ;
        /*2350*/                   USEL UR36, UR36, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2360*/                   IMAD.WIDE.U32 R22, R0.reuse, 0x2, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2370*/                   ULOP3.LUT UP3, URZ, UR38, 0x1, URZ, 0xc0, !UPT ;
        /*2380*/                   LDGSTS.E.BYPASS.128 [R83+0x4000], desc[UR28][R6.64], P3 ;
        /*2390*/                   USEL UR37, UR37, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*23a0*/                   IMAD.WIDE.U32 R38, R0.reuse, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*23b0*/                   USEL UR38, URZ, 0x10, !UP4 ;
        /*23c0*/                   LDGSTS.E.BYPASS.128 [R83+0x5000], desc[UR28][R22.64], P4 ;
        /*23d0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR35, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*23e0*/                   IMAD.WIDE.U32 R54, R0.reuse, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*23f0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR36, PT ;
        /*2400*/                   LDGSTS.E.BYPASS.128 [R83+0x6000], desc[UR28][R38.64], P1 ;
        /*2410*/                   USEL UR38, UR38, URZ, !UP1 ;
        /*2420*/                   ISETP.NE.U32.AND P1, PT, RZ, UR37, PT ;
        /*2430*/                   USEL UR39, URZ, 0x10, !UP5 ;
        /*2440*/                   LDGSTS.E.BYPASS.128 [R83+0x7000], desc[UR28][R54.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2450*/                   IMAD.WIDE.U32 R8, R0, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2460*/                   ISETP.NE.U32.AND P2, PT, RZ, UR38, PT ;
        /*2470*/                   USEL UR39, UR39, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2480*/                   IMAD.WIDE.U32 R24, R0.reuse, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2490*/                   USEL UR40, UR40, URZ, !UP1 ;
        /*24a0*/                   LDGSTS.E.BYPASS.128 [R82+0x4000], desc[UR28][R8.64], P3 ;
        /*24b0*/                   USEL UR24, URZ, 0x10, !UP3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*24c0*/                   IMAD.WIDE.U32 R40, R0.reuse, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*24d0*/                   ULOP3.LUT UP4, URZ, UR51, 0x1, URZ, 0xc0, !UPT ;
        /*24e0*/                   LDGSTS.E.BYPASS.128 [R82+0x5000], desc[UR28][R24.64], P4 ;
        /*24f0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR39, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2500*/                   IMAD.WIDE.U32 R56, R0, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2510*/                   USEL UR24, UR24, URZ, !UP1 ;
        /*2520*/                   LDGSTS.E.BYPASS.128 [R82+0x6000], desc[UR28][R40.64], P1 ;
        /*2530*/                   ISETP.NE.U32.AND P1, PT, RZ, UR40, PT ;
        /*2540*/                   USEL UR25, URZ, 0x10, !UP4 ;
        /*2550*/                   LDGSTS.E.BYPASS.128 [R82+0x7000], desc[UR28][R56.64], P2 ;
        /*2560*/                   ISETP.NE.U32.AND P2, PT, RZ, UR24, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2570*/                   IMAD.WIDE.U32 R10, R0.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2580*/                   USEL UR25, UR25, URZ, !UP1 ;
        /*2590*/                   USEL UR21, UR21, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*25a0*/                   IMAD.WIDE.U32 R26, R0.reuse, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25b0*/                   LDGSTS.E.BYPASS.128 [R81+0x4000], desc[UR28][R10.64], P3 ;
        /*25c0*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*25d0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR25, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*25e0*/                   IMAD.WIDE.U32 R42, R0, 0x2, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25f0*/                   LDGSTS.E.BYPASS.128 [R81+0x5000], desc[UR28][R26.64], P1 ;
        /*2600*/                   ULOP3.LUT UP3, URZ, UR47, 0x1, URZ, 0xc0, !UPT ;
        /*2610*/                   ISETP.NE.U32.AND P1, PT, RZ, UR21, PT ;
        /*2620*/                   USEL UR22, URZ, 0x10, !UP6 ;
        /*2630*/                   LDGSTS.E.BYPASS.128 [R81+0x6000], desc[UR28][R42.64], P2 ;
        /*2640*/                   ULOP3.LUT UP6, URZ, UR26, 0x1, URZ, 0xc0, !UPT ;
        /*2650*/                   USEL UR23, URZ, 0x10, !UP2 ;
        /*2660*/                   ISETP.NE.U32.AND P2, PT, RZ, UR19, PT ;
        /*2670*/                   ULOP3.LUT UP4, URZ, UR48, 0x1, URZ, 0xc0, !UPT ;
        /*2680*/                   USEL UR26, URZ, 0x10, !UP3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2690*/                   IMAD.WIDE.U32 R58, R0.reuse, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*26a0*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*26b0*/                   ULOP3.LUT UP5, URZ, UR27, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*26c0*/                   IMAD.WIDE.U32 R12, R0, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*26d0*/                   USEL UR23, UR23, URZ, !UP1 ;
        /*26e0*/                   LDGSTS.E.BYPASS.128 [R81+0x7000], desc[UR28][R58.64], P3 ;
        /*26f0*/                   USEL UR27, URZ, 0x10, !UP4 ;
        /*2700*/                   USEL UR26, UR26, URZ, !UP1 ;
        /*2710*/                   ISETP.NE.U32.AND P3, PT, RZ, UR22, PT ;
        /*2720*/                   ULOP3.LUT UP4, URZ, UR44, 0x1, URZ, 0xc0, !UPT ;
        /*2730*/                   ISETP.NE.U32.AND P4, PT, RZ, UR23, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2740*/                   IMAD.WIDE.U32 R28, R0.reuse, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2750*/                   LDGSTS.E.BYPASS.128 [R80+0x4000], desc[UR28][R12.64], P1 ;
        /*2760*/                   USEL UR30, URZ, 0x10, !UP4 ;
        /*2770*/                   ISETP.NE.U32.AND P1, PT, RZ, UR26, PT ;
        /*2780*/                   USEL UR27, UR27, URZ, !UP1 ;
        /*2790*/                   LDGSTS.E.BYPASS.128 [R80+0x5000], desc[UR28][R28.64], P2 ;
        /*27a0*/                   ULOP3.LUT UP4, URZ, UR46, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*27b0*/                   IMAD.WIDE.U32 R44, R0, 0x2, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*27c0*/                   USEL UR31, URZ, 0x10, !UP4 ;
        /*27d0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR27, PT ;
        /*27e0*/                   ULOP3.LUT UP4, URZ, UR15, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*27f0*/                   IMAD.WIDE.U32 R60, R0.reuse, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2800*/                   USEL UR15, URZ, 0x10, !UP5 ;
        /*2810*/                   LDGSTS.E.BYPASS.128 [R80+0x6000], desc[UR28][R44.64], P3 ;
        /*2820*/                   USEL UR30, UR30, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2830*/                   IMAD.WIDE.U32 R14, R0, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2840*/                   ULOP3.LUT UP5, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
        /*2850*/                   LDGSTS.E.BYPASS.128 [R80+0x7000], desc[UR28][R60.64], P4 ;
        /*2860*/                   USEL UR31, UR31, URZ, !UP1 ;
        /*2870*/                   USEL UR20, URZ, 0x10, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2880*/                   IMAD.WIDE.U32 R30, R0, 0x2, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2890*/                   USEL UR15, UR15, URZ, !UP1 ;
        /*28a0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR30, PT ;
        /*28b0*/                   ULOP3.LUT UP3, URZ, UR43, 0x1, URZ, 0xc0, !UPT ;
        /*28c0*/                   LDGSTS.E.BYPASS.128 [R79+0x4000], desc[UR28][R14.64], P1 ;
        /*28d0*/                   USEL UR20, UR20, URZ, !UP1 ;
        /*28e0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR31, PT ;
        /*28f0*/                   ULOP3.LUT UP2, URZ, UR45, 0x1, URZ, 0xc0, !UPT ;
        /*2900*/                   LDGSTS.E.BYPASS.128 [R79+0x5000], desc[UR28][R30.64], P2 ;
        /*2910*/                   USEL UR24, URZ, 0x10, !UP3 ;
        /*2920*/                   ISETP.NE.U32.AND P5, PT, RZ, UR15, PT ;
        /*2930*/                   ULOP3.LUT UP3, URZ, UR41, 0x1, URZ, 0xc0, !UPT ;
        /*2940*/                   ISETP.NE.U32.AND P2, PT, RZ, UR20, PT ;
        /*2950*/                   USEL UR19, URZ, 0x10, !UP4 ;
        /*2960*/                   ULOP3.LUT UP6, URZ, UR42, 0x1, URZ, 0xc0, !UPT ;
        /*2970*/                   USEL UR21, URZ, 0x10, !UP5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2980*/                   IMAD.WIDE.U32 R46, R0.reuse, 0x2, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2990*/                   USEL UR22, URZ, 0x10, !UP2 ;
        /*29a0*/                   USEL UR23, URZ, 0x10, !UP3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*29b0*/                   IMAD.WIDE.U32 R62, R0, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*29c0*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*29d0*/                   LDGSTS.E.BYPASS.128 [R79+0x6000], desc[UR28][R46.64], P3 ;
        /*29e0*/                   USEL UR25, URZ, 0x10, !UP6 ;
        /*29f0*/                   USEL UR21, UR21, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a00*/                   IMAD.WIDE.U32 R16, R0.reuse, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a10*/                   USEL UR24, UR24, URZ, !UP1 ;
        /*2a20*/                   LDGSTS.E.BYPASS.128 [R79+0x7000], desc[UR28][R62.64], P1 ;
        /*2a30*/                   USEL UR22, UR22, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a40*/                   IMAD.WIDE.U32 R32, R0, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a50*/                   USEL UR23, UR23, URZ, !UP1 ;
        /*2a60*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*2a70*/                   USEL UR25, UR25, URZ, !UP1 ;
        /*2a80*/                   ISETP.NE.U32.AND P4, PT, RZ, UR21, PT ;
        /*2a90*/                   LDGSTS.E.BYPASS.128 [R78+0x4000], desc[UR28][R16.64], P5 ;
        /*2aa0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR24, PT ;
        /*2ab0*/                   ISETP.NE.U32.AND P6, PT, RZ, UR22, PT ;
        /*2ac0*/                   LDGSTS.E.BYPASS.128 [R78+0x5000], desc[UR28][R32.64], P2 ;
        /*2ad0*/                   ISETP.NE.U32.AND P5, PT, RZ, UR23, PT ;
        /*2ae0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR25, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2af0*/                   IMAD.WIDE.U32 R48, R0.reuse, 0x2, R48 ;
        /*2b00*/                   STL [R1+0x18], R84 ;
        /*2b10*/                   IMAD.WIDE.U32 R64, R0.reuse, 0x2, R64 ;
        /*2b20*/                   STL [R1+0x14], R83 ;
        /*2b30*/                   IMAD.WIDE.U32 R18, R0, 0x2, R18 ;
        /*2b40*/                   STL [R1+0x10], R82 ;
        /*2b50*/                   IADD3 R9, PT, PT, R2, UR14, RZ ;
        /*2b60*/                   IMAD.WIDE.U32 R34, R0.reuse, 0x2, R34 ;
        /*2b70*/                   STL [R1+0xc], R81 ;
        /*2b80*/                   IADD3 R8, PT, PT, R0.reuse, UR14, RZ ;
        /*2b90*/                   IMAD.WIDE.U32 R50, R0.reuse, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2ba0*/                   LDGSTS.E.BYPASS.128 [R78+0x6000], desc[UR28][R48.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2bb0*/                   IMAD.WIDE.U32 R66, R0, 0x2, R66 ;
        /*2bc0*/                   STL [R1+0x8], R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2bd0*/                   LDGSTS.E.BYPASS.128 [R78+0x7000], desc[UR28][R64.64], P4 ;
        /*2be0*/                   STL [R1+0x4], R79 ;
        /*2bf0*/                   LDGSTS.E.BYPASS.128 [R252+0x4000], desc[UR28][R18.64], P3 ;
        /*2c00*/                   STL [R1], R78 ;
        /*2c10*/                   LDGSTS.E.BYPASS.128 [R252+0x5000], desc[UR28][R34.64], P6 ;
        /*2c20*/                   LDGSTS.E.BYPASS.128 [R252+0x6000], desc[UR28][R50.64], P5 ;
        /*2c30*/                   STL [R1+0x48], RZ ;
        /*2c40*/                   LDGSTS.E.BYPASS.128 [R252+0x7000], desc[UR28][R66.64], P2 ;
        /*2c50*/                   STL [R1+0x50], R9 ;
        /*2c60*/                   LDGDEPBAR ;
        /*2c70*/                   STL [R1+0x4c], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2c80*/                   UISETP.GE.U32.AND UP1, UPT, UR11, UR9, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*2c90*/                   LOP3.LUT R3, R76.reuse, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2ca0*/                   IMAD.MOV.U32 R10, RZ, RZ, -0x1f528714 ;
        /*2cb0*/                   CS2R R168, SRZ ;
        /*2cc0*/                   CS2R R152, SRZ ;
        /*2cd0*/                   CS2R R148, SRZ ;
        /*2ce0*/                   CS2R R144, SRZ ;
        /*2cf0*/                   CS2R R140, SRZ ;
        /*2d00*/                   CS2R R136, SRZ ;
        /*2d10*/                   CS2R R132, SRZ ;
        /*2d20*/                   CS2R R12, SRZ ;
        /*2d30*/                   CS2R R20, SRZ ;
        /*2d40*/                   CS2R R32, SRZ ;
        /*2d50*/                   CS2R R48, SRZ ;
        /*2d60*/                   CS2R R64, SRZ ;
        /*2d70*/                   CS2R R80, SRZ ;
        /*2d80*/                   CS2R R100, SRZ ;
        /*2d90*/                   CS2R R172, SRZ ;
        /*2da0*/                   CS2R R156, SRZ ;
        /*2db0*/                   CS2R R24, SRZ ;
        /*2dc0*/                   CS2R R36, SRZ ;
        /*2dd0*/                   CS2R R52, SRZ ;
        /*2de0*/                   CS2R R68, SRZ ;
        /*2df0*/                   CS2R R88, SRZ ;
        /*2e00*/                   CS2R R108, SRZ ;
        /*2e10*/                   CS2R R176, SRZ ;
        /*2e20*/                   CS2R R160, SRZ ;
        /*2e30*/                   CS2R R28, SRZ ;
        /*2e40*/                   CS2R R40, SRZ ;
        /*2e50*/                   CS2R R56, SRZ ;
        /*2e60*/                   CS2R R72, SRZ ;
        /*2e70*/                   CS2R R96, SRZ ;
        /*2e80*/                   CS2R R116, SRZ ;
        /*2e90*/                   CS2R R124, SRZ ;
        /*2ea0*/                   CS2R R164, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2eb0*/                   LOP3.LUT R4, R76.reuse, 0x18, RZ, 0xc0, !PT ;
        /*2ec0*/                   IMAD.SHL.U32 R6, R76.reuse, 0x8, RZ ;
        /*2ed0*/                   LOP3.LUT R5, R76, 0x1, RZ, 0xc0, !PT ;
        /*2ee0*/                   SHF.L.U32 R7, R3, 0x4, RZ ;
        /*2ef0*/                   BRA.U UP1, `(.L_x_0) ;
        /*2f00*/                   IMAD.SHL.U32 R8, R76, 0x4, RZ ;
        /*2f10*/                   LOP3.LUT R6, R6, 0x18, RZ, 0xc0, !PT ;
        /*2f20*/                   LDC R10, c[0x0][0x3d0] ;
        /*2f30*/                   USHF.R.S32.HI UR20, URZ, 0x1f, UR18 ;
        /*2f40*/                   IMAD.SHL.U32 R0, R0, 0x2, RZ ;
        /*2f50*/                   LOP3.LUT R8, R8, 0x18, RZ, 0xc0, !PT ;
        /*2f60*/                   USHF.R.S32.HI UR19, URZ, 0x1f, UR16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2f70*/                   CS2R R168, SRZ ;
        /*2f80*/                   CS2R R170, SRZ ;
        /*2f90*/                   IADD3 R9, PT, PT, R8, UR14, RZ ;
        /*2fa0*/                   IMAD.SHL.U32 R8, R3, 0x200, RZ ;
        /*2fb0*/                   CS2R R152, SRZ ;
        /*2fc0*/                   IMAD.SHL.U32 R3, R4.reuse, 0x2, RZ ;
        /*2fd0*/                   LEA.HI R4, R4, R9, RZ, 0x1e ;
        /*2fe0*/                   IMAD.U32 R9, RZ, RZ, UR32 ;
        /*2ff0*/                   CS2R R154, SRZ ;
        /*3000*/                   CS2R R148, SRZ ;
        /*3010*/                   LOP3.LUT R11, R8, R7.reuse, R3, 0xf6, !PT ;
        /*3020*/                   IMAD.IADD R8, R7, 0x1, R8 ;
        /*3030*/                   LEA R7, R2, R7, 0x9 ;
        /*3040*/                   CS2R R150, SRZ ;
        /*3050*/                   IADD3 R9, PT, PT, R9, 0x200, R2 ;
        /*3060*/                   IMAD.IADD R2, R5, 0x1, R4 ;
        /*3070*/                   LOP3.LUT R16, R8, R3, RZ, 0x3c, !PT ;
        /*3080*/                   CS2R R144, SRZ ;
        /*3090*/                   IADD3 R3, PT, PT, R6, UR14, RZ ;
        /*30a0*/                   STL [R1+0x1c], R9 ;
        /*30b0*/                   IADD3 R17, PT, PT, R7.reuse, UR14, RZ ;
        /*30c0*/                   FMUL R10, R10, 1.4426950216293334961 ;
        /*30d0*/                   LOP3.LUT R4, R7.reuse, 0x30, RZ, 0x3c, !PT ;
        /*30e0*/                   STL [R1+0x5c], R2 ;
        /*30f0*/                   LOP3.LUT R5, R7.reuse, 0x40, RZ, 0x3c, !PT ;
        /*3100*/                   CS2R R146, SRZ ;
        /*3110*/                   LOP3.LUT R6, R7.reuse, 0x50, RZ, 0x3c, !PT ;
        /*3120*/                   STL [R1+0x48], RZ ;
        /*3130*/                   LOP3.LUT R8, R7.reuse, 0x60, RZ, 0x3c, !PT ;
        /*3140*/                   CS2R R140, SRZ ;
        /*3150*/                   LOP3.LUT R9, R7.reuse, 0x70, RZ, 0x3c, !PT ;
        /*3160*/                   STL [R1+0x58], R3 ;
        /*3170*/                   R2UR UR61, R10 ;
        /*3180*/                   IMAD.MOV.U32 R10, RZ, RZ, -0x1f528714 ;
        /*3190*/                   LOP3.LUT R2, R7.reuse, 0x10, RZ, 0x3c, !PT ;
        /*31a0*/                   STL [R1+0x3c], R17 ;
        /*31b0*/                   CS2R R142, SRZ ;
        /*31c0*/                   CS2R R136, SRZ ;
        /*31d0*/                   IADD3 R2, PT, PT, R2, UR14, RZ ;
        /*31e0*/                   CS2R R138, SRZ ;
        /*31f0*/                   CS2R R132, SRZ ;
        /*3200*/                   LOP3.LUT R3, R7, 0x20, RZ, 0x3c, !PT ;
        /*3210*/                   CS2R R134, SRZ ;
        /*3220*/                   STL [R1+0x38], R2 ;
        /*3230*/                   CS2R R12, SRZ ;
        /*3240*/                   IADD3 R7, PT, PT, R3, UR14, RZ ;
        /*3250*/                   CS2R R14, SRZ ;
        /*3260*/                   IADD3 R3, PT, PT, R4, UR14, RZ ;
        /*3270*/                   CS2R R20, SRZ ;
        /*3280*/                   IADD3 R4, PT, PT, R6, UR14, RZ ;
        /*3290*/                   STL [R1+0x34], R7 ;
        /*32a0*/                   CS2R R22, SRZ ;
        /*32b0*/                   CS2R R32, SRZ ;
        /*32c0*/                   IADD3 R2, PT, PT, R5, UR14, RZ ;
        /*32d0*/                   STL [R1+0x30], R3 ;
        /*32e0*/                   IADD3 R5, PT, PT, R11.reuse, UR14, RZ ;
        /*32f0*/                   CS2R R34, SRZ ;
        /*3300*/                   CS2R R48, SRZ ;
        /*3310*/                   STL [R1+0x2c], R2 ;
        /*3320*/                   CS2R R50, SRZ ;
        /*3330*/                   CS2R R64, SRZ ;
        /*3340*/                   CS2R R66, SRZ ;
        /*3350*/                   STL [R1+0x28], R4 ;
        /*3360*/                   CS2R R80, SRZ ;
        /*3370*/                   IADD3 R3, PT, PT, R8, UR14, RZ ;
        /*3380*/                   CS2R R82, SRZ ;
        /*3390*/                   CS2R R100, SRZ ;
        /*33a0*/                   CS2R R102, SRZ ;
        /*33b0*/                   LOP3.LUT R2, R11, 0x40, RZ, 0x3c, !PT ;
        /*33c0*/                   STL [R1+0x24], R3 ;
        /*33d0*/                   CS2R R172, SRZ ;
        /*33e0*/                   CS2R R174, SRZ ;
        /*33f0*/                   IADD3 R4, PT, PT, R9, UR14, RZ ;
        /*3400*/                   CS2R R156, SRZ ;
        /*3410*/                   CS2R R158, SRZ ;
        /*3420*/                   CS2R R24, SRZ ;
        /*3430*/                   CS2R R26, SRZ ;
        /*3440*/                   STL [R1+0x20], R4 ;
        /*3450*/                   CS2R R36, SRZ ;
        /*3460*/                   LOP3.LUT R3, R16, 0x40, RZ, 0x3c, !PT ;
        /*3470*/                   CS2R R38, SRZ ;
        /*3480*/                   STL [R1+0x44], R5 ;
        /*3490*/                   CS2R R52, SRZ ;
        /*34a0*/                   CS2R R54, SRZ ;
        /*34b0*/                   CS2R R68, SRZ ;
        /*34c0*/                   CS2R R70, SRZ ;
        /*34d0*/                   CS2R R88, SRZ ;
        /*34e0*/                   IADD3 R4, PT, PT, R2, UR14, RZ ;
        /*34f0*/                   CS2R R90, SRZ ;
        /*3500*/                   CS2R R108, SRZ ;
        /*3510*/                   CS2R R110, SRZ ;
        /*3520*/                   CS2R R176, SRZ ;
        /*3530*/                   STL [R1+0x40], R4 ;
        /*3540*/                   CS2R R178, SRZ ;
        /*3550*/                   CS2R R160, SRZ ;
        /*3560*/                   CS2R R162, SRZ ;
        /*3570*/                   CS2R R28, SRZ ;
        /*3580*/                   CS2R R30, SRZ ;
        /*3590*/                   CS2R R40, SRZ ;
        /*35a0*/                   CS2R R42, SRZ ;
        /*35b0*/                   CS2R R56, SRZ ;
        /*35c0*/                   CS2R R58, SRZ ;
        /*35d0*/                   CS2R R72, SRZ ;
        /*35e0*/                   CS2R R74, SRZ ;
        /*35f0*/                   CS2R R96, SRZ ;
        /*3600*/                   CS2R R98, SRZ ;
        /*3610*/                   CS2R R116, SRZ ;
        /*3620*/                   CS2R R118, SRZ ;
        /*3630*/                   CS2R R124, SRZ ;
        /*3640*/                   CS2R R126, SRZ ;
        /*3650*/                   CS2R R164, SRZ ;
        /*3660*/                   CS2R R166, SRZ ;
        /*3670*/                   IADD3 R2, PT, PT, R16, UR14, RZ ;
        /*3680*/                   UIADD3 UR15, UPT, UPT, -UR10, UR17, URZ ;
        /*3690*/                   IADD3 R3, PT, PT, R3, UR14, RZ ;
        /*36a0*/                   USHF.L.U64.HI UR17, UR18, 0x1, UR20 ;
        /*36b0*/                   UIADD3 UR57, UPT, UPT, UR9, -0x10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*36c0*/                   LDCU UR58, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*36d0*/                   LDCU UR59, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*36e0*/                   LDCU UR60, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*36f0*/                   LDCU.64 UR30, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3700*/                   LDCU.64 UR32, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*3710*/                   LDCU.64 UR34, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3720*/                   USHF.L.U64.HI UR16, UR16, 0x1, UR19 ;
        /*3730*/                   UMOV UR18, UR11 ;
.L_x_1:
        /*3740*/                   LDL R6, [R1+0x5c] ;
        /*3750*/                   LDL R4, [R1+0x58] ;
        /*3760*/                   LDL R180, [R1+0x44] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3770*/                   SEL R5, RZ, 0x1, !P0 ;
        /*3780*/                   LDL R11, [R1+0x40] ;
        /*3790*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*37a0*/                   LDL R184, [R1+0x3c] ;
        /*37b0*/                   LDL R188, [R1+0x38] ;
        /*37c0*/                   LDL.LU R192, [R1+0x1c] ;
        /*37d0*/                   STS.U8 [R6+0x9000], R5 ;
        /*37e0*/                   NOP ;
        /*37f0*/                   LDS.64 R8, [R4+0x9000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3800*/                   DEPBAR.LE SB0, 0x0 ;
        /*3810*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3820*/                   LDSM.16.M88.4 R16, [R180+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3830*/                   LDSM.16.M88.4 R112, [R2] ;
        /*3840*/                   LDSM.16.M88.4 R92, [R2+0x2000] ;
        /*3850*/                   LDSM.16.M88.4 R104, [R2+0x1000] ;
        /*3860*/                   LDSM.16.M88.4 R76, [R2+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3870*/                   LDSM.16.M88.4 R84, [R11+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3880*/                   LOP3.LUT P5, RZ, R9, 0x10000, RZ, 0xc0, !PT ;
        /*3890*/                   LOP3.LUT P1, RZ, R8.reuse, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*38a0*/                   LDSM.16.MT88.4 R224, [R184+0x4000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*38b0*/                   LOP3.LUT P2, RZ, R8.reuse, 0x100, RZ, 0xc0, !PT ;
        /*38c0*/                   LOP3.LUT P3, RZ, R8, 0x10000, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*38d0*/                   LDSM.16.MT88.4 R220, [R184+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*38e0*/                   LOP3.LUT P4, RZ, R9, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*38f0*/                   LDSM.16.MT88.4 R196, [R184+0x4100] ;
        /*3900*/                   LDSM.16.MT88.4 R212, [R188+0x4080] ;
	// Compute QK with tensor cores and update max, scale and exponentials for online softmax.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3910*/                   IMAD.MOV.U32 R4, RZ, RZ, R16 ;
        /*3920*/                   MOV R5, R16 ;
        /*3930*/                   IMAD.MOV.U32 R6, RZ, RZ, R17.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3940*/                   LDSM.16.MT88.4 R216, [R188+0x4000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3950*/                   IMAD.MOV.U32 R7, RZ, RZ, R17 ;
        /*3960*/                   HMMA.16816.F32.BF16 R60, R4.reuse, R112, RZ ;
        /*3970*/                   HMMA.16816.F32.BF16 R120, R4, R92, RZ ;
        /*3980*/                   IMAD.MOV.U32 R128, RZ, RZ, R18.reuse ;
        /*3990*/                   MOV R130, R19 ;
        /*39a0*/                   IMAD.MOV.U32 R129, RZ, RZ, R18 ;
        /*39b0*/                   HMMA.16816.F32.BF16 R44, R4, R104, RZ ;
        /*39c0*/                   IMAD.MOV.U32 R131, RZ, RZ, R19 ;
        /*39d0*/                   HMMA.16816.F32.BF16 R4, R4, R76, RZ ;
        /*39e0*/                   IMAD.MOV.U32 R16, RZ, RZ, R18.reuse ;
        /*39f0*/                   IMAD.MOV.U32 R17, RZ, RZ, R18 ;
        /*3a00*/                   HMMA.16816.F32.BF16 R112, R128, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a10*/                   LDSM.16.M88.4 R60, [R3] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a20*/                   IMAD.MOV.U32 R18, RZ, RZ, R19 ;
        /*3a30*/                   HMMA.16816.F32.BF16 R92, R128.reuse, R94, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a40*/                   LDSM.16.M88.4 R120, [R3+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a50*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a60*/                   LDSM.16.M88.4 R44, [R3+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a70*/                   HMMA.16816.F32.BF16 R76, R16, R78, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a80*/                   LDSM.16.M88.4 R4, [R3+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a90*/                   MOV R16, R84 ;
        /*3aa0*/                   IMAD.MOV.U32 R17, RZ, RZ, R84 ;
        /*3ab0*/                   IMAD.MOV.U32 R18, RZ, RZ, R85.reuse ;
        /*3ac0*/                   IMAD.MOV.U32 R19, RZ, RZ, R85 ;
        /*3ad0*/                   HMMA.16816.F32.BF16 R112, R16.reuse, R60, R112 ;
        /*3ae0*/                   HMMA.16816.F32.BF16 R92, R16, R120, R92 ;
        /*3af0*/                   IMAD.MOV.U32 R128, RZ, RZ, R86 ;
        /*3b00*/                   MOV R129, R86 ;
        /*3b10*/                   IMAD.MOV.U32 R130, RZ, RZ, R87 ;
        /*3b20*/                   HMMA.16816.F32.BF16 R104, R16, R44, R104 ;
        /*3b30*/                   IMAD.MOV.U32 R131, RZ, RZ, R87 ;
        /*3b40*/                   HMMA.16816.F32.BF16 R76, R16, R4, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3b50*/                   LDSM.16.M88.4 R16, [R180+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b60*/                   IMAD.MOV.U32 R84, RZ, RZ, R86.reuse ;
        /*3b70*/                   IMAD.MOV.U32 R85, RZ, RZ, R86 ;
        /*3b80*/                   HMMA.16816.F32.BF16 R60, R128, R62, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3b90*/                   LDSM.16.M88.4 R112, [R2+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ba0*/                   MOV R86, R87 ;
        /*3bb0*/                   HMMA.16816.F32.BF16 R120, R128.reuse, R122, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3bc0*/                   LDSM.16.M88.4 R92, [R2+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3bd0*/                   HMMA.16816.F32.BF16 R44, R128, R46, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3be0*/                   LDSM.16.M88.4 R104, [R2+0x1080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3bf0*/                   HMMA.16816.F32.BF16 R4, R84, R6, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3c00*/                   LDSM.16.M88.4 R76, [R2+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3c10*/                   IMAD.MOV.U32 R84, RZ, RZ, R16 ;
        /*3c20*/                   IMAD.MOV.U32 R85, RZ, RZ, R16 ;
        /*3c30*/                   IMAD.MOV.U32 R86, RZ, RZ, R17.reuse ;
        /*3c40*/                   IMAD.MOV.U32 R87, RZ, RZ, R17 ;
        /*3c50*/                   HMMA.16816.F32.BF16 R60, R84.reuse, R112, R60 ;
        /*3c60*/                   HMMA.16816.F32.BF16 R120, R84, R92, R120 ;
        /*3c70*/                   MOV R128, R18 ;
        /*3c80*/                   IMAD.MOV.U32 R129, RZ, RZ, R18 ;
        /*3c90*/                   HMMA.16816.F32.BF16 R44, R84, R104, R44 ;
        /*3ca0*/                   IMAD.MOV.U32 R130, RZ, RZ, R19.reuse ;
        /*3cb0*/                   IMAD.MOV.U32 R131, RZ, RZ, R19 ;
        /*3cc0*/                   HMMA.16816.F32.BF16 R4, R84, R76, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3cd0*/                   LDSM.16.M88.4 R84, [R11+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ce0*/                   IMAD.MOV.U32 R16, RZ, RZ, R18 ;
        /*3cf0*/                   MOV R17, R18 ;
        /*3d00*/                   HMMA.16816.F32.BF16 R112, R128, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d10*/                   LDSM.16.M88.4 R60, [R3+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d20*/                   IMAD.MOV.U32 R18, RZ, RZ, R19 ;
        /*3d30*/                   HMMA.16816.F32.BF16 R92, R128.reuse, R94, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d40*/                   LDSM.16.M88.4 R120, [R3+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d50*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d60*/                   LDSM.16.M88.4 R44, [R3+0x1080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d70*/                   HMMA.16816.F32.BF16 R76, R16, R78, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d80*/                   LDSM.16.M88.4 R4, [R3+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d90*/                   IMAD.MOV.U32 R16, RZ, RZ, R84.reuse ;
        /*3da0*/                   MOV R19, R85 ;
        /*3db0*/                   IMAD.MOV.U32 R17, RZ, RZ, R84 ;
        /*3dc0*/                   IMAD.MOV.U32 R18, RZ, RZ, R85 ;
        /*3dd0*/                   HMMA.16816.F32.BF16 R112, R16.reuse, R60, R112 ;
        /*3de0*/                   HMMA.16816.F32.BF16 R92, R16, R120, R92 ;
        /*3df0*/                   IMAD.MOV.U32 R128, RZ, RZ, R86.reuse ;
        /*3e00*/                   IMAD.MOV.U32 R129, RZ, RZ, R86 ;
        /*3e10*/                   HMMA.16816.F32.BF16 R104, R16, R44, R104 ;
        /*3e20*/                   IMAD.MOV.U32 R130, RZ, RZ, R87.reuse ;
        /*3e30*/                   IMAD.MOV.U32 R131, RZ, RZ, R87 ;
        /*3e40*/                   HMMA.16816.F32.BF16 R76, R16, R4, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3e50*/                   LDSM.16.M88.4 R16, [R180+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e60*/                   MOV R84, R86 ;
        /*3e70*/                   IMAD.MOV.U32 R85, RZ, RZ, R86 ;
        /*3e80*/                   HMMA.16816.F32.BF16 R60, R128, R62, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3e90*/                   LDSM.16.M88.4 R112, [R2+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ea0*/                   IMAD.MOV.U32 R86, RZ, RZ, R87 ;
        /*3eb0*/                   HMMA.16816.F32.BF16 R120, R128.reuse, R122, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3ec0*/                   LDSM.16.M88.4 R92, [R2+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ed0*/                   HMMA.16816.F32.BF16 R44, R128, R46, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3ee0*/                   LDSM.16.M88.4 R104, [R2+0x1100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ef0*/                   HMMA.16816.F32.BF16 R4, R84, R6, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3f00*/                   LDSM.16.M88.4 R76, [R2+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3f10*/                   IMAD.MOV.U32 R84, RZ, RZ, R16.reuse ;
        /*3f20*/                   MOV R86, R17 ;
        /*3f30*/                   IMAD.MOV.U32 R85, RZ, RZ, R16 ;
        /*3f40*/                   IMAD.MOV.U32 R87, RZ, RZ, R17 ;
        /*3f50*/                   HMMA.16816.F32.BF16 R60, R84.reuse, R112, R60 ;
        /*3f60*/                   HMMA.16816.F32.BF16 R120, R84, R92, R120 ;
        /*3f70*/                   IMAD.MOV.U32 R128, RZ, RZ, R18.reuse ;
        /*3f80*/                   MOV R131, R19 ;
        /*3f90*/                   IMAD.MOV.U32 R129, RZ, RZ, R18 ;
        /*3fa0*/                   HMMA.16816.F32.BF16 R44, R84, R104, R44 ;
        /*3fb0*/                   IMAD.MOV.U32 R130, RZ, RZ, R19 ;
        /*3fc0*/                   HMMA.16816.F32.BF16 R4, R84, R76, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3fd0*/                   LDSM.16.M88.4 R84, [R11+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3fe0*/                   IMAD.MOV.U32 R16, RZ, RZ, R18.reuse ;
        /*3ff0*/                   IMAD.MOV.U32 R17, RZ, RZ, R18 ;
        /*4000*/                   HMMA.16816.F32.BF16 R112, R128, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4010*/                   LDSM.16.M88.4 R60, [R3+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4020*/                   IMAD.MOV.U32 R18, RZ, RZ, R19 ;
        /*4030*/                   HMMA.16816.F32.BF16 R92, R128.reuse, R94, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4040*/                   LDSM.16.M88.4 R120, [R3+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4050*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4060*/                   LDSM.16.M88.4 R44, [R3+0x1100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4070*/                   HMMA.16816.F32.BF16 R76, R16, R78, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4080*/                   LDSM.16.M88.4 R16, [R3+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4090*/                   IMAD.MOV.U32 R4, RZ, RZ, R84 ;
        /*40a0*/                   MOV R5, R84 ;
        /*40b0*/                   IMAD.MOV.U32 R6, RZ, RZ, R85 ;
        /*40c0*/                   IMAD.MOV.U32 R7, RZ, RZ, R85 ;
        /*40d0*/                   HMMA.16816.F32.BF16 R112, R4.reuse, R60, R112 ;
        /*40e0*/                   HMMA.16816.F32.BF16 R92, R4, R120, R92 ;
        /*40f0*/                   IMAD.MOV.U32 R128, RZ, RZ, R86.reuse ;
        /*4100*/                   MOV R130, R87 ;
        /*4110*/                   IMAD.MOV.U32 R129, RZ, RZ, R86 ;
        /*4120*/                   HMMA.16816.F32.BF16 R104, R4, R44, R104 ;
        /*4130*/                   IMAD.MOV.U32 R131, RZ, RZ, R87 ;
        /*4140*/                   HMMA.16816.F32.BF16 R76, R4, R16, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*4150*/                   LDSM.16.M88.4 R4, [R180+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4160*/                   IMAD.MOV.U32 R84, RZ, RZ, R86.reuse ;
        /*4170*/                   IMAD.MOV.U32 R85, RZ, RZ, R86 ;
        /*4180*/                   HMMA.16816.F32.BF16 R60, R128, R62, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4190*/                   LDSM.16.M88.4 R112, [R2+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*41a0*/                   IMAD.MOV.U32 R86, RZ, RZ, R87 ;
        /*41b0*/                   HMMA.16816.F32.BF16 R120, R128.reuse, R122, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*41c0*/                   LDSM.16.M88.4 R92, [R2+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*41d0*/                   HMMA.16816.F32.BF16 R44, R128, R46, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*41e0*/                   LDSM.16.M88.4 R104, [R2+0x1180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*41f0*/                   HMMA.16816.F32.BF16 R16, R84, R18, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4200*/                   LDSM.16.M88.4 R84, [R2+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4210*/                   MOV R76, R4 ;
        /*4220*/                   IMAD.MOV.U32 R77, RZ, RZ, R4 ;
        /*4230*/                   IMAD.MOV.U32 R78, RZ, RZ, R5.reuse ;
        /*4240*/                   IMAD.MOV.U32 R79, RZ, RZ, R5 ;
        /*4250*/                   HMMA.16816.F32.BF16 R60, R76.reuse, R112, R60 ;
        /*4260*/                   HMMA.16816.F32.BF16 R120, R76, R92, R120 ;
        /*4270*/                   IMAD.MOV.U32 R128, RZ, RZ, R6 ;
        /*4280*/                   MOV R129, R6 ;
        /*4290*/                   IMAD.MOV.U32 R130, RZ, RZ, R7 ;
        /*42a0*/                   HMMA.16816.F32.BF16 R44, R76, R104, R44 ;
        /*42b0*/                   IMAD.MOV.U32 R131, RZ, RZ, R7 ;
        /*42c0*/                   HMMA.16816.F32.BF16 R16, R76, R84, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*42d0*/                   LDSM.16.M88.4 R76, [R11+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*42e0*/                   HMMA.16816.F32.BF16 R112, R128.reuse, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*42f0*/                   LDSM.16.M88.4 R60, [R3+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4300*/                   HMMA.16816.F32.BF16 R92, R128, R94, R120 ;
        /*4310*/                   IMAD.MOV.U32 R120, RZ, RZ, R6.reuse ;
        /*4320*/                   MOV R122, R7 ;
        /*4330*/                   IMAD.MOV.U32 R121, RZ, RZ, R6 ;
        /*4340*/                   IMAD.MOV.U32 R123, RZ, RZ, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4350*/                   LDSM.16.M88.4 R4, [R3+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4360*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4370*/                   LDSM.16.M88.4 R44, [R3+0x1180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4380*/                   HMMA.16816.F32.BF16 R84, R120, R86, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4390*/                   LDSM.16.M88.4 R16, [R3+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*43a0*/                   IMAD.MOV.U32 R120, RZ, RZ, R76.reuse ;
        /*43b0*/                   MOV R123, R77 ;
        /*43c0*/                   IMAD.MOV.U32 R121, RZ, RZ, R76 ;
        /*43d0*/                   IMAD.MOV.U32 R122, RZ, RZ, R77 ;
        /*43e0*/                   HMMA.16816.F32.BF16 R112, R120.reuse, R60, R112 ;
        /*43f0*/                   HMMA.16816.F32.BF16 R92, R120.reuse, R4, R92 ;
        /*4400*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R44, R104 ;
        /*4410*/                   HMMA.16816.F32.BF16 R84, R120, R16, R84 ;
        /*4420*/                   IMAD.MOV.U32 R120, RZ, RZ, R78 ;
        /*4430*/                   IMAD.MOV.U32 R121, RZ, RZ, R78 ;
        /*4440*/                   IMAD.MOV.U32 R122, RZ, RZ, R79.reuse ;
        /*4450*/                   IMAD.MOV.U32 R123, RZ, RZ, R79 ;
        /*4460*/                   HMMA.16816.F32.BF16 R60, R120, R62, R112 ;
        /*4470*/                   MOV R112, R78 ;
        /*4480*/                   IMAD.MOV.U32 R113, RZ, RZ, R78.reuse ;
        /*4490*/                   IMAD.MOV.U32 R114, RZ, RZ, R79.reuse ;
        /*44a0*/                   IMAD.MOV.U32 R115, RZ, RZ, R79 ;
        /*44b0*/                   IMAD.MOV.U32 R76, RZ, RZ, R78.reuse ;
        /*44c0*/                   IMAD.MOV.U32 R77, RZ, RZ, R78 ;
        /*44d0*/                   HMMA.16816.F32.BF16 R44, R112, R46, R104 ;
        /*44e0*/                   IMAD.MOV.U32 R104, RZ, RZ, R78 ;
        /*44f0*/                   MOV R105, R78 ;
        /*4500*/                   MOV R78, R79 ;
        /*4510*/                   IMAD.MOV.U32 R106, RZ, RZ, R79.reuse ;
        /*4520*/                   IMAD.MOV.U32 R107, RZ, RZ, R79 ;
        /*4530*/                   HMMA.16816.F32.BF16 R16, R76, R18, R84 ;
        /*4540*/                   HMMA.16816.F32.BF16 R4, R104, R6, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4550*/                   SHF.R.U32.HI R11, RZ, 0x18, R9.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4560*/                   FMUL R45, R45, UR61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4570*/                   SHF.R.U64 R76, R8, 0x18, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4580*/                   FMUL R60, R60, UR61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4590*/                   LOP3.LUT P0, RZ, R11, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*45a0*/                   FMUL R61, R61, UR61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*45b0*/                   LOP3.LUT P6, RZ, R76, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*45c0*/                   FMUL R44, R44, UR61 ;
        /*45d0*/                   FMUL R62, R62, UR61 ;
        /*45e0*/                   FMUL R63, R63, UR61 ;
        /*45f0*/                   FMUL R16, R16, UR61 ;
        /*4600*/                   FMUL R11, R17, UR61 ;
        /*4610*/                   P2R R78, PR, RZ, 0x40 ;
        /*4620*/                   FMUL R46, R46, UR61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4630*/                   FSEL R45, R45, -1.00000002004087734272e+20, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4640*/                   FMUL R47, R47, UR61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4650*/                   FSEL R17, R16, -1.00000002004087734272e+20, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4660*/                   LDSM.16.MT88.4 R84, [R184+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4670*/                   FMUL R4, R4, UR61 ;
        /*4680*/                   FMUL R5, R5, UR61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4690*/                   FSEL R16, R11, -1.00000002004087734272e+20, P0 ;
        /*46a0*/                   LDL R104, [R1+0x28] ;
        /*46b0*/                   LOP3.LUT P6, RZ, R9, 0x100, RZ, 0xc0, !PT ;
        /*46c0*/                   FSEL R77, R60, -1.00000002004087734272e+20, P1 ;
        /*46d0*/                   FSEL R61, R61, -1.00000002004087734272e+20, P2 ;
        /*46e0*/                   FSEL R79, R44, -1.00000002004087734272e+20, P3 ;
        /*46f0*/                   FSEL R228, R4, -1.00000002004087734272e+20, P4 ;
        /*4700*/                   FSEL R231, R5, -1.00000002004087734272e+20, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4710*/                   FMNMX R9, R17, R16, !PT ;
        /*4720*/                   FMNMX R4, R77, R61, !PT ;
        /*4730*/                   FMNMX R5, R79, R45, !PT ;
        /*4740*/                   FMNMX3 R9, R228, R231, R9, !PT ;
        /*4750*/                   FMNMX3 R5, R4, R5, R9, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*4760*/                   SHFL.BFLY PT, R4, R5, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4770*/                   FMNMX R9, R5, R4, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*4780*/                   SHFL.BFLY PT, R4, R9, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4790*/                   SHF.R.U32.HI R8, RZ, 0x18, R8 ;
        /*47a0*/                   P2R R76, PR, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 247
        /*47b0*/                   FMNMX3 R4, R10, R9, R4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*47c0*/                   FADD R45, R45, -R4 ;
        /*47d0*/                   MUFU.EX2 R45, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*47e0*/                   LOP3.LUT P1, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*47f0*/                   FSEL R63, R63, -1.00000002004087734272e+20, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4800*/                   FSEL R181, R45, RZ, P1 ;
        /*4810*/                   ISETP.NE.AND P1, PT, R76, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4820*/                   FSEL R5, R62, -1.00000002004087734272e+20, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4830*/                   FADD R63, R63, -R4 ;
        /*4840*/                   FADD R8, R5, -R4 ;
        /*4850*/                   MUFU.EX2 R63, R63 ;
        /*4860*/                   MUFU.EX2 R8, R8 ;
        /*4870*/                   P2R R60, PR, RZ, 0x10 ;
        /*4880*/                   ISETP.NE.AND P4, PT, R78, RZ, PT ;
        /*4890*/                   F2FP.BF16.F32.PACK_AB R11, R63, R8 ;
        /*48a0*/                   PRMT R5, R11, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*48b0*/                   SEL R185, R5, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*48c0*/                   FSEL R5, R46, -1.00000002004087734272e+20, P3 ;
        /*48d0*/                   FSEL R47, R47, -1.00000002004087734272e+20, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*48e0*/                   FADD R5, R5, -R4.reuse ;
        /*48f0*/                   FADD R47, R47, -R4.reuse ;
        /*4900*/                   FADD R61, R61, -R4.reuse ;
        /*4910*/                   FADD R77, R77, -R4 ;
        /*4920*/                   MUFU.EX2 R5, R5 ;
        /*4930*/                   MUFU.EX2 R8, R47 ;
        /*4940*/                   MUFU.EX2 R61, R61 ;
        /*4950*/                   MUFU.EX2 R77, R77 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*4960*/                   SHF.R.U32.HI R9, RZ, 0x2, R192 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4970*/                   FADD R79, R79, -R4 ;
        /*4980*/                   F2FP.BF16.F32.PACK_AB R62, R8, R5 ;
        /*4990*/                   PRMT R8, R11, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*49a0*/                   IMNMX.U32 R11, R9, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*49b0*/                   IMAD.U32 R9, RZ, RZ, UR18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*49c0*/                   FSEL R180, R61, RZ, P2 ;
        /*49d0*/                   SEL R46, R8, RZ, P2 ;
        /*49e0*/                   FSEL R182, R77, RZ, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*49f0*/                   LEA R44, P2, R11, UR8, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*4a00*/                   ISETP.GE.U32.AND P1, PT, R192, UR10, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4a10*/                   MUFU.EX2 R79, R79 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*4a20*/                   LEA.HI.X R45, R11, UR7, RZ, 0x2, P2 ;
        /*4a30*/                   ISETP.LT.AND P2, PT, R9, UR57, !P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*4a40*/                   IMAD.MOV.U32 R8, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4a50*/                   PRMT R5, R62, 0x7610, R5 ;
        /*4a60*/                   LDL R11, [R1+0x54] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4a70*/                   SEL R187, R5, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*4a80*/                   FADD R5, -R4, R10 ;
        /*4a90*/                   MUFU.EX2 R5, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4aa0*/                   PRMT R10, R62, 0x7632, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*4ab0*/               @P2 LDG.E R8, desc[UR28][R44.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4ac0*/                   FSEL R183, R79, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4ad0*/                   LDSM.16.MT88.4 R76, [R188+0x4100] ;
        /*4ae0*/                   LDL R44, [R1+0x34] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4af0*/                   SEL R10, R10, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4b00*/                   FMUL R36, R5, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4b10*/                   F2FP.BF16.F32.PACK_AB R186, R181, R183 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4b20*/                   FMUL R37, R5.reuse, R37 ;
	// Compute PV with tensor cores and rescale the accumulated values using the new running maximum.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4b30*/                   F2FP.BF16.F32.PACK_AB R184, R180, R182 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4b40*/                   FMUL R38, R5, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4b50*/                   PRMT R185, R185, 0x5410, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4b60*/                   FMUL R39, R5, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4b70*/                   PRMT R187, R187, 0x5410, R10 ;
        /*4b80*/                   LDL R10, [R1+0x30] ;
        /*4b90*/                   HMMA.16816.F32.BF16 R36, R184, R76, R36 ;
        /*4ba0*/                   LDL R76, [R1+0x2c] ;
        /*4bb0*/                   ISETP.NE.AND P4, PT, R60, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4bc0*/                   LDSM.16.MT88.4 R60, [R188+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4bd0*/                   FMUL R20, R5.reuse, R20 ;
        /*4be0*/                   FMUL R21, R5.reuse, R21 ;
        /*4bf0*/                   FMUL R22, R5.reuse, R22 ;
        /*4c00*/                   FMUL R23, R5.reuse, R23 ;
        /*4c10*/                   FMUL R40, R5.reuse, R40 ;
        /*4c20*/                   FMUL R41, R5.reuse, R41 ;
        /*4c30*/                   FMUL R42, R5.reuse, R42 ;
        /*4c40*/                   FMUL R43, R5, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4c50*/                   HMMA.16816.F32.BF16 R20, R184, R220, R20 ;
        /*4c60*/                   IMAD.MOV.U32 R128, RZ, RZ, R62 ;
        /*4c70*/                   MOV R220, R63 ;
        /*4c80*/                   HMMA.16816.F32.BF16 R40, R184.reuse, R60, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4c90*/                   FMUL R32, R5.reuse, R32 ;
        /*4ca0*/                   FMUL R33, R5.reuse, R33 ;
        /*4cb0*/                   FMUL R34, R5.reuse, R34 ;
        /*4cc0*/                   FMUL R35, R5.reuse, R35 ;
        /*4cd0*/                   FMUL R56, R5.reuse, R56 ;
        /*4ce0*/                   FMUL R57, R5.reuse, R57 ;
        /*4cf0*/                   FMUL R58, R5.reuse, R58 ;
        /*4d00*/                   FMUL R59, R5.reuse, R59 ;
        /*4d10*/                   IMAD.MOV.U32 R230, RZ, RZ, R198 ;
        /*4d20*/                   IMAD.MOV.U32 R229, RZ, RZ, R199 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4d30*/                   HMMA.16816.F32.BF16 R32, R184, R212, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4d40*/                   FMUL R140, R5.reuse, R140 ;
        /*4d50*/                   FMUL R141, R5.reuse, R141 ;
        /*4d60*/                   FMUL R142, R5.reuse, R142 ;
        /*4d70*/                   FMUL R143, R5, R143 ;
        /*4d80*/                   MOV R130, R87 ;
        /*4d90*/                   IMAD.MOV.U32 R129, RZ, RZ, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4da0*/                   LDSM.16.MT88.4 R92, [R104+0x4100] ;
        /*4db0*/                   LDSM.16.MT88.4 R236, [R104+0x4180] ;
        /*4dc0*/                   LDSM.16.MT88.4 R60, [R44+0x4180] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*4dd0*/                   LOP3.LUT R11, R11, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4de0*/                   LDSM.16.MT88.4 R188, [R44+0x4000] ;
        /*4df0*/                   LDSM.16.MT88.4 R208, [R44+0x4080] ;
        /*4e00*/                   LDSM.16.MT88.4 R240, [R44+0x4100] ;
        /*4e10*/                   LDSM.16.MT88.4 R44, [R10+0x4000] ;
        /*4e20*/                   LDSM.16.MT88.4 R200, [R10+0x4080] ;
        /*4e30*/                   LDSM.16.MT88.4 R204, [R10+0x4100] ;
        /*4e40*/                   LDSM.16.MT88.4 R248, [R10+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4e50*/                   FMUL R168, R5.reuse, R168 ;
        /*4e60*/                   FMUL R169, R5.reuse, R169 ;
        /*4e70*/                   FMUL R170, R5.reuse, R170 ;
        /*4e80*/                   FMUL R171, R5.reuse, R171 ;
        /*4e90*/                   FMUL R148, R5.reuse, R148 ;
        /*4ea0*/                   FMUL R149, R5.reuse, R149 ;
        /*4eb0*/                   FMUL R150, R5.reuse, R150 ;
        /*4ec0*/                   FMUL R151, R5.reuse, R151 ;
        /*4ed0*/                   FMUL R152, R5.reuse, R152 ;
        /*4ee0*/                   FMUL R153, R5.reuse, R153 ;
        /*4ef0*/                   FMUL R154, R5, R154 ;
        /*4f00*/                   IMAD.MOV.U32 R213, RZ, RZ, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4f10*/                   HMMA.16816.F32.BF16 R56, R184, R60, R56 ;
        /*4f20*/                   IMAD.MOV.U32 R212, RZ, RZ, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4f30*/                   FMUL R155, R5, R155 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4f40*/                   LDSM.16.MT88.4 R60, [R76+0x4000] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*4f50*/                   IMAD R10, R8, 0x4, R11 ;
        /*4f60*/                   LDL R11, [R1+0x24] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4f70*/                   FMUL R52, R5.reuse, R52 ;
        /*4f80*/                   FMUL R53, R5.reuse, R53 ;
        /*4f90*/                   FMUL R54, R5.reuse, R54 ;
        /*4fa0*/                   FMUL R55, R5.reuse, R55 ;
        /*4fb0*/                   FMUL R68, R5.reuse, R68 ;
        /*4fc0*/                   FMUL R69, R5.reuse, R69 ;
        /*4fd0*/                   FMUL R70, R5.reuse, R70 ;
        /*4fe0*/                   FMUL R71, R5.reuse, R71 ;
        /*4ff0*/                   FMUL R144, R5.reuse, R144 ;
        /*5000*/                   FMUL R145, R5.reuse, R145 ;
        /*5010*/                   FMUL R146, R5.reuse, R146 ;
        /*5020*/                   FMUL R147, R5.reuse, R147 ;
        /*5030*/                   FMUL R24, R5.reuse, R24 ;
        /*5040*/                   FMUL R25, R5.reuse, R25 ;
        /*5050*/                   FMUL R26, R5.reuse, R26 ;
        /*5060*/                   FMUL R27, R5.reuse, R27 ;
        /*5070*/                   FMUL R28, R5.reuse, R28 ;
        /*5080*/                   FMUL R29, R5.reuse, R29 ;
        /*5090*/                   FMUL R30, R5.reuse, R30 ;
        /*50a0*/                   FMUL R31, R5.reuse, R31 ;
        /*50b0*/                   FMUL R64, R5.reuse, R64 ;
        /*50c0*/                   FMUL R65, R5.reuse, R65 ;
        /*50d0*/                   FMUL R66, R5.reuse, R66 ;
        /*50e0*/                   FMUL R67, R5.reuse, R67 ;
        /*50f0*/                   FMUL R48, R5.reuse, R48 ;
        /*5100*/                   FMUL R49, R5.reuse, R49 ;
        /*5110*/                   FMUL R50, R5.reuse, R50 ;
        /*5120*/                   FMUL R51, R5, R51 ;
        /*5130*/                   IMAD.MOV.U32 R131, RZ, RZ, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5140*/                   LDSM.16.MT88.4 R244, [R76+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5150*/                   HMMA.16816.F32.BF16 R140, R184.reuse, R60, R140 ;
        /*5160*/                   LDL R61, [R1+0x20] ;
        /*5170*/                   HMMA.16816.F32.BF16 R168, R184, R224, R168 ;
        /*5180*/                   IMAD.MOV.U32 R225, RZ, RZ, R192 ;
        /*5190*/                   IMAD.MOV.U32 R221, RZ, RZ, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*51a0*/                   LDSM.16.MT88.4 R192, [R76+0x4080] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*51b0*/                   IADD3 R8, PT, PT, R225.reuse, -UR10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*51c0*/               @P1 IADD3 R10, PT, PT, R225, UR15, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*51d0*/                   ISETP.GE.AND P2, PT, R8, UR5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*51e0*/                   IMNMX R10, R10, -0x1, !PT ;
        /*51f0*/                   HMMA.16816.F32.BF16 R148, R184, R188, R148 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*5200*/               @P1 SEL R10, R10, 0xffffffff, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5210*/                   IMNMX R188, RZ, R10, !PT ;
        /*5220*/                   HMMA.16816.F32.BF16 R152, R184, R216, R152 ;
        /*5230*/                   IMAD.MOV.U32 R216, RZ, RZ, R230 ;
        /*5240*/                   PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x8 ;
        /*5250*/                   HMMA.16816.F32.BF16 R52, R184, R240, R52 ;
        /*5260*/                   IMAD.MOV.U32 R240, RZ, RZ, R229 ;
        /*5270*/                   HMMA.16816.F32.BF16 R68, R184, R204, R68 ;
        /*5280*/                   IMAD.MOV.U32 R205, RZ, RZ, R231 ;
        /*5290*/                   IMAD.MOV.U32 R204, RZ, RZ, R228 ;
        /*52a0*/                   HMMA.16816.F32.BF16 R144, R184, R44, R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*52b0*/                   IMAD.HI.U32 R45, R188, -0xf0f0f0f, RZ ;
        /*52c0*/                   ISETP.LT.U32.AND P1, PT, R10, 0x100100, P1 ;
        /*52d0*/                   SHF.R.U32.HI R45, RZ, 0xa, R45 ;
        /*52e0*/                   ISETP.LT.AND P2, PT, R9, UR57, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*52f0*/                   IMNMX.U32 R10, R45, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*5300*/                   LEA R8, P3, R10.reuse, UR12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*5310*/                   MOV R44, 0xffffffff ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*5320*/                   LEA.HI.X R9, R10, UR13, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5330*/                   HMMA.16816.F32.BF16 R24, R184, R196, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5340*/                   LDSM.16.MT88.4 R196, [R76+0x4100] ;
        /*5350*/                   LDSM.16.MT88.4 R76, [R104+0x4000] ;
        /*5360*/                   IMAD.MOV.U32 R241, RZ, RZ, R183 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5370*/                   HMMA.16816.F32.BF16 R28, R184.reuse, R84, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5380*/                   LDSM.16.MT88.4 R84, [R104+0x4080] ;
        /*5390*/                   MOV R189, R180 ;
        /*53a0*/                   IMAD.MOV.U32 R224, RZ, RZ, R130 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*53b0*/               @P2 LDG.E R44, desc[UR28][R8.64] ;
        /*53c0*/                   IMAD.MOV.U32 R217, RZ, RZ, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*53d0*/                   HMMA.16816.F32.BF16 R64, R184, R200, R64 ;
        /*53e0*/                   MOV R201, R221 ;
        /*53f0*/                   IMAD.MOV.U32 R200, RZ, RZ, R131 ;
        /*5400*/                   IMAD.MOV.U32 R221, RZ, RZ, R129 ;
        /*5410*/                   HMMA.16816.F32.BF16 R48, R184.reuse, R208, R48 ;
        /*5420*/                   IMAD.MOV.U32 R208, RZ, RZ, R182 ;
        /*5430*/                   IMAD.MOV.U32 R209, RZ, RZ, R181 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5440*/                   FMUL R164, R5.reuse, R164 ;
        /*5450*/                   FMUL R165, R5.reuse, R165 ;
        /*5460*/                   FMUL R166, R5.reuse, R166 ;
        /*5470*/                   FMUL R167, R5.reuse, R167 ;
        /*5480*/                   FMUL R72, R5.reuse, R72 ;
        /*5490*/                   FMUL R73, R5.reuse, R73 ;
        /*54a0*/                   FMUL R74, R5.reuse, R74 ;
        /*54b0*/                   FMUL R75, R5.reuse, R75 ;
        /*54c0*/                   FMUL R80, R5.reuse, R80 ;
        /*54d0*/                   FMUL R81, R5.reuse, R81 ;
        /*54e0*/                   FMUL R82, R5.reuse, R82 ;
        /*54f0*/                   FMUL R83, R5.reuse, R83 ;
        /*5500*/                   FMUL R88, R5.reuse, R88 ;
        /*5510*/                   FMUL R89, R5.reuse, R89 ;
        /*5520*/                   FMUL R90, R5.reuse, R90 ;
        /*5530*/                   FMUL R91, R5.reuse, R91 ;
        /*5540*/                   FMUL R96, R5.reuse, R96 ;
        /*5550*/                   FMUL R97, R5.reuse, R97 ;
        /*5560*/                   FMUL R98, R5.reuse, R98 ;
        /*5570*/                   FMUL R99, R5.reuse, R99 ;
        /*5580*/                   FMUL R136, R5.reuse, R136 ;
        /*5590*/                   FMUL R137, R5.reuse, R137 ;
        /*55a0*/                   FMUL R138, R5.reuse, R138 ;
        /*55b0*/                   FMUL R139, R5.reuse, R139 ;
        /*55c0*/                   FMUL R100, R5.reuse, R100 ;
        /*55d0*/                   FMUL R101, R5.reuse, R101 ;
        /*55e0*/                   FMUL R102, R5.reuse, R102 ;
        /*55f0*/                   FMUL R103, R5.reuse, R103 ;
        /*5600*/                   FMUL R108, R5.reuse, R108 ;
        /*5610*/                   FMUL R109, R5.reuse, R109 ;
        /*5620*/                   FMUL R110, R5.reuse, R110 ;
        /*5630*/                   FMUL R111, R5.reuse, R111 ;
        /*5640*/                   FMUL R116, R5.reuse, R116 ;
        /*5650*/                   FMUL R117, R5.reuse, R117 ;
        /*5660*/                   FMUL R118, R5.reuse, R118 ;
        /*5670*/                   FMUL R119, R5.reuse, R119 ;
        /*5680*/                   FMUL R132, R5.reuse, R132 ;
        /*5690*/                   FMUL R133, R5.reuse, R133 ;
        /*56a0*/                   FMUL R134, R5.reuse, R134 ;
        /*56b0*/                   FMUL R135, R5.reuse, R135 ;
        /*56c0*/                   FMUL R172, R5.reuse, R172 ;
        /*56d0*/                   FMUL R173, R5.reuse, R173 ;
        /*56e0*/                   FMUL R174, R5.reuse, R174 ;
        /*56f0*/                   FMUL R175, R5.reuse, R175 ;
        /*5700*/                   FMUL R176, R5.reuse, R176 ;
        /*5710*/                   FMUL R177, R5.reuse, R177 ;
        /*5720*/                   FMUL R178, R5.reuse, R178 ;
        /*5730*/                   FMUL R179, R5.reuse, R179 ;
        /*5740*/                   FMUL R124, R5.reuse, R124 ;
        /*5750*/                   FMUL R125, R5.reuse, R125 ;
        /*5760*/                   FMUL R126, R5.reuse, R126 ;
        /*5770*/                   FMUL R127, R5.reuse, R127 ;
        /*5780*/                   FMUL R12, R5.reuse, R12 ;
        /*5790*/                   FMUL R13, R5.reuse, R13 ;
        /*57a0*/                   FMUL R14, R5.reuse, R14 ;
        /*57b0*/                   FMUL R15, R5.reuse, R15 ;
        /*57c0*/                   FMUL R156, R5.reuse, R156 ;
        /*57d0*/                   FMUL R157, R5.reuse, R157 ;
        /*57e0*/                   FMUL R158, R5.reuse, R158 ;
        /*57f0*/                   FMUL R159, R5.reuse, R159 ;
        /*5800*/                   FMUL R160, R5.reuse, R160 ;
        /*5810*/                   FMUL R161, R5.reuse, R161 ;
        /*5820*/                   FMUL R162, R5.reuse, R162 ;
        /*5830*/                   FMUL R163, R5, R163 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5840*/                   HMMA.16816.F32.BF16 R72, R184.reuse, R248, R72 ;
        /*5850*/                   HMMA.16816.F32.BF16 R80, R184.reuse, R192, R80 ;
        /*5860*/                   HMMA.16816.F32.BF16 R88, R184.reuse, R196, R88 ;
        /*5870*/                   HMMA.16816.F32.BF16 R96, R184.reuse, R244, R96 ;
        /*5880*/                   HMMA.16816.F32.BF16 R136, R184.reuse, R76, R136 ;
        /*5890*/                   HMMA.16816.F32.BF16 R100, R184.reuse, R84, R100 ;
        /*58a0*/                   HMMA.16816.F32.BF16 R108, R184.reuse, R92, R108 ;
        /*58b0*/                   HMMA.16816.F32.BF16 R116, R184.reuse, R236, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*58c0*/                   LDSM.16.MT88.4 R104, [R11+0x4000] ;
        /*58d0*/                   LDSM.16.MT88.4 R112, [R11+0x4080] ;
        /*58e0*/                   LDSM.16.MT88.4 R120, [R11+0x4100] ;
        /*58f0*/                   LDSM.16.MT88.4 R232, [R11+0x4180] ;
        /*5900*/                   LDSM.16.MT88.4 R228, [R61+0x4180] ;
        /*5910*/                   LDSM.16.MT88.4 R180, [R61+0x4000] ;
        /*5920*/                   LDSM.16.MT88.4 R128, [R61+0x4080] ;
        /*5930*/                   LDSM.16.MT88.4 R8, [R61+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5940*/                   HMMA.16816.F32.BF16 R132, R184.reuse, R104, R132 ;
        /*5950*/                   HMMA.16816.F32.BF16 R164, R184.reuse, R228, R164 ;
        /*5960*/                   LDL R228, [R1+0x50] ;
        /*5970*/                   HMMA.16816.F32.BF16 R172, R184.reuse, R112, R172 ;
        /*5980*/                   HMMA.16816.F32.BF16 R176, R184.reuse, R120, R176 ;
        /*5990*/                   HMMA.16816.F32.BF16 R124, R184.reuse, R232, R124 ;
        /*59a0*/                   HMMA.16816.F32.BF16 R12, R184.reuse, R180, R12 ;
        /*59b0*/                   HMMA.16816.F32.BF16 R156, R184.reuse, R128, R156 ;
        /*59c0*/                   HMMA.16816.F32.BF16 R160, R184, R8, R160 ;
        /*59d0*/                   MOV R187, R201 ;
        /*59e0*/                   IMAD.MOV.U32 R201, RZ, RZ, R216 ;
        /*59f0*/                   LDL R216, [R1+0x4c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*5a00*/                   FMUL R6, R6, UR61 ;
        /*5a10*/                   FMUL R18, R18, UR61 ;
        /*5a20*/                   FMUL R7, R7, UR61 ;
        /*5a30*/                   FMUL R19, R19, UR61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*5a40*/                   FSEL R9, R6, -1.00000002004087734272e+20, P4 ;
        /*5a50*/                   FSEL R61, R18, -1.00000002004087734272e+20, P5 ;
        /*5a60*/                   FSEL R7, R7, -1.00000002004087734272e+20, P6 ;
        /*5a70*/                   FSEL R19, R19, -1.00000002004087734272e+20, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*5a80*/                   FADD R9, R9, -R4.reuse ;
        /*5a90*/                   FADD R61, R61, -R4.reuse ;
        /*5aa0*/                   FADD R7, R7, -R4.reuse ;
        /*5ab0*/                   FADD R19, R19, -R4.reuse ;
        /*5ac0*/                   FADD R6, R205, -R4.reuse ;
        /*5ad0*/                   MUFU.EX2 R9, R9 ;
        /*5ae0*/                   FADD R85, R204, -R4.reuse ;
        /*5af0*/                   FADD R16, R16, -R4.reuse ;
        /*5b00*/                   MUFU.EX2 R8, R7 ;
        /*5b10*/                   FADD R17, R17, -R4 ;
        /*5b20*/                   MUFU.EX2 R61, R61 ;
        /*5b30*/                   MUFU.EX2 R18, R19 ;
        /*5b40*/                   MUFU.EX2 R6, R6 ;
        /*5b50*/                   MUFU.EX2 R85, R85 ;
        /*5b60*/                   MUFU.EX2 R16, R16 ;
        /*5b70*/                   MUFU.EX2 R17, R17 ;
        /*5b80*/                   F2FP.BF16.F32.PACK_AB R8, R8, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*5b90*/                   F2FP.BF16.F32.PACK_AB R60, R18, R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*5ba0*/                   PRMT R7, R8.reuse, 0x7610, R7 ;
        /*5bb0*/                   PRMT R18, R8, 0x7632, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*5bc0*/                   PRMT R61, R60, 0x7632, R61 ;
        /*5bd0*/                   FSEL R84, R6, RZ, P6 ;
        /*5be0*/                   SEL R19, R60, RZ, P5 ;
        /*5bf0*/                   FSEL R85, R85, RZ, P4 ;
        /*5c00*/                   FSEL R9, R16, RZ, P0 ;
        /*5c10*/                   FSEL R8, R17, RZ, P5 ;
        /*5c20*/                   SEL R7, R7, RZ, P4 ;
        /*5c30*/                   SEL R6, R18, RZ, P6 ;
        /*5c40*/                   SEL R60, R61, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*5c50*/                   F2FP.BF16.F32.PACK_AB R18, R9, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5c60*/                   F2FP.BF16.F32.PACK_AB R16, R84, R85 ;
        /*5c70*/                   PRMT R17, R7, 0x5410, R6 ;
        /*5c80*/                   PRMT R19, R19, 0x5410, R60 ;
        /*5c90*/                   HMMA.16816.F32.BF16 R32, R16.reuse, R214, R32 ;
        /*5ca0*/                   LDL R215, [R1+0x18] ;
        /*5cb0*/                   LDL R214, [R1+0x14] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5cc0*/                   S2UR UR19, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5cd0*/                   HMMA.16816.F32.BF16 R68, R16, R206, R68 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5ce0*/                   FADD R207, R208, R241 ;
        /*5cf0*/                   MOV R241, R213 ;
        /*5d00*/                   LDL R213, [R1+0x10] ;
        /*5d10*/                   IMNMX R6, RZ, R44, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*5d20*/                   IMAD R7, R45, -0x440, R188 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*5d30*/                   ISETP.GE.AND P0, PT, R44.reuse, UR58, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5d40*/                   HMMA.16816.F32.BF16 R12, R16.reuse, R182, R12 ;
        /*5d50*/                   IMAD.MOV.U32 R183, RZ, RZ, R240 ;
        /*5d60*/                   ISETP.GT.AND P0, PT, R44, -0x1, !P0 ;
        /*5d70*/                   IMAD.MOV.U32 R240, RZ, RZ, R212 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*5d80*/                   IMAD R44, R7, UR35, RZ ;
        /*5d90*/                   LDL R212, [R1+0xc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5da0*/                   HMMA.16816.F32.BF16 R144, R16, R46, R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5db0*/                   IMAD.WIDE.U32 R46, R6, UR34, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*5dc0*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5dd0*/                   UMOV UR14, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5de0*/                   IMAD R61, R6, UR49, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5df0*/                   LEA R77, P1, R46, UR30, 0x1 ;
        /*5e00*/                   IMAD.SHL.U32 R76, R44.reuse, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5e10*/                   ULEA UR14, UR19, UR14, 0x18 ;
        /*5e20*/                   SEL R204, RZ, 0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5e30*/                   IMAD.HI R60, R44, 0x2, RZ ;
        /*5e40*/                   LEA.HI.X R61, R46, UR31, R61, 0x1, P1 ;
        /*5e50*/                   IADD3 R76, P1, P2, R76, UR50, R77 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5e60*/                   HMMA.16816.F32.BF16 R140, R16, R62, R140 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5e70*/                   IADD3.X R77, PT, PT, R60, UR16, R61, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5e80*/                   HMMA.16816.F32.BF16 R48, R16.reuse, R210, R48 ;
        /*5e90*/                   LDL R211, [R1+0x8] ;
        /*5ea0*/                   LDL R210, [R1+0x4] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5eb0*/                   FADD R208, R189, R209 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5ec0*/                   HMMA.16816.F32.BF16 R136, R16.reuse, R78, R136 ;
        /*5ed0*/                   LDL R209, [R1] ;
        /*5ee0*/                   HMMA.16816.F32.BF16 R132, R16, R106, R132 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5ef0*/                   FADD R206, R85, R8 ;
        /*5f00*/                   FADD R205, R84, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5f10*/                   HMMA.16816.F32.BF16 R160, R16, R10, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*5f20*/                   UISETP.GE.AND UP1, UPT, UR18, UR57, UPT ;
        /*5f30*/                   IMAD.MOV.U32 R186, RZ, RZ, R200 ;
        /*5f40*/                   IMAD.MOV.U32 R182, RZ, RZ, R201 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5f50*/                   STS.U8 [R228+0x9000], R204 ;
        /*5f60*/                   NOP ;
        /*5f70*/                   LDS.128 R44, [UR14+0x9000] ;
        /*5f80*/                   LDS.128 R60, [UR14+0x9010] ;
        /*5f90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*5fa0*/                   STS.64 [R216+0x9000], R76 ;
        /*5fb0*/                   NOP ;
        /*5fc0*/                   LDS.128 R76, [UR14+0x9000] ;
        /*5fd0*/                   LDS.128 R104, [UR14+0x9040] ;
        /*5fe0*/                   R2UR UR26, R44 ;
        /*5ff0*/                   R2UR UR24, R46 ;
        /*6000*/                   LDS.128 R8, [UR14+0x9080] ;
        /*6010*/                   R2UR UR27, R45 ;
        /*6020*/                   R2UR UR25, R47 ;
        /*6030*/                   R2UR UR22, R60 ;
        /*6040*/                   LDS.128 R44, [UR14+0x90c0] ;
        /*6050*/                   ULOP3.LUT UP2, URZ, UR26, 0x1, URZ, 0xc0, !UPT ;
        /*6060*/                   R2UR UR20, R62 ;
        /*6070*/                   ULOP3.LUT UP3, URZ, UR24, 0x1, URZ, 0xc0, !UPT ;
        /*6080*/                   USEL UR19, URZ, 0x10, !UP2 ;
        /*6090*/                   USEL UR36, URZ, 0x10, !UP3 ;
        /*60a0*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*60b0*/                   USEL UR36, UR36, URZ, !UP1 ;
        /*60c0*/                   ULOP3.LUT UP2, URZ, UR22, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*60d0*/                   IADD3 R76, P1, PT, R76, R0.reuse, RZ ;
        /*60e0*/                   IADD3 R104, P2, PT, R104, R0, RZ ;
        /*60f0*/                   IMAD.X R77, RZ, RZ, R77, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6100*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*6110*/                   USEL UR19, URZ, 0x10, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6120*/                   IMAD.X R105, RZ, RZ, R105, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6130*/                   ISETP.NE.U32.AND P2, PT, RZ, UR36, PT ;
        /*6140*/                   ULOP3.LUT UP3, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
        /*6150*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*6160*/                   USEL UR36, URZ, 0x10, !UP3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6170*/                   HMMA.16816.F32.BF16 R148, R16, R190, R148 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6180*/                   R2UR UR21, R63 ;
        /*6190*/                   LDS.128 R188, [UR14+0x90b0] ;
        /*61a0*/                   R2UR UR23, R61 ;
        /*61b0*/                   USEL UR36, UR36, URZ, !UP1 ;
        /*61c0*/                   LDS.128 R60, [UR14+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*61d0*/                   HMMA.16816.F32.BF16 R64, R16.reuse, R202, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*61e0*/                   LDS.128 R200, [UR14+0x90f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*61f0*/                   HMMA.16816.F32.BF16 R80, R16.reuse, R194, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6200*/                   LDS.128 R192, [UR14+0x90d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6210*/                   HMMA.16816.F32.BF16 R100, R16.reuse, R86, R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6220*/                   LDS.128 R84, [UR14+0x9020] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6230*/                   HMMA.16816.F32.BF16 R172, R16.reuse, R114, R172 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6240*/                   LDS.128 R112, [UR14+0x9050] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6250*/                   HMMA.16816.F32.BF16 R156, R16.reuse, R130, R156 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6260*/                   LDS.128 R128, [UR14+0x9070] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6270*/                   HMMA.16816.F32.BF16 R24, R16.reuse, R182, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6280*/                   LDS.128 R180, [UR14+0x9090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6290*/                   HMMA.16816.F32.BF16 R36, R16.reuse, R186, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*62a0*/                   LDS.128 R184, [UR14+0x90a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*62b0*/                   HMMA.16816.F32.BF16 R88, R16.reuse, R198, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*62c0*/                   LDS.128 R196, [UR14+0x90e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*62d0*/                   HMMA.16816.F32.BF16 R108, R16.reuse, R94, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*62e0*/                   LDS.128 R92, [UR14+0x9030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*62f0*/                   HMMA.16816.F32.BF16 R176, R16, R122, R176 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6300*/                   LDS.128 R120, [UR14+0x9060] ;
        /*6310*/              @!PT LDS RZ, [RZ] ;
        /*6320*/              @!PT LDS RZ, [RZ] ;
        /*6330*/              @!PT LDS RZ, [RZ] ;
        /*6340*/                   LDGSTS.E.BYPASS.128 [R215], desc[UR28][R76.64], P1 ;
        /*6350*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*6360*/                   USHF.R.U32.HI UR19, URZ, 0x8, UR26 ;
        /*6370*/                   LDGSTS.E.BYPASS.128 [R215+0x1000], desc[UR28][R104.64], P2 ;
        /*6380*/                   ISETP.NE.U32.AND P2, PT, RZ, UR36, PT ;
        /*6390*/                   ULOP3.LUT UP2, URZ, UR19, 0x1, URZ, 0xc0, !UPT ;
        /*63a0*/                   USHF.R.U32.HI UR36, URZ, 0x8, UR24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*63b0*/                   IADD3 R8, P3, PT, R8, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*63c0*/                   USEL UR19, URZ, 0x10, !UP2 ;
        /*63d0*/                   ULOP3.LUT UP3, URZ, UR36, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*63e0*/                   IMAD.X R9, RZ, RZ, R9, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*63f0*/                   USEL UR19, UR19, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6400*/                   IADD3 R44, P3, PT, R44, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6410*/                   USEL UR36, URZ, 0x10, !UP3 ;
        /*6420*/                   LDGSTS.E.BYPASS.128 [R215+0x2000], desc[UR28][R8.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6430*/                   IADD3.X R45, PT, PT, RZ, R45, RZ, P3, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6440*/                   USEL UR36, UR36, URZ, !UP1 ;
        /*6450*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*6460*/                   USHF.R.U32.HI UR19, URZ, 0x8, UR22 ;
        /*6470*/                   LDGSTS.E.BYPASS.128 [R215+0x3000], desc[UR28][R44.64], P2 ;
        /*6480*/                   ISETP.NE.U32.AND P2, PT, RZ, UR36, PT ;
        /*6490*/                   ULOP3.LUT UP2, URZ, UR19, 0x1, URZ, 0xc0, !UPT ;
        /*64a0*/                   USHF.R.U32.HI UR36, URZ, 0x8, UR20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*64b0*/                   IADD3 R8, P3, PT, R78, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*64c0*/                   USEL UR19, URZ, 0x10, !UP2 ;
        /*64d0*/                   ULOP3.LUT UP3, URZ, UR36, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*64e0*/                   IMAD.X R9, RZ, RZ, R79, P3 ;
        /*64f0*/                   IADD3 R44, P3, PT, R106, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6500*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*6510*/                   USEL UR36, URZ, 0x10, !UP3 ;
        /*6520*/                   LDGSTS.E.BYPASS.128 [R214], desc[UR28][R8.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6530*/                   IMAD.X R45, RZ, RZ, R107, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6540*/                   USEL UR36, UR36, URZ, !UP1 ;
        /*6550*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*6560*/                   LDGSTS.E.BYPASS.128 [R214+0x1000], desc[UR28][R44.64], P2 ;
        /*6570*/                   ISETP.NE.U32.AND P2, PT, RZ, UR36, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6580*/                   IADD3 R8, P3, PT, R10, R0, RZ ;
        /*6590*/                   IMAD.X R9, RZ, RZ, R11, P3 ;
        /*65a0*/                   IADD3 R10, P3, PT, R46, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*65b0*/                   LDGSTS.E.BYPASS.128 [R214+0x2000], desc[UR28][R8.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*65c0*/                   IMAD.X R11, RZ, RZ, R47, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*65d0*/                   LDGSTS.E.BYPASS.128 [R214+0x3000], desc[UR28][R10.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*65e0*/                   IADD3 R8, P1, PT, R60, R0, RZ ;
        /*65f0*/                   IADD3.X R9, PT, PT, RZ, R61, RZ, P1, !PT ;
        /*6600*/                   IADD3 R10, P1, PT, R62, R0, RZ ;
        /*6610*/                   IMAD.X R11, RZ, RZ, R63, P1 ;
        /*6620*/                   IADD3 R44, P1, PT, R84, R0, RZ ;
        /*6630*/                   IMAD.X R45, RZ, RZ, R85, P1 ;
        /*6640*/                   IADD3 R46, P1, PT, R86, R0, RZ ;
        /*6650*/                   IMAD.X R47, RZ, RZ, R87, P1 ;
        /*6660*/                   IADD3 R60, P1, PT, R92, R0, RZ ;
        /*6670*/                   IMAD.X R61, RZ, RZ, R93, P1 ;
        /*6680*/                   IADD3 R62, P1, PT, R94, R0, RZ ;
        /*6690*/                   IADD3.X R63, PT, PT, RZ, R95, RZ, P1, !PT ;
        /*66a0*/                   IADD3 R76, P1, PT, R112, R0, RZ ;
        /*66b0*/                   IMAD.X R77, RZ, RZ, R113, P1 ;
        /*66c0*/                   IADD3 R78, P1, PT, R114, R0, RZ ;
        /*66d0*/                   IMAD.X R79, RZ, RZ, R115, P1 ;
        /*66e0*/                   IADD3 R84, P1, PT, R120, R0, RZ ;
        /*66f0*/                   IMAD.X R85, RZ, RZ, R121, P1 ;
        /*6700*/                   IADD3 R86, P1, PT, R122, R0, RZ ;
        /*6710*/                   IMAD.X R87, RZ, RZ, R123, P1 ;
        /*6720*/                   IADD3 R92, P1, PT, R128, R0, RZ ;
        /*6730*/                   IADD3.X R93, PT, PT, RZ, R129, RZ, P1, !PT ;
        /*6740*/                   IADD3 R94, P1, PT, R130, R0, RZ ;
        /*6750*/                   IMAD.X R95, RZ, RZ, R131, P1 ;
        /*6760*/                   IADD3 R104, P1, PT, R180, R0, RZ ;
        /*6770*/                   IMAD.X R105, RZ, RZ, R181, P1 ;
        /*6780*/                   IADD3 R106, P1, PT, R182, R0, RZ ;
        /*6790*/                   IMAD.X R107, RZ, RZ, R183, P1 ;
        /*67a0*/                   IADD3 R112, P1, PT, R184, R0, RZ ;
        /*67b0*/                   IMAD.X R113, RZ, RZ, R185, P1 ;
        /*67c0*/                   IADD3 R114, P1, PT, R186, R0, RZ ;
        /*67d0*/                   IADD3.X R115, PT, PT, RZ, R187, RZ, P1, !PT ;
        /*67e0*/                   IADD3 R120, P1, PT, R188, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*67f0*/                   USHF.R.U32.HI UR37, URZ, 0x10, UR26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6800*/                   IMAD.X R121, RZ, RZ, R189, P1 ;
        /*6810*/                   IADD3 R122, P1, PT, R190, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6820*/                   USHF.R.U32.HI UR40, URZ, 0x10, UR24 ;
        /*6830*/                   USHF.R.U32.HI UR36, URZ, 0x18, UR26 ;
        /*6840*/                   USHF.R.U32.HI UR19, URZ, 0x18, UR24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6850*/                   IMAD.X R123, RZ, RZ, R191, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6860*/                   ULOP3.LUT UP2, URZ, UR37, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6870*/                   IADD3 R128, P1, PT, R192, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6880*/                   ULOP3.LUT UP6, URZ, UR27, 0x1, URZ, 0xc0, !UPT ;
        /*6890*/                   ULOP3.LUT UP3, URZ, UR25, 0x1, URZ, 0xc0, !UPT ;
        /*68a0*/                   USHF.R.U32.HI UR39, URZ, 0x8, UR27 ;
        /*68b0*/                   USHF.R.U32.HI UR42, URZ, 0x8, UR25 ;
        /*68c0*/                   USHF.R.U32.HI UR48, URZ, 0x18, UR27 ;
        /*68d0*/                   USHF.R.U32.HI UR26, URZ, 0x10, UR27 ;
        /*68e0*/                   USHF.R.U32.HI UR51, URZ, 0x18, UR25 ;
        /*68f0*/                   USHF.R.U32.HI UR24, URZ, 0x10, UR25 ;
        /*6900*/                   USHF.R.U32.HI UR25, URZ, 0x10, UR22 ;
        /*6910*/                   USHF.R.U32.HI UR27, URZ, 0x18, UR22 ;
        /*6920*/                   ULOP3.LUT UP4, URZ, UR23, 0x1, URZ, 0xc0, !UPT ;
        /*6930*/                   USHF.R.U32.HI UR44, URZ, 0x8, UR23 ;
        /*6940*/                   USHF.R.U32.HI UR46, URZ, 0x18, UR23 ;
        /*6950*/                   USHF.R.U32.HI UR22, URZ, 0x10, UR23 ;
        /*6960*/                   USEL UR23, URZ, 0x10, !UP2 ;
        /*6970*/                   ULOP3.LUT UP2, URZ, UR40, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6980*/                   IMAD.X R129, RZ, RZ, R193, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6990*/                   USHF.R.U32.HI UR43, URZ, 0x10, UR20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*69a0*/                   IADD3 R130, P1, PT, R194, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*69b0*/                   USHF.R.U32.HI UR38, URZ, 0x18, UR20 ;
        /*69c0*/                   ULOP3.LUT UP5, URZ, UR21, 0x1, URZ, 0xc0, !UPT ;
        /*69d0*/                   USHF.R.U32.HI UR45, URZ, 0x8, UR21 ;
        /*69e0*/                   USHF.R.U32.HI UR47, URZ, 0x18, UR21 ;
        /*69f0*/                   USHF.R.U32.HI UR20, URZ, 0x10, UR21 ;
        /*6a00*/                   USEL UR21, URZ, 0x10, !UP2 ;
        /*6a10*/                   ULOP3.LUT UP2, URZ, UR36, 0x1, URZ, 0xc0, !UPT ;
        /*6a20*/                   USEL UR40, URZ, 0x10, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a30*/                   IMAD.X R131, RZ, RZ, R195, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a40*/                   ULOP3.LUT UP6, URZ, UR19, 0x1, URZ, 0xc0, !UPT ;
        /*6a50*/                   USEL UR23, UR23, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a60*/                   IADD3 R180, P1, PT, R196, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a70*/                   USEL UR21, UR21, URZ, !UP1 ;
        /*6a80*/                   USEL UR36, URZ, 0x10, !UP2 ;
        /*6a90*/                   ULOP3.LUT UP2, URZ, UR25, 0x1, URZ, 0xc0, !UPT ;
        /*6aa0*/                   USEL UR37, URZ, 0x10, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ab0*/                   IADD3.X R181, PT, PT, RZ, R197, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ac0*/                   ULOP3.LUT UP6, URZ, UR43, 0x1, URZ, 0xc0, !UPT ;
        /*6ad0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR23, PT ;
        /*6ae0*/                   USEL UR41, URZ, 0x10, !UP3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6af0*/                   IADD3 R182, P1, PT, R198, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b00*/                   USEL UR25, URZ, 0x10, !UP2 ;
        /*6b10*/                   ISETP.NE.U32.AND P4, PT, RZ, UR21, PT ;
        /*6b20*/                   ULOP3.LUT UP3, URZ, UR27, 0x1, URZ, 0xc0, !UPT ;
        /*6b30*/                   USEL UR27, URZ, 0x10, !UP6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b40*/                   IMAD.X R183, RZ, RZ, R199, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b50*/                   USEL UR25, UR25, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b60*/                   IADD3 R184, P1, PT, R200, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b70*/                   USEL UR27, UR27, URZ, !UP1 ;
        /*6b80*/                   USEL UR36, UR36, URZ, !UP1 ;
        /*6b90*/                   LDGSTS.E.BYPASS.128 [R213], desc[UR28][R8.64], P3 ;
        /*6ba0*/                   USEL UR37, UR37, URZ, !UP1 ;
        /*6bb0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR25, PT ;
        /*6bc0*/                   ULOP3.LUT UP2, URZ, UR38, 0x1, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6bd0*/                   IMAD.X R185, RZ, RZ, R201, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6be0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR27, PT ;
        /*6bf0*/                   LDGSTS.E.BYPASS.128 [R213+0x1000], desc[UR28][R76.64], P4 ;
        /*6c00*/                   ISETP.NE.U32.AND P5, PT, RZ, UR36, PT ;
        /*6c10*/                   USEL UR38, URZ, 0x10, !UP3 ;
        /*6c20*/                   ISETP.NE.U32.AND P4, PT, RZ, UR37, PT ;
        /*6c30*/                   ULOP3.LUT UP6, URZ, UR39, 0x1, URZ, 0xc0, !UPT ;
        /*6c40*/                   USEL UR39, URZ, 0x10, !UP2 ;
        /*6c50*/                   USEL UR38, UR38, URZ, !UP1 ;
        /*6c60*/                   LDGSTS.E.BYPASS.128 [R213+0x2000], desc[UR28][R104.64], P2 ;
        /*6c70*/                   USEL UR39, UR39, URZ, !UP1 ;
        /*6c80*/                   USEL UR40, UR40, URZ, !UP1 ;
        /*6c90*/                   LDGSTS.E.BYPASS.128 [R213+0x3000], desc[UR28][R128.64], P1 ;
        /*6ca0*/                   USEL UR41, UR41, URZ, !UP1 ;
        /*6cb0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR38, PT ;
        /*6cc0*/                   ULOP3.LUT UP2, URZ, UR42, 0x1, URZ, 0xc0, !UPT ;
        /*6cd0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR39, PT ;
        /*6ce0*/                   LDGSTS.E.BYPASS.128 [R212], desc[UR28][R10.64], P5 ;
        /*6cf0*/                   USEL UR42, URZ, 0x10, !UP4 ;
        /*6d00*/                   ISETP.NE.U32.AND P1, PT, RZ, UR40, PT ;
        /*6d10*/                   ULOP3.LUT UP4, URZ, UR26, 0x1, URZ, 0xc0, !UPT ;
        /*6d20*/                   LDGSTS.E.BYPASS.128 [R212+0x1000], desc[UR28][R78.64], P4 ;
        /*6d30*/                   ISETP.NE.U32.AND P4, PT, RZ, UR41, PT ;
        /*6d40*/                   USEL UR26, URZ, 0x10, !UP5 ;
        /*6d50*/                   USEL UR43, URZ, 0x10, !UP6 ;
        /*6d60*/                   ULOP3.LUT UP6, URZ, UR44, 0x1, URZ, 0xc0, !UPT ;
        /*6d70*/                   LDGSTS.E.BYPASS.128 [R212+0x2000], desc[UR28][R106.64], P2 ;
        /*6d80*/                   USEL UR44, URZ, 0x10, !UP2 ;
        /*6d90*/                   USEL UR42, UR42, URZ, !UP1 ;
        /*6da0*/                   LDGSTS.E.BYPASS.128 [R212+0x3000], desc[UR28][R130.64], P3 ;
        /*6db0*/                   USEL UR26, UR26, URZ, !UP1 ;
        /*6dc0*/                   USEL UR43, UR43, URZ, !UP1 ;
        /*6dd0*/                   LDGSTS.E.BYPASS.128 [R211], desc[UR28][R44.64], P1 ;
        /*6de0*/                   ULOP3.LUT UP2, URZ, UR45, 0x1, URZ, 0xc0, !UPT ;
        /*6df0*/                   USEL UR44, UR44, URZ, !UP1 ;
        /*6e00*/                   ISETP.NE.U32.AND P2, PT, RZ, UR42, PT ;
        /*6e10*/                   USEL UR45, URZ, 0x10, !UP6 ;
        /*6e20*/                   ISETP.NE.U32.AND P3, PT, RZ, UR26, PT ;
        /*6e30*/                   ULOP3.LUT UP6, URZ, UR24, 0x1, URZ, 0xc0, !UPT ;
        /*6e40*/                   ISETP.NE.U32.AND P1, PT, RZ, UR43, PT ;
        /*6e50*/                   USEL UR24, URZ, 0x10, !UP2 ;
        /*6e60*/                   LDGSTS.E.BYPASS.128 [R211+0x1000], desc[UR28][R84.64], P4 ;
        /*6e70*/                   ULOP3.LUT UP3, URZ, UR48, 0x1, URZ, 0xc0, !UPT ;
        /*6e80*/                   ISETP.NE.U32.AND P4, PT, RZ, UR44, PT ;
        /*6e90*/                   ULOP3.LUT UP2, URZ, UR46, 0x1, URZ, 0xc0, !UPT ;
        /*6ea0*/                   USEL UR46, URZ, 0x10, !UP4 ;
        /*6eb0*/                   ULOP3.LUT UP4, URZ, UR22, 0x1, URZ, 0xc0, !UPT ;
        /*6ec0*/                   LDGSTS.E.BYPASS.128 [R211+0x2000], desc[UR28][R112.64], P2 ;
        /*6ed0*/                   USEL UR19, URZ, 0x10, !UP3 ;
        /*6ee0*/                   USEL UR22, URZ, 0x10, !UP6 ;
        /*6ef0*/                   LDGSTS.E.BYPASS.128 [R211+0x3000], desc[UR28][R180.64], P3 ;
        /*6f00*/                   ULOP3.LUT UP3, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
        /*6f10*/                   USEL UR45, UR45, URZ, !UP1 ;
        /*6f20*/                   LDGSTS.E.BYPASS.128 [R210], desc[UR28][R46.64], P1 ;
        /*6f30*/                   USEL UR20, URZ, 0x10, !UP4 ;
        /*6f40*/                   USEL UR24, UR24, URZ, !UP1 ;
        /*6f50*/                   LDGSTS.E.BYPASS.128 [R210+0x1000], desc[UR28][R86.64], P4 ;
        /*6f60*/                   USEL UR46, UR46, URZ, !UP1 ;
        /*6f70*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*6f80*/                   ISETP.NE.U32.AND P2, PT, RZ, UR45, PT ;
        /*6f90*/                   USEL UR20, UR20, URZ, !UP1 ;
        /*6fa0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR24, PT ;
        /*6fb0*/                   ULOP3.LUT UP5, URZ, UR51, 0x1, URZ, 0xc0, !UPT ;
        /*6fc0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR46, PT ;
        /*6fd0*/                   ULOP3.LUT UP6, URZ, UR47, 0x1, URZ, 0xc0, !UPT ;
        /*6fe0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR22, PT ;
        /*6ff0*/                   USEL UR21, URZ, 0x10, !UP3 ;
        /*7000*/                   ISETP.NE.U32.AND P5, PT, RZ, UR20, PT ;
        /*7010*/                   USEL UR47, URZ, 0x10, !UP5 ;
        /*7020*/                   USEL UR23, URZ, 0x10, !UP2 ;
        /*7030*/                   USEL UR22, URZ, 0x10, !UP6 ;
        /*7040*/                   LDGSTS.E.BYPASS.128 [R210+0x2000], desc[UR28][R114.64], P2 ;
        /*7050*/                   USEL UR21, UR21, URZ, !UP1 ;
        /*7060*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*7070*/                   LDGSTS.E.BYPASS.128 [R210+0x3000], desc[UR28][R182.64], P3 ;
        /*7080*/                   USEL UR47, UR47, URZ, !UP1 ;
        /*7090*/                   USEL UR23, UR23, URZ, !UP1 ;
        /*70a0*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*70b0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR21, PT ;
        /*70c0*/                   LDGSTS.E.BYPASS.128 [R209], desc[UR28][R60.64], P1 ;
        /*70d0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR19, PT ;
        /*70e0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR47, PT ;
        /*70f0*/                   LDGSTS.E.BYPASS.128 [R209+0x1000], desc[UR28][R92.64], P4 ;
        /*7100*/                   ISETP.NE.U32.AND P4, PT, RZ, UR23, PT ;
        /*7110*/                   LDGSTS.E.BYPASS.128 [R209+0x2000], desc[UR28][R120.64], P5 ;
        /*7120*/                   ISETP.NE.U32.AND P5, PT, RZ, UR22, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7130*/                   IADD3 R76, P6, PT, R202, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7140*/                   LDGSTS.E.BYPASS.128 [R209+0x3000], desc[UR28][R184.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7150*/                   IMAD.X R77, RZ, RZ, R203, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7160*/                   LDGSTS.E.BYPASS.128 [R252], desc[UR28][R62.64], P2 ;
        /*7170*/                   LDGSTS.E.BYPASS.128 [R252+0x1000], desc[UR28][R94.64], P1 ;
        /*7180*/                   LDGSTS.E.BYPASS.128 [R252+0x2000], desc[UR28][R122.64], P4 ;
        /*7190*/                   LDGSTS.E.BYPASS.128 [R252+0x3000], desc[UR28][R76.64], P5 ;
        /*71a0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*71b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*71c0*/                   STS.U8 [R228+0x9000], R204 ;
        /*71d0*/                   NOP ;
        /*71e0*/                   LDS.128 R8, [UR14+0x9000] ;
        /*71f0*/                   LDS.128 R44, [UR14+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*7200*/                   IMAD R7, R7, UR60, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7210*/                   R2UR UR26, R8 ;
        /*7220*/                   R2UR UR27, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*7230*/                   IMAD.WIDE.U32 R8, R6, UR59, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7240*/                   R2UR UR25, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*7250*/                   IMAD R11, R6, UR54, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7260*/                   LEA R9, P1, R8.reuse, UR32, 0x1 ;
        /*7270*/                   SHF.L.U32 R6, R7.reuse, 0x1, RZ ;
        /*7280*/                   IMAD.HI R7, R7, 0x2, RZ ;
        /*7290*/                   LEA.HI.X R8, R8, UR33, R11, 0x1, P1 ;
        /*72a0*/                   IADD3 R6, P1, P2, R6, UR55, R9 ;
        /*72b0*/                   IADD3.X R7, PT, PT, R7, UR17, R8, P1, P2 ;
        /*72c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*72d0*/                   R2UR UR24, R10 ;
        /*72e0*/                   R2UR UR22, R44 ;
        /*72f0*/                   R2UR UR23, R45 ;
        /*7300*/                   R2UR UR20, R46 ;
        /*7310*/                   R2UR UR21, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7320*/                   STS.64 [R216+0x9000], R6 ;
        /*7330*/                   NOP ;
        /*7340*/                   LDS.128 R8, [UR14+0x9000] ;
        /*7350*/                   LDS.128 R44, [UR14+0x9040] ;
        /*7360*/                   LDS.128 R60, [UR14+0x9010] ;
        /*7370*/                   LDS.128 R76, [UR14+0x9020] ;
        /*7380*/                   LDS.128 R84, [UR14+0x9030] ;
        /*7390*/                   LDS.128 R92, [UR14+0x9050] ;
        /*73a0*/                   LDS.128 R104, [UR14+0x9060] ;
        /*73b0*/                   IADD3 R112, P1, PT, R8, R0, RZ ;
        /*73c0*/                   IADD3 R120, P2, PT, R44, R0, RZ ;
        /*73d0*/                   IMAD.X R113, RZ, RZ, R9, P1 ;
        /*73e0*/                   IADD3 R114, P1, PT, R10, R0.reuse, RZ ;
        /*73f0*/                   IMAD.X R121, RZ, RZ, R45, P2 ;
        /*7400*/                   IADD3 R122, P2, PT, R46, R0, RZ ;
        /*7410*/                   IMAD.X R115, RZ, RZ, R11, P1 ;
        /*7420*/                   LDS.128 R8, [UR14+0x9070] ;
        /*7430*/                   IADD3 R128, P1, PT, R60, R0.reuse, RZ ;
        /*7440*/                   IMAD.X R123, RZ, RZ, R47, P2 ;
        /*7450*/                   LDS.128 R44, [UR14+0x9080] ;
        /*7460*/                   IADD3.X R129, PT, PT, RZ, R61, RZ, P1, !PT ;
        /*7470*/                   IADD3 R130, P1, PT, R62, R0.reuse, RZ ;
        /*7480*/                   IADD3 R180, P2, PT, R76, R0, RZ ;
        /*7490*/                   IMAD.X R131, RZ, RZ, R63, P1 ;
        /*74a0*/                   IADD3 R182, P1, PT, R78, R0.reuse, RZ ;
        /*74b0*/                   LDS.128 R60, [UR14+0x9090] ;
        /*74c0*/                   IMAD.X R181, RZ, RZ, R77, P2 ;
        /*74d0*/                   IADD3 R186, P2, PT, R84, R0.reuse, RZ ;
        /*74e0*/                   IMAD.X R183, RZ, RZ, R79, P1 ;
        /*74f0*/                   IADD3 R184, P1, PT, R86, R0, RZ ;
        /*7500*/                   LDS.128 R76, [UR14+0x90a0] ;
        /*7510*/                   IMAD.X R187, RZ, RZ, R85, P2 ;
        /*7520*/                   IADD3.X R185, PT, PT, RZ, R87, RZ, P1, !PT ;
        /*7530*/                   IADD3 R190, P1, PT, R94, R0.reuse, RZ ;
        /*7540*/                   LDS.128 R84, [UR14+0x90b0] ;
        /*7550*/                   IADD3 R188, P2, PT, R92, R0, RZ ;
        /*7560*/                   IMAD.X R191, RZ, RZ, R95, P1 ;
        /*7570*/                   IADD3 R194, P1, PT, R106, R0.reuse, RZ ;
        /*7580*/                   IMAD.X R189, RZ, RZ, R93, P2 ;
        /*7590*/                   IADD3 R192, P2, PT, R104, R0.reuse, RZ ;
        /*75a0*/                   LDS.128 R92, [UR14+0x90c0] ;
        /*75b0*/                   IMAD.X R195, RZ, RZ, R107, P1 ;
        /*75c0*/                   IMAD.X R193, RZ, RZ, R105, P2 ;
        /*75d0*/                   IADD3 R196, P1, PT, R10, R0.reuse, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*75e0*/                   FADD R206, R207, R206 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*75f0*/                   IADD3 R198, P2, PT, R8, R0.reuse, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*7600*/                   FADD R205, R208, R205 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7610*/                   LDS.128 R104, [UR14+0x90d0] ;
        /*7620*/                   IMAD.X R197, RZ, RZ, R11, P1 ;
        /*7630*/                   IADD3.X R199, PT, PT, RZ, R9, RZ, P2, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*7640*/                   FADD R205, R206, R205 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7650*/                   IADD3 R200, P2, PT, R44, R0.reuse, RZ ;
        /*7660*/                   LDS.128 R8, [UR14+0x90e0] ;
        /*7670*/                   IADD3 R202, P1, PT, R46, R0, RZ ;
        /*7680*/                   IMAD.X R201, RZ, RZ, R45, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*7690*/                   SHFL.BFLY PT, R6, R205, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*76a0*/                   IMAD.X R203, RZ, RZ, R47, P1 ;
        /*76b0*/                   LDS.128 R44, [UR14+0x90f0] ;
        /*76c0*/                   IADD3 R60, P2, PT, R60, R0.reuse, RZ ;
        /*76d0*/                   IADD3 R62, P1, PT, R62, R0, RZ ;
        /*76e0*/                   IMAD.X R61, RZ, RZ, R61, P2 ;
        /*76f0*/                   IADD3 R76, P2, PT, R76, R0.reuse, RZ ;
        /*7700*/                   IADD3.X R63, PT, PT, RZ, R63, RZ, P1, !PT ;
        /*7710*/                   IADD3 R78, P1, PT, R78, R0.reuse, RZ ;
        /*7720*/                   IMAD.X R77, RZ, RZ, R77, P2 ;
        /*7730*/                   IADD3 R204, P2, PT, R84, R0, RZ ;
        /*7740*/                   IMAD.X R79, RZ, RZ, R79, P1 ;
        /*7750*/                   IADD3 R84, P1, PT, R86, R0.reuse, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*7760*/                   FADD R6, R205, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7770*/                   IMAD.X R205, RZ, RZ, R85, P2 ;
        /*7780*/                   IADD3 R86, P2, PT, R92, R0.reuse, RZ ;
        /*7790*/                   IMAD.X R85, RZ, RZ, R87, P1 ;
        /*77a0*/                   IADD3 R92, P1, PT, R94, R0.reuse, RZ ;
        /*77b0*/                   IADD3.X R87, PT, PT, RZ, R93, RZ, P2, !PT ;
        /*77c0*/                   IADD3 R94, P2, PT, R104, R0.reuse, RZ ;
        /*77d0*/                   IMAD.X R93, RZ, RZ, R95, P1 ;
        /*77e0*/                   IADD3 R104, P1, PT, R106, R0, RZ ;
        /*77f0*/                   IMAD.X R95, RZ, RZ, R105, P2 ;
        /*7800*/                   IMAD.X R105, RZ, RZ, R107, P1 ;
        /*7810*/                   IADD3 R106, P1, PT, R10, R0.reuse, RZ ;
        /*7820*/                   IADD3 R10, P4, PT, R44, R0, RZ ;
        /*7830*/                   LDL.LU R44, [R1+0x48] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7840*/                   ULOP3.LUT UP6, URZ, UR26, 0x1, URZ, 0xc0, !UPT ;
        /*7850*/                   USHF.R.U32.HI UR41, URZ, 0x8, UR26 ;
        /*7860*/                   USEL UR44, URZ, 0x10, !UP6 ;
        /*7870*/                   ULOP3.LUT UP6, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
        /*7880*/                   USHF.R.U32.HI UR51, URZ, 0x8, UR24 ;
        /*7890*/                   USEL UR48, URZ, 0x10, !UP6 ;
        /*78a0*/                   ULOP3.LUT UP6, URZ, UR41, 0x1, URZ, 0xc0, !UPT ;
        /*78b0*/                   USHF.R.U32.HI UR47, URZ, 0x10, UR26 ;
        /*78c0*/                   USEL UR46, URZ, 0x10, !UP6 ;
        /*78d0*/                   ULOP3.LUT UP6, URZ, UR51, 0x1, URZ, 0xc0, !UPT ;
        /*78e0*/                   USHF.R.U32.HI UR56, URZ, 0x10, UR24 ;
        /*78f0*/                   USEL UR51, URZ, 0x10, !UP6 ;
        /*7900*/                   ULOP3.LUT UP6, URZ, UR47, 0x1, URZ, 0xc0, !UPT ;
        /*7910*/                   ULOP3.LUT UP5, URZ, UR27, 0x1, URZ, 0xc0, !UPT ;
        /*7920*/                   USHF.R.U32.HI UR45, URZ, 0x18, UR24 ;
        /*7930*/                   USEL UR47, URZ, 0x10, !UP6 ;
        /*7940*/                   ULOP3.LUT UP6, URZ, UR56, 0x1, URZ, 0xc0, !UPT ;
        /*7950*/                   USHF.R.U32.HI UR52, URZ, 0x18, UR26 ;
        /*7960*/                   ULOP3.LUT UP2, URZ, UR25, 0x1, URZ, 0xc0, !UPT ;
        /*7970*/                   USHF.R.U32.HI UR19, URZ, 0x8, UR25 ;
        /*7980*/                   USHF.R.U32.HI UR37, URZ, 0x18, UR25 ;
        /*7990*/                   USHF.R.U32.HI UR39, URZ, 0x10, UR25 ;
        /*79a0*/                   USEL UR62, URZ, 0x10, !UP5 ;
        /*79b0*/                   ULOP3.LUT UP3, URZ, UR24, 0x1, URZ, 0xc0, !UPT ;
        /*79c0*/                   USHF.R.U32.HI UR25, URZ, 0x8, UR22 ;
        /*79d0*/                   ULOP3.LUT UP5, URZ, UR45, 0x1, URZ, 0xc0, !UPT ;
        /*79e0*/                   USHF.R.U32.HI UR67, URZ, 0x8, UR20 ;
        /*79f0*/                   USEL UR26, URZ, 0x10, !UP6 ;
        /*7a00*/                   ULOP3.LUT UP6, URZ, UR52, 0x1, URZ, 0xc0, !UPT ;
        /*7a10*/                   ULOP3.LUT UP4, URZ, UR22, 0x1, URZ, 0xc0, !UPT ;
        /*7a20*/                   USHF.R.U32.HI UR66, URZ, 0x10, UR22 ;
        /*7a30*/                   USHF.R.U32.HI UR68, URZ, 0x10, UR20 ;
        /*7a40*/                   USHF.R.U32.HI UR24, URZ, 0x18, UR22 ;
        /*7a50*/                   USEL UR45, URZ, 0x10, !UP2 ;
        /*7a60*/                   USEL UR43, URZ, 0x10, !UP3 ;
        /*7a70*/                   ULOP3.LUT UP2, URZ, UR25, 0x1, URZ, 0xc0, !UPT ;
        /*7a80*/                   USEL UR22, URZ, 0x10, !UP5 ;
        /*7a90*/                   ULOP3.LUT UP3, URZ, UR23, 0x1, URZ, 0xc0, !UPT ;
        /*7aa0*/                   USHF.R.U32.HI UR65, URZ, 0x8, UR23 ;
        /*7ab0*/                   USHF.R.U32.HI UR42, URZ, 0x18, UR23 ;
        /*7ac0*/                   USHF.R.U32.HI UR41, URZ, 0x10, UR23 ;
        /*7ad0*/                   ULOP3.LUT UP5, URZ, UR67, 0x1, URZ, 0xc0, !UPT ;
        /*7ae0*/                   USEL UR23, URZ, 0x10, !UP6 ;
        /*7af0*/                   ULOP3.LUT UP6, URZ, UR68, 0x1, URZ, 0xc0, !UPT ;
        /*7b00*/                   USHF.R.U32.HI UR38, URZ, 0x8, UR27 ;
        /*7b10*/                   USEL UR56, URZ, 0x10, !UP2 ;
        /*7b20*/                   USEL UR53, URZ, 0x10, !UP4 ;
        /*7b30*/                   ULOP3.LUT UP2, URZ, UR66, 0x1, URZ, 0xc0, !UPT ;
        /*7b40*/                   USEL UR52, URZ, 0x10, !UP5 ;
        /*7b50*/                   USHF.R.U32.HI UR20, URZ, 0x18, UR20 ;
        /*7b60*/                   ULOP3.LUT UP4, URZ, UR21, 0x1, URZ, 0xc0, !UPT ;
        /*7b70*/                   ULOP3.LUT UP5, URZ, UR24, 0x1, URZ, 0xc0, !UPT ;
        /*7b80*/                   USEL UR24, URZ, 0x10, !UP6 ;
        /*7b90*/                   ULOP3.LUT UP6, URZ, UR38, 0x1, URZ, 0xc0, !UPT ;
        /*7ba0*/                   USEL UR25, URZ, 0x10, !UP2 ;
        /*7bb0*/                   USHF.R.U32.HI UR36, URZ, 0x18, UR27 ;
        /*7bc0*/                   USHF.R.U32.HI UR40, URZ, 0x8, UR21 ;
        /*7bd0*/                   USHF.R.U32.HI UR64, URZ, 0x18, UR21 ;
        /*7be0*/                   USHF.R.U32.HI UR63, URZ, 0x10, UR21 ;
        /*7bf0*/                   ULOP3.LUT UP2, URZ, UR20, 0x1, URZ, 0xc0, !UPT ;
        /*7c00*/                   USEL UR38, URZ, 0x10, !UP4 ;
        /*7c10*/                   USHF.R.U32.HI UR27, URZ, 0x10, UR27 ;
        /*7c20*/                   USEL UR21, URZ, 0x10, !UP5 ;
        /*7c30*/                   ULOP3.LUT UP4, URZ, UR37, 0x1, URZ, 0xc0, !UPT ;
        /*7c40*/                   ULOP3.LUT UP5, URZ, UR19, 0x1, URZ, 0xc0, !UPT ;
        /*7c50*/                   USEL UR37, URZ, 0x10, !UP6 ;
        /*7c60*/                   ULOP3.LUT UP6, URZ, UR65, 0x1, URZ, 0xc0, !UPT ;
        /*7c70*/                   USEL UR20, URZ, 0x10, !UP2 ;
        /*7c80*/                   USEL UR19, URZ, 0x10, !UP3 ;
        /*7c90*/                   ULOP3.LUT UP2, URZ, UR36, 0x1, URZ, 0xc0, !UPT ;
        /*7ca0*/                   ULOP3.LUT UP3, URZ, UR27, 0x1, URZ, 0xc0, !UPT ;
        /*7cb0*/                   USEL UR36, URZ, 0x10, !UP5 ;
        /*7cc0*/                   ULOP3.LUT UP5, URZ, UR40, 0x1, URZ, 0xc0, !UPT ;
        /*7cd0*/                   USEL UR27, URZ, 0x10, !UP6 ;
        /*7ce0*/                   ULOP3.LUT UP6, URZ, UR39, 0x1, URZ, 0xc0, !UPT ;
        /*7cf0*/                   USEL UR39, URZ, 0x10, !UP3 ;
        /*7d00*/                   ULOP3.LUT UP3, URZ, UR41, 0x1, URZ, 0xc0, !UPT ;
        /*7d10*/                   USEL UR40, URZ, 0x10, !UP5 ;
        /*7d20*/                   USEL UR41, URZ, 0x10, !UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7d30*/                   IADD3 R8, P2, PT, R8, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7d40*/                   ULOP3.LUT UP5, URZ, UR42, 0x1, URZ, 0xc0, !UPT ;
        /*7d50*/                   ULOP3.LUT UP2, URZ, UR63, 0x1, URZ, 0xc0, !UPT ;
        /*7d60*/                   USEL UR42, URZ, 0x10, !UP6 ;
        /*7d70*/                   USEL UR63, UR44, URZ, !UP1 ;
        /*7d80*/                   ULOP3.LUT UP6, URZ, UR64, 0x1, URZ, 0xc0, !UPT ;
        /*7d90*/                   USEL UR64, UR43, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7da0*/                   IMAD.X R9, RZ, RZ, R9, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7db0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR63, PT ;
        /*7dc0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR64, PT ;
        /*7dd0*/                   USEL UR53, UR53, URZ, !UP1 ;
        /*7de0*/                   USEL UR48, UR48, URZ, !UP1 ;
        /*7df0*/                   USEL UR46, UR46, URZ, !UP1 ;
        /*7e00*/                   USEL UR51, UR51, URZ, !UP1 ;
        /*7e10*/                   USEL UR56, UR56, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7e20*/                   IADD3.X R107, PT, PT, RZ, R11, RZ, P1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e30*/              @!PT LDS RZ, [RZ] ;
        /*7e40*/              @!PT LDS RZ, [RZ] ;
        /*7e50*/              @!PT LDS RZ, [RZ] ;
        /*7e60*/                   LDGSTS.E.BYPASS.128 [R215+0x4000], desc[UR28][R112.64], P2 ;
        /*7e70*/                   ISETP.NE.U32.AND P5, PT, RZ, UR53, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7e80*/                   IMAD.X R11, RZ, RZ, R45, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e90*/                   ISETP.NE.U32.AND P1, PT, RZ, UR48, PT ;
        /*7ea0*/                   LDGSTS.E.BYPASS.128 [R215+0x5000], desc[UR28][R120.64], P3 ;
        /*7eb0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR46, PT ;
        /*7ec0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR51, PT ;
        /*7ed0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR56, PT ;
        /*7ee0*/                   USEL UR52, UR52, URZ, !UP1 ;
        /*7ef0*/                   USEL UR47, UR47, URZ, !UP1 ;
        /*7f00*/                   USEL UR26, UR26, URZ, !UP1 ;
        /*7f10*/                   LDGSTS.E.BYPASS.128 [R215+0x6000], desc[UR28][R200.64], P5 ;
        /*7f20*/                   USEL UR25, UR25, URZ, !UP1 ;
        /*7f30*/                   USEL UR24, UR24, URZ, !UP1 ;
        /*7f40*/                   LDGSTS.E.BYPASS.128 [R215+0x7000], desc[UR28][R86.64], P1 ;
        /*7f50*/                   ISETP.NE.U32.AND P1, PT, RZ, UR52, PT ;
        /*7f60*/                   ISETP.NE.U32.AND P5, PT, RZ, UR47, PT ;
        /*7f70*/                   LDGSTS.E.BYPASS.128 [R214+0x4000], desc[UR28][R114.64], P2 ;
        /*7f80*/                   ISETP.NE.U32.AND P2, PT, RZ, UR26, PT ;
        /*7f90*/                   LDGSTS.E.BYPASS.128 [R214+0x5000], desc[UR28][R122.64], P4 ;
        /*7fa0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR24, PT ;
        /*7fb0*/                   LDGSTS.E.BYPASS.128 [R214+0x6000], desc[UR28][R202.64], P3 ;
        /*7fc0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR25, PT ;
        /*7fd0*/                   USEL UR23, UR23, URZ, !UP1 ;
        /*7fe0*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*7ff0*/                   LDGSTS.E.BYPASS.128 [R214+0x7000], desc[UR28][R92.64], P1 ;
        /*8000*/                   USEL UR21, UR21, URZ, !UP1 ;
        /*8010*/                   USEL UR20, UR20, URZ, !UP1 ;
        /*8020*/                   LDGSTS.E.BYPASS.128 [R213+0x4000], desc[UR28][R128.64], P5 ;
        /*8030*/                   ISETP.NE.U32.AND P1, PT, RZ, UR23, PT ;
        /*8040*/                   LDGSTS.E.BYPASS.128 [R213+0x5000], desc[UR28][R188.64], P2 ;
        /*8050*/                   ISETP.NE.U32.AND P2, PT, RZ, UR22, PT ;
        /*8060*/                   LDGSTS.E.BYPASS.128 [R213+0x6000], desc[UR28][R60.64], P3 ;
        /*8070*/                   ISETP.NE.U32.AND P3, PT, RZ, UR21, PT ;
        /*8080*/                   LDGSTS.E.BYPASS.128 [R213+0x7000], desc[UR28][R94.64], P4 ;
        /*8090*/                   ISETP.NE.U32.AND P4, PT, RZ, UR20, PT ;
        /*80a0*/                   USEL UR43, UR62, URZ, !UP1 ;
        /*80b0*/                   USEL UR45, UR45, URZ, !UP1 ;
        /*80c0*/                   LDGSTS.E.BYPASS.128 [R212+0x4000], desc[UR28][R130.64], P1 ;
        /*80d0*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*80e0*/                   USEL UR38, UR38, URZ, !UP1 ;
        /*80f0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR43, PT ;
        /*8100*/                   LDGSTS.E.BYPASS.128 [R212+0x5000], desc[UR28][R190.64], P2 ;
        /*8110*/                   ISETP.NE.U32.AND P2, PT, RZ, UR45, PT ;
        /*8120*/                   LDGSTS.E.BYPASS.128 [R212+0x6000], desc[UR28][R62.64], P3 ;
        /*8130*/                   ISETP.NE.U32.AND P3, PT, RZ, UR19, PT ;
        /*8140*/                   LDGSTS.E.BYPASS.128 [R212+0x7000], desc[UR28][R104.64], P4 ;
        /*8150*/                   ISETP.NE.U32.AND P4, PT, RZ, UR38, PT ;
        /*8160*/                   USEL UR37, UR37, URZ, !UP1 ;
        /*8170*/                   USEL UR36, UR36, URZ, !UP1 ;
        /*8180*/                   LDGSTS.E.BYPASS.128 [R211+0x4000], desc[UR28][R180.64], P1 ;
        /*8190*/                   USEL UR27, UR27, URZ, !UP1 ;
        /*81a0*/                   USEL UR40, UR40, URZ, !UP1 ;
        /*81b0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR37, PT ;
        /*81c0*/                   LDGSTS.E.BYPASS.128 [R211+0x5000], desc[UR28][R192.64], P2 ;
        /*81d0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR36, PT ;
        /*81e0*/                   LDGSTS.E.BYPASS.128 [R211+0x6000], desc[UR28][R76.64], P3 ;
        /*81f0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR27, PT ;
        /*8200*/                   LDGSTS.E.BYPASS.128 [R211+0x7000], desc[UR28][R8.64], P4 ;
        /*8210*/                   ISETP.NE.U32.AND P4, PT, RZ, UR40, PT ;
        /*8220*/                   USEL UR20, URZ, 0x10, !UP3 ;
        /*8230*/                   USEL UR39, UR39, URZ, !UP1 ;
        /*8240*/                   LDGSTS.E.BYPASS.128 [R210+0x4000], desc[UR28][R182.64], P1 ;
        /*8250*/                   USEL UR42, UR42, URZ, !UP1 ;
        /*8260*/                   USEL UR20, UR20, URZ, !UP1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*8270*/                   SHFL.BFLY PT, R7, R6, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8280*/                   ISETP.NE.U32.AND P1, PT, RZ, UR39, PT ;
        /*8290*/                   LDGSTS.E.BYPASS.128 [R210+0x5000], desc[UR28][R194.64], P2 ;
        /*82a0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR42, PT ;
        /*82b0*/                   LDGSTS.E.BYPASS.128 [R210+0x6000], desc[UR28][R78.64], P3 ;
        /*82c0*/                   USEL UR21, URZ, 0x10, !UP2 ;
        /*82d0*/                   LDGSTS.E.BYPASS.128 [R210+0x7000], desc[UR28][R106.64], P4 ;
        /*82e0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR20, PT ;
        /*82f0*/                   USEL UR44, URZ, 0x10, !UP4 ;
        /*8300*/                   USEL UR19, URZ, 0x10, !UP5 ;
        /*8310*/                   LDGSTS.E.BYPASS.128 [R209+0x4000], desc[UR28][R186.64], P1 ;
        /*8320*/                   USEL UR22, URZ, 0x10, !UP6 ;
        /*8330*/                   USEL UR21, UR21, URZ, !UP1 ;
        /*8340*/                   LDGSTS.E.BYPASS.128 [R209+0x5000], desc[UR28][R198.64], P2 ;
        /*8350*/                   USEL UR41, UR41, URZ, !UP1 ;
        /*8360*/                   USEL UR44, UR44, URZ, !UP1 ;
        /*8370*/                   USEL UR19, UR19, URZ, !UP1 ;
        /*8380*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*8390*/                   ISETP.NE.U32.AND P3, PT, RZ, UR21, PT ;
        /*83a0*/                   LDGSTS.E.BYPASS.128 [R209+0x6000], desc[UR28][R204.64], P4 ;
        /*83b0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR41, PT ;
        /*83c0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR44, PT ;
        /*83d0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR19, PT ;
        /*83e0*/                   ISETP.NE.U32.AND P5, PT, RZ, UR22, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*83f0*/                   IADD3 R8, P6, PT, R46, R0, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*8400*/                   FADD R6, R6, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8410*/                   HMMA.16816.F32.BF16 R152, R16, R218, R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8420*/                   IADD3 R225, PT, PT, R225, 0x200, RZ ;
        /*8430*/                   IMAD.MOV.U32 R218, RZ, RZ, R240 ;
        /*8440*/                   MOV R219, R241 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8450*/                   IMAD.X R9, RZ, RZ, R47, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8460*/                   LDGSTS.E.BYPASS.128 [R209+0x7000], desc[UR28][R10.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 257
        /*8470*/                   FFMA R44, R5, R44, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8480*/                   HMMA.16816.F32.BF16 R20, R16, R222, R20 ;
        /*8490*/                   IMAD.MOV.U32 R222, RZ, RZ, R217 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*84a0*/                   LDGSTS.E.BYPASS.128 [R252+0x4000], desc[UR28][R184.64], P2 ;
        /*84b0*/                   IMAD.MOV.U32 R223, RZ, RZ, R220 ;
        /*84c0*/                   LDGSTS.E.BYPASS.128 [R252+0x5000], desc[UR28][R196.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*84d0*/                   HMMA.16816.F32.BF16 R52, R16, R242, R52 ;
        /*84e0*/                   IMAD.MOV.U32 R242, RZ, RZ, R221 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*84f0*/                   LDGSTS.E.BYPASS.128 [R252+0x6000], desc[UR28][R84.64], P4 ;
        /*8500*/                   IMAD.MOV.U32 R243, RZ, RZ, R224 ;
        /*8510*/                   LDGSTS.E.BYPASS.128 [R252+0x7000], desc[UR28][R8.64], P5 ;
        /*8520*/                   STL [R1+0x1c], R225 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8530*/                   HMMA.16816.F32.BF16 R168, R16.reuse, R226, R168 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8540*/                   LDGDEPBAR ;
        /*8550*/                   STL [R1+0x48], R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8560*/                   HMMA.16816.F32.BF16 R28, R16, R242, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8570*/                   UIADD3 UR18, UPT, UPT, UR18, 0x10, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8580*/                   HMMA.16816.F32.BF16 R40, R16, R222, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8590*/                   UISETP.GE.U32.AND UP1, UPT, UR18, UR9, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*85a0*/                   HMMA.16816.F32.BF16 R56, R16.reuse, R218, R56 ;
        /*85b0*/                   HMMA.16816.F32.BF16 R72, R16.reuse, R250, R72 ;
        /*85c0*/                   HMMA.16816.F32.BF16 R96, R16.reuse, R246, R96 ;
        /*85d0*/                   HMMA.16816.F32.BF16 R116, R16.reuse, R238, R116 ;
        /*85e0*/                   HMMA.16816.F32.BF16 R124, R16.reuse, R234, R124 ;
        /*85f0*/                   HMMA.16816.F32.BF16 R164, R16, R230, R164 ;
        /*8600*/                   IMAD.MOV.U32 R10, RZ, RZ, R4 ;
        /*8610*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*8620*/                   BRA.U !UP1, `(.L_x_1) ;
.L_x_0:
        /*8630*/                   LDL.LU R8, [R1+0x48] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8640*/                   LDC R7, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8650*/                   DEPBAR.LE SB0, 0x0 ;
        /*8660*/                   LDL.LU R44, [R1+0x54] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 299
        /*8670*/                   LDCU UR5, c[0x0][0x418] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*8680*/                   S2R R5, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*8690*/                   LDCU.64 UR8, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*86a0*/                   LDCU.64 UR12, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 299
        /*86b0*/                   UIMAD UR11, UR11, UR5, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*86c0*/                   ULEA UR7, UP0, UR11, UR8, 0x6 ;
        /*86d0*/                   ULEA.HI.X.SX32 UR8, UR11, UR9, 0x6, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*86e0*/                   USHF.L.U32 UR9, UR6, 0x3, URZ ;
        /*86f0*/                   USHF.L.U32 UR6, UR6, 0x5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*8700*/                   UIMAD.WIDE.U32 UR4, UR9, 0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8710*/                   LOP3.LUT R9, R5, 0x18, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8720*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*8730*/                   ISETP.NE.U32.AND P2, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8740*/                   FMNMX R3, R8, 9.999999682655225389e-21, !PT ;
        /*8750*/                   FSETP.GEU.AND P1, PT, |R3|.reuse, 1.175494350822287508e-38, PT ;
        /*8760*/                   FMUL R0, R3.reuse, 0.25 ;
        /*8770*/                   FSETP.GT.AND P0, PT, |R3|, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8780*/                   IMAD.SHL.U32 R4, R44.reuse, 0x8, RZ ;
        /*8790*/                   LOP3.LUT R2, R44, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*87a0*/                   FSEL R0, R0, R3, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*87b0*/                   SHF.R.S32.HI R5, RZ, 0x2, R44 ;
        /*87c0*/                   IADD3 R2, PT, PT, -R2, RZ, RZ ;
        /*87d0*/                   LOP3.LUT R4, R4, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*87e0*/              @!P1 FMUL R0, R0, 16777216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*87f0*/                   SGXT R5, R5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8800*/               @P0 FMUL R7, R7, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*8810*/                   LOP3.LUT R26, R44, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8820*/                   LOP3.LUT R2, R2, 0x1040, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8830*/                   MUFU.RCP R0, R0 ;
        /*8840*/              @!P1 FMUL R7, R7, 16777216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8850*/                   LOP3.LUT R5, R4, 0x820, R5, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8860*/                   IMAD.SHL.U32 R6, R26, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 260
        /*8870*/                   FSETP.GT.AND P0, PT, R8, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8880*/                   IMAD R4, R9, 0x10, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8890*/                   ISETP.GE.U32.AND P1, PT, R3, 0x7f800000, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*88a0*/                   IMAD R2, R9, 0x40, R6 ;
        /*88b0*/                   IMAD.IADD R11, R4, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*88c0*/                   FMUL R0, R0, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*88d0*/                   FMUL R7, R0.reuse, R25 ;
        /*88e0*/                   FMUL R6, R0.reuse, R24 ;
        /*88f0*/                   FMUL R5, R0.reuse, R169 ;
        /*8900*/                   FMUL R4, R0.reuse, R168 ;
        /*8910*/                   FMUL R8, R0.reuse, R13 ;
        /*8920*/                   FMUL R9, R0.reuse, R12 ;
        /*8930*/                   FMUL R165, R0.reuse, R165 ;
        /*8940*/                   FMUL R164, R0.reuse, R164 ;
        /*8950*/                   FMUL R125, R0.reuse, R125 ;
        /*8960*/                   FMUL R124, R0.reuse, R124 ;
        /*8970*/                   FMUL R117, R0.reuse, R117 ;
        /*8980*/                   FMUL R116, R0.reuse, R116 ;
        /*8990*/                   FMUL R23, R0.reuse, R97 ;
        /*89a0*/                   FMUL R22, R0.reuse, R96 ;
        /*89b0*/                   FMUL R73, R0.reuse, R73 ;
        /*89c0*/                   FMUL R72, R0.reuse, R72 ;
        /*89d0*/                   FMUL R57, R0.reuse, R57 ;
        /*89e0*/                   FMUL R56, R0.reuse, R56 ;
        /*89f0*/                   FMUL R41, R0.reuse, R41 ;
        /*8a00*/                   FMUL R40, R0.reuse, R40 ;
        /*8a10*/                   FMUL R19, R0.reuse, R29 ;
        /*8a20*/                   FMUL R18, R0.reuse, R28 ;
        /*8a30*/                   FMUL R161, R0.reuse, R161 ;
        /*8a40*/                   FMUL R160, R0.reuse, R160 ;
        /*8a50*/                   FMUL R177, R0.reuse, R177 ;
        /*8a60*/                   FMUL R176, R0.reuse, R176 ;
        /*8a70*/                   FMUL R109, R0.reuse, R109 ;
        /*8a80*/                   FMUL R108, R0.reuse, R108 ;
        /*8a90*/                   FMUL R15, R0.reuse, R89 ;
        /*8aa0*/                   FMUL R14, R0.reuse, R88 ;
        /*8ab0*/                   FMUL R69, R0.reuse, R69 ;
        /*8ac0*/                   FMUL R68, R0.reuse, R68 ;
        /*8ad0*/                   FMUL R53, R0.reuse, R53 ;
        /*8ae0*/                   FMUL R52, R0.reuse, R52 ;
        /*8af0*/                   FMUL R37, R0.reuse, R37 ;
        /*8b00*/                   FMUL R36, R0.reuse, R36 ;
        /*8b10*/                   FMUL R157, R0.reuse, R157 ;
        /*8b20*/                   FMUL R156, R0.reuse, R156 ;
        /*8b30*/                   FMUL R173, R0.reuse, R173 ;
        /*8b40*/                   FMUL R172, R0.reuse, R172 ;
        /*8b50*/                   FMUL R101, R0.reuse, R101 ;
        /*8b60*/                   FMUL R100, R0.reuse, R100 ;
        /*8b70*/                   FMUL R81, R0.reuse, R81 ;
        /*8b80*/                   FMUL R80, R0.reuse, R80 ;
        /*8b90*/                   FMUL R65, R0.reuse, R65 ;
        /*8ba0*/                   FMUL R64, R0.reuse, R64 ;
        /*8bb0*/                   FMUL R49, R0.reuse, R49 ;
        /*8bc0*/                   FMUL R48, R0.reuse, R48 ;
        /*8bd0*/                   FMUL R33, R0.reuse, R33 ;
        /*8be0*/                   FMUL R32, R0.reuse, R32 ;
        /*8bf0*/                   FMUL R17, R0.reuse, R21 ;
        /*8c00*/                   FMUL R16, R0.reuse, R20 ;
        /*8c10*/                   FMUL R133, R0.reuse, R133 ;
        /*8c20*/                   FMUL R132, R0.reuse, R132 ;
        /*8c30*/                   FMUL R137, R0.reuse, R137 ;
        /*8c40*/                   FMUL R136, R0.reuse, R136 ;
        /*8c50*/                   FMUL R13, R0.reuse, R141 ;
        /*8c60*/                   FMUL R12, R0.reuse, R140 ;
        /*8c70*/                   FMUL R145, R0.reuse, R145 ;
        /*8c80*/                   FMUL R144, R0.reuse, R144 ;
        /*8c90*/                   FMUL R149, R0.reuse, R149 ;
        /*8ca0*/                   FMUL R148, R0.reuse, R148 ;
        /*8cb0*/                   FMUL R153, R0.reuse, R153 ;
        /*8cc0*/                   FMUL R152, R0, R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8cd0*/                   IADD3 R0, PT, PT, R3, -0x3f3504f3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8ce0*/                   SEL R4, R4, RZ, P0 ;
        /*8cf0*/                   SEL R5, R5, RZ, P0 ;
        /*8d00*/                   SEL R6, R6, RZ, P0 ;
        /*8d10*/                   SEL R7, R7, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8d20*/                   LOP3.LUT R0, R0, 0xff800000, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8d30*/                   SEL R12, R12, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8d40*/                   STS.128 [R11+UR14], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8d50*/                   SEL R13, R13, RZ, P0 ;
        /*8d60*/                   SEL R14, R14, RZ, P0 ;
        /*8d70*/                   SEL R15, R15, RZ, P0 ;
        /*8d80*/                   SEL R16, R16, RZ, P0 ;
        /*8d90*/                   SEL R17, R17, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8da0*/                   STS.128 [R11+UR14+0x200], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8db0*/                   SEL R18, R18, RZ, P0 ;
        /*8dc0*/                   SEL R19, R19, RZ, P0 ;
        /*8dd0*/                   SEL R20, R80, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8de0*/                   IMAD.MOV.U32 R5, RZ, RZ, 0x3dc6b27f ;
        /*8df0*/                   IADD3 R4, PT, PT, R3, -R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8e00*/                   STS.128 [R11+UR14+0x400], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e10*/                   SEL R21, R81, RZ, P0 ;
        /*8e20*/                   SEL R22, R22, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8e30*/                   FADD R4, R4, -1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e40*/                   SEL R23, R23, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8e50*/                   LOP3.LUT R24, R11, 0x20, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8e60*/                   FFMA.FTZ R5, R4, R5, -0.16845393180847167969 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e70*/                   SEL R152, R152, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8e80*/                   STS.128 [R11+UR14+0x600], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e90*/                   SEL R153, R153, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8ea0*/                   FFMA.FTZ R5, R4, R5, 0.1716887056827545166 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8eb0*/                   SEL R154, R36, RZ, P0 ;
        /*8ec0*/                   SEL R155, R37, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8ed0*/                   FFMA.FTZ R5, R4, R5, -0.17900948226451873779 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8ee0*/                   SEL R136, R136, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*8ef0*/                   IMAD.U32 R16, RZ, RZ, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f00*/                   SEL R137, R137, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8f10*/                   STS.128 [R24+UR14], R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f20*/                   SEL R138, R108, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8f30*/                   FFMA.FTZ R5, R4, R5, 0.20512372255325317383 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f40*/                   SEL R139, R109, RZ, P0 ;
        /*8f50*/                   SEL R32, R32, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8f60*/                   FFMA.FTZ R5, R4, R5, -0.24046532809734344482 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f70*/                   SEL R33, R33, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8f80*/                   STS.128 [R24+UR14+0x200], R136 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f90*/                   SEL R34, R40, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8fa0*/                   FFMA.FTZ R5, R4, R5, 0.28857114911079406738 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8fb0*/                   SEL R35, R41, RZ, P0 ;
        /*8fc0*/                   SEL R100, R100, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8fd0*/                   FFMA.FTZ R5, R4, R5, -0.36067417263984680176 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8fe0*/                   SEL R101, R101, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8ff0*/                   STS.128 [R24+UR14+0x400], R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9000*/                   SEL R102, R116, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*9010*/                   FFMA.FTZ R5, R4.reuse, R5, 0.48089820146560668945 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9020*/                   SEL R103, R117, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9030*/                   LOP3.LUT R6, R11, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*9040*/                   FFMA.FTZ R5, R4, R5, -0.72134751081466674805 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9050*/                   SEL R148, R148, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9060*/                   STS.128 [R24+UR14+0x600], R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9070*/                   SEL R149, R149, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*9080*/                   FMUL R5, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9090*/                   SEL R150, R52, RZ, P0 ;
        /*90a0*/                   SEL R151, R53, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*90b0*/                   FMUL R5, R4, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*90c0*/                   SEL R132, R132, RZ, P0 ;
        /*90d0*/                   SEL R133, R133, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*90e0*/                   STS.128 [R6+UR14], R148 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*90f0*/                   SEL R134, R176, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*9100*/                   FFMA.FTZ R5, R4, 1.4426950216293334961, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9110*/                   SEL R135, R177, RZ, P0 ;
        /*9120*/                   SEL R48, R48, RZ, P0 ;
        /*9130*/                   SEL R49, R49, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9140*/                   STS.128 [R6+UR14+0x200], R132 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9150*/                   SEL R50, R56, RZ, P0 ;
        /*9160*/                   SEL R51, R57, RZ, P0 ;
        /*9170*/                   SEL R172, R172, RZ, P0 ;
        /*9180*/                   SEL R173, R173, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9190*/                   STS.128 [R6+UR14+0x400], R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*91a0*/                   SEL R174, R124, RZ, P0 ;
        /*91b0*/                   SEL R175, R125, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*91c0*/                   SHF.R.U32.HI R7, RZ, 0x3, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*91d0*/                   LOP3.LUT R11, R11, 0x60, RZ, 0x3c, !PT ;
        /*91e0*/                   STS.128 [R6+UR14+0x600], R172 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*91f0*/                   SEL R144, R144, RZ, P0 ;
        /*9200*/                   SEL R145, R145, RZ, P0 ;
        /*9210*/                   SEL R146, R68, RZ, P0 ;
        /*9220*/                   SEL R147, R69, RZ, P0 ;
        /*9230*/                   SEL R12, R9, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*9240*/                   IMAD.U32 R9, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9250*/                   SEL R13, R8, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9260*/                   STS.128 [R11+UR14], R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9270*/                   SEL R14, R160, RZ, P0 ;
        /*9280*/                   SEL R15, R161, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*9290*/                   IMAD.SHL.U32 R6, R26, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*92a0*/                   SEL R64, R64, RZ, P0 ;
        /*92b0*/                   SEL R65, R65, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*92c0*/                   STS.128 [R11+UR14+0x200], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*92d0*/                   SEL R66, R72, RZ, P0 ;
        /*92e0*/                   SEL R67, R73, RZ, P0 ;
        /*92f0*/                   SEL R156, R156, RZ, P0 ;
        /*9300*/                   SEL R157, R157, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9310*/                   STS.128 [R11+UR14+0x400], R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9320*/                   SEL R158, R164, RZ, P0 ;
        /*9330*/                   SEL R159, R165, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9340*/                   LOP3.LUT R8, R2, 0x1040, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9350*/                   SGXT.U32 R7, R7, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9360*/                   STS.128 [R11+UR14+0x600], R156 ;
        /*9370*/                   NOP ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9380*/                   LOP3.LUT R49, R6, R7, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9390*/                   LDS.128 R28, [R8+UR14] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*93a0*/                   IMAD.HI.U32 R7, R26, 0x4, RZ ;
        /*93b0*/                   IADD3 R6, P3, P4, R6, UR6, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*93c0*/                   LDS.128 R12, [R2+UR14] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*93d0*/                   I2FP.F32.S32 R0, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*93e0*/                   IADD3.X R7, PT, PT, R7, UR5, R16, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 302
        /*93f0*/                   ULEA UR5, UP0, UR11, UR9, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9400*/                   LDS.128 R16, [R2+UR14+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*9410*/                   FFMA.FTZ R0, R0, 1.1920928955078125e-07, RZ ;
        /*9420*/               @P1 MOV R4, 0x7f800000 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 302
        /*9430*/                   ULEA.HI.X.SX32 UR11, UR11, URZ, 0x4, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*9440*/                   LOP3.LUT R9, R44, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*9450*/                   ULEA UR4, UP0, UR5, UR12, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*9460*/                   FADD R5, R0, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9470*/                   LDS.128 R32, [R8+UR14+0x80] ;
        /*9480*/               @P1 FFMA.FTZ R5, R3, R4, +INF  ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*9490*/                   ULEA.HI.X UR5, UR5, UR13, UR11, 0xa, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*94a0*/                   IMAD.SHL.U32 R0, R9, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*94b0*/                   LDS.128 R20, [R2+UR14+0x100] ;
        /*94c0*/                   LOP3.LUT R3, R2.reuse, 0x820, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*94d0*/                   FADD R10, R5, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*94e0*/                   LOP3.LUT R48, R2, 0x1860, RZ, 0x3c, !PT ;
        /*94f0*/                   LDS.128 R36, [R8+UR14+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*9500*/                   LEA R4, P1, R9, UR4, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9510*/                   LDS.128 R44, [R3+UR14] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*9520*/                   LEA.HI.X R5, R0, UR5, RZ, 0x2, P1 ;
	// Multi-split specializations store FP32 partial values plus log2 normalizers for a second launch. Empty splits emit neutral partials.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 294
        /*9530*/                   SEL R0, R10, 0xff800000, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9540*/                   LDS.128 R40, [R8+UR14+0x180] ;
        /*9550*/                   LDS.128 R24, [R2+UR14+0x180] ;
        /*9560*/                   IMAD.MOV.U32 R66, RZ, RZ, R28 ;
        /*9570*/                   LDS.128 R8, [R3+UR14+0x80] ;
        /*9580*/                   IMAD.MOV.U32 R67, RZ, RZ, R29 ;
        /*9590*/                   IMAD.MOV.U32 R70, RZ, RZ, R30 ;
        /*95a0*/                   MOV R69, R15 ;
        /*95b0*/                   IMAD.MOV.U32 R71, RZ, RZ, R31 ;
        /*95c0*/                   LDS.128 R52, [R48+UR14+0x80] ;
        /*95d0*/                   IMAD.MOV.U32 R64, RZ, RZ, R12 ;
        /*95e0*/                   MOV R72, R16 ;
        /*95f0*/                   IMAD.MOV.U32 R65, RZ, RZ, R13 ;
        /*9600*/                   LDS.128 R28, [R48+UR14] ;
        /*9610*/                   IMAD.MOV.U32 R68, RZ, RZ, R14 ;
        /*9620*/                   IMAD.MOV.U32 R73, RZ, RZ, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9630*/                   SHFL.IDX PT, R61, R0, R49, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9640*/                   IMAD.MOV.U32 R76, RZ, RZ, R18 ;
        /*9650*/                   MOV R75, R33 ;
        /*9660*/                   IMAD.MOV.U32 R77, RZ, RZ, R19 ;
        /*9670*/                   LDS.128 R12, [R3+UR14+0x100] ;
        /*9680*/                   IMAD.MOV.U32 R74, RZ, RZ, R32 ;
        /*9690*/                   IMAD.MOV.U32 R32, RZ, RZ, R22 ;
        /*96a0*/                   LDS.128 R56, [R48+UR14+0x100] ;
        /*96b0*/                   IMAD.MOV.U32 R33, RZ, RZ, R23 ;
        /*96c0*/                   MOV R22, R36 ;
        /*96d0*/                   IMAD.MOV.U32 R23, RZ, RZ, R37 ;
        /*96e0*/                   LDS.128 R16, [R3+UR14+0x180] ;
        /*96f0*/                   IMAD.MOV.U32 R78, RZ, RZ, R34 ;
        /*9700*/                   IMAD.MOV.U32 R79, RZ, RZ, R35 ;
        /*9710*/                   LDS.128 R48, [R48+UR14+0x180] ;
        /*9720*/                   IMAD.MOV.U32 R34, RZ, RZ, R38 ;
        /*9730*/                   IMAD.MOV.U32 R35, RZ, RZ, R39 ;
        /*9740*/                   STG.E.128 desc[UR28][R4.64+0x1000], R20 ;
        /*9750*/                   IMAD.MOV.U32 R38, RZ, RZ, R40 ;
        /*9760*/                   MOV R39, R41 ;
        /*9770*/                   IMAD.MOV.U32 R36, RZ, RZ, R24 ;
        /*9780*/                   STG.E.128 desc[UR28][R4.64], R64 ;
        /*9790*/                   IMAD.MOV.U32 R37, RZ, RZ, R25 ;
        /*97a0*/                   IMAD.MOV.U32 R40, RZ, RZ, R26 ;
        /*97b0*/                   STG.E.128 desc[UR28][R4.64+0x200], R68 ;
        /*97c0*/                   IMAD.MOV.U32 R41, RZ, RZ, R27 ;
        /*97d0*/                   IMAD.MOV.U32 R24, RZ, RZ, R8 ;
        /*97e0*/                   STG.E.128 desc[UR28][R4.64+0x800], R72 ;
        /*97f0*/                   IMAD.MOV.U32 R25, RZ, RZ, R9 ;
        /*9800*/                   IMAD.MOV.U32 R26, RZ, RZ, R52 ;
        /*9810*/                   MOV R52, R10 ;
        /*9820*/                   IMAD.MOV.U32 R27, RZ, RZ, R53 ;
        /*9830*/                   MOV R20, R46 ;
        /*9840*/                   IMAD.MOV.U32 R21, RZ, RZ, R47 ;
        /*9850*/                   MOV R23, R31 ;
        /*9860*/                   IMAD.MOV.U32 R22, RZ, RZ, R30 ;
        /*9870*/                   STG.E.128 desc[UR28][R4.64+0xa00], R76 ;
        /*9880*/                   IMAD.MOV.U32 R53, RZ, RZ, R11 ;
        /*9890*/                   IMAD.MOV.U32 R8, RZ, RZ, R14 ;
        /*98a0*/                   STG.E.128 desc[UR28][R4.64+0x600], R20 ;
        /*98b0*/                   IMAD.MOV.U32 R9, RZ, RZ, R15 ;
        /*98c0*/                   MOV R15, R57 ;
        /*98d0*/                   IMAD.MOV.U32 R46, RZ, RZ, R28 ;
        /*98e0*/                   STG.E.128 desc[UR28][R4.64+0x1200], R32 ;
        /*98f0*/                   IMAD.MOV.U32 R47, RZ, RZ, R29 ;
        /*9900*/                   IMAD.MOV.U32 R14, RZ, RZ, R56 ;
        /*9910*/                   STG.E.128 desc[UR28][R4.64+0x1800], R36 ;
        /*9920*/                   IMAD.MOV.U32 R10, RZ, RZ, R58 ;
        /*9930*/                   IMAD.MOV.U32 R11, RZ, RZ, R59 ;
        /*9940*/                   STG.E.128 desc[UR28][R4.64+0x1a00], R40 ;
        /*9950*/                   STG.E.128 desc[UR28][R4.64+0x400], R44 ;
        /*9960*/                   IMAD.MOV.U32 R20, RZ, RZ, R18 ;
        /*9970*/                   MOV R18, R48 ;
        /*9980*/                   IMAD.MOV.U32 R21, RZ, RZ, R19 ;
        /*9990*/                   STG.E.128 desc[UR28][R4.64+0xc00], R24 ;
        /*99a0*/                   IMAD.MOV.U32 R19, RZ, RZ, R49 ;
        /*99b0*/                   IMAD.MOV.U32 R22, RZ, RZ, R50 ;
        /*99c0*/                   STG.E.128 desc[UR28][R4.64+0xe00], R52 ;
        /*99d0*/                   IMAD.MOV.U32 R23, RZ, RZ, R51 ;
        /*99e0*/                   STG.E.128 desc[UR28][R4.64+0x1400], R12 ;
        /*99f0*/                   STG.E.128 desc[UR28][R4.64+0x1600], R8 ;
        /*9a00*/                   STG.E.128 desc[UR28][R4.64+0x1c00], R16 ;
        /*9a10*/                   STG.E.128 desc[UR28][R4.64+0x1e00], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9a20*/              @!P2 STG.E desc[UR28][R6.64], R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 314
        /*9a30*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*9a40*/                   EXIT ;
.L_x_2:
        /*9a50*/                   BRA `(.L_x_2);
        /*9a60*/                   NOP;
        /*9a70*/                   NOP;
        /*9a80*/                   NOP;
        /*9a90*/                   NOP;
        /*9aa0*/                   NOP;
        /*9ab0*/                   NOP;
        /*9ac0*/                   NOP;
        /*9ad0*/                   NOP;
        /*9ae0*/                   NOP;
        /*9af0*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
