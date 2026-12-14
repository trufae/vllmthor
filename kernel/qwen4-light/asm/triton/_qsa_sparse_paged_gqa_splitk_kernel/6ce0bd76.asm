// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_sparse_paged_gqa_splitk_kernel/6ce0bd76.ptx
// PTX SHA-256 c2fa596c03cb3eabd5872c0f15f9f3b3251b6418289832fbcb3e2c3a34389bfb
// Resources are 188 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 70656 dynamic shared bytes/CTA at launch.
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
        .size           _qsa_sparse_paged_gqa_splitk_kernel,(.L_x_4 - _qsa_sparse_paged_gqa_splitk_kernel)
        .other          _qsa_sparse_paged_gqa_splitk_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_sparse_paged_gqa_splitk_kernel:
.text._qsa_sparse_paged_gqa_splitk_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 136
        /*0010*/                   S2UR UR8, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0020*/                   LDCU.128 UR4, c[0x0][0x3a0] ;
        /*0030*/                   LDCU.64 UR18, c[0x0][0x358] ;
	// Resolve request and live selected-token count. Physical-selection and logical-selection specializations have different addressing.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0040*/                   LDCU.64 UR10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0050*/                   S2R R0, SR_CTAID.Z ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0060*/                   LDCU.64 UR20, c[0x0][0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*0070*/                   S2R R20, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0080*/                   LDCU.64 UR16, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0090*/                   LDCU UR26, c[0x0][0x420] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*00a0*/                   ULEA UR4, UP0, UR8, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*00b0*/                   LDCU.64 UR22, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*00c0*/                   ULEA.HI.X UR5, UR8, UR5, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*00d0*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*00e0*/                   LDCU.64 UR24, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*00f0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*0100*/                   LDCU UR27, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*0110*/                   LDG.E R2, desc[UR18][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0120*/                   IMAD.SHL.U32 R3, R0, 0x40, RZ ;
        /*0130*/                   LOP3.LUT R0, R3, 0x3f, R20, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*0140*/                   R2UR UR4, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0150*/                   UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ ;
        /*0160*/                   UISETP.LT.AND UP0, UPT, URZ, UR4, UPT ;
        /*0170*/                   USEL UR13, URZ, UR4, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0180*/                   ULEA UR9, UP0, UR8, UR10, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0190*/                   USHF.R.U32.HI UR4, URZ, 0x2, UR13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*01a0*/                   ULEA.HI.X UR10, UR8, UR11, URZ, 0x2, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*01b0*/                   UISETP.LT.U32.AND UP1, UPT, UR4, 0x200, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*01c0*/                   IMAD.U32 R4, RZ, RZ, UR9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*01d0*/                   USEL UR5, UR4, 0x200, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*01e0*/                   IMAD.U32 R5, RZ, RZ, UR10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*01f0*/                   S2UR UR4, SR_CTAID.Z ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0200*/                   USHF.L.U32 UR5, UR5, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0210*/                   LDG.E R4, desc[UR18][R4.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0220*/                   ULOP3.LUT UR9, UR5, 0x3, UR13, 0xf8, !UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0230*/                   UIADD3 UR9, UPT, UPT, UR9, 0x3f, URZ ;
        /*0240*/                   USHF.R.U32.HI UR14, URZ, 0x6, UR9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0250*/                   UIMAD UR10, UR8, UR20, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0260*/                   SHF.R.U32.HI R2, RZ, 0x2, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*0270*/                   IMAD.U32 R6, RZ, RZ, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0280*/                   ULEA UR9, UP0, UR10, UR16, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*0290*/                   IMNMX.U32 R2, R2, 0x1ff, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*02a0*/                   ISETP.LE.U32.AND P2, PT, R6, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*02b0*/                   ULEA.HI.X.SX32 UR10, UR10, UR17, 0x2, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*02c0*/                   LEA R8, P1, R2, UR9, 0x2 ;
        /*02d0*/                   ISETP.LT.U32.AND P0, PT, R0, UR5, !P2 ;
        /*02e0*/                   LEA.HI.X R9, R2, UR10, RZ, 0x2, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*02f0*/                   IMAD.MOV.U32 R2, RZ, RZ, -0x1 ;
        /*0300*/               @P0 LDG.E R2, desc[UR18][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0310*/                   UIADD3 UR12, UPT, UPT, UR26, -0x1, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*0320*/                   ISETP.GE.U32.AND P1, PT, R0, UR5, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 266
        /*0330*/                   ULOP3.LUT UR15, UR13, 0x7ffffffc, URZ, 0xc0, !UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0340*/                   LOP3.LUT R5, R20, 0x3, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*0350*/                   IADD3 R0, PT, PT, R0, -UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*0360*/                   S2UR UR17, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*0370*/                   SHF.R.U32.HI R21, RZ, 0x5, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0380*/                   IMAD.MOV.U32 R27, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*0390*/                   SGXT.U32 R21, R21, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*03a0*/                   LOP3.LUT R24, R20, 0x1f, RZ, 0xc0, !PT ;
        /*03b0*/                   IMAD.SHL.U32 R25, R24, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*03c0*/                   R2UR UR20, R4 ;
        /*03d0*/                   UISETP.LT.AND UP0, UPT, URZ, UR20, UPT ;
        /*03e0*/                   USEL UR11, URZ, UR20, !UP0 ;
        /*03f0*/                   UISETP.LT.AND UP0, UPT, UR11, UR12, UPT ;
        /*0400*/                   USEL UR11, UR11, UR12, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0410*/                   UIMAD UR16, UR11, UR21, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*0420*/                   ULOP3.LUT UR11, UR13, 0x3, URZ, 0xc0, !UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0430*/                   IMAD R2, R2, 0x4, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*0440*/               @P1 IADD3 R2, PT, PT, R0, UR15, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*0450*/                   ISETP.GE.AND P3, PT, R0, UR11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*0460*/                   IMNMX R2, R2, -0x1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 193
        /*0470*/                   UISETP.GE.AND UP0, UPT, UR20, UR26, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0480*/                   UIMAD UR12, UR8, UR22, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*0490*/               @P1 SEL R2, R2, 0xffffffff, !P3 ;
        /*04a0*/                   UISETP.GT.AND UP0, UPT, UR20, -0x1, !UP0 ;
	// Read K, then V, at selected physical addresses. Permuted addresses, shared-layout staging and wide accumulators increase resource pressure.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*04b0*/                   LOP3.LUT R26, R20, 0x1, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*04c0*/                   LDCU UR26, c[0x0][0x3f4] ;
        /*04d0*/                   IMNMX R23, RZ, R2, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 192
        /*04e0*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*04f0*/                   IMAD.HI.U32 R0, R23, -0xf0f0f0f, RZ ;
        /*0500*/                   ISETP.LT.U32.AND P0, PT, R2, 0x100100, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0510*/                   ULEA UR20, UP2, UR16, UR6, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0520*/                   SHF.R.U32.HI R36, RZ, 0xa, R0 ;
        /*0530*/                   ISETP.GT.U32.AND P1, PT, R6, UR4, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0540*/                   IMNMX.U32 R10, R36, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0550*/                   ULEA.HI.X.SX32 UR21, UR16, UR7, 0x2, UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*0560*/                   USHF.L.U32 UR22, UR17, 0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0570*/                   LEA R12, P5, R10.reuse, UR20, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0580*/                   ULEA UR13, UP1, UR12, UR24, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0590*/                   LDCU UR7, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*05a0*/                   LEA.HI.X R13, R10, UR21, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*05b0*/                   LOP3.LUT R175, R21, UR22, RZ, 0xfc, !PT ;
        /*05c0*/                   UMOV UR6, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*05d0*/                   LDCU UR16, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*05e0*/               @P1 LDG.E R27, desc[UR18][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*05f0*/                   LOP3.LUT R174, R175.reuse, 0x2, RZ, 0xfc, !PT ;
        /*0600*/                   IMAD R2, R175.reuse, UR23, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0610*/                   ULEA.HI.X.SX32 UR12, UR12, UR25, 0x1, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0620*/                   LOP3.LUT R173, R175.reuse, 0x4, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0630*/                   LDCU.64 UR24, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0640*/                   IMAD R0, R174, UR23, RZ ;
        /*0650*/                   LOP3.LUT R172, R175, 0x6, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0660*/                   LEA R6, P4, R0, UR13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0670*/                   IMAD R9, R173, UR23, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0680*/                   LEA R4, P3, R2, UR13, 0x1 ;
        /*0690*/                   LEA.HI.X.SX32 R7, R0, UR12, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*06a0*/                   IMAD R0, R172, UR23, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*06b0*/                   LEA.HI.X.SX32 R5, R2, UR12, 0x1, P3 ;
        /*06c0*/                   LEA R8, P3, R9, UR13, 0x1 ;
        /*06d0*/                   LEA R10, P1, R0.reuse, UR13, 0x1 ;
        /*06e0*/                   IMAD.WIDE.U32 R4, R25, 0x2, R4 ;
        /*06f0*/                   LEA.HI.X.SX32 R9, R9, UR12, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0700*/                   LDCU UR13, c[0x0][0x3f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0710*/                   LEA.HI.X.SX32 R11, R0, UR12, 0x1, P1 ;
        /*0720*/                   IMAD.WIDE.U32 R6, R25.reuse, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0730*/                   LDG.E.128 R16, desc[UR18][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0740*/                   IMAD.WIDE.U32 R8, R25.reuse, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0750*/                   LDG.E.128 R28, desc[UR18][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0760*/                   IMAD.WIDE.U32 R10, R25, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0770*/                   LDG.E.128 R32, desc[UR18][R8.64] ;
        /*0780*/                   LDG.E.128 R12, desc[UR18][R10.64] ;
        /*0790*/                   S2UR UR12, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*07a0*/                   SHF.R.S32.HI R0, RZ, 0x5, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*07b0*/                   IMAD.SHL.U32 R2, R20, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*07c0*/                   SGXT R0, R0, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07d0*/                   IMAD.SHL.U32 R4, R24, 0x10, RZ ;
        /*07e0*/                   LOP3.LUT R5, R0, 0x210, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*07f0*/                   LOP3.LUT R0, R2, 0x180, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0800*/                   LOP3.LUT R171, R5, R4, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0810*/                   IMAD.SHL.U32 R4, R20, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0820*/                   ULEA UR12, UR12, UR6, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0830*/                   LDCU UR6, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0840*/                   IADD3 R5, PT, PT, R0, UR12, RZ ;
        /*0850*/                   LOP3.LUT R4, R4, 0x38, RZ, 0xc0, !PT ;
        /*0860*/                   IMAD R5, R26, 0x40, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0870*/                   USHF.R.S32.HI UR28, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*0880*/                   LOP3.LUT R0, R20, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0890*/                   IMAD.IADD R22, R4, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*08a0*/                   IMAD R36, R36, -0x440, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*08b0*/                   R2UR UR22, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*08c0*/                   UIMAD UR13, UR17, UR13, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*08d0*/                   IMAD R0, R36, UR6, RZ ;
	// Read one grouped query per split. This load precedes the tile loop even when a split has no live tiles.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*08e0*/                   LOP3.LUT R170, R171, 0x420, RZ, 0x3c, !PT ;
        /*08f0*/                   LOP3.LUT R169, R171.reuse, 0x840, RZ, 0x3c, !PT ;
        /*0900*/                   LOP3.LUT R168, R171, 0xc60, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0910*/                   ULEA.HI UR23, UR22, UR12, URZ, 0x1c ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0920*/                   USHF.R.S32.HI UR29, URZ, 0x1f, UR26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0930*/                   IMNMX R9, RZ, R27, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*0940*/                   IMAD.WIDE.U32 R4, R9, UR7, RZ ;
        /*0950*/                   IMAD R7, R9, UR28, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0960*/                   LEA R5, P1, R4, UR24, 0x1 ;
        /*0970*/                   USHF.L.U32 UR24, UR13, 0x1, URZ ;
        /*0980*/                   LEA.HI.X R7, R4, UR25, R7, 0x1, P1 ;
        /*0990*/                   IMAD.SHL.U32 R4, R0.reuse, 0x2, RZ ;
        /*09a0*/                   UIMAD.WIDE UR6, UR13, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*09b0*/                   ISETP.GE.AND P1, PT, R27.reuse, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*09c0*/                   IMAD.HI R0, R0, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*09d0*/                   STS.128 [R171+UR12+0x10000], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*09e0*/                   IADD3 R4, P3, P4, R4, UR24, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*09f0*/                   ULEA UR25, UR22, UR12, 0x1 ;
        /*0a00*/                   ISETP.GT.AND P1, PT, R27, -0x1, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*0a10*/                   LDCU UR16, c[0x0][0x3fc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0a20*/                   IADD3.X R5, PT, PT, R0, UR7, R7, P3, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0a30*/                   LEA R0, R24, UR12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0a40*/                   STS.128 [R170+UR12+0x10000], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*0a50*/                   PLOP3.LUT P0, PT, P1, P0, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0a60*/                   LDCU.64 UR6, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0a70*/                   IMAD.IADD R23, R21, 0x1, R0 ;
        /*0a80*/                   SEL R0, RZ, 0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0a90*/                   STS.128 [R169+UR12+0x10000], R32 ;
        /*0aa0*/                   STS.128 [R168+UR12+0x10000], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0ab0*/                   STS.U8 [R23+0x11000], R0 ;
        /*0ac0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0ad0*/                   LDS.U8 R8, [UR23+0x11000] ;
        /*0ae0*/                   LDS.U8 R10, [UR23+0x11001] ;
        /*0af0*/                   LDS.U8 R27, [UR23+0x11004] ;
        /*0b00*/                   LDS.U8 R78, [UR23+0x11005] ;
        /*0b10*/                   LDS.U8 R79, [UR23+0x11008] ;
        /*0b20*/                   LDS.U8 R80, [UR23+0x11009] ;
        /*0b30*/                   LDS.U8 R81, [UR23+0x1100c] ;
        /*0b40*/                   LDS.U8 R82, [UR23+0x1100d] ;
        /*0b50*/                   LDS.U8 R11, [UR23+0x11010] ;
        /*0b60*/                   LDS.U8 R84, [UR23+0x11011] ;
        /*0b70*/                   LDS.U8 R85, [UR23+0x11014] ;
        /*0b80*/                   LDS.U8 R86, [UR23+0x11015] ;
        /*0b90*/                   LDS.U8 R87, [UR23+0x11018] ;
        /*0ba0*/                   LDS.U8 R88, [UR23+0x11019] ;
        /*0bb0*/                   LDS.U8 R89, [UR23+0x1101c] ;
        /*0bc0*/                   LDS.U8 R90, [UR23+0x1101d] ;
        /*0bd0*/                   LDS.U8 R13, [UR23+0x11020] ;
        /*0be0*/                   LDS.U8 R91, [UR23+0x11021] ;
        /*0bf0*/                   LDS.U8 R92, [UR23+0x11024] ;
        /*0c00*/                   LDS.U8 R93, [UR23+0x11025] ;
        /*0c10*/                   LDS.U8 R94, [UR23+0x11028] ;
        /*0c20*/                   LDS.U8 R95, [UR23+0x11029] ;
        /*0c30*/                   LDS.U8 R96, [UR23+0x1102c] ;
        /*0c40*/                   LDS.U8 R97, [UR23+0x1102d] ;
        /*0c50*/                   LDS.U8 R14, [UR23+0x11030] ;
        /*0c60*/                   LDS.U8 R98, [UR23+0x11031] ;
        /*0c70*/                   LDS.U8 R99, [UR23+0x11034] ;
        /*0c80*/                   LDS.U8 R100, [UR23+0x11035] ;
        /*0c90*/                   LDS.U8 R101, [UR23+0x11038] ;
        /*0ca0*/                   LDS.U8 R102, [UR23+0x11039] ;
        /*0cb0*/                   LDS.U8 R103, [UR23+0x1103c] ;
        /*0cc0*/                   LDS.U8 R104, [UR23+0x1103d] ;
        /*0cd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0ce0*/                   STS.64 [R22+0x11000], R4 ;
        /*0cf0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*0d00*/                   IMAD.WIDE.U32 R6, R9, UR26, RZ ;
        /*0d10*/                   IMAD R7, R9, UR29, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0d20*/                   LEA R77, P1, R6, UR6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*0d30*/                   UIMAD UR16, UR17, UR16, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*0d40*/                   IMAD R12, R36, UR27, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0d50*/                   LDS.128 R48, [UR25+0x11000] ;
        /*0d60*/                   LDS.128 R52, [UR25+0x11020] ;
        /*0d70*/                   LDS.128 R44, [UR25+0x11080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0d80*/                   LEA.HI.X R7, R6, UR7, R7, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0d90*/                   LOP3.LUT P1, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*0da0*/                   LDS.128 R56, [UR25+0x110a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0db0*/                   USHF.L.U32 UR26, UR16, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0dc0*/                   LDS.128 R60, [UR25+0x11100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0dd0*/                   IMAD.SHL.U32 R76, R12, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0de0*/                   SEL R4, RZ, 0x10, !P1 ;
        /*0df0*/                   LOP3.LUT P1, RZ, R11, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0e00*/                   UIMAD.WIDE UR6, UR16, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0e10*/                   LOP3.LUT P3, RZ, R10, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0e20*/                   IMAD.HI R12, R12, 0x2, RZ ;
        /*0e30*/                   IADD3 R76, P4, P5, R76, UR26, R77 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0e40*/                   LDS.128 R68, [UR25+0x11120] ;
        /*0e50*/                   SEL R5, RZ, 0x10, !P1 ;
        /*0e60*/                   SEL R4, R4, RZ, !P2 ;
        /*0e70*/                   LDS.128 R72, [UR25+0x11180] ;
        /*0e80*/                   SEL R6, RZ, 0x10, !P3 ;
        /*0e90*/                   LOP3.LUT P3, RZ, R13, 0x1, RZ, 0xc0, !PT ;
        /*0ea0*/                   LDS.128 R64, [UR25+0x111a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*0eb0*/                   IADD3.X R77, PT, PT, R12, UR7, R7, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0ec0*/                   SEL R5, R5, RZ, !P2 ;
        /*0ed0*/                   LDS.128 R40, [UR25+0x11010] ;
        /*0ee0*/                   ISETP.NE.U32.AND P4, PT, R4, RZ, PT ;
        /*0ef0*/                   SEL R4, RZ, 0x10, !P3 ;
        /*0f00*/                   LOP3.LUT P6, RZ, R14, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0f10*/                   IMAD.WIDE.U32 R48, R25, 0x2, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0f20*/                   ISETP.NE.U32.AND P3, PT, R5, RZ, PT ;
        /*0f30*/                   LDS.128 R36, [UR25+0x11030] ;
        /*0f40*/                   SEL R4, R4, RZ, !P2 ;
        /*0f50*/                   SEL R6, R6, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0f60*/                   IMAD.WIDE.U32 R52, R25, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0f70*/                   ISETP.NE.U32.AND P1, PT, R4, RZ, PT ;
        /*0f80*/                   LDS.128 R32, [UR25+0x11090] ;
        /*0f90*/                   SEL R83, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0fa0*/                   IADD3 R171, PT, PT, R171, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0fb0*/                   LDS.128 R28, [UR25+0x110b0] ;
        /*0fc0*/                   ISETP.NE.U32.AND P5, PT, R6, RZ, PT ;
        /*0fd0*/                   SEL R83, R83, RZ, !P2 ;
        /*0fe0*/                   LDS.128 R16, [UR25+0x11110] ;
        /*0ff0*/                   LOP3.LUT P6, RZ, R84, 0x1, RZ, 0xc0, !PT ;
        /*1000*/                   LDS.128 R12, [UR25+0x11130] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1010*/                   IMAD.WIDE.U32 R44, R25, 0x2, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1020*/                   LDS.128 R8, [UR25+0x11190] ;
        /*1030*/                   LDS.128 R4, [UR25+0x111b0] ;
        /*1040*/              @!PT LDS RZ, [RZ] ;
        /*1050*/              @!PT LDS RZ, [RZ] ;
        /*1060*/              @!PT LDS RZ, [RZ] ;
        /*1070*/                   LDGSTS.E.BYPASS.128 [R171], desc[UR18][R48.64], P4 ;
        /*1080*/                   LOP3.LUT P4, RZ, R91, 0x1, RZ, 0xc0, !PT ;
        /*1090*/                   LDGSTS.E.BYPASS.128 [R171+0x1000], desc[UR18][R52.64], P3 ;
        /*10a0*/                   ISETP.NE.U32.AND P3, PT, R83, RZ, PT ;
        /*10b0*/                   SEL R84, RZ, 0x10, !P6 ;
        /*10c0*/                   LDGSTS.E.BYPASS.128 [R171+0x2000], desc[UR18][R44.64], P1 ;
        /*10d0*/                   LOP3.LUT P6, RZ, R98, 0x1, RZ, 0xc0, !PT ;
        /*10e0*/                   SEL R48, RZ, 0x10, !P4 ;
        /*10f0*/                   SEL R84, R84, RZ, !P2 ;
        /*1100*/                   LOP3.LUT P1, RZ, R27, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1110*/                   IMAD.WIDE.U32 R56, R25, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1120*/                   SEL R48, R48, RZ, !P2 ;
        /*1130*/                   SEL R27, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1140*/                   IMAD.WIDE.U32 R60, R25, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1150*/                   ISETP.NE.U32.AND P6, PT, R84, RZ, PT ;
        /*1160*/                   LDGSTS.E.BYPASS.128 [R171+0x3000], desc[UR18][R56.64], P3 ;
        /*1170*/                   SEL R49, RZ, 0x10, !P1 ;
        /*1180*/                   ISETP.NE.U32.AND P1, PT, R48, RZ, PT ;
        /*1190*/                   LDGSTS.E.BYPASS.128 [R171+0x4000], desc[UR18][R60.64], P5 ;
        /*11a0*/                   SEL R27, R27, RZ, !P2 ;
        /*11b0*/                   LOP3.LUT P5, RZ, R85, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*11c0*/                   IMAD.WIDE.U32 R68, R25, 0x2, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*11d0*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*11e0*/                   SEL R27, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*11f0*/                   IMAD.WIDE.U32 R72, R25, 0x2, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1200*/                   LOP3.LUT P5, RZ, R92, 0x1, RZ, 0xc0, !PT ;
        /*1210*/                   LDGSTS.E.BYPASS.128 [R171+0x5000], desc[UR18][R68.64], P6 ;
        /*1220*/                   SEL R27, R27, RZ, !P2 ;
        /*1230*/                   SEL R44, RZ, 0x10, !P5 ;
        /*1240*/                   LDGSTS.E.BYPASS.128 [R171+0x6000], desc[UR18][R72.64], P1 ;
        /*1250*/                   LOP3.LUT P1, RZ, R99, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1260*/                   IMAD.WIDE.U32 R64, R25, 0x2, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1270*/                   SEL R49, R49, RZ, !P2 ;
        /*1280*/                   LOP3.LUT P6, RZ, R78, 0x1, RZ, 0xc0, !PT ;
        /*1290*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
        /*12a0*/                   LDGSTS.E.BYPASS.128 [R171+0x7000], desc[UR18][R64.64], P4 ;
        /*12b0*/                   SEL R44, R44, RZ, !P2 ;
        /*12c0*/                   SEL R27, RZ, 0x10, !P1 ;
        /*12d0*/                   ISETP.NE.U32.AND P3, PT, R49, RZ, PT ;
        /*12e0*/                   SEL R45, RZ, 0x10, !P6 ;
        /*12f0*/                   LOP3.LUT P4, RZ, R79, 0x1, RZ, 0xc0, !PT ;
        /*1300*/                   ISETP.NE.U32.AND P6, PT, R44, RZ, PT ;
        /*1310*/                   SEL R27, R27, RZ, !P2 ;
        /*1320*/                   LOP3.LUT P1, RZ, R86, 0x1, RZ, 0xc0, !PT ;
        /*1330*/                   SEL R44, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1340*/                   IMAD.WIDE.U32 R50, R25, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1350*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*1360*/                   IADD3 R170, PT, PT, R170, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1370*/                   IMAD.WIDE.U32 R54, R25, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1380*/                   SEL R27, RZ, 0x10, !P1 ;
        /*1390*/                   SEL R45, R45, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*13a0*/                   IMAD.WIDE.U32 R46, R25, 0x2, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*13b0*/                   SEL R27, R27, RZ, !P2 ;
        /*13c0*/                   LDGSTS.E.BYPASS.128 [R170], desc[UR18][R50.64], P3 ;
        /*13d0*/                   ISETP.NE.U32.AND P3, PT, R45, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*13e0*/                   IMAD.WIDE.U32 R58, R25, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*13f0*/                   LDGSTS.E.BYPASS.128 [R170+0x1000], desc[UR18][R54.64], P5 ;
        /*1400*/                   LOP3.LUT P5, RZ, R93, 0x1, RZ, 0xc0, !PT ;
        /*1410*/                   LDGSTS.E.BYPASS.128 [R170+0x2000], desc[UR18][R46.64], P6 ;
        /*1420*/                   ISETP.NE.U32.AND P6, PT, R27, RZ, PT ;
        /*1430*/                   SEL R27, RZ, 0x10, !P5 ;
        /*1440*/                   LDGSTS.E.BYPASS.128 [R170+0x3000], desc[UR18][R58.64], P4 ;
        /*1450*/                   SEL R44, R44, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1460*/                   IMAD.WIDE.U32 R62, R25, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1470*/                   LOP3.LUT P4, RZ, R100, 0x1, RZ, 0xc0, !PT ;
        /*1480*/                   SEL R27, R27, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1490*/                   IMAD.WIDE.U32 R70, R25, 0x2, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*14a0*/                   ISETP.NE.U32.AND P1, PT, R44, RZ, PT ;
        /*14b0*/                   LDGSTS.E.BYPASS.128 [R170+0x4000], desc[UR18][R62.64], P3 ;
        /*14c0*/                   SEL R44, RZ, 0x10, !P4 ;
        /*14d0*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*14e0*/                   LDGSTS.E.BYPASS.128 [R170+0x5000], desc[UR18][R70.64], P6 ;
        /*14f0*/                   LOP3.LUT P3, RZ, R87, 0x1, RZ, 0xc0, !PT ;
        /*1500*/                   SEL R44, R44, RZ, !P2 ;
        /*1510*/                   LOP3.LUT P6, RZ, R94, 0x1, RZ, 0xc0, !PT ;
        /*1520*/                   SEL R27, RZ, 0x10, !P3 ;
        /*1530*/                   ISETP.NE.U32.AND P3, PT, R44, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1540*/                   IMAD.WIDE.U32 R74, R25, 0x2, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1550*/                   SEL R44, RZ, 0x10, !P6 ;
        /*1560*/                   LOP3.LUT P5, RZ, R80, 0x1, RZ, 0xc0, !PT ;
        /*1570*/                   SEL R27, R27, RZ, !P2 ;
        /*1580*/                   LDGSTS.E.BYPASS.128 [R170+0x6000], desc[UR18][R74.64], P4 ;
        /*1590*/                   SEL R44, R44, RZ, !P2 ;
        /*15a0*/                   SEL R45, RZ, 0x10, !P5 ;
        /*15b0*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*15c0*/                   ISETP.NE.U32.AND P5, PT, R44, RZ, PT ;
        /*15d0*/                   LOP3.LUT P6, RZ, R101, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*15e0*/                   IMAD.WIDE.U32 R66, R25, 0x2, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*15f0*/                   IADD3 R169, PT, PT, R169, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1600*/                   SEL R27, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1610*/                   IMAD.WIDE.U32 R40, R25.reuse, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1620*/                   LDGSTS.E.BYPASS.128 [R170+0x7000], desc[UR18][R66.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1630*/                   IMAD.WIDE.U32 R36, R25, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1640*/                   SEL R27, R27, RZ, !P2 ;
        /*1650*/                   LDGSTS.E.BYPASS.128 [R169], desc[UR18][R40.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1660*/                   IMAD.WIDE.U32 R32, R25, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1670*/                   LOP3.LUT P1, RZ, R88, 0x1, RZ, 0xc0, !PT ;
        /*1680*/                   LDGSTS.E.BYPASS.128 [R169+0x1000], desc[UR18][R36.64], P4 ;
        /*1690*/                   ISETP.NE.U32.AND P3, PT, R27, RZ, PT ;
        /*16a0*/                   LDGSTS.E.BYPASS.128 [R169+0x2000], desc[UR18][R32.64], P5 ;
        /*16b0*/                   LOP3.LUT P5, RZ, R95, 0x1, RZ, 0xc0, !PT ;
        /*16c0*/                   SEL R27, RZ, 0x10, !P1 ;
        /*16d0*/                   SEL R44, RZ, 0x10, !P5 ;
        /*16e0*/                   LOP3.LUT P1, RZ, R102, 0x1, RZ, 0xc0, !PT ;
        /*16f0*/                   SEL R45, R45, RZ, !P2 ;
        /*1700*/                   SEL R27, R27, RZ, !P2 ;
        /*1710*/                   LOP3.LUT P4, RZ, R81, 0x1, RZ, 0xc0, !PT ;
        /*1720*/                   SEL R44, R44, RZ, !P2 ;
        /*1730*/                   SEL R40, RZ, 0x10, !P1 ;
        /*1740*/                   ISETP.NE.U32.AND P6, PT, R45, RZ, PT ;
        /*1750*/                   ISETP.NE.U32.AND P1, PT, R27, RZ, PT ;
        /*1760*/                   SEL R27, RZ, 0x10, !P4 ;
        /*1770*/                   ISETP.NE.U32.AND P4, PT, R44, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1780*/                   IMAD.WIDE.U32 R28, R25.reuse, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1790*/                   LOP3.LUT P5, RZ, R82, 0x1, RZ, 0xc0, !PT ;
        /*17a0*/                   SEL R40, R40, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*17b0*/                   IMAD.WIDE.U32 R16, R25, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*17c0*/                   SEL R27, R27, RZ, !P2 ;
        /*17d0*/                   LDGSTS.E.BYPASS.128 [R169+0x3000], desc[UR18][R28.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*17e0*/                   IMAD.WIDE.U32 R12, R25.reuse, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*17f0*/                   ISETP.NE.U32.AND P3, PT, R40, RZ, PT ;
        /*1800*/                   LDGSTS.E.BYPASS.128 [R169+0x4000], desc[UR18][R16.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1810*/                   IMAD.WIDE.U32 R8, R25, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1820*/                   SEL R32, RZ, 0x10, !P5 ;
        /*1830*/                   LDGSTS.E.BYPASS.128 [R169+0x5000], desc[UR18][R12.64], P1 ;
        /*1840*/                   ISETP.NE.U32.AND P5, PT, R27, RZ, PT ;
        /*1850*/                   LOP3.LUT P6, RZ, R89, 0x1, RZ, 0xc0, !PT ;
        /*1860*/                   LDGSTS.E.BYPASS.128 [R169+0x6000], desc[UR18][R8.64], P4 ;
        /*1870*/                   LOP3.LUT P4, RZ, R96, 0x1, RZ, 0xc0, !PT ;
        /*1880*/                   SEL R27, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1890*/                   IMAD.WIDE.U32 R4, R25, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*18a0*/                   SEL R16, RZ, 0x10, !P4 ;
        /*18b0*/                   LOP3.LUT P6, RZ, R103, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*18c0*/                   IMAD.WIDE.U32 R42, R25, 0x2, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*18d0*/                   IADD3 R168, PT, PT, R168, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*18e0*/                   LDGSTS.E.BYPASS.128 [R169+0x7000], desc[UR18][R4.64], P3 ;
        /*18f0*/                   SEL R27, R27, RZ, !P2 ;
        /*1900*/                   SEL R16, R16, RZ, !P2 ;
        /*1910*/                   LDGSTS.E.BYPASS.128 [R168], desc[UR18][R42.64], P5 ;
        /*1920*/                   LOP3.LUT P4, RZ, R90, 0x1, RZ, 0xc0, !PT ;
        /*1930*/                   SEL R8, RZ, 0x10, !P6 ;
        /*1940*/                   ISETP.NE.U32.AND P3, PT, R27, RZ, PT ;
        /*1950*/                   ISETP.NE.U32.AND P5, PT, R16, RZ, PT ;
        /*1960*/                   LOP3.LUT P6, RZ, R97, 0x1, RZ, 0xc0, !PT ;
        /*1970*/                   SEL R8, R8, RZ, !P2 ;
        /*1980*/                   SEL R4, RZ, 0x10, !P4 ;
        /*1990*/                   LOP3.LUT P4, RZ, R104, 0x1, RZ, 0xc0, !PT ;
        /*19a0*/                   SEL R5, RZ, 0x10, !P6 ;
        /*19b0*/                   ISETP.NE.U32.AND P6, PT, R8, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*19c0*/                   IMAD.WIDE.U32 R38, R25, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*19d0*/                   SEL R8, RZ, 0x10, !P4 ;
        /*19e0*/                   SEL R32, R32, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*19f0*/                   IMAD.WIDE.U32 R34, R25, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a00*/                   SEL R4, R4, RZ, !P2 ;
        /*1a10*/                   LDGSTS.E.BYPASS.128 [R168+0x1000], desc[UR18][R38.64], P3 ;
        /*1a20*/                   SEL R5, R5, RZ, !P2 ;
        /*1a30*/                   SEL R8, R8, RZ, !P2 ;
        /*1a40*/                   LDGSTS.E.BYPASS.128 [R168+0x2000], desc[UR18][R34.64], P5 ;
        /*1a50*/                   ISETP.NE.U32.AND P1, PT, R32, RZ, PT ;
        /*1a60*/                   ISETP.NE.U32.AND P4, PT, R4, RZ, PT ;
        /*1a70*/                   ISETP.NE.U32.AND P3, PT, R5, RZ, PT ;
        /*1a80*/                   ISETP.NE.U32.AND P5, PT, R8, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a90*/                   IMAD.WIDE.U32 R30, R25, 0x2, R30 ;
        /*1aa0*/                   IMAD.WIDE.U32 R18, R25.reuse, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1ab0*/                   LDGSTS.E.BYPASS.128 [R168+0x3000], desc[UR18][R30.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1ac0*/                   IMAD.WIDE.U32 R14, R25.reuse, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1ad0*/                   LDGSTS.E.BYPASS.128 [R168+0x4000], desc[UR18][R18.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1ae0*/                   IMAD.WIDE.U32 R10, R25.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1af0*/                   LDGSTS.E.BYPASS.128 [R168+0x5000], desc[UR18][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1b00*/                   IMAD.WIDE.U32 R6, R25, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1b10*/                   LDGSTS.E.BYPASS.128 [R168+0x6000], desc[UR18][R10.64], P3 ;
        /*1b20*/                   LDGSTS.E.BYPASS.128 [R168+0x7000], desc[UR18][R6.64], P5 ;
        /*1b30*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1b40*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1b50*/                   STS.U8 [R23+0x11000], R0 ;
        /*1b60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1b70*/                   LDS.U8 R4, [UR23+0x11000] ;
        /*1b80*/                   LDS.U8 R5, [UR23+0x11001] ;
        /*1b90*/                   LDS.U8 R27, [UR23+0x11004] ;
        /*1ba0*/                   LDS.U8 R78, [UR23+0x11005] ;
        /*1bb0*/                   LDS.U8 R79, [UR23+0x11008] ;
        /*1bc0*/                   LDS.U8 R80, [UR23+0x11009] ;
        /*1bd0*/                   LDS.U8 R81, [UR23+0x1100c] ;
        /*1be0*/                   LDS.U8 R82, [UR23+0x1100d] ;
        /*1bf0*/                   LDS.U8 R6, [UR23+0x11010] ;
        /*1c00*/                   LDS.U8 R83, [UR23+0x11011] ;
        /*1c10*/                   LDS.U8 R84, [UR23+0x11014] ;
        /*1c20*/                   LDS.U8 R85, [UR23+0x11015] ;
        /*1c30*/                   LDS.U8 R86, [UR23+0x11018] ;
        /*1c40*/                   LDS.U8 R87, [UR23+0x11019] ;
        /*1c50*/                   LDS.U8 R7, [UR23+0x11020] ;
        /*1c60*/                   LDS.U8 R88, [UR23+0x1101c] ;
        /*1c70*/                   LDS.U8 R89, [UR23+0x1101d] ;
        /*1c80*/                   LDS.U8 R90, [UR23+0x11021] ;
        /*1c90*/                   LDS.U8 R91, [UR23+0x11024] ;
        /*1ca0*/                   LDS.U8 R92, [UR23+0x11025] ;
        /*1cb0*/                   LDS.U8 R93, [UR23+0x11028] ;
        /*1cc0*/                   LDS.U8 R94, [UR23+0x11029] ;
        /*1cd0*/                   LDS.U8 R95, [UR23+0x1102c] ;
        /*1ce0*/                   LDS.U8 R96, [UR23+0x1102d] ;
        /*1cf0*/                   LDS.U8 R8, [UR23+0x11030] ;
        /*1d00*/                   LDS.U8 R97, [UR23+0x11031] ;
        /*1d10*/                   LDS.U8 R98, [UR23+0x11034] ;
        /*1d20*/                   LDS.U8 R99, [UR23+0x11035] ;
        /*1d30*/                   LDS.U8 R100, [UR23+0x11038] ;
        /*1d40*/                   LDS.U8 R101, [UR23+0x11039] ;
        /*1d50*/                   LDS.U8 R102, [UR23+0x1103c] ;
        /*1d60*/                   LDS.U8 R103, [UR23+0x1103d] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1d80*/                   STS.64 [R22+0x11000], R76 ;
        /*1d90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1da0*/                   LOP3.LUT P1, RZ, R4, 0x1, RZ, 0xc0, !PT ;
        /*1db0*/                   SEL R0, RZ, 0x10, !P1 ;
        /*1dc0*/                   LOP3.LUT P1, RZ, R5, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1dd0*/                   LDS.128 R52, [UR25+0x11000] ;
        /*1de0*/                   LDS.128 R48, [UR25+0x11020] ;
        /*1df0*/                   LDS.128 R44, [UR25+0x11080] ;
        /*1e00*/                   LDS.128 R56, [UR25+0x110a0] ;
        /*1e10*/                   LDS.128 R60, [UR25+0x11100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e20*/                   SEL R0, R0, RZ, !P2 ;
        /*1e30*/                   SEL R4, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1e40*/                   LDS.128 R68, [UR25+0x11120] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e50*/                   LOP3.LUT P1, RZ, R6, 0x1, RZ, 0xc0, !PT ;
        /*1e60*/                   LOP3.LUT P4, RZ, R7, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1e70*/                   LDS.128 R72, [UR25+0x11180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e80*/                   ISETP.NE.U32.AND P3, PT, R0, RZ, PT ;
        /*1e90*/                   SEL R5, R4, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ea0*/                   LDS.128 R64, [UR25+0x111a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1eb0*/                   SEL R0, RZ, 0x10, !P1 ;
        /*1ec0*/                   SEL R4, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ed0*/                   LDS.128 R40, [UR25+0x11010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1ee0*/                   SEL R0, R0, RZ, !P2 ;
        /*1ef0*/                   SEL R4, R4, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f00*/                   LDS.128 R36, [UR25+0x11030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f10*/                   ISETP.NE.U32.AND P4, PT, R0, RZ, PT ;
        /*1f20*/                   ISETP.NE.U32.AND P1, PT, R4, RZ, PT ;
        /*1f30*/                   LOP3.LUT P6, RZ, R8, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f40*/                   IMAD.WIDE.U32 R52, R25, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f50*/                   ISETP.NE.U32.AND P5, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f60*/                   LDS.128 R32, [UR25+0x11090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f70*/                   SEL R0, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f80*/                   IMAD.WIDE.U32 R48, R25, 0x2, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f90*/                   LOP3.LUT P6, RZ, R83, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1fa0*/                   LDS.128 R28, [UR25+0x110b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1fb0*/                   SEL R0, R0, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1fc0*/                   IMAD.WIDE.U32 R44, R25, 0x2, R44 ;
        /*1fd0*/                   LDS.128 R16, [UR25+0x11110] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1fe0*/                   SEL R76, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ff0*/                   LDS.128 R12, [UR25+0x11130] ;
        /*2000*/                   LDS.128 R8, [UR25+0x11190] ;
        /*2010*/                   LDS.128 R4, [UR25+0x111b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2020*/                   ISETP.NE.U32.AND P6, PT, R0, RZ, PT ;
        /*2030*/              @!PT LDS RZ, [RZ] ;
        /*2040*/              @!PT LDS RZ, [RZ] ;
        /*2050*/              @!PT LDS RZ, [RZ] ;
        /*2060*/                   LDGSTS.E.BYPASS.128 [R171+0x8000], desc[UR18][R52.64], P3 ;
        /*2070*/                   LOP3.LUT P3, RZ, R90, 0x1, RZ, 0xc0, !PT ;
        /*2080*/                   LDGSTS.E.BYPASS.128 [R171+0x9000], desc[UR18][R48.64], P4 ;
        /*2090*/                   SEL R0, RZ, 0x10, !P3 ;
        /*20a0*/                   LDGSTS.E.BYPASS.128 [R171+0xa000], desc[UR18][R44.64], P1 ;
        /*20b0*/                   LOP3.LUT P1, RZ, R97, 0x1, RZ, 0xc0, !PT ;
        /*20c0*/                   LOP3.LUT P3, RZ, R27, 0x1, RZ, 0xc0, !PT ;
        /*20d0*/                   SEL R76, R76, RZ, !P2 ;
        /*20e0*/                   SEL R27, RZ, 0x10, !P1 ;
        /*20f0*/                   SEL R0, R0, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2100*/                   IMAD.WIDE.U32 R56, R25, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2110*/                   ISETP.NE.U32.AND P1, PT, R76, RZ, PT ;
        /*2120*/                   SEL R27, R27, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2130*/                   IMAD.WIDE.U32 R60, R25, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2140*/                   ISETP.NE.U32.AND P4, PT, R0, RZ, PT ;
        /*2150*/                   LDGSTS.E.BYPASS.128 [R171+0xb000], desc[UR18][R56.64], P6 ;
        /*2160*/                   SEL R48, RZ, 0x10, !P3 ;
        /*2170*/                   ISETP.NE.U32.AND P3, PT, R27, RZ, PT ;
        /*2180*/                   LDGSTS.E.BYPASS.128 [R171+0xc000], desc[UR18][R60.64], P5 ;
        /*2190*/                   LOP3.LUT P5, RZ, R84, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*21a0*/                   IMAD.WIDE.U32 R68, R25, 0x2, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*21b0*/                   SEL R0, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*21c0*/                   IMAD.WIDE.U32 R72, R25, 0x2, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*21d0*/                   LDGSTS.E.BYPASS.128 [R171+0xd000], desc[UR18][R68.64], P1 ;
        /*21e0*/                   LOP3.LUT P5, RZ, R91, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*21f0*/                   IMAD.WIDE.U32 R64, R25, 0x2, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2200*/                   LDGSTS.E.BYPASS.128 [R171+0xe000], desc[UR18][R72.64], P4 ;
        /*2210*/                   SEL R0, R0, RZ, !P2 ;
        /*2220*/                   LOP3.LUT P4, RZ, R98, 0x1, RZ, 0xc0, !PT ;
        /*2230*/                   LDGSTS.E.BYPASS.128 [R171+0xf000], desc[UR18][R64.64], P3 ;
        /*2240*/                   SEL R27, RZ, 0x10, !P5 ;
        /*2250*/                   SEL R48, R48, RZ, !P2 ;
        /*2260*/                   ISETP.NE.U32.AND P3, PT, R0, RZ, PT ;
        /*2270*/                   SEL R0, RZ, 0x10, !P4 ;
        /*2280*/                   SEL R27, R27, RZ, !P2 ;
        /*2290*/                   ISETP.NE.U32.AND P6, PT, R48, RZ, PT ;
        /*22a0*/                   LOP3.LUT P1, RZ, R78, 0x1, RZ, 0xc0, !PT ;
        /*22b0*/                   SEL R0, R0, RZ, !P2 ;
        /*22c0*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*22d0*/                   SEL R44, RZ, 0x10, !P1 ;
        /*22e0*/                   LOP3.LUT P5, RZ, R85, 0x1, RZ, 0xc0, !PT ;
        /*22f0*/                   ISETP.NE.U32.AND P1, PT, R0, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2300*/                   IMAD.WIDE.U32 R54, R25, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2310*/                   SEL R0, RZ, 0x10, !P5 ;
        /*2320*/                   SEL R44, R44, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2330*/                   IMAD.WIDE.U32 R50, R25.reuse, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2340*/                   LDGSTS.E.BYPASS.128 [R170+0x8000], desc[UR18][R54.64], P6 ;
        /*2350*/                   SEL R0, R0, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2360*/                   IMAD.WIDE.U32 R46, R25.reuse, 0x2, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2370*/                   ISETP.NE.U32.AND P6, PT, R44, RZ, PT ;
        /*2380*/                   LDGSTS.E.BYPASS.128 [R170+0x9000], desc[UR18][R50.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2390*/                   IMAD.WIDE.U32 R58, R25, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*23a0*/                   LOP3.LUT P5, RZ, R92, 0x1, RZ, 0xc0, !PT ;
        /*23b0*/                   LDGSTS.E.BYPASS.128 [R170+0xa000], desc[UR18][R46.64], P4 ;
        /*23c0*/                   ISETP.NE.U32.AND P4, PT, R0, RZ, PT ;
        /*23d0*/                   SEL R0, RZ, 0x10, !P5 ;
        /*23e0*/                   LDGSTS.E.BYPASS.128 [R170+0xb000], desc[UR18][R58.64], P1 ;
        /*23f0*/                   LOP3.LUT P1, RZ, R99, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2400*/                   IMAD.WIDE.U32 R62, R25.reuse, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2410*/                   SEL R0, R0, RZ, !P2 ;
        /*2420*/                   SEL R27, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2430*/                   IMAD.WIDE.U32 R70, R25, 0x2, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2440*/                   LOP3.LUT P3, RZ, R79, 0x1, RZ, 0xc0, !PT ;
        /*2450*/                   LDGSTS.E.BYPASS.128 [R170+0xc000], desc[UR18][R62.64], P6 ;
        /*2460*/                   ISETP.NE.U32.AND P1, PT, R0, RZ, PT ;
        /*2470*/                   SEL R27, R27, RZ, !P2 ;
        /*2480*/                   LDGSTS.E.BYPASS.128 [R170+0xd000], desc[UR18][R70.64], P4 ;
        /*2490*/                   LOP3.LUT P6, RZ, R86, 0x1, RZ, 0xc0, !PT ;
        /*24a0*/                   SEL R0, RZ, 0x10, !P3 ;
        /*24b0*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*24c0*/                   SEL R44, RZ, 0x10, !P6 ;
        /*24d0*/                   SEL R0, R0, RZ, !P2 ;
        /*24e0*/                   LOP3.LUT P3, RZ, R93, 0x1, RZ, 0xc0, !PT ;
        /*24f0*/                   LOP3.LUT P5, RZ, R80, 0x1, RZ, 0xc0, !PT ;
        /*2500*/                   SEL R44, R44, RZ, !P2 ;
        /*2510*/                   ISETP.NE.U32.AND P6, PT, R0, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2520*/                   IMAD.WIDE.U32 R74, R25.reuse, 0x2, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2530*/                   SEL R0, RZ, 0x10, !P3 ;
        /*2540*/                   SEL R27, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2550*/                   IMAD.WIDE.U32 R66, R25, 0x2, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2560*/                   ISETP.NE.U32.AND P5, PT, R44, RZ, PT ;
        /*2570*/                   LDGSTS.E.BYPASS.128 [R170+0xe000], desc[UR18][R74.64], P1 ;
        /*2580*/                   SEL R0, R0, RZ, !P2 ;
        /*2590*/                   LOP3.LUT P3, RZ, R100, 0x1, RZ, 0xc0, !PT ;
        /*25a0*/                   LDGSTS.E.BYPASS.128 [R170+0xf000], desc[UR18][R66.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*25b0*/                   IMAD.WIDE.U32 R40, R25.reuse, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25c0*/                   ISETP.NE.U32.AND P4, PT, R0, RZ, PT ;
        /*25d0*/                   SEL R0, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*25e0*/                   IMAD.WIDE.U32 R36, R25, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25f0*/                   LDGSTS.E.BYPASS.128 [R169+0x8000], desc[UR18][R40.64], P6 ;
        /*2600*/                   LOP3.LUT P6, RZ, R87, 0x1, RZ, 0xc0, !PT ;
        /*2610*/                   SEL R0, R0, RZ, !P2 ;
        /*2620*/                   LDGSTS.E.BYPASS.128 [R169+0x9000], desc[UR18][R36.64], P5 ;
        /*2630*/                   ISETP.NE.U32.AND P5, PT, R0, RZ, PT ;
        /*2640*/                   SEL R0, RZ, 0x10, !P6 ;
        /*2650*/                   SEL R27, R27, RZ, !P2 ;
        /*2660*/                   LOP3.LUT P3, RZ, R94, 0x1, RZ, 0xc0, !PT ;
        /*2670*/                   LOP3.LUT P6, RZ, R81, 0x1, RZ, 0xc0, !PT ;
        /*2680*/                   SEL R0, R0, RZ, !P2 ;
        /*2690*/                   ISETP.NE.U32.AND P1, PT, R27, RZ, PT ;
        /*26a0*/                   SEL R27, RZ, 0x10, !P3 ;
        /*26b0*/                   SEL R40, RZ, 0x10, !P6 ;
        /*26c0*/                   LOP3.LUT P3, RZ, R101, 0x1, RZ, 0xc0, !PT ;
        /*26d0*/                   ISETP.NE.U32.AND P6, PT, R0, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*26e0*/                   IMAD.WIDE.U32 R32, R25, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*26f0*/                   SEL R0, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2700*/                   IMAD.WIDE.U32 R28, R25, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2710*/                   LDGSTS.E.BYPASS.128 [R169+0xa000], desc[UR18][R32.64], P4 ;
        /*2720*/                   SEL R27, R27, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2730*/                   IMAD.WIDE.U32 R16, R25.reuse, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2740*/                   LDGSTS.E.BYPASS.128 [R169+0xb000], desc[UR18][R28.64], P5 ;
        /*2750*/                   SEL R0, R0, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2760*/                   IMAD.WIDE.U32 R12, R25, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2770*/                   LOP3.LUT P5, RZ, R82, 0x1, RZ, 0xc0, !PT ;
        /*2780*/                   LDGSTS.E.BYPASS.128 [R169+0xc000], desc[UR18][R16.64], P1 ;
        /*2790*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*27a0*/                   ISETP.NE.U32.AND P1, PT, R0, RZ, PT ;
        /*27b0*/                   LDGSTS.E.BYPASS.128 [R169+0xd000], desc[UR18][R12.64], P6 ;
        /*27c0*/                   SEL R40, R40, RZ, !P2 ;
        /*27d0*/                   SEL R0, RZ, 0x10, !P5 ;
        /*27e0*/                   LOP3.LUT P6, RZ, R88, 0x1, RZ, 0xc0, !PT ;
        /*27f0*/                   ISETP.NE.U32.AND P3, PT, R40, RZ, PT ;
        /*2800*/                   SEL R27, R0, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2810*/                   IMAD.WIDE.U32 R8, R25, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2820*/                   SEL R0, RZ, 0x10, !P6 ;
        /*2830*/                   LOP3.LUT P5, RZ, R95, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2840*/                   IMAD.WIDE.U32 R4, R25, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2850*/                   SEL R0, R0, RZ, !P2 ;
        /*2860*/                   LDGSTS.E.BYPASS.128 [R169+0xe000], desc[UR18][R8.64], P4 ;
        /*2870*/                   LOP3.LUT P6, RZ, R89, 0x1, RZ, 0xc0, !PT ;
        /*2880*/                   SEL R16, RZ, 0x10, !P5 ;
        /*2890*/                   LDGSTS.E.BYPASS.128 [R169+0xf000], desc[UR18][R4.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*28a0*/                   IMAD.WIDE.U32 R42, R25, 0x2, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*28b0*/                   ISETP.NE.U32.AND P1, PT, R0, RZ, PT ;
        /*28c0*/                   SEL R16, R16, RZ, !P2 ;
        /*28d0*/                   SEL R0, RZ, 0x10, !P6 ;
        /*28e0*/                   LDGSTS.E.BYPASS.128 [R168+0x8000], desc[UR18][R42.64], P3 ;
        /*28f0*/                   LOP3.LUT P5, RZ, R102, 0x1, RZ, 0xc0, !PT ;
        /*2900*/                   ISETP.NE.U32.AND P3, PT, R16, RZ, PT ;
        /*2910*/                   SEL R8, R0, RZ, !P2 ;
        /*2920*/                   LOP3.LUT P6, RZ, R96, 0x1, RZ, 0xc0, !PT ;
        /*2930*/                   SEL R0, RZ, 0x10, !P5 ;
        /*2940*/                   LOP3.LUT P5, RZ, R103, 0x1, RZ, 0xc0, !PT ;
        /*2950*/                   SEL R4, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2960*/                   IMAD.WIDE.U32 R38, R25.reuse, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2970*/                   SEL R0, R0, RZ, !P2 ;
        /*2980*/                   SEL R5, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2990*/                   IMAD.WIDE.U32 R34, R25, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*29a0*/                   SEL R4, R4, RZ, !P2 ;
        /*29b0*/                   LDGSTS.E.BYPASS.128 [R168+0x9000], desc[UR18][R38.64], P1 ;
        /*29c0*/                   ISETP.NE.U32.AND P5, PT, R0, RZ, PT ;
        /*29d0*/                   SEL R5, R5, RZ, !P2 ;
        /*29e0*/                   LDGSTS.E.BYPASS.128 [R168+0xa000], desc[UR18][R34.64], P3 ;
        /*29f0*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*2a00*/                   ISETP.NE.U32.AND P6, PT, R8, RZ, PT ;
        /*2a10*/                   ISETP.NE.U32.AND P1, PT, R4, RZ, PT ;
        /*2a20*/                   ISETP.NE.U32.AND P3, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a30*/                   IMAD.WIDE.U32 R30, R25, 0x2, R30 ;
        /*2a40*/                   IMAD.WIDE.U32 R18, R25.reuse, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a50*/                   LDGSTS.E.BYPASS.128 [R168+0xb000], desc[UR18][R30.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a60*/                   IMAD.WIDE.U32 R14, R25.reuse, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a70*/                   LDGSTS.E.BYPASS.128 [R168+0xc000], desc[UR18][R18.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a80*/                   IMAD.WIDE.U32 R10, R25.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a90*/                   LDGSTS.E.BYPASS.128 [R168+0xd000], desc[UR18][R14.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2aa0*/                   IMAD.WIDE.U32 R6, R25.reuse, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2ab0*/                   LDGSTS.E.BYPASS.128 [R168+0xe000], desc[UR18][R10.64], P1 ;
        /*2ac0*/                   LDGSTS.E.BYPASS.128 [R168+0xf000], desc[UR18][R6.64], P3 ;
        /*2ad0*/                   IMAD.SHL.U32 R0, R25, 0x2, RZ ;
        /*2ae0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2af0*/               @P2 BRA `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2b00*/                   LOP3.LUT R2, R2, 0x30, RZ, 0xc0, !PT ;
        /*2b10*/                   LDC R13, c[0x0][0x3d0] ;
        /*2b20*/                   LEA R7, R26, UR12, 0x5 ;
        /*2b30*/                   USHF.R.U32.HI UR27, URZ, 0x1, UR22 ;
        /*2b40*/                   LOP3.LUT R4, R20, 0x1c, RZ, 0xc0, !PT ;
        /*2b50*/                   IMAD.U32 R18, RZ, RZ, UR22 ;
        /*2b60*/                   IADD3 R5, PT, PT, R2, UR12, RZ ;
        /*2b70*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*2b80*/                   LOP3.LUT R12, R20, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2b90*/                   IMAD.IADD R2, R4, 0x1, R7 ;
        /*2ba0*/                   SHF.R.U32.HI R4, RZ, 0x2, R20.reuse ;
        /*2bb0*/                   IMAD R26, R26, 0x4, R5 ;
        /*2bc0*/                   SHF.R.U32.HI R5, RZ, 0x1, R20 ;
        /*2bd0*/                   USHF.R.S32.HI UR17, URZ, 0x1f, UR16 ;
        /*2be0*/                   LOP3.LUT R4, R4, 0x2, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2bf0*/                   UIADD3 UR6, UPT, UPT, UR5, 0x3f, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2c00*/                   LOP3.LUT R5, R5, 0x8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2c10*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1f528714 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2c20*/                   LOP3.LUT R6, R20, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2c30*/                   CS2R R56, SRZ ;
        /*2c40*/                   IADD3 R12, PT, PT, R3, 0x40, R12 ;
        /*2c50*/                   CS2R R58, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2c60*/                   IADD3 R8, PT, PT, R5, R26, R4 ;
        /*2c70*/                   IMAD.SHL.U32 R5, R6, 0x200, RZ ;
        /*2c80*/                   LOP3.LUT R3, R20, 0x18, RZ, 0xc0, !PT ;
        /*2c90*/                   IMAD.SHL.U32 R7, R6, 0x10, RZ ;
        /*2ca0*/                   FMUL R13, R13, 1.4426950216293334961 ;
        /*2cb0*/                   IMAD.SHL.U32 R6, R6, 0x80, RZ ;
        /*2cc0*/                   LOP3.LUT R176, R176, 0xfffffdff, RZ, 0xc0, !PT ;
        /*2cd0*/                   IMAD.SHL.U32 R10, R3, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2ce0*/                   CS2R R40, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2cf0*/                   IMAD.IADD R11, R5, 0x1, R7.reuse ;
        /*2d00*/                   R2UR UR22, R13 ;
        /*2d10*/                   IMAD.SHL.U32 R4, R3, 0x4, RZ ;
        /*2d20*/                   LOP3.LUT R5, R5, R7.reuse, R10, 0xf6, !PT ;
        /*2d30*/                   IMAD R14, R24, 0x200, R7 ;
        /*2d40*/                   LOP3.LUT R9, R7, R10.reuse, RZ, 0x3c, !PT ;
        /*2d50*/                   IMAD.IADD R8, R21, 0x1, R8 ;
        /*2d60*/                   LOP3.LUT R11, R11, R10, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2d70*/                   IMAD.MOV.U32 R13, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2d80*/                   LOP3.LUT R16, R6.reuse, R7, R10, 0xf6, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2d90*/                   CS2R R42, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2da0*/                   IADD3 R10, PT, PT, R6, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2db0*/                   CS2R R32, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2dc0*/                   LOP3.LUT R6, R7, UR27, R4, 0x96, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2dd0*/                   CS2R R34, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2de0*/                   LOP3.LUT R14, R14, UR27, RZ, 0x3c, !PT ;
        /*2df0*/                   IMAD.IADD R7, R9, 0x1, R10.reuse ;
        /*2e00*/               @P0 LOP3.LUT R176, R176, 0x200, RZ, 0xfc, !PT ;
        /*2e10*/                   IMAD.IADD R6, R6, 0x1, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2e20*/                   CS2R R36, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2e30*/                   IMAD R9, R18, 0x80, R11 ;
        /*2e40*/                   LOP3.LUT R11, R20.reuse, 0x3c, RZ, 0xc0, !PT ;
        /*2e50*/                   IMAD.SHL.U32 R10, R20, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2e60*/                   CS2R R38, SRZ ;
        /*2e70*/                   CS2R R44, SRZ ;
        /*2e80*/                   CS2R R46, SRZ ;
        /*2e90*/                   CS2R R52, SRZ ;
        /*2ea0*/                   CS2R R54, SRZ ;
        /*2eb0*/                   CS2R R60, SRZ ;
        /*2ec0*/                   CS2R R62, SRZ ;
        /*2ed0*/                   CS2R R68, SRZ ;
        /*2ee0*/                   CS2R R70, SRZ ;
        /*2ef0*/                   CS2R R76, SRZ ;
        /*2f00*/                   CS2R R78, SRZ ;
        /*2f10*/                   CS2R R84, SRZ ;
        /*2f20*/                   CS2R R86, SRZ ;
        /*2f30*/                   CS2R R92, SRZ ;
        /*2f40*/                   CS2R R94, SRZ ;
        /*2f50*/                   CS2R R108, SRZ ;
        /*2f60*/                   CS2R R110, SRZ ;
        /*2f70*/                   CS2R R124, SRZ ;
        /*2f80*/                   CS2R R126, SRZ ;
        /*2f90*/                   CS2R R140, SRZ ;
        /*2fa0*/                   CS2R R142, SRZ ;
        /*2fb0*/                   CS2R R148, SRZ ;
        /*2fc0*/                   CS2R R150, SRZ ;
        /*2fd0*/                   CS2R R152, SRZ ;
        /*2fe0*/                   CS2R R154, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*2ff0*/                   LOP3.LUT R15, R10, 0x30, RZ, 0xc0, !PT ;
        /*3000*/                   UIADD3 UR14, UPT, UPT, UR14, -0x1, URZ ;
        /*3010*/                   LOP3.LUT R16, R16, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3020*/                   UIADD3 UR15, UPT, UPT, -UR5, UR15, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3030*/                   LOP3.LUT R17, R5, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3040*/                   LDCU UR30, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3050*/                   LOP3.LUT R18, R14, 0x20, RZ, 0x3c, !PT ;
        /*3060*/                   LOP3.LUT R19, R14.reuse, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*3070*/                   LDCU UR31, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3080*/                   LOP3.LUT R20, R14, 0x60, RZ, 0x3c, !PT ;
        /*3090*/                   LOP3.LUT R21, R9, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*30a0*/                   LDCU UR38, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*30b0*/                   LDCU.64 UR34, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*30c0*/                   LDCU.64 UR36, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*30d0*/                   LDCU.64 UR32, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*30e0*/                   USHF.R.U32.HI UR6, URZ, 0x6, UR6 ;
        /*30f0*/                   USHF.L.U64.HI UR7, UR13, 0x1, UR7 ;
        /*3100*/                   USHF.L.U64.HI UR17, UR16, 0x1, UR17 ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3110*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3120*/                   LOP3.LUT P0, RZ, R176, 0x200, RZ, 0xc0, !PT ;
        /*3130*/                   SEL R49, RZ, 0x1, !P0 ;
        /*3140*/                   STS.U8 [R8+0x11000], R49 ;
        /*3150*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3160*/                   LDS.U8 R128, [R15+UR23+0x11000] ;
        /*3170*/                   LDS.U8 R31, [R15+UR23+0x11001] ;
        /*3180*/                   LDS.U8 R30, [R15+UR23+0x11004] ;
        /*3190*/                   LDS.U8 R29, [R15+UR23+0x11005] ;
        /*31a0*/                   LDS.U8 R27, [R15+UR23+0x11008] ;
        /*31b0*/                   LDS.U8 R26, [R15+UR23+0x11009] ;
        /*31c0*/                   LDS.U8 R25, [R15+UR23+0x1100c] ;
        /*31d0*/                   LDS.U8 R24, [R15+UR23+0x1100d] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*31e0*/                   DEPBAR.LE SB0, 0x0 ;
        /*31f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3200*/                   LOP3.LUT P6, RZ, R128, 0x1, RZ, 0xc0, !PT ;
        /*3210*/                   LOP3.LUT P0, RZ, R31, 0x1, RZ, 0xc0, !PT ;
        /*3220*/                   LOP3.LUT P1, RZ, R30, 0x1, RZ, 0xc0, !PT ;
        /*3230*/                   LOP3.LUT P2, RZ, R29, 0x1, RZ, 0xc0, !PT ;
        /*3240*/                   P2R R29, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3250*/                   LDSM.16.M88.4 R64, [R5+UR12+0x10000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3260*/                   LOP3.LUT P3, RZ, R26, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3270*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3280*/                   LOP3.LUT P4, RZ, R25, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3290*/                   LDSM.16.M88.4 R112, [R9+UR12] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*32a0*/                   LOP3.LUT P5, RZ, R24, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*32b0*/                   LDSM.16.M88.4 R72, [R9+UR12+0x4000] ;
        /*32c0*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*32d0*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10000] ;
	// Compute QK with tensor cores and update max, scale and exponentials for online softmax.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*32e0*/                   IMAD.MOV.U32 R88, RZ, RZ, R64.reuse ;
        /*32f0*/                   IMAD.MOV.U32 R89, RZ, RZ, R64 ;
        /*3300*/                   IMAD.MOV.U32 R90, RZ, RZ, R65.reuse ;
        /*3310*/                   IMAD.MOV.U32 R91, RZ, RZ, R65.reuse ;
        /*3320*/                   IMAD.MOV.U32 R96, RZ, RZ, R64.reuse ;
        /*3330*/                   IMAD.MOV.U32 R97, RZ, RZ, R64 ;
        /*3340*/                   IMAD.MOV.U32 R98, RZ, RZ, R65.reuse ;
        /*3350*/                   HMMA.16816.F32.BF16 R104, R88, R80, RZ ;
        /*3360*/                   IMAD.MOV.U32 R99, RZ, RZ, R65 ;
        /*3370*/                   IMAD.MOV.U32 R120, RZ, RZ, R66.reuse ;
        /*3380*/                   IMAD.MOV.U32 R121, RZ, RZ, R66 ;
        /*3390*/                   IMAD.MOV.U32 R122, RZ, RZ, R67.reuse ;
        /*33a0*/                   HMMA.16816.F32.BF16 R116, R88, R112, RZ ;
        /*33b0*/                   IMAD.MOV.U32 R123, RZ, RZ, R67 ;
        /*33c0*/                   HMMA.16816.F32.BF16 R88, R88, R72, RZ ;
        /*33d0*/                   IMAD.MOV.U32 R72, RZ, RZ, R66.reuse ;
        /*33e0*/                   IMAD.MOV.U32 R73, RZ, RZ, R66 ;
        /*33f0*/                   HMMA.16816.F32.BF16 R96, R96, R48, RZ ;
        /*3400*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3410*/                   LDSM.16.M88.4 R80, [R21+UR12+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3420*/                   HMMA.16816.F32.BF16 R88, R120, R74, R88 ;
        /*3430*/                   IMAD.MOV.U32 R74, RZ, RZ, R67 ;
        /*3440*/                   IMAD.MOV.U32 R75, RZ, RZ, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3450*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3460*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3470*/                   LDSM.16.M88.4 R112, [R21+UR12] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3480*/                   IMAD.MOV.U32 R120, RZ, RZ, R102.reuse ;
        /*3490*/                   IMAD.MOV.U32 R121, RZ, RZ, R102 ;
        /*34a0*/                   IMAD.MOV.U32 R122, RZ, RZ, R103 ;
        /*34b0*/                   HMMA.16816.F32.BF16 R96, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*34c0*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*34d0*/                   IMAD.MOV.U32 R72, RZ, RZ, R100.reuse ;
        /*34e0*/                   IMAD.MOV.U32 R73, RZ, RZ, R100 ;
        /*34f0*/                   IMAD.MOV.U32 R74, RZ, RZ, R101.reuse ;
        /*3500*/                   IMAD.MOV.U32 R75, RZ, RZ, R101 ;
        /*3510*/                   IMAD.MOV.U32 R123, RZ, RZ, R103 ;
        /*3520*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*3530*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*3540*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*3550*/                   HMMA.16816.F32.BF16 R104, R72.reuse, R80, R104 ;
        /*3560*/                   HMMA.16816.F32.BF16 R88, R72.reuse, R64, R88 ;
        /*3570*/                   HMMA.16816.F32.BF16 R116, R72.reuse, R112, R116 ;
        /*3580*/                   HMMA.16816.F32.BF16 R96, R72, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3590*/                   LDSM.16.M88.4 R72, [R5+UR12+0x10080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*35a0*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*35b0*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*35c0*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*35d0*/                   LDSM.16.M88.4 R64, [R9+UR12+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*35e0*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*35f0*/                   LDSM.16.M88.4 R112, [R9+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3600*/                   HMMA.16816.F32.BF16 R96, R100, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3610*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3620*/                   IMAD.MOV.U32 R100, RZ, RZ, R72 ;
        /*3630*/                   IMAD.MOV.U32 R101, RZ, RZ, R72 ;
        /*3640*/                   IMAD.MOV.U32 R102, RZ, RZ, R73.reuse ;
        /*3650*/                   IMAD.MOV.U32 R103, RZ, RZ, R73 ;
        /*3660*/                   IMAD.MOV.U32 R120, RZ, RZ, R74.reuse ;
        /*3670*/                   IMAD.MOV.U32 R121, RZ, RZ, R74 ;
        /*3680*/                   IMAD.MOV.U32 R122, RZ, RZ, R75.reuse ;
        /*3690*/                   HMMA.16816.F32.BF16 R104, R100, R80, R104 ;
        /*36a0*/                   IMAD.MOV.U32 R123, RZ, RZ, R75 ;
        /*36b0*/                   IMAD.MOV.U32 R72, RZ, RZ, R74.reuse ;
        /*36c0*/                   IMAD.MOV.U32 R73, RZ, RZ, R74 ;
        /*36d0*/                   IMAD.MOV.U32 R74, RZ, RZ, R75 ;
        /*36e0*/                   HMMA.16816.F32.BF16 R88, R100.reuse, R64, R88 ;
        /*36f0*/                   HMMA.16816.F32.BF16 R116, R100.reuse, R112, R116 ;
        /*3700*/                   HMMA.16816.F32.BF16 R96, R100, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3710*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3720*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3730*/                   LDSM.16.M88.4 R80, [R21+UR12+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3740*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3750*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3760*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3770*/                   LDSM.16.M88.4 R112, [R21+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3780*/                   HMMA.16816.F32.BF16 R96, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3790*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*37a0*/                   IMAD.MOV.U32 R72, RZ, RZ, R100 ;
        /*37b0*/                   IMAD.MOV.U32 R73, RZ, RZ, R100 ;
        /*37c0*/                   IMAD.MOV.U32 R74, RZ, RZ, R101.reuse ;
        /*37d0*/                   IMAD.MOV.U32 R75, RZ, RZ, R101 ;
        /*37e0*/                   IMAD.MOV.U32 R120, RZ, RZ, R102.reuse ;
        /*37f0*/                   IMAD.MOV.U32 R121, RZ, RZ, R102 ;
        /*3800*/                   IMAD.MOV.U32 R122, RZ, RZ, R103.reuse ;
        /*3810*/                   HMMA.16816.F32.BF16 R104, R72, R80, R104 ;
        /*3820*/                   IMAD.MOV.U32 R123, RZ, RZ, R103 ;
        /*3830*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*3840*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*3850*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*3860*/                   HMMA.16816.F32.BF16 R88, R72.reuse, R64, R88 ;
        /*3870*/                   HMMA.16816.F32.BF16 R116, R72.reuse, R112, R116 ;
        /*3880*/                   HMMA.16816.F32.BF16 R96, R72, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3890*/                   LDSM.16.M88.4 R72, [R5+UR12+0x10100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*38a0*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*38b0*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*38c0*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*38d0*/                   LDSM.16.M88.4 R64, [R9+UR12+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*38e0*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*38f0*/                   LDSM.16.M88.4 R112, [R9+UR12+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3900*/                   HMMA.16816.F32.BF16 R96, R100, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3910*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3920*/                   IMAD.MOV.U32 R100, RZ, RZ, R72 ;
        /*3930*/                   IMAD.MOV.U32 R101, RZ, RZ, R72 ;
        /*3940*/                   IMAD.MOV.U32 R102, RZ, RZ, R73.reuse ;
        /*3950*/                   IMAD.MOV.U32 R103, RZ, RZ, R73 ;
        /*3960*/                   IMAD.MOV.U32 R120, RZ, RZ, R74.reuse ;
        /*3970*/                   IMAD.MOV.U32 R121, RZ, RZ, R74 ;
        /*3980*/                   IMAD.MOV.U32 R122, RZ, RZ, R75.reuse ;
        /*3990*/                   HMMA.16816.F32.BF16 R104, R100, R80, R104 ;
        /*39a0*/                   IMAD.MOV.U32 R123, RZ, RZ, R75 ;
        /*39b0*/                   IMAD.MOV.U32 R72, RZ, RZ, R74.reuse ;
        /*39c0*/                   IMAD.MOV.U32 R73, RZ, RZ, R74 ;
        /*39d0*/                   IMAD.MOV.U32 R74, RZ, RZ, R75 ;
        /*39e0*/                   HMMA.16816.F32.BF16 R88, R100.reuse, R64, R88 ;
        /*39f0*/                   HMMA.16816.F32.BF16 R116, R100.reuse, R112, R116 ;
        /*3a00*/                   HMMA.16816.F32.BF16 R96, R100, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3a10*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a20*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a30*/                   LDSM.16.M88.4 R80, [R21+UR12+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a40*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a50*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a60*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a70*/                   LDSM.16.M88.4 R112, [R21+UR12+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a80*/                   HMMA.16816.F32.BF16 R96, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a90*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3aa0*/                   IMAD.MOV.U32 R72, RZ, RZ, R100 ;
        /*3ab0*/                   IMAD.MOV.U32 R73, RZ, RZ, R100 ;
        /*3ac0*/                   IMAD.MOV.U32 R74, RZ, RZ, R101.reuse ;
        /*3ad0*/                   IMAD.MOV.U32 R75, RZ, RZ, R101 ;
        /*3ae0*/                   IMAD.MOV.U32 R120, RZ, RZ, R102.reuse ;
        /*3af0*/                   IMAD.MOV.U32 R121, RZ, RZ, R102 ;
        /*3b00*/                   IMAD.MOV.U32 R122, RZ, RZ, R103.reuse ;
        /*3b10*/                   HMMA.16816.F32.BF16 R104, R72, R80, R104 ;
        /*3b20*/                   IMAD.MOV.U32 R123, RZ, RZ, R103 ;
        /*3b30*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*3b40*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*3b50*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*3b60*/                   HMMA.16816.F32.BF16 R88, R72.reuse, R64, R88 ;
        /*3b70*/                   HMMA.16816.F32.BF16 R116, R72.reuse, R112, R116 ;
        /*3b80*/                   HMMA.16816.F32.BF16 R96, R72, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3b90*/                   LDSM.16.M88.4 R72, [R5+UR12+0x10180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ba0*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3bb0*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3bc0*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3bd0*/                   LDSM.16.M88.4 R64, [R9+UR12+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3be0*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3bf0*/                   LDSM.16.M88.4 R112, [R9+UR12+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3c00*/                   HMMA.16816.F32.BF16 R96, R100, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3c10*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3c20*/                   IMAD.MOV.U32 R100, RZ, RZ, R72 ;
        /*3c30*/                   IMAD.MOV.U32 R101, RZ, RZ, R72 ;
        /*3c40*/                   IMAD.MOV.U32 R102, RZ, RZ, R73.reuse ;
        /*3c50*/                   IMAD.MOV.U32 R103, RZ, RZ, R73 ;
        /*3c60*/                   IMAD.MOV.U32 R120, RZ, RZ, R74.reuse ;
        /*3c70*/                   IMAD.MOV.U32 R121, RZ, RZ, R74 ;
        /*3c80*/                   IMAD.MOV.U32 R122, RZ, RZ, R75.reuse ;
        /*3c90*/                   HMMA.16816.F32.BF16 R104, R100, R80, R104 ;
        /*3ca0*/                   IMAD.MOV.U32 R123, RZ, RZ, R75 ;
        /*3cb0*/                   IMAD.MOV.U32 R80, RZ, RZ, R74.reuse ;
        /*3cc0*/                   IMAD.MOV.U32 R81, RZ, RZ, R74.reuse ;
        /*3cd0*/                   IMAD.MOV.U32 R72, RZ, RZ, R74.reuse ;
        /*3ce0*/                   HMMA.16816.F32.BF16 R88, R100, R64, R88 ;
        /*3cf0*/                   IMAD.MOV.U32 R73, RZ, RZ, R74 ;
        /*3d00*/                   IMAD.MOV.U32 R74, RZ, RZ, R75 ;
        /*3d10*/                   HMMA.16816.F32.BF16 R116, R100.reuse, R112, R116 ;
        /*3d20*/                   HMMA.16816.F32.BF16 R96, R100, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3d30*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d40*/                   HMMA.16816.F32.BF16 R104, R120, R82, R104 ;
        /*3d50*/                   IMAD.MOV.U32 R82, RZ, RZ, R75 ;
        /*3d60*/                   IMAD.MOV.U32 R83, RZ, RZ, R75 ;
        /*3d70*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d80*/                   LDSM.16.M88.4 R112, [R21+UR12+0x180] ;
        /*3d90*/                   LDSM.16.M88.4 R120, [R21+UR12+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3da0*/                   HMMA.16816.F32.BF16 R88, R80, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3db0*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3dc0*/                   HMMA.16816.F32.BF16 R72, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3dd0*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3de0*/                   IMAD.MOV.U32 R80, RZ, RZ, R100 ;
        /*3df0*/                   IMAD.MOV.U32 R81, RZ, RZ, R100 ;
        /*3e00*/                   IMAD.MOV.U32 R82, RZ, RZ, R101.reuse ;
        /*3e10*/                   IMAD.MOV.U32 R83, RZ, RZ, R101 ;
        /*3e20*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*3e30*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*3e40*/                   HMMA.16816.F32.BF16 R116, R80.reuse, R112, R116 ;
        /*3e50*/                   HMMA.16816.F32.BF16 R88, R80, R64, R88 ;
        /*3e60*/                   IMAD.MOV.U32 R64, RZ, RZ, R102.reuse ;
        /*3e70*/                   IMAD.MOV.U32 R65, RZ, RZ, R102 ;
        /*3e80*/                   HMMA.16816.F32.BF16 R72, R80.reuse, R48, R72 ;
        /*3e90*/                   HMMA.16816.F32.BF16 R104, R80, R120, R104 ;
        /*3ea0*/                   IMAD.MOV.U32 R80, RZ, RZ, R102.reuse ;
        /*3eb0*/                   IMAD.MOV.U32 R81, RZ, RZ, R102 ;
        /*3ec0*/                   IMAD.MOV.U32 R82, RZ, RZ, R103.reuse ;
        /*3ed0*/                   IMAD.MOV.U32 R83, RZ, RZ, R103.reuse ;
        /*3ee0*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*3ef0*/                   HMMA.16816.F32.BF16 R88, R80, R66, R88 ;
        /*3f00*/                   IMAD.MOV.U32 R66, RZ, RZ, R103.reuse ;
        /*3f10*/                   IMAD.MOV.U32 R67, RZ, RZ, R103 ;
        /*3f20*/                   HMMA.16816.F32.BF16 R116, R80, R114, R116 ;
        /*3f30*/                   HMMA.16816.F32.BF16 R72, R64, R50, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*3f40*/                   FMUL R88, R88, UR22 ;
        /*3f50*/                   FMUL R89, R89, UR22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3f60*/                   HMMA.16816.F32.BF16 R100, R100, R122, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3f70*/                   FSEL R24, R89, -1.00000002004087734272e+20, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*3f80*/                   FMUL R116, R116, UR22 ;
        /*3f90*/                   FMUL R117, R117, UR22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3fa0*/                   FSEL R88, R88, -1.00000002004087734272e+20, P0 ;
        /*3fb0*/                   FSEL R116, R116, -1.00000002004087734272e+20, P6 ;
        /*3fc0*/                   LOP3.LUT P6, RZ, R27, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*3fd0*/                   FMUL R72, R72, UR22 ;
        /*3fe0*/                   FMUL R73, R73, UR22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3ff0*/                   FSEL R48, R117, -1.00000002004087734272e+20, P1 ;
        /*4000*/                   FSEL R72, R72, -1.00000002004087734272e+20, P3 ;
        /*4010*/                   FSEL R26, R73, -1.00000002004087734272e+20, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4020*/                   FMUL R100, R100, UR22 ;
        /*4030*/                   FMUL R101, R101, UR22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4040*/                   FMNMX R25, R48, R116, !PT ;
        /*4050*/                   FMNMX R27, R26, R72, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4060*/                   FSEL R30, R101, -1.00000002004087734272e+20, P4 ;
        /*4070*/                   FSEL R100, R100, -1.00000002004087734272e+20, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4080*/                   FMNMX3 R27, R88, R24, R27, !PT ;
        /*4090*/                   FMNMX R50, R30, R100, !PT ;
        /*40a0*/                   FMNMX3 R25, R25, R50, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*40b0*/                   SHFL.BFLY PT, R50, R25, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*40c0*/                   FMNMX R50, R25, R50, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*40d0*/                   SHFL.BFLY PT, R27, R50, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*40e0*/                   FMNMX R64, R50, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*40f0*/                   STS [R11+UR12+0x11000], R64 ;
        /*4100*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*4110*/                   LDS R27, [R2+0x11000] ;
        /*4120*/                   SHFL.BFLY PT, R177, R27, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 247
        /*4130*/                   FMNMX3 R177, R28, R27, R177, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4140*/                   FADD R48, R48, -R177.reuse ;
        /*4150*/                   FADD R116, R116, -R177.reuse ;
        /*4160*/                   FADD R100, R100, -R177.reuse ;
        /*4170*/                   FADD R30, R30, -R177.reuse ;
        /*4180*/                   FADD R88, R88, -R177.reuse ;
        /*4190*/                   FADD R24, R24, -R177.reuse ;
        /*41a0*/                   FADD R26, R26, -R177.reuse ;
        /*41b0*/                   FADD R72, R72, -R177 ;
        /*41c0*/                   MUFU.EX2 R48, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*41d0*/                   FADD R178, -R177, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*41e0*/                   MUFU.EX2 R116, R116 ;
        /*41f0*/                   MUFU.EX2 R100, R100 ;
        /*4200*/                   MUFU.EX2 R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4210*/                   FSEL R166, R48, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4220*/                   MUFU.EX2 R88, R88 ;
        /*4230*/                   ISETP.NE.AND P1, PT, R29, RZ, PT ;
        /*4240*/                   MUFU.EX2 R24, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4250*/                   FSEL R167, R116, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4260*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4270*/                   FSEL R164, R100, RZ, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4280*/                   F2FP.BF16.F32.PACK_AB R48, R166, R167 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4290*/                   FSEL R165, R30, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*42a0*/                   MUFU.EX2 R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*42b0*/                   FSEL R163, R88, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*42c0*/                   MUFU.EX2 R72, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*42d0*/                   F2FP.BF16.F32.PACK_AB R49, R165, R164 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*42e0*/                   FADD R164, R167, R164 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*42f0*/                   FSEL R162, R24, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*4300*/                   MUFU.EX2 R178, R178 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4310*/                   FADD R165, R166, R165 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*4320*/                   ISETP.GE.U32.AND P2, PT, R12, UR5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4330*/                   F2FP.BF16.F32.PACK_AB R50, R162, R163 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4340*/                   FSEL R161, R26, RZ, P5 ;
        /*4350*/                   FSEL R160, R72, RZ, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4360*/                   FADD R162, R162, R161 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4370*/                   F2FP.BF16.F32.PACK_AB R51, R161, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4380*/                   FMUL R136, R178.reuse, R56 ;
        /*4390*/                   FMUL R137, R178.reuse, R57 ;
        /*43a0*/                   FMUL R138, R178.reuse, R58 ;
        /*43b0*/                   FMUL R139, R178.reuse, R59 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*43c0*/                   STSM.16.M88.4 [R6+0x11000], R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*43d0*/                   FMUL R120, R178.reuse, R40 ;
        /*43e0*/                   FMUL R121, R178.reuse, R41 ;
        /*43f0*/                   FMUL R122, R178.reuse, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4400*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4410*/                   FMUL R123, R178.reuse, R43 ;
        /*4420*/                   FMUL R104, R178.reuse, R32 ;
        /*4430*/                   FMUL R105, R178.reuse, R33 ;
        /*4440*/                   FMUL R106, R178.reuse, R34 ;
        /*4450*/                   FMUL R107, R178.reuse, R35 ;
        /*4460*/                   FMUL R148, R178.reuse, R148 ;
        /*4470*/                   FMUL R149, R178.reuse, R149 ;
        /*4480*/                   FMUL R150, R178.reuse, R150 ;
        /*4490*/                   FMUL R151, R178.reuse, R151 ;
        /*44a0*/                   FMUL R152, R178.reuse, R152 ;
        /*44b0*/                   FMUL R153, R178.reuse, R153 ;
        /*44c0*/                   FMUL R154, R178.reuse, R154 ;
        /*44d0*/                   FMUL R155, R178, R155 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*44e0*/                   FADD R163, R163, R160 ;
        /*44f0*/                   FADD R162, R165, R162 ;
        /*4500*/                   FADD R163, R164, R163 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4510*/                   FADD R162, R163, R162 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4520*/                   LDSM.16.M88.4 R24, [R7+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4530*/                   LDSM.16.MT88.4 R132, [R14+UR12+0x8000] ;
        /*4540*/                   LDSM.16.MT88.4 R116, [R18+UR12+0x8000] ;
        /*4550*/                   LDSM.16.MT88.4 R100, [R19+UR12+0x8000] ;
        /*4560*/                   LDSM.16.MT88.4 R32, [R14+UR12+0x8080] ;
	// Compute PV with tensor cores and rescale the accumulated values using the new running maximum.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4570*/                   IMAD.MOV.U32 R28, RZ, RZ, R24 ;
        /*4580*/                   IMAD.MOV.U32 R29, RZ, RZ, R24.reuse ;
        /*4590*/                   IMAD.MOV.U32 R30, RZ, RZ, R25.reuse ;
        /*45a0*/                   IMAD.MOV.U32 R31, RZ, RZ, R25.reuse ;
        /*45b0*/                   IMAD.MOV.U32 R40, RZ, RZ, R24.reuse ;
        /*45c0*/                   IMAD.MOV.U32 R41, RZ, RZ, R24 ;
        /*45d0*/                   IMAD.MOV.U32 R42, RZ, RZ, R25.reuse ;
        /*45e0*/                   HMMA.16816.F32.BF16 R136, R28, R132, R136 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*45f0*/                   LDSM.16.MT88.4 R28, [R20+UR12+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4600*/                   IMAD.MOV.U32 R43, RZ, RZ, R25 ;
        /*4610*/                   IMAD.MOV.U32 R48, RZ, RZ, R24.reuse ;
        /*4620*/                   IMAD.MOV.U32 R49, RZ, RZ, R24.reuse ;
        /*4630*/                   IMAD.MOV.U32 R50, RZ, RZ, R25.reuse ;
        /*4640*/                   HMMA.16816.F32.BF16 R120, R40, R116, R120 ;
        /*4650*/                   IMAD.MOV.U32 R51, RZ, RZ, R25 ;
        /*4660*/                   IMAD.MOV.U32 R56, RZ, RZ, R24.reuse ;
        /*4670*/                   IMAD.MOV.U32 R57, RZ, RZ, R24 ;
        /*4680*/                   IMAD.MOV.U32 R58, RZ, RZ, R25.reuse ;
        /*4690*/                   HMMA.16816.F32.BF16 R104, R40, R100, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*46a0*/                   FMUL R40, R178.reuse, R36 ;
        /*46b0*/                   FMUL R41, R178.reuse, R37 ;
        /*46c0*/                   FMUL R42, R178.reuse, R38 ;
        /*46d0*/                   FMUL R43, R178, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*46e0*/                   IMAD.MOV.U32 R59, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*46f0*/                   LDSM.16.MT88.4 R36, [R18+UR12+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4700*/                   IMAD.MOV.U32 R64, RZ, RZ, R24.reuse ;
        /*4710*/                   IMAD.MOV.U32 R65, RZ, RZ, R24 ;
        /*4720*/                   IMAD.MOV.U32 R66, RZ, RZ, R25.reuse ;
        /*4730*/                   IMAD.MOV.U32 R67, RZ, RZ, R25.reuse ;
        /*4740*/                   IMAD.MOV.U32 R72, RZ, RZ, R24.reuse ;
        /*4750*/                   IMAD.MOV.U32 R73, RZ, RZ, R24 ;
        /*4760*/                   IMAD.MOV.U32 R74, RZ, RZ, R25.reuse ;
        /*4770*/                   IMAD.MOV.U32 R75, RZ, RZ, R25 ;
        /*4780*/                   IMAD.MOV.U32 R80, RZ, RZ, R24.reuse ;
        /*4790*/                   HMMA.16816.F32.BF16 R40, R48, R28, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*47a0*/                   FMUL R48, R178.reuse, R44 ;
        /*47b0*/                   FMUL R49, R178.reuse, R45 ;
        /*47c0*/                   FMUL R50, R178.reuse, R46 ;
        /*47d0*/                   FMUL R51, R178, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*47e0*/                   IMAD.MOV.U32 R81, RZ, RZ, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*47f0*/                   LDSM.16.MT88.4 R44, [R19+UR12+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4800*/                   IMAD.MOV.U32 R82, RZ, RZ, R25.reuse ;
        /*4810*/                   IMAD.MOV.U32 R83, RZ, RZ, R25 ;
        /*4820*/                   HMMA.16816.F32.BF16 R48, R56, R32, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4830*/                   FMUL R56, R178.reuse, R52 ;
        /*4840*/                   FMUL R57, R178.reuse, R53 ;
        /*4850*/                   FMUL R58, R178.reuse, R54 ;
        /*4860*/                   FMUL R59, R178.reuse, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4870*/                   IMAD.MOV.U32 R88, RZ, RZ, R24.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4880*/                   LDSM.16.MT88.4 R52, [R20+UR12+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4890*/                   IMAD.MOV.U32 R89, RZ, RZ, R24.reuse ;
        /*48a0*/                   IMAD.MOV.U32 R90, RZ, RZ, R25.reuse ;
        /*48b0*/                   HMMA.16816.F32.BF16 R56, R64, R36, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*48c0*/                   FMUL R64, R178.reuse, R60 ;
        /*48d0*/                   FMUL R65, R178.reuse, R61 ;
        /*48e0*/                   FMUL R66, R178.reuse, R62 ;
        /*48f0*/                   FMUL R67, R178, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4900*/                   IMAD.MOV.U32 R91, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4910*/                   LDSM.16.MT88.4 R60, [R14+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4920*/                   IMAD.MOV.U32 R96, RZ, RZ, R24 ;
        /*4930*/                   IMAD.MOV.U32 R97, RZ, RZ, R24.reuse ;
        /*4940*/                   IMAD.MOV.U32 R98, RZ, RZ, R25.reuse ;
        /*4950*/                   IMAD.MOV.U32 R99, RZ, RZ, R25.reuse ;
        /*4960*/                   IMAD.MOV.U32 R112, RZ, RZ, R24.reuse ;
        /*4970*/                   IMAD.MOV.U32 R113, RZ, RZ, R24 ;
        /*4980*/                   IMAD.MOV.U32 R114, RZ, RZ, R25 ;
        /*4990*/                   IMAD.MOV.U32 R115, RZ, RZ, R25.reuse ;
        /*49a0*/                   IMAD.MOV.U32 R128, RZ, RZ, R24.reuse ;
        /*49b0*/                   HMMA.16816.F32.BF16 R64, R72, R44, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*49c0*/                   FMUL R72, R178.reuse, R68 ;
        /*49d0*/                   FMUL R73, R178.reuse, R69 ;
        /*49e0*/                   FMUL R74, R178.reuse, R70 ;
        /*49f0*/                   FMUL R75, R178, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4a00*/                   IMAD.MOV.U32 R129, RZ, RZ, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4a10*/                   LDSM.16.MT88.4 R68, [R18+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4a20*/                   IMAD.MOV.U32 R130, RZ, RZ, R25 ;
        /*4a30*/                   IMAD.MOV.U32 R131, RZ, RZ, R25.reuse ;
        /*4a40*/                   HMMA.16816.F32.BF16 R72, R80, R52, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4a50*/                   FMUL R80, R178.reuse, R76 ;
        /*4a60*/                   FMUL R81, R178.reuse, R77 ;
        /*4a70*/                   FMUL R82, R178.reuse, R78 ;
        /*4a80*/                   FMUL R83, R178, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4a90*/                   IMAD.MOV.U32 R144, RZ, RZ, R24.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4aa0*/                   LDSM.16.MT88.4 R76, [R19+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4ab0*/                   IMAD.MOV.U32 R145, RZ, RZ, R24 ;
        /*4ac0*/                   IMAD.MOV.U32 R146, RZ, RZ, R25 ;
        /*4ad0*/                   HMMA.16816.F32.BF16 R80, R88, R60, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4ae0*/                   FMUL R88, R178.reuse, R84 ;
        /*4af0*/                   FMUL R89, R178.reuse, R85 ;
        /*4b00*/                   FMUL R90, R178.reuse, R86 ;
        /*4b10*/                   FMUL R91, R178, R87 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4b20*/                   IMAD.MOV.U32 R147, RZ, RZ, R25.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4b30*/                   LDSM.16.MT88.4 R84, [R20+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4b40*/                   IMAD.MOV.U32 R156, RZ, RZ, R24.reuse ;
        /*4b50*/                   IMAD.MOV.U32 R157, RZ, RZ, R24 ;
        /*4b60*/                   IMAD.MOV.U32 R158, RZ, RZ, R25 ;
        /*4b70*/                   IMAD.MOV.U32 R159, RZ, RZ, R25 ;
        /*4b80*/                   IMAD.MOV.U32 R132, RZ, RZ, R26.reuse ;
        /*4b90*/                   IMAD.MOV.U32 R133, RZ, RZ, R26.reuse ;
        /*4ba0*/                   IMAD.MOV.U32 R116, RZ, RZ, R26.reuse ;
        /*4bb0*/                   IMAD.MOV.U32 R117, RZ, RZ, R26.reuse ;
        /*4bc0*/                   IMAD.MOV.U32 R100, RZ, RZ, R26.reuse ;
        /*4bd0*/                   HMMA.16816.F32.BF16 R88, R96, R68, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4be0*/                   FMUL R96, R178.reuse, R92 ;
        /*4bf0*/                   FMUL R97, R178.reuse, R93 ;
        /*4c00*/                   FMUL R98, R178.reuse, R94 ;
        /*4c10*/                   FMUL R99, R178, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4c20*/                   IMAD.MOV.U32 R101, RZ, RZ, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4c30*/                   LDSM.16.MT88.4 R92, [R14+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4c40*/                   IMAD.MOV.U32 R28, RZ, RZ, R26 ;
        /*4c50*/                   IMAD.MOV.U32 R29, RZ, RZ, R26.reuse ;
        /*4c60*/                   HMMA.16816.F32.BF16 R96, R112, R76, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4c70*/                   FMUL R112, R178.reuse, R108 ;
        /*4c80*/                   FMUL R113, R178.reuse, R109 ;
        /*4c90*/                   FMUL R114, R178.reuse, R110 ;
        /*4ca0*/                   FMUL R115, R178, R111 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4cb0*/                   IMAD.MOV.U32 R32, RZ, RZ, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4cc0*/                   LDSM.16.MT88.4 R108, [R18+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4cd0*/                   IMAD.MOV.U32 R33, RZ, RZ, R26.reuse ;
        /*4ce0*/                   IMAD.MOV.U32 R36, RZ, RZ, R26 ;
        /*4cf0*/                   HMMA.16816.F32.BF16 R112, R128, R84, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4d00*/                   FMUL R128, R178.reuse, R124 ;
        /*4d10*/                   FMUL R129, R178.reuse, R125 ;
        /*4d20*/                   FMUL R130, R178.reuse, R126 ;
        /*4d30*/                   FMUL R131, R178.reuse, R127 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4d40*/                   IMAD.MOV.U32 R37, RZ, RZ, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4d50*/                   LDSM.16.MT88.4 R124, [R19+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4d60*/                   IMAD.MOV.U32 R24, RZ, RZ, R26.reuse ;
        /*4d70*/                   IMAD.MOV.U32 R25, RZ, RZ, R26 ;
        /*4d80*/                   HMMA.16816.F32.BF16 R128, R144, R92, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4d90*/                   FMUL R144, R178.reuse, R140 ;
        /*4da0*/                   FMUL R145, R178.reuse, R141 ;
        /*4db0*/                   FMUL R146, R178.reuse, R142 ;
        /*4dc0*/                   FMUL R147, R178, R143 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4dd0*/                   LDSM.16.MT88.4 R140, [R20+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4de0*/                   HMMA.16816.F32.BF16 R144, R156.reuse, R108, R144 ;
        /*4df0*/                   HMMA.16816.F32.BF16 R148, R156.reuse, R124, R148 ;
        /*4e00*/                   HMMA.16816.F32.BF16 R152, R156, R140, R152 ;
        /*4e10*/                   IMAD.MOV.U32 R156, RZ, RZ, R26 ;
        /*4e20*/                   IMAD.MOV.U32 R157, RZ, RZ, R26 ;
        /*4e30*/                   IMAD.MOV.U32 R158, RZ, RZ, R27.reuse ;
        /*4e40*/                   IMAD.MOV.U32 R159, RZ, RZ, R27.reuse ;
        /*4e50*/                   IMAD.MOV.U32 R26, RZ, RZ, R27 ;
        /*4e60*/                   HMMA.16816.F32.BF16 R136, R156, R134, R136 ;
        /*4e70*/                   IMAD.MOV.U32 R134, RZ, RZ, R27.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4e80*/                   LDSM.16.MT88.4 R156, [R20+UR12+0xc000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4e90*/                   IMAD.MOV.U32 R135, RZ, RZ, R27 ;
        /*4ea0*/                   HMMA.16816.F32.BF16 R120, R132, R118, R120 ;
        /*4eb0*/                   IMAD.MOV.U32 R118, RZ, RZ, R27.reuse ;
        /*4ec0*/                   IMAD.MOV.U32 R119, RZ, RZ, R27 ;
        /*4ed0*/                   HMMA.16816.F32.BF16 R104, R116, R102, R104 ;
        /*4ee0*/                   IMAD.MOV.U32 R102, RZ, RZ, R27.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4ef0*/                   LDSM.16.MT88.4 R116, [R18+UR12+0xc000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4f00*/                   IMAD.MOV.U32 R103, RZ, RZ, R27 ;
        /*4f10*/                   HMMA.16816.F32.BF16 R40, R100, R30, R40 ;
        /*4f20*/                   IMAD.MOV.U32 R30, RZ, RZ, R27.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4f30*/                   LDSM.16.MT88.4 R100, [R20+UR12+0xc080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4f40*/                   IMAD.MOV.U32 R31, RZ, RZ, R27 ;
        /*4f50*/                   HMMA.16816.F32.BF16 R48, R28, R34, R48 ;
        /*4f60*/                   IMAD.MOV.U32 R34, RZ, RZ, R27.reuse ;
        /*4f70*/                   IMAD.MOV.U32 R35, RZ, RZ, R27 ;
        /*4f80*/                   HMMA.16816.F32.BF16 R56, R28, R38, R56 ;
        /*4f90*/                   IMAD.MOV.U32 R38, RZ, RZ, R27.reuse ;
        /*4fa0*/                   IMAD.MOV.U32 R39, RZ, RZ, R27 ;
        /*4fb0*/                   HMMA.16816.F32.BF16 R64, R28.reuse, R46, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4fc0*/                   LDSM.16.MT88.4 R44, [R14+UR12+0xc080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4fd0*/                   HMMA.16816.F32.BF16 R72, R28.reuse, R54, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4fe0*/                   LDSM.16.MT88.4 R52, [R18+UR12+0xc080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4ff0*/                   HMMA.16816.F32.BF16 R80, R28.reuse, R62, R80 ;
        /*5000*/                   HMMA.16816.F32.BF16 R88, R28.reuse, R70, R88 ;
        /*5010*/                   HMMA.16816.F32.BF16 R96, R28.reuse, R78, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5020*/                   LDSM.16.MT88.4 R76, [R14+UR12+0xc100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5030*/                   HMMA.16816.F32.BF16 R112, R28, R86, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*5040*/                   LDSM.16.M88.4 R28, [R16+UR12+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5050*/                   LDSM.16.MT88.4 R84, [R18+UR12+0xc100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5060*/                   HMMA.16816.F32.BF16 R92, R32, R94, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5070*/                   LDSM.16.MT88.4 R32, [R14+UR12+0xc000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5080*/                   HMMA.16816.F32.BF16 R128, R24, R142, R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5090*/                   LDSM.16.MT88.4 R140, [R18+UR12+0xc180] ;
        /*50a0*/                   LDSM.16.MT88.4 R152, [R20+UR12+0xc180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*50b0*/                   HMMA.16816.F32.BF16 R108, R36.reuse, R110, R144 ;
        /*50c0*/                   HMMA.16816.F32.BF16 R36, R36, R126, R148 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*50d0*/                   LDSM.16.MT88.4 R124, [R14+UR12+0xc180] ;
        /*50e0*/                   LDSM.16.MT88.4 R148, [R19+UR12+0xc180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*50f0*/                   IMAD.MOV.U32 R24, RZ, RZ, R28 ;
        /*5100*/                   IMAD.MOV.U32 R25, RZ, RZ, R28 ;
        /*5110*/                   IMAD.MOV.U32 R26, RZ, RZ, R29.reuse ;
        /*5120*/                   IMAD.MOV.U32 R27, RZ, RZ, R29 ;
        /*5130*/                   HMMA.16816.F32.BF16 R60, R24.reuse, R44, R48 ;
        /*5140*/                   IMAD.MOV.U32 R48, RZ, RZ, R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*5150*/                   SHF.R.U32.HI R45, RZ, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5160*/                   IMAD.MOV.U32 R49, RZ, RZ, R28.reuse ;
        /*5170*/                   IMAD.MOV.U32 R50, RZ, RZ, R29.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*5180*/                   IMNMX.U32 R45, R45, 0x1ff, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5190*/                   IMAD.MOV.U32 R51, RZ, RZ, R29 ;
        /*51a0*/                   HMMA.16816.F32.BF16 R136, R24, R32, R136 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*51b0*/                   SHFL.BFLY PT, R33, R162, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*51c0*/                   HMMA.16816.F32.BF16 R144, R48.reuse, R116, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*51d0*/                   LDSM.16.MT88.4 R120, [R19+UR12+0xc000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*51e0*/                   HMMA.16816.F32.BF16 R68, R48, R52, R56 ;
        /*51f0*/                   IMAD.MOV.U32 R56, RZ, RZ, R28 ;
        /*5200*/                   IMAD.MOV.U32 R57, RZ, RZ, R28 ;
        /*5210*/                   IMAD.MOV.U32 R58, RZ, RZ, R29.reuse ;
        /*5220*/                   IMAD.MOV.U32 R59, RZ, RZ, R29 ;
        /*5230*/                   HMMA.16816.F32.BF16 R80, R24, R76, R80 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*5240*/                   FADD R33, R162, R33 ;
        /*5250*/                   IMAD.U32 R53, RZ, RZ, UR4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5260*/                   SHFL.BFLY PT, R32, R33, 0x1, 0x1f ;
        /*5270*/                   ISETP.LT.AND P0, PT, R53, UR14, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5280*/                   HMMA.16816.F32.BF16 R88, R48, R84, R88 ;
        /*5290*/                   HMMA.16816.F32.BF16 R24, R24, R124, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*52a0*/                   LDSM.16.MT88.4 R92, [R19+UR12+0xc100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*52b0*/                   HMMA.16816.F32.BF16 R48, R48, R140, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*52c0*/                   LDSM.16.MT88.4 R108, [R20+UR12+0xc100] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*52d0*/                   FADD R44, R33, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*52e0*/                   LEA R32, P1, R45, UR9, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*52f0*/                   HMMA.16816.F32.BF16 R160, R56.reuse, R120, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5300*/                   LDSM.16.MT88.4 R104, [R19+UR12+0xc080] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*5310*/                   LEA.HI.X R33, R45, UR10, RZ, 0x2, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*5320*/                   IMAD.MOV.U32 R45, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5330*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*5340*/                   STS [R11+UR12+0x11000], R44 ;
        /*5350*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*5360*/               @P0 LDG.E R45, desc[UR18][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*5370*/                   IMAD.MOV.U32 R120, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*5380*/                   S2R R52, SR_TID.X ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*5390*/                   LOP3.LUT R52, R52, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*53a0*/                   HMMA.16816.F32.BF16 R132, R56, R104, R64 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*53b0*/                   IMAD R52, R45, 0x4, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*53c0*/                   IADD3 R45, PT, PT, R12, -UR5, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*53d0*/               @P2 IADD3 R52, PT, PT, R12, UR15, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*53e0*/                   ISETP.GE.AND P0, PT, R45, UR11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*53f0*/                   IMNMX R52, R52, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*5400*/               @P2 SEL R52, R52, 0xffffffff, !P0 ;
        /*5410*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*5420*/                   IMNMX R140, RZ, R52, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 192
        /*5430*/                   ISETP.LT.U32.AND P0, PT, R52, 0x100100, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*5440*/                   IMAD.HI.U32 R121, R140, -0xf0f0f0f, RZ ;
        /*5450*/                   ISETP.LT.AND P1, PT, R53, UR14, P0 ;
        /*5460*/                   SHF.R.U32.HI R121, RZ, 0xa, R121 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*5470*/                   IMNMX.U32 R33, R121, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*5480*/                   LEA R32, P2, R33, UR20, 0x2 ;
        /*5490*/                   LEA.HI.X R33, R33, UR21, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*54a0*/               @P1 LDG.E R120, desc[UR18][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*54b0*/                   HMMA.16816.F32.BF16 R64, R56.reuse, R148, R36 ;
        /*54c0*/                   IMAD.MOV.U32 R36, RZ, RZ, R28.reuse ;
        /*54d0*/                   LOP3.LUT R176, R176, 0xfffffdff, RZ, 0xc0, !PT ;
        /*54e0*/                   IMAD.MOV.U32 R37, RZ, RZ, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*54f0*/                   IADD3 R12, PT, PT, R12, 0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5500*/                   IMAD.MOV.U32 R38, RZ, RZ, R29.reuse ;
        /*5510*/                   IMAD.MOV.U32 R39, RZ, RZ, R29 ;
        /*5520*/                   HMMA.16816.F32.BF16 R96, R56, R92, R96 ;
        /*5530*/                   IMAD.MOV.U32 R32, RZ, RZ, R30 ;
        /*5540*/                   IMAD.MOV.U32 R33, RZ, RZ, R30.reuse ;
        /*5550*/                   IMAD.MOV.U32 R116, RZ, RZ, R30.reuse ;
        /*5560*/                   IMAD.MOV.U32 R117, RZ, RZ, R30 ;
        /*5570*/                   HMMA.16816.F32.BF16 R36, R36, R156, R40 ;
        /*5580*/                   IMAD.MOV.U32 R40, RZ, RZ, R28.reuse ;
        /*5590*/                   IMAD.MOV.U32 R41, RZ, RZ, R28 ;
        /*55a0*/                   IMAD.MOV.U32 R42, RZ, RZ, R29 ;
        /*55b0*/                   IMAD.MOV.U32 R43, RZ, RZ, R29 ;
        /*55c0*/                   HMMA.16816.F32.BF16 R164, R40.reuse, R100, R72 ;
        /*55d0*/                   IMAD.MOV.U32 R100, RZ, RZ, R30.reuse ;
        /*55e0*/                   IMAD.MOV.U32 R101, RZ, RZ, R30 ;
        /*55f0*/                   IMAD.MOV.U32 R72, RZ, RZ, R28.reuse ;
        /*5600*/                   IMAD.MOV.U32 R73, RZ, RZ, R28 ;
        /*5610*/                   HMMA.16816.F32.BF16 R112, R40, R108, R112 ;
        /*5620*/                   IMAD.MOV.U32 R40, RZ, RZ, R30.reuse ;
        /*5630*/                   IMAD.MOV.U32 R41, RZ, RZ, R30 ;
        /*5640*/                   IMAD.MOV.U32 R42, RZ, RZ, R31.reuse ;
        /*5650*/                   IMAD.MOV.U32 R43, RZ, RZ, R31 ;
        /*5660*/                   IMAD.MOV.U32 R74, RZ, RZ, R29.reuse ;
        /*5670*/                   IMAD.MOV.U32 R75, RZ, RZ, R29 ;
        /*5680*/                   HMMA.16816.F32.BF16 R56, R40, R34, R136 ;
        /*5690*/                   IMAD.MOV.U32 R34, RZ, RZ, R31.reuse ;
        /*56a0*/                   IMAD.MOV.U32 R35, RZ, RZ, R31 ;
        /*56b0*/                   HMMA.16816.F32.BF16 R72, R72, R152, R128 ;
        /*56c0*/                   HMMA.16816.F32.BF16 R40, R32, R118, R144 ;
        /*56d0*/                   IMAD.MOV.U32 R118, RZ, RZ, R31.reuse ;
        /*56e0*/                   IMAD.MOV.U32 R119, RZ, RZ, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*56f0*/                   IMAD R146, R121, -0x440, R140 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5700*/                   HMMA.16816.F32.BF16 R32, R32, R122, R160 ;
        /*5710*/                   HMMA.16816.F32.BF16 R44, R116, R46, R60 ;
        /*5720*/                   IMAD.MOV.U32 R60, RZ, RZ, R30.reuse ;
        /*5730*/                   IMAD.MOV.U32 R61, RZ, RZ, R30 ;
        /*5740*/                   IMAD.MOV.U32 R62, RZ, RZ, R31.reuse ;
        /*5750*/                   IMAD.MOV.U32 R63, RZ, RZ, R31 ;
        /*5760*/                   HMMA.16816.F32.BF16 R36, R116, R158, R36 ;
        /*5770*/                   HMMA.16816.F32.BF16 R52, R60, R54, R68 ;
        /*5780*/                   IMAD.MOV.U32 R68, RZ, RZ, R30 ;
        /*5790*/                   IMAD.MOV.U32 R69, RZ, RZ, R30 ;
        /*57a0*/                   IMAD.MOV.U32 R70, RZ, RZ, R31.reuse ;
        /*57b0*/                   IMAD.MOV.U32 R71, RZ, RZ, R31.reuse ;
        /*57c0*/                   HMMA.16816.F32.BF16 R60, R60, R106, R132 ;
        /*57d0*/                   HMMA.16816.F32.BF16 R68, R68, R102, R164 ;
        /*57e0*/                   IMAD.MOV.U32 R102, RZ, RZ, R31 ;
        /*57f0*/                   IMAD.MOV.U32 R103, RZ, RZ, R31 ;
        /*5800*/                   HMMA.16816.F32.BF16 R76, R100, R78, R80 ;
        /*5810*/                   IMAD.MOV.U32 R80, RZ, RZ, R30.reuse ;
        /*5820*/                   IMAD.MOV.U32 R81, RZ, RZ, R30 ;
        /*5830*/                   IMAD.MOV.U32 R82, RZ, RZ, R31.reuse ;
        /*5840*/                   IMAD.MOV.U32 R83, RZ, RZ, R31 ;
        /*5850*/                   HMMA.16816.F32.BF16 R84, R80.reuse, R86, R88 ;
        /*5860*/                   IMAD.MOV.U32 R88, RZ, RZ, R30.reuse ;
        /*5870*/                   IMAD.MOV.U32 R89, RZ, RZ, R30 ;
        /*5880*/                   IMAD.MOV.U32 R90, RZ, RZ, R31.reuse ;
        /*5890*/                   IMAD.MOV.U32 R91, RZ, RZ, R31 ;
        /*58a0*/                   HMMA.16816.F32.BF16 R92, R80, R94, R96 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*58b0*/                   LDS R82, [R2+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*58c0*/                   IMAD R80, R146, UR33, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*58d0*/                   IMAD R146, R146, UR38, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*58e0*/                   IMAD.SHL.U32 R81, R80, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*58f0*/                   HMMA.16816.F32.BF16 R108, R88.reuse, R110, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5900*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5910*/                   HMMA.16816.F32.BF16 R124, R88, R126, R24 ;
        /*5920*/                   IMAD.MOV.U32 R24, RZ, RZ, R30 ;
        /*5930*/                   IMAD.MOV.U32 R25, RZ, RZ, R30 ;
        /*5940*/                   IMAD.MOV.U32 R26, RZ, RZ, R31.reuse ;
        /*5950*/                   IMAD.MOV.U32 R27, RZ, RZ, R31 ;
        /*5960*/                   HMMA.16816.F32.BF16 R140, R24, R142, R48 ;
        /*5970*/                   IMAD.MOV.U32 R48, RZ, RZ, R30.reuse ;
        /*5980*/                   IMAD.MOV.U32 R49, RZ, RZ, R30 ;
        /*5990*/                   IMAD.MOV.U32 R50, RZ, RZ, R31.reuse ;
        /*59a0*/                   IMAD.MOV.U32 R51, RZ, RZ, R31 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*59b0*/                   SHFL.BFLY PT, R83, R82, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*59c0*/                   HMMA.16816.F32.BF16 R148, R48, R150, R64 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*59d0*/                   FADD R83, R82, R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 257
        /*59e0*/                   FFMA R13, R178, R13, R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*59f0*/                   ISETP.GE.AND P1, PT, R120.reuse, UR30, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5a00*/                   IMNMX R145, RZ, R120, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 212
        /*5a10*/                   ISETP.GT.AND P1, PT, R120, -0x1, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5a20*/                   IMAD.WIDE.U32 R28, R145, UR32, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*5a30*/                   PLOP3.LUT P4, PT, P1, P0, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5a40*/                   IMAD R29, R145, UR28, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5a50*/                   SEL R144, RZ, 0x1, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5a60*/                   LEA R88, P2, R28, UR34, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5a70*/                   STS.U8 [R23+0x11000], R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5a80*/                   LEA.HI.X R29, R28, UR35, R29, 0x1, P2 ;
        /*5a90*/                   IMAD.HI R28, R80, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5aa0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5ab0*/                   IADD3 R80, P2, P3, R81, UR24, R88 ;
        /*5ac0*/               @P4 LOP3.LUT R176, R176, 0x200, RZ, 0xfc, !PT ;
        /*5ad0*/                   IADD3.X R81, PT, PT, R28, UR7, R29, P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*5ae0*/                   IMAD.U32 R29, RZ, RZ, UR4 ;
        /*5af0*/                   LOP3.LUT R176, R176, 0xfffffffe, RZ, 0xc0, !PT ;
        /*5b00*/                   ISETP.GE.AND P0, PT, R29, UR14, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5b10*/                   IMAD.MOV.U32 R29, RZ, RZ, R30 ;
        /*5b20*/                   P2R R185, PR, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5b30*/                   LDS.U8 R28, [UR23+0x11000] ;
        /*5b40*/                   LDS.U8 R88, [UR23+0x11001] ;
        /*5b50*/                   LDS.U8 R89, [UR23+0x11004] ;
        /*5b60*/                   LDS.U8 R157, [UR23+0x11005] ;
        /*5b70*/                   LDS.U8 R90, [UR23+0x11008] ;
        /*5b80*/                   LDS.U8 R147, [UR23+0x11009] ;
        /*5b90*/                   LDS.U8 R91, [UR23+0x1100c] ;
        /*5ba0*/                   LDS.U8 R156, [UR23+0x1100d] ;
        /*5bb0*/                   LDS.U8 R96, [UR23+0x11010] ;
        /*5bc0*/                   LDS.U8 R97, [UR23+0x11011] ;
        /*5bd0*/                   LDS.U8 R98, [UR23+0x11014] ;
        /*5be0*/                   LOP3.LUT P1, RZ, R28, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5bf0*/                   IMAD.MOV.U32 R28, RZ, RZ, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5c00*/                   LDS.U8 R161, [UR23+0x11015] ;
        /*5c10*/                   SEL R64, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5c20*/                   IMAD.MOV.U32 R30, RZ, RZ, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5c30*/                   LOP3.LUT P3, RZ, R88, 0x1, RZ, 0xc0, !PT ;
        /*5c40*/                   LDS.U8 R106, [UR23+0x11018] ;
        /*5c50*/                   SEL R64, R64, RZ, !P0 ;
        /*5c60*/                   LOP3.LUT P4, RZ, R89, 0x1, RZ, 0xc0, !PT ;
        /*5c70*/                   LDS.U8 R182, [UR23+0x11019] ;
        /*5c80*/                   ISETP.NE.U32.AND P1, PT, R64, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5c90*/                   HMMA.16816.F32.BF16 R152, R28, R154, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5ca0*/                   SEL R28, RZ, 0x10, !P3 ;
        /*5cb0*/                   LDS.U8 R107, [UR23+0x1101c] ;
        /*5cc0*/                   SEL R29, RZ, 0x10, !P4 ;
        /*5cd0*/                   SEL R28, R28, RZ, !P0 ;
        /*5ce0*/                   LDS.U8 R164, [UR23+0x1101d] ;
        /*5cf0*/                   SEL R74, R29, RZ, !P0 ;
        /*5d00*/                   ISETP.NE.U32.AND P4, PT, R28, RZ, PT ;
        /*5d10*/                   LDS.U8 R99, [UR23+0x11020] ;
        /*5d20*/               @P1 LOP3.LUT R176, R176, 0x1, RZ, 0xfc, !PT ;
        /*5d30*/                   LDS.U8 R100, [UR23+0x11021] ;
        /*5d40*/                   LOP3.LUT R176, R176, 0xfffffff7, RZ, 0xc0, !PT ;
        /*5d50*/                   LDS.U8 R115, [UR23+0x11024] ;
        /*5d60*/                   LOP3.LUT P2, RZ, R96, 0x1, RZ, 0xc0, !PT ;
        /*5d70*/                   LDS.U8 R160, [UR23+0x11025] ;
        /*5d80*/               @P4 LOP3.LUT R176, R176, 0x8, RZ, 0xfc, !PT ;
        /*5d90*/                   SEL R64, RZ, 0x10, !P2 ;
        /*5da0*/                   LDS.U8 R180, [UR23+0x11028] ;
        /*5db0*/                   LOP3.LUT P2, RZ, R97, 0x1, RZ, 0xc0, !PT ;
        /*5dc0*/                   LOP3.LUT R176, R176, 0xfffffeff, RZ, 0xc0, !PT ;
        /*5dd0*/                   LDS.U8 R162, [UR23+0x11029] ;
        /*5de0*/                   SEL R66, RZ, 0x10, !P2 ;
        /*5df0*/                   LDS.U8 R179, [UR23+0x1102c] ;
        /*5e00*/                   LDS.U8 R181, [UR23+0x1102d] ;
        /*5e10*/                   LDS.U8 R101, [UR23+0x11030] ;
        /*5e20*/                   LDS.U8 R102, [UR23+0x11031] ;
        /*5e30*/                   LDS.U8 R165, [UR23+0x11034] ;
        /*5e40*/                   LOP3.LUT P1, RZ, R99, 0x1, RZ, 0xc0, !PT ;
        /*5e50*/                   LDS.U8 R166, [UR23+0x11035] ;
        /*5e60*/                   LOP3.LUT P3, RZ, R100, 0x1, RZ, 0xc0, !PT ;
        /*5e70*/                   SEL R65, RZ, 0x10, !P1 ;
        /*5e80*/                   LDS.U8 R167, [UR23+0x11038] ;
        /*5e90*/                   SEL R67, RZ, 0x10, !P3 ;
        /*5ea0*/                   LOP3.LUT P1, RZ, R98, 0x1, RZ, 0xc0, !PT ;
        /*5eb0*/                   LDS.U8 R163, [UR23+0x11039] ;
        /*5ec0*/                   SEL R100, R64, RZ, !P0 ;
        /*5ed0*/                   SEL R75, RZ, 0x10, !P1 ;
        /*5ee0*/                   LDS.U8 R159, [UR23+0x1103c] ;
        /*5ef0*/                   ISETP.NE.U32.AND P1, PT, R74, RZ, PT ;
        /*5f00*/                   SEL R104, R65, RZ, !P0 ;
        /*5f10*/                   LDS.U8 R158, [UR23+0x1103d] ;
        /*5f20*/                   P2R R184, PR, RZ, 0x2 ;
        /*5f30*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*5f40*/                   LOP3.LUT P1, RZ, R91, 0x1, RZ, 0xc0, !PT ;
        /*5f50*/                   SEL R113, R67, RZ, !P0 ;
        /*5f60*/                   SEL R105, R75, RZ, !P0 ;
        /*5f70*/                   ISETP.NE.U32.AND P5, PT, R113, RZ, PT ;
        /*5f80*/                   LOP3.LUT P2, RZ, R101, 0x1, RZ, 0xc0, !PT ;
        /*5f90*/                   SEL R101, R66, RZ, !P0 ;
        /*5fa0*/                   LOP3.LUT P3, RZ, R102, 0x1, RZ, 0xc0, !PT ;
        /*5fb0*/                   SEL R72, RZ, 0x10, !P2 ;
        /*5fc0*/                   SEL R73, RZ, 0x10, !P3 ;
        /*5fd0*/                   SEL R112, R72, RZ, !P0 ;
        /*5fe0*/                   SEL R114, R73, RZ, !P0 ;
        /*5ff0*/                   LOP3.LUT P0, RZ, R107, 0x1, RZ, 0xc0, !PT ;
        /*6000*/                   STS.64 [R22+0x11000], R80 ;
        /*6010*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*6020*/                   ISETP.NE.U32.AND P4, PT, R105, RZ, PT ;
        /*6030*/                   ISETP.NE.U32.AND P6, PT, R114, RZ, PT ;
        /*6040*/                   LDS.128 R24, [UR25+0x11000] ;
        /*6050*/                   LDS.128 R48, [UR25+0x11020] ;
        /*6060*/                   LDS.128 R28, [UR25+0x11080] ;
        /*6070*/                   LDS.128 R64, [UR25+0x110a0] ;
        /*6080*/                   LDS.128 R72, [UR25+0x11010] ;
        /*6090*/                   LDS.128 R80, [UR25+0x11030] ;
        /*60a0*/                   LDS.128 R96, [UR25+0x110b0] ;
        /*60b0*/                   LDS.128 R116, [UR25+0x11130] ;
        /*60c0*/                   LDS.128 R120, [UR25+0x11180] ;
        /*60d0*/                   LDS.128 R128, [UR25+0x11190] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*60e0*/                   IADD3 R24, P3, PT, R24, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*60f0*/                   LDS.128 R132, [UR25+0x111a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6100*/                   IADD3 R48, P2, PT, R48, R0, RZ ;
        /*6110*/                   IMAD.X R25, RZ, RZ, R25, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6120*/                   LOP3.LUT P3, RZ, R90, 0x1, RZ, 0xc0, !PT ;
        /*6130*/                   LDS.128 R136, [UR25+0x111b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6140*/                   IMAD.X R49, RZ, RZ, R49, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6150*/                   ISETP.NE.U32.AND P2, PT, R100, RZ, PT ;
        /*6160*/                   LDS.128 R88, [UR25+0x11090] ;
        /*6170*/                   P2R R178, PR, RZ, 0x4 ;
        /*6180*/               @P3 LOP3.LUT R176, R176, 0x100, RZ, 0xfc, !PT ;
        /*6190*/                   ISETP.NE.U32.AND P3, PT, R101, RZ, PT ;
        /*61a0*/                   LOP3.LUT R176, R176, 0xffffff7f, RZ, 0xc0, !PT ;
        /*61b0*/                   LDS.128 R100, [UR25+0x11100] ;
        /*61c0*/                   P2R R183, PR, RZ, 0x8 ;
        /*61d0*/               @P1 LOP3.LUT R176, R176, 0x80, RZ, 0xfc, !PT ;
        /*61e0*/                   LOP3.LUT P1, RZ, R106, 0x1, RZ, 0xc0, !PT ;
        /*61f0*/                   LOP3.LUT P2, RZ, R176.reuse, 0x1, RZ, 0xc0, !PT ;
        /*6200*/                   LOP3.LUT R176, R176, 0xffffffbf, RZ, 0xc0, !PT ;
        /*6210*/                   ISETP.NE.U32.AND P3, PT, R104, RZ, PT ;
        /*6220*/                   LDS.128 R104, [UR25+0x11110] ;
        /*6230*/               @P1 LOP3.LUT R176, R176, 0x40, RZ, 0xfc, !PT ;
        /*6240*/                   ISETP.NE.U32.AND P1, PT, R112, RZ, PT ;
        /*6250*/                   LOP3.LUT R176, R176, 0xffffffdf, RZ, 0xc0, !PT ;
        /*6260*/               @P0 LOP3.LUT R176, R176, 0x20, RZ, 0xfc, !PT ;
        /*6270*/                   LOP3.LUT P0, RZ, R115, 0x1, RZ, 0xc0, !PT ;
        /*6280*/                   LDS.128 R112, [UR25+0x11120] ;
        /*6290*/              @!PT LDS RZ, [RZ] ;
        /*62a0*/              @!PT LDS RZ, [RZ] ;
        /*62b0*/              @!PT LDS RZ, [RZ] ;
        /*62c0*/                   LDGSTS.E.BYPASS.128 [R171], desc[UR18][R24.64], P2 ;
        /*62d0*/                   ISETP.NE.AND P2, PT, R178, RZ, PT ;
        /*62e0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*62f0*/                   LDGSTS.E.BYPASS.128 [R171+0x1000], desc[UR18][R48.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6300*/                   IADD3 R28, P2, PT, R28, R0, RZ ;
        /*6310*/                   IMAD.X R29, RZ, RZ, R29, P2 ;
        /*6320*/                   IADD3 R64, P2, PT, R64, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6330*/                   LDGSTS.E.BYPASS.128 [R171+0x2000], desc[UR18][R28.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6340*/                   IMAD.X R65, RZ, RZ, R65, P2 ;
        /*6350*/                   IADD3 R100, P2, PT, R100, R0, RZ ;
        /*6360*/                   ISETP.NE.AND P3, PT, R183, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6370*/                   LDGSTS.E.BYPASS.128 [R171+0x3000], desc[UR18][R64.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6380*/                   IMAD.X R101, RZ, RZ, R101, P2 ;
        /*6390*/                   LOP3.LUT P2, RZ, R176, 0x8, RZ, 0xc0, !PT ;
        /*63a0*/                   ISETP.NE.AND P1, PT, R184, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*63b0*/                   LDGSTS.E.BYPASS.128 [R171+0x4000], desc[UR18][R100.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*63c0*/                   IADD3 R24, P2, PT, R112, R0, RZ ;
        /*63d0*/                   IMAD.X R25, RZ, RZ, R113, P2 ;
        /*63e0*/                   IADD3 R48, P2, PT, R120, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*63f0*/                   LDGSTS.E.BYPASS.128 [R171+0x5000], desc[UR18][R24.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6400*/                   IMAD.X R49, RZ, RZ, R121, P2 ;
        /*6410*/                   IADD3 R28, P2, PT, R132, R0.reuse, RZ ;
        /*6420*/                   LOP3.LUT P3, RZ, R176, 0x80, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6430*/                   LDGSTS.E.BYPASS.128 [R171+0x6000], desc[UR18][R48.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6440*/                   IMAD.X R29, RZ, RZ, R133, P2 ;
        /*6450*/                   IADD3 R26, P2, PT, R26, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6460*/                   SEL R120, RZ, 0x10, !P3 ;
        /*6470*/                   LDGSTS.E.BYPASS.128 [R171+0x7000], desc[UR18][R28.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6480*/                   IMAD.X R27, RZ, RZ, R27, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6490*/                   LOP3.LUT P3, RZ, R156, 0x1, RZ, 0xc0, !PT ;
        /*64a0*/                   LOP3.LUT P6, RZ, R176, 0x40, RZ, 0xc0, !PT ;
        /*64b0*/                   LDGSTS.E.BYPASS.128 [R170], desc[UR18][R26.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*64c0*/                   IADD3 R50, P1, PT, R50, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*64d0*/                   IMAD.SHL.U32 R48, R146, 0x2, RZ ;
        /*64e0*/                   LOP3.LUT P5, RZ, R176, 0x20, RZ, 0xc0, !PT ;
        /*64f0*/                   IMAD.HI R146, R146, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6500*/                   SEL R121, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6510*/                   IMAD.X R51, RZ, RZ, R51, P1 ;
        /*6520*/                   IADD3 R24, P1, PT, R30, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6530*/                   LOP3.LUT P5, RZ, R164, 0x1, RZ, 0xc0, !PT ;
        /*6540*/                   SEL R26, RZ, 0x10, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6550*/                   IMAD.X R25, RZ, RZ, R31, P1 ;
        /*6560*/                   ISETP.NE.AND P0, PT, R185, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*6570*/                   IMAD.WIDE.U32 R30, R145, UR31, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6580*/                   LDGSTS.E.BYPASS.128 [R170+0x1000], desc[UR18][R50.64], P4 ;
        /*6590*/                   LOP3.LUT P4, RZ, R176, 0x100, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*65a0*/                   IMAD R31, R145, UR29, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*65b0*/                   LEA R49, P1, R30.reuse, UR36, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*65c0*/                   SEL R145, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*65d0*/                   LEA.HI.X R31, R30, UR37, R31, 0x1, P1 ;
        /*65e0*/                   IADD3 R48, P1, P2, R48, UR26, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*65f0*/                   LOP3.LUT P3, RZ, R161, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6600*/                   IADD3.X R49, PT, PT, R146, UR17, R31, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6610*/                   LOP3.LUT P1, RZ, R157, 0x1, RZ, 0xc0, !PT ;
        /*6620*/                   SEL R29, RZ, 0x10, !P3 ;
        /*6630*/                   SEL R51, RZ, 0x10, !P6 ;
        /*6640*/                   LOP3.LUT P3, RZ, R165, 0x1, RZ, 0xc0, !PT ;
        /*6650*/                   LOP3.LUT P6, RZ, R160, 0x1, RZ, 0xc0, !PT ;
        /*6660*/                   SEL R26, R26, RZ, !P0 ;
        /*6670*/                   SEL R28, RZ, 0x10, !P1 ;
        /*6680*/                   LOP3.LUT P1, RZ, R180, 0x1, RZ, 0xc0, !PT ;
        /*6690*/                   SEL R30, RZ, 0x10, !P6 ;
        /*66a0*/                   SEL R27, RZ, 0x10, !P3 ;
        /*66b0*/                   SEL R50, RZ, 0x10, !P4 ;
        /*66c0*/                   LOP3.LUT P6, RZ, R162, 0x1, RZ, 0xc0, !PT ;
        /*66d0*/                   ISETP.NE.U32.AND P3, PT, R26, RZ, PT ;
        /*66e0*/                   LOP3.LUT P4, RZ, R182, 0x1, RZ, 0xc0, !PT ;
        /*66f0*/                   SEL R64, RZ, 0x10, !P1 ;
        /*6700*/                   LOP3.LUT P2, RZ, R147, 0x1, RZ, 0xc0, !PT ;
        /*6710*/                   LOP3.LUT P1, RZ, R181, 0x1, RZ, 0xc0, !PT ;
        /*6720*/                   SEL R112, RZ, 0x10, !P6 ;
        /*6730*/                   SEL R101, RZ, 0x10, !P4 ;
        /*6740*/                   LDGSTS.E.BYPASS.128 [R170+0x2000], desc[UR18][R24.64], P3 ;
        /*6750*/                   SEL R146, RZ, 0x10, !P5 ;
        /*6760*/                   LOP3.LUT P6, RZ, R166, 0x1, RZ, 0xc0, !PT ;
        /*6770*/                   LOP3.LUT P4, RZ, R167, 0x1, RZ, 0xc0, !PT ;
        /*6780*/                   LOP3.LUT P5, RZ, R159, 0x1, RZ, 0xc0, !PT ;
        /*6790*/                   SEL R27, R27, RZ, !P0 ;
        /*67a0*/                   SEL R100, RZ, 0x10, !P2 ;
        /*67b0*/                   SEL R147, RZ, 0x10, !P1 ;
        /*67c0*/                   SEL R28, R28, RZ, !P0 ;
        /*67d0*/                   SEL R30, R30, RZ, !P0 ;
        /*67e0*/                   LOP3.LUT P2, RZ, R179, 0x1, RZ, 0xc0, !PT ;
        /*67f0*/                   LOP3.LUT P1, RZ, R158, 0x1, RZ, 0xc0, !PT ;
        /*6800*/                   SEL R31, RZ, 0x10, !P6 ;
        /*6810*/                   ISETP.NE.U32.AND P6, PT, R27, RZ, PT ;
        /*6820*/                   SEL R65, RZ, 0x10, !P4 ;
        /*6830*/                   SEL R133, RZ, 0x10, !P5 ;
        /*6840*/                   ISETP.NE.U32.AND P4, PT, R28, RZ, PT ;
        /*6850*/                   ISETP.NE.U32.AND P5, PT, R30, RZ, PT ;
        /*6860*/                   SEL R132, RZ, 0x10, !P2 ;
        /*6870*/                   SEL R30, RZ, 0x10, !P1 ;
        /*6880*/                   LOP3.LUT P2, RZ, R163, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6890*/                   IADD3 R26, P1, PT, R66, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*68a0*/                   SEL R29, R29, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*68b0*/                   IADD3 R28, P3, PT, R102, R0, RZ ;
        /*68c0*/                   IMAD.X R27, RZ, RZ, R67, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*68d0*/                   SEL R113, RZ, 0x10, !P2 ;
        /*68e0*/                   ISETP.NE.U32.AND P2, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*68f0*/                   IMAD.X R29, RZ, RZ, R103, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6900*/                   LDGSTS.E.BYPASS.128 [R170+0x3000], desc[UR18][R26.64], P6 ;
        /*6910*/                   SEL R31, R31, RZ, !P0 ;
        /*6920*/                   SEL R50, R50, RZ, !P0 ;
        /*6930*/                   LDGSTS.E.BYPASS.128 [R170+0x4000], desc[UR18][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6940*/                   IADD3 R24, P4, PT, R114, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6950*/                   ISETP.NE.U32.AND P1, PT, R31, RZ, PT ;
        /*6960*/                   ISETP.NE.U32.AND P3, PT, R50, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6970*/                   IMAD.X R25, RZ, RZ, R115, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6980*/                   SEL R51, R51, RZ, !P0 ;
        /*6990*/                   SEL R64, R64, RZ, !P0 ;
        /*69a0*/                   LDGSTS.E.BYPASS.128 [R170+0x5000], desc[UR18][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*69b0*/                   IADD3 R26, P2, PT, R122, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*69c0*/                   ISETP.NE.U32.AND P4, PT, R51, RZ, PT ;
        /*69d0*/                   SEL R65, R65, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*69e0*/                   IMAD.X R27, RZ, RZ, R123, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*69f0*/                   ISETP.NE.U32.AND P2, PT, R64, RZ, PT ;
        /*6a00*/                   SEL R100, R100, RZ, !P0 ;
        /*6a10*/                   LDGSTS.E.BYPASS.128 [R170+0x6000], desc[UR18][R26.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a20*/                   IADD3 R28, P5, PT, R134, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a30*/                   SEL R101, R101, RZ, !P0 ;
        /*6a40*/                   SEL R112, R112, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a50*/                   IMAD.X R29, RZ, RZ, R135, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a60*/                   ISETP.NE.U32.AND P5, PT, R65, RZ, PT ;
        /*6a70*/                   SEL R113, R113, RZ, !P0 ;
        /*6a80*/                   LDGSTS.E.BYPASS.128 [R170+0x7000], desc[UR18][R28.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a90*/                   IADD3 R24, P1, PT, R72, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6aa0*/                   SEL R120, R120, RZ, !P0 ;
        /*6ab0*/                   SEL R121, R121, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ac0*/                   IMAD.X R25, RZ, RZ, R73, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ad0*/                   ISETP.NE.U32.AND P1, PT, R100, RZ, PT ;
        /*6ae0*/                   SEL R132, R132, RZ, !P0 ;
        /*6af0*/                   LDGSTS.E.BYPASS.128 [R169], desc[UR18][R24.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b00*/                   IADD3 R26, P3, PT, R80, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b10*/                   SEL R133, R133, RZ, !P0 ;
        /*6b20*/                   SEL R30, R30, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b30*/                   IMAD.X R27, RZ, RZ, R81, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b40*/                   ISETP.NE.U32.AND P3, PT, R101, RZ, PT ;
        /*6b50*/                   SEL R145, R145, RZ, !P0 ;
        /*6b60*/                   LDGSTS.E.BYPASS.128 [R169+0x1000], desc[UR18][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b70*/                   IADD3 R28, P4, PT, R88, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b80*/                   SEL R146, R146, RZ, !P0 ;
        /*6b90*/                   SEL R147, R147, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ba0*/                   IMAD.X R29, RZ, RZ, R89, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6bb0*/                   ISETP.NE.U32.AND P4, PT, R112, RZ, PT ;
        /*6bc0*/                   LOP3.LUT R176, R176, 0xfffffffe, RZ, 0xc0, !PT ;
        /*6bd0*/                   LDGSTS.E.BYPASS.128 [R169+0x2000], desc[UR18][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6be0*/                   IADD3 R24, P2, PT, R96, R0, RZ ;
        /*6bf0*/                   P2R R178, PR, RZ, 0x1 ;
        /*6c00*/                   IMAD.X R25, RZ, RZ, R97, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6c10*/                   ISETP.NE.U32.AND P2, PT, R113, RZ, PT ;
        /*6c20*/                   LDGSTS.E.BYPASS.128 [R169+0x3000], desc[UR18][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6c30*/                   IADD3 R26, P5, PT, R104, R0, RZ ;
        /*6c40*/                   IMAD.X R27, RZ, RZ, R105, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6c50*/                   ISETP.NE.U32.AND P5, PT, R120, RZ, PT ;
        /*6c60*/                   LDGSTS.E.BYPASS.128 [R169+0x4000], desc[UR18][R26.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6c70*/                   IADD3 R28, P1, PT, R116, R0, RZ ;
        /*6c80*/                   IMAD.X R29, RZ, RZ, R117, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6c90*/                   ISETP.NE.U32.AND P1, PT, R121, RZ, PT ;
        /*6ca0*/                   LDGSTS.E.BYPASS.128 [R169+0x5000], desc[UR18][R28.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6cb0*/                   IADD3 R24, P3, PT, R128, R0, RZ ;
        /*6cc0*/                   IMAD.X R25, RZ, RZ, R129, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6cd0*/                   ISETP.NE.U32.AND P3, PT, R132, RZ, PT ;
        /*6ce0*/                   LDGSTS.E.BYPASS.128 [R169+0x6000], desc[UR18][R24.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6cf0*/                   IADD3 R26, P4, PT, R136, R0, RZ ;
        /*6d00*/                   IMAD.X R27, RZ, RZ, R137, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6d10*/                   ISETP.NE.U32.AND P4, PT, R133, RZ, PT ;
        /*6d20*/                   LDGSTS.E.BYPASS.128 [R169+0x7000], desc[UR18][R26.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6d30*/                   IADD3 R28, P2, PT, R74, R0, RZ ;
        /*6d40*/                   IMAD.X R29, RZ, RZ, R75, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6d50*/                   ISETP.NE.U32.AND P2, PT, R145, RZ, PT ;
        /*6d60*/                   LDGSTS.E.BYPASS.128 [R168], desc[UR18][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6d70*/                   IADD3 R24, P5, PT, R82, R0, RZ ;
        /*6d80*/                   IMAD.X R25, RZ, RZ, R83, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6d90*/                   ISETP.NE.U32.AND P5, PT, R146, RZ, PT ;
        /*6da0*/                   LDGSTS.E.BYPASS.128 [R168+0x1000], desc[UR18][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6db0*/                   IADD3 R26, P1, PT, R90, R0, RZ ;
        /*6dc0*/                   IMAD.X R27, RZ, RZ, R91, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6dd0*/                   ISETP.NE.U32.AND P1, PT, R147, RZ, PT ;
        /*6de0*/                   LDGSTS.E.BYPASS.128 [R168+0x2000], desc[UR18][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6df0*/                   IADD3 R28, P3, PT, R98, R0, RZ ;
        /*6e00*/                   IMAD.X R29, RZ, RZ, R99, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e10*/                   ISETP.NE.U32.AND P3, PT, R30, RZ, PT ;
        /*6e20*/                   LDGSTS.E.BYPASS.128 [R168+0x3000], desc[UR18][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6e30*/                   IADD3 R24, P4, PT, R106, R0, RZ ;
        /*6e40*/                   IMAD.X R25, RZ, RZ, R107, P4 ;
        /*6e50*/                   IADD3 R30, P4, PT, R118, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e60*/                   LDGSTS.E.BYPASS.128 [R168+0x4000], desc[UR18][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6e70*/                   IMAD.X R31, RZ, RZ, R119, P4 ;
        /*6e80*/                   IADD3 R50, P4, PT, R130, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e90*/                   LDGSTS.E.BYPASS.128 [R168+0x5000], desc[UR18][R30.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ea0*/                   IMAD.X R51, RZ, RZ, R131, P4 ;
        /*6eb0*/                   IADD3 R26, P4, PT, R138, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ec0*/                   LDGSTS.E.BYPASS.128 [R168+0x6000], desc[UR18][R50.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ed0*/                   IMAD.X R27, RZ, RZ, R139, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ee0*/                   LDGSTS.E.BYPASS.128 [R168+0x7000], desc[UR18][R26.64], P3 ;
        /*6ef0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*6f00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*6f10*/                   STS.U8 [R23+0x11000], R144 ;
        /*6f20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*6f30*/                   LDS.U8 R28, [UR23+0x11000] ;
        /*6f40*/                   LDS.U8 R64, [UR23+0x11001] ;
        /*6f50*/                   LDS.U8 R65, [UR23+0x11004] ;
        /*6f60*/                   LDS.U8 R66, [UR23+0x11005] ;
        /*6f70*/                   LDS.U8 R67, [UR23+0x11008] ;
        /*6f80*/                   LDS.U8 R50, [UR23+0x11009] ;
        /*6f90*/                   LDS.U8 R51, [UR23+0x1100c] ;
        /*6fa0*/                   LDS.U8 R104, [UR23+0x1100d] ;
        /*6fb0*/                   LDS.U8 R72, [UR23+0x11010] ;
        /*6fc0*/                   LDS.U8 R74, [UR23+0x11011] ;
        /*6fd0*/                   LDS.U8 R182, [UR23+0x11014] ;
        /*6fe0*/                   LOP3.LUT P1, RZ, R28, 0x1, RZ, 0xc0, !PT ;
        /*6ff0*/                   LDS.U8 R183, [UR23+0x11015] ;
        /*7000*/                   LOP3.LUT P2, RZ, R64, 0x1, RZ, 0xc0, !PT ;
        /*7010*/                   SEL R64, RZ, 0x10, !P1 ;
        /*7020*/                   LDS.U8 R184, [UR23+0x11018] ;
        /*7030*/                   SEL R73, RZ, 0x10, !P2 ;
        /*7040*/                   SEL R64, R64, RZ, !P0 ;
        /*7050*/                   LDS.U8 R185, [UR23+0x11019] ;
        /*7060*/                   LOP3.LUT P2, RZ, R65, 0x1, RZ, 0xc0, !PT ;
        /*7070*/                   ISETP.NE.U32.AND P1, PT, R64, RZ, PT ;
        /*7080*/                   LDS.U8 R166, [UR23+0x1101c] ;
        /*7090*/                   LOP3.LUT P3, RZ, R66, 0x1, RZ, 0xc0, !PT ;
        /*70a0*/                   SEL R73, R73, RZ, !P0 ;
        /*70b0*/                   LDS.U8 R146, [UR23+0x1101d] ;
        /*70c0*/                   ISETP.NE.U32.AND P4, PT, R73, RZ, PT ;
        /*70d0*/                   LDS.U8 R82, [UR23+0x11020] ;
        /*70e0*/                   LDS.U8 R83, [UR23+0x11021] ;
        /*70f0*/               @P1 LOP3.LUT R176, R176, 0x1, RZ, 0xfc, !PT ;
        /*7100*/                   LOP3.LUT P1, RZ, R67, 0x1, RZ, 0xc0, !PT ;
        /*7110*/                   LDS.U8 R165, [UR23+0x11024] ;
        /*7120*/                   LOP3.LUT R176, R176, 0xfffffff7, RZ, 0xc0, !PT ;
        /*7130*/                   SEL R75, RZ, 0x10, !P1 ;
        /*7140*/                   LDS.U8 R164, [UR23+0x11025] ;
        /*7150*/                   LOP3.LUT P1, RZ, R72, 0x1, RZ, 0xc0, !PT ;
        /*7160*/               @P4 LOP3.LUT R176, R176, 0x8, RZ, 0xfc, !PT ;
        /*7170*/                   LDS.U8 R163, [UR23+0x11028] ;
        /*7180*/                   SEL R64, RZ, 0x10, !P1 ;
        /*7190*/                   SEL R75, R75, RZ, !P0 ;
        /*71a0*/                   LDS.U8 R162, [UR23+0x11029] ;
        /*71b0*/                   SEL R112, R64, RZ, !P0 ;
        /*71c0*/                   LDS.U8 R161, [UR23+0x1102c] ;
        /*71d0*/                   ISETP.NE.U32.AND P6, PT, R112, RZ, PT ;
        /*71e0*/                   LDS.U8 R147, [UR23+0x1102d] ;
        /*71f0*/                   LDS.U8 R88, [UR23+0x11030] ;
        /*7200*/                   LDS.U8 R89, [UR23+0x11031] ;
        /*7210*/                   LDS.U8 R160, [UR23+0x11034] ;
        /*7220*/                   LDS.U8 R159, [UR23+0x11035] ;
        /*7230*/                   LOP3.LUT P1, RZ, R83, 0x1, RZ, 0xc0, !PT ;
        /*7240*/                   LDS.U8 R158, [UR23+0x11038] ;
        /*7250*/                   SEL R73, RZ, 0x10, !P1 ;
        /*7260*/                   LDS.U8 R157, [UR23+0x11039] ;
        /*7270*/                   SEL R115, R73, RZ, !P0 ;
        /*7280*/                   LDS.U8 R156, [UR23+0x1103c] ;
        /*7290*/                   LDS.U8 R144, [UR23+0x1103d] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*72a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*72b0*/                   STS.64 [R22+0x11000], R48 ;
        /*72c0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*72d0*/                   SEL R48, RZ, 0x10, !P2 ;
        /*72e0*/                   LOP3.LUT P2, RZ, R50, 0x1, RZ, 0xc0, !PT ;
        /*72f0*/                   SEL R49, RZ, 0x10, !P3 ;
        /*7300*/                   SEL R80, RZ, 0x10, !P2 ;
        /*7310*/                   LOP3.LUT P2, RZ, R74, 0x1, RZ, 0xc0, !PT ;
        /*7320*/                   LOP3.LUT P3, RZ, R51, 0x1, RZ, 0xc0, !PT ;
        /*7330*/                   SEL R66, RZ, 0x10, !P2 ;
        /*7340*/                   LOP3.LUT P2, RZ, R88, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7350*/                   LDS.128 R24, [UR25+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7360*/                   SEL R48, R48, RZ, !P0 ;
        /*7370*/                   SEL R81, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7380*/                   LDS.128 R28, [UR25+0x11020] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7390*/                   LOP3.LUT P3, RZ, R82, 0x1, RZ, 0xc0, !PT ;
        /*73a0*/                   SEL R72, RZ, 0x10, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*73b0*/                   LDS.128 R100, [UR25+0x11100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*73c0*/                   ISETP.NE.U32.AND P1, PT, R48, RZ, PT ;
        /*73d0*/                   SEL R67, R49, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*73e0*/                   LDS.128 R96, [UR25+0x110b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*73f0*/                   SEL R65, RZ, 0x10, !P3 ;
        /*7400*/                   SEL R114, R66, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7410*/                   LDS.128 R48, [UR25+0x11080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7420*/                   SEL R113, R65, RZ, !P0 ;
        /*7430*/                   LOP3.LUT P3, RZ, R89, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7440*/                   LDS.128 R120, [UR25+0x11180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7450*/                   SEL R106, R81, RZ, !P0 ;
        /*7460*/                   SEL R74, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7470*/                   LDS.128 R88, [UR25+0x11090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7480*/                   ISETP.NE.U32.AND P5, PT, R106, RZ, PT ;
        /*7490*/                   SEL R105, R80, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*74a0*/                   LDS.128 R128, [UR25+0x11190] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*74b0*/                   SEL R116, R72, RZ, !P0 ;
        /*74c0*/                   SEL R117, R74, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*74d0*/                   LDS.128 R80, [UR25+0x11030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*74e0*/                   LOP3.LUT P0, RZ, R104, 0x1, RZ, 0xc0, !PT ;
        /*74f0*/                   P2R R145, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7500*/                   LDS.128 R132, [UR25+0x111a0] ;
        /*7510*/                   LOP3.LUT P5, RZ, R176, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7520*/                   ISETP.NE.U32.AND P4, PT, R105, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7530*/                   LDS.128 R136, [UR25+0x111b0] ;
        /*7540*/                   IADD3 R24, P2, PT, R24, R0.reuse, RZ ;
        /*7550*/                   P2R R179, PR, RZ, 0x2 ;
        /*7560*/                   LDS.128 R104, [UR25+0x11110] ;
        /*7570*/                   IADD3 R28, P3, PT, R28, R0, RZ ;
        /*7580*/                   IMAD.X R25, RZ, RZ, R25, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7590*/                   ISETP.NE.U32.AND P2, PT, R67, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*75a0*/                   LDS.128 R64, [UR25+0x110a0] ;
        /*75b0*/                   IMAD.X R29, RZ, RZ, R29, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*75c0*/                   ISETP.NE.U32.AND P3, PT, R75, RZ, PT ;
        /*75d0*/                   P2R R167, PR, RZ, 0x10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*75e0*/                   LDS.128 R72, [UR25+0x11010] ;
        /*75f0*/                   P2R R180, PR, RZ, 0x8 ;
        /*7600*/                   LOP3.LUT R176, R176, 0xffffff7f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7610*/                   ISETP.NE.U32.AND P1, PT, R114, RZ, PT ;
        /*7620*/                   ISETP.NE.U32.AND P4, PT, R113, RZ, PT ;
        /*7630*/                   ISETP.NE.U32.AND P3, PT, R115, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7640*/                   LDS.128 R112, [UR25+0x11120] ;
        /*7650*/                   P2R R181, PR, RZ, 0x4 ;
        /*7660*/               @P0 LOP3.LUT R176, R176, 0x80, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7670*/                   ISETP.NE.U32.AND P0, PT, R116, RZ, PT ;
        /*7680*/                   ISETP.NE.U32.AND P2, PT, R117, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7690*/                   LDS.128 R116, [UR25+0x11130] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*76a0*/              @!PT LDS RZ, [RZ] ;
        /*76b0*/              @!PT LDS RZ, [RZ] ;
        /*76c0*/              @!PT LDS RZ, [RZ] ;
        /*76d0*/                   LDGSTS.E.BYPASS.128 [R171+0x8000], desc[UR18][R24.64], P5 ;
        /*76e0*/                   ISETP.NE.AND P5, PT, R145, RZ, PT ;
        /*76f0*/                   LDGSTS.E.BYPASS.128 [R171+0x9000], desc[UR18][R28.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7700*/                   IADD3 R48, P6, PT, R48, R0, RZ ;
        /*7710*/                   IMAD.X R49, RZ, RZ, R49, P6 ;
        /*7720*/                   IADD3 R64, P6, PT, R64, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7730*/                   LDGSTS.E.BYPASS.128 [R171+0xa000], desc[UR18][R48.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7740*/                   IMAD.X R65, RZ, RZ, R65, P6 ;
        /*7750*/                   IADD3 R100, P6, PT, R100, R0, RZ ;
        /*7760*/                   ISETP.NE.AND P4, PT, R167, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7770*/                   LDGSTS.E.BYPASS.128 [R171+0xb000], desc[UR18][R64.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7780*/                   IMAD.X R101, RZ, RZ, R101, P6 ;
        /*7790*/                   LOP3.LUT P6, RZ, R176, 0x8, RZ, 0xc0, !PT ;
        /*77a0*/                   ISETP.NE.AND P0, PT, R178, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*77b0*/                   LDGSTS.E.BYPASS.128 [R171+0xc000], desc[UR18][R100.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*77c0*/                   IADD3 R24, P6, PT, R112, R0, RZ ;
        /*77d0*/                   IMAD.X R25, RZ, RZ, R113, P6 ;
        /*77e0*/                   IADD3 R28, P6, PT, R120, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*77f0*/                   LDGSTS.E.BYPASS.128 [R171+0xd000], desc[UR18][R24.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7800*/                   IMAD.X R29, RZ, RZ, R121, P6 ;
        /*7810*/                   IADD3 R48, P6, PT, R132, R0.reuse, RZ ;
        /*7820*/                   ISETP.NE.AND P1, PT, R179, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7830*/                   LDGSTS.E.BYPASS.128 [R171+0xe000], desc[UR18][R28.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7840*/                   IMAD.X R49, RZ, RZ, R133, P6 ;
        /*7850*/                   IADD3 R26, P6, PT, R26, R0, RZ ;
        /*7860*/                   ISETP.NE.AND P3, PT, R180, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7870*/                   LDGSTS.E.BYPASS.128 [R171+0xf000], desc[UR18][R48.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7880*/                   IMAD.X R27, RZ, RZ, R27, P6 ;
        /*7890*/                   LOP3.LUT P6, RZ, R176, 0x80, RZ, 0xc0, !PT ;
        /*78a0*/                   ISETP.NE.AND P2, PT, R181, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*78b0*/                   SEL R145, RZ, 0x10, !P6 ;
        /*78c0*/                   LDGSTS.E.BYPASS.128 [R170+0x8000], desc[UR18][R26.64], P1 ;
        /*78d0*/                   LOP3.LUT P6, RZ, R183, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*78e0*/                   IADD3 R30, P1, PT, R30, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*78f0*/                   SEL R48, RZ, 0x10, !P6 ;
        /*7900*/                   LOP3.LUT P6, RZ, R184, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7910*/                   IMAD.X R31, RZ, RZ, R31, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7920*/                   LOP3.LUT P1, RZ, R182, 0x1, RZ, 0xc0, !PT ;
        /*7930*/                   SEL R65, RZ, 0x10, !P6 ;
        /*7940*/                   LOP3.LUT P6, RZ, R185, 0x1, RZ, 0xc0, !PT ;
        /*7950*/                   SEL R24, RZ, 0x10, !P1 ;
        /*7960*/                   SEL R112, RZ, 0x10, !P6 ;
        /*7970*/                   LOP3.LUT P6, RZ, R166, 0x1, RZ, 0xc0, !PT ;
        /*7980*/                   SEL R24, R24, RZ, !P0 ;
        /*7990*/                   SEL R121, RZ, 0x10, !P6 ;
        /*79a0*/                   LOP3.LUT P6, RZ, R146, 0x1, RZ, 0xc0, !PT ;
        /*79b0*/                   ISETP.NE.U32.AND P1, PT, R24, RZ, PT ;
        /*79c0*/                   SEL R146, RZ, 0x10, !P6 ;
        /*79d0*/                   LOP3.LUT P6, RZ, R165, 0x1, RZ, 0xc0, !PT ;
        /*79e0*/                   SEL R48, R48, RZ, !P0 ;
        /*79f0*/                   SEL R24, RZ, 0x10, !P6 ;
        /*7a00*/                   LOP3.LUT P6, RZ, R164, 0x1, RZ, 0xc0, !PT ;
        /*7a10*/                   SEL R26, R24, RZ, !P0 ;
        /*7a20*/                   LDGSTS.E.BYPASS.128 [R170+0x9000], desc[UR18][R30.64], P1 ;
        /*7a30*/                   SEL R49, RZ, 0x10, !P6 ;
        /*7a40*/                   LOP3.LUT P6, RZ, R163, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7a50*/                   IADD3 R24, P1, PT, R50, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7a60*/                   SEL R100, RZ, 0x10, !P6 ;
        /*7a70*/                   LOP3.LUT P6, RZ, R162, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7a80*/                   IMAD.X R25, RZ, RZ, R51, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7a90*/                   ISETP.NE.U32.AND P1, PT, R26, RZ, PT ;
        /*7aa0*/                   SEL R113, RZ, 0x10, !P6 ;
        /*7ab0*/                   LOP3.LUT P6, RZ, R161, 0x1, RZ, 0xc0, !PT ;
        /*7ac0*/                   SEL R49, R49, RZ, !P0 ;
        /*7ad0*/                   SEL R132, RZ, 0x10, !P6 ;
        /*7ae0*/                   LOP3.LUT P6, RZ, R147, 0x1, RZ, 0xc0, !PT ;
        /*7af0*/                   SEL R65, R65, RZ, !P0 ;
        /*7b00*/                   LDGSTS.E.BYPASS.128 [R170+0xa000], desc[UR18][R24.64], P1 ;
        /*7b10*/                   SEL R147, RZ, 0x10, !P6 ;
        /*7b20*/                   LOP3.LUT P6, RZ, R160, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7b30*/                   IADD3 R26, P1, PT, R66, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7b40*/                   SEL R27, RZ, 0x10, !P6 ;
        /*7b50*/                   LOP3.LUT P6, RZ, R159, 0x1, RZ, 0xc0, !PT ;
        /*7b60*/                   SEL R28, R27, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7b70*/                   IMAD.X R27, RZ, RZ, R67, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7b80*/                   SEL R64, RZ, 0x10, !P6 ;
        /*7b90*/                   ISETP.NE.U32.AND P1, PT, R28, RZ, PT ;
        /*7ba0*/                   SEL R64, R64, RZ, !P0 ;
        /*7bb0*/                   SEL R100, R100, RZ, !P0 ;
        /*7bc0*/                   LOP3.LUT P6, RZ, R158, 0x1, RZ, 0xc0, !PT ;
        /*7bd0*/                   SEL R112, R112, RZ, !P0 ;
        /*7be0*/                   SEL R101, RZ, 0x10, !P6 ;
        /*7bf0*/                   SEL R113, R113, RZ, !P0 ;
        /*7c00*/                   LDGSTS.E.BYPASS.128 [R170+0xb000], desc[UR18][R26.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7c10*/                   IADD3 R28, P1, PT, R102, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c20*/                   SEL R101, R101, RZ, !P0 ;
        /*7c30*/                   LOP3.LUT P6, RZ, R157, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7c40*/                   IMAD.X R29, RZ, RZ, R103, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c50*/                   SEL R121, R121, RZ, !P0 ;
        /*7c60*/                   SEL R120, RZ, 0x10, !P6 ;
        /*7c70*/                   LDGSTS.E.BYPASS.128 [R170+0xc000], desc[UR18][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7c80*/                   IADD3 R24, P2, PT, R114, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c90*/                   SEL R120, R120, RZ, !P0 ;
        /*7ca0*/                   LOP3.LUT P6, RZ, R156, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7cb0*/                   IMAD.X R25, RZ, RZ, R115, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7cc0*/                   ISETP.NE.U32.AND P2, PT, R48, RZ, PT ;
        /*7cd0*/                   SEL R132, R132, RZ, !P0 ;
        /*7ce0*/                   SEL R133, RZ, 0x10, !P6 ;
        /*7cf0*/                   SEL R145, R145, RZ, !P0 ;
        /*7d00*/                   SEL R133, R133, RZ, !P0 ;
        /*7d10*/                   SEL R146, R146, RZ, !P0 ;
        /*7d20*/                   SEL R147, R147, RZ, !P0 ;
        /*7d30*/                   LDGSTS.E.BYPASS.128 [R170+0xd000], desc[UR18][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7d40*/                   IADD3 R26, P2, PT, R122, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7d50*/                   ISETP.NE.U32.AND P1, PT, R145, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7d60*/                   IMAD.X R27, RZ, RZ, R123, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7d70*/                   ISETP.NE.U32.AND P2, PT, R49, RZ, PT ;
        /*7d80*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*7d90*/                   LDGSTS.E.BYPASS.128 [R170+0xe000], desc[UR18][R26.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7da0*/                   IADD3 R28, P2, PT, R134, R0, RZ ;
        /*7db0*/                   IMAD.X R29, RZ, RZ, R135, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7dc0*/                   ISETP.NE.U32.AND P2, PT, R64, RZ, PT ;
        /*7dd0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*7de0*/                   LDGSTS.E.BYPASS.128 [R170+0xf000], desc[UR18][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7df0*/                   IADD3 R24, P2, PT, R72, R0, RZ ;
        /*7e00*/                   IMAD.X R25, RZ, RZ, R73, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e10*/                   ISETP.NE.U32.AND P2, PT, R65, RZ, PT ;
        /*7e20*/                   LDGSTS.E.BYPASS.128 [R169+0x8000], desc[UR18][R24.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7e30*/                   IADD3 R26, P3, PT, R80, R0, RZ ;
        /*7e40*/                   IMAD.X R27, RZ, RZ, R81, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e50*/                   ISETP.NE.U32.AND P3, PT, R112, RZ, PT ;
        /*7e60*/                   LDGSTS.E.BYPASS.128 [R169+0x9000], desc[UR18][R26.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7e70*/                   IADD3 R28, P2, PT, R88, R0, RZ ;
        /*7e80*/                   IMAD.X R29, RZ, RZ, R89, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e90*/                   ISETP.NE.U32.AND P2, PT, R100, RZ, PT ;
        /*7ea0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*7eb0*/                   LDGSTS.E.BYPASS.128 [R169+0xa000], desc[UR18][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7ec0*/                   IADD3 R24, P2, PT, R96, R0, RZ ;
        /*7ed0*/                   IMAD.X R25, RZ, RZ, R97, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ee0*/                   ISETP.NE.U32.AND P2, PT, R101, RZ, PT ;
        /*7ef0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*7f00*/                   LDGSTS.E.BYPASS.128 [R169+0xb000], desc[UR18][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7f10*/                   IADD3 R26, P2, PT, R104, R0, RZ ;
        /*7f20*/                   IMAD.X R27, RZ, RZ, R105, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7f30*/                   ISETP.NE.U32.AND P2, PT, R121, RZ, PT ;
        /*7f40*/                   LDGSTS.E.BYPASS.128 [R169+0xc000], desc[UR18][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7f50*/                   IADD3 R28, P4, PT, R116, R0, RZ ;
        /*7f60*/                   IMAD.X R29, RZ, RZ, R117, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7f70*/                   ISETP.NE.U32.AND P4, PT, R146, RZ, PT ;
        /*7f80*/                   LDGSTS.E.BYPASS.128 [R169+0xd000], desc[UR18][R28.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7f90*/                   IADD3 R24, P3, PT, R128, R0, RZ ;
        /*7fa0*/                   IMAD.X R25, RZ, RZ, R129, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7fb0*/                   ISETP.NE.U32.AND P3, PT, R113, RZ, PT ;
        /*7fc0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*7fd0*/                   LDGSTS.E.BYPASS.128 [R169+0xe000], desc[UR18][R24.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7fe0*/                   IADD3 R26, P3, PT, R136, R0, RZ ;
        /*7ff0*/                   IMAD.X R27, RZ, RZ, R137, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8000*/                   ISETP.NE.U32.AND P3, PT, R120, RZ, PT ;
        /*8010*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*8020*/                   LDGSTS.E.BYPASS.128 [R169+0xf000], desc[UR18][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8030*/                   IADD3 R28, P3, PT, R74, R0, RZ ;
        /*8040*/                   IMAD.X R29, RZ, RZ, R75, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8050*/                   ISETP.NE.U32.AND P3, PT, R132, RZ, PT ;
        /*8060*/                   LDGSTS.E.BYPASS.128 [R168+0x8000], desc[UR18][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8070*/                   IADD3 R24, P5, PT, R82, R0, RZ ;
        /*8080*/                   IMAD.X R25, RZ, RZ, R83, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8090*/                   ISETP.NE.U32.AND P5, PT, R147, RZ, PT ;
        /*80a0*/                   LDGSTS.E.BYPASS.128 [R168+0x9000], desc[UR18][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*80b0*/                   IADD3 R26, P2, PT, R90, R0, RZ ;
        /*80c0*/                   IMAD.X R27, RZ, RZ, R91, P2 ;
        /*80d0*/                   IADD3 R30, P2, PT, R98, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*80e0*/                   LDGSTS.E.BYPASS.128 [R168+0xa000], desc[UR18][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*80f0*/                   IMAD.X R31, RZ, RZ, R99, P2 ;
        /*8100*/                   IADD3 R48, P2, PT, R106, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8110*/                   IMAD.U32 R25, RZ, RZ, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8120*/                   IMAD.X R49, RZ, RZ, R107, P2 ;
        /*8130*/                   IADD3 R50, P2, PT, R118, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8140*/                   IADD3 R25, PT, PT, R25, 0x1, RZ ;
        /*8150*/                   IMAD.U32 R26, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8160*/                   IMAD.X R51, RZ, RZ, R119, P2 ;
        /*8170*/                   IADD3 R64, P2, PT, R130, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8180*/                   R2UR UR4, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8190*/                   IMAD.X R65, RZ, RZ, R131, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*81a0*/                   LOP3.LUT P2, RZ, R144, 0x1, RZ, 0xc0, !PT ;
        /*81b0*/                   SEL R24, RZ, 0x10, !P2 ;
        /*81c0*/                   ISETP.NE.U32.AND P2, PT, R133, RZ, PT ;
        /*81d0*/                   SEL R28, R24, RZ, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*81e0*/                   IADD3 R24, P3, PT, R138, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*81f0*/                   ISETP.NE.U32.AND P0, PT, R28, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8200*/                   IMAD.MOV.U32 R28, RZ, RZ, R177 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8210*/                   IMAD.X R25, RZ, RZ, R139, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8220*/                   LDGSTS.E.BYPASS.128 [R168+0xb000], desc[UR18][R30.64], P2 ;
        /*8230*/                   LDGSTS.E.BYPASS.128 [R168+0xc000], desc[UR18][R48.64], P1 ;
        /*8240*/                   LDGSTS.E.BYPASS.128 [R168+0xd000], desc[UR18][R50.64], P4 ;
        /*8250*/                   LDGSTS.E.BYPASS.128 [R168+0xe000], desc[UR18][R64.64], P5 ;
        /*8260*/                   LDGSTS.E.BYPASS.128 [R168+0xf000], desc[UR18][R24.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8270*/                   ISETP.NE.U32.AND P0, PT, R26, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8280*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8290*/               @P0 BRA `(.L_x_1) ;
        /*82a0*/                   BRA `(.L_x_2) ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*82b0*/                   S2R R10, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*82c0*/                   IMAD.MOV.U32 R13, RZ, RZ, RZ ;
        /*82d0*/                   CS2R R56, SRZ ;
        /*82e0*/                   CS2R R40, SRZ ;
        /*82f0*/                   CS2R R32, SRZ ;
        /*8300*/                   CS2R R36, SRZ ;
        /*8310*/                   CS2R R44, SRZ ;
        /*8320*/                   CS2R R52, SRZ ;
        /*8330*/                   CS2R R60, SRZ ;
        /*8340*/                   CS2R R68, SRZ ;
        /*8350*/                   CS2R R76, SRZ ;
        /*8360*/                   CS2R R84, SRZ ;
        /*8370*/                   CS2R R92, SRZ ;
        /*8380*/                   CS2R R108, SRZ ;
        /*8390*/                   CS2R R124, SRZ ;
        /*83a0*/                   CS2R R140, SRZ ;
        /*83b0*/                   CS2R R148, SRZ ;
        /*83c0*/                   CS2R R152, SRZ ;
        /*83d0*/                   LOP3.LUT R3, R10.reuse, 0x18, RZ, 0xc0, !PT ;
        /*83e0*/                   IMAD.SHL.U32 R10, R10, 0x10, RZ ;
        /*83f0*/                   IMAD.SHL.U32 R4, R3, 0x4, RZ ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 278
        /*8400*/                   LDCU.64 UR6, c[0x0][0x410] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8410*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8420*/                   LDCU.64 UR10, c[0x0][0x3d8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 278
        /*8430*/                   UIMAD UR4, UR8, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8440*/                   IMAD R2, R175, UR7, RZ ;
        /*8450*/                   IMAD R5, R174, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8460*/                   ULEA UR5, UP0, UR4, UR10, 0x1 ;
        /*8470*/                   IMAD.SHL.U32 R21, R2.reuse, 0x2, RZ ;
        /*8480*/                   IMAD.HI R2, R2, 0x2, RZ ;
        /*8490*/                   ULEA.HI.X.SX32 UR4, UR4, UR11, 0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*84a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*84b0*/                   IADD3 R20, P0, P1, R0, UR5, R21 ;
        /*84c0*/                   IMAD.SHL.U32 R29, R5, 0x2, RZ ;
        /*84d0*/                   IMAD.HI R5, R5, 0x2, RZ ;
        /*84e0*/                   IADD3.X R21, PT, PT, RZ, UR4, R2, P0, P1 ;
        /*84f0*/                   IADD3 R28, P0, P1, R0, UR5, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8500*/                   IMAD R2, R173, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8510*/                   IADD3.X R29, PT, PT, RZ, UR4, R5, P0, P1 ;
        /*8520*/                   IMAD.SHL.U32 R25, R2.reuse, 0x2, RZ ;
        /*8530*/                   IMAD.HI R5, R2, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8540*/                   LDG.E.128 R20, desc[UR18][R20.64] ;
        /*8550*/                   IMAD R2, R172, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8560*/                   IADD3 R24, P0, P1, R0, UR5, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*8570*/                   LDCU.64 UR6, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8580*/                   LDG.E.128 R28, desc[UR18][R28.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8590*/                   IMAD.SHL.U32 R17, R2.reuse, 0x2, RZ ;
        /*85a0*/                   IADD3.X R25, PT, PT, RZ, UR4, R5, P0, P1 ;
        /*85b0*/                   IMAD.HI R2, R2, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*85c0*/                   LDC R5, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*85d0*/                   IADD3 R16, P0, P1, R0, UR5, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*85e0*/                   LDG.E.128 R24, desc[UR18][R24.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*85f0*/                   IADD3.X R17, PT, PT, RZ, UR4, R2, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 287
        /*8600*/                   LDCU.64 UR4, c[0x0][0x408] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8610*/                   LDG.E.128 R16, desc[UR18][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8620*/                   FMNMX R2, R13, 9.999999682655225389e-21, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*8630*/                   LOP3.LUT R10, R10, 0x70, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*8640*/                   S2R R81, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8650*/                   FSETP.GT.AND P0, PT, |R2|, 8.50705917302346158658e+37, PT ;
        /*8660*/                   FSETP.GEU.AND P1, PT, |R2|, 1.175494350822287508e-38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 287
        /*8670*/                   UIMAD UR8, UR8, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*8680*/                   IMAD R175, R175, UR5, RZ ;
        /*8690*/                   IMAD R174, R174, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*86a0*/                   ULEA UR4, UP0, UR8, UR6, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*86b0*/               @P0 FMUL R2, R2, 0.25 ;
        /*86c0*/               @P0 FMUL R5, R5, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*86d0*/                   IMAD.SHL.U32 R7, R175, 0x2, RZ ;
        /*86e0*/                   ULEA.HI.X.SX32 UR8, UR8, UR7, 0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*86f0*/              @!P1 FMUL R2, R2, 16777216 ;
        /*8700*/              @!P1 FMUL R5, R5, 16777216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*8710*/                   IMAD.HI R175, R175, 0x2, RZ ;
        /*8720*/                   IADD3 R6, P1, P2, R0, UR4, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*8730*/                   S2UR UR6, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 260
        /*8740*/                   FSETP.GT.AND P0, PT, R13, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8750*/                   MUFU.RCP R2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*8760*/                   IADD3.X R7, PT, PT, RZ, UR8, R175, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*8770*/                   IMAD R173, R173, UR5, RZ ;
        /*8780*/                   IMAD R172, R172, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*8790*/                   UMOV UR5, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*87a0*/                   IMAD.SHL.U32 R99, R173.reuse, 0x2, RZ ;
        /*87b0*/                   IMAD.SHL.U32 R101, R172, 0x2, RZ ;
        /*87c0*/                   IMAD.HI R173, R173, 0x2, RZ ;
        /*87d0*/                   IMAD.HI R172, R172, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*87e0*/                   FMUL R5, R2, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*87f0*/                   IMAD.MOV.U32 R2, RZ, RZ, 0x3e800000 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8800*/                   FMUL R13, R5.reuse, R40 ;
        /*8810*/                   FMUL R32, R5.reuse, R32 ;
        /*8820*/                   FMUL R12, R5.reuse, R33 ;
        /*8830*/                   FMUL R36, R5.reuse, R36 ;
        /*8840*/                   FMUL R56, R5.reuse, R56 ;
        /*8850*/                   FMUL R57, R5.reuse, R57 ;
        /*8860*/                   FMUL R37, R5.reuse, R37 ;
        /*8870*/                   FMUL R15, R5.reuse, R41 ;
        /*8880*/                   FMUL R60, R5.reuse, R60 ;
        /*8890*/                   FMUL R14, R5.reuse, R61 ;
        /*88a0*/                   FMUL R44, R5.reuse, R44 ;
        /*88b0*/                   FMUL R45, R5.reuse, R45 ;
        /*88c0*/                   FMUL R68, R5.reuse, R68 ;
        /*88d0*/                   FMUL R69, R5.reuse, R69 ;
        /*88e0*/                   FMUL R52, R5.reuse, R52 ;
        /*88f0*/                   FMUL R53, R5.reuse, R53 ;
        /*8900*/                   FMUL R92, R5.reuse, R92 ;
        /*8910*/                   FMUL R93, R5.reuse, R93 ;
        /*8920*/                   FMUL R76, R5.reuse, R76 ;
        /*8930*/                   FMUL R77, R5.reuse, R77 ;
        /*8940*/                   FMUL R108, R5.reuse, R108 ;
        /*8950*/                   FMUL R109, R5.reuse, R109 ;
        /*8960*/                   FMUL R84, R5.reuse, R84 ;
        /*8970*/                   FMUL R85, R5.reuse, R85 ;
        /*8980*/                   FMUL R148, R5.reuse, R148 ;
        /*8990*/                   FMUL R33, R5.reuse, R149 ;
        /*89a0*/                   FMUL R124, R5.reuse, R124 ;
        /*89b0*/                   FMUL R125, R5.reuse, R125 ;
        /*89c0*/                   FMUL R152, R5.reuse, R152 ;
        /*89d0*/                   FMUL R153, R5.reuse, R153 ;
        /*89e0*/                   FMUL R38, R5.reuse, R140 ;
        /*89f0*/                   FMUL R35, R5, R141 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8a00*/                   FSEL R8, R32, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*8a10*/                   ULEA UR5, UR6, UR5, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8a20*/                   FSEL R9, R56, RZ, P0 ;
        /*8a30*/                   FSEL R12, R12, RZ, P0 ;
        /*8a40*/                   FSEL R5, R57, RZ, P0 ;
        /*8a50*/                   FSEL R13, R13, RZ, P0 ;
        /*8a60*/                   FSEL R15, R15, RZ, P0 ;
        /*8a70*/                   FSEL R60, R60, RZ, P0 ;
        /*8a80*/                   FSEL R11, R44, RZ, P0 ;
        /*8a90*/                   FSEL R14, R14, RZ, P0 ;
        /*8aa0*/                   FSEL R92, R92, RZ, P0 ;
        /*8ab0*/                   FSEL R41, R76, RZ, P0 ;
        /*8ac0*/                   FSEL R148, R148, RZ, P0 ;
        /*8ad0*/                   FSEL R43, R124, RZ, P0 ;
        /*8ae0*/                   FSEL R33, R33, RZ, P0 ;
        /*8af0*/                   FSEL R38, R38, RZ, P0 ;
        /*8b00*/                   FSEL R32, R153, RZ, P0 ;
        /*8b10*/                   FSEL R35, R35, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*8b20*/                   F2FP.BF16.F32.PACK_AB R8, R8, R9 ;
        /*8b30*/                   F2FP.BF16.F32.PACK_AB R9, R60, R11 ;
        /*8b40*/                   F2FP.BF16.F32.PACK_AB R11, R148, R43 ;
        /*8b50*/                   F2FP.BF16.F32.PACK_AB R12, R12, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8b60*/                   IMAD.U32 R42, R21.reuse, 0x10000, RZ ;
        /*8b70*/                   PRMT R34, R20.reuse, 0x7632, R34 ;
        /*8b80*/                   IMAD.U32 R39, R20, 0x10000, RZ ;
        /*8b90*/                   PRMT R40, R21, 0x7632, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ba0*/                   FMUL R42, R42, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8bb0*/                   IMAD.U32 R47, R22, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8bc0*/                   FMUL R39, R39, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8bd0*/                   IMAD.U32 R34, R34, 0x10000, RZ ;
        /*8be0*/                   PRMT R46, R22, 0x7632, R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8bf0*/                   FMUL R47, R47, -1.4426950216293334961 ;
        /*8c00*/                   FSETP.GEU.AND P3, PT, R42, -126, PT ;
        /*8c10*/                   FMUL R34, R34, -1.4426950216293334961 ;
        /*8c20*/                   FSETP.GEU.AND P1, PT, R39, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8c30*/                   IMAD.U32 R49, R23.reuse, 0x10000, RZ ;
        /*8c40*/                   PRMT R48, R23, 0x7632, R48 ;
        /*8c50*/                   IMAD.U32 R51, R28, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8c60*/                   FSETP.GEU.AND P2, PT, R34, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8c70*/                   IMAD.U32 R55, R29, 0x10000, RZ ;
        /*8c80*/                   PRMT R50, R28, 0x7632, R50 ;
        /*8c90*/                   IMAD.U32 R61, R31, 0x10000, RZ ;
        /*8ca0*/                   PRMT R72, R16.reuse, 0x7632, R72 ;
        /*8cb0*/                   IMAD.U32 R73, R16, 0x10000, RZ ;
        /*8cc0*/                   PRMT R54, R29, 0x7632, R54 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8cd0*/              @!P3 FMUL R42, R42, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8ce0*/                   PRMT R59, R31, 0x7632, R59 ;
        /*8cf0*/                   IMAD.U32 R63, R24.reuse, 0x10000, RZ ;
        /*8d00*/                   PRMT R62, R24, 0x7632, R62 ;
        /*8d10*/                   IMAD.U32 R65, R25.reuse, 0x10000, RZ ;
        /*8d20*/                   PRMT R64, R25, 0x7632, R64 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8d30*/                   MUFU.EX2 R42, R42 ;
        /*8d40*/              @!P2 FMUL R34, R34, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8d50*/                   PRMT R66, R26.reuse, 0x7632, R66 ;
        /*8d60*/                   IMAD.U32 R67, R26, 0x10000, RZ ;
        /*8d70*/                   PRMT R70, R27.reuse, 0x7632, R70 ;
        /*8d80*/                   IMAD.U32 R71, R27, 0x10000, RZ ;
        /*8d90*/                   PRMT R74, R17.reuse, 0x7632, R74 ;
        /*8da0*/                   IMAD.U32 R75, R17, 0x10000, RZ ;
        /*8db0*/                   PRMT R78, R18.reuse, 0x7632, R78 ;
        /*8dc0*/                   IMAD.U32 R79, R18, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8dd0*/                   FSEL R16, R36, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8de0*/                   IMAD.U32 R40, R40, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8df0*/                   FSEL R20, R37, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8e00*/                   MUFU.EX2 R34, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e10*/                   FSEL R17, R45, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8e20*/                   FMUL R40, R40, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e30*/                   FSEL R18, R68, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8e40*/              @!P1 FMUL R39, R39, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e50*/                   FSEL R21, R52, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8e60*/              @!P3 FMUL R42, R42, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e70*/                   FSEL R22, R69, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8e80*/                   FMUL R51, R51, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e90*/                   FSEL R23, R53, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ea0*/                   MUFU.EX2 R39, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8eb0*/                   FSEL R24, R93, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ec0*/                   FADD R53, R42, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8ed0*/                   FSEL R25, R77, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ee0*/              @!P2 FMUL R34, R34, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8ef0*/                   FSEL R26, R108, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8f00*/                   FMUL R55, R55, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f10*/                   FSEL R27, R84, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8f20*/                   FADD R42, R34, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f30*/                   FSEL R28, R109, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8f40*/                   FMUL R49, R49, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f50*/                   FSEL R29, R85, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8f60*/                   IMAD.U32 R50, R50, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f70*/                   FSEL R36, R125, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8f80*/              @!P1 FMUL R39, R39, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f90*/                   FSEL R31, R152, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8fa0*/                   IMAD.U32 R46, R46, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8fb0*/                   FSETP.GEU.AND P0, PT, R47, -126, PT ;
        /*8fc0*/                   FADD R52, R39, 1 ;
        /*8fd0*/                   FSETP.GEU.AND P4, PT, R40, -126, PT ;
        /*8fe0*/                   FMUL R50, R50, -1.4426950216293334961 ;
        /*8ff0*/                   FSETP.GT.AND P2, PT, R53, 8.50705917302346158658e+37, PT ;
        /*9000*/                   FMUL R46, R46, -1.4426950216293334961 ;
        /*9010*/                   FSETP.GT.AND P5, PT, R42, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9020*/                   IMAD.U32 R48, R48, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9030*/                   FSEL R68, R2, 1, P2 ;
        /*9040*/                   FMUL R63, R63, -1.4426950216293334961 ;
        /*9050*/                   FSETP.GEU.AND P1, PT, R49, -126, PT ;
        /*9060*/                   FMUL R48, R48, -1.4426950216293334961 ;
        /*9070*/                   FSETP.GT.AND P3, PT, R52, 8.50705917302346158658e+37, PT ;
        /*9080*/              @!P0 FMUL R47, R47, 0.5 ;
        /*9090*/                   FSEL R37, R2, 1, P5 ;
        /*90a0*/              @!P4 FMUL R40, R40, 0.5 ;
        /*90b0*/                   FSEL R57, R2, 1, P3 ;
        /*90c0*/               @P2 FMUL R53, R53, 0.25 ;
        /*90d0*/                   FSETP.GEU.AND P2, PT, R51, -126, PT ;
        /*90e0*/                   MUFU.EX2 R47, R47 ;
        /*90f0*/               @P5 FMUL R42, R42, 0.25 ;
        /*9100*/                   FSETP.GEU.AND P5, PT, R50, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9110*/                   IMAD.U32 R54, R54, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9120*/                   MUFU.EX2 R40, R40 ;
        /*9130*/              @!P1 FMUL R49, R49, 0.5 ;
        /*9140*/               @P3 FMUL R52, R52, 0.25 ;
        /*9150*/                   FSETP.GEU.AND P6, PT, R48, -126, PT ;
        /*9160*/                   FMUL R54, R54, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9170*/                   PRMT R58, R30.reuse, 0x7632, R58 ;
        /*9180*/                   IMAD.U32 R30, R30, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9190*/                   MUFU.EX2 R49, R49 ;
        /*91a0*/              @!P2 FMUL R51, R51, 0.5 ;
        /*91b0*/                   FMUL R61, R61, -1.4426950216293334961 ;
        /*91c0*/              @!P0 FMUL R47, R47, R47 ;
        /*91d0*/                   FSETP.GEU.AND P0, PT, R55, -126, PT ;
        /*91e0*/              @!P5 FMUL R50, R50, 0.5 ;
        /*91f0*/                   FMUL R30, R30, -1.4426950216293334961 ;
        /*9200*/              @!P4 FMUL R40, R40, R40 ;
        /*9210*/                   FSETP.GEU.AND P4, PT, R46, -126, PT ;
        /*9220*/                   MUFU.EX2 R51, R51 ;
        /*9230*/                   FADD R47, R47, 1 ;
        /*9240*/                   FADD R40, R40, 1 ;
        /*9250*/              @!P6 FMUL R48, R48, 0.5 ;
        /*9260*/                   MUFU.EX2 R50, R50 ;
        /*9270*/              @!P1 FMUL R49, R49, R49 ;
        /*9280*/                   FSETP.GEU.AND P1, PT, R30, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9290*/                   IMAD.U32 R59, R59, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*92a0*/              @!P0 FMUL R55, R55, 0.5 ;
        /*92b0*/                   FSETP.GT.AND P3, PT, R40, 8.50705917302346158658e+37, PT ;
        /*92c0*/                   MUFU.EX2 R48, R48 ;
        /*92d0*/                   FADD R49, R49, 1 ;
        /*92e0*/              @!P4 FMUL R46, R46, 0.5 ;
        /*92f0*/                   FSEL R39, R2, 1, P3 ;
        /*9300*/                   MUFU.EX2 R55, R55 ;
        /*9310*/              @!P2 FMUL R51, R51, R51 ;
        /*9320*/                   FMUL R65, R65, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9330*/                   IMAD.U32 R58, R58, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9340*/                   MUFU.EX2 R46, R46 ;
        /*9350*/                   FADD R51, R51, 1 ;
        /*9360*/              @!P5 FMUL R50, R50, R50 ;
        /*9370*/              @!P1 FMUL R30, R30, 0.5 ;
        /*9380*/               @P3 FMUL R40, R40, 0.25 ;
        /*9390*/                   FSETP.GT.AND P3, PT, R47, 8.50705917302346158658e+37, PT ;
        /*93a0*/              @!P6 FMUL R48, R48, R48 ;
        /*93b0*/                   FSETP.GT.AND P5, PT, R51, 8.50705917302346158658e+37, PT ;
        /*93c0*/                   FMUL R59, R59, -1.4426950216293334961 ;
        /*93d0*/                   FSEL R76, R2, 1, P3 ;
        /*93e0*/              @!P0 FMUL R55, R55, R55 ;
        /*93f0*/                   FSETP.GEU.AND P0, PT, R63, -126, PT ;
        /*9400*/                   MUFU.EX2 R30, R30 ;
        /*9410*/                   FSETP.GEU.AND P6, PT, R61, -126, PT ;
        /*9420*/              @!P4 FMUL R46, R46, R46 ;
        /*9430*/                   FSETP.GT.AND P4, PT, R49, 8.50705917302346158658e+37, PT ;
        /*9440*/                   FMUL R58, R58, -1.4426950216293334961 ;
        /*9450*/                   FSEL R82, R2, 1, P5 ;
        /*9460*/               @P3 FMUL R47, R47, 0.25 ;
        /*9470*/                   FSETP.GEU.AND P3, PT, R54, -126, PT ;
        /*9480*/               @P5 FMUL R51, R51, 0.25 ;
        /*9490*/                   FSETP.GEU.AND P5, PT, R65, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*94a0*/                   IMAD.U32 R66, R66, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*94b0*/                   FSEL R80, R2, 1, P4 ;
        /*94c0*/              @!P0 FMUL R63, R63, 0.5 ;
        /*94d0*/                   FSETP.GEU.AND P2, PT, R58, -126, PT ;
        /*94e0*/                   FMUL R66, R66, -1.4426950216293334961 ;
        /*94f0*/              @!P6 FMUL R61, R61, 0.5 ;
        /*9500*/               @P4 FMUL R49, R49, 0.25 ;
        /*9510*/                   FSETP.GEU.AND P4, PT, R59, -126, PT ;
        /*9520*/                   MUFU.EX2 R63, R63 ;
        /*9530*/              @!P1 FMUL R30, R30, R30 ;
        /*9540*/              @!P3 FMUL R54, R54, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9550*/                   IMAD.U32 R64, R64, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9560*/              @!P5 FMUL R65, R65, 0.5 ;
        /*9570*/                   MUFU.EX2 R61, R61 ;
        /*9580*/                   FADD R56, R30, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9590*/                   IMAD.U32 R62, R62, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*95a0*/              @!P2 FMUL R58, R58, 0.5 ;
        /*95b0*/                   MUFU.EX2 R54, R54 ;
        /*95c0*/                   FMUL R71, R71, -1.4426950216293334961 ;
        /*95d0*/                   FMUL R64, R64, -1.4426950216293334961 ;
        /*95e0*/              @!P4 FMUL R59, R59, 0.5 ;
        /*95f0*/                   MUFU.EX2 R65, R65 ;
        /*9600*/              @!P0 FMUL R63, R63, R63 ;
        /*9610*/                   FSETP.GEU.AND P0, PT, R66, -126, PT ;
        /*9620*/                   FMUL R62, R62, -1.4426950216293334961 ;
        /*9630*/                   MUFU.EX2 R58, R58 ;
        /*9640*/                   FADD R63, R63, 1 ;
        /*9650*/              @!P6 FMUL R61, R61, R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9660*/                   IMAD.U32 R72, R72, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9670*/                   MUFU.EX2 R59, R59 ;
        /*9680*/                   FSETP.GEU.AND P6, PT, R62, -126, PT ;
        /*9690*/              @!P3 FMUL R54, R54, R54 ;
        /*96a0*/                   FSETP.GT.AND P3, PT, R56, 8.50705917302346158658e+37, PT ;
        /*96b0*/                   FADD R61, R61, 1 ;
        /*96c0*/                   FMUL R73, R73, -1.4426950216293334961 ;
        /*96d0*/              @!P5 FMUL R65, R65, R65 ;
        /*96e0*/              @!P0 FMUL R66, R66, 0.5 ;
        /*96f0*/                   FSETP.GT.AND P5, PT, R63, 8.50705917302346158658e+37, PT ;
        /*9700*/                   FMUL R72, R72, -1.4426950216293334961 ;
        /*9710*/                   FSEL R84, R2, 1, P3 ;
        /*9720*/              @!P2 FMUL R58, R58, R58 ;
        /*9730*/                   FSETP.GT.AND P2, PT, R61, 8.50705917302346158658e+37, PT ;
        /*9740*/                   MUFU.EX2 R66, R66 ;
        /*9750*/              @!P4 FMUL R59, R59, R59 ;
        /*9760*/                   FSETP.GEU.AND P4, PT, R71, -126, PT ;
        /*9770*/               @P3 FMUL R56, R56, 0.25 ;
        /*9780*/                   FSETP.GEU.AND P3, PT, R64, -126, PT ;
        /*9790*/                   FADD R55, R55, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*97a0*/                   IMAD.U32 R70, R70, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*97b0*/                   FSEL R90, R2, 1, P5 ;
        /*97c0*/               @P5 FMUL R63, R63, 0.25 ;
        /*97d0*/                   FSETP.GEU.AND P5, PT, R73, -126, PT ;
        /*97e0*/                   FMUL R70, R70, -1.4426950216293334961 ;
        /*97f0*/                   FSETP.GT.AND P1, PT, R55, 8.50705917302346158658e+37, PT ;
        /*9800*/              @!P6 FMUL R62, R62, 0.5 ;
        /*9810*/               @P2 FMUL R61, R61, 0.25 ;
        /*9820*/              @!P0 FMUL R66, R66, R66 ;
        /*9830*/                   FSETP.GEU.AND P0, PT, R72, -126, PT ;
        /*9840*/              @!P4 FMUL R71, R71, 0.5 ;
        /*9850*/              @!P3 FMUL R64, R64, 0.5 ;
        /*9860*/                   FSEL R86, R2, 1, P2 ;
        /*9870*/                   FMUL R67, R67, -1.4426950216293334961 ;
        /*9880*/                   FSETP.GEU.AND P2, PT, R70, -126, PT ;
        /*9890*/                   MUFU.EX2 R62, R62 ;
        /*98a0*/              @!P5 FMUL R73, R73, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*98b0*/                   IMAD.U32 R74, R74, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*98c0*/               @P1 FMUL R55, R55, 0.25 ;
        /*98d0*/                   MUFU.EX2 R64, R64 ;
        /*98e0*/                   FSEL R77, R2, 1, P1 ;
        /*98f0*/                   FMUL R75, R75, -1.4426950216293334961 ;
        /*9900*/              @!P0 FMUL R72, R72, 0.5 ;
        /*9910*/                   MUFU.EX2 R71, R71 ;
        /*9920*/                   FSETP.GEU.AND P1, PT, R67, -126, PT ;
        /*9930*/                   FMUL R74, R74, -1.4426950216293334961 ;
        /*9940*/                   FADD R65, R65, 1 ;
        /*9950*/              @!P2 FMUL R70, R70, 0.5 ;
        /*9960*/                   MUFU.EX2 R73, R73 ;
        /*9970*/              @!P6 FMUL R62, R62, R62 ;
        /*9980*/                   FADD R46, R46, 1 ;
        /*9990*/                   FSETP.GT.AND P6, PT, R65, 8.50705917302346158658e+37, PT ;
        /*99a0*/                   MUFU.EX2 R72, R72 ;
        /*99b0*/              @!P3 FMUL R64, R64, R64 ;
        /*99c0*/                   FSETP.GEU.AND P3, PT, R75, -126, PT ;
        /*99d0*/                   FADD R48, R48, 1 ;
        /*99e0*/                   MUFU.EX2 R70, R70 ;
        /*99f0*/              @!P4 FMUL R71, R71, R71 ;
        /*9a00*/                   FSETP.GEU.AND P4, PT, R74, -126, PT ;
        /*9a10*/              @!P1 FMUL R67, R67, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9a20*/                   IMAD.U32 R78, R78, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9a30*/                   SHF.R.S32.HI R34, RZ, 0x2, R81 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9a40*/              @!P5 FMUL R73, R73, R73 ;
        /*9a50*/                   FSETP.GT.AND P5, PT, R46, 8.50705917302346158658e+37, PT ;
        /*9a60*/                   FMUL R79, R79, -1.4426950216293334961 ;
        /*9a70*/                   MUFU.EX2 R67, R67 ;
        /*9a80*/              @!P0 FMUL R72, R72, R72 ;
        /*9a90*/                   FSETP.GT.AND P0, PT, R48, 8.50705917302346158658e+37, PT ;
        /*9aa0*/                   FMUL R78, R78, -1.4426950216293334961 ;
        /*9ab0*/              @!P3 FMUL R75, R75, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9ac0*/                   SGXT R34, R34, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9ad0*/              @!P4 FMUL R74, R74, 0.5 ;
        /*9ae0*/               @P6 FMUL R65, R65, 0.25 ;
        /*9af0*/                   FSEL R94, R2, 1, P6 ;
        /*9b00*/              @!P2 FMUL R70, R70, R70 ;
        /*9b10*/                   FSETP.GEU.AND P6, PT, R79, -126, PT ;
        /*9b20*/                   MUFU.EX2 R75, R75 ;
        /*9b30*/                   FSETP.GEU.AND P2, PT, R78, -126, PT ;
        /*9b40*/                   FADD R54, R54, 1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*9b50*/                   LOP3.LUT R69, R81, 0x3, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9b60*/                   MUFU.EX2 R74, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9b70*/                   LOP3.LUT R34, R34, 0x210, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9b80*/                   FADD R58, R58, 1 ;
        /*9b90*/               @P5 FMUL R46, R46, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9ba0*/                   IMAD.SHL.U32 R30, R69.reuse, 0x20, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9bb0*/                   FSEL R43, R2, 1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9bc0*/                   IMAD R34, R69, 0x400, R34 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9bd0*/               @P0 FMUL R48, R48, 0.25 ;
        /*9be0*/                   MUFU.RCP R69, R51 ;
        /*9bf0*/              @!P1 FMUL R67, R67, R67 ;
        /*9c00*/                   FSETP.GT.AND P5, PT, R58, 8.50705917302346158658e+37, PT ;
        /*9c10*/                   FADD R50, R50, 1 ;
        /*9c20*/              @!P6 FMUL R79, R79, 0.5 ;
        /*9c30*/                   FADD R67, R67, 1 ;
        /*9c40*/              @!P2 FMUL R78, R78, 0.5 ;
        /*9c50*/              @!P3 FMUL R75, R75, R75 ;
        /*9c60*/              @!P4 FMUL R74, R74, R74 ;
        /*9c70*/                   FSEL R51, R2, 1, P0 ;
        /*9c80*/                   FADD R59, R59, 1 ;
        /*9c90*/                   FSETP.GT.AND P0, PT, R54, 8.50705917302346158658e+37, PT ;
        /*9ca0*/                   FADD R64, R64, 1 ;
        /*9cb0*/                   FSETP.GT.AND P3, PT, R50, 8.50705917302346158658e+37, PT ;
        /*9cc0*/                   MUFU.EX2 R79, R79 ;
        /*9cd0*/                   FSETP.GT.AND P4, PT, R67, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9ce0*/                   IMAD.U32 R44, R19, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9cf0*/               @P5 FMUL R58, R58, 0.25 ;
        /*9d00*/                   MUFU.EX2 R78, R78 ;
        /*9d10*/                   FADD R71, R71, 1 ;
        /*9d20*/                   FMUL R44, R44, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9d30*/                   IMAD.SHL.U32 R45, R3, 0x10, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9d40*/                   MUFU.RCP R83, R61 ;
        /*9d50*/                   FADD R73, R73, 1 ;
        /*9d60*/               @P0 FMUL R54, R54, 0.25 ;
        /*9d70*/                   FSETP.GEU.AND P1, PT, R44, -126, PT ;
        /*9d80*/                   FADD R62, R62, 1 ;
        /*9d90*/                   FADD R72, R72, 1 ;
        /*9da0*/               @P3 FMUL R50, R50, 0.25 ;
        /*9db0*/               @P4 FMUL R67, R67, 0.25 ;
        /*9dc0*/                   MUFU.RCP R85, R63 ;
        /*9dd0*/                   FSEL R61, R2, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9de0*/                   IMAD R3, R3, 0x80, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9df0*/                   FSETP.GT.AND P0, PT, R59, 8.50705917302346158658e+37, PT ;
        /*9e00*/                   FADD R66, R66, 1 ;
        /*9e10*/                   FADD R70, R70, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*9e20*/                   F2FP.BF16.F32.PACK_AB R10, R92, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9e30*/              @!P6 FMUL R79, R79, R79 ;
        /*9e40*/                   MUFU.RCP R60, R55 ;
        /*9e50*/                   FSEL R63, R2, 1, P5 ;
        /*9e60*/              @!P2 FMUL R78, R78, R78 ;
        /*9e70*/                   FSETP.GT.AND P5, PT, R64, 8.50705917302346158658e+37, PT ;
        /*9e80*/              @!P1 FMUL R44, R44, 0.5 ;
        /*9e90*/                   FSEL R92, R2, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*9ea0*/                   IMAD.SHL.U32 R41, R174, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9eb0*/                   LOP3.LUT R30, R30, R45, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9ec0*/                   MUFU.RCP R89, R67 ;
        /*9ed0*/                   FSEL R55, R2, 1, P3 ;
        /*9ee0*/               @P0 FMUL R59, R59, 0.25 ;
        /*9ef0*/                   FSETP.GT.AND P3, PT, R71, 8.50705917302346158658e+37, PT ;
        /*9f00*/                   FADD R75, R75, 1 ;
        /*9f10*/                   FSETP.GT.AND P6, PT, R62, 8.50705917302346158658e+37, PT ;
        /*9f20*/                   FADD R74, R74, 1 ;
        /*9f30*/                   FSETP.GT.AND P2, PT, R73, 8.50705917302346158658e+37, PT ;
        /*9f40*/               @P5 FMUL R64, R64, 0.25 ;
        /*9f50*/                   FSETP.GT.AND P4, PT, R72, 8.50705917302346158658e+37, PT ;
        /*9f60*/                   FADD R79, R79, 1 ;
        /*9f70*/                   FSEL R88, R2, 1, P0 ;
        /*9f80*/                   FADD R78, R78, 1 ;
        /*9f90*/                   FSEL R67, R2, 1, P5 ;
        /*9fa0*/                   MUFU.RCP R87, R65 ;
        /*9fb0*/                   FSETP.GT.AND P0, PT, R66, 8.50705917302346158658e+37, PT ;
        /*9fc0*/               @P3 FMUL R71, R71, 0.25 ;
        /*9fd0*/                   FSETP.GT.AND P5, PT, R70, 8.50705917302346158658e+37, PT ;
        /*9fe0*/               @P6 FMUL R62, R62, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*9ff0*/                   LOP3.LUT R45, R30, 0x20, R81.reuse, 0x78, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a000*/               @P2 FMUL R73, R73, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*a010*/                   SHF.R.S32.HI R30, RZ, 0x5, R81 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a020*/               @P4 FMUL R72, R72, 0.25 ;
        /*a030*/                   FSEL R65, R2, 1, P6 ;
        /*a040*/                   MUFU.EX2 R44, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*a050*/                   SGXT R30, R30, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a060*/                   FMUL R85, R85, R90 ;
        /*a070*/                   FSEL R96, R2, 1, P3 ;
        /*a080*/                   MUFU.RCP R91, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*a090*/                   LOP3.LUT R103, R30, 0x210, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a0a0*/               @P0 FMUL R66, R66, 0.25 ;
        /*a0b0*/                   FSEL R98, R2, 1, P2 ;
        /*a0c0*/               @P5 FMUL R70, R70, 0.25 ;
        /*a0d0*/                   FSEL R95, R2, 1, P4 ;
        /*a0e0*/                   FMUL R69, R69, R82 ;
        /*a0f0*/                   FSETP.GT.AND P6, PT, R75, 8.50705917302346158658e+37, PT ;
        /*a100*/                   MUFU.RCP R81, R56 ;
        /*a110*/                   FSETP.GT.AND P3, PT, R74, 8.50705917302346158658e+37, PT ;
        /*a120*/              @!P1 FMUL R44, R44, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*a130*/                   IADD3 R30, P4, P2, R0, UR4, R41.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a140*/                   FMUL R60, R60, R77 ;
        /*a150*/                   FSEL R71, R2, 1, P0 ;
        /*a160*/                   FADD R44, R44, 1 ;
        /*a170*/                   FSEL R93, R2, 1, P5 ;
        /*a180*/                   MUFU.RCP R56, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*a190*/                   PRMT R41, R19, 0x7632, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a1a0*/                   FMUL R83, R83, R86 ;
        /*a1b0*/                   FSETP.GT.AND P0, PT, R79, 8.50705917302346158658e+37, PT ;
        /*a1c0*/               @P6 FMUL R75, R75, 0.25 ;
        /*a1d0*/                   FSETP.GT.AND P5, PT, R78, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*a1e0*/                   IMAD.U32 R41, R41, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a1f0*/                   LOP3.LUT R45, R34, R45, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a200*/               @P3 FMUL R74, R74, 0.25 ;
        /*a210*/                   FSEL R100, R2.reuse, 1, P6 ;
        /*a220*/                   FMUL R41, R41, -1.4426950216293334961 ;
        /*a230*/                   FSEL R97, R2, 1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a240*/                   STS.128 [R45+UR5], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*a250*/                   IADD3 R34, P3, P6, R0, UR4, R99 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a260*/                   MUFU.RCP R53, R53 ;
        /*a270*/                   FSEL R102, R2.reuse, 1, P0 ;
        /*a280*/               @P0 FMUL R79, R79, 0.25 ;
        /*a290*/                   FSEL R99, R2, 1, P5 ;
        /*a2a0*/               @P5 FMUL R78, R78, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a2b0*/                   F2FP.BF16.F32.PACK_AB R16, R16, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a2c0*/                   FMUL R39, R56, R39 ;
        /*a2d0*/                   FSETP.GEU.AND P1, PT, R41, -126, PT ;
        /*a2e0*/                   MUFU.RCP R52, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*a2f0*/                   IADD3 R40, P0, P5, R0, UR4, R101 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a300*/                   FMUL R81, R81, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a310*/                   F2FP.BF16.F32.PACK_AB R20, R20, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a320*/                   FMUL R87, R87, R94 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a330*/                   F2FP.BF16.F32.PACK_AB R13, R14, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a340*/                   FMUL R89, R89, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a350*/                   LOP3.LUT R4, R3, R103, R4, 0x1e, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a360*/                   MUFU.RCP R42, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a370*/                   F2FP.BF16.F32.PACK_AB R17, R18, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a380*/                   FMUL R53, R53, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a390*/                   F2FP.BF16.F32.PACK_AB R14, R24, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a3a0*/              @!P1 FMUL R41, R41, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a3b0*/                   F2FP.BF16.F32.PACK_AB R15, R33, R36 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a3c0*/                   FMUL R91, R91, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a3d0*/                   LOP3.LUT R0, R45, 0x10, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a3e0*/                   MUFU.RCP R48, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a3f0*/                   F2FP.BF16.F32.PACK_AB R21, R22, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a400*/                   FMUL R52, R52, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a410*/                   F2FP.BF16.F32.PACK_AB R18, R26, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a420*/                   STS.128 [R0+UR5], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a430*/                   F2FP.BF16.F32.PACK_AB R19, R31, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*a440*/                   IMAD.HI R174, R174, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a450*/                   LOP3.LUT R3, R45.reuse, 0x40, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a460*/                   MUFU.EX2 R41, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a470*/                   F2FP.BF16.F32.PACK_AB R22, R28, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a480*/                   FMUL R37, R42, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*a490*/                   F2FP.BF16.F32.PACK_AB R23, R32, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a4a0*/                   STS.128 [R3+UR5], R16 ;
        /*a4b0*/                   LOP3.LUT R45, R45, 0x50, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a4c0*/                   MUFU.RCP R50, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a4d0*/                   STS.128 [R45+UR5], R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a4e0*/                   FMUL R48, R48, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a4f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a500*/              @!P1 FMUL R41, R41, R41 ;
        /*a510*/                   FSETP.GT.AND P1, PT, R44, 8.50705917302346158658e+37, PT ;
        /*a520*/                   FADD R41, R41, 1 ;
        /*a530*/                   FSEL R3, R2, 1, P1 ;
        /*a540*/                   MUFU.RCP R54, R54 ;
        /*a550*/                   FMUL R50, R50, R55 ;
        /*a560*/               @P1 FMUL R44, R44, 0.25 ;
        /*a570*/                   FSETP.GT.AND P1, PT, R41.reuse, 8.50705917302346158658e+37, PT ;
        /*a580*/                   MUFU.RCP R47, R47 ;
        /*a590*/                   FSEL R2, R2, 1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a5a0*/                   LDSM.16.MT88.4 R12, [R4+UR5+0x80] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a5b0*/                   MUFU.RCP R44, R44 ;
        /*a5c0*/                   FMUL R54, R54, R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a5d0*/                   LDSM.16.MT88.4 R20, [R4+UR5+0x180] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a5e0*/               @P1 FMUL R41, R41, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a5f0*/                   LDSM.16.MT88.4 R8, [R4+UR5] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a600*/                   MUFU.RCP R49, R49 ;
        /*a610*/                   FMUL R47, R47, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*a620*/                   LDSM.16.MT88.4 R16, [R4+UR5+0x100] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a630*/                   MUFU.RCP R46, R46 ;
        /*a640*/                   FMUL R3, R44, R3 ;
        /*a650*/                   MUFU.RCP R58, R58 ;
        /*a660*/                   FMUL R49, R49, R80 ;
        /*a670*/                   MUFU.RCP R59, R59 ;
        /*a680*/                   FMUL R43, R46, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a690*/                   PRMT R28, R13, 0x7632, R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a6a0*/                   MUFU.RCP R62, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a6b0*/                   PRMT R27, R12, 0x7632, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a6c0*/                   FMUL R58, R58, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a6d0*/                   IMAD.U32 R68, R23.reuse, 0x10000, RZ ;
        /*a6e0*/                   PRMT R57, R23, 0x7632, R57 ;
        /*a6f0*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
        /*a700*/                   PRMT R29, R14, 0x7632, R29 ;
        /*a710*/                   IMAD.U32 R5, R8.reuse, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a720*/                   MUFU.RCP R64, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a730*/                   PRMT R0, R8, 0x7632, R0 ;
        /*a740*/                   IMAD.U32 R8, R9.reuse, 0x10000, RZ ;
        /*a750*/                   PRMT R4, R9, 0x7632, R4 ;
        /*a760*/                   FMUL R23, R3, R68 ;
        /*a770*/                   PRMT R24, R10, 0x7632, R24 ;
        /*a780*/                   IMAD.U32 R3, R28, 0x10000, RZ ;
        /*a790*/                   PRMT R25, R11, 0x7632, R25 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a7a0*/                   MUFU.RCP R66, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a7b0*/                   PRMT R31, R15, 0x7632, R31 ;
        /*a7c0*/                   IMAD.U32 R10, R10, 0x10000, RZ ;
        /*a7d0*/                   PRMT R33, R16.reuse, 0x7632, R33 ;
        /*a7e0*/                   IMAD.U32 R26, R11, 0x10000, RZ ;
        /*a7f0*/                   PRMT R35, R17, 0x7632, R35 ;
        /*a800*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
        /*a810*/                   PRMT R38, R18, 0x7632, R38 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a820*/                   MUFU.RCP R70, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a830*/                   PRMT R42, R19, 0x7632, R42 ;
        /*a840*/                   FMUL R9, R53, R8 ;
        /*a850*/                   PRMT R45, R20, 0x7632, R45 ;
        /*a860*/                   IMAD.U32 R0, R0, 0x10000, RZ ;
        /*a870*/                   PRMT R51, R21, 0x7632, R51 ;
        /*a880*/                   IMAD.U32 R4, R4, 0x10000, RZ ;
        /*a890*/                   PRMT R55, R22, 0x7632, R55 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a8a0*/                   MUFU.RCP R73, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a8b0*/                   IMAD.U32 R24, R24, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a8c0*/                   FMUL R59, R59, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a8d0*/                   IMAD.U32 R25, R25, 0x10000, RZ ;
        /*a8e0*/                   FMUL R54, R54, R3 ;
        /*a8f0*/                   IMAD.U32 R13, R13, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a900*/                   FMUL R62, R62, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a910*/                   IMAD.U32 R14, R14, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a920*/                   MUFU.RCP R75, R75 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a930*/                   IMAD.U32 R32, R15, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a940*/                   FMUL R64, R64, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a950*/                   IMAD.U32 R46, R19, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a960*/                   FMUL R66, R66, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a970*/                   IMAD.U32 R27, R27, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a980*/                   FMUL R70, R70, R93 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a990*/                   IMAD.U32 R29, R29, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a9a0*/                   MUFU.RCP R79, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a9b0*/                   IMAD.U32 R8, R31, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a9c0*/                   FMUL R73, R73, R98 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*a9d0*/                   IMAD.U32 R36, R17, 0x10000, RZ ;
        /*a9e0*/                   FMUL R5, R52, R5 ;
        /*a9f0*/                   IMAD.U32 R18, R18, 0x10000, RZ ;
        /*aa00*/                   FMUL R10, R47, R10 ;
        /*aa10*/                   IMAD.U32 R33, R33, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*aa20*/                   MUFU.RCP R72, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*aa30*/                   IMAD.U32 R35, R35, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*aa40*/                   FMUL R75, R75, R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*aa50*/                   IMAD.U32 R3, R38, 0x10000, RZ ;
        /*aa60*/                   FMUL R11, R49, R26 ;
        /*aa70*/                   IMAD.U32 R19, R42, 0x10000, RZ ;
        /*aa80*/                   FMUL R85, R85, R16 ;
        /*aa90*/                   IMAD.U32 R20, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*aaa0*/                   MUFU.RCP R74, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*aab0*/                   IMAD.U32 R56, R21, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*aac0*/                   FMUL R79, R79, R102 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*aad0*/                   IMAD.U32 R22, R22, 0x10000, RZ ;
        /*aae0*/                   FMUL R0, R37, R0 ;
        /*aaf0*/                   IMAD.U32 R45, R45, 0x10000, RZ ;
        /*ab00*/                   FMUL R4, R39, R4 ;
        /*ab10*/                   IMAD.U32 R51, R51, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ab20*/                   MUFU.RCP R78, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ab30*/                   IMAD.U32 R55, R55, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ab40*/                   FMUL R72, R72, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ab50*/                   IMAD.U32 R57, R57, 0x10000, RZ ;
        /*ab60*/                   FMUL R43, R43, R24 ;
        /*ab70*/                   FMUL R48, R48, R25 ;
        /*ab80*/                   FMUL R12, R69, R12 ;
        /*ab90*/                   FMUL R13, R60, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*aba0*/                   MUFU.RCP R41, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*abb0*/                   FMUL R14, R81, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*abc0*/                   FMUL R74, R74, R97 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*abd0*/                   FMUL R15, R83, R32 ;
        /*abe0*/                   FMUL R27, R50, R27 ;
        /*abf0*/                   FMUL R29, R58, R29 ;
        /*ac00*/                   FMUL R16, R59, R8 ;
        /*ac10*/                   FMUL R17, R87, R36 ;
        /*ac20*/                   FMUL R18, R89, R18 ;
        /*ac30*/                   FMUL R46, R91, R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ac40*/                   FMUL R78, R78, R99 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ac50*/                   FMUL R62, R62, R33 ;
        /*ac60*/                   FMUL R64, R64, R35 ;
        /*ac70*/                   FMUL R3, R66, R3 ;
        /*ac80*/                   FMUL R19, R70, R19 ;
        /*ac90*/                   FMUL R20, R73, R20 ;
        /*aca0*/                   FMUL R21, R75, R56 ;
        /*acb0*/                   FMUL R22, R79, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*acc0*/                   FMUL R2, R41, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*acd0*/                   FMUL R45, R72, R45 ;
        /*ace0*/                   FMUL R74, R74, R51 ;
        /*acf0*/                   FMUL R55, R78, R55 ;
        /*ad00*/                   FMUL R2, R2, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*ad10*/                   F2FP.BF16.F32.PACK_AB R8, R0, R5 ;
        /*ad20*/                   F2FP.BF16.F32.PACK_AB R9, R4, R9 ;
        /*ad30*/                   F2FP.BF16.F32.PACK_AB R10, R43, R10 ;
        /*ad40*/                   F2FP.BF16.F32.PACK_AB R11, R48, R11 ;
        /*ad50*/                   F2FP.BF16.F32.PACK_AB R12, R27, R12 ;
        /*ad60*/                   F2FP.BF16.F32.PACK_AB R13, R54, R13 ;
        /*ad70*/                   STG.E.128 desc[UR18][R6.64], R8 ;
        /*ad80*/                   F2FP.BF16.F32.PACK_AB R14, R29, R14 ;
        /*ad90*/                   F2FP.BF16.F32.PACK_AB R15, R16, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ada0*/                   IADD3.X R31, PT, PT, RZ, UR8, R174, P4, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*adb0*/                   F2FP.BF16.F32.PACK_AB R16, R62, R85 ;
        /*adc0*/                   F2FP.BF16.F32.PACK_AB R17, R64, R17 ;
        /*add0*/                   STG.E.128 desc[UR18][R30.64], R12 ;
        /*ade0*/                   F2FP.BF16.F32.PACK_AB R18, R3, R18 ;
        /*adf0*/                   F2FP.BF16.F32.PACK_AB R19, R19, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ae00*/                   IADD3.X R35, PT, PT, RZ, UR8, R173, P3, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*ae10*/                   F2FP.BF16.F32.PACK_AB R20, R45, R20 ;
        /*ae20*/                   F2FP.BF16.F32.PACK_AB R21, R74, R21 ;
        /*ae30*/                   STG.E.128 desc[UR18][R34.64], R16 ;
        /*ae40*/                   F2FP.BF16.F32.PACK_AB R22, R55, R22 ;
        /*ae50*/                   F2FP.BF16.F32.PACK_AB R23, R2, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ae60*/                   IADD3.X R41, PT, PT, RZ, UR8, R172, P0, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*ae70*/                   STG.E.128 desc[UR18][R40.64], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*ae80*/                   EXIT ;
.L_x_3:
        /*ae90*/                   BRA `(.L_x_3);
        /*aea0*/                   NOP;
        /*aeb0*/                   NOP;
        /*aec0*/                   NOP;
        /*aed0*/                   NOP;
        /*aee0*/                   NOP;
        /*aef0*/                   NOP;
        /*af00*/                   NOP;
        /*af10*/                   NOP;
        /*af20*/                   NOP;
        /*af30*/                   NOP;
        /*af40*/                   NOP;
        /*af50*/                   NOP;
        /*af60*/                   NOP;
        /*af70*/                   NOP;
.L_x_4:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
