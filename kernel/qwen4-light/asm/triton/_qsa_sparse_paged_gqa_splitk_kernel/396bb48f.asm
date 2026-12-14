// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_sparse_paged_gqa_splitk_kernel/396bb48f.ptx
// PTX SHA-256 ebe23eb798ad6c5592cb08c12e516cc736c775b214e3bb55e14c5c4dd71ed5d3
// Resources are 187 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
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
        .size           _qsa_sparse_paged_gqa_splitk_kernel,(.L_x_3 - _qsa_sparse_paged_gqa_splitk_kernel)
        .other          _qsa_sparse_paged_gqa_splitk_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_sparse_paged_gqa_splitk_kernel:
.text._qsa_sparse_paged_gqa_splitk_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 136
        /*0010*/                   S2UR UR4, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0020*/                   LDCU.128 UR8, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 140
        /*0030*/                   ACQBULK ;
        /*0040*/                   LDCU.64 UR24, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*0050*/                   S2UR UR5, SR_CTAID.Z ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0060*/                   LDCU.64 UR14, c[0x0][0x400] ;
        /*0070*/                   LDCU.64 UR12, c[0x0][0x398] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0080*/                   IMAD.MOV.U32 R6, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0090*/                   LDCU.64 UR16, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*00a0*/                   ULEA UR8, UP0, UR4, UR8, 0x3 ;
        /*00b0*/                   ULEA.HI.X UR9, UR4, UR9, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*00c0*/                   IMAD.U32 R2, RZ, RZ, UR8 ;
        /*00d0*/                   IMAD.U32 R3, RZ, RZ, UR9 ;
        /*00e0*/                   LDG.E R2, desc[UR24][R2.64] ;
	// Resolve request and live selected-token count. Physical-selection and logical-selection specializations have different addressing.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*00f0*/                   LDCU.64 UR8, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0100*/                   USHF.L.U32 UR37, UR5, 0x6, URZ ;
        /*0110*/                   IMAD.U32 R7, RZ, RZ, UR37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0120*/                   ULEA UR7, UP0, UR4, UR8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0130*/                   UIMAD UR8, UR4, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0140*/                   ULEA.HI.X UR9, UR4, UR9, URZ, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0150*/                   IMAD.U32 R3, RZ, RZ, UR9 ;
        /*0160*/                   LDCU UR9, c[0x0][0x420] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0170*/                   IADD3 R0, PT, PT, R2, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0180*/                   IMAD.U32 R2, RZ, RZ, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0190*/                   ULEA UR7, UP0, UR8, UR12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*01a0*/                   IMNMX R171, RZ, R0, !PT ;
        /*01b0*/                   LDG.E R2, desc[UR24][R2.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*01c0*/                   SHF.R.U32.HI R0, RZ, 0x2, R171 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*01d0*/                   IMNMX.U32 R172, R0, 0x200, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*01e0*/                   S2R R0, SR_TID.X ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*01f0*/                   IMAD.SHL.U32 R172, R172, 0x4, RZ ;
        /*0200*/                   LOP3.LUT R4, R172, 0x3, R171, 0xf8, !PT ;
        /*0210*/                   R2UR UR6, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0220*/                   UIADD3 UR6, UPT, UPT, UR6, 0x3f, URZ ;
        /*0230*/                   USHF.R.U32.HI UR6, URZ, 0x6, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0240*/                   LOP3.LUT R7, R7, 0x3f, R0, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*0250*/                   UISETP.GE.U32.AND UP1, UPT, UR5, UR6, UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0260*/                   SHF.R.U32.HI R4, RZ, 0x2, R7 ;
        /*0270*/                   PLOP3.LUT P0, PT, PT, PT, UP1, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*0280*/                   IMNMX.U32 R5, R4, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0290*/                   ISETP.LT.U32.AND P0, PT, R7, R172, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*02a0*/                   ULEA.HI.X.SX32 UR8, UR8, UR13, 0x2, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*02b0*/                   LEA R4, P1, R5, UR7, 0x2 ;
        /*02c0*/                   LEA.HI.X R5, R5, UR8, RZ, 0x2, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*02d0*/               @P0 LDG.E R6, desc[UR24][R4.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*02e0*/                   ISETP.GE.U32.AND P0, PT, R7, R172, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*02f0*/                   LOP3.LUT R9, R0, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0300*/                   UIADD3 UR13, UPT, UPT, UR9, -0x1, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 266
        /*0310*/                   LOP3.LUT R15, R171.reuse, 0x7ffffffc, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*0320*/                   LOP3.LUT R171, R171, 0x3, RZ, 0xc0, !PT ;
        /*0330*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*0340*/                   SHF.R.U32.HI R10, RZ, 0x5, R0 ;
        /*0350*/                   SGXT.U32 R10, R10, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0360*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0370*/                   R2UR UR14, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*0380*/                   IMAD.IADD R2, R7, 0x1, -R172 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0390*/                   UISETP.LT.AND UP0, UPT, URZ, UR14, UPT ;
        /*03a0*/                   USEL UR12, URZ, UR14, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 193
        /*03b0*/                   UISETP.GE.AND UP0, UPT, UR14, UR9, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*03c0*/                   S2UR UR9, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*03d0*/                   UISETP.LT.AND UP2, UPT, UR12, UR13, UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*03e0*/                   ISETP.GE.AND P1, PT, R2, R171, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*03f0*/                   USEL UR12, UR12, UR13, UP2 ;
        /*0400*/                   UISETP.GT.AND UP0, UPT, UR14, -0x1, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0410*/                   UIMAD UR12, UR12, UR15, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0420*/                   LDCU.64 UR14, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0430*/                   ULEA UR10, UP2, UR12, UR10, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0440*/                   IMAD R6, R6, 0x4, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*0450*/               @P0 IMAD.IADD R6, R15, 0x1, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0460*/                   IMNMX R6, R6, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*0470*/               @P0 SEL R6, R6, 0xffffffff, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0480*/                   IMNMX R12, RZ, R6, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 192
        /*0490*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*04a0*/                   IMAD.HI.U32 R2, R12, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*04b0*/                   USHF.L.U32 UR18, UR9, 0x3, URZ ;
        /*04c0*/                   ISETP.LT.U32.AND P0, PT, R6, 0x100100, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*04d0*/                   SHF.R.U32.HI R21, RZ, 0xa, R2 ;
        /*04e0*/                   ISETP.LT.U32.AND P1, PT, R3, UR6, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*04f0*/                   IMAD.U32 R7, RZ, RZ, UR18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0500*/                   IMNMX.U32 R3, R21, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0510*/                   ULEA.HI.X.SX32 UR11, UR12, UR11, 0x2, UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0520*/                   LOP3.LUT R4, R10.reuse, UR18, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0530*/                   UIMAD UR12, UR4, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0540*/                   LEA R2, P2, R3, UR10, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*0550*/                   LDCU UR14, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0560*/                   LOP3.LUT R5, R10, 0x2, R7, 0xfe, !PT ;
        /*0570*/                   LOP3.LUT R6, R10.reuse, 0x4, R7.reuse, 0xfe, !PT ;
        /*0580*/                   LOP3.LUT R7, R10, 0x6, R7, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0590*/                   ULEA UR13, UP2, UR12, UR16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*05a0*/                   LEA.HI.X R3, R3, UR11, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*05b0*/                   IMAD R9, R4, UR15, RZ ;
        /*05c0*/                   IMAD R5, R5, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*05d0*/                   ULEA.HI.X.SX32 UR12, UR12, UR17, 0x1, UP2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*05e0*/                   IMAD R11, R6, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*05f0*/                   LOP3.LUT R6, R0, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0600*/                   LDCU.64 UR16, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0610*/                   LEA R4, P2, R5, UR13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0620*/                   IMAD R7, R7, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0630*/                   LEA R8, P3, R11, UR13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*0640*/                   IMAD.SHL.U32 R13, R6, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0650*/                   LEA.HI.X.SX32 R5, R5, UR12, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0660*/                   LDCU UR15, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0670*/                   LEA R16, P4, R7.reuse, UR13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0680*/               @P1 LDG.E R14, desc[UR24][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0690*/                   LEA.HI.X.SX32 R17, R7, UR12, 0x1, P4 ;
        /*06a0*/                   LEA R2, P1, R9, UR13, 0x1 ;
        /*06b0*/                   LEA.HI.X.SX32 R3, R9, UR12, 0x1, P1 ;
        /*06c0*/                   LEA.HI.X.SX32 R9, R11, UR12, 0x1, P3 ;
        /*06d0*/                   IMAD.WIDE.U32 R4, R13, 0x2, R4 ;
        /*06e0*/                   IMAD.WIDE.U32 R2, R13.reuse, 0x2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*06f0*/                   LDG.E.128 R28, desc[UR24][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0700*/                   IMAD.WIDE.U32 R8, R13.reuse, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0710*/                   LDG.E.128 R24, desc[UR24][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0720*/                   IMAD.WIDE.U32 R16, R13, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0730*/                   LDG.E.128 R32, desc[UR24][R8.64] ;
        /*0740*/                   LDG.E.128 R16, desc[UR24][R16.64] ;
        /*0750*/                   S2UR UR13, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*0760*/                   LOP3.LUT R7, R0, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0770*/                   UMOV UR12, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*0780*/                   R2UR UR42, R7 ;
        /*0790*/                   SHF.R.S32.HI R7, RZ, 0x5, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07a0*/                   IMAD.SHL.U32 R3, R6, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*07b0*/                   SGXT R2, R7, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07c0*/                   LOP3.LUT R170, R3, 0x210, R2, 0x78, !PT ;
        /*07d0*/                   ULEA UR12, UR13, UR12, 0x18 ;
	// Read one grouped query per split. This load precedes the tile loop even when a split has no live tiles.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*07e0*/                   LOP3.LUT R169, R170.reuse, 0x420, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*07f0*/                   LDCU UR13, c[0x0][0x3f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0800*/                   LOP3.LUT R168, R170, 0x840, RZ, 0x3c, !PT ;
	// Read K, then V, at selected physical addresses. Permuted addresses, shared-layout staging and wide accumulators increase resource pressure.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0810*/                   LEA R5, R6, UR12, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0820*/                   LOP3.LUT R23, R170, 0xc60, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0830*/                   IMAD.IADD R22, R10, 0x1, R5 ;
        /*0840*/                   ULEA.HI UR43, UR42, UR12, URZ, 0x1c ;
        /*0850*/                   LOP3.LUT R2, R0.reuse, 0x30, RZ, 0xc0, !PT ;
        /*0860*/                   IMAD.SHL.U32 R4, R0.reuse, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*0870*/                   IMAD R84, R21, -0x440, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0880*/                   LOP3.LUT R7, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0890*/                   UIMAD UR13, UR9, UR13, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*08a0*/                   USHF.L.U32 UR45, UR13, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*08b0*/                   ISETP.GE.AND P1, PT, R14.reuse, UR14, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*08c0*/                   LDCU UR14, c[0x0][0x3e8] ;
        /*08d0*/                   ISETP.GT.AND P1, PT, R14, -0x1, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*08e0*/                   PLOP3.LUT P0, PT, P1, P0, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*08f0*/                   SEL R11, RZ, 0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0900*/                   STS.128 [R170+UR12+0x10000], R24 ;
        /*0910*/                   STS.128 [R169+UR12+0x10000], R28 ;
        /*0920*/                   STS.128 [R168+UR12+0x10000], R32 ;
        /*0930*/                   STS.128 [R23+UR12+0x10000], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0940*/                   STS.U8 [R22+0x11000], R11 ;
        /*0950*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0960*/                   IMNMX R9, RZ, R14, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0970*/                   USHF.R.S32.HI UR44, URZ, 0x1f, UR14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0980*/                   LEA R16, R2, UR12, 0x3 ;
        /*0990*/                   LOP3.LUT R2, R4, 0x38, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*09a0*/                   IMAD.WIDE.U32 R4, R9.reuse, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*09b0*/                   LDS.U8 R3, [UR43+0x11000] ;
        /*09c0*/                   LDS.U8 R20, [UR43+0x11004] ;
        /*09d0*/                   LDS.U8 R8, [UR43+0x11001] ;
        /*09e0*/                   LDS.U8 R24, [UR43+0x11005] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*09f0*/                   IMAD R21, R9, UR44, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0a00*/                   LEA R19, P1, R4, UR16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0a10*/                   IMAD R5, R84, UR15, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0a20*/                   LDS.U8 R25, [UR43+0x11008] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0a30*/                   LEA.HI.X R12, R4, UR17, R21, 0x1, P1 ;
        /*0a40*/                   IMAD.SHL.U32 R4, R5, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0a50*/                   LDS.U8 R14, [UR43+0x11009] ;
        /*0a60*/                   IMAD R17, R7, 0x40, R16 ;
        /*0a70*/                   LDS.U8 R26, [UR43+0x11010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0a80*/                   IADD3 R4, P2, P3, R4, UR45, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0a90*/                   LDS.U8 R16, [UR43+0x1100c] ;
        /*0aa0*/                   LDS.U8 R18, [UR43+0x1100d] ;
        /*0ab0*/                   IMAD.IADD R2, R2, 0x1, R17 ;
        /*0ac0*/                   LDS.U8 R19, [UR43+0x11018] ;
        /*0ad0*/                   LDS.U8 R17, [UR43+0x11014] ;
        /*0ae0*/                   LOP3.LUT P1, RZ, R3, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0af0*/                   UIMAD.WIDE UR14, UR13, 0x2, URZ ;
        /*0b00*/                   IMAD.HI R5, R5, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0b10*/                   LDS.U8 R21, [UR43+0x11015] ;
        /*0b20*/                   SEL R27, RZ, 0x10, !P1 ;
        /*0b30*/                   LOP3.LUT P1, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*0b40*/                   LDS.U8 R3, [UR43+0x11011] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0b50*/                   IADD3.X R5, PT, PT, R5, UR15, R12, P2, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0b60*/                   LOP3.LUT P3, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*0b70*/                   LDS.U8 R12, [UR43+0x1101c] ;
        /*0b80*/                   LOP3.LUT P4, RZ, R24, 0x1, RZ, 0xc0, !PT ;
        /*0b90*/                   SEL R24, RZ, 0x10, !P1 ;
        /*0ba0*/                   LDS.U8 R8, [UR43+0x11019] ;
        /*0bb0*/                   SEL R20, RZ, 0x10, !P3 ;
        /*0bc0*/                   R2UR UR30, R24 ;
        /*0bd0*/                   LDS.U8 R24, [UR43+0x11020] ;
        /*0be0*/                   LOP3.LUT P2, RZ, R25, 0x1, RZ, 0xc0, !PT ;
        /*0bf0*/                   R2UR UR26, R20 ;
        /*0c00*/                   LDS.U8 R20, [UR43+0x1101d] ;
        /*0c10*/                   R2UR UR20, R27 ;
        /*0c20*/                   LOP3.LUT P3, RZ, R14, 0x1, RZ, 0xc0, !PT ;
        /*0c30*/                   SEL R25, RZ, 0x10, !P4 ;
        /*0c40*/                   LDS.U8 R14, [UR43+0x11021] ;
        /*0c50*/                   SEL R27, RZ, 0x10, !P2 ;
        /*0c60*/                   LOP3.LUT P2, RZ, R26, 0x1, RZ, 0xc0, !PT ;
        /*0c70*/                   R2UR UR34, R25 ;
        /*0c80*/                   LOP3.LUT P1, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*0c90*/                   LOP3.LUT P4, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*0ca0*/                   LDS.U8 R16, [UR43+0x11024] ;
        /*0cb0*/                   SEL R25, RZ, 0x10, !P2 ;
        /*0cc0*/                   LOP3.LUT P2, RZ, R19, 0x1, RZ, 0xc0, !PT ;
        /*0cd0*/                   LDS.U8 R18, [UR43+0x11025] ;
        /*0ce0*/                   R2UR UR39, R27 ;
        /*0cf0*/                   SEL R27, RZ, 0x10, !P1 ;
        /*0d00*/                   LDS.U8 R19, [UR43+0x1102c] ;
        /*0d10*/                   LOP3.LUT P1, RZ, R17, 0x1, RZ, 0xc0, !PT ;
        /*0d20*/                   LDS.U8 R17, [UR43+0x11029] ;
        /*0d30*/                   SEL R28, RZ, 0x10, !P4 ;
        /*0d40*/                   LOP3.LUT P4, RZ, R21, 0x1, RZ, 0xc0, !PT ;
        /*0d50*/                   R2UR UR15, R28 ;
        /*0d60*/                   LDS.U8 R21, [UR43+0x1102d] ;
        /*0d70*/                   SEL R26, RZ, 0x10, !P3 ;
        /*0d80*/                   SEL R28, RZ, 0x10, !P2 ;
        /*0d90*/                   LOP3.LUT P3, RZ, R3, 0x1, RZ, 0xc0, !PT ;
        /*0da0*/                   LOP3.LUT P2, RZ, R24, 0x1, RZ, 0xc0, !PT ;
        /*0db0*/                   LDS.U8 R3, [UR43+0x11028] ;
        /*0dc0*/                   R2UR UR51, R27 ;
        /*0dd0*/                   SEL R27, RZ, 0x10, !P4 ;
        /*0de0*/                   R2UR UR21, R25 ;
        /*0df0*/                   LOP3.LUT P4, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*0e00*/                   SEL R25, RZ, 0x10, !P3 ;
        /*0e10*/                   SEL R20, RZ, 0x10, !P2 ;
        /*0e20*/                   LOP3.LUT P3, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*0e30*/                   LOP3.LUT P2, RZ, R14, 0x1, RZ, 0xc0, !PT ;
        /*0e40*/                   LDS.U8 R8, [UR43+0x11030] ;
        /*0e50*/                   SEL R24, RZ, 0x10, !P3 ;
        /*0e60*/                   SEL R14, RZ, 0x10, !P2 ;
        /*0e70*/                   LOP3.LUT P3, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*0e80*/                   LOP3.LUT P2, RZ, R19, 0x1, RZ, 0xc0, !PT ;
        /*0e90*/                   LDS.U8 R18, [UR43+0x11039] ;
        /*0ea0*/                   R2UR UR28, R14 ;
        /*0eb0*/                   R2UR UR47, R26 ;
        /*0ec0*/                   SEL R14, RZ, 0x10, !P3 ;
        /*0ed0*/                   SEL R26, RZ, 0x10, !P1 ;
        /*0ee0*/                   LOP3.LUT P3, RZ, R17, 0x1, RZ, 0xc0, !PT ;
        /*0ef0*/                   LOP3.LUT P1, RZ, R12, 0x1, RZ, 0xc0, !PT ;
        /*0f00*/                   SEL R17, RZ, 0x10, !P2 ;
        /*0f10*/                   LDS.U8 R12, [UR43+0x11031] ;
        /*0f20*/                   R2UR UR35, R27 ;
        /*0f30*/                   SEL R27, RZ, 0x10, !P1 ;
        /*0f40*/                   R2UR UR27, R25 ;
        /*0f50*/                   R2UR UR31, R26 ;
        /*0f60*/                   LDS.U8 R25, [UR43+0x11034] ;
        /*0f70*/                   R2UR UR22, R20 ;
        /*0f80*/                   LOP3.LUT P1, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*0f90*/                   LDS.U8 R26, [UR43+0x11035] ;
        /*0fa0*/                   R2UR UR18, R17 ;
        /*0fb0*/                   LDS.U8 R16, [UR43+0x11038] ;
        /*0fc0*/                   LDS.U8 R20, [UR43+0x1103c] ;
        /*0fd0*/                   LDS.U8 R17, [UR43+0x1103d] ;
        /*0fe0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0ff0*/                   R2UR UR48, R24 ;
        /*1000*/                   SEL R24, RZ, 0x10, !P1 ;
        /*1010*/                   LOP3.LUT P1, RZ, R3, 0x1, RZ, 0xc0, !PT ;
        /*1020*/                   SEL R3, RZ, 0x10, !P1 ;
        /*1030*/                   LOP3.LUT P1, RZ, R21, 0x1, RZ, 0xc0, !PT ;
        /*1040*/                   STS.64 [R2+0x11000], R4 ;
        /*1050*/                   R2UR UR41, R3 ;
        /*1060*/                   USHF.L.U32 UR17, UR42, 0x1, URZ ;
        /*1070*/                   SEL R3, RZ, 0x10, !P1 ;
        /*1080*/                   R2UR UR14, R3 ;
        /*1090*/                   IMAD.U32 R3, RZ, RZ, UR17 ;
        /*10a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*10b0*/                   LOP3.LUT P1, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*10c0*/                   LDS.128 R48, [R3+UR12+0x11000] ;
        /*10d0*/                   LDS.128 R56, [R3+UR12+0x11020] ;
        /*10e0*/                   LDS.128 R60, [R3+UR12+0x11080] ;
        /*10f0*/                   LDS.128 R64, [R3+UR12+0x110a0] ;
        /*1100*/                   LDS.128 R68, [R3+UR12+0x11100] ;
        /*1110*/                   LDS.128 R72, [R3+UR12+0x11120] ;
        /*1120*/                   LDS.128 R76, [R3+UR12+0x11180] ;
        /*1130*/                   R2UR UR36, R14 ;
        /*1140*/                   LDS.128 R80, [R3+UR12+0x111a0] ;
        /*1150*/                   SEL R14, RZ, 0x10, !P3 ;
        /*1160*/                   LOP3.LUT P3, RZ, R12, 0x1, RZ, 0xc0, !PT ;
        /*1170*/                   USEL UR20, UR20, URZ, !UP1 ;
        /*1180*/                   SEL R8, RZ, 0x10, !P1 ;
        /*1190*/                   USEL UR21, UR21, URZ, !UP1 ;
        /*11a0*/                   LOP3.LUT P1, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*11b0*/                   R2UR UR40, R28 ;
        /*11c0*/                   LOP3.LUT P2, RZ, R25, 0x1, RZ, 0xc0, !PT ;
        /*11d0*/                   USEL UR22, UR22, URZ, !UP1 ;
        /*11e0*/                   SEL R12, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*11f0*/                   IADD3 R170, PT, PT, R170, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1200*/                   USEL UR26, UR26, URZ, !UP1 ;
        /*1210*/                   R2UR UR23, R8 ;
        /*1220*/                   USEL UR27, UR27, URZ, !UP1 ;
        /*1230*/                   LOP3.LUT P3, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*1240*/                   LDS.128 R52, [R3+UR12+0x11010] ;
        /*1250*/                   SEL R4, RZ, 0x10, !P1 ;
        /*1260*/                   R2UR UR29, R12 ;
        /*1270*/                   LDS.128 R44, [R3+UR12+0x11030] ;
        /*1280*/                   ISETP.NE.U32.AND P1, PT, RZ, UR20, PT ;
        /*1290*/                   SEL R5, RZ, 0x10, !P3 ;
        /*12a0*/                   LDS.128 R40, [R3+UR12+0x11090] ;
        /*12b0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR21, PT ;
        /*12c0*/                   SEL R28, RZ, 0x10, !P4 ;
        /*12d0*/                   LDS.128 R36, [R3+UR12+0x110b0] ;
        /*12e0*/                   LOP3.LUT P4, RZ, R26, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*12f0*/                   IMAD.WIDE.U32 R48, R13.reuse, 0x2, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1300*/                   R2UR UR49, R14 ;
        /*1310*/                   USEL UR23, UR23, URZ, !UP1 ;
        /*1320*/                   SEL R14, RZ, 0x10, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1330*/                   IMAD.WIDE.U32 R56, R13, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1340*/                   SEL R8, RZ, 0x10, !P4 ;
        /*1350*/                   LDS.128 R32, [R3+UR12+0x11110] ;
        /*1360*/                   LOP3.LUT P2, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*1370*/                   USEL UR28, UR28, URZ, !UP1 ;
        /*1380*/                   R2UR UR19, R27 ;
        /*1390*/                   R2UR UR16, R28 ;
        /*13a0*/                   R2UR UR32, R24 ;
        /*13b0*/                   LDS.128 R28, [R3+UR12+0x11130] ;
        /*13c0*/                   LOP3.LUT P4, RZ, R17, 0x1, RZ, 0xc0, !PT ;
        /*13d0*/                   USEL UR29, UR29, URZ, !UP1 ;
        /*13e0*/                   R2UR UR38, R8 ;
        /*13f0*/                   LDS.128 R24, [R3+UR12+0x11190] ;
        /*1400*/                   SEL R8, RZ, 0x10, !P2 ;
        /*1410*/                   LDS.128 R16, [R3+UR12+0x111b0] ;
        /*1420*/                   R2UR UR46, R4 ;
        /*1430*/              @!PT LDS RZ, [RZ] ;
        /*1440*/              @!PT LDS RZ, [RZ] ;
        /*1450*/              @!PT LDS RZ, [RZ] ;
        /*1460*/                   LDGSTS.E.BYPASS.128 [R170], desc[UR24][R48.64], P1 ;
        /*1470*/                   ISETP.NE.U32.AND P1, PT, RZ, UR22, PT ;
        /*1480*/                   ISETP.NE.U32.AND P2, PT, RZ, UR23, PT ;
        /*1490*/                   LDGSTS.E.BYPASS.128 [R170+0x1000], desc[UR24][R56.64], P3 ;
        /*14a0*/                   R2UR UR33, R14 ;
        /*14b0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR26, PT ;
        /*14c0*/                   SEL R4, RZ, 0x10, !P4 ;
        /*14d0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR27, PT ;
        /*14e0*/                   ISETP.NE.U32.AND P5, PT, RZ, UR28, PT ;
        /*14f0*/                   ISETP.NE.U32.AND P6, PT, RZ, UR29, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1500*/                   IMAD.WIDE.U32 R60, R13, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1510*/                   USEL UR30, UR30, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1520*/                   IMAD.WIDE.U32 R64, R13.reuse, 0x2, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1530*/                   LDGSTS.E.BYPASS.128 [R170+0x2000], desc[UR24][R60.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1540*/                   IMAD.WIDE.U32 R68, R13.reuse, 0x2, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1550*/                   USEL UR31, UR31, URZ, !UP1 ;
        /*1560*/                   LDGSTS.E.BYPASS.128 [R170+0x3000], desc[UR24][R64.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1570*/                   IMAD.WIDE.U32 R72, R13.reuse, 0x2, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1580*/                   USEL UR32, UR32, URZ, !UP1 ;
        /*1590*/                   LDGSTS.E.BYPASS.128 [R170+0x4000], desc[UR24][R68.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*15a0*/                   IMAD.WIDE.U32 R76, R13.reuse, 0x2, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*15b0*/                   USEL UR33, UR33, URZ, !UP1 ;
        /*15c0*/                   LDGSTS.E.BYPASS.128 [R170+0x5000], desc[UR24][R72.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*15d0*/                   IMAD.WIDE.U32 R80, R13, 0x2, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*15e0*/                   USEL UR34, UR34, URZ, !UP1 ;
        /*15f0*/                   LDGSTS.E.BYPASS.128 [R170+0x6000], desc[UR24][R76.64], P5 ;
        /*1600*/                   ISETP.NE.U32.AND P5, PT, RZ, UR30, PT ;
        /*1610*/                   USEL UR35, UR35, URZ, !UP1 ;
        /*1620*/                   LDGSTS.E.BYPASS.128 [R170+0x7000], desc[UR24][R80.64], P6 ;
        /*1630*/                   ISETP.NE.U32.AND P6, PT, RZ, UR31, PT ;
        /*1640*/                   ISETP.NE.U32.AND P1, PT, RZ, UR32, PT ;
        /*1650*/                   ISETP.NE.U32.AND P2, PT, RZ, UR33, PT ;
        /*1660*/                   ISETP.NE.U32.AND P3, PT, RZ, UR34, PT ;
        /*1670*/                   ISETP.NE.U32.AND P4, PT, RZ, UR35, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1680*/                   IMAD.WIDE.U32 R50, R13, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*1690*/                   IADD3 R169, PT, PT, R169, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*16a0*/                   USEL UR36, UR36, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*16b0*/                   IMAD.WIDE.U32 R58, R13.reuse, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*16c0*/                   USEL UR38, UR38, URZ, !UP1 ;
        /*16d0*/                   LDGSTS.E.BYPASS.128 [R169], desc[UR24][R50.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*16e0*/                   IMAD.WIDE.U32 R62, R13.reuse, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*16f0*/                   USEL UR39, UR39, URZ, !UP1 ;
        /*1700*/                   LDGSTS.E.BYPASS.128 [R169+0x1000], desc[UR24][R58.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1710*/                   IMAD.WIDE.U32 R66, R13.reuse, 0x2, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1720*/                   USEL UR40, UR40, URZ, !UP1 ;
        /*1730*/                   LDGSTS.E.BYPASS.128 [R169+0x2000], desc[UR24][R62.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1740*/                   IMAD.WIDE.U32 R70, R13, 0x2, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1750*/                   R2UR UR50, R5 ;
        /*1760*/                   LDGSTS.E.BYPASS.128 [R169+0x3000], desc[UR24][R66.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1770*/                   IMAD.WIDE.U32 R74, R13, 0x2, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1780*/                   ISETP.NE.U32.AND P5, PT, RZ, UR36, PT ;
        /*1790*/                   LDGSTS.E.BYPASS.128 [R169+0x4000], desc[UR24][R70.64], P3 ;
        /*17a0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR38, PT ;
        /*17b0*/                   LDGSTS.E.BYPASS.128 [R169+0x5000], desc[UR24][R74.64], P4 ;
        /*17c0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR39, PT ;
        /*17d0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR40, PT ;
        /*17e0*/                   USEL UR41, UR41, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*17f0*/                   IMAD.WIDE.U32 R78, R13.reuse, 0x2, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1800*/                   USEL UR46, UR46, URZ, !UP1 ;
        /*1810*/                   USEL UR47, UR47, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1820*/                   IMAD.WIDE.U32 R82, R13.reuse, 0x2, R82 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1830*/                   USEL UR48, UR48, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*1840*/                   IADD3 R168, PT, PT, R168, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1850*/                   USEL UR49, UR49, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1860*/                   IMAD.WIDE.U32 R52, R13.reuse, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1870*/                   USEL UR50, UR50, URZ, !UP1 ;
        /*1880*/                   LDGSTS.E.BYPASS.128 [R169+0x6000], desc[UR24][R78.64], P5 ;
        /*1890*/                   ISETP.NE.U32.AND P2, PT, RZ, UR41, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*18a0*/                   IMAD.WIDE.U32 R44, R13, 0x2, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*18b0*/                   ISETP.NE.U32.AND P6, PT, RZ, UR46, PT ;
        /*18c0*/                   LDGSTS.E.BYPASS.128 [R169+0x7000], desc[UR24][R82.64], P3 ;
        /*18d0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR47, PT ;
        /*18e0*/                   ISETP.NE.U32.AND P5, PT, RZ, UR48, PT ;
        /*18f0*/                   LDGSTS.E.BYPASS.128 [R168], desc[UR24][R52.64], P4 ;
        /*1900*/                   ISETP.NE.U32.AND P4, PT, RZ, UR49, PT ;
        /*1910*/                   LDGSTS.E.BYPASS.128 [R168+0x1000], desc[UR24][R44.64], P1 ;
        /*1920*/                   ISETP.NE.U32.AND P1, PT, RZ, UR50, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1930*/                   IMAD.WIDE.U32 R40, R13, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1940*/                   R2UR UR17, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1950*/                   IMAD.WIDE.U32 R36, R13.reuse, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1960*/                   USEL UR51, UR51, URZ, !UP1 ;
        /*1970*/                   LDGSTS.E.BYPASS.128 [R168+0x2000], desc[UR24][R40.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1980*/                   IMAD.WIDE.U32 R32, R13, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1990*/                   USEL UR19, UR19, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*19a0*/                   IMAD.WIDE.U32 R28, R13.reuse, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*19b0*/                   R2UR UR20, R4 ;
        /*19c0*/                   LDGSTS.E.BYPASS.128 [R168+0x3000], desc[UR24][R36.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*19d0*/                   IMAD.WIDE.U32 R24, R13.reuse, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*19e0*/                   LDGSTS.E.BYPASS.128 [R168+0x4000], desc[UR24][R32.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*19f0*/                   IMAD.WIDE.U32 R16, R13, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a00*/                   LDGSTS.E.BYPASS.128 [R168+0x5000], desc[UR24][R28.64], P5 ;
        /*1a10*/                   ISETP.NE.U32.AND P2, PT, RZ, UR51, PT ;
        /*1a20*/                   LDGSTS.E.BYPASS.128 [R168+0x6000], desc[UR24][R24.64], P4 ;
        /*1a30*/                   LDGSTS.E.BYPASS.128 [R168+0x7000], desc[UR24][R16.64], P1 ;
        /*1a40*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
        /*1a50*/                   USEL UR18, UR18, URZ, !UP1 ;
        /*1a60*/                   USEL UR17, UR17, URZ, !UP1 ;
        /*1a70*/                   USEL UR15, UR15, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a80*/                   IMAD.WIDE.U32 R54, R13, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a90*/                   USEL UR16, UR16, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*1aa0*/                   IADD3 R23, PT, PT, R23, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1ab0*/                   USEL UR14, UR14, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1ac0*/                   IMAD.WIDE.U32 R46, R13.reuse, 0x2, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1ad0*/                   USEL UR20, UR20, URZ, !UP1 ;
        /*1ae0*/                   ISETP.NE.U32.AND P6, PT, RZ, UR18, PT ;
        /*1af0*/                   LDGSTS.E.BYPASS.128 [R23], desc[UR24][R54.64], P2 ;
        /*1b00*/                   ISETP.NE.U32.AND P5, PT, RZ, UR17, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1b10*/                   IMAD.WIDE.U32 R42, R13.reuse, 0x2, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1b20*/                   ISETP.NE.U32.AND P4, PT, RZ, UR15, PT ;
        /*1b30*/                   LDGSTS.E.BYPASS.128 [R23+0x1000], desc[UR24][R46.64], P1 ;
        /*1b40*/                   ISETP.NE.U32.AND P3, PT, RZ, UR16, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1b50*/                   IMAD.WIDE.U32 R38, R13.reuse, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1b60*/                   ISETP.NE.U32.AND P2, PT, RZ, UR14, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*1b70*/                   LDCU UR15, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1b80*/                   ISETP.NE.U32.AND P1, PT, RZ, UR20, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1b90*/                   IMAD.WIDE.U32 R34, R13, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1ba0*/                   LDGSTS.E.BYPASS.128 [R23+0x2000], desc[UR24][R42.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1bb0*/                   LDCU.64 UR16, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1bc0*/                   IMAD.WIDE.U32 R30, R13.reuse, 0x2, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1bd0*/                   LDGSTS.E.BYPASS.128 [R23+0x3000], desc[UR24][R38.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*1be0*/                   LDCU UR14, c[0x0][0x3fc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1bf0*/                   IMAD.WIDE.U32 R26, R13.reuse, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1c00*/                   LDGSTS.E.BYPASS.128 [R23+0x4000], desc[UR24][R34.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*1c10*/                   LDCU UR18, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1c20*/                   IMAD.WIDE.U32 R18, R13, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1c30*/                   LDGSTS.E.BYPASS.128 [R23+0x5000], desc[UR24][R30.64], P3 ;
        /*1c40*/                   LDGSTS.E.BYPASS.128 [R23+0x6000], desc[UR24][R26.64], P2 ;
        /*1c50*/                   LDGSTS.E.BYPASS.128 [R23+0x7000], desc[UR24][R18.64], P1 ;
        /*1c60*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1c70*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1c80*/                   STS.U8 [R22+0x11000], R11 ;
        /*1c90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*1ca0*/                   USHF.R.S32.HI UR52, URZ, 0x1f, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*1cb0*/                   IMAD.WIDE.U32 R4, R9, UR15, RZ ;
        /*1cc0*/                   IMAD R9, R9, UR52, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1cd0*/                   LEA R18, P1, R4.reuse, UR16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1ce0*/                   LDS.U8 R16, [UR43+0x1103d] ;
        /*1cf0*/                   LDS.U8 R12, [UR43+0x11001] ;
        /*1d00*/                   LDS.U8 R8, [UR43+0x11000] ;
        /*1d10*/                   LDS.U8 R14, [UR43+0x11004] ;
        /*1d20*/                   LDS.U8 R17, [UR43+0x11005] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d30*/                   LEA.HI.X R20, R4, UR17, R9, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d40*/                   LDS.U8 R9, [UR43+0x1100d] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*1d50*/                   UIMAD UR14, UR9, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*1d60*/                   IMAD R11, R84, UR18, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d70*/                   LDS.U8 R19, [UR43+0x11008] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d80*/                   USHF.L.U32 UR53, UR14, 0x1, URZ ;
        /*1d90*/                   IMAD.SHL.U32 R5, R11.reuse, 0x2, RZ ;
        /*1da0*/                   UIMAD.WIDE UR16, UR14, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1db0*/                   LDS.U8 R21, [UR43+0x11009] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1dc0*/                   IMAD.HI R11, R11, 0x2, RZ ;
        /*1dd0*/                   IADD3 R4, P1, P2, R5, UR53, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1de0*/                   LDS.U8 R24, [UR43+0x1100c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1df0*/                   IADD3.X R5, PT, PT, R11, UR17, R20, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e00*/                   LDS.U8 R18, [UR43+0x11010] ;
        /*1e10*/                   LOP3.LUT P4, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*1e20*/                   LDS.U8 R26, [UR43+0x11014] ;
        /*1e30*/                   LOP3.LUT P3, RZ, R12, 0x1, RZ, 0xc0, !PT ;
        /*1e40*/                   LDS.U8 R11, [UR43+0x11018] ;
        /*1e50*/                   SEL R16, RZ, 0x10, !P4 ;
        /*1e60*/                   LOP3.LUT P1, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*1e70*/                   LDS.U8 R25, [UR43+0x11011] ;
        /*1e80*/                   LOP3.LUT P2, RZ, R14, 0x1, RZ, 0xc0, !PT ;
        /*1e90*/                   LDS.U8 R8, [UR43+0x11015] ;
        /*1ea0*/                   SEL R14, RZ, 0x10, !P3 ;
        /*1eb0*/                   SEL R12, RZ, 0x10, !P1 ;
        /*1ec0*/                   R2UR UR19, R16 ;
        /*1ed0*/                   SEL R16, RZ, 0x10, !P2 ;
        /*1ee0*/                   R2UR UR29, R14 ;
        /*1ef0*/                   LDS.U8 R14, [UR43+0x1101c] ;
        /*1f00*/                   LOP3.LUT P3, RZ, R17, 0x1, RZ, 0xc0, !PT ;
        /*1f10*/                   R2UR UR22, R12 ;
        /*1f20*/                   LDS.U8 R17, [UR43+0x11020] ;
        /*1f30*/                   R2UR UR33, R16 ;
        /*1f40*/                   LDS.U8 R12, [UR43+0x11019] ;
        /*1f50*/                   SEL R20, RZ, 0x10, !P3 ;
        /*1f60*/                   LOP3.LUT P3, RZ, R9, 0x1, RZ, 0xc0, !PT ;
        /*1f70*/                   LDS.U8 R16, [UR43+0x1101d] ;
        /*1f80*/                   LDS.U8 R9, [UR43+0x11024] ;
        /*1f90*/                   R2UR UR38, R20 ;
        /*1fa0*/                   LDS.U8 R20, [UR43+0x11028] ;
        /*1fb0*/                   LOP3.LUT P1, RZ, R19, 0x1, RZ, 0xc0, !PT ;
        /*1fc0*/                   LOP3.LUT P4, RZ, R21, 0x1, RZ, 0xc0, !PT ;
        /*1fd0*/                   LDS.U8 R19, [UR43+0x11021] ;
        /*1fe0*/                   LOP3.LUT P2, RZ, R24, 0x1, RZ, 0xc0, !PT ;
        /*1ff0*/                   SEL R21, RZ, 0x10, !P1 ;
        /*2000*/                   SEL R24, RZ, 0x10, !P4 ;
        /*2010*/                   LOP3.LUT P1, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*2020*/                   SEL R27, RZ, 0x10, !P2 ;
        /*2030*/                   LDS.U8 R18, [UR43+0x11025] ;
        /*2040*/                   R2UR UR50, R24 ;
        /*2050*/                   LOP3.LUT P2, RZ, R26, 0x1, RZ, 0xc0, !PT ;
        /*2060*/                   SEL R24, RZ, 0x10, !P1 ;
        /*2070*/                   LOP3.LUT P1, RZ, R11, 0x1, RZ, 0xc0, !PT ;
        /*2080*/                   R2UR UR21, R27 ;
        /*2090*/                   LDS.U8 R11, [UR43+0x1102d] ;
        /*20a0*/                   LOP3.LUT P4, RZ, R25, 0x1, RZ, 0xc0, !PT ;
        /*20b0*/                   SEL R27, RZ, 0x10, !P3 ;
        /*20c0*/                   SEL R26, RZ, 0x10, !P2 ;
        /*20d0*/                   LOP3.LUT P2, RZ, R14, 0x1, RZ, 0xc0, !PT ;
        /*20e0*/                   SEL R14, RZ, 0x10, !P1 ;
        /*20f0*/                   SEL R25, RZ, 0x10, !P4 ;
        /*2100*/                   LOP3.LUT P1, RZ, R17, 0x1, RZ, 0xc0, !PT ;
        /*2110*/                   R2UR UR17, R27 ;
        /*2120*/                   LOP3.LUT P3, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*2130*/                   LOP3.LUT P4, RZ, R12, 0x1, RZ, 0xc0, !PT ;
        /*2140*/                   LDS.U8 R8, [UR43+0x1102c] ;
        /*2150*/                   SEL R27, RZ, 0x10, !P2 ;
        /*2160*/                   LOP3.LUT P2, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*2170*/                   R2UR UR34, R26 ;
        /*2180*/                   SEL R16, RZ, 0x10, !P1 ;
        /*2190*/                   R2UR UR46, R21 ;
        /*21a0*/                   SEL R12, RZ, 0x10, !P3 ;
        /*21b0*/                   LDS.U8 R21, [UR43+0x11029] ;
        /*21c0*/                   SEL R26, RZ, 0x10, !P4 ;
        /*21d0*/                   LOP3.LUT P1, RZ, R9, 0x1, RZ, 0xc0, !PT ;
        /*21e0*/                   R2UR UR26, R24 ;
        /*21f0*/                   SEL R9, RZ, 0x10, !P1 ;
        /*2200*/                   LDS.U8 R24, [UR43+0x11030] ;
        /*2210*/                   R2UR UR30, R25 ;
        /*2220*/                   R2UR UR39, R12 ;
        /*2230*/                   LDS.U8 R25, [UR43+0x11031] ;
        /*2240*/                   R2UR UR47, R14 ;
        /*2250*/                   R2UR UR51, R26 ;
        /*2260*/                   LDS.U8 R12, [UR43+0x11034] ;
        /*2270*/                   R2UR UR18, R27 ;
        /*2280*/                   LOP3.LUT P1, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*2290*/                   LDS.U8 R14, [UR43+0x11035] ;
        /*22a0*/                   LDS.U8 R26, [UR43+0x11038] ;
        /*22b0*/                   LDS.U8 R27, [UR43+0x11039] ;
        /*22c0*/                   LDS.U8 R20, [UR43+0x1103c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*22d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*22e0*/                   LOP3.LUT P3, RZ, R19, 0x1, RZ, 0xc0, !PT ;
        /*22f0*/                   SEL R17, RZ, 0x10, !P3 ;
        /*2300*/                   LOP3.LUT P3, RZ, R21, 0x1, RZ, 0xc0, !PT ;
        /*2310*/                   R2UR UR27, R16 ;
        /*2320*/                   R2UR UR31, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2330*/                   STS.64 [R2+0x11000], R4 ;
        /*2340*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2350*/                   SEL R16, RZ, 0x10, !P1 ;
        /*2360*/                   SEL R17, RZ, 0x10, !P3 ;
        /*2370*/                   LOP3.LUT P3, RZ, R11, 0x1, RZ, 0xc0, !PT ;
        /*2380*/                   R2UR UR48, R16 ;
        /*2390*/                   SEL R19, RZ, 0x10, !P2 ;
        /*23a0*/                   SEL R16, RZ, 0x10, !P3 ;
        /*23b0*/                   R2UR UR16, R19 ;
        /*23c0*/                   LOP3.LUT P2, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*23d0*/                   R2UR UR54, R17 ;
        /*23e0*/                   R2UR UR15, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*23f0*/                   LDS.128 R16, [R3+UR12+0x11000] ;
        /*2400*/                   LDS.128 R28, [R3+UR12+0x11020] ;
        /*2410*/                   LDS.128 R36, [R3+UR12+0x11080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2420*/                   R2UR UR35, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2430*/                   LDS.128 R44, [R3+UR12+0x110a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2440*/                   SEL R9, RZ, 0x10, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2450*/                   LDS.128 R52, [R3+UR12+0x11100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2460*/                   LOP3.LUT P2, RZ, R24, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2470*/                   LDS.128 R60, [R3+UR12+0x11120] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2480*/                   LOP3.LUT P1, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*2490*/                   SEL R8, RZ, 0x10, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*24a0*/                   LDS.128 R68, [R3+UR12+0x11180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*24b0*/                   LOP3.LUT P4, RZ, R25, 0x1, RZ, 0xc0, !PT ;
        /*24c0*/                   LOP3.LUT P2, RZ, R26, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*24d0*/                   LDS.128 R76, [R3+UR12+0x111a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*24e0*/                   R2UR UR28, R8 ;
        /*24f0*/                   USEL UR23, UR22, URZ, !UP1 ;
        /*2500*/                   R2UR UR40, R9 ;
        /*2510*/                   USEL UR26, UR26, URZ, !UP1 ;
        /*2520*/                   SEL R9, RZ, 0x10, !P4 ;
        /*2530*/                   USEL UR27, UR27, URZ, !UP1 ;
        /*2540*/                   SEL R4, RZ, 0x10, !P2 ;
        /*2550*/                   USEL UR29, UR29, URZ, !UP1 ;
        /*2560*/                   LOP3.LUT P4, RZ, R27, 0x1, RZ, 0xc0, !PT ;
        /*2570*/                   USEL UR30, UR30, URZ, !UP1 ;
        /*2580*/                   SEL R11, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2590*/                   LDS.128 R32, [R3+UR12+0x11030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25a0*/                   R2UR UR49, R4 ;
        /*25b0*/                   LOP3.LUT P1, RZ, R12, 0x1, RZ, 0xc0, !PT ;
        /*25c0*/                   USEL UR28, UR28, URZ, !UP1 ;
        /*25d0*/                   SEL R4, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*25e0*/                   LDS.128 R40, [R3+UR12+0x11090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25f0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR23, PT ;
        /*2600*/                   ISETP.NE.U32.AND P5, PT, RZ, UR26, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2610*/                   LDS.128 R48, [R3+UR12+0x110b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2620*/                   SEL R8, RZ, 0x10, !P1 ;
        /*2630*/                   LOP3.LUT P1, RZ, R20, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2640*/                   LDS.128 R56, [R3+UR12+0x11110] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2650*/                   R2UR UR32, R9 ;
        /*2660*/                   LOP3.LUT P3, RZ, R14, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2670*/                   IMAD.WIDE.U32 R16, R13.reuse, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2680*/                   R2UR UR55, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2690*/                   LDS.128 R24, [R3+UR12+0x11010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*26a0*/                   SEL R4, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*26b0*/                   IMAD.WIDE.U32 R28, R13, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*26c0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR27, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*26d0*/                   LDS.128 R64, [R3+UR12+0x11130] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*26e0*/                   SEL R9, RZ, 0x10, !P3 ;
        /*26f0*/                   R2UR UR36, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2700*/                   LDS.128 R72, [R3+UR12+0x11190] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2710*/                   ISETP.NE.U32.AND P2, PT, RZ, UR28, PT ;
        /*2720*/                   ISETP.NE.U32.AND P3, PT, RZ, UR29, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2730*/                   LDS.128 R80, [R3+UR12+0x111b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2740*/              @!PT LDS RZ, [RZ] ;
        /*2750*/              @!PT LDS RZ, [RZ] ;
        /*2760*/              @!PT LDS RZ, [RZ] ;
        /*2770*/                   LDGSTS.E.BYPASS.128 [R170+0x8000], desc[UR24][R16.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2780*/                   IMAD.WIDE.U32 R36, R13, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2790*/                   LDGSTS.E.BYPASS.128 [R170+0x9000], desc[UR24][R28.64], P5 ;
        /*27a0*/                   ISETP.NE.U32.AND P5, PT, RZ, UR30, PT ;
        /*27b0*/                   USEL UR31, UR31, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*27c0*/                   IMAD.WIDE.U32 R44, R13.reuse, 0x2, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*27d0*/                   USEL UR32, UR32, URZ, !UP1 ;
        /*27e0*/                   LDGSTS.E.BYPASS.128 [R170+0xa000], desc[UR24][R36.64], P1 ;
        /*27f0*/                   USEL UR33, UR33, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2800*/                   IMAD.WIDE.U32 R52, R13.reuse, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2810*/                   USEL UR34, UR34, URZ, !UP1 ;
        /*2820*/                   LDGSTS.E.BYPASS.128 [R170+0xb000], desc[UR24][R44.64], P2 ;
        /*2830*/                   USEL UR35, UR35, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2840*/                   IMAD.WIDE.U32 R60, R13, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2850*/                   USEL UR36, UR36, URZ, !UP1 ;
        /*2860*/                   R2UR UR41, R9 ;
        /*2870*/                   LDGSTS.E.BYPASS.128 [R170+0xc000], desc[UR24][R52.64], P3 ;
        /*2880*/                   ISETP.NE.U32.AND P4, PT, RZ, UR31, PT ;
        /*2890*/                   ISETP.NE.U32.AND P3, PT, RZ, UR32, PT ;
        /*28a0*/                   LDGSTS.E.BYPASS.128 [R170+0xd000], desc[UR24][R60.64], P5 ;
        /*28b0*/                   ISETP.NE.U32.AND P6, PT, RZ, UR33, PT ;
        /*28c0*/                   ISETP.NE.U32.AND P2, PT, RZ, UR34, PT ;
        /*28d0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR35, PT ;
        /*28e0*/                   ISETP.NE.U32.AND P5, PT, RZ, UR36, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*28f0*/                   IMAD.WIDE.U32 R68, R13, 0x2, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2900*/                   USEL UR38, UR38, URZ, !UP1 ;
        /*2910*/                   USEL UR39, UR39, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2920*/                   IMAD.WIDE.U32 R76, R13.reuse, 0x2, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2930*/                   USEL UR40, UR40, URZ, !UP1 ;
        /*2940*/                   LDGSTS.E.BYPASS.128 [R170+0xe000], desc[UR24][R68.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2950*/                   IMAD.WIDE.U32 R18, R13.reuse, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2960*/                   USEL UR41, UR41, URZ, !UP1 ;
        /*2970*/                   LDGSTS.E.BYPASS.128 [R170+0xf000], desc[UR24][R76.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2980*/                   IMAD.WIDE.U32 R30, R13.reuse, 0x2, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2990*/                   ISETP.NE.U32.AND P4, PT, RZ, UR38, PT ;
        /*29a0*/                   LDGSTS.E.BYPASS.128 [R169+0x8000], desc[UR24][R18.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*29b0*/                   IMAD.WIDE.U32 R38, R13.reuse, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*29c0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR39, PT ;
        /*29d0*/                   LDGSTS.E.BYPASS.128 [R169+0x9000], desc[UR24][R30.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*29e0*/                   IMAD.WIDE.U32 R46, R13, 0x2, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*29f0*/                   USEL UR46, UR46, URZ, !UP1 ;
        /*2a00*/                   LDGSTS.E.BYPASS.128 [R169+0xa000], desc[UR24][R38.64], P1 ;
        /*2a10*/                   ISETP.NE.U32.AND P2, PT, RZ, UR40, PT ;
        /*2a20*/                   LDGSTS.E.BYPASS.128 [R169+0xb000], desc[UR24][R46.64], P5 ;
        /*2a30*/                   ISETP.NE.U32.AND P5, PT, RZ, UR41, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a40*/                   IMAD.WIDE.U32 R54, R13.reuse, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a50*/                   ISETP.NE.U32.AND P1, PT, RZ, UR46, PT ;
        /*2a60*/                   USEL UR47, UR47, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a70*/                   IMAD.WIDE.U32 R62, R13.reuse, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a80*/                   USEL UR48, UR48, URZ, !UP1 ;
        /*2a90*/                   LDGSTS.E.BYPASS.128 [R169+0xc000], desc[UR24][R54.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2aa0*/                   IMAD.WIDE.U32 R70, R13.reuse, 0x2, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2ab0*/                   USEL UR49, UR49, URZ, !UP1 ;
        /*2ac0*/                   LDGSTS.E.BYPASS.128 [R169+0xd000], desc[UR24][R62.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2ad0*/                   IMAD.WIDE.U32 R78, R13.reuse, 0x2, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2ae0*/                   USEL UR50, UR50, URZ, !UP1 ;
        /*2af0*/                   LDGSTS.E.BYPASS.128 [R169+0xe000], desc[UR24][R70.64], P2 ;
        /*2b00*/                   USEL UR51, UR51, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2b10*/                   IMAD.WIDE.U32 R24, R13, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2b20*/                   ISETP.NE.U32.AND P2, PT, RZ, UR47, PT ;
        /*2b30*/                   LDGSTS.E.BYPASS.128 [R169+0xf000], desc[UR24][R78.64], P5 ;
        /*2b40*/                   ISETP.NE.U32.AND P5, PT, RZ, UR48, PT ;
        /*2b50*/                   ISETP.NE.U32.AND P3, PT, RZ, UR49, PT ;
        /*2b60*/                   LDGSTS.E.BYPASS.128 [R168+0x8000], desc[UR24][R24.64], P1 ;
        /*2b70*/                   ISETP.NE.U32.AND P4, PT, RZ, UR50, PT ;
        /*2b80*/                   ISETP.NE.U32.AND P1, PT, RZ, UR51, PT ;
        /*2b90*/                   USEL UR54, UR54, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2ba0*/                   IMAD.WIDE.U32 R32, R13, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2bb0*/                   R2UR UR20, R11 ;
        /*2bc0*/                   USEL UR55, UR55, URZ, !UP1 ;
        /*2bd0*/                   R2UR UR22, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2be0*/                   IMAD.WIDE.U32 R40, R13.reuse, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2bf0*/                   USEL UR21, UR21, URZ, !UP1 ;
        /*2c00*/                   LDGSTS.E.BYPASS.128 [R168+0x9000], desc[UR24][R32.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2c10*/                   IMAD.WIDE.U32 R48, R13.reuse, 0x2, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2c20*/                   USEL UR18, UR18, URZ, !UP1 ;
        /*2c30*/                   ISETP.NE.U32.AND P2, PT, RZ, UR54, PT ;
        /*2c40*/                   LDGSTS.E.BYPASS.128 [R168+0xa000], desc[UR24][R40.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2c50*/                   IMAD.WIDE.U32 R56, R13, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2c60*/                   ISETP.NE.U32.AND P5, PT, RZ, UR55, PT ;
        /*2c70*/                   LDGSTS.E.BYPASS.128 [R168+0xb000], desc[UR24][R48.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2c80*/                   IMAD.WIDE.U32 R64, R13.reuse, 0x2, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2c90*/                   ISETP.NE.U32.AND P6, PT, RZ, UR21, PT ;
        /*2ca0*/                   LDGSTS.E.BYPASS.128 [R168+0xc000], desc[UR24][R56.64], P4 ;
        /*2cb0*/                   LDGSTS.E.BYPASS.128 [R168+0xd000], desc[UR24][R64.64], P1 ;
        /*2cc0*/                   ISETP.NE.U32.AND P1, PT, RZ, UR18, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2cd0*/                   IMAD.WIDE.U32 R72, R13, 0x2, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2ce0*/                   USEL UR20, UR20, URZ, !UP1 ;
        /*2cf0*/                   USEL UR22, UR22, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2d00*/                   IMAD.WIDE.U32 R80, R13.reuse, 0x2, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2d10*/                   USEL UR17, UR17, URZ, !UP1 ;
        /*2d20*/                   LDGSTS.E.BYPASS.128 [R168+0xe000], desc[UR24][R72.64], P2 ;
        /*2d30*/                   USEL UR16, UR16, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2d40*/                   IMAD.WIDE.U32 R26, R13.reuse, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2d50*/                   USEL UR15, UR15, URZ, !UP1 ;
        /*2d60*/                   ISETP.NE.U32.AND P2, PT, RZ, UR20, PT ;
        /*2d70*/                   USEL UR19, UR19, URZ, !UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2d80*/                   IMAD.WIDE.U32 R34, R13, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2d90*/                   LDGSTS.E.BYPASS.128 [R168+0xf000], desc[UR24][R80.64], P5 ;
        /*2da0*/                   ISETP.NE.U32.AND P3, PT, RZ, UR22, PT ;
        /*2db0*/                   ISETP.NE.U32.AND P4, PT, RZ, UR17, PT ;
        /*2dc0*/                   LDGSTS.E.BYPASS.128 [R23+0x8000], desc[UR24][R26.64], P6 ;
        /*2dd0*/                   ISETP.NE.U32.AND P6, PT, RZ, UR16, PT ;
        /*2de0*/                   ISETP.NE.U32.AND P5, PT, RZ, UR15, PT ;
        /*2df0*/                   LDGSTS.E.BYPASS.128 [R23+0x9000], desc[UR24][R34.64], P1 ;
        /*2e00*/                   ISETP.NE.U32.AND P1, PT, RZ, UR19, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2e10*/                   IMAD.WIDE.U32 R42, R13, 0x2, R42 ;
        /*2e20*/                   IMAD.WIDE.U32 R50, R13.reuse, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2e30*/                   LDGSTS.E.BYPASS.128 [R23+0xa000], desc[UR24][R42.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2e40*/                   IMAD.WIDE.U32 R58, R13.reuse, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2e50*/                   LDGSTS.E.BYPASS.128 [R23+0xb000], desc[UR24][R50.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2e60*/                   IMAD.WIDE.U32 R66, R13.reuse, 0x2, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2e70*/                   LDGSTS.E.BYPASS.128 [R23+0xc000], desc[UR24][R58.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2e80*/                   IMAD.WIDE.U32 R74, R13.reuse, 0x2, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2e90*/                   LDGSTS.E.BYPASS.128 [R23+0xd000], desc[UR24][R66.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2ea0*/                   IMAD.WIDE.U32 R82, R13, 0x2, R82 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2eb0*/                   LDGSTS.E.BYPASS.128 [R23+0xe000], desc[UR24][R74.64], P5 ;
        /*2ec0*/                   LDGSTS.E.BYPASS.128 [R23+0xf000], desc[UR24][R82.64], P1 ;
        /*2ed0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2ee0*/                   UISETP.GE.U32.AND UP1, UPT, UR5, UR6, UPT ;
        /*2ef0*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1f528714 ;
        /*2f00*/                   CS2R R56, SRZ ;
        /*2f10*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
        /*2f20*/                   CS2R R40, SRZ ;
        /*2f30*/                   CS2R R32, SRZ ;
        /*2f40*/                   CS2R R36, SRZ ;
        /*2f50*/                   CS2R R44, SRZ ;
        /*2f60*/                   CS2R R52, SRZ ;
        /*2f70*/                   CS2R R60, SRZ ;
        /*2f80*/                   CS2R R68, SRZ ;
        /*2f90*/                   CS2R R76, SRZ ;
        /*2fa0*/                   CS2R R84, SRZ ;
        /*2fb0*/                   CS2R R92, SRZ ;
        /*2fc0*/                   CS2R R108, SRZ ;
        /*2fd0*/                   CS2R R124, SRZ ;
        /*2fe0*/                   CS2R R140, SRZ ;
        /*2ff0*/                   CS2R R148, SRZ ;
        /*3000*/                   CS2R R152, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*3010*/                   LOP3.LUT R8, R0.reuse, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3020*/                   IMAD.SHL.U32 R5, R0.reuse, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*3030*/                   LOP3.LUT R3, R0.reuse, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3040*/                   IMAD.SHL.U32 R11, R0, 0x10, RZ ;
        /*3050*/                   BRA.U UP1, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3060*/                   LDC R24, c[0x0][0x3d0] ;
        /*3070*/                   LEA R12, R7, UR12, 0x5 ;
        /*3080*/                   USHF.R.U32.HI UR19, URZ, 0x1, UR42 ;
        /*3090*/                   LOP3.LUT R9, R0, 0x1c, RZ, 0xc0, !PT ;
        /*30a0*/                   IMAD.SHL.U32 R17, R8.reuse, 0x10, RZ ;
        /*30b0*/                   LOP3.LUT R4, R5, 0x30, RZ, 0xc0, !PT ;
        /*30c0*/                   IMAD.SHL.U32 R16, R8, 0x80, RZ ;
        /*30d0*/                   LOP3.LUT R14, R0, 0x18, RZ, 0xc0, !PT ;
        /*30e0*/                   IMAD.IADD R5, R9, 0x1, R12 ;
        /*30f0*/                   IADD3 R4, PT, PT, R4, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3100*/                   IMAD.U32 R12, RZ, RZ, UR37 ;
        /*3110*/                   LOP3.LUT R173, R173, 0xfffffdff, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3120*/                   IMAD R21, R6, 0x200, R17 ;
        /*3130*/                   USHF.R.S32.HI UR15, URZ, 0x1f, UR13 ;
        /*3140*/                   IMAD R9, R7, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3150*/                   IADD3 R3, PT, PT, R12, 0x100, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3160*/                   IMAD.SHL.U32 R12, R8, 0x200, RZ ;
        /*3170*/                   SHF.R.U32.HI R4, RZ, 0x2, R0.reuse ;
        /*3180*/                   IMAD.SHL.U32 R8, R14.reuse, 0x4, RZ ;
        /*3190*/                   SHF.R.U32.HI R7, RZ, 0x1, R0 ;
        /*31a0*/                   IMAD.SHL.U32 R14, R14, 0x2, RZ ;
        /*31b0*/                   LOP3.LUT R4, R4, 0x2, RZ, 0xc0, !PT ;
        /*31c0*/                   IMAD.IADD R19, R12, 0x1, R17 ;
        /*31d0*/                   LOP3.LUT R7, R7, 0x8, RZ, 0xc0, !PT ;
        /*31e0*/                   FMUL R24, R24, 1.4426950216293334961 ;
        /*31f0*/                   LOP3.LUT R18, R17, UR19, R8, 0x96, !PT ;
        /*3200*/                   USHF.R.S32.HI UR16, URZ, 0x1f, UR14 ;
        /*3210*/                   LOP3.LUT R6, R12, R17.reuse, R14, 0xf6, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3220*/                   IMAD.IADD R12, R15, 0x1, -R172 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3230*/                   LOP3.LUT R8, R17, R14.reuse, RZ, 0x3c, !PT ;
        /*3240*/                   IMAD.SHL.U32 R13, R13, 0x2, RZ ;
        /*3250*/                   LOP3.LUT R20, R16.reuse, R17, R14, 0xf6, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3260*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1f528714 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3270*/                   IADD3 R17, PT, PT, R7, R9, R4 ;
        /*3280*/                   IMAD.U32 R4, RZ, RZ, UR42 ;
        /*3290*/                   IADD3 R9, PT, PT, R16, UR12, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*32a0*/                   CS2R R56, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*32b0*/                   LOP3.LUT R19, R19, R14, RZ, 0x3c, !PT ;
        /*32c0*/                   IMAD.IADD R10, R10, 0x1, R17 ;
        /*32d0*/                   R2UR UR17, R24 ;
        /*32e0*/                   IMAD.IADD R7, R18, 0x1, R9.reuse ;
        /*32f0*/                   LOP3.LUT R15, R21, UR19, RZ, 0x3c, !PT ;
        /*3300*/                   IMAD.IADD R8, R8, 0x1, R9 ;
        /*3310*/                   LOP3.LUT R16, R20, 0x40, RZ, 0x3c, !PT ;
        /*3320*/                   IMAD R9, R4, 0x80, R19 ;
        /*3330*/               @P0 LOP3.LUT R173, R173, 0x200, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3340*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3350*/                   LOP3.LUT R11, R11, 0x30, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3360*/                   CS2R R58, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3370*/                   LOP3.LUT R14, R0, 0x3c, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3380*/                   CS2R R40, SRZ ;
        /*3390*/                   CS2R R42, SRZ ;
        /*33a0*/                   CS2R R32, SRZ ;
        /*33b0*/                   CS2R R34, SRZ ;
        /*33c0*/                   CS2R R36, SRZ ;
        /*33d0*/                   CS2R R38, SRZ ;
        /*33e0*/                   CS2R R44, SRZ ;
        /*33f0*/                   CS2R R46, SRZ ;
        /*3400*/                   CS2R R52, SRZ ;
        /*3410*/                   CS2R R54, SRZ ;
        /*3420*/                   CS2R R60, SRZ ;
        /*3430*/                   CS2R R62, SRZ ;
        /*3440*/                   CS2R R68, SRZ ;
        /*3450*/                   CS2R R70, SRZ ;
        /*3460*/                   CS2R R76, SRZ ;
        /*3470*/                   CS2R R78, SRZ ;
        /*3480*/                   CS2R R84, SRZ ;
        /*3490*/                   CS2R R86, SRZ ;
        /*34a0*/                   CS2R R92, SRZ ;
        /*34b0*/                   CS2R R94, SRZ ;
        /*34c0*/                   CS2R R108, SRZ ;
        /*34d0*/                   CS2R R110, SRZ ;
        /*34e0*/                   CS2R R124, SRZ ;
        /*34f0*/                   CS2R R126, SRZ ;
        /*3500*/                   CS2R R140, SRZ ;
        /*3510*/                   CS2R R142, SRZ ;
        /*3520*/                   CS2R R148, SRZ ;
        /*3530*/                   CS2R R150, SRZ ;
        /*3540*/                   CS2R R152, SRZ ;
        /*3550*/                   CS2R R154, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3560*/                   LOP3.LUT R17, R6, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3570*/                   USHF.L.U64.HI UR15, UR13, 0x1, UR15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*3580*/                   LOP3.LUT R18, R15.reuse, 0x20, RZ, 0x3c, !PT ;
        /*3590*/                   UIADD3 UR18, UPT, UPT, UR6, -0x4, URZ ;
        /*35a0*/                   LOP3.LUT R19, R15.reuse, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*35b0*/                   LDCU UR20, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 172
        /*35c0*/                   LOP3.LUT R20, R15, 0x60, RZ, 0x3c, !PT ;
        /*35d0*/                   LOP3.LUT R21, R9, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*35e0*/                   LDCU UR21, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*35f0*/                   LDCU UR30, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*3600*/                   LDCU.64 UR26, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3610*/                   LDCU.64 UR28, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*3620*/                   LDCU.64 UR22, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3630*/                   USHF.L.U64.HI UR16, UR14, 0x1, UR16 ;
        /*3640*/                   UMOV UR13, UR5 ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3650*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3660*/                   LOP3.LUT P0, RZ, R173, 0x200, RZ, 0xc0, !PT ;
        /*3670*/                   SEL R49, RZ, 0x1, !P0 ;
        /*3680*/                   STS.U8 [R10+0x11000], R49 ;
        /*3690*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*36a0*/                   LDS.U8 R128, [R11+UR43+0x11000] ;
        /*36b0*/                   LDS.U8 R31, [R11+UR43+0x11001] ;
        /*36c0*/                   LDS.U8 R30, [R11+UR43+0x11004] ;
        /*36d0*/                   LDS.U8 R29, [R11+UR43+0x11005] ;
        /*36e0*/                   LDS.U8 R24, [R11+UR43+0x11008] ;
        /*36f0*/                   LDS.U8 R25, [R11+UR43+0x11009] ;
        /*3700*/                   LDS.U8 R27, [R11+UR43+0x1100c] ;
        /*3710*/                   LDS.U8 R26, [R11+UR43+0x1100d] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3720*/                   DEPBAR.LE SB0, 0x0 ;
        /*3730*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3740*/                   LOP3.LUT P6, RZ, R128, 0x1, RZ, 0xc0, !PT ;
        /*3750*/                   LOP3.LUT P0, RZ, R31, 0x1, RZ, 0xc0, !PT ;
        /*3760*/                   P2R R31, PR, RZ, 0x40 ;
        /*3770*/                   LOP3.LUT P1, RZ, R30, 0x1, RZ, 0xc0, !PT ;
        /*3780*/                   LOP3.LUT P2, RZ, R29, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3790*/                   LDSM.16.M88.4 R64, [R6+UR12+0x10000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*37a0*/                   LOP3.LUT P3, RZ, R25, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*37b0*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*37c0*/                   LOP3.LUT P4, RZ, R27, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*37d0*/                   LDSM.16.M88.4 R112, [R9+UR12] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*37e0*/                   LOP3.LUT P5, RZ, R26, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*37f0*/                   LDSM.16.M88.4 R72, [R9+UR12+0x4000] ;
        /*3800*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3810*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10000] ;
	// Compute QK with tensor cores and update max, scale and exponentials for online softmax.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3820*/                   IMAD.MOV.U32 R88, RZ, RZ, R64.reuse ;
        /*3830*/                   IMAD.MOV.U32 R89, RZ, RZ, R64 ;
        /*3840*/                   IMAD.MOV.U32 R90, RZ, RZ, R65.reuse ;
        /*3850*/                   IMAD.MOV.U32 R91, RZ, RZ, R65.reuse ;
        /*3860*/                   IMAD.MOV.U32 R96, RZ, RZ, R64.reuse ;
        /*3870*/                   IMAD.MOV.U32 R97, RZ, RZ, R64 ;
        /*3880*/                   IMAD.MOV.U32 R98, RZ, RZ, R65.reuse ;
        /*3890*/                   HMMA.16816.F32.BF16 R104, R88, R80, RZ ;
        /*38a0*/                   IMAD.MOV.U32 R99, RZ, RZ, R65 ;
        /*38b0*/                   IMAD.MOV.U32 R120, RZ, RZ, R66.reuse ;
        /*38c0*/                   IMAD.MOV.U32 R121, RZ, RZ, R66 ;
        /*38d0*/                   IMAD.MOV.U32 R122, RZ, RZ, R67.reuse ;
        /*38e0*/                   HMMA.16816.F32.BF16 R116, R88, R112, RZ ;
        /*38f0*/                   IMAD.MOV.U32 R123, RZ, RZ, R67 ;
        /*3900*/                   HMMA.16816.F32.BF16 R88, R88, R72, RZ ;
        /*3910*/                   IMAD.MOV.U32 R72, RZ, RZ, R66.reuse ;
        /*3920*/                   IMAD.MOV.U32 R73, RZ, RZ, R66 ;
        /*3930*/                   HMMA.16816.F32.BF16 R96, R96, R48, RZ ;
        /*3940*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3950*/                   LDSM.16.M88.4 R80, [R21+UR12+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3960*/                   HMMA.16816.F32.BF16 R88, R120, R74, R88 ;
        /*3970*/                   IMAD.MOV.U32 R74, RZ, RZ, R67 ;
        /*3980*/                   IMAD.MOV.U32 R75, RZ, RZ, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3990*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*39a0*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*39b0*/                   LDSM.16.M88.4 R112, [R21+UR12] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*39c0*/                   IMAD.MOV.U32 R120, RZ, RZ, R102.reuse ;
        /*39d0*/                   IMAD.MOV.U32 R121, RZ, RZ, R102 ;
        /*39e0*/                   IMAD.MOV.U32 R122, RZ, RZ, R103 ;
        /*39f0*/                   HMMA.16816.F32.BF16 R96, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a00*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a10*/                   IMAD.MOV.U32 R72, RZ, RZ, R100.reuse ;
        /*3a20*/                   IMAD.MOV.U32 R73, RZ, RZ, R100 ;
        /*3a30*/                   IMAD.MOV.U32 R74, RZ, RZ, R101.reuse ;
        /*3a40*/                   IMAD.MOV.U32 R75, RZ, RZ, R101 ;
        /*3a50*/                   IMAD.MOV.U32 R123, RZ, RZ, R103 ;
        /*3a60*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*3a70*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*3a80*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*3a90*/                   HMMA.16816.F32.BF16 R104, R72.reuse, R80, R104 ;
        /*3aa0*/                   HMMA.16816.F32.BF16 R88, R72.reuse, R64, R88 ;
        /*3ab0*/                   HMMA.16816.F32.BF16 R116, R72.reuse, R112, R116 ;
        /*3ac0*/                   HMMA.16816.F32.BF16 R96, R72, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3ad0*/                   LDSM.16.M88.4 R72, [R6+UR12+0x10080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ae0*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3af0*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b00*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3b10*/                   LDSM.16.M88.4 R64, [R9+UR12+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b20*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3b30*/                   LDSM.16.M88.4 R112, [R9+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b40*/                   HMMA.16816.F32.BF16 R96, R100, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3b50*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b60*/                   IMAD.MOV.U32 R100, RZ, RZ, R72 ;
        /*3b70*/                   IMAD.MOV.U32 R101, RZ, RZ, R72 ;
        /*3b80*/                   IMAD.MOV.U32 R102, RZ, RZ, R73.reuse ;
        /*3b90*/                   IMAD.MOV.U32 R103, RZ, RZ, R73 ;
        /*3ba0*/                   IMAD.MOV.U32 R120, RZ, RZ, R74.reuse ;
        /*3bb0*/                   IMAD.MOV.U32 R121, RZ, RZ, R74 ;
        /*3bc0*/                   IMAD.MOV.U32 R122, RZ, RZ, R75.reuse ;
        /*3bd0*/                   HMMA.16816.F32.BF16 R104, R100, R80, R104 ;
        /*3be0*/                   IMAD.MOV.U32 R123, RZ, RZ, R75 ;
        /*3bf0*/                   IMAD.MOV.U32 R72, RZ, RZ, R74.reuse ;
        /*3c00*/                   IMAD.MOV.U32 R73, RZ, RZ, R74 ;
        /*3c10*/                   IMAD.MOV.U32 R74, RZ, RZ, R75 ;
        /*3c20*/                   HMMA.16816.F32.BF16 R88, R100.reuse, R64, R88 ;
        /*3c30*/                   HMMA.16816.F32.BF16 R116, R100.reuse, R112, R116 ;
        /*3c40*/                   HMMA.16816.F32.BF16 R96, R100, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3c50*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3c60*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3c70*/                   LDSM.16.M88.4 R80, [R21+UR12+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3c80*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3c90*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ca0*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3cb0*/                   LDSM.16.M88.4 R112, [R21+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3cc0*/                   HMMA.16816.F32.BF16 R96, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3cd0*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ce0*/                   IMAD.MOV.U32 R72, RZ, RZ, R100 ;
        /*3cf0*/                   IMAD.MOV.U32 R73, RZ, RZ, R100 ;
        /*3d00*/                   IMAD.MOV.U32 R74, RZ, RZ, R101.reuse ;
        /*3d10*/                   IMAD.MOV.U32 R75, RZ, RZ, R101 ;
        /*3d20*/                   IMAD.MOV.U32 R120, RZ, RZ, R102.reuse ;
        /*3d30*/                   IMAD.MOV.U32 R121, RZ, RZ, R102 ;
        /*3d40*/                   IMAD.MOV.U32 R122, RZ, RZ, R103.reuse ;
        /*3d50*/                   HMMA.16816.F32.BF16 R104, R72, R80, R104 ;
        /*3d60*/                   IMAD.MOV.U32 R123, RZ, RZ, R103 ;
        /*3d70*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*3d80*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*3d90*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*3da0*/                   HMMA.16816.F32.BF16 R88, R72.reuse, R64, R88 ;
        /*3db0*/                   HMMA.16816.F32.BF16 R116, R72.reuse, R112, R116 ;
        /*3dc0*/                   HMMA.16816.F32.BF16 R96, R72, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3dd0*/                   LDSM.16.M88.4 R72, [R6+UR12+0x10100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3de0*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3df0*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e00*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3e10*/                   LDSM.16.M88.4 R64, [R9+UR12+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e20*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3e30*/                   LDSM.16.M88.4 R112, [R9+UR12+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e40*/                   HMMA.16816.F32.BF16 R96, R100, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3e50*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e60*/                   IMAD.MOV.U32 R100, RZ, RZ, R72 ;
        /*3e70*/                   IMAD.MOV.U32 R101, RZ, RZ, R72 ;
        /*3e80*/                   IMAD.MOV.U32 R102, RZ, RZ, R73.reuse ;
        /*3e90*/                   IMAD.MOV.U32 R103, RZ, RZ, R73 ;
        /*3ea0*/                   IMAD.MOV.U32 R120, RZ, RZ, R74.reuse ;
        /*3eb0*/                   IMAD.MOV.U32 R121, RZ, RZ, R74 ;
        /*3ec0*/                   IMAD.MOV.U32 R122, RZ, RZ, R75.reuse ;
        /*3ed0*/                   HMMA.16816.F32.BF16 R104, R100, R80, R104 ;
        /*3ee0*/                   IMAD.MOV.U32 R123, RZ, RZ, R75 ;
        /*3ef0*/                   IMAD.MOV.U32 R72, RZ, RZ, R74.reuse ;
        /*3f00*/                   IMAD.MOV.U32 R73, RZ, RZ, R74 ;
        /*3f10*/                   IMAD.MOV.U32 R74, RZ, RZ, R75 ;
        /*3f20*/                   HMMA.16816.F32.BF16 R88, R100.reuse, R64, R88 ;
        /*3f30*/                   HMMA.16816.F32.BF16 R116, R100.reuse, R112, R116 ;
        /*3f40*/                   HMMA.16816.F32.BF16 R96, R100, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3f50*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3f60*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3f70*/                   LDSM.16.M88.4 R80, [R21+UR12+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3f80*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3f90*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3fa0*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3fb0*/                   LDSM.16.M88.4 R112, [R21+UR12+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3fc0*/                   HMMA.16816.F32.BF16 R96, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3fd0*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3fe0*/                   IMAD.MOV.U32 R72, RZ, RZ, R100 ;
        /*3ff0*/                   IMAD.MOV.U32 R73, RZ, RZ, R100 ;
        /*4000*/                   IMAD.MOV.U32 R74, RZ, RZ, R101.reuse ;
        /*4010*/                   IMAD.MOV.U32 R75, RZ, RZ, R101 ;
        /*4020*/                   IMAD.MOV.U32 R120, RZ, RZ, R102.reuse ;
        /*4030*/                   IMAD.MOV.U32 R121, RZ, RZ, R102 ;
        /*4040*/                   IMAD.MOV.U32 R122, RZ, RZ, R103.reuse ;
        /*4050*/                   HMMA.16816.F32.BF16 R104, R72, R80, R104 ;
        /*4060*/                   IMAD.MOV.U32 R123, RZ, RZ, R103 ;
        /*4070*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*4080*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*4090*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*40a0*/                   HMMA.16816.F32.BF16 R88, R72.reuse, R64, R88 ;
        /*40b0*/                   HMMA.16816.F32.BF16 R116, R72.reuse, R112, R116 ;
        /*40c0*/                   HMMA.16816.F32.BF16 R96, R72, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*40d0*/                   LDSM.16.M88.4 R72, [R6+UR12+0x10180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*40e0*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R82, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*40f0*/                   LDSM.16.M88.4 R80, [R9+UR12+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4100*/                   HMMA.16816.F32.BF16 R88, R120.reuse, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4110*/                   LDSM.16.M88.4 R64, [R9+UR12+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4120*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4130*/                   LDSM.16.M88.4 R112, [R9+UR12+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4140*/                   HMMA.16816.F32.BF16 R96, R100, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4150*/                   LDSM.16.M88.4 R48, [R9+UR12+0x6180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4160*/                   IMAD.MOV.U32 R100, RZ, RZ, R72 ;
        /*4170*/                   IMAD.MOV.U32 R101, RZ, RZ, R72 ;
        /*4180*/                   IMAD.MOV.U32 R102, RZ, RZ, R73.reuse ;
        /*4190*/                   IMAD.MOV.U32 R103, RZ, RZ, R73 ;
        /*41a0*/                   IMAD.MOV.U32 R120, RZ, RZ, R74.reuse ;
        /*41b0*/                   IMAD.MOV.U32 R121, RZ, RZ, R74 ;
        /*41c0*/                   IMAD.MOV.U32 R122, RZ, RZ, R75.reuse ;
        /*41d0*/                   HMMA.16816.F32.BF16 R104, R100, R80, R104 ;
        /*41e0*/                   IMAD.MOV.U32 R123, RZ, RZ, R75 ;
        /*41f0*/                   IMAD.MOV.U32 R80, RZ, RZ, R74.reuse ;
        /*4200*/                   IMAD.MOV.U32 R81, RZ, RZ, R74.reuse ;
        /*4210*/                   IMAD.MOV.U32 R72, RZ, RZ, R74.reuse ;
        /*4220*/                   HMMA.16816.F32.BF16 R88, R100, R64, R88 ;
        /*4230*/                   IMAD.MOV.U32 R73, RZ, RZ, R74 ;
        /*4240*/                   IMAD.MOV.U32 R74, RZ, RZ, R75 ;
        /*4250*/                   HMMA.16816.F32.BF16 R116, R100.reuse, R112, R116 ;
        /*4260*/                   HMMA.16816.F32.BF16 R96, R100, R48, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*4270*/                   LDSM.16.M88.4 R100, [R17+UR12+0x10180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4280*/                   HMMA.16816.F32.BF16 R104, R120, R82, R104 ;
        /*4290*/                   IMAD.MOV.U32 R82, RZ, RZ, R75 ;
        /*42a0*/                   IMAD.MOV.U32 R83, RZ, RZ, R75 ;
        /*42b0*/                   HMMA.16816.F32.BF16 R116, R120, R114, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*42c0*/                   LDSM.16.M88.4 R112, [R21+UR12+0x180] ;
        /*42d0*/                   LDSM.16.M88.4 R120, [R21+UR12+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*42e0*/                   HMMA.16816.F32.BF16 R88, R80, R66, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*42f0*/                   LDSM.16.M88.4 R64, [R21+UR12+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4300*/                   HMMA.16816.F32.BF16 R72, R72, R50, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4310*/                   LDSM.16.M88.4 R48, [R21+UR12+0x6180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4320*/                   IMAD.MOV.U32 R80, RZ, RZ, R100 ;
        /*4330*/                   IMAD.MOV.U32 R81, RZ, RZ, R100 ;
        /*4340*/                   IMAD.MOV.U32 R82, RZ, RZ, R101.reuse ;
        /*4350*/                   IMAD.MOV.U32 R83, RZ, RZ, R101 ;
        /*4360*/                   IMAD.MOV.U32 R100, RZ, RZ, R102.reuse ;
        /*4370*/                   IMAD.MOV.U32 R101, RZ, RZ, R102 ;
        /*4380*/                   HMMA.16816.F32.BF16 R116, R80.reuse, R112, R116 ;
        /*4390*/                   HMMA.16816.F32.BF16 R88, R80, R64, R88 ;
        /*43a0*/                   IMAD.MOV.U32 R64, RZ, RZ, R102.reuse ;
        /*43b0*/                   IMAD.MOV.U32 R65, RZ, RZ, R102 ;
        /*43c0*/                   HMMA.16816.F32.BF16 R72, R80.reuse, R48, R72 ;
        /*43d0*/                   HMMA.16816.F32.BF16 R104, R80, R120, R104 ;
        /*43e0*/                   IMAD.MOV.U32 R80, RZ, RZ, R102.reuse ;
        /*43f0*/                   IMAD.MOV.U32 R81, RZ, RZ, R102 ;
        /*4400*/                   IMAD.MOV.U32 R82, RZ, RZ, R103.reuse ;
        /*4410*/                   IMAD.MOV.U32 R83, RZ, RZ, R103.reuse ;
        /*4420*/                   IMAD.MOV.U32 R102, RZ, RZ, R103 ;
        /*4430*/                   HMMA.16816.F32.BF16 R88, R80, R66, R88 ;
        /*4440*/                   IMAD.MOV.U32 R66, RZ, RZ, R103.reuse ;
        /*4450*/                   IMAD.MOV.U32 R67, RZ, RZ, R103 ;
        /*4460*/                   HMMA.16816.F32.BF16 R116, R80, R114, R116 ;
        /*4470*/                   HMMA.16816.F32.BF16 R72, R64, R50, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4480*/                   FMUL R88, R88, UR17 ;
        /*4490*/                   FMUL R89, R89, UR17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*44a0*/                   HMMA.16816.F32.BF16 R104, R100, R122, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*44b0*/                   FSEL R26, R89, -1.00000002004087734272e+20, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*44c0*/                   FMUL R116, R116, UR17 ;
        /*44d0*/                   FMUL R117, R117, UR17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*44e0*/                   FSEL R88, R88, -1.00000002004087734272e+20, P0 ;
        /*44f0*/                   FSEL R116, R116, -1.00000002004087734272e+20, P6 ;
        /*4500*/                   LOP3.LUT P6, RZ, R24, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4510*/                   FMUL R72, R72, UR17 ;
        /*4520*/                   FMUL R73, R73, UR17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4530*/                   FSEL R50, R117, -1.00000002004087734272e+20, P1 ;
        /*4540*/                   FSEL R72, R72, -1.00000002004087734272e+20, P3 ;
        /*4550*/                   FSEL R30, R73, -1.00000002004087734272e+20, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4560*/                   FMUL R104, R104, UR17 ;
        /*4570*/                   FMUL R105, R105, UR17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4580*/                   FMNMX R24, R50, R116, !PT ;
        /*4590*/                   FMNMX R27, R30, R72, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*45a0*/                   FSEL R48, R105, -1.00000002004087734272e+20, P4 ;
        /*45b0*/                   FSEL R104, R104, -1.00000002004087734272e+20, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*45c0*/                   FMNMX3 R27, R88, R26, R27, !PT ;
        /*45d0*/                   FMNMX R25, R48, R104, !PT ;
        /*45e0*/                   FMNMX3 R24, R24, R25, R27, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*45f0*/                   SHFL.BFLY PT, R25, R24, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4600*/                   FMNMX R25, R24, R25, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*4610*/                   SHFL.BFLY PT, R64, R25, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4620*/                   FMNMX R27, R25, R64, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*4630*/                   STS [R14+UR12+0x11000], R27 ;
        /*4640*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*4650*/                   LDS R29, [R5+0x11000] ;
        /*4660*/                   SHFL.BFLY PT, R175, R29, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 247
        /*4670*/                   FMNMX3 R175, R28, R29, R175, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4680*/                   FADD R50, R50, -R175.reuse ;
        /*4690*/                   FADD R116, R116, -R175.reuse ;
        /*46a0*/                   FADD R104, R104, -R175.reuse ;
        /*46b0*/                   FADD R48, R48, -R175.reuse ;
        /*46c0*/                   FADD R88, R88, -R175.reuse ;
        /*46d0*/                   FADD R26, R26, -R175.reuse ;
        /*46e0*/                   FADD R30, R30, -R175.reuse ;
        /*46f0*/                   FADD R72, R72, -R175 ;
        /*4700*/                   MUFU.EX2 R50, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*4710*/                   FADD R177, -R175, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4720*/                   MUFU.EX2 R116, R116 ;
        /*4730*/                   MUFU.EX2 R104, R104 ;
        /*4740*/                   MUFU.EX2 R48, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4750*/                   FSEL R166, R50, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4760*/                   MUFU.EX2 R88, R88 ;
        /*4770*/                   ISETP.NE.AND P1, PT, R31, RZ, PT ;
        /*4780*/                   MUFU.EX2 R26, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4790*/                   FSEL R167, R116, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*47a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*47b0*/                   FSEL R164, R104, RZ, P6 ;
        /*47c0*/                   FSEL R165, R48, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*47d0*/                   MUFU.EX2 R30, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*47e0*/                   F2FP.BF16.F32.PACK_AB R48, R166, R167 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*47f0*/                   FSEL R163, R88, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4800*/                   MUFU.EX2 R72, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4810*/                   F2FP.BF16.F32.PACK_AB R49, R165, R164 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4820*/                   FADD R164, R167, R164 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4830*/                   FSEL R162, R26, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*4840*/                   MUFU.EX2 R177, R177 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4850*/                   FADD R165, R166, R165 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*4860*/                   ISETP.GE.U32.AND P2, PT, R3, R172, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4870*/                   F2FP.BF16.F32.PACK_AB R50, R162, R163 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4880*/                   FSEL R161, R30, RZ, P5 ;
        /*4890*/                   FSEL R160, R72, RZ, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*48a0*/                   FADD R162, R162, R161 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*48b0*/                   F2FP.BF16.F32.PACK_AB R51, R161, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*48c0*/                   FMUL R136, R177.reuse, R56 ;
        /*48d0*/                   FMUL R137, R177.reuse, R57 ;
        /*48e0*/                   FMUL R138, R177.reuse, R58 ;
        /*48f0*/                   FMUL R139, R177.reuse, R59 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4900*/                   STSM.16.M88.4 [R7+0x11000], R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4910*/                   FMUL R120, R177.reuse, R40 ;
        /*4920*/                   FMUL R121, R177.reuse, R41 ;
        /*4930*/                   FMUL R122, R177.reuse, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4940*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4950*/                   FMUL R123, R177.reuse, R43 ;
        /*4960*/                   FMUL R104, R177.reuse, R32 ;
        /*4970*/                   FMUL R105, R177.reuse, R33 ;
        /*4980*/                   FMUL R106, R177.reuse, R34 ;
        /*4990*/                   FMUL R107, R177.reuse, R35 ;
        /*49a0*/                   FMUL R148, R177.reuse, R148 ;
        /*49b0*/                   FMUL R149, R177.reuse, R149 ;
        /*49c0*/                   FMUL R150, R177.reuse, R150 ;
        /*49d0*/                   FMUL R151, R177.reuse, R151 ;
        /*49e0*/                   FMUL R152, R177.reuse, R152 ;
        /*49f0*/                   FMUL R153, R177.reuse, R153 ;
        /*4a00*/                   FMUL R154, R177.reuse, R154 ;
        /*4a10*/                   FMUL R155, R177, R155 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4a20*/                   FADD R163, R163, R160 ;
        /*4a30*/                   FADD R162, R165, R162 ;
        /*4a40*/                   FADD R163, R164, R163 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4a50*/                   FADD R162, R163, R162 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4a60*/                   LDSM.16.M88.4 R24, [R8+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4a70*/                   LDSM.16.MT88.4 R132, [R15+UR12+0x8000] ;
        /*4a80*/                   LDSM.16.MT88.4 R116, [R18+UR12+0x8000] ;
        /*4a90*/                   LDSM.16.MT88.4 R100, [R19+UR12+0x8000] ;
        /*4aa0*/                   LDSM.16.MT88.4 R32, [R15+UR12+0x8080] ;
	// Compute PV with tensor cores and rescale the accumulated values using the new running maximum.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4ab0*/                   IMAD.MOV.U32 R28, RZ, RZ, R24 ;
        /*4ac0*/                   IMAD.MOV.U32 R29, RZ, RZ, R24.reuse ;
        /*4ad0*/                   IMAD.MOV.U32 R30, RZ, RZ, R25.reuse ;
        /*4ae0*/                   IMAD.MOV.U32 R31, RZ, RZ, R25.reuse ;
        /*4af0*/                   IMAD.MOV.U32 R40, RZ, RZ, R24.reuse ;
        /*4b00*/                   IMAD.MOV.U32 R41, RZ, RZ, R24 ;
        /*4b10*/                   IMAD.MOV.U32 R42, RZ, RZ, R25.reuse ;
        /*4b20*/                   HMMA.16816.F32.BF16 R136, R28, R132, R136 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4b30*/                   LDSM.16.MT88.4 R28, [R20+UR12+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4b40*/                   IMAD.MOV.U32 R43, RZ, RZ, R25 ;
        /*4b50*/                   IMAD.MOV.U32 R48, RZ, RZ, R24.reuse ;
        /*4b60*/                   IMAD.MOV.U32 R49, RZ, RZ, R24.reuse ;
        /*4b70*/                   IMAD.MOV.U32 R50, RZ, RZ, R25.reuse ;
        /*4b80*/                   HMMA.16816.F32.BF16 R120, R40, R116, R120 ;
        /*4b90*/                   IMAD.MOV.U32 R51, RZ, RZ, R25 ;
        /*4ba0*/                   IMAD.MOV.U32 R56, RZ, RZ, R24.reuse ;
        /*4bb0*/                   IMAD.MOV.U32 R57, RZ, RZ, R24 ;
        /*4bc0*/                   IMAD.MOV.U32 R58, RZ, RZ, R25.reuse ;
        /*4bd0*/                   HMMA.16816.F32.BF16 R104, R40, R100, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4be0*/                   FMUL R40, R177.reuse, R36 ;
        /*4bf0*/                   FMUL R41, R177.reuse, R37 ;
        /*4c00*/                   FMUL R42, R177.reuse, R38 ;
        /*4c10*/                   FMUL R43, R177, R39 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4c20*/                   IMAD.MOV.U32 R59, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4c30*/                   LDSM.16.MT88.4 R36, [R18+UR12+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4c40*/                   IMAD.MOV.U32 R64, RZ, RZ, R24.reuse ;
        /*4c50*/                   IMAD.MOV.U32 R65, RZ, RZ, R24 ;
        /*4c60*/                   IMAD.MOV.U32 R66, RZ, RZ, R25.reuse ;
        /*4c70*/                   IMAD.MOV.U32 R67, RZ, RZ, R25.reuse ;
        /*4c80*/                   IMAD.MOV.U32 R72, RZ, RZ, R24.reuse ;
        /*4c90*/                   IMAD.MOV.U32 R73, RZ, RZ, R24 ;
        /*4ca0*/                   IMAD.MOV.U32 R74, RZ, RZ, R25.reuse ;
        /*4cb0*/                   IMAD.MOV.U32 R75, RZ, RZ, R25 ;
        /*4cc0*/                   IMAD.MOV.U32 R80, RZ, RZ, R24.reuse ;
        /*4cd0*/                   HMMA.16816.F32.BF16 R40, R48, R28, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4ce0*/                   FMUL R48, R177.reuse, R44 ;
        /*4cf0*/                   FMUL R49, R177.reuse, R45 ;
        /*4d00*/                   FMUL R50, R177.reuse, R46 ;
        /*4d10*/                   FMUL R51, R177, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4d20*/                   IMAD.MOV.U32 R81, RZ, RZ, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4d30*/                   LDSM.16.MT88.4 R44, [R19+UR12+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4d40*/                   IMAD.MOV.U32 R82, RZ, RZ, R25.reuse ;
        /*4d50*/                   IMAD.MOV.U32 R83, RZ, RZ, R25 ;
        /*4d60*/                   HMMA.16816.F32.BF16 R48, R56, R32, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4d70*/                   FMUL R56, R177.reuse, R52 ;
        /*4d80*/                   FMUL R57, R177.reuse, R53 ;
        /*4d90*/                   FMUL R58, R177.reuse, R54 ;
        /*4da0*/                   FMUL R59, R177.reuse, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4db0*/                   IMAD.MOV.U32 R88, RZ, RZ, R24.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4dc0*/                   LDSM.16.MT88.4 R52, [R20+UR12+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4dd0*/                   IMAD.MOV.U32 R89, RZ, RZ, R24.reuse ;
        /*4de0*/                   IMAD.MOV.U32 R90, RZ, RZ, R25.reuse ;
        /*4df0*/                   HMMA.16816.F32.BF16 R56, R64, R36, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4e00*/                   FMUL R64, R177.reuse, R60 ;
        /*4e10*/                   FMUL R65, R177.reuse, R61 ;
        /*4e20*/                   FMUL R66, R177.reuse, R62 ;
        /*4e30*/                   FMUL R67, R177, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4e40*/                   IMAD.MOV.U32 R91, RZ, RZ, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4e50*/                   LDSM.16.MT88.4 R60, [R15+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4e60*/                   IMAD.MOV.U32 R96, RZ, RZ, R24 ;
        /*4e70*/                   IMAD.MOV.U32 R97, RZ, RZ, R24.reuse ;
        /*4e80*/                   IMAD.MOV.U32 R98, RZ, RZ, R25.reuse ;
        /*4e90*/                   IMAD.MOV.U32 R99, RZ, RZ, R25.reuse ;
        /*4ea0*/                   IMAD.MOV.U32 R112, RZ, RZ, R24.reuse ;
        /*4eb0*/                   IMAD.MOV.U32 R113, RZ, RZ, R24 ;
        /*4ec0*/                   IMAD.MOV.U32 R114, RZ, RZ, R25 ;
        /*4ed0*/                   IMAD.MOV.U32 R115, RZ, RZ, R25.reuse ;
        /*4ee0*/                   IMAD.MOV.U32 R128, RZ, RZ, R24.reuse ;
        /*4ef0*/                   HMMA.16816.F32.BF16 R64, R72, R44, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4f00*/                   FMUL R72, R177.reuse, R68 ;
        /*4f10*/                   FMUL R73, R177.reuse, R69 ;
        /*4f20*/                   FMUL R74, R177.reuse, R70 ;
        /*4f30*/                   FMUL R75, R177, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4f40*/                   IMAD.MOV.U32 R129, RZ, RZ, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4f50*/                   LDSM.16.MT88.4 R68, [R18+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4f60*/                   IMAD.MOV.U32 R130, RZ, RZ, R25 ;
        /*4f70*/                   IMAD.MOV.U32 R131, RZ, RZ, R25.reuse ;
        /*4f80*/                   HMMA.16816.F32.BF16 R72, R80, R52, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4f90*/                   FMUL R80, R177.reuse, R76 ;
        /*4fa0*/                   FMUL R81, R177.reuse, R77 ;
        /*4fb0*/                   FMUL R82, R177.reuse, R78 ;
        /*4fc0*/                   FMUL R83, R177, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4fd0*/                   IMAD.MOV.U32 R144, RZ, RZ, R24.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4fe0*/                   LDSM.16.MT88.4 R76, [R19+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4ff0*/                   IMAD.MOV.U32 R145, RZ, RZ, R24 ;
        /*5000*/                   IMAD.MOV.U32 R146, RZ, RZ, R25 ;
        /*5010*/                   HMMA.16816.F32.BF16 R80, R88, R60, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5020*/                   FMUL R88, R177.reuse, R84 ;
        /*5030*/                   FMUL R89, R177.reuse, R85 ;
        /*5040*/                   FMUL R90, R177.reuse, R86 ;
        /*5050*/                   FMUL R91, R177, R87 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5060*/                   IMAD.MOV.U32 R147, RZ, RZ, R25.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5070*/                   LDSM.16.MT88.4 R84, [R20+UR12+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5080*/                   IMAD.MOV.U32 R156, RZ, RZ, R24.reuse ;
        /*5090*/                   IMAD.MOV.U32 R157, RZ, RZ, R24 ;
        /*50a0*/                   IMAD.MOV.U32 R158, RZ, RZ, R25 ;
        /*50b0*/                   IMAD.MOV.U32 R159, RZ, RZ, R25 ;
        /*50c0*/                   IMAD.MOV.U32 R132, RZ, RZ, R26.reuse ;
        /*50d0*/                   IMAD.MOV.U32 R133, RZ, RZ, R26.reuse ;
        /*50e0*/                   IMAD.MOV.U32 R116, RZ, RZ, R26.reuse ;
        /*50f0*/                   IMAD.MOV.U32 R117, RZ, RZ, R26.reuse ;
        /*5100*/                   IMAD.MOV.U32 R100, RZ, RZ, R26.reuse ;
        /*5110*/                   HMMA.16816.F32.BF16 R88, R96, R68, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5120*/                   FMUL R96, R177.reuse, R92 ;
        /*5130*/                   FMUL R97, R177.reuse, R93 ;
        /*5140*/                   FMUL R98, R177.reuse, R94 ;
        /*5150*/                   FMUL R99, R177, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5160*/                   IMAD.MOV.U32 R101, RZ, RZ, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5170*/                   LDSM.16.MT88.4 R92, [R15+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5180*/                   IMAD.MOV.U32 R28, RZ, RZ, R26 ;
        /*5190*/                   IMAD.MOV.U32 R29, RZ, RZ, R26.reuse ;
        /*51a0*/                   HMMA.16816.F32.BF16 R96, R112, R76, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*51b0*/                   FMUL R112, R177.reuse, R108 ;
        /*51c0*/                   FMUL R113, R177.reuse, R109 ;
        /*51d0*/                   FMUL R114, R177.reuse, R110 ;
        /*51e0*/                   FMUL R115, R177, R111 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*51f0*/                   IMAD.MOV.U32 R32, RZ, RZ, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5200*/                   LDSM.16.MT88.4 R108, [R18+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5210*/                   IMAD.MOV.U32 R33, RZ, RZ, R26.reuse ;
        /*5220*/                   IMAD.MOV.U32 R36, RZ, RZ, R26 ;
        /*5230*/                   HMMA.16816.F32.BF16 R112, R128, R84, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5240*/                   FMUL R128, R177.reuse, R124 ;
        /*5250*/                   FMUL R129, R177.reuse, R125 ;
        /*5260*/                   FMUL R130, R177.reuse, R126 ;
        /*5270*/                   FMUL R131, R177.reuse, R127 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5280*/                   IMAD.MOV.U32 R37, RZ, RZ, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5290*/                   LDSM.16.MT88.4 R124, [R19+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*52a0*/                   IMAD.MOV.U32 R24, RZ, RZ, R26.reuse ;
        /*52b0*/                   IMAD.MOV.U32 R25, RZ, RZ, R26 ;
        /*52c0*/                   HMMA.16816.F32.BF16 R128, R144, R92, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*52d0*/                   FMUL R144, R177.reuse, R140 ;
        /*52e0*/                   FMUL R145, R177.reuse, R141 ;
        /*52f0*/                   FMUL R146, R177.reuse, R142 ;
        /*5300*/                   FMUL R147, R177, R143 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5310*/                   LDSM.16.MT88.4 R140, [R20+UR12+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5320*/                   HMMA.16816.F32.BF16 R144, R156.reuse, R108, R144 ;
        /*5330*/                   HMMA.16816.F32.BF16 R148, R156.reuse, R124, R148 ;
        /*5340*/                   HMMA.16816.F32.BF16 R152, R156, R140, R152 ;
        /*5350*/                   IMAD.MOV.U32 R156, RZ, RZ, R26 ;
        /*5360*/                   IMAD.MOV.U32 R157, RZ, RZ, R26 ;
        /*5370*/                   IMAD.MOV.U32 R158, RZ, RZ, R27.reuse ;
        /*5380*/                   IMAD.MOV.U32 R159, RZ, RZ, R27.reuse ;
        /*5390*/                   IMAD.MOV.U32 R26, RZ, RZ, R27 ;
        /*53a0*/                   HMMA.16816.F32.BF16 R136, R156, R134, R136 ;
        /*53b0*/                   IMAD.MOV.U32 R134, RZ, RZ, R27.reuse ;
        /*53c0*/                   IMAD.MOV.U32 R135, RZ, RZ, R27 ;
        /*53d0*/                   HMMA.16816.F32.BF16 R120, R132, R118, R120 ;
        /*53e0*/                   IMAD.MOV.U32 R118, RZ, RZ, R27.reuse ;
        /*53f0*/                   IMAD.MOV.U32 R119, RZ, RZ, R27 ;
        /*5400*/                   HMMA.16816.F32.BF16 R132, R24, R142, R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5410*/                   LDSM.16.MT88.4 R140, [R18+UR12+0xc180] ;
        /*5420*/                   LDSM.16.MT88.4 R152, [R20+UR12+0xc180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5430*/                   HMMA.16816.F32.BF16 R104, R116, R102, R104 ;
        /*5440*/                   IMAD.MOV.U32 R102, RZ, RZ, R27.reuse ;
        /*5450*/                   IMAD.MOV.U32 R103, RZ, RZ, R27 ;
        /*5460*/                   HMMA.16816.F32.BF16 R40, R100, R30, R40 ;
        /*5470*/                   IMAD.MOV.U32 R30, RZ, RZ, R27.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5480*/                   LDSM.16.MT88.4 R100, [R19+UR12+0xc080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5490*/                   IMAD.MOV.U32 R31, RZ, RZ, R27 ;
        /*54a0*/                   HMMA.16816.F32.BF16 R48, R28, R34, R48 ;
        /*54b0*/                   IMAD.MOV.U32 R34, RZ, RZ, R27.reuse ;
        /*54c0*/                   IMAD.MOV.U32 R35, RZ, RZ, R27 ;
        /*54d0*/                   HMMA.16816.F32.BF16 R56, R28, R38, R56 ;
        /*54e0*/                   IMAD.MOV.U32 R38, RZ, RZ, R27.reuse ;
        /*54f0*/                   IMAD.MOV.U32 R39, RZ, RZ, R27 ;
        /*5500*/                   HMMA.16816.F32.BF16 R64, R28.reuse, R46, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5510*/                   LDSM.16.MT88.4 R44, [R15+UR12+0xc080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5520*/                   HMMA.16816.F32.BF16 R72, R28.reuse, R54, R72 ;
        /*5530*/                   HMMA.16816.F32.BF16 R80, R28.reuse, R62, R80 ;
        /*5540*/                   HMMA.16816.F32.BF16 R88, R28.reuse, R70, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5550*/                   LDSM.16.MT88.4 R68, [R20+UR12+0xc080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5560*/                   HMMA.16816.F32.BF16 R96, R28.reuse, R78, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5570*/                   LDSM.16.MT88.4 R76, [R15+UR12+0xc100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5580*/                   HMMA.16816.F32.BF16 R112, R28, R86, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*5590*/                   LDSM.16.M88.4 R28, [R16+UR12+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*55a0*/                   LDSM.16.MT88.4 R84, [R18+UR12+0xc100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*55b0*/                   HMMA.16816.F32.BF16 R92, R32, R94, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*55c0*/                   LDSM.16.MT88.4 R32, [R15+UR12+0xc000] ;
        /*55d0*/                   LDSM.16.MT88.4 R128, [R18+UR12+0xc000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*55e0*/                   HMMA.16816.F32.BF16 R144, R36.reuse, R110, R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*55f0*/                   LDSM.16.MT88.4 R108, [R20+UR12+0xc100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5600*/                   HMMA.16816.F32.BF16 R36, R36, R126, R148 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5610*/                   LDSM.16.MT88.4 R124, [R15+UR12+0xc180] ;
        /*5620*/                   LDSM.16.MT88.4 R148, [R19+UR12+0xc180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5630*/                   IMAD.MOV.U32 R24, RZ, RZ, R28 ;
        /*5640*/                   IMAD.MOV.U32 R25, RZ, RZ, R28.reuse ;
        /*5650*/                   IMAD.MOV.U32 R26, RZ, RZ, R29.reuse ;
        /*5660*/                   IMAD.MOV.U32 R27, RZ, RZ, R29.reuse ;
        /*5670*/                   IMAD.MOV.U32 R52, RZ, RZ, R28.reuse ;
        /*5680*/                   IMAD.MOV.U32 R53, RZ, RZ, R28 ;
        /*5690*/                   IMAD.MOV.U32 R54, RZ, RZ, R29.reuse ;
        /*56a0*/                   HMMA.16816.F32.BF16 R136, R24, R32, R136 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*56b0*/                   SHFL.BFLY PT, R25, R162, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*56c0*/                   IMAD.MOV.U32 R55, RZ, RZ, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*56d0*/                   SHF.R.U32.HI R32, RZ, 0x2, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*56e0*/                   HMMA.16816.F32.BF16 R60, R52, R44, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*56f0*/                   LDSM.16.MT88.4 R52, [R18+UR12+0xc080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5700*/                   IMAD.MOV.U32 R48, RZ, RZ, R28.reuse ;
        /*5710*/                   IMAD.MOV.U32 R49, RZ, RZ, R28 ;
        /*5720*/                   IMAD.MOV.U32 R50, RZ, RZ, R29.reuse ;
        /*5730*/                   IMAD.MOV.U32 R51, RZ, RZ, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*5740*/                   IMAD.MOV.U32 R44, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5750*/                   HMMA.16816.F32.BF16 R156, R48.reuse, R128, R120 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*5760*/                   FADD R162, R162, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5770*/                   LDSM.16.MT88.4 R120, [R20+UR12+0xc000] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5780*/                   SHFL.BFLY PT, R33, R162, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5790*/                   HMMA.16816.F32.BF16 R24, R48.reuse, R124, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*57a0*/                   LDSM.16.MT88.4 R92, [R19+UR12+0xc100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*57b0*/                   HMMA.16816.F32.BF16 R80, R48.reuse, R76, R80 ;
        /*57c0*/                   HMMA.16816.F32.BF16 R88, R48.reuse, R84, R88 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*57d0*/                   FADD R45, R162, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*57e0*/                   IMNMX.U32 R33, R32, 0x1ff, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*57f0*/                   LDSM.16.MT88.4 R160, [R19+UR12+0xc000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5800*/                   HMMA.16816.F32.BF16 R116, R48, R52, R56 ;
        /*5810*/                   IMAD.U32 R52, RZ, RZ, UR13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*5820*/                   LEA R32, P1, R33, UR7, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5830*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*5840*/                   ISETP.LT.AND P0, PT, R52, UR18, !P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*5850*/                   LEA.HI.X R33, R33, UR8, RZ, 0x2, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5860*/                   STS [R14+UR12+0x11000], R45 ;
        /*5870*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*5880*/               @P0 LDG.E R44, desc[UR24][R32.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*5890*/                   LOP3.LUT R49, R0, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*58a0*/                   IMAD.MOV.U32 R174, RZ, RZ, -0x1 ;
        /*58b0*/                   PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*58c0*/                   IMAD.MOV.U32 R56, RZ, RZ, R28 ;
        /*58d0*/                   IMAD.MOV.U32 R57, RZ, RZ, R28 ;
        /*58e0*/                   IMAD.MOV.U32 R58, RZ, RZ, R29.reuse ;
        /*58f0*/                   IMAD.MOV.U32 R59, RZ, RZ, R29 ;
        /*5900*/                   HMMA.16816.F32.BF16 R96, R56, R92, R96 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*5910*/                   IMAD R48, R44, 0x4, R49 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*5920*/               @P2 IMAD.IADD R48, R12, 0x1, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*5930*/                   IMAD.IADD R44, R3, 0x1, -R172 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5940*/                   IMNMX R48, R48, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*5950*/                   ISETP.GE.AND P0, PT, R44, R171, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*5960*/               @P2 SEL R48, R48, 0xffffffff, !P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5970*/                   IMNMX R179, RZ, R48, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 192
        /*5980*/                   ISETP.LT.U32.AND P1, PT, R48, 0x100100, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*5990*/                   IMAD.HI.U32 R176, R179, -0xf0f0f0f, RZ ;
        /*59a0*/                   ISETP.LT.AND P0, PT, R52, UR18, P1 ;
        /*59b0*/                   SHF.R.U32.HI R176, RZ, 0xa, R176 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*59c0*/                   IMNMX.U32 R33, R176, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*59d0*/                   LEA R32, P2, R33, UR10, 0x2 ;
        /*59e0*/                   LEA.HI.X R33, R33, UR11, RZ, 0x2, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*59f0*/               @P0 LDG.E R174, desc[UR24][R32.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5a00*/                   IMAD.MOV.U32 R48, RZ, RZ, R28.reuse ;
        /*5a10*/                   LOP3.LUT R173, R173, 0xfffffdff, RZ, 0xc0, !PT ;
        /*5a20*/                   IMAD.MOV.U32 R49, RZ, RZ, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*5a30*/                   IADD3 R3, PT, PT, R3, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5a40*/                   IMAD.MOV.U32 R128, RZ, RZ, R30.reuse ;
        /*5a50*/                   IMAD.MOV.U32 R129, RZ, RZ, R30.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*5a60*/                   IMAD R176, R176, -0x440, R179 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5a70*/                   HMMA.16816.F32.BF16 R48, R48, R140, R144 ;
        /*5a80*/                   IMAD.MOV.U32 R32, RZ, RZ, R30 ;
        /*5a90*/                   IMAD.MOV.U32 R33, RZ, RZ, R30 ;
        /*5aa0*/                   HMMA.16816.F32.BF16 R144, R56.reuse, R160, R104 ;
        /*5ab0*/                   HMMA.16816.F32.BF16 R104, R56, R100, R64 ;
        /*5ac0*/                   IMAD.MOV.U32 R100, RZ, RZ, R30.reuse ;
        /*5ad0*/                   IMAD.MOV.U32 R101, RZ, RZ, R30 ;
        /*5ae0*/                   HMMA.16816.F32.BF16 R64, R56, R148, R36 ;
        /*5af0*/                   IMAD.MOV.U32 R36, RZ, RZ, R28.reuse ;
        /*5b00*/                   IMAD.MOV.U32 R37, RZ, RZ, R28 ;
        /*5b10*/                   IMAD.MOV.U32 R38, RZ, RZ, R29.reuse ;
        /*5b20*/                   IMAD.MOV.U32 R39, RZ, RZ, R29 ;
        /*5b30*/                   HMMA.16816.F32.BF16 R36, R36, R120, R40 ;
        /*5b40*/                   IMAD.MOV.U32 R40, RZ, RZ, R28.reuse ;
        /*5b50*/                   IMAD.MOV.U32 R41, RZ, RZ, R28 ;
        /*5b60*/                   IMAD.MOV.U32 R42, RZ, RZ, R29.reuse ;
        /*5b70*/                   IMAD.MOV.U32 R43, RZ, RZ, R29 ;
        /*5b80*/                   IMAD.MOV.U32 R120, RZ, RZ, R30.reuse ;
        /*5b90*/                   IMAD.MOV.U32 R121, RZ, RZ, R30 ;
        /*5ba0*/                   HMMA.16816.F32.BF16 R164, R40.reuse, R68, R72 ;
        /*5bb0*/                   IMAD.MOV.U32 R72, RZ, RZ, R28.reuse ;
        /*5bc0*/                   IMAD.MOV.U32 R73, RZ, RZ, R28 ;
        /*5bd0*/                   IMAD.MOV.U32 R74, RZ, RZ, R29.reuse ;
        /*5be0*/                   IMAD.MOV.U32 R75, RZ, RZ, R29 ;
        /*5bf0*/                   HMMA.16816.F32.BF16 R112, R40, R108, R112 ;
        /*5c00*/                   IMAD.MOV.U32 R40, RZ, RZ, R30.reuse ;
        /*5c10*/                   IMAD.MOV.U32 R41, RZ, RZ, R30 ;
        /*5c20*/                   IMAD.MOV.U32 R42, RZ, RZ, R31.reuse ;
        /*5c30*/                   IMAD.MOV.U32 R43, RZ, RZ, R31.reuse ;
        /*5c40*/                   HMMA.16816.F32.BF16 R72, R72, R152, R132 ;
        /*5c50*/                   HMMA.16816.F32.BF16 R56, R40, R34, R136 ;
        /*5c60*/                   IMAD.MOV.U32 R34, RZ, RZ, R31 ;
        /*5c70*/                   IMAD.MOV.U32 R35, RZ, RZ, R31 ;
        /*5c80*/                   HMMA.16816.F32.BF16 R40, R32, R130, R156 ;
        /*5c90*/                   IMAD.MOV.U32 R130, RZ, RZ, R31.reuse ;
        /*5ca0*/                   IMAD.MOV.U32 R131, RZ, RZ, R31 ;
        /*5cb0*/                   HMMA.16816.F32.BF16 R32, R32, R162, R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*5cc0*/                   LOP3.LUT R144, R0, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5cd0*/                   IMAD.SHL.U32 R144, R144, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5ce0*/                   HMMA.16816.F32.BF16 R36, R128, R122, R36 ;
        /*5cf0*/                   IMAD.MOV.U32 R122, RZ, RZ, R31.reuse ;
        /*5d00*/                   IMAD.MOV.U32 R123, RZ, RZ, R31 ;
        /*5d10*/                   HMMA.16816.F32.BF16 R44, R120, R46, R60 ;
        /*5d20*/                   IMAD.MOV.U32 R60, RZ, RZ, R30.reuse ;
        /*5d30*/                   IMAD.MOV.U32 R61, RZ, RZ, R30 ;
        /*5d40*/                   IMAD.MOV.U32 R62, RZ, RZ, R31.reuse ;
        /*5d50*/                   IMAD.MOV.U32 R63, RZ, RZ, R31 ;
        /*5d60*/                   HMMA.16816.F32.BF16 R52, R60.reuse, R54, R116 ;
        /*5d70*/                   HMMA.16816.F32.BF16 R60, R60, R102, R104 ;
        /*5d80*/                   IMAD.MOV.U32 R102, RZ, RZ, R31.reuse ;
        /*5d90*/                   IMAD.MOV.U32 R103, RZ, RZ, R31 ;
        /*5da0*/                   HMMA.16816.F32.BF16 R76, R100.reuse, R78, R80 ;
        /*5db0*/                   IMAD.MOV.U32 R80, RZ, RZ, R30.reuse ;
        /*5dc0*/                   IMAD.MOV.U32 R81, RZ, RZ, R30.reuse ;
        /*5dd0*/                   IMAD.MOV.U32 R82, RZ, RZ, R31.reuse ;
        /*5de0*/                   IMAD.MOV.U32 R83, RZ, RZ, R31 ;
        /*5df0*/                   HMMA.16816.F32.BF16 R68, R100, R70, R164 ;
        /*5e00*/                   HMMA.16816.F32.BF16 R84, R80, R86, R88 ;
        /*5e10*/                   IMAD.MOV.U32 R88, RZ, RZ, R30 ;
        /*5e20*/                   IMAD.MOV.U32 R89, RZ, RZ, R30.reuse ;
        /*5e30*/                   IMAD.MOV.U32 R90, RZ, RZ, R31.reuse ;
        /*5e40*/                   IMAD.MOV.U32 R91, RZ, RZ, R31 ;
        /*5e50*/                   HMMA.16816.F32.BF16 R92, R80.reuse, R94, R96 ;
        /*5e60*/                   HMMA.16816.F32.BF16 R108, R80, R110, R112 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5e70*/                   LDS R82, [R5+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5e80*/                   HMMA.16816.F32.BF16 R124, R88, R126, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5e90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5ea0*/                   IMAD.MOV.U32 R24, RZ, RZ, R30 ;
        /*5eb0*/                   IMAD.MOV.U32 R25, RZ, RZ, R30 ;
        /*5ec0*/                   IMAD.MOV.U32 R26, RZ, RZ, R31.reuse ;
        /*5ed0*/                   IMAD.MOV.U32 R27, RZ, RZ, R31 ;
        /*5ee0*/                   HMMA.16816.F32.BF16 R148, R24.reuse, R150, R64 ;
        /*5ef0*/                   HMMA.16816.F32.BF16 R140, R24, R142, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*5f00*/                   IMAD R48, R176.reuse, UR23, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*5f10*/                   IMAD R176, R176, UR30, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5f20*/                   IMAD.SHL.U32 R80, R48.reuse, 0x2, RZ ;
        /*5f30*/                   IMAD.HI R48, R48, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5f40*/                   SHFL.BFLY PT, R65, R82, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*5f50*/                   FADD R82, R82, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 257
        /*5f60*/                   FFMA R4, R177, R4, R82 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*5f70*/                   ISETP.GE.AND P0, PT, R174.reuse, UR20, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5f80*/                   IMNMX R146, RZ, R174, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 212
        /*5f90*/                   ISETP.GT.AND P0, PT, R174, -0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5fa0*/                   IMAD.WIDE.U32 R28, R146, UR22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*5fb0*/                   PLOP3.LUT P4, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5fc0*/                   IMAD R29, R146, UR44, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5fd0*/                   SEL R145, RZ, 0x1, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5fe0*/                   LEA R81, P2, R28, UR26, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5ff0*/                   STS.U8 [R22+0x11000], R145 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6000*/                   LEA.HI.X R29, R28, UR27, R29, 0x1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6010*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6020*/                   IADD3 R80, P0, P1, R80, UR45, R81 ;
        /*6030*/               @P4 LOP3.LUT R173, R173, 0x200, RZ, 0xfc, !PT ;
        /*6040*/                   IADD3.X R81, PT, PT, R48, UR15, R29, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*6050*/                   IMAD.U32 R29, RZ, RZ, UR13 ;
        /*6060*/                   LOP3.LUT R173, R173, 0xfffffffe, RZ, 0xc0, !PT ;
        /*6070*/                   UIADD3 UR13, UPT, UPT, UR13, 0x4, URZ ;
        /*6080*/                   ISETP.GE.AND P1, PT, R29, UR18, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6090*/                   IMAD.MOV.U32 R29, RZ, RZ, R30.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*60a0*/                   UISETP.GE.U32.AND UP1, UPT, UR13, UR6, UPT ;
        /*60b0*/                   P2R R183, PR, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*60c0*/                   LDS.U8 R28, [UR43+0x11000] ;
        /*60d0*/                   LDS.U8 R64, [UR43+0x11001] ;
        /*60e0*/                   LDS.U8 R66, [UR43+0x11004] ;
        /*60f0*/                   LDS.U8 R157, [UR43+0x11005] ;
        /*6100*/                   LDS.U8 R67, [UR43+0x11008] ;
        /*6110*/                   LDS.U8 R156, [UR43+0x11009] ;
        /*6120*/                   LDS.U8 R83, [UR43+0x1100c] ;
        /*6130*/                   LDS.U8 R147, [UR43+0x1100d] ;
        /*6140*/                   LDS.U8 R88, [UR43+0x11010] ;
        /*6150*/                   LDS.U8 R89, [UR43+0x11011] ;
        /*6160*/                   LDS.U8 R106, [UR43+0x11014] ;
        /*6170*/                   LOP3.LUT P0, RZ, R28, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*6180*/                   IMAD.MOV.U32 R28, RZ, RZ, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6190*/                   LDS.U8 R174, [UR43+0x11015] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*61a0*/                   IMAD.MOV.U32 R30, RZ, RZ, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*61b0*/                   LOP3.LUT P2, RZ, R64, 0x1, RZ, 0xc0, !PT ;
        /*61c0*/                   LDS.U8 R107, [UR43+0x11018] ;
        /*61d0*/                   LDS.U8 R166, [UR43+0x11019] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*61e0*/                   HMMA.16816.F32.BF16 R152, R28, R154, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*61f0*/                   SEL R28, RZ, 0x10, !P2 ;
        /*6200*/                   LDS.U8 R114, [UR43+0x1101c] ;
        /*6210*/                   SEL R28, R28, RZ, !P1 ;
        /*6220*/                   LDS.U8 R164, [UR43+0x1101d] ;
        /*6230*/                   LDS.U8 R90, [UR43+0x11020] ;
        /*6240*/                   LDS.U8 R91, [UR43+0x11021] ;
        /*6250*/                   LDS.U8 R115, [UR43+0x11024] ;
        /*6260*/                   LOP3.LUT P3, RZ, R88, 0x1, RZ, 0xc0, !PT ;
        /*6270*/                   LDS.U8 R163, [UR43+0x11025] ;
        /*6280*/                   SEL R64, RZ, 0x10, !P3 ;
        /*6290*/                   LOP3.LUT P3, RZ, R89, 0x1, RZ, 0xc0, !PT ;
        /*62a0*/                   LDS.U8 R180, [UR43+0x11028] ;
        /*62b0*/                   SEL R104, R64, RZ, !P1 ;
        /*62c0*/                   LDS.U8 R162, [UR43+0x11029] ;
        /*62d0*/                   LDS.U8 R179, [UR43+0x1102c] ;
        /*62e0*/                   LDS.U8 R161, [UR43+0x1102d] ;
        /*62f0*/                   LDS.U8 R96, [UR43+0x11030] ;
        /*6300*/                   LDS.U8 R97, [UR43+0x11031] ;
        /*6310*/                   LDS.U8 R178, [UR43+0x11034] ;
        /*6320*/                   LOP3.LUT P4, RZ, R90, 0x1, RZ, 0xc0, !PT ;
        /*6330*/                   LDS.U8 R160, [UR43+0x11035] ;
        /*6340*/                   SEL R65, RZ, 0x10, !P4 ;
        /*6350*/                   LOP3.LUT P4, RZ, R91, 0x1, RZ, 0xc0, !PT ;
        /*6360*/                   LDS.U8 R167, [UR43+0x11038] ;
        /*6370*/                   SEL R112, R65, RZ, !P1 ;
        /*6380*/                   SEL R73, RZ, 0x10, !P4 ;
        /*6390*/                   LDS.U8 R159, [UR43+0x11039] ;
        /*63a0*/                   SEL R113, R73, RZ, !P1 ;
        /*63b0*/                   LDS.U8 R165, [UR43+0x1103c] ;
        /*63c0*/                   ISETP.NE.U32.AND P5, PT, R113, RZ, PT ;
        /*63d0*/                   LDS.U8 R158, [UR43+0x1103d] ;
        /*63e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*63f0*/                   LOP3.LUT P2, RZ, R96, 0x1, RZ, 0xc0, !PT ;
        /*6400*/                   SEL R72, RZ, 0x10, !P2 ;
        /*6410*/                   SEL R116, R72, RZ, !P1 ;
        /*6420*/                   STS.64 [R2+0x11000], R80 ;
        /*6430*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*6440*/                   SEL R80, RZ, 0x10, !P0 ;
        /*6450*/                   SEL R80, R80, RZ, !P1 ;
        /*6460*/                   ISETP.NE.U32.AND P0, PT, R80, RZ, PT ;
        /*6470*/                   LDS.128 R48, [R144+UR12+0x11000] ;
        /*6480*/                   LDS.128 R24, [R144+UR12+0x11020] ;
        /*6490*/               @P0 LOP3.LUT R173, R173, 0x1, RZ, 0xfc, !PT ;
        /*64a0*/                   LOP3.LUT P0, RZ, R66, 0x1, RZ, 0xc0, !PT ;
        /*64b0*/                   LDS.128 R100, [R144+UR12+0x11100] ;
        /*64c0*/                   SEL R66, RZ, 0x10, !P3 ;
        /*64d0*/                   SEL R29, RZ, 0x10, !P0 ;
        /*64e0*/                   LDS.128 R120, [R144+UR12+0x11180] ;
        /*64f0*/                   ISETP.NE.U32.AND P0, PT, R28, RZ, PT ;
        /*6500*/                   SEL R75, R29, RZ, !P1 ;
        /*6510*/                   LDS.128 R132, [R144+UR12+0x111a0] ;
        /*6520*/                   P2R R177, PR, RZ, 0x1 ;
        /*6530*/                   LOP3.LUT P0, RZ, R67, 0x1, RZ, 0xc0, !PT ;
        /*6540*/                   LDS.128 R28, [R144+UR12+0x11080] ;
        /*6550*/                   ISETP.NE.U32.AND P2, PT, R75, RZ, PT ;
        /*6560*/                   LOP3.LUT P3, RZ, R97, 0x1, RZ, 0xc0, !PT ;
        /*6570*/                   LDS.128 R88, [R144+UR12+0x11090] ;
        /*6580*/                   P2R R182, PR, RZ, 0x4 ;
        /*6590*/                   LOP3.LUT P2, RZ, R83, 0x1, RZ, 0xc0, !PT ;
        /*65a0*/                   LDS.128 R96, [R144+UR12+0x110b0] ;
        /*65b0*/                   LOP3.LUT R173, R173, 0xfffffff7, RZ, 0xc0, !PT ;
        /*65c0*/                   SEL R74, RZ, 0x10, !P3 ;
        /*65d0*/                   LDS.128 R80, [R144+UR12+0x11030] ;
        /*65e0*/               @P0 LOP3.LUT R173, R173, 0x8, RZ, 0xfc, !PT ;
        /*65f0*/                   SEL R105, R66, RZ, !P1 ;
        /*6600*/                   LDS.128 R128, [R144+UR12+0x11190] ;
        /*6610*/                   SEL R117, R74, RZ, !P1 ;
        /*6620*/                   LOP3.LUT P0, RZ, R173, 0x1, RZ, 0xc0, !PT ;
        /*6630*/                   LDS.128 R64, [R144+UR12+0x110a0] ;
        /*6640*/                   LOP3.LUT P1, RZ, R106, 0x1, RZ, 0xc0, !PT ;
        /*6650*/                   LOP3.LUT R173, R173, 0xffffffef, RZ, 0xc0, !PT ;
        /*6660*/                   LDS.128 R72, [R144+UR12+0x11010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6670*/                   IADD3 R48, P4, PT, R48, R13, RZ ;
        /*6680*/               @P2 LOP3.LUT R173, R173, 0x10, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6690*/                   LDS.128 R136, [R144+UR12+0x111b0] ;
        /*66a0*/                   LOP3.LUT P2, RZ, R107, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*66b0*/                   IMAD.X R49, RZ, RZ, R49, P4 ;
        /*66c0*/                   LOP3.LUT R173, R173, 0xffffffdf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*66d0*/                   ISETP.NE.U32.AND P4, PT, R105, RZ, PT ;
        /*66e0*/               @P1 LOP3.LUT R173, R173, 0x20, RZ, 0xfc, !PT ;
        /*66f0*/                   LOP3.LUT P1, RZ, R114, 0x1, RZ, 0xc0, !PT ;
        /*6700*/                   LOP3.LUT R173, R173, 0xffffffbf, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6710*/                   IADD3 R24, P3, PT, R24, R13, RZ ;
        /*6720*/               @P2 LOP3.LUT R173, R173, 0x40, RZ, 0xfc, !PT ;
        /*6730*/                   P2R R181, PR, RZ, 0x10 ;
        /*6740*/                   IMAD.X R25, RZ, RZ, R25, P3 ;
        /*6750*/                   LOP3.LUT R173, R173, 0xffffff7f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6760*/                   ISETP.NE.U32.AND P4, PT, R112, RZ, PT ;
        /*6770*/               @P1 LOP3.LUT R173, R173, 0x80, RZ, 0xfc, !PT ;
        /*6780*/                   LOP3.LUT P1, RZ, R115, 0x1, RZ, 0xc0, !PT ;
        /*6790*/                   LDS.128 R112, [R144+UR12+0x11120] ;
        /*67a0*/                   ISETP.NE.U32.AND P3, PT, R104, RZ, PT ;
        /*67b0*/                   ISETP.NE.U32.AND P2, PT, R116, RZ, PT ;
        /*67c0*/                   LDS.128 R104, [R144+UR12+0x11110] ;
        /*67d0*/                   ISETP.NE.U32.AND P6, PT, R117, RZ, PT ;
        /*67e0*/                   LDS.128 R116, [R144+UR12+0x11130] ;
        /*67f0*/              @!PT LDS RZ, [RZ] ;
        /*6800*/              @!PT LDS RZ, [RZ] ;
        /*6810*/              @!PT LDS RZ, [RZ] ;
        /*6820*/                   LDGSTS.E.BYPASS.128 [R170], desc[UR24][R48.64], P0 ;
        /*6830*/                   ISETP.NE.AND P0, PT, R177, RZ, PT ;
        /*6840*/                   LDGSTS.E.BYPASS.128 [R170+0x1000], desc[UR24][R24.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6850*/                   IADD3 R28, P3, PT, R28, R13, RZ ;
        /*6860*/                   IMAD.X R29, RZ, RZ, R29, P3 ;
        /*6870*/                   IADD3 R64, P3, PT, R64, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6880*/                   LDGSTS.E.BYPASS.128 [R170+0x2000], desc[UR24][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6890*/                   IMAD.X R65, RZ, RZ, R65, P3 ;
        /*68a0*/                   IADD3 R100, P3, PT, R100, R13, RZ ;
        /*68b0*/                   ISETP.NE.AND P4, PT, R181, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*68c0*/                   LDGSTS.E.BYPASS.128 [R170+0x3000], desc[UR24][R64.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*68d0*/                   IMAD.X R101, RZ, RZ, R101, P3 ;
        /*68e0*/                   ISETP.NE.AND P2, PT, R182, RZ, PT ;
        /*68f0*/                   LOP3.LUT P3, RZ, R173, 0x8, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6900*/                   LDGSTS.E.BYPASS.128 [R170+0x4000], desc[UR24][R100.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6910*/                   IADD3 R48, P0, PT, R112, R13, RZ ;
        /*6920*/                   IMAD.X R49, RZ, RZ, R113, P0 ;
        /*6930*/                   IADD3 R112, P0, PT, R120, R13.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6940*/                   IMAD.SHL.U32 R64, R176.reuse, 0x2, RZ ;
        /*6950*/                   IMAD.HI R176, R176, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6960*/                   LDGSTS.E.BYPASS.128 [R170+0x5000], desc[UR24][R48.64], P4 ;
        /*6970*/                   LOP3.LUT P4, RZ, R173, 0x10, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6980*/                   IMAD.X R113, RZ, RZ, R121, P0 ;
        /*6990*/                   IADD3 R28, P0, PT, R132, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*69a0*/                   SEL R132, RZ, 0x10, !P4 ;
        /*69b0*/                   LDGSTS.E.BYPASS.128 [R170+0x6000], desc[UR24][R112.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*69c0*/                   IMAD.X R29, RZ, RZ, R133, P0 ;
        /*69d0*/                   IADD3 R50, P0, PT, R50, R13.reuse, RZ ;
        /*69e0*/                   LOP3.LUT P5, RZ, R173.reuse, 0x40, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*69f0*/                   LDGSTS.E.BYPASS.128 [R170+0x7000], desc[UR24][R28.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a00*/                   IMAD.X R51, RZ, RZ, R51, P0 ;
        /*6a10*/                   IADD3 R24, P0, PT, R26, R13, RZ ;
        /*6a20*/                   LOP3.LUT P6, RZ, R173, 0x80, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a30*/                   LDGSTS.E.BYPASS.128 [R169], desc[UR24][R50.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a40*/                   IMAD.X R25, RZ, RZ, R27, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a50*/                   SEL R133, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*6a60*/                   IMAD.WIDE.U32 R26, R146, UR21, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a70*/                   LOP3.LUT P6, RZ, R162, 0x1, RZ, 0xc0, !PT ;
        /*6a80*/                   LOP3.LUT P4, RZ, R178, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*6a90*/                   IMAD R27, R146, UR52, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6aa0*/                   LEA R65, P0, R26, UR28, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ab0*/                   SEL R120, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6ac0*/                   LEA.HI.X R27, R26, UR29, R27, 0x1, P0 ;
        /*6ad0*/                   IADD3 R64, P0, P2, R64, UR53, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ae0*/                   SEL R51, RZ, 0x10, !P5 ;
        /*6af0*/                   LOP3.LUT P5, RZ, R166, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6b00*/                   IADD3.X R65, PT, PT, R176, UR16, R27, P0, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b10*/                   LOP3.LUT P2, RZ, R156, 0x1, RZ, 0xc0, !PT ;
        /*6b20*/                   SEL R113, RZ, 0x10, !P5 ;
        /*6b30*/                   LOP3.LUT P5, RZ, R165, 0x1, RZ, 0xc0, !PT ;
        /*6b40*/                   SEL R112, RZ, 0x10, !P2 ;
        /*6b50*/                   LOP3.LUT P2, RZ, R147, 0x1, RZ, 0xc0, !PT ;
        /*6b60*/                   LOP3.LUT P0, RZ, R157, 0x1, RZ, 0xc0, !PT ;
        /*6b70*/                   SEL R156, RZ, 0x10, !P2 ;
        /*6b80*/                   LOP3.LUT P2, RZ, R173.reuse, 0x20, RZ, 0xc0, !PT ;
        /*6b90*/                   LOP3.LUT R173, R173, 0xfffffffe, RZ, 0xc0, !PT ;
        /*6ba0*/                   SEL R50, RZ, 0x10, !P3 ;
        /*6bb0*/               @P5 LOP3.LUT R173, R173, 0x1, RZ, 0xfc, !PT ;
        /*6bc0*/                   LOP3.LUT P5, RZ, R164, 0x1, RZ, 0xc0, !PT ;
        /*6bd0*/                   LOP3.LUT P3, RZ, R179, 0x1, RZ, 0xc0, !PT ;
        /*6be0*/                   SEL R157, RZ, 0x10, !P5 ;
        /*6bf0*/                   LOP3.LUT P5, RZ, R163, 0x1, RZ, 0xc0, !PT ;
        /*6c00*/                   SEL R27, RZ, 0x10, !P1 ;
        /*6c10*/                   SEL R26, RZ, 0x10, !P2 ;
        /*6c20*/                   ISETP.NE.AND P1, PT, R183, RZ, PT ;
        /*6c30*/                   SEL R48, RZ, 0x10, !P5 ;
        /*6c40*/                   SEL R146, RZ, 0x10, !P3 ;
        /*6c50*/                   LOP3.LUT P5, RZ, R161, 0x1, RZ, 0xc0, !PT ;
        /*6c60*/                   LOP3.LUT P3, RZ, R158, 0x1, RZ, 0xc0, !PT ;
        /*6c70*/                   SEL R26, R26, RZ, !P1 ;
        /*6c80*/                   SEL R28, RZ, 0x10, !P0 ;
        /*6c90*/                   LOP3.LUT P6, RZ, R159, 0x1, RZ, 0xc0, !PT ;
        /*6ca0*/                   LOP3.LUT P0, RZ, R180, 0x1, RZ, 0xc0, !PT ;
        /*6cb0*/                   P2R R159, PR, RZ, 0x8 ;
        /*6cc0*/                   SEL R158, RZ, 0x10, !P5 ;
        /*6cd0*/                   LOP3.LUT P3, RZ, R173, 0x1, RZ, 0xc0, !PT ;
        /*6ce0*/                   ISETP.NE.U32.AND P5, PT, R26, RZ, PT ;
        /*6cf0*/                   SEL R26, RZ, 0x10, !P4 ;
        /*6d00*/                   SEL R100, RZ, 0x10, !P0 ;
        /*6d10*/                   SEL R27, R27, RZ, !P1 ;
        /*6d20*/                   LOP3.LUT P0, RZ, R160, 0x1, RZ, 0xc0, !PT ;
        /*6d30*/                   SEL R147, RZ, 0x10, !P3 ;
        /*6d40*/                   SEL R26, R26, RZ, !P1 ;
        /*6d50*/                   LDGSTS.E.BYPASS.128 [R169+0x1000], desc[UR24][R24.64], P5 ;
        /*6d60*/                   ISETP.NE.AND P3, PT, R159, RZ, PT ;
        /*6d70*/                   ISETP.NE.U32.AND P4, PT, R27, RZ, PT ;
        /*6d80*/                   SEL R49, RZ, 0x10, !P0 ;
        /*6d90*/                   ISETP.NE.U32.AND P0, PT, R26, RZ, PT ;
        /*6da0*/                   SEL R159, RZ, 0x10, !P3 ;
        /*6db0*/                   LOP3.LUT P2, RZ, R174, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6dc0*/                   IADD3 R26, P3, PT, R30, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6dd0*/                   SEL R29, RZ, 0x10, !P2 ;
        /*6de0*/                   LOP3.LUT P2, RZ, R167, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6df0*/                   IMAD.X R27, RZ, RZ, R31, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e00*/                   SEL R28, R28, RZ, !P1 ;
        /*6e10*/                   SEL R101, RZ, 0x10, !P2 ;
        /*6e20*/                   ISETP.NE.U32.AND P2, PT, R28, RZ, PT ;
        /*6e30*/                   LDGSTS.E.BYPASS.128 [R169+0x2000], desc[UR24][R26.64], P4 ;
        /*6e40*/                   SEL R29, R29, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6e50*/                   IADD3 R28, P4, PT, R66, R13.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e60*/                   SEL R121, RZ, 0x10, !P6 ;
        /*6e70*/                   ISETP.NE.U32.AND P6, PT, R29, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6e80*/                   IMAD.X R29, RZ, RZ, R67, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e90*/                   SEL R48, R48, RZ, !P1 ;
        /*6ea0*/                   SEL R49, R49, RZ, !P1 ;
        /*6eb0*/                   LDGSTS.E.BYPASS.128 [R169+0x3000], desc[UR24][R28.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ec0*/                   IADD3 R24, P0, PT, R102, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ed0*/                   ISETP.NE.U32.AND P3, PT, R48, RZ, PT ;
        /*6ee0*/                   ISETP.NE.U32.AND P4, PT, R49, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ef0*/                   IMAD.X R25, RZ, RZ, R103, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6f00*/                   SEL R50, R50, RZ, !P1 ;
        /*6f10*/                   SEL R51, R51, RZ, !P1 ;
        /*6f20*/                   LDGSTS.E.BYPASS.128 [R169+0x4000], desc[UR24][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6f30*/                   IADD3 R26, P2, PT, R114, R13.reuse, RZ ;
        /*6f40*/                   IADD3 R28, P5, PT, R122, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6f50*/                   ISETP.NE.U32.AND P0, PT, R50, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6f60*/                   IMAD.X R27, RZ, RZ, R115, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6f70*/                   ISETP.NE.U32.AND P2, PT, R51, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6f80*/                   IMAD.X R29, RZ, RZ, R123, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6f90*/                   SEL R100, R100, RZ, !P1 ;
        /*6fa0*/                   LDGSTS.E.BYPASS.128 [R169+0x5000], desc[UR24][R26.64], P6 ;
        /*6fb0*/                   SEL R101, R101, RZ, !P1 ;
        /*6fc0*/                   ISETP.NE.U32.AND P5, PT, R100, RZ, PT ;
        /*6fd0*/                   LDGSTS.E.BYPASS.128 [R169+0x6000], desc[UR24][R28.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6fe0*/                   IADD3 R24, P3, PT, R134, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ff0*/                   SEL R112, R112, RZ, !P1 ;
        /*7000*/                   SEL R113, R113, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7010*/                   IMAD.X R25, RZ, RZ, R135, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7020*/                   ISETP.NE.U32.AND P3, PT, R101, RZ, PT ;
        /*7030*/                   SEL R120, R120, RZ, !P1 ;
        /*7040*/                   LDGSTS.E.BYPASS.128 [R169+0x7000], desc[UR24][R24.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7050*/                   IADD3 R26, P4, PT, R72, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7060*/                   SEL R121, R121, RZ, !P1 ;
        /*7070*/                   SEL R132, R132, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7080*/                   IMAD.X R27, RZ, RZ, R73, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7090*/                   ISETP.NE.U32.AND P4, PT, R112, RZ, PT ;
        /*70a0*/                   SEL R133, R133, RZ, !P1 ;
        /*70b0*/                   LDGSTS.E.BYPASS.128 [R168], desc[UR24][R26.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*70c0*/                   IADD3 R28, P0, PT, R80, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*70d0*/                   SEL R146, R146, RZ, !P1 ;
        /*70e0*/                   SEL R147, R147, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*70f0*/                   IMAD.X R29, RZ, RZ, R81, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7100*/                   ISETP.NE.U32.AND P0, PT, R113, RZ, PT ;
        /*7110*/                   SEL R156, R156, RZ, !P1 ;
        /*7120*/                   LDGSTS.E.BYPASS.128 [R168+0x1000], desc[UR24][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7130*/                   IADD3 R24, P2, PT, R88, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7140*/                   SEL R157, R157, RZ, !P1 ;
        /*7150*/                   SEL R158, R158, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7160*/                   IMAD.X R25, RZ, RZ, R89, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7170*/                   ISETP.NE.U32.AND P2, PT, R120, RZ, PT ;
        /*7180*/                   SEL R159, R159, RZ, !P1 ;
        /*7190*/                   LDGSTS.E.BYPASS.128 [R168+0x2000], desc[UR24][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*71a0*/                   IADD3 R26, P5, PT, R96, R13, RZ ;
        /*71b0*/                   LOP3.LUT R173, R173, 0xfffffffd, RZ, 0xc0, !PT ;
        /*71c0*/                   P2R R165, PR, RZ, 0x2 ;
        /*71d0*/                   IMAD.X R27, RZ, RZ, R97, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*71e0*/                   ISETP.NE.U32.AND P5, PT, R121, RZ, PT ;
        /*71f0*/                   LDGSTS.E.BYPASS.128 [R168+0x3000], desc[UR24][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7200*/                   IADD3 R28, P3, PT, R104, R13, RZ ;
        /*7210*/                   IMAD.X R29, RZ, RZ, R105, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7220*/                   ISETP.NE.U32.AND P3, PT, R132, RZ, PT ;
        /*7230*/                   LDGSTS.E.BYPASS.128 [R168+0x4000], desc[UR24][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7240*/                   IADD3 R24, P4, PT, R116, R13, RZ ;
        /*7250*/                   IMAD.X R25, RZ, RZ, R117, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7260*/                   ISETP.NE.U32.AND P4, PT, R133, RZ, PT ;
        /*7270*/                   LDGSTS.E.BYPASS.128 [R168+0x5000], desc[UR24][R24.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7280*/                   IADD3 R26, P0, PT, R128, R13, RZ ;
        /*7290*/                   IMAD.X R27, RZ, RZ, R129, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*72a0*/                   ISETP.NE.U32.AND P0, PT, R146, RZ, PT ;
        /*72b0*/                   LDGSTS.E.BYPASS.128 [R168+0x6000], desc[UR24][R26.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*72c0*/                   IADD3 R28, P2, PT, R136, R13, RZ ;
        /*72d0*/                   IMAD.X R29, RZ, RZ, R137, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*72e0*/                   ISETP.NE.U32.AND P2, PT, R147, RZ, PT ;
        /*72f0*/                   LDGSTS.E.BYPASS.128 [R168+0x7000], desc[UR24][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7300*/                   IADD3 R24, P5, PT, R74, R13, RZ ;
        /*7310*/                   IMAD.X R25, RZ, RZ, R75, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7320*/                   ISETP.NE.U32.AND P5, PT, R156, RZ, PT ;
        /*7330*/                   LDGSTS.E.BYPASS.128 [R23], desc[UR24][R24.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7340*/                   IADD3 R26, P3, PT, R82, R13, RZ ;
        /*7350*/                   IMAD.X R27, RZ, RZ, R83, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7360*/                   ISETP.NE.U32.AND P3, PT, R157, RZ, PT ;
        /*7370*/                   LDGSTS.E.BYPASS.128 [R23+0x1000], desc[UR24][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7380*/                   IADD3 R28, P4, PT, R90, R13, RZ ;
        /*7390*/                   IMAD.X R29, RZ, RZ, R91, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*73a0*/                   ISETP.NE.U32.AND P4, PT, R158, RZ, PT ;
        /*73b0*/                   LDGSTS.E.BYPASS.128 [R23+0x2000], desc[UR24][R28.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*73c0*/                   IADD3 R24, P0, PT, R98, R13, RZ ;
        /*73d0*/                   IMAD.X R25, RZ, RZ, R99, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*73e0*/                   ISETP.NE.U32.AND P0, PT, R159, RZ, PT ;
        /*73f0*/                   LDGSTS.E.BYPASS.128 [R23+0x3000], desc[UR24][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7400*/                   IADD3 R26, P2, PT, R106, R13, RZ ;
        /*7410*/                   IMAD.X R27, RZ, RZ, R107, P2 ;
        /*7420*/                   IADD3 R30, P2, PT, R118, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7430*/                   LDGSTS.E.BYPASS.128 [R23+0x4000], desc[UR24][R26.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7440*/                   IMAD.X R31, RZ, RZ, R119, P2 ;
        /*7450*/                   IADD3 R48, P2, PT, R130, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7460*/                   LDGSTS.E.BYPASS.128 [R23+0x5000], desc[UR24][R30.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*7470*/                   IMAD.X R49, RZ, RZ, R131, P2 ;
        /*7480*/                   IADD3 R28, P2, PT, R138, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*7490*/                   LDGSTS.E.BYPASS.128 [R23+0x6000], desc[UR24][R48.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*74a0*/                   IMAD.X R29, RZ, RZ, R139, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*74b0*/                   LDGSTS.E.BYPASS.128 [R23+0x7000], desc[UR24][R28.64], P0 ;
        /*74c0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*74d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*74e0*/                   STS.U8 [R22+0x11000], R145 ;
        /*74f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*7500*/                   LDS.U8 R50, [UR43+0x11000] ;
        /*7510*/                   LDS.U8 R51, [UR43+0x11001] ;
        /*7520*/                   LDS.U8 R66, [UR43+0x11004] ;
        /*7530*/                   LDS.U8 R67, [UR43+0x11005] ;
        /*7540*/                   LDS.U8 R72, [UR43+0x11008] ;
        /*7550*/                   LDS.U8 R73, [UR43+0x11009] ;
        /*7560*/                   LDS.U8 R74, [UR43+0x1100c] ;
        /*7570*/                   LDS.U8 R146, [UR43+0x1100d] ;
        /*7580*/                   LDS.U8 R75, [UR43+0x11010] ;
        /*7590*/                   LDS.U8 R82, [UR43+0x11011] ;
        /*75a0*/                   LDS.U8 R176, [UR43+0x11014] ;
        /*75b0*/                   LOP3.LUT P0, RZ, R50, 0x1, RZ, 0xc0, !PT ;
        /*75c0*/                   LDS.U8 R177, [UR43+0x11015] ;
        /*75d0*/                   SEL R80, RZ, 0x10, !P0 ;
        /*75e0*/                   LOP3.LUT P2, RZ, R51, 0x1, RZ, 0xc0, !PT ;
        /*75f0*/                   LDS.U8 R178, [UR43+0x11018] ;
        /*7600*/                   SEL R80, R80, RZ, !P1 ;
        /*7610*/                   SEL R81, RZ, 0x10, !P2 ;
        /*7620*/                   LDS.U8 R179, [UR43+0x11019] ;
        /*7630*/                   ISETP.NE.U32.AND P0, PT, R80, RZ, PT ;
        /*7640*/                   LOP3.LUT P3, RZ, R66, 0x1, RZ, 0xc0, !PT ;
        /*7650*/                   LDS.U8 R180, [UR43+0x1101c] ;
        /*7660*/                   SEL R81, R81, RZ, !P1 ;
        /*7670*/                   LOP3.LUT P2, RZ, R72, 0x1, RZ, 0xc0, !PT ;
        /*7680*/                   LDS.U8 R181, [UR43+0x1101d] ;
        /*7690*/                   ISETP.NE.U32.AND P4, PT, R81, RZ, PT ;
        /*76a0*/                   SEL R83, RZ, 0x10, !P2 ;
        /*76b0*/                   LDS.U8 R90, [UR43+0x11020] ;
        /*76c0*/               @P0 LOP3.LUT R173, R173, 0x2, RZ, 0xfc, !PT ;
        /*76d0*/                   LDS.U8 R91, [UR43+0x11021] ;
        /*76e0*/                   LOP3.LUT P0, RZ, R67, 0x1, RZ, 0xc0, !PT ;
        /*76f0*/                   LOP3.LUT R173, R173, 0xfffffff7, RZ, 0xc0, !PT ;
        /*7700*/                   LDS.U8 R182, [UR43+0x11024] ;
        /*7710*/                   LOP3.LUT P2, RZ, R75, 0x1, RZ, 0xc0, !PT ;
        /*7720*/               @P4 LOP3.LUT R173, R173, 0x8, RZ, 0xfc, !PT ;
        /*7730*/                   LDS.U8 R183, [UR43+0x11025] ;
        /*7740*/                   SEL R72, RZ, 0x10, !P2 ;
        /*7750*/                   SEL R83, R83, RZ, !P1 ;
        /*7760*/                   LDS.U8 R184, [UR43+0x11028] ;
        /*7770*/                   SEL R112, R72, RZ, !P1 ;
        /*7780*/                   LDS.U8 R164, [UR43+0x11029] ;
        /*7790*/                   LDS.U8 R163, [UR43+0x1102c] ;
        /*77a0*/                   LDS.U8 R96, [UR43+0x11030] ;
        /*77b0*/                   LDS.U8 R97, [UR43+0x11031] ;
        /*77c0*/                   LDS.U8 R162, [UR43+0x11034] ;
        /*77d0*/                   LDS.U8 R161, [UR43+0x11035] ;
        /*77e0*/                   LDS.U8 R160, [UR43+0x11038] ;
        /*77f0*/                   LOP3.LUT P2, RZ, R91, 0x1, RZ, 0xc0, !PT ;
        /*7800*/                   LDS.U8 R159, [UR43+0x11039] ;
        /*7810*/                   SEL R81, RZ, 0x10, !P2 ;
        /*7820*/                   LDS.U8 R158, [UR43+0x1103c] ;
        /*7830*/                   SEL R117, R81, RZ, !P1 ;
        /*7840*/                   LDS.U8 R147, [UR43+0x1102d] ;
        /*7850*/                   LDS.U8 R145, [UR43+0x1103d] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7860*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7870*/                   LOP3.LUT P2, RZ, R97, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7880*/                   STS.64 [R2+0x11000], R64 ;
        /*7890*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*78a0*/                   SEL R64, RZ, 0x10, !P3 ;
        /*78b0*/                   SEL R65, RZ, 0x10, !P0 ;
        /*78c0*/                   LOP3.LUT P3, RZ, R73, 0x1, RZ, 0xc0, !PT ;
        /*78d0*/                   LOP3.LUT P0, RZ, R74, 0x1, RZ, 0xc0, !PT ;
        /*78e0*/                   SEL R64, R64, RZ, !P1 ;
        /*78f0*/                   SEL R88, RZ, 0x10, !P3 ;
        /*7900*/                   SEL R89, RZ, 0x10, !P0 ;
        /*7910*/                   LOP3.LUT P3, RZ, R82, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7920*/                   LDS.128 R24, [R144+UR12+0x11000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7930*/                   LOP3.LUT P0, RZ, R90, 0x1, RZ, 0xc0, !PT ;
        /*7940*/                   ISETP.NE.U32.AND P5, PT, R64, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7950*/                   LDS.128 R48, [R144+UR12+0x11080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7960*/                   SEL R75, R65, RZ, !P1 ;
        /*7970*/                   SEL R74, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7980*/                   LDS.128 R28, [R144+UR12+0x11020] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7990*/                   SEL R73, RZ, 0x10, !P0 ;
        /*79a0*/                   ISETP.NE.U32.AND P4, PT, R75, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*79b0*/                   LDS.128 R64, [R144+UR12+0x110a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*79c0*/                   SEL R114, R74, RZ, !P1 ;
        /*79d0*/                   SEL R113, R73, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*79e0*/                   LDS.128 R120, [R144+UR12+0x11180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*79f0*/                   LOP3.LUT P3, RZ, R96, 0x1, RZ, 0xc0, !PT ;
        /*7a00*/                   SEL R115, R89, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7a10*/                   LDS.128 R72, [R144+UR12+0x11100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7a20*/                   SEL R104, R88, RZ, !P1 ;
        /*7a30*/                   SEL R80, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7a40*/                   LDS.128 R88, [R144+UR12+0x11030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7a50*/                   ISETP.NE.U32.AND P3, PT, R104, RZ, PT ;
        /*7a60*/                   SEL R82, RZ, 0x10, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7a70*/                   LDS.128 R104, [R144+UR12+0x11120] ;
        /*7a80*/                   P2R R157, PR, RZ, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7a90*/                   ISETP.NE.U32.AND P3, PT, R112, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7aa0*/                   LDS.128 R96, [R144+UR12+0x11090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ab0*/                   ISETP.NE.U32.AND P6, PT, R113, RZ, PT ;
        /*7ac0*/                   SEL R116, R80, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7ad0*/                   LDS.128 R100, [R144+UR12+0x110b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ae0*/                   SEL R118, R82, RZ, !P1 ;
        /*7af0*/                   P2R R174, PR, RZ, 0x20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7b00*/                   LDS.128 R128, [R144+UR12+0x11190] ;
        /*7b10*/                   IADD3 R24, P0, PT, R24, R13, RZ ;
        /*7b20*/                   P2R R167, PR, RZ, 0x10 ;
        /*7b30*/                   LDS.128 R132, [R144+UR12+0x111a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7b40*/                   ISETP.NE.U32.AND P4, PT, R117, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7b50*/                   IMAD.X R25, RZ, RZ, R25, P0 ;
        /*7b60*/                   IADD3 R48, P0, PT, R48, R13.reuse, RZ ;
        /*7b70*/                   LDS.128 R136, [R144+UR12+0x111b0] ;
        /*7b80*/                   IADD3 R28, P2, PT, R28, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7b90*/                   ISETP.NE.U32.AND P1, PT, R116, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7ba0*/                   IMAD.X R49, RZ, RZ, R49, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7bb0*/                   ISETP.NE.U32.AND P0, PT, R115, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7bc0*/                   IMAD.X R29, RZ, RZ, R29, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7bd0*/                   ISETP.NE.U32.AND P2, PT, R83, RZ, PT ;
        /*7be0*/                   P2R R156, PR, RZ, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7bf0*/                   LDS.128 R80, [R144+UR12+0x11010] ;
        /*7c00*/                   LOP3.LUT P0, RZ, R173, 0x2, RZ, 0xc0, !PT ;
        /*7c10*/                   P2R R166, PR, RZ, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c20*/                   ISETP.NE.U32.AND P2, PT, R114, RZ, PT ;
        /*7c30*/                   ISETP.NE.U32.AND P5, PT, R118, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7c40*/                   LDS.128 R112, [R144+UR12+0x11110] ;
        /*7c50*/                   LDS.128 R116, [R144+UR12+0x11130] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c60*/              @!PT LDS RZ, [RZ] ;
        /*7c70*/              @!PT LDS RZ, [RZ] ;
        /*7c80*/              @!PT LDS RZ, [RZ] ;
        /*7c90*/                   LDGSTS.E.BYPASS.128 [R170+0x8000], desc[UR24][R24.64], P0 ;
        /*7ca0*/                   ISETP.NE.AND P0, PT, R156, RZ, PT ;
        /*7cb0*/                   LDGSTS.E.BYPASS.128 [R170+0x9000], desc[UR24][R28.64], P3 ;
        /*7cc0*/                   ISETP.NE.AND P3, PT, R157, RZ, PT ;
        /*7cd0*/                   LDGSTS.E.BYPASS.128 [R170+0xa000], desc[UR24][R48.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7ce0*/                   IADD3 R64, P6, PT, R64, R13, RZ ;
        /*7cf0*/                   IMAD.X R65, RZ, RZ, R65, P6 ;
        /*7d00*/                   IADD3 R72, P6, PT, R72, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7d10*/                   LDGSTS.E.BYPASS.128 [R170+0xb000], desc[UR24][R64.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7d20*/                   IMAD.X R73, RZ, RZ, R73, P6 ;
        /*7d30*/                   LOP3.LUT P6, RZ, R173, 0x8, RZ, 0xc0, !PT ;
        /*7d40*/                   ISETP.NE.AND P1, PT, R165, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7d50*/                   LDGSTS.E.BYPASS.128 [R170+0xc000], desc[UR24][R72.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7d60*/                   IADD3 R104, P6, PT, R104, R13, RZ ;
        /*7d70*/                   IMAD.X R105, RZ, RZ, R105, P6 ;
        /*7d80*/                   IADD3 R24, P6, PT, R120, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7d90*/                   LDGSTS.E.BYPASS.128 [R170+0xd000], desc[UR24][R104.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7da0*/                   IMAD.X R25, RZ, RZ, R121, P6 ;
        /*7db0*/                   IADD3 R28, P6, PT, R132, R13.reuse, RZ ;
        /*7dc0*/                   ISETP.NE.AND P2, PT, R166, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7dd0*/                   LDGSTS.E.BYPASS.128 [R170+0xe000], desc[UR24][R24.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7de0*/                   IMAD.X R29, RZ, RZ, R133, P6 ;
        /*7df0*/                   IADD3 R26, P6, PT, R26, R13, RZ ;
        /*7e00*/                   ISETP.NE.AND P4, PT, R167, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e10*/                   LDGSTS.E.BYPASS.128 [R170+0xf000], desc[UR24][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7e20*/                   IMAD.X R27, RZ, RZ, R27, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e30*/                   LOP3.LUT P6, RZ, R146, 0x1, RZ, 0xc0, !PT ;
        /*7e40*/                   ISETP.NE.AND P5, PT, R174, RZ, PT ;
        /*7e50*/                   SEL R156, RZ, 0x10, !P6 ;
        /*7e60*/                   LOP3.LUT P6, RZ, R176, 0x1, RZ, 0xc0, !PT ;
        /*7e70*/                   SEL R156, R156, RZ, !P1 ;
        /*7e80*/                   SEL R48, RZ, 0x10, !P6 ;
        /*7e90*/                   LOP3.LUT P6, RZ, R177, 0x1, RZ, 0xc0, !PT ;
        /*7ea0*/                   SEL R48, R48, RZ, !P1 ;
        /*7eb0*/                   LDGSTS.E.BYPASS.128 [R169+0x8000], desc[UR24][R26.64], P5 ;
        /*7ec0*/                   SEL R64, RZ, 0x10, !P6 ;
        /*7ed0*/                   LOP3.LUT P6, RZ, R178, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7ee0*/                   IADD3 R24, P5, PT, R30, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ef0*/                   SEL R73, RZ, 0x10, !P6 ;
        /*7f00*/                   LOP3.LUT P6, RZ, R179, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7f10*/                   IMAD.X R25, RZ, RZ, R31, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7f20*/                   ISETP.NE.U32.AND P5, PT, R48, RZ, PT ;
        /*7f30*/                   SEL R120, RZ, 0x10, !P6 ;
        /*7f40*/                   LOP3.LUT P6, RZ, R180, 0x1, RZ, 0xc0, !PT ;
        /*7f50*/                   SEL R64, R64, RZ, !P1 ;
        /*7f60*/                   SEL R133, RZ, 0x10, !P6 ;
        /*7f70*/                   LOP3.LUT P6, RZ, R181, 0x1, RZ, 0xc0, !PT ;
        /*7f80*/                   SEL R73, R73, RZ, !P1 ;
        /*7f90*/                   LDGSTS.E.BYPASS.128 [R169+0x9000], desc[UR24][R24.64], P5 ;
        /*7fa0*/                   SEL R157, RZ, 0x10, !P6 ;
        /*7fb0*/                   LOP3.LUT P6, RZ, R182, 0x1, RZ, 0xc0, !PT ;
        /*7fc0*/                   SEL R120, R120, RZ, !P1 ;
        /*7fd0*/                   SEL R28, RZ, 0x10, !P6 ;
        /*7fe0*/                   LOP3.LUT P6, RZ, R183, 0x1, RZ, 0xc0, !PT ;
        /*7ff0*/                   SEL R30, R28, RZ, !P1 ;
        /*8000*/                   SEL R65, RZ, 0x10, !P6 ;
        /*8010*/                   LOP3.LUT P6, RZ, R184, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8020*/                   IADD3 R28, P5, PT, R50, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8030*/                   SEL R104, RZ, 0x10, !P6 ;
        /*8040*/                   LOP3.LUT P6, RZ, R164, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8050*/                   IMAD.X R29, RZ, RZ, R51, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8060*/                   ISETP.NE.U32.AND P5, PT, R30, RZ, PT ;
        /*8070*/                   SEL R121, RZ, 0x10, !P6 ;
        /*8080*/                   LOP3.LUT P6, RZ, R163, 0x1, RZ, 0xc0, !PT ;
        /*8090*/                   SEL R65, R65, RZ, !P1 ;
        /*80a0*/                   SEL R144, RZ, 0x10, !P6 ;
        /*80b0*/                   LOP3.LUT P6, RZ, R162, 0x1, RZ, 0xc0, !PT ;
        /*80c0*/                   SEL R104, R104, RZ, !P1 ;
        /*80d0*/                   LDGSTS.E.BYPASS.128 [R169+0xa000], desc[UR24][R28.64], P5 ;
        /*80e0*/                   SEL R49, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*80f0*/                   IADD3 R26, P5, PT, R66, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8100*/                   SEL R49, R49, RZ, !P1 ;
        /*8110*/                   LOP3.LUT P6, RZ, R161, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8120*/                   IMAD.X R27, RZ, RZ, R67, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8130*/                   ISETP.NE.U32.AND P5, PT, R49, RZ, PT ;
        /*8140*/                   SEL R72, RZ, 0x10, !P6 ;
        /*8150*/                   LOP3.LUT P6, RZ, R160, 0x1, RZ, 0xc0, !PT ;
        /*8160*/                   SEL R72, R72, RZ, !P1 ;
        /*8170*/                   SEL R105, RZ, 0x10, !P6 ;
        /*8180*/                   SEL R121, R121, RZ, !P1 ;
        /*8190*/                   SEL R105, R105, RZ, !P1 ;
        /*81a0*/                   LDGSTS.E.BYPASS.128 [R169+0xb000], desc[UR24][R26.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*81b0*/                   IADD3 R24, P5, PT, R74, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*81c0*/                   LOP3.LUT P6, RZ, R159, 0x1, RZ, 0xc0, !PT ;
        /*81d0*/                   SEL R133, R133, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*81e0*/                   IMAD.X R25, RZ, RZ, R75, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*81f0*/                   ISETP.NE.U32.AND P5, PT, R64, RZ, PT ;
        /*8200*/                   SEL R132, RZ, 0x10, !P6 ;
        /*8210*/                   LDGSTS.E.BYPASS.128 [R169+0xc000], desc[UR24][R24.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8220*/                   IADD3 R28, P4, PT, R106, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8230*/                   SEL R132, R132, RZ, !P1 ;
        /*8240*/                   LOP3.LUT P6, RZ, R158, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8250*/                   IMAD.X R29, RZ, RZ, R107, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8260*/                   ISETP.NE.U32.AND P4, PT, R73, RZ, PT ;
        /*8270*/                   SEL R144, R144, RZ, !P1 ;
        /*8280*/                   LDGSTS.E.BYPASS.128 [R169+0xd000], desc[UR24][R28.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8290*/                   IADD3 R26, P5, PT, R122, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*82a0*/                   SEL R146, RZ, 0x10, !P6 ;
        /*82b0*/                   SEL R157, R157, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*82c0*/                   IMAD.X R27, RZ, RZ, R123, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*82d0*/                   ISETP.NE.U32.AND P5, PT, R65, RZ, PT ;
        /*82e0*/                   SEL R146, R146, RZ, !P1 ;
        /*82f0*/                   LDGSTS.E.BYPASS.128 [R169+0xe000], desc[UR24][R26.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8300*/                   IADD3 R24, P5, PT, R134, R13, RZ ;
        /*8310*/                   IMAD.X R25, RZ, RZ, R135, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8320*/                   ISETP.NE.U32.AND P5, PT, R72, RZ, PT ;
        /*8330*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*8340*/                   LDGSTS.E.BYPASS.128 [R169+0xf000], desc[UR24][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8350*/                   IADD3 R28, P5, PT, R80, R13, RZ ;
        /*8360*/                   IMAD.X R29, RZ, RZ, R81, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8370*/                   ISETP.NE.U32.AND P5, PT, R120, RZ, PT ;
        /*8380*/                   LDGSTS.E.BYPASS.128 [R168+0x8000], desc[UR24][R28.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8390*/                   IADD3 R26, P2, PT, R88, R13, RZ ;
        /*83a0*/                   IMAD.X R27, RZ, RZ, R89, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*83b0*/                   ISETP.NE.U32.AND P2, PT, R133, RZ, PT ;
        /*83c0*/                   LDGSTS.E.BYPASS.128 [R168+0x9000], desc[UR24][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*83d0*/                   IADD3 R24, P4, PT, R96, R13, RZ ;
        /*83e0*/                   IMAD.X R25, RZ, RZ, R97, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*83f0*/                   ISETP.NE.U32.AND P4, PT, R104, RZ, PT ;
        /*8400*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*8410*/                   LDGSTS.E.BYPASS.128 [R168+0xa000], desc[UR24][R24.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8420*/                   IADD3 R28, P4, PT, R100, R13, RZ ;
        /*8430*/                   IMAD.X R29, RZ, RZ, R101, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8440*/                   ISETP.NE.U32.AND P4, PT, R105, RZ, PT ;
        /*8450*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*8460*/                   LDGSTS.E.BYPASS.128 [R168+0xb000], desc[UR24][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8470*/                   IADD3 R26, P4, PT, R112, R13, RZ ;
        /*8480*/                   IMAD.X R27, RZ, RZ, R113, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8490*/                   ISETP.NE.U32.AND P4, PT, R121, RZ, PT ;
        /*84a0*/                   LDGSTS.E.BYPASS.128 [R168+0xc000], desc[UR24][R26.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*84b0*/                   IADD3 R24, P3, PT, R116, R13, RZ ;
        /*84c0*/                   IMAD.X R25, RZ, RZ, R117, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*84d0*/                   ISETP.NE.U32.AND P3, PT, R144, RZ, PT ;
        /*84e0*/                   LDGSTS.E.BYPASS.128 [R168+0xd000], desc[UR24][R24.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*84f0*/                   IADD3 R28, P5, PT, R128, R13, RZ ;
        /*8500*/                   IMAD.X R29, RZ, RZ, R129, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8510*/                   ISETP.NE.U32.AND P5, PT, R132, RZ, PT ;
        /*8520*/                   LDGSTS.E.BYPASS.128 [R168+0xe000], desc[UR24][R28.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8530*/                   IADD3 R26, P4, PT, R136, R13, RZ ;
        /*8540*/                   IMAD.X R27, RZ, RZ, R137, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8550*/                   LOP3.LUT P4, RZ, R147, 0x1, RZ, 0xc0, !PT ;
        /*8560*/                   LDGSTS.E.BYPASS.128 [R168+0xf000], desc[UR24][R26.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8570*/                   IADD3 R30, P5, PT, R82, R13.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8580*/                   SEL R64, RZ, 0x10, !P4 ;
        /*8590*/                   ISETP.NE.U32.AND P4, PT, R156, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*85a0*/                   IMAD.X R31, RZ, RZ, R83, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*85b0*/                   LOP3.LUT P5, RZ, R145, 0x1, RZ, 0xc0, !PT ;
        /*85c0*/                   SEL R64, R64, RZ, !P1 ;
        /*85d0*/                   LDGSTS.E.BYPASS.128 [R23+0x8000], desc[UR24][R30.64], P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*85e0*/                   IADD3 R24, P0, PT, R90, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*85f0*/                   SEL R65, RZ, 0x10, !P5 ;
        /*8600*/                   ISETP.NE.U32.AND P5, PT, R157, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8610*/                   IMAD.X R25, RZ, RZ, R91, P0 ;
        /*8620*/                   IADD3 R28, P0, PT, R98, R13.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8630*/                   SEL R65, R65, RZ, !P1 ;
        /*8640*/                   LDGSTS.E.BYPASS.128 [R23+0x9000], desc[UR24][R24.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8650*/                   IMAD.X R29, RZ, RZ, R99, P0 ;
        /*8660*/                   IADD3 R48, P0, PT, R102, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8670*/                   ISETP.NE.U32.AND P2, PT, R64, RZ, PT ;
        /*8680*/                   ISETP.NE.U32.AND P1, PT, R65, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8690*/                   IMAD.X R49, RZ, RZ, R103, P0 ;
        /*86a0*/                   IADD3 R26, P0, PT, R114, R13.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*86b0*/                   LDGSTS.E.BYPASS.128 [R23+0xa000], desc[UR24][R28.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*86c0*/                   IADD3 R64, P3, PT, R138, R13, RZ ;
        /*86d0*/                   IMAD.X R27, RZ, RZ, R115, P0 ;
        /*86e0*/                   IADD3 R50, P0, PT, R118, R13, RZ ;
        /*86f0*/                   IMAD.X R65, RZ, RZ, R139, P3 ;
        /*8700*/                   IMAD.X R51, RZ, RZ, R119, P0 ;
        /*8710*/                   IADD3 R30, P0, PT, R130, R13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*8720*/                   IMAD.MOV.U32 R28, RZ, RZ, R175 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8730*/                   IMAD.X R31, RZ, RZ, R131, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8740*/                   ISETP.NE.U32.AND P0, PT, R146, RZ, PT ;
        /*8750*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*8760*/                   LDGSTS.E.BYPASS.128 [R23+0xb000], desc[UR24][R48.64], P0 ;
        /*8770*/                   LDGSTS.E.BYPASS.128 [R23+0xc000], desc[UR24][R26.64], P4 ;
        /*8780*/                   LDGSTS.E.BYPASS.128 [R23+0xd000], desc[UR24][R50.64], P5 ;
        /*8790*/                   LDGSTS.E.BYPASS.128 [R23+0xe000], desc[UR24][R30.64], P2 ;
        /*87a0*/                   LDGSTS.E.BYPASS.128 [R23+0xf000], desc[UR24][R64.64], P1 ;
        /*87b0*/                   LDGDEPBAR ;
        /*87c0*/                   BRA.U !UP1, `(.L_x_1) ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*87d0*/                   FMNMX R3, R4, 9.999999682655225389e-21, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*87e0*/                   IMAD.MOV.U32 R6, RZ, RZ, 0x3dc6b27f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*87f0*/                   LDC R10, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8800*/                   IMAD.SHL.U32 R7, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8810*/                   IADD3 R2, PT, PT, R3, -0x3f3504f3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8820*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8830*/                   LOP3.LUT R2, R2, 0xff800000, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 299
        /*8840*/                   LDCU UR6, c[0x0][0x418] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8850*/                   ISETP.GE.U32.AND P1, PT, R3.reuse, 0x7f800000, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*8860*/                   IMAD.SHL.U32 R30, R0, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8870*/                   FSETP.GT.AND P0, PT, |R3|.reuse, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8880*/                   IMAD.IADD R5, R3.reuse, 0x1, -R2 ;
        /*8890*/                   I2FP.F32.S32 R2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*88a0*/                   LDCU.64 UR14, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*88b0*/                   FSETP.GEU.AND P2, PT, |R3|, 1.175494350822287508e-38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*88c0*/                   FADD R5, R5, -1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*88d0*/                   SHF.R.S32.HI R8, RZ, 0x2, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*88e0*/                   FFMA.FTZ R2, R2, 1.1920928955078125e-07, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*88f0*/                   LOP3.LUT R11, R0, 0x30, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8900*/                   FFMA.FTZ R6, R5, R6, -0.16845393180847167969 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*8910*/                   LDCU.64 UR10, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*8920*/                   SHF.R.U32.HI R29, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8930*/                   FFMA.FTZ R6, R5.reuse, R6, 0.1716887056827545166 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8940*/               @P0 FMUL R10, R10, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 299
        /*8950*/                   UIMAD UR4, UR5, UR6, UR4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8960*/                   FFMA.FTZ R6, R5, R6, -0.17900948226451873779 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8970*/              @!P2 FMUL R10, R10, 16777216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8980*/                   FFMA.FTZ R6, R5, R6, 0.20512372255325317383 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*8990*/                   ULEA UR5, UP1, UR4, UR14, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*89a0*/                   FFMA.FTZ R6, R5, R6, -0.24046532809734344482 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*89b0*/                   ULEA.HI.X.SX32 UR6, UR4, UR15, 0x6, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*89c0*/                   FFMA.FTZ R6, R5, R6, 0.28857114911079406738 ;
        /*89d0*/                   FFMA.FTZ R6, R5, R6, -0.36067417263984680176 ;
        /*89e0*/                   FFMA.FTZ R6, R5, R6, 0.48089820146560668945 ;
        /*89f0*/                   FFMA.FTZ R6, R5, R6, -0.72134751081466674805 ;
        /*8a00*/                   FMUL R6, R5, R6 ;
        /*8a10*/                   FMUL R6, R5, R6 ;
        /*8a20*/                   FFMA.FTZ R5, R5, 1.4426950216293334961, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*8a30*/                   LOP3.LUT R6, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8a40*/                   FADD R5, R2, R5 ;
        /*8a50*/               @P1 IMAD.MOV.U32 R2, RZ, RZ, 0x7f800000 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8a60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8a70*/                   ISETP.NE.U32.AND P3, PT, R6, RZ, PT ;
        /*8a80*/               @P1 FFMA.FTZ R5, R3.reuse, R2, +INF  ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8a90*/               @P0 FMUL R3, R3, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8aa0*/                   IMAD.SHL.U32 R2, R0.reuse, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*8ab0*/                   LOP3.LUT R6, R0, 0x20, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*8ac0*/                   FADD R5, R5, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8ad0*/              @!P2 FMUL R3, R3, 16777216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 260
        /*8ae0*/                   FSETP.GT.AND P0, PT, R4, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8af0*/                   LOP3.LUT R2, R2, 0x80, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*8b00*/                   IMAD.SHL.U32 R9, R6, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8b10*/                   SGXT R6, R8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8b20*/                   MUFU.RCP R3, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8b30*/                   LOP3.LUT R7, R2, 0x20, R7, 0xf8, !PT ;
        /*8b40*/                   IMAD.SHL.U32 R8, R0.reuse, 0x20, RZ ;
        /*8b50*/                   SEL R2, RZ, 0x1010, !P3 ;
        /*8b60*/                   LOP3.LUT R6, R9, 0x440, R6, 0x78, !PT ;
        /*8b70*/                   IMAD.SHL.U32 R9, R0, 0x2, RZ ;
        /*8b80*/                   LOP3.LUT R7, R7, R2, RZ, 0xfc, !PT ;
        /*8b90*/                   SHF.R.S32.HI R2, RZ, 0x3, R0 ;
        /*8ba0*/                   LOP3.LUT R8, R8, 0x60, RZ, 0xc0, !PT ;
        /*8bb0*/                   SGXT R2, R2, 0x1 ;
        /*8bc0*/                   LOP3.LUT R9, R9, 0x18, RZ, 0xc0, !PT ;
        /*8bd0*/                   IMAD R8, R11, 0x10, R8 ;
        /*8be0*/                   LOP3.LUT R7, R7, 0x808, R2, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8bf0*/                   FMUL R3, R3, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8c00*/                   IMAD.IADD R8, R9, 0x1, R8 ;
        /*8c10*/                   LOP3.LUT R6, R7, R6, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8c20*/                   FMUL R125, R3.reuse, R125 ;
        /*8c30*/                   FMUL R124, R3.reuse, R124 ;
        /*8c40*/                   FMUL R77, R3.reuse, R77 ;
        /*8c50*/                   FMUL R76, R3.reuse, R76 ;
        /*8c60*/                   FMUL R45, R3.reuse, R45 ;
        /*8c70*/                   FMUL R44, R3.reuse, R44 ;
        /*8c80*/                   FMUL R57, R3.reuse, R57 ;
        /*8c90*/                   FMUL R56, R3.reuse, R56 ;
        /*8ca0*/                   FMUL R153, R3.reuse, R153 ;
        /*8cb0*/                   FMUL R152, R3.reuse, R152 ;
        /*8cc0*/                   FMUL R149, R3.reuse, R149 ;
        /*8cd0*/                   FMUL R148, R3.reuse, R148 ;
        /*8ce0*/                   FMUL R141, R3.reuse, R141 ;
        /*8cf0*/                   FMUL R140, R3.reuse, R140 ;
        /*8d00*/                   FMUL R109, R3.reuse, R109 ;
        /*8d10*/                   FMUL R108, R3.reuse, R108 ;
        /*8d20*/                   FMUL R93, R3.reuse, R93 ;
        /*8d30*/                   FMUL R92, R3.reuse, R92 ;
        /*8d40*/                   FMUL R85, R3.reuse, R85 ;
        /*8d50*/                   FMUL R84, R3.reuse, R84 ;
        /*8d60*/                   FMUL R69, R3.reuse, R69 ;
        /*8d70*/                   FMUL R68, R3.reuse, R68 ;
        /*8d80*/                   FMUL R61, R3.reuse, R61 ;
        /*8d90*/                   FMUL R60, R3.reuse, R60 ;
        /*8da0*/                   FMUL R53, R3.reuse, R53 ;
        /*8db0*/                   FMUL R52, R3.reuse, R52 ;
        /*8dc0*/                   FMUL R37, R3.reuse, R37 ;
        /*8dd0*/                   FMUL R36, R3.reuse, R36 ;
        /*8de0*/                   FMUL R33, R3.reuse, R33 ;
        /*8df0*/                   FMUL R32, R3.reuse, R32 ;
        /*8e00*/                   FMUL R41, R3.reuse, R41 ;
        /*8e10*/                   FMUL R3, R3, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e20*/                   SEL R56, R56, RZ, P0 ;
        /*8e30*/                   SEL R57, R57, RZ, P0 ;
        /*8e40*/                   SEL R44, R44, RZ, P0 ;
        /*8e50*/                   SEL R45, R45, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8e60*/                   STS.64 [R6+UR12], R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e70*/                   SEL R76, R76, RZ, P0 ;
        /*8e80*/                   SEL R77, R77, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8e90*/                   STS.64 [R6+UR12+0x100], R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8ea0*/                   SEL R124, R124, RZ, P0 ;
        /*8eb0*/                   SEL R125, R125, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8ec0*/                   STS.64 [R6+UR12+0x200], R76 ;
        /*8ed0*/                   LOP3.LUT R2, R6, 0x8, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8ee0*/                   SEL R40, R3, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8ef0*/                   STS.64 [R6+UR12+0x300], R124 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f00*/                   SEL R41, R41, RZ, P0 ;
        /*8f10*/                   SEL R52, R52, RZ, P0 ;
        /*8f20*/                   SEL R53, R53, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8f30*/                   STS.64 [R2+UR12], R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f40*/                   SEL R84, R84, RZ, P0 ;
        /*8f50*/                   SEL R85, R85, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8f60*/                   STS.64 [R2+UR12+0x100], R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f70*/                   SEL R140, R140, RZ, P0 ;
        /*8f80*/                   SEL R141, R141, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8f90*/                   STS.64 [R2+UR12+0x200], R84 ;
        /*8fa0*/                   LOP3.LUT R3, R6, 0x10, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8fb0*/                   SEL R32, R32, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*8fc0*/                   STS.64 [R2+UR12+0x300], R140 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8fd0*/                   SEL R33, R33, RZ, P0 ;
        /*8fe0*/                   SEL R60, R60, RZ, P0 ;
        /*8ff0*/                   SEL R61, R61, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9000*/                   STS.64 [R3+UR12], R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9010*/                   SEL R92, R92, RZ, P0 ;
        /*9020*/                   SEL R93, R93, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9030*/                   STS.64 [R3+UR12+0x100], R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9040*/                   SEL R148, R148, RZ, P0 ;
        /*9050*/                   SEL R149, R149, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9060*/                   STS.64 [R3+UR12+0x200], R92 ;
        /*9070*/                   LOP3.LUT R6, R6, 0x18, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9080*/                   SEL R36, R36, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9090*/                   STS.64 [R3+UR12+0x300], R148 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*90a0*/                   SEL R37, R37, RZ, P0 ;
        /*90b0*/                   SEL R68, R68, RZ, P0 ;
        /*90c0*/                   SEL R69, R69, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*90d0*/                   STS.64 [R6+UR12], R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*90e0*/                   SEL R108, R108, RZ, P0 ;
        /*90f0*/                   SEL R109, R109, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9100*/                   STS.64 [R6+UR12+0x100], R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9110*/                   SEL R152, R152, RZ, P0 ;
        /*9120*/                   SEL R153, R153, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9130*/                   STS.64 [R6+UR12+0x200], R108 ;
        /*9140*/                   LOP3.LUT R3, R8.reuse, 0x440, RZ, 0x3c, !PT ;
        /*9150*/                   LOP3.LUT R4, R8.reuse, 0x1450, RZ, 0x3c, !PT ;
        /*9160*/                   STS.64 [R6+UR12+0x300], R152 ;
        /*9170*/                   LOP3.LUT R7, R8.reuse, 0x808, RZ, 0x3c, !PT ;
        /*9180*/                   LOP3.LUT R9, R8.reuse, 0x1818, RZ, 0x3c, !PT ;
        /*9190*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*91a0*/                   LOP3.LUT R2, R8, 0x1010, RZ, 0x3c, !PT ;
        /*91b0*/                   LOP3.LUT R10, R8.reuse, 0xc48, RZ, 0x3c, !PT ;
        /*91c0*/                   LOP3.LUT R11, R8, 0x1c58, RZ, 0x3c, !PT ;
        /*91d0*/                   LDS.64 R20, [R3+UR12] ;
        /*91e0*/                   LDS.64 R24, [R3+UR12+0x80] ;
        /*91f0*/                   LDS.64 R22, [R4+UR12] ;
        /*9200*/                   LDS.64 R26, [R4+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9210*/                   SGXT.U32 R3, R29, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9220*/                   LDS.64 R32, [R7+UR12] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9230*/                   LOP3.LUT R6, R3, 0x1c, R30, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*9240*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9250*/                   LDS.64 R36, [R7+UR12+0x80] ;
        /*9260*/                   LDS.64 R34, [R9+UR12] ;
        /*9270*/                   LDS.64 R38, [R9+UR12+0x80] ;
	// Multi-split specializations store FP32 partial values plus log2 normalizers for a second launch. Empty splits emit neutral partials.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 294
        /*9280*/                   SEL R7, R5, 0xff800000, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*9290*/                   LOP3.LUT R5, R0.reuse, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*92a0*/                   LDS.64 R14, [R2+UR12] ;
        /*92b0*/                   LDS.64 R18, [R2+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*92c0*/                   IMAD.SHL.U32 R4, R5.reuse, 0x4, RZ ;
        /*92d0*/                   IMAD.HI.U32 R5, R5, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*92e0*/                   LDS.64 R12, [R8+UR12] ;
        /*92f0*/                   LDS.64 R16, [R8+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*9300*/                   LOP3.LUT R2, R0, 0x3f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9310*/                   LDS.64 R40, [R10+UR12] ;
        /*9320*/                   LDS.64 R44, [R10+UR12+0x80] ;
        /*9330*/                   LDS.64 R42, [R11+UR12] ;
        /*9340*/                   LDS.64 R46, [R11+UR12+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*9350*/                   USHF.L.U32 UR12, UR9, 0x3, URZ ;
        /*9360*/                   USHF.L.U32 UR9, UR9, 0x5, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9370*/                   SHFL.IDX PT, R7, R7, R6, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 302
        /*9380*/                   ULEA UR7, UP0, UR4, UR12, 0x4 ;
        /*9390*/                   ULEA.HI.X.SX32 UR8, UR4, URZ, 0x4, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*93a0*/                   IADD3 R4, P1, P2, R4, UR9, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*93b0*/                   ULEA UR5, UP0, UR7, UR10, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*93c0*/                   IMAD.SHL.U32 R3, R2.reuse, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*93d0*/                   IMAD.U32 R6, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*93e0*/                   ULEA.HI.X UR7, UR7, UR11, UR8, 0xa, UP0 ;
        /*93f0*/                   LEA R2, P0, R2, UR5, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*9400*/                   UIMAD.WIDE.U32 UR4, UR12, 0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*9410*/                   LEA.HI.X R3, R3, UR7, RZ, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*9420*/                   LOP3.LUT P0, RZ, R0, 0x38, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*9430*/                   IADD3.X R5, PT, PT, R5, UR5, R6, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*9440*/                   STG.E.128 desc[UR24][R2.64+0x400], R20 ;
        /*9450*/                   STG.E.128 desc[UR24][R2.64+0x1400], R24 ;
        /*9460*/                   STG.E.128 desc[UR24][R2.64+0x800], R32 ;
        /*9470*/                   STG.E.128 desc[UR24][R2.64+0x1800], R36 ;
        /*9480*/                   STG.E.128 desc[UR24][R2.64], R12 ;
        /*9490*/                   STG.E.128 desc[UR24][R2.64+0x1000], R16 ;
        /*94a0*/                   STG.E.128 desc[UR24][R2.64+0xc00], R40 ;
        /*94b0*/                   STG.E.128 desc[UR24][R2.64+0x1c00], R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*94c0*/              @!P0 STG.E desc[UR24][R4.64], R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 314
        /*94d0*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*94e0*/                   EXIT ;
.L_x_2:
        /*94f0*/                   BRA `(.L_x_2);
        /*9500*/                   NOP;
        /*9510*/                   NOP;
        /*9520*/                   NOP;
        /*9530*/                   NOP;
        /*9540*/                   NOP;
        /*9550*/                   NOP;
        /*9560*/                   NOP;
        /*9570*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
