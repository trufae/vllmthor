// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_sparse_paged_gqa_splitk_kernel/1b70009e.ptx
// PTX SHA-256 55dbdb3b078d3fab959077c66ee4ce2caeb107841b8e8928393283607e430938
// Resources are 255 registers/thread, 104 stack bytes/thread and 1024 static shared bytes/CTA.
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
        .size           _qsa_sparse_paged_gqa_splitk_kernel,(.L_x_4 - _qsa_sparse_paged_gqa_splitk_kernel)
        .other          _qsa_sparse_paged_gqa_splitk_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_qsa_sparse_paged_gqa_splitk_kernel:
.text._qsa_sparse_paged_gqa_splitk_kernel:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 136
        /*0010*/                   S2UR UR21, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0020*/                   LDCU.128 UR4, c[0x0][0x3a0] ;
        /*0030*/                   IADD3 R1, PT, PT, R1, -0x68, RZ ;
        /*0040*/                   LDCU.64 UR16, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0050*/                   S2R R0, SR_CTAID.Z ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0060*/                   LDC.64 R20, c[0x0][0x3e0] ;
	// Resolve request and live selected-token count. Physical-selection and logical-selection specializations have different addressing.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0070*/                   LDCU.64 UR12, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*0080*/                   S2R R88, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0090*/                   LDCU.64 UR14, c[0x0][0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*00a0*/                   LDC.64 R18, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*00b0*/                   LDCU UR18, c[0x0][0x420] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*00c0*/                   IMAD.MOV.U32 R58, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*00d0*/                   LDCU.64 UR24, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*00e0*/                   ULEA UR4, UP0, UR21, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*00f0*/                   LDCU.64 UR28, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0100*/                   ULEA.HI.X UR5, UR21, UR5, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*0110*/                   IMAD.U32 R2, RZ, RZ, UR4 ;
        /*0120*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        /*0130*/                   LDG.E R2, desc[UR16][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*0140*/                   S2UR UR5, SR_CTAID.Z ;
        /*0150*/                   STL [R1+0x54], R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0160*/                   IMAD.SHL.U32 R3, R0, 0x20, RZ ;
        /*0170*/                   LOP3.LUT R0, R3, 0x1f, R88, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*0180*/                   R2UR UR4, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0190*/                   UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ ;
        /*01a0*/                   UISETP.LT.AND UP0, UPT, URZ, UR4, UPT ;
        /*01b0*/                   USEL UR10, URZ, UR4, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*01c0*/                   ULEA UR9, UP0, UR21, UR12, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*01d0*/                   USHF.R.U32.HI UR4, URZ, 0x2, UR10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*01e0*/                   ULEA.HI.X UR11, UR21, UR13, URZ, 0x2, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*01f0*/                   UISETP.LT.U32.AND UP1, UPT, UR4, 0x200, UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0200*/                   SHF.R.U32.HI R2, RZ, 0x2, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0210*/                   LDCU.64 UR12, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0220*/                   IMAD.U32 R4, RZ, RZ, UR9 ;
        /*0230*/                   IMAD.U32 R5, RZ, RZ, UR11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0240*/                   USEL UR4, UR4, 0x200, UP1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0250*/                   USHF.L.U32 UR4, UR4, 0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0260*/                   IMNMX.U32 R2, R2, 0x1ff, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0270*/                   LDG.E R4, desc[UR16][R4.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0280*/                   ULOP3.LUT UR8, UR4, 0x3, UR10, 0xf8, !UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0290*/                   UIADD3 UR8, UPT, UPT, UR8, 0x1f, URZ ;
        /*02a0*/                   USHF.R.U32.HI UR11, URZ, 0x5, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*02b0*/                   UIMAD UR8, UR21, UR14, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*02c0*/                   IMAD.U32 R8, RZ, RZ, UR11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*02d0*/                   ULEA UR19, UP0, UR8, UR12, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*02e0*/                   ISETP.LE.U32.AND P2, PT, R8, UR5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*02f0*/                   ULEA.HI.X.SX32 UR20, UR8, UR13, 0x2, UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0300*/                   LEA R6, P1, R2, UR19, 0x2 ;
        /*0310*/                   ISETP.LT.U32.AND P0, PT, R0, UR4, !P2 ;
        /*0320*/                   LEA.HI.X R7, R2, UR20, RZ, 0x2, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0330*/                   IMAD.MOV.U32 R2, RZ, RZ, -0x1 ;
        /*0340*/               @P0 LDG.E R2, desc[UR16][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*0350*/                   S2UR UR13, SR_CTAID.Y ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*0360*/                   ISETP.GE.U32.AND P1, PT, R0, UR4, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0370*/                   LOP3.LUT R5, R88, 0x3, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 266
        /*0380*/                   ULOP3.LUT UR12, UR10, 0x7ffffffc, URZ, 0xc0, !UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*0390*/                   ULOP3.LUT UR10, UR10, 0x3, URZ, 0xc0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*03a0*/                   UIADD3 UR9, UPT, UPT, UR18, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*03b0*/                   USHF.L.U32 UR22, UR13, 0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*03c0*/                   R2UR UR14, R4 ;
        /*03d0*/                   UISETP.LT.AND UP0, UPT, URZ, UR14, UPT ;
        /*03e0*/                   USEL UR8, URZ, UR14, !UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 193
        /*03f0*/                   UISETP.GE.AND UP0, UPT, UR14, UR18, UPT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0400*/                   UISETP.LT.AND UP1, UPT, UR8, UR9, UPT ;
        /*0410*/                   UISETP.GT.AND UP0, UPT, UR14, -0x1, !UP0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0420*/                   IMAD R5, R2, 0x4, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*0430*/                   IADD3 R2, PT, PT, R0, -UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0440*/                   USEL UR8, UR8, UR9, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0450*/                   IMAD R0, R20, UR21, RZ ;
        /*0460*/                   PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0470*/                   LDCU UR9, c[0x0][0x3f0] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*0480*/               @P1 IADD3 R5, PT, PT, R2.reuse, UR12, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*0490*/                   ISETP.GE.AND P3, PT, R2, UR10, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*04a0*/                   LDCU UR14, c[0x0][0x3f8] ;
        /*04b0*/                   IMNMX R5, R5, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*04c0*/               @P1 SEL R5, R5, 0xffffffff, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*04d0*/                   LEA R18, P4, R0.reuse, R18, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*04e0*/                   IMNMX R56, RZ, R5, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*04f0*/                   LEA.HI.X.SX32 R24, R0, R19, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0500*/                   IMAD R0, R21, UR22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0510*/                   IMAD.HI.U32 R10, R56, -0xf0f0f0f, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0520*/                   UIMAD UR8, UR8, UR15, URZ ;
        /*0530*/                   ISETP.LT.U32.AND P0, PT, R5, 0x100100, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0540*/                   IMAD R9, R21.reuse, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0550*/                   LEA R4, P3, R0, R18, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0560*/                   SHF.R.U32.HI R57, RZ, 0xa, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0570*/                   ULEA UR15, UP1, UR8, UR6, 0x2 ;
        /*0580*/                   ISETP.GT.U32.AND P1, PT, R8, UR5, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0590*/                   IMAD R7, R21.reuse, 0x2, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*05a0*/                   LEA.HI.X.SX32 R5, R0, R24, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*05b0*/                   IMAD R11, R21, 0x4, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*05c0*/                   LEA R8, P6, R9, R18, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*05d0*/                   IMAD R13, R21.reuse, 0x5, R0.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*05e0*/                   LOP3.LUT R2, R88, 0x1f, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*05f0*/                   IMAD R15, R21, 0x6, R0 ;
        /*0600*/                   IMAD R16, R21, 0x7, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*0610*/                   IMNMX.U32 R0, R57, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0620*/                   ULEA.HI.X.SX32 UR18, UR8, UR7, 0x2, UP1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0630*/                   LEA.HI.X.SX32 R9, R9, R24, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*0640*/                   IMAD.SHL.U32 R17, R2, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0650*/                   LEA R22, P6, R0.reuse, UR15, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0660*/                   LEA R6, P5, R7, R18.reuse, 0x1 ;
        /*0670*/                   IMAD.WIDE.U32 R4, R17, 0x2, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0680*/                   LEA.HI.X R23, R0, UR18, RZ, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0690*/                   LEA R12, P4, R13, R18, 0x1 ;
        /*06a0*/                   LEA R10, P3, R11, R18, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*06b0*/               @P1 LDG.E R58, desc[UR16][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*06c0*/                   LEA.HI.X.SX32 R7, R7, R24.reuse, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*06d0*/                   S2UR UR8, SR_CgaCtaId ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*06e0*/                   LEA.HI.X.SX32 R13, R13, R24, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*06f0*/                   LDCU UR7, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0700*/                   LEA R14, P5, R15, R18, 0x1 ;
        /*0710*/                   LEA.HI.X.SX32 R11, R11, R24, 0x1, P3 ;
        /*0720*/                   LEA R20, P4, R21, R4, 0x1 ;
        /*0730*/                   LEA R18, P3, R16.reuse, R18, 0x1 ;
        /*0740*/                   IMAD.WIDE.U32 R6, R17, 0x2, R6 ;
        /*0750*/                   LEA.HI.X.SX32 R15, R15, R24.reuse, 0x1, P5 ;
        /*0760*/                   LEA.HI.X.SX32 R21, R21, R5, 0x1, P4 ;
        /*0770*/                   IMAD.WIDE.U32 R8, R17.reuse, 0x2, R8 ;
        /*0780*/                   LEA.HI.X.SX32 R19, R16, R24, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0790*/                   LDG.E.128 R32, desc[UR16][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*07a0*/                   IMAD.WIDE.U32 R18, R17.reuse, 0x2, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07b0*/                   LDG.E.128 R24, desc[UR16][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*07c0*/                   IMAD.WIDE.U32 R10, R17, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07d0*/                   LDG.E.128 R28, desc[UR16][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*07e0*/                   IMAD.WIDE.U32 R12, R17.reuse, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*07f0*/                   LDG.E.128 R36, desc[UR16][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0800*/                   IMAD.WIDE.U32 R14, R17, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0810*/                   LDG.E.128 R40, desc[UR16][R10.64] ;
        /*0820*/                   LDG.E.128 R44, desc[UR16][R12.64] ;
        /*0830*/                   LDG.E.128 R48, desc[UR16][R14.64] ;
        /*0840*/                   LDG.E.128 R52, desc[UR16][R18.64] ;
        /*0850*/                   UMOV UR6, 0x400 ;
        /*0860*/                   IMAD.SHL.U32 R6, R2, 0x10, RZ ;
        /*0870*/                   ULEA UR8, UR8, UR6, 0x18 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0880*/                   LDCU UR6, c[0x0][0x3e8] ;
	// Read one grouped query per split. This load precedes the tile loop even when a split has no live tiles.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0890*/                   LOP3.LUT R80, R6.reuse, 0x210, RZ, 0x3c, !PT ;
        /*08a0*/                   LOP3.LUT R81, R6.reuse, 0x420, RZ, 0x3c, !PT ;
        /*08b0*/                   LOP3.LUT R82, R6.reuse, 0x630, RZ, 0x3c, !PT ;
        /*08c0*/                   LOP3.LUT R18, R6.reuse, 0x840, RZ, 0x3c, !PT ;
        /*08d0*/                   LOP3.LUT R83, R6, 0xa50, RZ, 0x3c, !PT ;
        /*08e0*/                   LOP3.LUT R84, R6.reuse, 0xc60, RZ, 0x3c, !PT ;
        /*08f0*/                   LOP3.LUT R252, R6.reuse, 0xe70, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*0900*/                   IMAD R16, R57, -0x440, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0910*/                   UIMAD UR9, UR13, UR9, URZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*0920*/                   USHF.R.S32.HI UR26, URZ, 0x1f, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0930*/                   USHF.L.U32 UR23, UR9, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0940*/                   IADD3 R95, PT, PT, R6, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0950*/                   IADD3 R94, PT, PT, R80, UR8, RZ ;
        /*0960*/                   IADD3 R93, PT, PT, R81, UR8, RZ ;
        /*0970*/                   IADD3 R92, PT, PT, R82, UR8, RZ ;
        /*0980*/                   IADD3 R91, PT, PT, R18, UR8, RZ ;
        /*0990*/                   IADD3 R90, PT, PT, R83, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*09a0*/                   ISETP.GE.AND P1, PT, R58.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*09b0*/                   LDCU UR7, c[0x0][0x3ec] ;
        /*09c0*/                   ISETP.GT.AND P1, PT, R58, -0x1, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*09d0*/                   PLOP3.LUT P0, PT, P1, P0, PT, 0x80, 0x8 ;
	// Read K, then V, at selected physical addresses. Permuted addresses, shared-layout staging and wide accumulators increase resource pressure.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*09e0*/                   SEL R19, RZ, 0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*09f0*/                   STS.128 [R6+UR8+0x8000], R24 ;
        /*0a00*/                   STS.128 [R80+UR8+0x8000], R28 ;
        /*0a10*/                   STS.128 [R81+UR8+0x8000], R32 ;
        /*0a20*/                   STS.128 [R82+UR8+0x8000], R36 ;
        /*0a30*/                   STS.128 [R18+UR8+0x8000], R40 ;
        /*0a40*/                   STS.128 [R83+UR8+0x8000], R44 ;
        /*0a50*/                   STS.128 [R84+UR8+0x8000], R48 ;
        /*0a60*/                   STS.128 [R252+UR8+0x8000], R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0a70*/                   IMNMX R0, RZ, R58, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0a80*/                   STS.U8 [R2+UR8+0x9000], R19 ;
        /*0a90*/                   NOP ;
        /*0aa0*/                   LDS.128 R44, [UR8+0x9000] ;
        /*0ab0*/                   LDS.128 R20, [UR8+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*0ac0*/                   IMAD.WIDE.U32 R4, R0, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0ad0*/                   IMAD R7, R16, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0ae0*/                   LEA R8, P1, R4, UR24, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*0af0*/                   IMAD R9, R0, UR26, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0b00*/                   IMAD.SHL.U32 R5, R7.reuse, 0x2, RZ ;
        /*0b10*/                   UIMAD.WIDE UR6, UR9, 0x2, URZ ;
        /*0b20*/                   IMAD.HI R7, R7, 0x2, RZ ;
        /*0b30*/                   LEA.HI.X R10, R4, UR25, R9, 0x1, P1 ;
        /*0b40*/                   IADD3 R4, P1, P3, R5, UR23, R8 ;
        /*0b50*/                   IADD3.X R5, PT, PT, R7, UR7, R10, P1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0b60*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0b70*/                   IADD3 R89, PT, PT, R84, UR8, RZ ;
        /*0b80*/                   IADD3 R252, PT, PT, R252, UR8, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0b90*/                   LDCU UR7, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*0ba0*/                   LDCU UR6, c[0x0][0x3fc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0bb0*/                   STS.64 [R17+UR8+0x9000], R4 ;
        /*0bc0*/                   NOP ;
        /*0bd0*/                   LDS.128 R72, [UR8+0x9000] ;
        /*0be0*/                   LDS.128 R76, [UR8+0x9040] ;
        /*0bf0*/                   LDS.128 R68, [UR8+0x9080] ;
        /*0c00*/                   SHF.R.U32.HI R7, RZ, 0x8, R44 ;
        /*0c10*/                   LOP3.LUT P1, RZ, R44, 0x1, RZ, 0xc0, !PT ;
        /*0c20*/                   LDS.128 R64, [UR8+0x90c0] ;
        /*0c30*/                   LOP3.LUT P3, RZ, R7, 0x1, RZ, 0xc0, !PT ;
        /*0c40*/                   SEL R7, RZ, 0x10, !P1 ;
        /*0c50*/                   LDS.128 R60, [UR8+0x9010] ;
        /*0c60*/                   LOP3.LUT P4, RZ, R46, 0x1, RZ, 0xc0, !PT ;
        /*0c70*/                   LOP3.LUT P5, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*0c80*/                   LDS.128 R40, [UR8+0x9020] ;
        /*0c90*/                   SEL R7, R7, RZ, !P2 ;
        /*0ca0*/                   SEL R4, RZ, 0x10, !P4 ;
        /*0cb0*/                   LDS.128 R24, [UR8+0x9030] ;
        /*0cc0*/                   SEL R5, RZ, 0x10, !P5 ;
        /*0cd0*/                   ISETP.NE.U32.AND P1, PT, R7, RZ, PT ;
        /*0ce0*/                   LDS.128 R56, [UR8+0x9050] ;
        /*0cf0*/                   SEL R4, R4, RZ, !P2 ;
        /*0d00*/                   SEL R5, R5, RZ, !P2 ;
        /*0d10*/                   LDS.128 R36, [UR8+0x9060] ;
        /*0d20*/                   SHF.R.U32.HI R8, RZ, 0x8, R46 ;
        /*0d30*/                   ISETP.NE.U32.AND P5, PT, R4, RZ, PT ;
        /*0d40*/                   LDS.128 R12, [UR8+0x9070] ;
        /*0d50*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
        /*0d60*/                   SEL R86, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0d70*/                   IMAD.WIDE.U32 R72, R17, 0x2, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0d80*/                   SHF.R.U32.HI R85, RZ, 0x10, R44 ;
        /*0d90*/                   LDS.128 R52, [UR8+0x9090] ;
        /*0da0*/                   LOP3.LUT P3, RZ, R22, 0x1, RZ, 0xc0, !PT ;
        /*0db0*/                   LOP3.LUT P6, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*0dc0*/                   LDS.128 R32, [UR8+0x90a0] ;
        /*0dd0*/                   SEL R87, R86, RZ, !P2 ;
        /*0de0*/                   LDS.128 R8, [UR8+0x90b0] ;
        /*0df0*/                   SEL R86, RZ, 0x10, !P3 ;
        /*0e00*/                   LDS.128 R48, [UR8+0x90d0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0e10*/                   IMAD.WIDE.U32 R76, R17, 0x2, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0e20*/                   LDS.128 R28, [UR8+0x90e0] ;
        /*0e30*/                   LDS.128 R4, [UR8+0x90f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0e40*/                   IMAD.WIDE.U32 R68, R17, 0x2, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0e50*/              @!PT LDS RZ, [RZ] ;
        /*0e60*/              @!PT LDS RZ, [RZ] ;
        /*0e70*/              @!PT LDS RZ, [RZ] ;
        /*0e80*/                   LDGSTS.E.BYPASS.128 [R95], desc[UR16][R72.64], P1 ;
        /*0e90*/                   LOP3.LUT P1, RZ, R85, 0x1, RZ, 0xc0, !PT ;
        /*0ea0*/                   SHF.R.U32.HI R85, RZ, 0x8, R20 ;
        /*0eb0*/                   LDGSTS.E.BYPASS.128 [R95+0x1000], desc[UR16][R76.64], P5 ;
        /*0ec0*/                   SEL R86, R86, RZ, !P2 ;
        /*0ed0*/                   LOP3.LUT P3, RZ, R85, 0x1, RZ, 0xc0, !PT ;
        /*0ee0*/                   LDGSTS.E.BYPASS.128 [R95+0x2000], desc[UR16][R68.64], P4 ;
        /*0ef0*/                   SEL R85, RZ, 0x10, !P6 ;
        /*0f00*/                   SHF.R.U32.HI R73, RZ, 0x8, R22 ;
        /*0f10*/                   ISETP.NE.U32.AND P4, PT, R86, RZ, PT ;
        /*0f20*/                   SHF.R.U32.HI R72, RZ, 0x10, R46 ;
        /*0f30*/                   ISETP.NE.U32.AND P5, PT, R87, RZ, PT ;
        /*0f40*/                   LOP3.LUT P6, RZ, R73, 0x1, RZ, 0xc0, !PT ;
        /*0f50*/                   SEL R85, R85, RZ, !P2 ;
        /*0f60*/                   SEL R73, RZ, 0x10, !P3 ;
        /*0f70*/                   LOP3.LUT P3, RZ, R72, 0x1, RZ, 0xc0, !PT ;
        /*0f80*/                   SEL R72, RZ, 0x10, !P6 ;
        /*0f90*/                   ISETP.NE.U32.AND P6, PT, R85, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0fa0*/                   IMAD.WIDE.U32 R64, R17, 0x2, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0fb0*/                   SEL R73, R73, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*0fc0*/                   IMAD.WIDE.U32 R74, R17.reuse, 0x2, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*0fd0*/                   SEL R72, R72, RZ, !P2 ;
        /*0fe0*/                   LDGSTS.E.BYPASS.128 [R95+0x3000], desc[UR16][R64.64], P4 ;
        /*0ff0*/                   SEL R68, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1000*/                   IMAD.WIDE.U32 R78, R17, 0x2, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1010*/                   ISETP.NE.U32.AND P4, PT, R73, RZ, PT ;
        /*1020*/                   LDGSTS.E.BYPASS.128 [R94], desc[UR16][R74.64], P5 ;
        /*1030*/                   ISETP.NE.U32.AND P5, PT, R72, RZ, PT ;
        /*1040*/                   SEL R68, R68, RZ, !P2 ;
        /*1050*/                   LDGSTS.E.BYPASS.128 [R94+0x1000], desc[UR16][R78.64], P6 ;
        /*1060*/                   SHF.R.U32.HI R44, RZ, 0x18, R44 ;
        /*1070*/                   ISETP.NE.U32.AND P6, PT, R68, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1080*/                   IMAD.WIDE.U32 R70, R17.reuse, 0x2, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1090*/                   SEL R65, RZ, 0x10, !P3 ;
        /*10a0*/                   LOP3.LUT P3, RZ, R44, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*10b0*/                   IMAD.WIDE.U32 R66, R17, 0x2, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*10c0*/                   SEL R65, R65, RZ, !P2 ;
        /*10d0*/                   LDGSTS.E.BYPASS.128 [R94+0x2000], desc[UR16][R70.64], P4 ;
        /*10e0*/                   SHF.R.U32.HI R44, RZ, 0x10, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*10f0*/                   IMAD.WIDE.U32 R60, R17, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1100*/                   ISETP.NE.U32.AND P4, PT, R65, RZ, PT ;
        /*1110*/                   LDGSTS.E.BYPASS.128 [R94+0x3000], desc[UR16][R66.64], P5 ;
        /*1120*/                   LOP3.LUT P5, RZ, R44, 0x1, RZ, 0xc0, !PT ;
        /*1130*/                   SHF.R.U32.HI R65, RZ, 0x10, R22 ;
        /*1140*/                   LDGSTS.E.BYPASS.128 [R93], desc[UR16][R60.64], P6 ;
        /*1150*/                   SHF.R.U32.HI R44, RZ, 0x18, R46 ;
        /*1160*/                   SEL R46, RZ, 0x10, !P5 ;
        /*1170*/                   LOP3.LUT P6, RZ, R65, 0x1, RZ, 0xc0, !PT ;
        /*1180*/                   LOP3.LUT P5, RZ, R44, 0x1, RZ, 0xc0, !PT ;
        /*1190*/                   SHF.R.U32.HI R20, RZ, 0x18, R20 ;
        /*11a0*/                   SEL R46, R46, RZ, !P2 ;
        /*11b0*/                   SEL R44, RZ, 0x10, !P6 ;
        /*11c0*/                   SEL R65, RZ, 0x10, !P5 ;
        /*11d0*/                   LOP3.LUT P6, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*11e0*/                   ISETP.NE.U32.AND P5, PT, R46, RZ, PT ;
        /*11f0*/                   SEL R20, RZ, 0x10, !P3 ;
        /*1200*/                   SEL R44, R44, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1210*/                   IMAD.WIDE.U32 R56, R17.reuse, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1220*/                   SEL R20, R20, RZ, !P2 ;
        /*1230*/                   ISETP.NE.U32.AND P3, PT, R44, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1240*/                   IMAD.WIDE.U32 R52, R17, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1250*/                   SEL R65, R65, RZ, !P2 ;
        /*1260*/                   LDGSTS.E.BYPASS.128 [R93+0x1000], desc[UR16][R56.64], P4 ;
        /*1270*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
        /*1280*/                   SHF.R.U32.HI R20, RZ, 0x18, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1290*/                   IMAD.WIDE.U32 R48, R17, 0x2, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*12a0*/                   SEL R44, RZ, 0x10, !P6 ;
        /*12b0*/                   LDGSTS.E.BYPASS.128 [R93+0x2000], desc[UR16][R52.64], P5 ;
        /*12c0*/                   ISETP.NE.U32.AND P6, PT, R65, RZ, PT ;
        /*12d0*/                   LOP3.LUT P5, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*12e0*/                   LDGSTS.E.BYPASS.128 [R93+0x3000], desc[UR16][R48.64], P3 ;
        /*12f0*/                   SEL R44, R44, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1300*/                   IMAD.WIDE.U32 R62, R17.reuse, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1310*/                   SEL R22, RZ, 0x10, !P5 ;
        /*1320*/                   ISETP.NE.U32.AND P3, PT, R44, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1330*/                   IMAD.WIDE.U32 R58, R17, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1340*/                   SEL R22, R22, RZ, !P2 ;
        /*1350*/                   LDGSTS.E.BYPASS.128 [R92], desc[UR16][R62.64], P4 ;
        /*1360*/                   LOP3.LUT P1, RZ, R45, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1370*/                   IMAD.WIDE.U32 R54, R17, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1380*/                   LDGSTS.E.BYPASS.128 [R92+0x1000], desc[UR16][R58.64], P6 ;
        /*1390*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*13a0*/                   SHF.R.U32.HI R20, RZ, 0x8, R47 ;
        /*13b0*/                   LOP3.LUT P4, RZ, R47, 0x1, RZ, 0xc0, !PT ;
        /*13c0*/                   LDGSTS.E.BYPASS.128 [R92+0x2000], desc[UR16][R54.64], P3 ;
        /*13d0*/                   SEL R22, RZ, 0x10, !P1 ;
        /*13e0*/                   LOP3.LUT P1, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*13f0*/                   SEL R20, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1400*/                   IMAD.WIDE.U32 R50, R17, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1410*/                   LOP3.LUT P3, RZ, R21, 0x1, RZ, 0xc0, !PT ;
        /*1420*/                   SEL R22, R22, RZ, !P2 ;
        /*1430*/                   SEL R20, R20, RZ, !P2 ;
        /*1440*/                   LDGSTS.E.BYPASS.128 [R92+0x3000], desc[UR16][R50.64], P6 ;
        /*1450*/                   SEL R44, RZ, 0x10, !P3 ;
        /*1460*/                   SHF.R.U32.HI R64, RZ, 0x8, R45 ;
        /*1470*/                   ISETP.NE.U32.AND P3, PT, R22, RZ, PT ;
        /*1480*/                   LOP3.LUT P4, RZ, R23, 0x1, RZ, 0xc0, !PT ;
        /*1490*/                   ISETP.NE.U32.AND P6, PT, R20, RZ, PT ;
        /*14a0*/                   LOP3.LUT P5, RZ, R64, 0x1, RZ, 0xc0, !PT ;
        /*14b0*/                   SEL R20, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*14c0*/                   IMAD.WIDE.U32 R40, R17.reuse, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*14d0*/                   SEL R22, RZ, 0x10, !P5 ;
        /*14e0*/                   SEL R44, R44, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*14f0*/                   IMAD.WIDE.U32 R36, R17, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1500*/                   SEL R20, R20, RZ, !P2 ;
        /*1510*/                   LDGSTS.E.BYPASS.128 [R91], desc[UR16][R40.64], P3 ;
        /*1520*/                   SEL R22, R22, RZ, !P2 ;
        /*1530*/                   ISETP.NE.U32.AND P4, PT, R44, RZ, PT ;
        /*1540*/                   LDGSTS.E.BYPASS.128 [R91+0x1000], desc[UR16][R36.64], P6 ;
        /*1550*/                   ISETP.NE.U32.AND P3, PT, R20, RZ, PT ;
        /*1560*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*1570*/                   SHF.R.U32.HI R18, RZ, 0x8, R21 ;
        /*1580*/                   SEL R22, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1590*/                   IMAD.WIDE.U32 R32, R17, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*15a0*/                   LOP3.LUT P1, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*15b0*/                   SHF.R.U32.HI R69, RZ, 0x18, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*15c0*/                   IMAD.WIDE.U32 R28, R17.reuse, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*15d0*/                   SHF.R.U32.HI R45, RZ, 0x10, R45 ;
        /*15e0*/                   LDGSTS.E.BYPASS.128 [R91+0x2000], desc[UR16][R32.64], P4 ;
        /*15f0*/                   SHF.R.U32.HI R20, RZ, 0x8, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1600*/                   IMAD.WIDE.U32 R42, R17, 0x2, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1610*/                   SEL R18, RZ, 0x10, !P1 ;
        /*1620*/                   LDGSTS.E.BYPASS.128 [R91+0x3000], desc[UR16][R28.64], P3 ;
        /*1630*/                   SEL R22, R22, RZ, !P2 ;
        /*1640*/                   LOP3.LUT P5, RZ, R45, 0x1, RZ, 0xc0, !PT ;
        /*1650*/                   LDGSTS.E.BYPASS.128 [R90], desc[UR16][R42.64], P6 ;
        /*1660*/                   LOP3.LUT P3, RZ, R20, 0x1, RZ, 0xc0, !PT ;
        /*1670*/                   SEL R18, R18, RZ, !P2 ;
        /*1680*/                   SHF.R.U32.HI R46, RZ, 0x10, R47 ;
        /*1690*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*16a0*/                   SEL R22, RZ, 0x10, !P5 ;
        /*16b0*/                   SEL R20, RZ, 0x10, !P3 ;
        /*16c0*/                   ISETP.NE.U32.AND P5, PT, R18, RZ, PT ;
        /*16d0*/                   LOP3.LUT P3, RZ, R69, 0x1, RZ, 0xc0, !PT ;
        /*16e0*/                   LOP3.LUT P4, RZ, R46, 0x1, RZ, 0xc0, !PT ;
        /*16f0*/                   SEL R20, R20, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1700*/                   IMAD.WIDE.U32 R38, R17.reuse, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1710*/                   SEL R18, RZ, 0x10, !P3 ;
        /*1720*/                   SEL R28, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1730*/                   IMAD.WIDE.U32 R34, R17, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1740*/                   SHF.R.U32.HI R56, RZ, 0x18, R47 ;
        /*1750*/                   LDGSTS.E.BYPASS.128 [R90+0x1000], desc[UR16][R38.64], P6 ;
        /*1760*/                   SEL R22, R22, RZ, !P2 ;
        /*1770*/                   ISETP.NE.U32.AND P4, PT, R20, RZ, PT ;
        /*1780*/                   LDGSTS.E.BYPASS.128 [R90+0x2000], desc[UR16][R34.64], P5 ;
        /*1790*/                   SEL R20, R18, RZ, !P2 ;
        /*17a0*/                   SEL R28, R28, RZ, !P2 ;
        /*17b0*/                   SHF.R.U32.HI R18, RZ, 0x10, R21 ;
        /*17c0*/                   LOP3.LUT P1, RZ, R56, 0x1, RZ, 0xc0, !PT ;
        /*17d0*/                   ISETP.NE.U32.AND P6, PT, R22, RZ, PT ;
        /*17e0*/                   ISETP.NE.U32.AND P3, PT, R28, RZ, PT ;
        /*17f0*/                   LOP3.LUT P5, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*1800*/                   SEL R22, RZ, 0x10, !P1 ;
        /*1810*/                   SHF.R.U32.HI R18, RZ, 0x10, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1820*/                   IMAD.WIDE.U32 R30, R17.reuse, 0x2, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1830*/                   ISETP.NE.U32.AND P1, PT, R20, RZ, PT ;
        /*1840*/                   SEL R20, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1850*/                   IMAD.WIDE.U32 R24, R17.reuse, 0x2, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1860*/                   SEL R22, R22, RZ, !P2 ;
        /*1870*/                   LDGSTS.E.BYPASS.128 [R90+0x3000], desc[UR16][R30.64], P4 ;
        /*1880*/                   LOP3.LUT P5, RZ, R18, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1890*/                   IMAD.WIDE.U32 R12, R17, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*18a0*/                   SHF.R.U32.HI R21, RZ, 0x18, R21 ;
        /*18b0*/                   LDGSTS.E.BYPASS.128 [R89], desc[UR16][R24.64], P6 ;
        /*18c0*/                   SEL R20, R20, RZ, !P2 ;
        /*18d0*/                   ISETP.NE.U32.AND P4, PT, R22, RZ, PT ;
        /*18e0*/                   LDGSTS.E.BYPASS.128 [R89+0x1000], desc[UR16][R12.64], P3 ;
        /*18f0*/                   SEL R18, RZ, 0x10, !P5 ;
        /*1900*/                   SHF.R.U32.HI R22, RZ, 0x18, R23 ;
        /*1910*/                   LOP3.LUT P6, RZ, R21, 0x1, RZ, 0xc0, !PT ;
        /*1920*/                   ISETP.NE.U32.AND P5, PT, R20, RZ, PT ;
        /*1930*/                   SEL R18, R18, RZ, !P2 ;
        /*1940*/                   LOP3.LUT P3, RZ, R22, 0x1, RZ, 0xc0, !PT ;
        /*1950*/                   SEL R20, RZ, 0x10, !P6 ;
        /*1960*/                   ISETP.NE.U32.AND P6, PT, R18, RZ, PT ;
        /*1970*/                   SEL R18, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1980*/                   IMAD.WIDE.U32 R8, R17, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1990*/                   SEL R20, R20, RZ, !P2 ;
        /*19a0*/                   SEL R18, R18, RZ, !P2 ;
        /*19b0*/                   ISETP.NE.U32.AND P3, PT, R20, RZ, PT ;
        /*19c0*/                   LDGSTS.E.BYPASS.128 [R89+0x2000], desc[UR16][R8.64], P5 ;
        /*19d0*/                   ISETP.NE.U32.AND P5, PT, R18, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*19e0*/                   IMAD.WIDE.U32 R4, R17, 0x2, R4 ;
        /*19f0*/                   IMAD.WIDE.U32 R26, R17.reuse, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a00*/                   LDGSTS.E.BYPASS.128 [R89+0x3000], desc[UR16][R4.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a10*/                   IMAD.WIDE.U32 R14, R17.reuse, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a20*/                   LDGSTS.E.BYPASS.128 [R252], desc[UR16][R26.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a30*/                   IMAD.WIDE.U32 R10, R17.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a40*/                   LDGSTS.E.BYPASS.128 [R252+0x1000], desc[UR16][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1a50*/                   IMAD.WIDE.U32 R6, R17, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a60*/                   LDGSTS.E.BYPASS.128 [R252+0x2000], desc[UR16][R10.64], P3 ;
        /*1a70*/                   LDGSTS.E.BYPASS.128 [R252+0x3000], desc[UR16][R6.64], P5 ;
        /*1a80*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1a90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*1aa0*/                   USHF.R.S32.HI UR27, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*1ab0*/                   IMAD.WIDE.U32 R4, R0, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*1ac0*/                   UIMAD UR13, UR13, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*1ad0*/                   IMAD R16, R16, UR14, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ae0*/                   USHF.L.U32 UR24, UR13, 0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*1af0*/                   IMAD R9, R0, UR27, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1b00*/                   LEA R0, P1, R4, UR28, 0x1 ;
        /*1b10*/                   IMAD.SHL.U32 R5, R16, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1b20*/                   STS.U8 [R2+UR8+0x9000], R19 ;
        /*1b30*/                   NOP ;
        /*1b40*/                   LDS.128 R44, [UR8+0x9000] ;
        /*1b50*/                   LDS.128 R24, [UR8+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1b60*/                   UIMAD.WIDE UR6, UR13, 0x2, URZ ;
        /*1b70*/                   LEA.HI.X R7, R4, UR29, R9, 0x1, P1 ;
        /*1b80*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1b90*/                   IMAD.HI R16, R16, 0x2, RZ ;
        /*1ba0*/                   IADD3 R4, P1, P3, R5, UR24, R0 ;
        /*1bb0*/                   IADD3.X R5, PT, PT, R16, UR7, R7, P1, P3 ;
        /*1bc0*/                   STS.64 [R17+UR8+0x9000], R4 ;
        /*1bd0*/                   NOP ;
        /*1be0*/                   LDS.128 R68, [UR8+0x9000] ;
        /*1bf0*/                   LDS.128 R72, [UR8+0x9040] ;
        /*1c00*/                   LDS.128 R76, [UR8+0x9080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1c10*/                   LOP3.LUT P1, RZ, R44, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1c20*/                   LDS.128 R64, [UR8+0x90c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1c30*/                   SEL R0, RZ, 0x10, !P1 ;
        /*1c40*/                   LOP3.LUT P3, RZ, R46, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1c50*/                   LDS.128 R60, [UR8+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1c60*/                   SEL R0, R0, RZ, !P2 ;
        /*1c70*/                   LOP3.LUT P4, RZ, R24, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1c80*/                   LDS.128 R40, [UR8+0x9020] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1c90*/                   SEL R6, RZ, 0x10, !P3 ;
        /*1ca0*/                   ISETP.NE.U32.AND P6, PT, R0, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1cb0*/                   LDS.128 R20, [UR8+0x9030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1cc0*/                   SEL R7, RZ, 0x10, !P4 ;
        /*1cd0*/                   SEL R6, R6, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1ce0*/                   LDS.128 R56, [UR8+0x9050] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1cf0*/                   SEL R7, R7, RZ, !P2 ;
        /*1d00*/                   SHF.R.U32.HI R4, RZ, 0x8, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d10*/                   LDS.128 R36, [UR8+0x9060] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d20*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, PT ;
        /*1d30*/                   ISETP.NE.U32.AND P5, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d40*/                   LDS.128 R12, [UR8+0x9070] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d50*/                   SHF.R.U32.HI R18, RZ, 0x8, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d60*/                   IMAD.WIDE.U32 R68, R17.reuse, 0x2, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d70*/                   LOP3.LUT P4, RZ, R26, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1d80*/                   LDS.128 R52, [UR8+0x9090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1d90*/                   LOP3.LUT P3, RZ, R4, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1da0*/                   IMAD.WIDE.U32 R72, R17, 0x2, R72 ;
        /*1db0*/                   LDS.128 R32, [UR8+0x90a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1dc0*/                   SEL R16, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1dd0*/                   LDS.128 R8, [UR8+0x90b0] ;
        /*1de0*/                   LDS.128 R48, [UR8+0x90d0] ;
        /*1df0*/                   LDS.128 R28, [UR8+0x90e0] ;
        /*1e00*/                   LDS.128 R4, [UR8+0x90f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e10*/                   SHF.R.U32.HI R0, RZ, 0x10, R44 ;
        /*1e20*/              @!PT LDS RZ, [RZ] ;
        /*1e30*/              @!PT LDS RZ, [RZ] ;
        /*1e40*/              @!PT LDS RZ, [RZ] ;
        /*1e50*/                   LDGSTS.E.BYPASS.128 [R95+0x4000], desc[UR16][R68.64], P6 ;
        /*1e60*/                   LOP3.LUT P6, RZ, R18, 0x1, RZ, 0xc0, !PT ;
        /*1e70*/                   SEL R18, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1e80*/                   IMAD.WIDE.U32 R76, R17, 0x2, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1e90*/                   SEL R16, R16, RZ, !P2 ;
        /*1ea0*/                   LDGSTS.E.BYPASS.128 [R95+0x5000], desc[UR16][R72.64], P1 ;
        /*1eb0*/                   SEL R18, R18, RZ, !P2 ;
        /*1ec0*/                   LOP3.LUT P1, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*1ed0*/                   LDGSTS.E.BYPASS.128 [R95+0x6000], desc[UR16][R76.64], P5 ;
        /*1ee0*/                   SHF.R.U32.HI R0, RZ, 0x8, R24 ;
        /*1ef0*/                   ISETP.NE.U32.AND P4, PT, R16, RZ, PT ;
        /*1f00*/                   ISETP.NE.U32.AND P5, PT, R18, RZ, PT ;
        /*1f10*/                   LOP3.LUT P3, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*1f20*/                   SEL R16, RZ, 0x10, !P6 ;
        /*1f30*/                   SHF.R.U32.HI R0, RZ, 0x10, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f40*/                   IMAD.WIDE.U32 R64, R17, 0x2, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f50*/                   SEL R18, RZ, 0x10, !P3 ;
        /*1f60*/                   SEL R16, R16, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*1f70*/                   IMAD.WIDE.U32 R70, R17, 0x2, R70 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*1f80*/                   LOP3.LUT P6, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*1f90*/                   LDGSTS.E.BYPASS.128 [R95+0x7000], desc[UR16][R64.64], P4 ;
        /*1fa0*/                   SEL R18, R18, RZ, !P2 ;
        /*1fb0*/                   SHF.R.U32.HI R0, RZ, 0x18, R44 ;
        /*1fc0*/                   LDGSTS.E.BYPASS.128 [R94+0x4000], desc[UR16][R70.64], P5 ;
        /*1fd0*/                   ISETP.NE.U32.AND P3, PT, R16, RZ, PT ;
        /*1fe0*/                   SHF.R.U32.HI R16, RZ, 0x8, R26 ;
        /*1ff0*/                   ISETP.NE.U32.AND P4, PT, R18, RZ, PT ;
        /*2000*/                   LOP3.LUT P5, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*2010*/                   SEL R0, RZ, 0x10, !P1 ;
        /*2020*/                   LOP3.LUT P1, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*2030*/                   SEL R18, R0, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2040*/                   IMAD.WIDE.U32 R74, R17, 0x2, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2050*/                   SEL R16, RZ, 0x10, !P1 ;
        /*2060*/                   ISETP.NE.U32.AND P1, PT, R18, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2070*/                   IMAD.WIDE.U32 R78, R17, 0x2, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2080*/                   SEL R18, R16, RZ, !P2 ;
        /*2090*/                   LDGSTS.E.BYPASS.128 [R94+0x5000], desc[UR16][R74.64], P3 ;
        /*20a0*/                   SHF.R.U32.HI R0, RZ, 0x10, R24 ;
        /*20b0*/                   SHF.R.U32.HI R16, RZ, 0x10, R26 ;
        /*20c0*/                   LDGSTS.E.BYPASS.128 [R94+0x6000], desc[UR16][R78.64], P4 ;
        /*20d0*/                   ISETP.NE.U32.AND P4, PT, R18, RZ, PT ;
        /*20e0*/                   LOP3.LUT P3, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*20f0*/                   SHF.R.U32.HI R0, RZ, 0x18, R46 ;
        /*2100*/                   SEL R18, RZ, 0x10, !P6 ;
        /*2110*/                   LOP3.LUT P6, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*2120*/                   SEL R16, RZ, 0x10, !P3 ;
        /*2130*/                   LOP3.LUT P3, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*2140*/                   SEL R18, R18, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2150*/                   IMAD.WIDE.U32 R66, R17, 0x2, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2160*/                   SEL R0, RZ, 0x10, !P6 ;
        /*2170*/                   ISETP.NE.U32.AND P6, PT, R18, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2180*/                   IMAD.WIDE.U32 R60, R17, 0x2, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2190*/                   SEL R0, R0, RZ, !P2 ;
        /*21a0*/                   LDGSTS.E.BYPASS.128 [R94+0x7000], desc[UR16][R66.64], P4 ;
        /*21b0*/                   SEL R16, R16, RZ, !P2 ;
        /*21c0*/                   LDGSTS.E.BYPASS.128 [R93+0x4000], desc[UR16][R60.64], P1 ;
        /*21d0*/                   ISETP.NE.U32.AND P1, PT, R0, RZ, PT ;
        /*21e0*/                   SEL R0, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*21f0*/                   IMAD.WIDE.U32 R56, R17.reuse, 0x2, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2200*/                   ISETP.NE.U32.AND P4, PT, R16, RZ, PT ;
        /*2210*/                   SEL R0, R0, RZ, !P2 ;
        /*2220*/                   LDGSTS.E.BYPASS.128 [R93+0x5000], desc[UR16][R56.64], P6 ;
        /*2230*/                   SEL R18, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2240*/                   IMAD.WIDE.U32 R52, R17, 0x2, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2250*/                   ISETP.NE.U32.AND P6, PT, R0, RZ, PT ;
        /*2260*/                   SHF.R.U32.HI R0, RZ, 0x18, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2270*/                   IMAD.WIDE.U32 R48, R17, 0x2, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2280*/                   SEL R18, R18, RZ, !P2 ;
        /*2290*/                   LOP3.LUT P3, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*22a0*/                   LDGSTS.E.BYPASS.128 [R93+0x6000], desc[UR16][R52.64], P4 ;
        /*22b0*/                   SHF.R.U32.HI R0, RZ, 0x18, R26 ;
        /*22c0*/                   ISETP.NE.U32.AND P4, PT, R18, RZ, PT ;
        /*22d0*/                   LDGSTS.E.BYPASS.128 [R93+0x7000], desc[UR16][R48.64], P1 ;
        /*22e0*/                   LOP3.LUT P1, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*22f0*/                   SHF.R.U32.HI R16, RZ, 0x8, R45 ;
        /*2300*/                   LOP3.LUT P5, RZ, R45, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2310*/                   IMAD.WIDE.U32 R62, R17.reuse, 0x2, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2320*/                   SEL R18, RZ, 0x10, !P3 ;
        /*2330*/                   SEL R19, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2340*/                   IMAD.WIDE.U32 R58, R17, 0x2, R58 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2350*/                   LOP3.LUT P1, RZ, R16, 0x1, RZ, 0xc0, !PT ;
        /*2360*/                   LDGSTS.E.BYPASS.128 [R92+0x4000], desc[UR16][R62.64], P6 ;
        /*2370*/                   SEL R16, RZ, 0x10, !P5 ;
        /*2380*/                   SEL R18, R18, RZ, !P2 ;
        /*2390*/                   LDGSTS.E.BYPASS.128 [R92+0x5000], desc[UR16][R58.64], P4 ;
        /*23a0*/                   LOP3.LUT P3, RZ, R47, 0x1, RZ, 0xc0, !PT ;
        /*23b0*/                   SEL R16, R16, RZ, !P2 ;
        /*23c0*/                   ISETP.NE.U32.AND P6, PT, R18, RZ, PT ;
        /*23d0*/                   LOP3.LUT P4, RZ, R25, 0x1, RZ, 0xc0, !PT ;
        /*23e0*/                   SEL R19, R19, RZ, !P2 ;
        /*23f0*/                   SEL R18, RZ, 0x10, !P3 ;
        /*2400*/                   ISETP.NE.U32.AND P3, PT, R16, RZ, PT ;
        /*2410*/                   SEL R16, RZ, 0x10, !P4 ;
        /*2420*/                   ISETP.NE.U32.AND P5, PT, R19, RZ, PT ;
        /*2430*/                   LOP3.LUT P4, RZ, R27, 0x1, RZ, 0xc0, !PT ;
        /*2440*/                   SEL R18, R18, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2450*/                   IMAD.WIDE.U32 R54, R17, 0x2, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2460*/                   SEL R19, RZ, 0x10, !P4 ;
        /*2470*/                   SEL R16, R16, RZ, !P2 ;
        /*2480*/                   ISETP.NE.U32.AND P4, PT, R18, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2490*/                   IMAD.WIDE.U32 R50, R17, 0x2, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*24a0*/                   LDGSTS.E.BYPASS.128 [R92+0x6000], desc[UR16][R54.64], P6 ;
        /*24b0*/                   ISETP.NE.U32.AND P6, PT, R16, RZ, PT ;
        /*24c0*/                   SEL R19, R19, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*24d0*/                   IMAD.WIDE.U32 R40, R17.reuse, 0x2, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*24e0*/                   SHF.R.U32.HI R0, RZ, 0x8, R47 ;
        /*24f0*/                   LDGSTS.E.BYPASS.128 [R92+0x7000], desc[UR16][R50.64], P5 ;
        /*2500*/                   SEL R16, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2510*/                   IMAD.WIDE.U32 R36, R17, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2520*/                   ISETP.NE.U32.AND P1, PT, R19, RZ, PT ;
        /*2530*/                   LDGSTS.E.BYPASS.128 [R91+0x4000], desc[UR16][R40.64], P3 ;
        /*2540*/                   LOP3.LUT P5, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*2550*/                   SEL R16, R16, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2560*/                   IMAD.WIDE.U32 R32, R17.reuse, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2570*/                   SHF.R.U32.HI R0, RZ, 0x8, R25 ;
        /*2580*/                   LDGSTS.E.BYPASS.128 [R91+0x5000], desc[UR16][R36.64], P4 ;
        /*2590*/                   ISETP.NE.U32.AND P3, PT, R16, RZ, PT ;
        /*25a0*/                   LOP3.LUT P4, RZ, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*25b0*/                   IMAD.WIDE.U32 R28, R17, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25c0*/                   SEL R16, RZ, 0x10, !P5 ;
        /*25d0*/                   LDGSTS.E.BYPASS.128 [R91+0x6000], desc[UR16][R32.64], P6 ;
        /*25e0*/                   SHF.R.U32.HI R0, RZ, 0x8, R27 ;
        /*25f0*/                   SEL R16, R16, RZ, !P2 ;
        /*2600*/                   LDGSTS.E.BYPASS.128 [R91+0x7000], desc[UR16][R28.64], P1 ;
        /*2610*/                   LOP3.LUT P6, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*2620*/                   SEL R0, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2630*/                   IMAD.WIDE.U32 R42, R17, 0x2, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2640*/                   SHF.R.U32.HI R44, RZ, 0x10, R45 ;
        /*2650*/                   ISETP.NE.U32.AND P1, PT, R16, RZ, PT ;
        /*2660*/                   SEL R16, RZ, 0x10, !P6 ;
        /*2670*/                   LDGSTS.E.BYPASS.128 [R90+0x4000], desc[UR16][R42.64], P3 ;
        /*2680*/                   SEL R0, R0, RZ, !P2 ;
        /*2690*/                   LOP3.LUT P5, RZ, R44, 0x1, RZ, 0xc0, !PT ;
        /*26a0*/                   SEL R16, R16, RZ, !P2 ;
        /*26b0*/                   ISETP.NE.U32.AND P3, PT, R0, RZ, PT ;
        /*26c0*/                   SEL R0, RZ, 0x10, !P5 ;
        /*26d0*/                   SHF.R.U32.HI R46, RZ, 0x10, R47 ;
        /*26e0*/                   ISETP.NE.U32.AND P5, PT, R16, RZ, PT ;
        /*26f0*/                   LOP3.LUT P4, RZ, R46, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2700*/                   IMAD.WIDE.U32 R38, R17.reuse, 0x2, R38 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2710*/                   SEL R0, R0, RZ, !P2 ;
        /*2720*/                   SEL R16, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2730*/                   IMAD.WIDE.U32 R34, R17.reuse, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2740*/                   ISETP.NE.U32.AND P4, PT, R0, RZ, PT ;
        /*2750*/                   LDGSTS.E.BYPASS.128 [R90+0x5000], desc[UR16][R38.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2760*/                   IMAD.WIDE.U32 R30, R17, 0x2, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2770*/                   SHF.R.U32.HI R0, RZ, 0x10, R25 ;
        /*2780*/                   LDGSTS.E.BYPASS.128 [R90+0x6000], desc[UR16][R34.64], P3 ;
        /*2790*/                   SHF.R.U32.HI R64, RZ, 0x18, R45 ;
        /*27a0*/                   LDGSTS.E.BYPASS.128 [R90+0x7000], desc[UR16][R30.64], P5 ;
        /*27b0*/                   LOP3.LUT P5, RZ, R0, 0x1, RZ, 0xc0, !PT ;
        /*27c0*/                   SHF.R.U32.HI R24, RZ, 0x18, R47 ;
        /*27d0*/                   SEL R16, R16, RZ, !P2 ;
        /*27e0*/                   SEL R0, RZ, 0x10, !P5 ;
        /*27f0*/                   LOP3.LUT P1, RZ, R64, 0x1, RZ, 0xc0, !PT ;
        /*2800*/                   SHF.R.U32.HI R26, RZ, 0x10, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2810*/                   IMAD.WIDE.U32 R20, R17, 0x2, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2820*/                   LOP3.LUT P6, RZ, R24, 0x1, RZ, 0xc0, !PT ;
        /*2830*/                   ISETP.NE.U32.AND P3, PT, R16, RZ, PT ;
        /*2840*/                   SEL R0, R0, RZ, !P2 ;
        /*2850*/                   LDGSTS.E.BYPASS.128 [R89+0x4000], desc[UR16][R20.64], P4 ;
        /*2860*/                   LOP3.LUT P5, RZ, R26, 0x1, RZ, 0xc0, !PT ;
        /*2870*/                   SEL R16, RZ, 0x10, !P1 ;
        /*2880*/                   SHF.R.U32.HI R24, RZ, 0x18, R25 ;
        /*2890*/                   SEL R18, RZ, 0x10, !P6 ;
        /*28a0*/                   SHF.R.U32.HI R19, RZ, 0x18, R27 ;
        /*28b0*/                   ISETP.NE.U32.AND P1, PT, R0, RZ, PT ;
        /*28c0*/                   SEL R16, R16, RZ, !P2 ;
        /*28d0*/                   SEL R0, RZ, 0x10, !P5 ;
        /*28e0*/                   LOP3.LUT P4, RZ, R24, 0x1, RZ, 0xc0, !PT ;
        /*28f0*/                   SEL R18, R18, RZ, !P2 ;
        /*2900*/                   LOP3.LUT P6, RZ, R19, 0x1, RZ, 0xc0, !PT ;
        /*2910*/                   ISETP.NE.U32.AND P5, PT, R16, RZ, PT ;
        /*2920*/                   SEL R0, R0, RZ, !P2 ;
        /*2930*/                   SEL R16, RZ, 0x10, !P4 ;
        /*2940*/                   ISETP.NE.U32.AND P4, PT, R18, RZ, PT ;
        /*2950*/                   SEL R18, RZ, 0x10, !P6 ;
        /*2960*/                   ISETP.NE.U32.AND P6, PT, R0, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2970*/                   IMAD.WIDE.U32 R12, R17, 0x2, R12 ;
        /*2980*/                   IMAD.WIDE.U32 R8, R17.reuse, 0x2, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2990*/                   LDGSTS.E.BYPASS.128 [R89+0x5000], desc[UR16][R12.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*29a0*/                   IMAD.WIDE.U32 R4, R17, 0x2, R4 ;
        /*29b0*/                   STL [R1+0x18], R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*29c0*/                   LDGSTS.E.BYPASS.128 [R89+0x6000], desc[UR16][R8.64], P1 ;
        /*29d0*/                   STL [R1+0x14], R94 ;
        /*29e0*/                   LDGSTS.E.BYPASS.128 [R89+0x7000], desc[UR16][R4.64], P6 ;
        /*29f0*/                   STL [R1+0x10], R93 ;
        /*2a00*/                   SEL R16, R16, RZ, !P2 ;
        /*2a10*/                   STL [R1+0xc], R92 ;
        /*2a20*/                   IADD3 R5, PT, PT, R2, UR8, RZ ;
        /*2a30*/                   STL [R1+0x8], R91 ;
        /*2a40*/                   IADD3 R4, PT, PT, R17, UR8, RZ ;
        /*2a50*/                   STL [R1+0x4], R90 ;
        /*2a60*/                   SEL R18, R18, RZ, !P2 ;
        /*2a70*/                   STL [R1], R89 ;
        /*2a80*/                   ISETP.NE.U32.AND P3, PT, R16, RZ, PT ;
        /*2a90*/                   STL [R1+0x50], R5 ;
        /*2aa0*/                   ISETP.NE.U32.AND P1, PT, R18, RZ, PT ;
        /*2ab0*/                   STL [R1+0x4c], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2ac0*/                   IMAD.WIDE.U32 R22, R17, 0x2, R22 ;
        /*2ad0*/                   IMAD.WIDE.U32 R14, R17.reuse, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2ae0*/                   LDGSTS.E.BYPASS.128 [R252+0x4000], desc[UR16][R22.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2af0*/                   IMAD.WIDE.U32 R10, R17.reuse, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2b00*/                   LDGSTS.E.BYPASS.128 [R252+0x5000], desc[UR16][R14.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2b10*/                   IMAD.WIDE.U32 R6, R17.reuse, 0x2, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2b20*/                   LDGSTS.E.BYPASS.128 [R252+0x6000], desc[UR16][R10.64], P3 ;
        /*2b30*/                   LDGSTS.E.BYPASS.128 [R252+0x7000], desc[UR16][R6.64], P1 ;
        /*2b40*/                   IMAD.SHL.U32 R0, R17, 0x2, RZ ;
        /*2b50*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*2b60*/               @P2 BRA `(.L_x_0) ;
        /*2b70*/                   IADD3 R4, PT, PT, R3, 0x20, R2 ;
        /*2b80*/                   IMAD.SHL.U32 R3, R88.reuse, 0x4, RZ ;
        /*2b90*/                   LDC R9, c[0x0][0x3d0] ;
        /*2ba0*/                   LOP3.LUT R5, R88.reuse, 0x7, RZ, 0xc0, !PT ;
        /*2bb0*/                   USHF.R.S32.HI UR7, URZ, 0x1f, UR9 ;
        /*2bc0*/                   LOP3.LUT R11, R88, 0x18, RZ, 0xc0, !PT ;
        /*2bd0*/                   STL [R1+0x1c], R4 ;
        /*2be0*/                   LOP3.LUT R3, R3, 0x18, RZ, 0xc0, !PT ;
        /*2bf0*/                   IMAD.SHL.U32 R7, R5.reuse, 0x10, RZ ;
        /*2c00*/                   USHF.R.S32.HI UR14, URZ, 0x1f, UR13 ;
        /*2c10*/                   IMAD.SHL.U32 R6, R5, 0x200, RZ ;
        /*2c20*/                   IADD3 R3, PT, PT, R3, UR8, RZ ;
        /*2c30*/                   IMAD R5, R2, 0x200, R7 ;
        /*2c40*/                   STL [R1+0x60], R11 ;
        /*2c50*/                   IMAD.SHL.U32 R8, R11.reuse, 0x2, RZ ;
        /*2c60*/                   LEA.HI R3, R11, R3, RZ, 0x1e ;
        /*2c70*/                   UIADD3 UR6, UPT, UPT, UR4, 0x1f, UR10 ;
        /*2c80*/                   LOP3.LUT R4, R88, 0x1, RZ, 0xc0, !PT ;
        /*2c90*/                   CS2R R168, SRZ ;
        /*2ca0*/                   IADD3 R17, PT, PT, R5.reuse, UR8, RZ ;
        /*2cb0*/                   CS2R R170, SRZ ;
        /*2cc0*/                   CS2R R152, SRZ ;
        /*2cd0*/                   IMAD.IADD R2, R4, 0x1, R3 ;
        /*2ce0*/                   LOP3.LUT R11, R6, R7, R8, 0xf6, !PT ;
        /*2cf0*/                   CS2R R154, SRZ ;
        /*2d00*/                   LOP3.LUT R3, R5, 0x20, RZ, 0x3c, !PT ;
        /*2d10*/                   FMUL R10, R9, 1.4426950216293334961 ;
        /*2d20*/                   STL [R1+0x5c], R2 ;
        /*2d30*/                   IMAD.IADD R9, R7, 0x1, R6 ;
        /*2d40*/                   LOP3.LUT R6, R5.reuse, 0x40, RZ, 0x3c, !PT ;
        /*2d50*/                   CS2R R148, SRZ ;
        /*2d60*/                   STL [R1+0x48], RZ ;
        /*2d70*/                   LOP3.LUT R7, R5, 0x50, RZ, 0x3c, !PT ;
        /*2d80*/                   CS2R R150, SRZ ;
        /*2d90*/                   LOP3.LUT R16, R9, R8, RZ, 0x3c, !PT ;
        /*2da0*/                   CS2R R144, SRZ ;
        /*2db0*/                   LOP3.LUT R8, R5.reuse, 0x60, RZ, 0x3c, !PT ;
        /*2dc0*/                   IMAD.SHL.U32 R2, R88, 0x8, RZ ;
        /*2dd0*/                   LOP3.LUT R9, R5.reuse, 0x70, RZ, 0x3c, !PT ;
        /*2de0*/                   CS2R R146, SRZ ;
        /*2df0*/                   R2UR UR25, R10 ;
        /*2e00*/                   IMAD.MOV.U32 R10, RZ, RZ, -0x1f528714 ;
        /*2e10*/                   LOP3.LUT R2, R2, 0x18, RZ, 0xc0, !PT ;
        /*2e20*/                   CS2R R140, SRZ ;
        /*2e30*/                   CS2R R142, SRZ ;
        /*2e40*/                   CS2R R136, SRZ ;
        /*2e50*/                   IADD3 R4, PT, PT, R2, UR8, RZ ;
        /*2e60*/                   CS2R R138, SRZ ;
        /*2e70*/                   LOP3.LUT R2, R5.reuse, 0x10, RZ, 0x3c, !PT ;
        /*2e80*/                   CS2R R132, SRZ ;
        /*2e90*/                   CS2R R134, SRZ ;
        /*2ea0*/                   STL [R1+0x58], R4 ;
        /*2eb0*/                   CS2R R12, SRZ ;
        /*2ec0*/                   CS2R R14, SRZ ;
        /*2ed0*/                   CS2R R20, SRZ ;
        /*2ee0*/                   STL [R1+0x3c], R17 ;
        /*2ef0*/                   CS2R R22, SRZ ;
        /*2f00*/                   CS2R R32, SRZ ;
        /*2f10*/                   CS2R R34, SRZ ;
        /*2f20*/                   CS2R R48, SRZ ;
        /*2f30*/                   CS2R R50, SRZ ;
        /*2f40*/                   LOP3.LUT R4, R5, 0x30, RZ, 0x3c, !PT ;
        /*2f50*/                   CS2R R64, SRZ ;
        /*2f60*/                   IADD3 R5, PT, PT, R11, UR8, RZ ;
        /*2f70*/                   CS2R R66, SRZ ;
        /*2f80*/                   IADD3 R17, PT, PT, R2, UR8, RZ ;
        /*2f90*/                   CS2R R80, SRZ ;
        /*2fa0*/                   IADD3 R2, PT, PT, R4, UR8, RZ ;
        /*2fb0*/                   STL [R1+0x44], R5 ;
        /*2fc0*/                   IADD3 R4, PT, PT, R7, UR8, RZ ;
        /*2fd0*/                   CS2R R82, SRZ ;
        /*2fe0*/                   LOP3.LUT R11, R11, 0x40, RZ, 0x3c, !PT ;
        /*2ff0*/                   STL [R1+0x38], R17 ;
        /*3000*/                   CS2R R100, SRZ ;
        /*3010*/                   CS2R R102, SRZ ;
        /*3020*/                   CS2R R172, SRZ ;
        /*3030*/                   CS2R R174, SRZ ;
        /*3040*/                   CS2R R156, SRZ ;
        /*3050*/                   IADD3 R5, PT, PT, R3, UR8, RZ ;
        /*3060*/                   CS2R R158, SRZ ;
        /*3070*/                   IADD3 R3, PT, PT, R6, UR8, RZ ;
        /*3080*/                   CS2R R24, SRZ ;
        /*3090*/                   CS2R R26, SRZ ;
        /*30a0*/                   STL [R1+0x34], R5 ;
        /*30b0*/                   CS2R R36, SRZ ;
        /*30c0*/                   CS2R R38, SRZ ;
        /*30d0*/                   CS2R R52, SRZ ;
        /*30e0*/                   STL [R1+0x30], R2 ;
        /*30f0*/                   CS2R R54, SRZ ;
        /*3100*/                   CS2R R68, SRZ ;
        /*3110*/                   CS2R R70, SRZ ;
        /*3120*/                   STL [R1+0x2c], R3 ;
        /*3130*/                   CS2R R88, SRZ ;
        /*3140*/                   IADD3 R5, PT, PT, R9, UR8, RZ ;
        /*3150*/                   CS2R R90, SRZ ;
        /*3160*/                   STL [R1+0x28], R4 ;
        /*3170*/                   CS2R R108, SRZ ;
        /*3180*/                   IADD3 R2, PT, PT, R8, UR8, RZ ;
        /*3190*/                   CS2R R110, SRZ ;
        /*31a0*/                   CS2R R176, SRZ ;
        /*31b0*/                   CS2R R178, SRZ ;
        /*31c0*/                   LOP3.LUT R3, R16.reuse, 0x40, RZ, 0x3c, !PT ;
        /*31d0*/                   STL [R1+0x24], R2 ;
        /*31e0*/                   CS2R R160, SRZ ;
        /*31f0*/                   CS2R R162, SRZ ;
        /*3200*/                   IADD3 R4, PT, PT, R11, UR8, RZ ;
        /*3210*/                   STL [R1+0x20], R5 ;
        /*3220*/                   CS2R R28, SRZ ;
        /*3230*/                   CS2R R30, SRZ ;
        /*3240*/                   CS2R R40, SRZ ;
        /*3250*/                   STL [R1+0x40], R4 ;
        /*3260*/                   CS2R R42, SRZ ;
        /*3270*/                   CS2R R56, SRZ ;
        /*3280*/                   CS2R R58, SRZ ;
        /*3290*/                   CS2R R72, SRZ ;
        /*32a0*/                   CS2R R74, SRZ ;
        /*32b0*/                   CS2R R96, SRZ ;
        /*32c0*/                   CS2R R98, SRZ ;
        /*32d0*/                   CS2R R116, SRZ ;
        /*32e0*/                   CS2R R118, SRZ ;
        /*32f0*/                   CS2R R124, SRZ ;
        /*3300*/                   CS2R R126, SRZ ;
        /*3310*/                   CS2R R164, SRZ ;
        /*3320*/                   CS2R R166, SRZ ;
        /*3330*/                   IADD3 R2, PT, PT, R16, UR8, RZ ;
        /*3340*/                   UIADD3 UR11, UPT, UPT, UR11, -0x1, URZ ;
        /*3350*/                   IADD3 R3, PT, PT, R3, UR8, RZ ;
        /*3360*/                   UIADD3 UR12, UPT, UPT, -UR4, UR12, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3370*/                   LDCU UR28, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*3380*/                   LDCU UR29, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*3390*/                   LDCU UR36, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*33a0*/                   LDCU.64 UR32, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*33b0*/                   LDCU.64 UR34, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*33c0*/                   LDCU.64 UR30, c[0x0][0x3e8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*33d0*/                   USHF.R.U32.HI UR6, URZ, 0x5, UR6 ;
        /*33e0*/                   USHF.L.U64.HI UR7, UR9, 0x1, UR7 ;
        /*33f0*/                   USHF.L.U64.HI UR14, UR13, 0x1, UR14 ;
.L_x_1:
        /*3400*/                   LDL R6, [R1+0x5c] ;
        /*3410*/                   LDL R4, [R1+0x58] ;
        /*3420*/                   LDL R180, [R1+0x44] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3430*/                   SEL R5, RZ, 0x1, !P0 ;
        /*3440*/                   LDL R11, [R1+0x40] ;
        /*3450*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*3460*/                   LDL R184, [R1+0x3c] ;
        /*3470*/                   LDL R188, [R1+0x38] ;
        /*3480*/                   LDL.LU R192, [R1+0x1c] ;
        /*3490*/                   STS.U8 [R6+0x9000], R5 ;
        /*34a0*/                   NOP ;
        /*34b0*/                   LDS.64 R8, [R4+0x9000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*34c0*/                   DEPBAR.LE SB0, 0x0 ;
        /*34d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*34e0*/                   LDSM.16.M88.4 R16, [R180+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*34f0*/                   LDSM.16.M88.4 R112, [R2] ;
        /*3500*/                   LDSM.16.M88.4 R92, [R2+0x2000] ;
        /*3510*/                   LDSM.16.M88.4 R104, [R2+0x1000] ;
        /*3520*/                   LDSM.16.M88.4 R76, [R2+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3530*/                   LDSM.16.M88.4 R84, [R11+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3540*/                   LOP3.LUT P5, RZ, R9, 0x10000, RZ, 0xc0, !PT ;
        /*3550*/                   LOP3.LUT P1, RZ, R8.reuse, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3560*/                   LDSM.16.MT88.4 R200, [R184+0x4000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*3570*/                   LOP3.LUT P2, RZ, R8.reuse, 0x100, RZ, 0xc0, !PT ;
        /*3580*/                   LOP3.LUT P3, RZ, R8, 0x10000, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3590*/                   LDSM.16.MT88.4 R248, [R184+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*35a0*/                   LOP3.LUT P4, RZ, R9, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*35b0*/                   LDSM.16.MT88.4 R244, [R184+0x4100] ;
        /*35c0*/                   LDSM.16.MT88.4 R220, [R188+0x4080] ;
	// Compute QK with tensor cores and update max, scale and exponentials for online softmax.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*35d0*/                   IMAD.MOV.U32 R4, RZ, RZ, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*35e0*/                   LDSM.16.MT88.4 R240, [R188+0x4000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*35f0*/                   IMAD.MOV.U32 R5, RZ, RZ, R16 ;
        /*3600*/                   IMAD.MOV.U32 R6, RZ, RZ, R17.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3610*/                   LDSM.16.MT88.4 R236, [R188+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3620*/                   IMAD.MOV.U32 R7, RZ, RZ, R17 ;
        /*3630*/                   HMMA.16816.F32.BF16 R60, R4.reuse, R112, RZ ;
        /*3640*/                   HMMA.16816.F32.BF16 R120, R4, R92, RZ ;
        /*3650*/                   IMAD.MOV.U32 R128, RZ, RZ, R18.reuse ;
        /*3660*/                   IMAD.MOV.U32 R129, RZ, RZ, R18 ;
        /*3670*/                   HMMA.16816.F32.BF16 R44, R4, R104, RZ ;
        /*3680*/                   IMAD.MOV.U32 R130, RZ, RZ, R19.reuse ;
        /*3690*/                   IMAD.MOV.U32 R131, RZ, RZ, R19 ;
        /*36a0*/                   HMMA.16816.F32.BF16 R4, R4, R76, RZ ;
        /*36b0*/                   IMAD.MOV.U32 R16, RZ, RZ, R18.reuse ;
        /*36c0*/                   IMAD.MOV.U32 R17, RZ, RZ, R18 ;
        /*36d0*/                   HMMA.16816.F32.BF16 R112, R128, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*36e0*/                   LDSM.16.M88.4 R60, [R3] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*36f0*/                   IMAD.MOV.U32 R18, RZ, RZ, R19 ;
        /*3700*/                   HMMA.16816.F32.BF16 R92, R128.reuse, R94, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3710*/                   LDSM.16.M88.4 R120, [R3+0x2000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3720*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3730*/                   LDSM.16.M88.4 R44, [R3+0x1000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3740*/                   HMMA.16816.F32.BF16 R76, R16, R78, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3750*/                   LDSM.16.M88.4 R4, [R3+0x3000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3760*/                   IMAD.MOV.U32 R16, RZ, RZ, R84 ;
        /*3770*/                   IMAD.MOV.U32 R17, RZ, RZ, R84 ;
        /*3780*/                   IMAD.MOV.U32 R18, RZ, RZ, R85.reuse ;
        /*3790*/                   IMAD.MOV.U32 R19, RZ, RZ, R85 ;
        /*37a0*/                   HMMA.16816.F32.BF16 R112, R16.reuse, R60, R112 ;
        /*37b0*/                   HMMA.16816.F32.BF16 R92, R16, R120, R92 ;
        /*37c0*/                   IMAD.MOV.U32 R128, RZ, RZ, R86.reuse ;
        /*37d0*/                   IMAD.MOV.U32 R129, RZ, RZ, R86 ;
        /*37e0*/                   HMMA.16816.F32.BF16 R104, R16, R44, R104 ;
        /*37f0*/                   IMAD.MOV.U32 R130, RZ, RZ, R87.reuse ;
        /*3800*/                   IMAD.MOV.U32 R131, RZ, RZ, R87 ;
        /*3810*/                   HMMA.16816.F32.BF16 R76, R16, R4, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3820*/                   LDSM.16.M88.4 R16, [R180+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3830*/                   IMAD.MOV.U32 R84, RZ, RZ, R86.reuse ;
        /*3840*/                   IMAD.MOV.U32 R85, RZ, RZ, R86 ;
        /*3850*/                   HMMA.16816.F32.BF16 R60, R128, R62, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3860*/                   LDSM.16.M88.4 R112, [R2+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3870*/                   IMAD.MOV.U32 R86, RZ, RZ, R87 ;
        /*3880*/                   HMMA.16816.F32.BF16 R120, R128.reuse, R122, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3890*/                   LDSM.16.M88.4 R92, [R2+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*38a0*/                   HMMA.16816.F32.BF16 R44, R128, R46, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*38b0*/                   LDSM.16.M88.4 R104, [R2+0x1080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*38c0*/                   HMMA.16816.F32.BF16 R4, R84, R6, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*38d0*/                   LDSM.16.M88.4 R76, [R2+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*38e0*/                   IMAD.MOV.U32 R84, RZ, RZ, R16 ;
        /*38f0*/                   IMAD.MOV.U32 R85, RZ, RZ, R16 ;
        /*3900*/                   IMAD.MOV.U32 R86, RZ, RZ, R17.reuse ;
        /*3910*/                   IMAD.MOV.U32 R87, RZ, RZ, R17 ;
        /*3920*/                   HMMA.16816.F32.BF16 R60, R84.reuse, R112, R60 ;
        /*3930*/                   HMMA.16816.F32.BF16 R120, R84, R92, R120 ;
        /*3940*/                   IMAD.MOV.U32 R128, RZ, RZ, R18.reuse ;
        /*3950*/                   IMAD.MOV.U32 R129, RZ, RZ, R18 ;
        /*3960*/                   HMMA.16816.F32.BF16 R44, R84, R104, R44 ;
        /*3970*/                   IMAD.MOV.U32 R130, RZ, RZ, R19.reuse ;
        /*3980*/                   IMAD.MOV.U32 R131, RZ, RZ, R19 ;
        /*3990*/                   HMMA.16816.F32.BF16 R4, R84, R76, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*39a0*/                   LDSM.16.M88.4 R84, [R11+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*39b0*/                   IMAD.MOV.U32 R16, RZ, RZ, R18.reuse ;
        /*39c0*/                   IMAD.MOV.U32 R17, RZ, RZ, R18 ;
        /*39d0*/                   HMMA.16816.F32.BF16 R112, R128, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*39e0*/                   LDSM.16.M88.4 R60, [R3+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*39f0*/                   IMAD.MOV.U32 R18, RZ, RZ, R19 ;
        /*3a00*/                   HMMA.16816.F32.BF16 R92, R128.reuse, R94, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a10*/                   LDSM.16.M88.4 R120, [R3+0x2080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a20*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a30*/                   LDSM.16.M88.4 R44, [R3+0x1080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a40*/                   HMMA.16816.F32.BF16 R76, R16, R78, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a50*/                   LDSM.16.M88.4 R4, [R3+0x3080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a60*/                   IMAD.MOV.U32 R16, RZ, RZ, R84 ;
        /*3a70*/                   IMAD.MOV.U32 R17, RZ, RZ, R84 ;
        /*3a80*/                   IMAD.MOV.U32 R18, RZ, RZ, R85.reuse ;
        /*3a90*/                   IMAD.MOV.U32 R19, RZ, RZ, R85 ;
        /*3aa0*/                   HMMA.16816.F32.BF16 R112, R16.reuse, R60, R112 ;
        /*3ab0*/                   HMMA.16816.F32.BF16 R92, R16, R120, R92 ;
        /*3ac0*/                   IMAD.MOV.U32 R128, RZ, RZ, R86.reuse ;
        /*3ad0*/                   IMAD.MOV.U32 R129, RZ, RZ, R86 ;
        /*3ae0*/                   HMMA.16816.F32.BF16 R104, R16, R44, R104 ;
        /*3af0*/                   IMAD.MOV.U32 R130, RZ, RZ, R87.reuse ;
        /*3b00*/                   IMAD.MOV.U32 R131, RZ, RZ, R87 ;
        /*3b10*/                   HMMA.16816.F32.BF16 R76, R16, R4, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3b20*/                   LDSM.16.M88.4 R16, [R180+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b30*/                   IMAD.MOV.U32 R84, RZ, RZ, R86.reuse ;
        /*3b40*/                   IMAD.MOV.U32 R85, RZ, RZ, R86 ;
        /*3b50*/                   HMMA.16816.F32.BF16 R60, R128, R62, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3b60*/                   LDSM.16.M88.4 R112, [R2+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b70*/                   IMAD.MOV.U32 R86, RZ, RZ, R87 ;
        /*3b80*/                   HMMA.16816.F32.BF16 R120, R128.reuse, R122, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3b90*/                   LDSM.16.M88.4 R92, [R2+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ba0*/                   HMMA.16816.F32.BF16 R44, R128, R46, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3bb0*/                   LDSM.16.M88.4 R104, [R2+0x1100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3bc0*/                   HMMA.16816.F32.BF16 R4, R84, R6, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3bd0*/                   LDSM.16.M88.4 R76, [R2+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3be0*/                   IMAD.MOV.U32 R84, RZ, RZ, R16 ;
        /*3bf0*/                   IMAD.MOV.U32 R85, RZ, RZ, R16 ;
        /*3c00*/                   IMAD.MOV.U32 R86, RZ, RZ, R17.reuse ;
        /*3c10*/                   IMAD.MOV.U32 R87, RZ, RZ, R17 ;
        /*3c20*/                   HMMA.16816.F32.BF16 R60, R84.reuse, R112, R60 ;
        /*3c30*/                   HMMA.16816.F32.BF16 R120, R84, R92, R120 ;
        /*3c40*/                   IMAD.MOV.U32 R128, RZ, RZ, R18.reuse ;
        /*3c50*/                   IMAD.MOV.U32 R129, RZ, RZ, R18 ;
        /*3c60*/                   HMMA.16816.F32.BF16 R44, R84, R104, R44 ;
        /*3c70*/                   IMAD.MOV.U32 R130, RZ, RZ, R19.reuse ;
        /*3c80*/                   IMAD.MOV.U32 R131, RZ, RZ, R19 ;
        /*3c90*/                   HMMA.16816.F32.BF16 R4, R84, R76, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3ca0*/                   LDSM.16.M88.4 R84, [R11+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3cb0*/                   IMAD.MOV.U32 R16, RZ, RZ, R18.reuse ;
        /*3cc0*/                   IMAD.MOV.U32 R17, RZ, RZ, R18 ;
        /*3cd0*/                   HMMA.16816.F32.BF16 R112, R128, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3ce0*/                   LDSM.16.M88.4 R60, [R3+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3cf0*/                   IMAD.MOV.U32 R18, RZ, RZ, R19 ;
        /*3d00*/                   HMMA.16816.F32.BF16 R92, R128.reuse, R94, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d10*/                   LDSM.16.M88.4 R120, [R3+0x2100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d20*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d30*/                   LDSM.16.M88.4 R44, [R3+0x1100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d40*/                   HMMA.16816.F32.BF16 R76, R16, R78, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d50*/                   LDSM.16.M88.4 R16, [R3+0x3100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d60*/                   IMAD.MOV.U32 R4, RZ, RZ, R84 ;
        /*3d70*/                   IMAD.MOV.U32 R5, RZ, RZ, R84 ;
        /*3d80*/                   IMAD.MOV.U32 R6, RZ, RZ, R85.reuse ;
        /*3d90*/                   IMAD.MOV.U32 R7, RZ, RZ, R85 ;
        /*3da0*/                   HMMA.16816.F32.BF16 R112, R4.reuse, R60, R112 ;
        /*3db0*/                   HMMA.16816.F32.BF16 R92, R4, R120, R92 ;
        /*3dc0*/                   IMAD.MOV.U32 R128, RZ, RZ, R86.reuse ;
        /*3dd0*/                   IMAD.MOV.U32 R129, RZ, RZ, R86 ;
        /*3de0*/                   HMMA.16816.F32.BF16 R104, R4, R44, R104 ;
        /*3df0*/                   IMAD.MOV.U32 R130, RZ, RZ, R87.reuse ;
        /*3e00*/                   IMAD.MOV.U32 R131, RZ, RZ, R87 ;
        /*3e10*/                   HMMA.16816.F32.BF16 R76, R4, R16, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3e20*/                   LDSM.16.M88.4 R4, [R180+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e30*/                   IMAD.MOV.U32 R84, RZ, RZ, R86.reuse ;
        /*3e40*/                   IMAD.MOV.U32 R85, RZ, RZ, R86 ;
        /*3e50*/                   HMMA.16816.F32.BF16 R60, R128, R62, R112 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3e60*/                   LDSM.16.M88.4 R112, [R2+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e70*/                   IMAD.MOV.U32 R86, RZ, RZ, R87 ;
        /*3e80*/                   HMMA.16816.F32.BF16 R120, R128.reuse, R122, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3e90*/                   LDSM.16.M88.4 R92, [R2+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ea0*/                   HMMA.16816.F32.BF16 R44, R128, R46, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3eb0*/                   LDSM.16.M88.4 R104, [R2+0x1180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ec0*/                   HMMA.16816.F32.BF16 R16, R84, R18, R76 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3ed0*/                   LDSM.16.M88.4 R84, [R2+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3ee0*/                   IMAD.MOV.U32 R76, RZ, RZ, R4 ;
        /*3ef0*/                   IMAD.MOV.U32 R77, RZ, RZ, R4 ;
        /*3f00*/                   IMAD.MOV.U32 R78, RZ, RZ, R5.reuse ;
        /*3f10*/                   IMAD.MOV.U32 R79, RZ, RZ, R5 ;
        /*3f20*/                   HMMA.16816.F32.BF16 R60, R76.reuse, R112, R60 ;
        /*3f30*/                   HMMA.16816.F32.BF16 R120, R76, R92, R120 ;
        /*3f40*/                   IMAD.MOV.U32 R128, RZ, RZ, R6.reuse ;
        /*3f50*/                   IMAD.MOV.U32 R129, RZ, RZ, R6 ;
        /*3f60*/                   HMMA.16816.F32.BF16 R44, R76, R104, R44 ;
        /*3f70*/                   IMAD.MOV.U32 R130, RZ, RZ, R7.reuse ;
        /*3f80*/                   IMAD.MOV.U32 R131, RZ, RZ, R7 ;
        /*3f90*/                   HMMA.16816.F32.BF16 R16, R76, R84, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3fa0*/                   LDSM.16.M88.4 R76, [R11+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3fb0*/                   HMMA.16816.F32.BF16 R112, R128.reuse, R114, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3fc0*/                   LDSM.16.M88.4 R60, [R3+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3fd0*/                   HMMA.16816.F32.BF16 R92, R128, R94, R120 ;
        /*3fe0*/                   IMAD.MOV.U32 R120, RZ, RZ, R6 ;
        /*3ff0*/                   IMAD.MOV.U32 R121, RZ, RZ, R6 ;
        /*4000*/                   IMAD.MOV.U32 R122, RZ, RZ, R7.reuse ;
        /*4010*/                   IMAD.MOV.U32 R123, RZ, RZ, R7 ;
        /*4020*/                   HMMA.16816.F32.BF16 R104, R128, R106, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4030*/                   LDSM.16.M88.4 R44, [R3+0x1180] ;
        /*4040*/                   LDSM.16.M88.4 R4, [R3+0x2180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4050*/                   HMMA.16816.F32.BF16 R84, R120, R86, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4060*/                   LDSM.16.M88.4 R16, [R3+0x3180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*4070*/                   IMAD.MOV.U32 R120, RZ, RZ, R76 ;
        /*4080*/                   IMAD.MOV.U32 R121, RZ, RZ, R76 ;
        /*4090*/                   IMAD.MOV.U32 R122, RZ, RZ, R77.reuse ;
        /*40a0*/                   IMAD.MOV.U32 R123, RZ, RZ, R77 ;
        /*40b0*/                   HMMA.16816.F32.BF16 R112, R120.reuse, R60, R112 ;
        /*40c0*/                   HMMA.16816.F32.BF16 R104, R120.reuse, R44, R104 ;
        /*40d0*/                   HMMA.16816.F32.BF16 R92, R120.reuse, R4, R92 ;
        /*40e0*/                   HMMA.16816.F32.BF16 R84, R120, R16, R84 ;
        /*40f0*/                   IMAD.MOV.U32 R120, RZ, RZ, R78 ;
        /*4100*/                   IMAD.MOV.U32 R121, RZ, RZ, R78 ;
        /*4110*/                   IMAD.MOV.U32 R122, RZ, RZ, R79.reuse ;
        /*4120*/                   IMAD.MOV.U32 R123, RZ, RZ, R79 ;
        /*4130*/                   HMMA.16816.F32.BF16 R60, R120, R62, R112 ;
        /*4140*/                   IMAD.MOV.U32 R112, RZ, RZ, R78.reuse ;
        /*4150*/                   IMAD.MOV.U32 R113, RZ, RZ, R78.reuse ;
        /*4160*/                   IMAD.MOV.U32 R114, RZ, RZ, R79.reuse ;
        /*4170*/                   IMAD.MOV.U32 R115, RZ, RZ, R79 ;
        /*4180*/                   IMAD.MOV.U32 R76, RZ, RZ, R78.reuse ;
        /*4190*/                   IMAD.MOV.U32 R77, RZ, RZ, R78 ;
        /*41a0*/                   HMMA.16816.F32.BF16 R44, R112, R46, R104 ;
        /*41b0*/                   IMAD.MOV.U32 R104, RZ, RZ, R78.reuse ;
        /*41c0*/                   IMAD.MOV.U32 R105, RZ, RZ, R78 ;
        /*41d0*/                   IMAD.MOV.U32 R78, RZ, RZ, R79.reuse ;
        /*41e0*/                   IMAD.MOV.U32 R106, RZ, RZ, R79.reuse ;
        /*41f0*/                   IMAD.MOV.U32 R107, RZ, RZ, R79 ;
        /*4200*/                   HMMA.16816.F32.BF16 R16, R76, R18, R84 ;
        /*4210*/                   HMMA.16816.F32.BF16 R4, R104, R6, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4220*/                   SHF.R.U32.HI R11, RZ, 0x18, R9.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4230*/                   FMUL R45, R45, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4240*/                   SHF.R.U64 R76, R8, 0x18, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4250*/                   FMUL R60, R60, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4260*/                   LOP3.LUT P0, RZ, R11, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4270*/                   FMUL R61, R61, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4280*/                   LOP3.LUT P6, RZ, R76, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4290*/                   FMUL R44, R44, UR25 ;
        /*42a0*/                   FMUL R62, R62, UR25 ;
        /*42b0*/                   FMUL R63, R63, UR25 ;
        /*42c0*/                   FMUL R16, R16, UR25 ;
        /*42d0*/                   FMUL R11, R17, UR25 ;
        /*42e0*/                   P2R R78, PR, RZ, 0x40 ;
        /*42f0*/                   FMUL R46, R46, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4300*/                   FSEL R45, R45, -1.00000002004087734272e+20, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4310*/                   FMUL R47, R47, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4320*/                   FSEL R17, R16, -1.00000002004087734272e+20, P5 ;
        /*4330*/                   IMAD.MOV.U32 R181, RZ, RZ, R203 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*4340*/                   FMUL R4, R4, UR25 ;
        /*4350*/                   FMUL R5, R5, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4360*/                   FSEL R16, R11, -1.00000002004087734272e+20, P0 ;
        /*4370*/                   IMAD.MOV.U32 R180, RZ, RZ, R202 ;
        /*4380*/                   LOP3.LUT P6, RZ, R9, 0x100, RZ, 0xc0, !PT ;
        /*4390*/                   LDL R104, [R1+0x28] ;
        /*43a0*/                   FSEL R77, R60, -1.00000002004087734272e+20, P1 ;
        /*43b0*/                   FSEL R61, R61, -1.00000002004087734272e+20, P2 ;
        /*43c0*/                   FSEL R79, R44, -1.00000002004087734272e+20, P3 ;
        /*43d0*/                   FSEL R197, R4, -1.00000002004087734272e+20, P4 ;
        /*43e0*/                   FSEL R212, R5, -1.00000002004087734272e+20, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*43f0*/                   FMNMX R9, R17, R16, !PT ;
        /*4400*/                   FMNMX R4, R77, R61, !PT ;
        /*4410*/                   FMNMX R5, R79, R45, !PT ;
        /*4420*/                   FMNMX3 R9, R197, R212, R9, !PT ;
        /*4430*/                   FMNMX3 R5, R4, R5, R9, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*4440*/                   SHFL.BFLY PT, R4, R5, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4450*/                   FMNMX R9, R5, R4, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*4460*/                   SHFL.BFLY PT, R4, R9, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4470*/                   SHF.R.U32.HI R8, RZ, 0x18, R8 ;
        /*4480*/                   P2R R76, PR, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 247
        /*4490*/                   FMNMX3 R4, R10, R9, R4, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*44a0*/                   FADD R45, R45, -R4 ;
        /*44b0*/                   MUFU.EX2 R45, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*44c0*/                   LOP3.LUT P1, RZ, R8, 0x1, RZ, 0xc0, !PT ;
        /*44d0*/                   FSEL R63, R63, -1.00000002004087734272e+20, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*44e0*/                   FSEL R183, R45, RZ, P1 ;
        /*44f0*/                   ISETP.NE.AND P1, PT, R76, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4500*/                   FSEL R5, R62, -1.00000002004087734272e+20, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4510*/                   FADD R63, R63, -R4 ;
        /*4520*/                   FADD R8, R5, -R4 ;
        /*4530*/                   MUFU.EX2 R63, R63 ;
        /*4540*/                   MUFU.EX2 R8, R8 ;
        /*4550*/                   P2R R60, PR, RZ, 0x10 ;
        /*4560*/                   ISETP.NE.AND P4, PT, R78, RZ, PT ;
        /*4570*/                   F2FP.BF16.F32.PACK_AB R11, R63, R8 ;
        /*4580*/                   PRMT R5, R11, 0x7610, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4590*/                   SEL R185, R5, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*45a0*/                   FSEL R5, R46, -1.00000002004087734272e+20, P3 ;
        /*45b0*/                   FSEL R47, R47, -1.00000002004087734272e+20, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*45c0*/                   FADD R5, R5, -R4.reuse ;
        /*45d0*/                   FADD R47, R47, -R4.reuse ;
        /*45e0*/                   FADD R61, R61, -R4.reuse ;
        /*45f0*/                   FADD R77, R77, -R4 ;
        /*4600*/                   MUFU.EX2 R5, R5 ;
        /*4610*/                   MUFU.EX2 R8, R47 ;
        /*4620*/                   MUFU.EX2 R61, R61 ;
        /*4630*/                   MUFU.EX2 R77, R77 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*4640*/                   SHF.R.U32.HI R9, RZ, 0x2, R192 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4650*/                   FADD R79, R79, -R4 ;
        /*4660*/                   F2FP.BF16.F32.PACK_AB R62, R8, R5 ;
        /*4670*/                   PRMT R8, R11, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4680*/                   IMNMX.U32 R11, R9, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*4690*/                   IMAD.U32 R9, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*46a0*/                   FSEL R182, R61, RZ, P2 ;
        /*46b0*/                   SEL R46, R8, RZ, P2 ;
        /*46c0*/                   FSEL R196, R77, RZ, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*46d0*/                   LEA R44, P2, R11, UR19, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*46e0*/                   ISETP.GE.U32.AND P1, PT, R192, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*46f0*/                   MUFU.EX2 R79, R79 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*4700*/                   LEA.HI.X R45, R11, UR20, RZ, 0x2, P2 ;
        /*4710*/                   ISETP.LT.AND P2, PT, R9, UR11, !P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*4720*/                   IMAD.MOV.U32 R8, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4730*/                   PRMT R5, R62, 0x7610, R5 ;
        /*4740*/                   LDL R11, [R1+0x54] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*4750*/                   SEL R187, R5, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*4760*/                   FADD R5, -R4, R10 ;
        /*4770*/                   MUFU.EX2 R5, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4780*/                   PRMT R10, R62, 0x7632, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*4790*/               @P2 LDG.E R8, desc[UR16][R44.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*47a0*/                   FSEL R198, R79, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*47b0*/                   LDSM.16.MT88.4 R76, [R184+0x4180] ;
        /*47c0*/                   LDL R44, [R1+0x34] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*47d0*/                   SEL R10, R10, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*47e0*/                   FMUL R28, R5, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*47f0*/                   F2FP.BF16.F32.PACK_AB R186, R183, R198 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4800*/                   FMUL R29, R5.reuse, R29 ;
	// Compute PV with tensor cores and rescale the accumulated values using the new running maximum.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4810*/                   F2FP.BF16.F32.PACK_AB R184, R182, R196 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4820*/                   FMUL R30, R5, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4830*/                   PRMT R185, R185, 0x5410, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4840*/                   FMUL R31, R5, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4850*/                   PRMT R187, R187, 0x5410, R10 ;
        /*4860*/                   LDL R10, [R1+0x30] ;
        /*4870*/                   HMMA.16816.F32.BF16 R28, R184, R76, R28 ;
        /*4880*/                   LDL R76, [R1+0x2c] ;
        /*4890*/                   ISETP.NE.AND P4, PT, R60, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*48a0*/                   LDSM.16.MT88.4 R60, [R188+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*48b0*/                   FMUL R40, R5.reuse, R40 ;
        /*48c0*/                   FMUL R41, R5.reuse, R41 ;
        /*48d0*/                   FMUL R42, R5.reuse, R42 ;
        /*48e0*/                   FMUL R43, R5.reuse, R43 ;
        /*48f0*/                   FMUL R32, R5.reuse, R32 ;
        /*4900*/                   FMUL R33, R5.reuse, R33 ;
        /*4910*/                   FMUL R34, R5, R34 ;
        /*4920*/                   IMAD.MOV.U32 R131, RZ, RZ, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4930*/                   HMMA.16816.F32.BF16 R40, R184.reuse, R60, R40 ;
        /*4940*/                   IMAD.MOV.U32 R130, RZ, RZ, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4950*/                   FMUL R35, R5.reuse, R35 ;
        /*4960*/                   FMUL R56, R5.reuse, R56 ;
        /*4970*/                   FMUL R57, R5.reuse, R57 ;
        /*4980*/                   FMUL R58, R5.reuse, R58 ;
        /*4990*/                   FMUL R59, R5.reuse, R59 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*49a0*/                   LDSM.16.MT88.4 R92, [R104+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*49b0*/                   HMMA.16816.F32.BF16 R32, R184.reuse, R220, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*49c0*/                   FMUL R168, R5.reuse, R168 ;
        /*49d0*/                   FMUL R169, R5.reuse, R169 ;
        /*49e0*/                   FMUL R170, R5.reuse, R170 ;
        /*49f0*/                   FMUL R171, R5.reuse, R171 ;
        /*4a00*/                   FMUL R140, R5.reuse, R140 ;
        /*4a10*/                   FMUL R141, R5.reuse, R141 ;
        /*4a20*/                   FMUL R142, R5.reuse, R142 ;
        /*4a30*/                   FMUL R143, R5, R143 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4a40*/                   LDSM.16.MT88.4 R224, [R104+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4a50*/                   HMMA.16816.F32.BF16 R168, R184, R200, R168 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4a60*/                   LDSM.16.MT88.4 R60, [R44+0x4180] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*4a70*/                   LOP3.LUT R11, R11, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4a80*/                   LDSM.16.MT88.4 R188, [R44+0x4000] ;
        /*4a90*/                   LDSM.16.MT88.4 R208, [R44+0x4080] ;
        /*4aa0*/                   LDSM.16.MT88.4 R232, [R44+0x4100] ;
        /*4ab0*/                   LDSM.16.MT88.4 R44, [R10+0x4000] ;
        /*4ac0*/                   LDSM.16.MT88.4 R200, [R10+0x4080] ;
        /*4ad0*/                   LDSM.16.MT88.4 R216, [R10+0x4100] ;
        /*4ae0*/                   LDSM.16.MT88.4 R84, [R10+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4af0*/                   FMUL R20, R5.reuse, R20 ;
        /*4b00*/                   FMUL R21, R5.reuse, R21 ;
        /*4b10*/                   FMUL R22, R5.reuse, R22 ;
        /*4b20*/                   FMUL R23, R5.reuse, R23 ;
        /*4b30*/                   FMUL R148, R5.reuse, R148 ;
        /*4b40*/                   FMUL R149, R5.reuse, R149 ;
        /*4b50*/                   FMUL R150, R5.reuse, R150 ;
        /*4b60*/                   FMUL R151, R5.reuse, R151 ;
        /*4b70*/                   FMUL R144, R5.reuse, R144 ;
        /*4b80*/                   FMUL R145, R5.reuse, R145 ;
        /*4b90*/                   FMUL R146, R5, R146 ;
        /*4ba0*/                   IMAD.MOV.U32 R199, RZ, RZ, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4bb0*/                   HMMA.16816.F32.BF16 R56, R184, R60, R56 ;
        /*4bc0*/                   IMAD.MOV.U32 R220, RZ, RZ, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4bd0*/                   FMUL R147, R5, R147 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4be0*/                   LDSM.16.MT88.4 R60, [R76+0x4000] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*4bf0*/                   IMAD R10, R8, 0x4, R11 ;
        /*4c00*/                   LDL R11, [R1+0x24] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4c10*/                   FMUL R52, R5.reuse, R52 ;
        /*4c20*/                   FMUL R53, R5.reuse, R53 ;
        /*4c30*/                   FMUL R54, R5.reuse, R54 ;
        /*4c40*/                   FMUL R55, R5.reuse, R55 ;
        /*4c50*/                   FMUL R72, R5.reuse, R72 ;
        /*4c60*/                   FMUL R73, R5.reuse, R73 ;
        /*4c70*/                   FMUL R74, R5.reuse, R74 ;
        /*4c80*/                   FMUL R75, R5, R75 ;
        /*4c90*/                   IMAD.MOV.U32 R129, RZ, RZ, R78 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4ca0*/                   LDSM.16.MT88.4 R204, [R76+0x4100] ;
        /*4cb0*/                   IMAD.MOV.U32 R128, RZ, RZ, R79 ;
        /*4cc0*/                   LDSM.16.MT88.4 R228, [R76+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4cd0*/                   HMMA.16816.F32.BF16 R140, R184.reuse, R60, R140 ;
        /*4ce0*/                   LDL R60, [R1+0x20] ;
        /*4cf0*/                   HMMA.16816.F32.BF16 R20, R184, R248, R20 ;
        /*4d00*/                   IMAD.MOV.U32 R249, RZ, RZ, R192 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4d10*/                   LDSM.16.MT88.4 R192, [R76+0x4080] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*4d20*/                   IADD3 R8, PT, PT, R249.reuse, -UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4d30*/                   LDSM.16.MT88.4 R76, [R104+0x4000] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*4d40*/               @P1 IADD3 R10, PT, PT, R249, UR12, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*4d50*/                   ISETP.GE.AND P2, PT, R8, UR10, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4d60*/                   IMNMX R10, R10, -0x1, !PT ;
        /*4d70*/                   HMMA.16816.F32.BF16 R148, R184, R188, R148 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*4d80*/               @P1 SEL R10, R10, 0xffffffff, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4d90*/                   IMNMX R188, RZ, R10, !PT ;
        /*4da0*/                   HMMA.16816.F32.BF16 R144, R184, R44, R144 ;
        /*4db0*/                   PLOP3.LUT P1, PT, PT, PT, UP0, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*4dc0*/                   IMAD.HI.U32 R45, R188, -0xf0f0f0f, RZ ;
        /*4dd0*/                   ISETP.LT.U32.AND P1, PT, R10, 0x100100, P1 ;
        /*4de0*/                   SHF.R.U32.HI R45, RZ, 0xa, R45 ;
        /*4df0*/                   ISETP.LT.AND P2, PT, R9, UR11, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4e00*/                   IMNMX.U32 R10, R45, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4e10*/                   IMAD.MOV.U32 R44, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*4e20*/                   LEA R8, P3, R10.reuse, UR15, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4e30*/                   HMMA.16816.F32.BF16 R52, R184.reuse, R232, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*4e40*/                   LEA.HI.X R9, R10, UR18, RZ, 0x2, P3 ;
        /*4e50*/                   IMAD.MOV.U32 R233, RZ, RZ, R86 ;
        /*4e60*/                   IMAD.MOV.U32 R232, RZ, RZ, R87 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4e70*/                   HMMA.16816.F32.BF16 R72, R184, R84, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4e80*/                   LDSM.16.MT88.4 R84, [R104+0x4080] ;
        /*4e90*/                   IMAD.MOV.U32 R248, RZ, RZ, R212 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4ea0*/               @P2 LDG.E R44, desc[UR16][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4eb0*/                   FMUL R64, R5.reuse, R64 ;
        /*4ec0*/                   FMUL R65, R5.reuse, R65 ;
        /*4ed0*/                   FMUL R66, R5.reuse, R66 ;
        /*4ee0*/                   FMUL R67, R5.reuse, R67 ;
        /*4ef0*/                   FMUL R24, R5.reuse, R24 ;
        /*4f00*/                   FMUL R25, R5.reuse, R25 ;
        /*4f10*/                   FMUL R26, R5.reuse, R26 ;
        /*4f20*/                   FMUL R27, R5.reuse, R27 ;
        /*4f30*/                   FMUL R152, R5.reuse, R152 ;
        /*4f40*/                   FMUL R153, R5.reuse, R153 ;
        /*4f50*/                   FMUL R154, R5.reuse, R154 ;
        /*4f60*/                   FMUL R155, R5.reuse, R155 ;
        /*4f70*/                   FMUL R36, R5.reuse, R36 ;
        /*4f80*/                   FMUL R37, R5.reuse, R37 ;
        /*4f90*/                   FMUL R38, R5.reuse, R38 ;
        /*4fa0*/                   FMUL R39, R5.reuse, R39 ;
        /*4fb0*/                   FMUL R48, R5.reuse, R48 ;
        /*4fc0*/                   FMUL R49, R5.reuse, R49 ;
        /*4fd0*/                   FMUL R50, R5.reuse, R50 ;
        /*4fe0*/                   FMUL R51, R5, R51 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4ff0*/                   HMMA.16816.F32.BF16 R64, R184, R200, R64 ;
        /*5000*/                   IMAD.MOV.U32 R200, RZ, RZ, R248 ;
        /*5010*/                   IMAD.MOV.U32 R221, RZ, RZ, R197 ;
        /*5020*/                   IMAD.MOV.U32 R248, RZ, RZ, R182 ;
        /*5030*/                   IMAD.MOV.U32 R201, RZ, RZ, R180 ;
        /*5040*/                   HMMA.16816.F32.BF16 R24, R184, R244, R24 ;
        /*5050*/                   IMAD.MOV.U32 R244, RZ, RZ, R196 ;
        /*5060*/                   IMAD.MOV.U32 R245, RZ, RZ, R183 ;
        /*5070*/                   IMAD.MOV.U32 R189, RZ, RZ, R131 ;
        /*5080*/                   HMMA.16816.F32.BF16 R152, R184, R240, R152 ;
        /*5090*/                   IMAD.MOV.U32 R241, RZ, RZ, R198 ;
        /*50a0*/                   IMAD.MOV.U32 R240, RZ, RZ, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*50b0*/                   FMUL R160, R5, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*50c0*/                   HMMA.16816.F32.BF16 R36, R184, R236, R36 ;
        /*50d0*/                   IMAD.MOV.U32 R236, RZ, RZ, R130 ;
        /*50e0*/                   IMAD.MOV.U32 R237, RZ, RZ, R129 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*50f0*/                   FMUL R161, R5, R161 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5100*/                   HMMA.16816.F32.BF16 R48, R184, R208, R48 ;
        /*5110*/                   IMAD.MOV.U32 R209, RZ, RZ, R199 ;
        /*5120*/                   IMAD.MOV.U32 R208, RZ, RZ, R181 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5130*/                   FMUL R162, R5.reuse, R162 ;
        /*5140*/                   FMUL R163, R5, R163 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*5150*/                   FMUL R6, R6, UR25 ;
        /*5160*/                   FMUL R18, R18, UR25 ;
        /*5170*/                   FMUL R7, R7, UR25 ;
        /*5180*/                   FMUL R19, R19, UR25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*5190*/                   FSEL R61, R18, -1.00000002004087734272e+20, P5 ;
        /*51a0*/                   FSEL R7, R7, -1.00000002004087734272e+20, P6 ;
        /*51b0*/                   FSEL R19, R19, -1.00000002004087734272e+20, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*51c0*/                   FADD R61, R61, -R4.reuse ;
        /*51d0*/                   FADD R7, R7, -R4.reuse ;
        /*51e0*/                   FADD R19, R19, -R4.reuse ;
        /*51f0*/                   MUFU.EX2 R61, R61 ;
        /*5200*/                   FADD R221, R221, -R4.reuse ;
        /*5210*/                   FADD R16, R16, -R4.reuse ;
        /*5220*/                   MUFU.EX2 R18, R19 ;
        /*5230*/                   FADD R17, R17, -R4 ;
        /*5240*/                   MUFU.EX2 R221, R221 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5250*/                   FMUL R68, R5.reuse, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*5260*/                   MUFU.EX2 R16, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5270*/                   FMUL R69, R5.reuse, R69 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*5280*/                   MUFU.EX2 R17, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5290*/                   FMUL R70, R5.reuse, R70 ;
        /*52a0*/                   FMUL R71, R5.reuse, R71 ;
        /*52b0*/                   FMUL R80, R5.reuse, R80 ;
        /*52c0*/                   FMUL R81, R5.reuse, R81 ;
        /*52d0*/                   FMUL R82, R5.reuse, R82 ;
        /*52e0*/                   FMUL R83, R5.reuse, R83 ;
        /*52f0*/                   FMUL R88, R5.reuse, R88 ;
        /*5300*/                   FMUL R89, R5.reuse, R89 ;
        /*5310*/                   FMUL R90, R5.reuse, R90 ;
        /*5320*/                   FMUL R91, R5.reuse, R91 ;
        /*5330*/                   FMUL R96, R5.reuse, R96 ;
        /*5340*/                   FMUL R97, R5.reuse, R97 ;
        /*5350*/                   FMUL R98, R5.reuse, R98 ;
        /*5360*/                   FMUL R99, R5.reuse, R99 ;
        /*5370*/                   FMUL R136, R5.reuse, R136 ;
        /*5380*/                   FMUL R137, R5.reuse, R137 ;
        /*5390*/                   FMUL R138, R5.reuse, R138 ;
        /*53a0*/                   FMUL R139, R5.reuse, R139 ;
        /*53b0*/                   FMUL R100, R5.reuse, R100 ;
        /*53c0*/                   FMUL R101, R5.reuse, R101 ;
        /*53d0*/                   FMUL R102, R5.reuse, R102 ;
        /*53e0*/                   FMUL R103, R5.reuse, R103 ;
        /*53f0*/                   FMUL R108, R5.reuse, R108 ;
        /*5400*/                   FMUL R109, R5.reuse, R109 ;
        /*5410*/                   FMUL R110, R5.reuse, R110 ;
        /*5420*/                   FMUL R111, R5.reuse, R111 ;
        /*5430*/                   FMUL R116, R5.reuse, R116 ;
        /*5440*/                   FMUL R117, R5.reuse, R117 ;
        /*5450*/                   FMUL R118, R5.reuse, R118 ;
        /*5460*/                   FMUL R119, R5.reuse, R119 ;
        /*5470*/                   FMUL R132, R5.reuse, R132 ;
        /*5480*/                   FMUL R133, R5.reuse, R133 ;
        /*5490*/                   FMUL R134, R5.reuse, R134 ;
        /*54a0*/                   FMUL R135, R5.reuse, R135 ;
        /*54b0*/                   FMUL R172, R5.reuse, R172 ;
        /*54c0*/                   FMUL R173, R5.reuse, R173 ;
        /*54d0*/                   FMUL R174, R5.reuse, R174 ;
        /*54e0*/                   FMUL R175, R5.reuse, R175 ;
        /*54f0*/                   FMUL R176, R5.reuse, R176 ;
        /*5500*/                   FMUL R177, R5.reuse, R177 ;
        /*5510*/                   FMUL R178, R5.reuse, R178 ;
        /*5520*/                   FMUL R179, R5.reuse, R179 ;
        /*5530*/                   FMUL R124, R5.reuse, R124 ;
        /*5540*/                   FMUL R125, R5.reuse, R125 ;
        /*5550*/                   FMUL R126, R5.reuse, R126 ;
        /*5560*/                   FMUL R127, R5.reuse, R127 ;
        /*5570*/                   FMUL R12, R5.reuse, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5580*/                   LDSM.16.MT88.4 R104, [R11+0x4000] ;
        /*5590*/                   LDSM.16.MT88.4 R112, [R11+0x4080] ;
        /*55a0*/                   LDSM.16.MT88.4 R120, [R11+0x4100] ;
        /*55b0*/                   LDSM.16.MT88.4 R212, [R11+0x4180] ;
        /*55c0*/                   LDSM.16.MT88.4 R8, [R60+0x4100] ;
        /*55d0*/                   LDSM.16.MT88.4 R180, [R60+0x4000] ;
        /*55e0*/                   LDSM.16.MT88.4 R128, [R60+0x4080] ;
        /*55f0*/                   LDSM.16.MT88.4 R196, [R60+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*5600*/                   FMUL R13, R5.reuse, R13 ;
        /*5610*/                   FMUL R14, R5.reuse, R14 ;
        /*5620*/                   FMUL R15, R5.reuse, R15 ;
        /*5630*/                   FMUL R156, R5, R156 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5640*/                   HMMA.16816.F32.BF16 R160, R184, R8, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*5650*/                   FSEL R9, R6, -1.00000002004087734272e+20, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*5660*/                   FADD R9, R9, -R4.reuse ;
        /*5670*/                   MUFU.EX2 R8, R7 ;
        /*5680*/                   FADD R6, R200, -R4 ;
        /*5690*/                   MUFU.EX2 R9, R9 ;
        /*56a0*/                   MUFU.EX2 R6, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*56b0*/                   FMUL R157, R5.reuse, R157 ;
        /*56c0*/                   FMUL R158, R5.reuse, R158 ;
        /*56d0*/                   FMUL R159, R5.reuse, R159 ;
        /*56e0*/                   FMUL R164, R5.reuse, R164 ;
        /*56f0*/                   FMUL R165, R5.reuse, R165 ;
        /*5700*/                   FMUL R166, R5.reuse, R166 ;
        /*5710*/                   FMUL R167, R5, R167 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*5720*/                   F2FP.BF16.F32.PACK_AB R8, R8, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*5730*/                   F2FP.BF16.F32.PACK_AB R9, R18, R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5740*/                   HMMA.16816.F32.BF16 R68, R184, R216, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*5750*/                   PRMT R7, R8.reuse, 0x7610, R7 ;
        /*5760*/                   PRMT R8, R8, 0x7632, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*5770*/                   PRMT R18, R9, 0x7632, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5780*/                   HMMA.16816.F32.BF16 R80, R184, R192, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*5790*/                   FSEL R221, R221, RZ, P4 ;
        /*57a0*/                   SEL R7, R7, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*57b0*/                   HMMA.16816.F32.BF16 R88, R184, R204, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*57c0*/                   SEL R8, R8, RZ, P6 ;
        /*57d0*/                   SEL R9, R9, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*57e0*/                   HMMA.16816.F32.BF16 R96, R184.reuse, R228, R96 ;
        /*57f0*/                   LDL R229, [R1+0x10] ;
        /*5800*/                   LDL R228, [R1+0xc] ;
        /*5810*/                   HMMA.16816.F32.BF16 R136, R184.reuse, R76, R136 ;
        /*5820*/                   HMMA.16816.F32.BF16 R100, R184.reuse, R84, R100 ;
        /*5830*/                   HMMA.16816.F32.BF16 R108, R184.reuse, R92, R108 ;
        /*5840*/                   HMMA.16816.F32.BF16 R116, R184, R224, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5850*/                   S2UR UR9, SR_CgaCtaId ;
        /*5860*/                   LDL R225, [R1+0x8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*5870*/                   IMAD R188, R45, -0x440, R188 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5880*/                   UMOV UR8, 0x400 ;
        /*5890*/                   LDL R224, [R1+0x4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*58a0*/                   HMMA.16816.F32.BF16 R132, R184.reuse, R104, R132 ;
        /*58b0*/                   HMMA.16816.F32.BF16 R172, R184.reuse, R112, R172 ;
        /*58c0*/                   HMMA.16816.F32.BF16 R176, R184.reuse, R120, R176 ;
        /*58d0*/                   HMMA.16816.F32.BF16 R124, R184, R212, R124 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*58e0*/                   FSEL R213, R16, RZ, P0 ;
        /*58f0*/                   FSEL R212, R17, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5900*/                   HMMA.16816.F32.BF16 R12, R184.reuse, R180, R12 ;
        /*5910*/                   HMMA.16816.F32.BF16 R156, R184.reuse, R128, R156 ;
        /*5920*/                   HMMA.16816.F32.BF16 R164, R184, R196, R164 ;
        /*5930*/                   IMAD.MOV.U32 R187, RZ, RZ, R208 ;
        /*5940*/                   IMAD.MOV.U32 R208, RZ, RZ, R220 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*5950*/                   FSEL R220, R6, RZ, P6 ;
        /*5960*/                   SEL R6, R18, RZ, P0 ;
        /*5970*/                   IMAD.MOV.U32 R186, RZ, RZ, R201 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*5980*/                   F2FP.BF16.F32.PACK_AB R18, R213, R212 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5990*/                   F2FP.BF16.F32.PACK_AB R16, R220, R221 ;
        /*59a0*/                   PRMT R17, R7, 0x5410, R8 ;
        /*59b0*/                   PRMT R19, R9, 0x5410, R6 ;
        /*59c0*/                   HMMA.16816.F32.BF16 R168, R16, R186, R168 ;
        /*59d0*/                   IMAD.MOV.U32 R186, RZ, RZ, R233 ;
        /*59e0*/                   LDL R233, [R1+0x50] ;
        /*59f0*/                   IMAD.MOV.U32 R187, RZ, RZ, R232 ;
        /*5a00*/                   LDL R232, [R1+0x4c] ;
        /*5a10*/                   HMMA.16816.F32.BF16 R96, R16, R230, R96 ;
        /*5a20*/                   LDL R231, [R1+0x18] ;
        /*5a30*/                   LDL R230, [R1+0x14] ;
        /*5a40*/                   IMNMX R7, RZ, R44, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*5a50*/                   ISETP.GE.AND P0, PT, R44, UR28, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*5a60*/                   IMAD R6, R188, UR31, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5a70*/                   IMAD.WIDE.U32 R8, R7.reuse, UR30, RZ ;
        /*5a80*/                   ISETP.GT.AND P0, PT, R44, -0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5a90*/                   HMMA.16816.F32.BF16 R144, R16, R46, R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*5aa0*/                   IMAD R45, R7, UR26, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*5ab0*/                   PLOP3.LUT P0, PT, P0, P1, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5ac0*/                   IMAD.SHL.U32 R9, R6, 0x2, RZ ;
        /*5ad0*/                   LEA R46, P2, R8, UR32, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5ae0*/                   ULEA UR8, UR9, UR8, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5af0*/                   IMAD.HI R44, R6, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5b00*/                   SEL R6, RZ, 0x1, !P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5b10*/                   LEA.HI.X R45, R8, UR33, R45, 0x1, P2 ;
        /*5b20*/                   IADD3 R8, P1, P2, R9, UR23, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5b30*/                   HMMA.16816.F32.BF16 R140, R16, R62, R140 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5b40*/                   IADD3.X R9, PT, PT, R44, UR7, R45, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5b50*/                   HMMA.16816.F32.BF16 R136, R16.reuse, R78, R136 ;
        /*5b60*/                   HMMA.16816.F32.BF16 R32, R16.reuse, R222, R32 ;
        /*5b70*/                   LDL R223, [R1] ;
        /*5b80*/                   HMMA.16816.F32.BF16 R100, R16.reuse, R86, R100 ;
        /*5b90*/                   HMMA.16816.F32.BF16 R108, R16, R94, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*5ba0*/                   IMAD R188, R188, UR36, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5bb0*/                   HMMA.16816.F32.BF16 R160, R16, R10, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*5bc0*/                   IMAD.U32 R10, RZ, RZ, UR5 ;
        /*5bd0*/                   ISETP.GE.AND P2, PT, R10, UR11, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*5be0*/                   IMAD.SHL.U32 R196, R188.reuse, 0x2, RZ ;
        /*5bf0*/                   IMAD.HI R188, R188, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*5c00*/                   HMMA.16816.F32.BF16 R64, R16.reuse, R202, R64 ;
        /*5c10*/                   HMMA.16816.F32.BF16 R132, R16, R106, R132 ;
        /*5c20*/                   IMAD.MOV.U32 R106, RZ, RZ, R208 ;
        /*5c30*/                   IMAD.MOV.U32 R107, RZ, RZ, R209 ;
        /*5c40*/                   HMMA.16816.F32.BF16 R12, R16, R182, R12 ;
        /*5c50*/                   IMAD.MOV.U32 R182, RZ, RZ, R189 ;
        /*5c60*/                   IMAD.MOV.U32 R183, RZ, RZ, R236 ;
        /*5c70*/                   HMMA.16816.F32.BF16 R48, R16, R210, R48 ;
        /*5c80*/                   IMAD.MOV.U32 R210, RZ, RZ, R237 ;
        /*5c90*/                   IMAD.MOV.U32 R211, RZ, RZ, R240 ;
        /*5ca0*/                   HMMA.16816.F32.BF16 R148, R16.reuse, R190, R148 ;
        /*5cb0*/                   HMMA.16816.F32.BF16 R80, R16.reuse, R194, R80 ;
        /*5cc0*/                   HMMA.16816.F32.BF16 R172, R16.reuse, R114, R172 ;
        /*5cd0*/                   HMMA.16816.F32.BF16 R156, R16.reuse, R130, R156 ;
        /*5ce0*/                   HMMA.16816.F32.BF16 R68, R16.reuse, R218, R68 ;
        /*5cf0*/                   HMMA.16816.F32.BF16 R88, R16.reuse, R206, R88 ;
        /*5d00*/                   HMMA.16816.F32.BF16 R176, R16.reuse, R122, R176 ;
        /*5d10*/                   HMMA.16816.F32.BF16 R28, R16.reuse, R210, R28 ;
        /*5d20*/                   HMMA.16816.F32.BF16 R40, R16.reuse, R182, R40 ;
        /*5d30*/                   HMMA.16816.F32.BF16 R56, R16.reuse, R106, R56 ;
        /*5d40*/                   HMMA.16816.F32.BF16 R72, R16, R186, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5d50*/                   STS.U8 [R233+0x9000], R6 ;
        /*5d60*/                   NOP ;
        /*5d70*/                   LDS.128 R44, [UR8+0x9000] ;
        /*5d80*/                   LDS.128 R60, [UR8+0x9010] ;
        /*5d90*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*5da0*/                   STS.64 [R232+0x9000], R8 ;
        /*5db0*/                   NOP ;
        /*5dc0*/                   LDS.128 R76, [UR8+0x9000] ;
        /*5dd0*/                   LDS.128 R84, [UR8+0x9040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*5de0*/                   IMAD.WIDE.U32 R8, R7.reuse, UR29, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5df0*/                   LOP3.LUT P3, RZ, R46, 0x1, RZ, 0xc0, !PT ;
        /*5e00*/                   LDS.128 R200, [UR8+0x90c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*5e10*/                   IMAD R95, R7, UR27, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*5e20*/                   LEA R197, P1, R8, UR34, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5e30*/                   LDS.128 R104, [UR8+0x9020] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*5e40*/                   LEA.HI.X R95, R8, UR35, R95, 0x1, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5e50*/                   LOP3.LUT P1, RZ, R44, 0x1, RZ, 0xc0, !PT ;
        /*5e60*/                   LDS.128 R8, [UR8+0x9080] ;
        /*5e70*/                   SEL R92, RZ, 0x10, !P1 ;
        /*5e80*/                   LDS.128 R112, [UR8+0x9030] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*5e90*/                   IADD3 R196, P4, P5, R196, UR24, R197 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5ea0*/                   SEL R92, R92, RZ, !P2 ;
        /*5eb0*/                   LDS.128 R120, [UR8+0x9050] ;
        /*5ec0*/                   SEL R93, RZ, 0x10, !P3 ;
        /*5ed0*/                   ISETP.NE.U32.AND P3, PT, R92, RZ, PT ;
        /*5ee0*/                   LDS.128 R128, [UR8+0x9060] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*5ef0*/                   IADD3.X R197, PT, PT, R188, UR14, R95, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5f00*/                   SEL R93, R93, RZ, !P2 ;
        /*5f10*/                   LDS.128 R180, [UR8+0x9070] ;
        /*5f20*/                   LDS.128 R184, [UR8+0x9090] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5f30*/                   IADD3 R76, P4, PT, R76, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5f40*/                   LDS.128 R188, [UR8+0x90a0] ;
        /*5f50*/                   ISETP.NE.U32.AND P1, PT, R93, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*5f60*/                   IMAD.X R77, RZ, RZ, R77, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5f70*/                   LDS.128 R92, [UR8+0x9010] ;
        /*5f80*/                   LDS.128 R192, [UR8+0x90b0] ;
        /*5f90*/                   LDS.128 R204, [UR8+0x90d0] ;
        /*5fa0*/                   LDS.128 R208, [UR8+0x90e0] ;
        /*5fb0*/                   LDS.128 R216, [UR8+0x90f0] ;
        /*5fc0*/              @!PT LDS RZ, [RZ] ;
        /*5fd0*/              @!PT LDS RZ, [RZ] ;
        /*5fe0*/              @!PT LDS RZ, [RZ] ;
        /*5ff0*/                   LDGSTS.E.BYPASS.128 [R231], desc[UR16][R76.64], P3 ;
        /*6000*/                   LOP3.LUT P3, RZ, R60, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6010*/                   IADD3 R84, P5, PT, R84, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6020*/                   SEL R222, RZ, 0x10, !P3 ;
        /*6030*/                   SEL R222, R222, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6040*/                   IMAD.X R85, RZ, RZ, R85, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6050*/                   ISETP.NE.U32.AND P3, PT, R222, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6060*/                   IADD3 R8, P4, PT, R8, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6070*/                   LDGSTS.E.BYPASS.128 [R231+0x1000], desc[UR16][R84.64], P1 ;
        /*6080*/                   LOP3.LUT P1, RZ, R62, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6090*/                   IMAD.X R9, RZ, RZ, R9, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*60a0*/                   SEL R222, RZ, 0x10, !P1 ;
        /*60b0*/                   SEL R222, R222, RZ, !P2 ;
        /*60c0*/                   LDGSTS.E.BYPASS.128 [R231+0x2000], desc[UR16][R8.64], P3 ;
        /*60d0*/                   SHF.R.U32.HI R76, RZ, 0x8, R44 ;
        /*60e0*/                   ISETP.NE.U32.AND P3, PT, R222, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*60f0*/                   IADD3 R8, P1, PT, R200, R0, RZ ;
        /*6100*/                   IMAD.X R9, RZ, RZ, R201, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6110*/                   LOP3.LUT P1, RZ, R76, 0x1, RZ, 0xc0, !PT ;
        /*6120*/                   SEL R76, RZ, 0x10, !P1 ;
        /*6130*/                   LDGSTS.E.BYPASS.128 [R231+0x3000], desc[UR16][R8.64], P3 ;
        /*6140*/                   SEL R76, R76, RZ, !P2 ;
        /*6150*/                   ISETP.NE.U32.AND P3, PT, R76, RZ, PT ;
        /*6160*/                   SHF.R.U32.HI R76, RZ, 0x8, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6170*/                   IADD3 R8, P1, PT, R78, R0, RZ ;
        /*6180*/                   IMAD.X R9, RZ, RZ, R79, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6190*/                   LOP3.LUT P1, RZ, R76, 0x1, RZ, 0xc0, !PT ;
        /*61a0*/                   SEL R76, RZ, 0x10, !P1 ;
        /*61b0*/                   LDGSTS.E.BYPASS.128 [R230], desc[UR16][R8.64], P3 ;
        /*61c0*/                   SEL R76, R76, RZ, !P2 ;
        /*61d0*/                   ISETP.NE.U32.AND P3, PT, R76, RZ, PT ;
        /*61e0*/                   SHF.R.U32.HI R76, RZ, 0x8, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*61f0*/                   IADD3 R8, P1, PT, R86, R0, RZ ;
        /*6200*/                   IMAD.X R9, RZ, RZ, R87, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6210*/                   LOP3.LUT P1, RZ, R76, 0x1, RZ, 0xc0, !PT ;
        /*6220*/                   SEL R76, RZ, 0x10, !P1 ;
        /*6230*/                   LDGSTS.E.BYPASS.128 [R230+0x1000], desc[UR16][R8.64], P3 ;
        /*6240*/                   SEL R76, R76, RZ, !P2 ;
        /*6250*/                   ISETP.NE.U32.AND P3, PT, R76, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6260*/                   IADD3 R8, P1, PT, R10, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6270*/                   SHF.R.U32.HI R10, RZ, 0x8, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6280*/                   IMAD.X R9, RZ, RZ, R11, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6290*/                   LOP3.LUT P1, RZ, R10, 0x1, RZ, 0xc0, !PT ;
        /*62a0*/                   SEL R10, RZ, 0x10, !P1 ;
        /*62b0*/                   LDGSTS.E.BYPASS.128 [R230+0x2000], desc[UR16][R8.64], P3 ;
        /*62c0*/                   SEL R10, R10, RZ, !P2 ;
        /*62d0*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*62e0*/                   SHF.R.U32.HI R10, RZ, 0x10, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*62f0*/                   IADD3 R8, P1, PT, R202, R0, RZ ;
        /*6300*/                   IMAD.X R9, RZ, RZ, R203, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6310*/                   LOP3.LUT P1, RZ, R10, 0x1, RZ, 0xc0, !PT ;
        /*6320*/                   SEL R10, RZ, 0x10, !P1 ;
        /*6330*/                   LDGSTS.E.BYPASS.128 [R230+0x3000], desc[UR16][R8.64], P3 ;
        /*6340*/                   SEL R10, R10, RZ, !P2 ;
        /*6350*/                   ISETP.NE.U32.AND P3, PT, R10, RZ, PT ;
        /*6360*/                   SHF.R.U32.HI R10, RZ, 0x10, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6370*/                   IADD3 R8, P1, PT, R92, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6380*/                   SHF.R.U32.HI R11, RZ, 0x10, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6390*/                   IMAD.X R9, RZ, RZ, R93, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*63a0*/                   LOP3.LUT P1, RZ, R10, 0x1, RZ, 0xc0, !PT ;
        /*63b0*/                   LOP3.LUT P4, RZ, R11, 0x1, RZ, 0xc0, !PT ;
        /*63c0*/                   SEL R10, RZ, 0x10, !P1 ;
        /*63d0*/                   LDGSTS.E.BYPASS.128 [R229], desc[UR16][R8.64], P3 ;
        /*63e0*/                   SEL R11, RZ, 0x10, !P4 ;
        /*63f0*/                   SEL R10, R10, RZ, !P2 ;
        /*6400*/                   SEL R11, R11, RZ, !P2 ;
        /*6410*/                   ISETP.NE.U32.AND P1, PT, R10, RZ, PT ;
        /*6420*/                   ISETP.NE.U32.AND P5, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6430*/                   IADD3 R8, P4, PT, R120, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6440*/                   SHF.R.U32.HI R11, RZ, 0x10, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6450*/                   IADD3 R10, P6, PT, R184, R0, RZ ;
        /*6460*/                   IMAD.X R9, RZ, RZ, R121, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6470*/                   LOP3.LUT P4, RZ, R11, 0x1, RZ, 0xc0, !PT ;
        /*6480*/                   SHF.R.U32.HI R44, RZ, 0x18, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6490*/                   IMAD.X R11, RZ, RZ, R185, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*64a0*/                   SEL R76, RZ, 0x10, !P4 ;
        /*64b0*/                   LDGSTS.E.BYPASS.128 [R229+0x1000], desc[UR16][R8.64], P1 ;
        /*64c0*/                   LOP3.LUT P1, RZ, R44, 0x1, RZ, 0xc0, !PT ;
        /*64d0*/                   SEL R76, R76, RZ, !P2 ;
        /*64e0*/                   LDGSTS.E.BYPASS.128 [R229+0x2000], desc[UR16][R10.64], P5 ;
        /*64f0*/                   LOP3.LUT P3, RZ, R45, 0x1, RZ, 0xc0, !PT ;
        /*6500*/                   SHF.R.U32.HI R84, RZ, 0x8, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6510*/                   IADD3 R8, P6, PT, R204, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6520*/                   SHF.R.U32.HI R78, RZ, 0x18, R45.reuse ;
        /*6530*/                   SHF.R.U32.HI R79, RZ, 0x10, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6540*/                   IMAD.X R9, RZ, RZ, R205, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6550*/                   SEL R77, RZ, 0x10, !P1 ;
        /*6560*/                   SHF.R.U32.HI R45, RZ, 0x18, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6570*/                   IADD3 R44, P6, PT, R94, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6580*/                   ISETP.NE.U32.AND P1, PT, R76, RZ, PT ;
        /*6590*/                   LOP3.LUT P4, RZ, R45, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*65a0*/                   IMAD.X R45, RZ, RZ, R95, P6 ;
        /*65b0*/                   IADD3 R10, P6, PT, R122, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*65c0*/                   SHF.R.U32.HI R46, RZ, 0x18, R60 ;
        /*65d0*/                   SEL R77, R77, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*65e0*/                   IADD3 R76, P5, PT, R186, R0, RZ ;
        /*65f0*/                   IMAD.X R11, RZ, RZ, R123, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6600*/                   SEL R60, RZ, 0x10, !P4 ;
        /*6610*/                   LDGSTS.E.BYPASS.128 [R229+0x3000], desc[UR16][R8.64], P1 ;
        /*6620*/                   ISETP.NE.U32.AND P4, PT, R77, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6630*/                   IMAD.X R77, RZ, RZ, R187, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6640*/                   LOP3.LUT P6, RZ, R46, 0x1, RZ, 0xc0, !PT ;
        /*6650*/                   SHF.R.U32.HI R46, RZ, 0x18, R62 ;
        /*6660*/                   SEL R60, R60, RZ, !P2 ;
        /*6670*/                   SEL R85, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6680*/                   IADD3 R8, P5, PT, R206, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6690*/                   LOP3.LUT P6, RZ, R46, 0x1, RZ, 0xc0, !PT ;
        /*66a0*/                   LDGSTS.E.BYPASS.128 [R228], desc[UR16][R44.64], P4 ;
        /*66b0*/                   ISETP.NE.U32.AND P1, PT, R60, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*66c0*/                   IMAD.X R9, RZ, RZ, R207, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*66d0*/                   LOP3.LUT P5, RZ, R47, 0x1, RZ, 0xc0, !PT ;
        /*66e0*/                   SHF.R.U32.HI R46, RZ, 0x8, R47.reuse ;
        /*66f0*/                   SHF.R.U32.HI R60, RZ, 0x18, R47.reuse ;
        /*6700*/                   SHF.R.U32.HI R62, RZ, 0x10, R47 ;
        /*6710*/                   SEL R47, RZ, 0x10, !P6 ;
        /*6720*/                   SEL R85, R85, RZ, !P2 ;
        /*6730*/                   LDGSTS.E.BYPASS.128 [R228+0x1000], desc[UR16][R10.64], P1 ;
        /*6740*/                   SEL R47, R47, RZ, !P2 ;
        /*6750*/                   ISETP.NE.U32.AND P4, PT, R85, RZ, PT ;
        /*6760*/                   SEL R85, RZ, 0x10, !P3 ;
        /*6770*/                   ISETP.NE.U32.AND P3, PT, R47, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6780*/                   IADD3 R44, P6, PT, R104, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6790*/                   SEL R47, RZ, 0x10, !P5 ;
        /*67a0*/                   SEL R85, R85, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*67b0*/                   IMAD.X R45, RZ, RZ, R105, P6 ;
        /*67c0*/                   IADD3 R10, P6, PT, R128, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*67d0*/                   LDGSTS.E.BYPASS.128 [R228+0x2000], desc[UR16][R76.64], P4 ;
        /*67e0*/                   SEL R47, R47, RZ, !P2 ;
        /*67f0*/                   ISETP.NE.U32.AND P5, PT, R85, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6800*/                   IMAD.X R11, RZ, RZ, R129, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6810*/                   LOP3.LUT P6, RZ, R61, 0x1, RZ, 0xc0, !PT ;
        /*6820*/                   LDGSTS.E.BYPASS.128 [R228+0x3000], desc[UR16][R8.64], P3 ;
        /*6830*/                   ISETP.NE.U32.AND P3, PT, R47, RZ, PT ;
        /*6840*/                   SEL R47, RZ, 0x10, !P6 ;
        /*6850*/                   LOP3.LUT P6, RZ, R63, 0x1, RZ, 0xc0, !PT ;
        /*6860*/                   SEL R47, R47, RZ, !P2 ;
        /*6870*/                   LOP3.LUT P1, RZ, R84, 0x1, RZ, 0xc0, !PT ;
        /*6880*/                   LDGSTS.E.BYPASS.128 [R225], desc[UR16][R44.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6890*/                   IADD3 R8, P4, PT, R188, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*68a0*/                   ISETP.NE.U32.AND P5, PT, R47, RZ, PT ;
        /*68b0*/                   LDGSTS.E.BYPASS.128 [R225+0x1000], desc[UR16][R10.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*68c0*/                   IMAD.X R9, RZ, RZ, R189, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*68d0*/                   LOP3.LUT P4, RZ, R46, 0x1, RZ, 0xc0, !PT ;
        /*68e0*/                   SEL R46, RZ, 0x10, !P6 ;
        /*68f0*/                   SEL R47, RZ, 0x10, !P1 ;
        /*6900*/                   SEL R46, R46, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6910*/                   IADD3 R10, P1, PT, R208, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6920*/                   LDGSTS.E.BYPASS.128 [R225+0x2000], desc[UR16][R8.64], P5 ;
        /*6930*/                   SEL R47, R47, RZ, !P2 ;
        /*6940*/                   ISETP.NE.U32.AND P3, PT, R46, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6950*/                   IMAD.X R11, RZ, RZ, R209, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6960*/                   SHF.R.U32.HI R46, RZ, 0x8, R61 ;
        /*6970*/                   ISETP.NE.U32.AND P1, PT, R47, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6980*/                   IADD3 R44, P6, PT, R106, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6990*/                   SEL R47, RZ, 0x10, !P4 ;
        /*69a0*/                   LOP3.LUT P4, RZ, R46, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*69b0*/                   IMAD.X R45, RZ, RZ, R107, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*69c0*/                   SEL R47, R47, RZ, !P2 ;
        /*69d0*/                   LDGSTS.E.BYPASS.128 [R225+0x3000], desc[UR16][R10.64], P3 ;
        /*69e0*/                   SEL R77, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*69f0*/                   IADD3 R76, P4, PT, R190, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a00*/                   LDGSTS.E.BYPASS.128 [R224], desc[UR16][R44.64], P1 ;
        /*6a10*/                   SEL R9, R77, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a20*/                   IADD3 R46, P5, PT, R130, R0, RZ ;
        /*6a30*/                   IMAD.X R77, RZ, RZ, R191, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a40*/                   ISETP.NE.U32.AND P6, PT, R47, RZ, PT ;
        /*6a50*/                   LOP3.LUT P1, RZ, R79, 0x1, RZ, 0xc0, !PT ;
        /*6a60*/                   SHF.R.U32.HI R10, RZ, 0x8, R63 ;
        /*6a70*/                   ISETP.NE.U32.AND P4, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6a80*/                   IMAD.X R47, RZ, RZ, R131, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6a90*/                   SEL R11, RZ, 0x10, !P1 ;
        /*6aa0*/                   LOP3.LUT P1, RZ, R10, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ab0*/                   IADD3 R8, P5, PT, R210, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ac0*/                   LDGSTS.E.BYPASS.128 [R224+0x1000], desc[UR16][R46.64], P6 ;
        /*6ad0*/                   SEL R44, RZ, 0x10, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6ae0*/                   IMAD.X R9, RZ, RZ, R211, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6af0*/                   LOP3.LUT P5, RZ, R62, 0x1, RZ, 0xc0, !PT ;
        /*6b00*/                   LDGSTS.E.BYPASS.128 [R224+0x2000], desc[UR16][R76.64], P4 ;
        /*6b10*/                   SEL R62, R44, RZ, !P2 ;
        /*6b20*/                   SEL R11, R11, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b30*/                   IADD3 R10, P6, PT, R112, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b40*/                   SHF.R.U32.HI R45, RZ, 0x10, R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b50*/                   IADD3 R44, P4, PT, R180, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6b60*/                   SEL R46, RZ, 0x10, !P5 ;
        /*6b70*/                   ISETP.NE.U32.AND P5, PT, R62, RZ, PT ;
        /*6b80*/                   ISETP.NE.U32.AND P1, PT, R11, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6b90*/                   IMAD.X R11, RZ, RZ, R113, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ba0*/                   LOP3.LUT P6, RZ, R45, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6bb0*/                   IMAD.X R45, RZ, RZ, R181, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6bc0*/                   SEL R47, R46, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6bd0*/                   IADD3 R46, P4, PT, R192, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6be0*/                   SHF.R.U32.HI R62, RZ, 0x10, R63 ;
        /*6bf0*/                   SEL R76, RZ, 0x10, !P6 ;
        /*6c00*/                   LDGSTS.E.BYPASS.128 [R224+0x3000], desc[UR16][R8.64], P5 ;
        /*6c10*/                   ISETP.NE.U32.AND P6, PT, R47, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6c20*/                   IMAD.X R47, RZ, RZ, R193, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6c30*/                   LOP3.LUT P3, RZ, R78, 0x1, RZ, 0xc0, !PT ;
        /*6c40*/                   LDGSTS.E.BYPASS.128 [R223], desc[UR16][R10.64], P1 ;
        /*6c50*/                   LOP3.LUT P4, RZ, R62, 0x1, RZ, 0xc0, !PT ;
        /*6c60*/                   SEL R76, R76, RZ, !P2 ;
        /*6c70*/                   LOP3.LUT P5, RZ, R60, 0x1, RZ, 0xc0, !PT ;
        /*6c80*/                   SEL R62, RZ, 0x10, !P3 ;
        /*6c90*/                   SEL R60, RZ, 0x10, !P4 ;
        /*6ca0*/                   LDGSTS.E.BYPASS.128 [R223+0x1000], desc[UR16][R44.64], P6 ;
        /*6cb0*/                   ISETP.NE.U32.AND P3, PT, R76, RZ, PT ;
        /*6cc0*/                   SEL R62, R62, RZ, !P2 ;
        /*6cd0*/                   SEL R60, R60, RZ, !P2 ;
        /*6ce0*/                   SEL R9, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6cf0*/                   IADD3 R8, P6, PT, R216, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6d00*/                   ISETP.NE.U32.AND P1, PT, R62, RZ, PT ;
        /*6d10*/                   SHF.R.U32.HI R61, RZ, 0x18, R61 ;
        /*6d20*/                   LDGSTS.E.BYPASS.128 [R223+0x2000], desc[UR16][R46.64], P3 ;
        /*6d30*/                   ISETP.NE.U32.AND P4, PT, R60, RZ, PT ;
        /*6d40*/                   SHF.R.U32.HI R62, RZ, 0x18, R63 ;
        /*6d50*/                   SEL R60, R9, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6d60*/                   IMAD.X R9, RZ, RZ, R217, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6d70*/                   LOP3.LUT P5, RZ, R61, 0x1, RZ, 0xc0, !PT ;
        /*6d80*/                   LOP3.LUT P6, RZ, R62, 0x1, RZ, 0xc0, !PT ;
        /*6d90*/                   SEL R44, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6da0*/                   IADD3 R10, P3, PT, R114, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6db0*/                   LDGSTS.E.BYPASS.128 [R223+0x3000], desc[UR16][R8.64], P4 ;
        /*6dc0*/                   SEL R45, RZ, 0x10, !P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6dd0*/                   IADD3 R76, P6, PT, R182, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6de0*/                   SEL R44, R44, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6df0*/                   IMAD.X R11, RZ, RZ, R115, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e00*/                   SEL R45, R45, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6e10*/                   IADD3 R78, P4, PT, R194, R0, RZ ;
        /*6e20*/                   IMAD.X R77, RZ, RZ, R183, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6e30*/                   ISETP.NE.U32.AND P3, PT, R60, RZ, PT ;
        /*6e40*/                   LDGSTS.E.BYPASS.128 [R252], desc[UR16][R10.64], P1 ;
        /*6e50*/                   ISETP.NE.U32.AND P5, PT, R44, RZ, PT ;
        /*6e60*/                   ISETP.NE.U32.AND P6, PT, R45, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*6e70*/                   IMAD.X R79, RZ, RZ, R195, P4 ;
        /*6e80*/                   IADD3 R84, P4, PT, R218, R0, RZ ;
        /*6e90*/                   IMAD.X R85, RZ, RZ, R219, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*6ea0*/                   LDGSTS.E.BYPASS.128 [R252+0x1000], desc[UR16][R76.64], P3 ;
        /*6eb0*/                   LDGSTS.E.BYPASS.128 [R252+0x2000], desc[UR16][R78.64], P5 ;
        /*6ec0*/                   LDGSTS.E.BYPASS.128 [R252+0x3000], desc[UR16][R84.64], P6 ;
        /*6ed0*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*6ee0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*6ef0*/                   STS.U8 [R233+0x9000], R6 ;
        /*6f00*/                   NOP ;
        /*6f10*/                   LDS.128 R44, [UR8+0x9000] ;
        /*6f20*/                   LDS.128 R60, [UR8+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6f30*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*6f40*/                   STS.64 [R232+0x9000], R196 ;
        /*6f50*/                   NOP ;
        /*6f60*/                   LDS.128 R76, [UR8+0x9000] ;
        /*6f70*/                   LDS.128 R84, [UR8+0x9040] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*6f80*/                   LOP3.LUT P1, RZ, R44, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6f90*/                   LDS.128 R120, [UR8+0x9080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*6fa0*/                   SEL R6, RZ, 0x10, !P1 ;
        /*6fb0*/                   LOP3.LUT P3, RZ, R46, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6fc0*/                   LDS.128 R192, [UR8+0x90c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*6fd0*/                   SEL R6, R6, RZ, !P2 ;
        /*6fe0*/                   SEL R8, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*6ff0*/                   LDS.128 R92, [UR8+0x9010] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7000*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, PT ;
        /*7010*/                   SEL R8, R8, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7020*/                   LDS.128 R104, [UR8+0x9020] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7030*/                   ISETP.NE.U32.AND P3, PT, R8, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7040*/                   LDS.128 R112, [UR8+0x9030] ;
        /*7050*/                   LDS.128 R128, [UR8+0x9050] ;
        /*7060*/                   LDS.128 R180, [UR8+0x9060] ;
        /*7070*/                   LDS.128 R184, [UR8+0x9070] ;
        /*7080*/                   IADD3 R76, P4, PT, R76, R0, RZ ;
        /*7090*/                   LDS.128 R188, [UR8+0x9090] ;
        /*70a0*/                   IMAD.X R77, RZ, RZ, R77, P4 ;
        /*70b0*/                   LDS.128 R200, [UR8+0x90a0] ;
        /*70c0*/                   LDS.128 R204, [UR8+0x90b0] ;
        /*70d0*/                   LDS.128 R208, [UR8+0x90d0] ;
        /*70e0*/                   LDS.128 R216, [UR8+0x90e0] ;
        /*70f0*/                   LDS.128 R8, [UR8+0x90f0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7100*/              @!PT LDS RZ, [RZ] ;
        /*7110*/              @!PT LDS RZ, [RZ] ;
        /*7120*/              @!PT LDS RZ, [RZ] ;
        /*7130*/                   LDGSTS.E.BYPASS.128 [R231+0x4000], desc[UR16][R76.64], P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*7140*/                   FADD R6, R248, R245 ;
        /*7150*/                   FADD R213, R220, R213 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7160*/                   IADD3 R76, P1, PT, R84, R0, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*7170*/                   FADD R213, R6, R213 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7180*/                   IMAD.X R77, RZ, RZ, R85, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7190*/                   LOP3.LUT P1, RZ, R60, 0x1, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*71a0*/                   FADD R7, R244, R241 ;
        /*71b0*/                   FADD R212, R221, R212 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*71c0*/                   SEL R6, RZ, 0x10, !P1 ;
        /*71d0*/                   LDGSTS.E.BYPASS.128 [R231+0x5000], desc[UR16][R76.64], P3 ;
        /*71e0*/                   LOP3.LUT P3, RZ, R62, 0x1, RZ, 0xc0, !PT ;
        /*71f0*/                   SEL R6, R6, RZ, !P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*7200*/                   FADD R212, R7, R212 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7210*/                   SEL R7, RZ, 0x10, !P3 ;
        /*7220*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, PT ;
        /*7230*/                   SEL R7, R7, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7240*/                   IADD3 R6, P4, PT, R120, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7250*/                   ISETP.NE.U32.AND P3, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7260*/                   IMAD.X R7, RZ, RZ, R121, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7270*/                   SHF.R.U32.HI R84, RZ, 0x8, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7280*/                   IADD3 R76, P4, PT, R192, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7290*/                   LDGSTS.E.BYPASS.128 [R231+0x6000], desc[UR16][R6.64], P1 ;
        /*72a0*/                   LOP3.LUT P1, RZ, R84, 0x1, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*72b0*/                   FADD R212, R212, R213 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*72c0*/                   IMAD.X R77, RZ, RZ, R193, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*72d0*/                   SEL R120, RZ, 0x10, !P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*72e0*/                   SHFL.BFLY PT, R85, R212, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*72f0*/                   SEL R120, R120, RZ, !P2 ;
        /*7300*/                   LDGSTS.E.BYPASS.128 [R231+0x7000], desc[UR16][R76.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7310*/                   IADD3 R6, P1, PT, R78, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7320*/                   ISETP.NE.U32.AND P4, PT, R120, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7330*/                   IMAD.X R7, RZ, RZ, R79, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7340*/                   SHF.R.U32.HI R76, RZ, 0x8, R46 ;
        /*7350*/                   SHF.R.U32.HI R77, RZ, 0x8, R60 ;
        /*7360*/                   LOP3.LUT P1, RZ, R76, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*7370*/                   IMAD.U32 R84, RZ, RZ, UR5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7380*/                   LOP3.LUT P3, RZ, R77, 0x1, RZ, 0xc0, !PT ;
        /*7390*/                   LDGSTS.E.BYPASS.128 [R230+0x4000], desc[UR16][R6.64], P4 ;
        /*73a0*/                   SHF.R.U32.HI R76, RZ, 0x10, R44 ;
        /*73b0*/                   SEL R77, RZ, 0x10, !P1 ;
        /*73c0*/                   SEL R78, RZ, 0x10, !P3 ;
        /*73d0*/                   LOP3.LUT P5, RZ, R76, 0x1, RZ, 0xc0, !PT ;
        /*73e0*/                   SHF.R.U32.HI R76, RZ, 0x8, R62 ;
        /*73f0*/                   SEL R77, R77, RZ, !P2 ;
        /*7400*/                   SEL R78, R78, RZ, !P2 ;
        /*7410*/                   LOP3.LUT P3, RZ, R76, 0x1, RZ, 0xc0, !PT ;
        /*7420*/                   ISETP.NE.U32.AND P6, PT, R77, RZ, PT ;
        /*7430*/                   ISETP.NE.U32.AND P1, PT, R78, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*7440*/                   IADD3 R84, PT, PT, R84, 0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7450*/                   IADD3 R6, P4, PT, R86, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7460*/                   SEL R77, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7470*/                   IADD3 R76, P3, PT, R122, R0.reuse, RZ ;
        /*7480*/                   IMAD.X R7, RZ, RZ, R87, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*7490*/                   R2UR UR5, R84 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*74a0*/                   FADD R84, R212, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*74b0*/                   SEL R86, RZ, 0x10, !P5 ;
        /*74c0*/                   SHF.R.U32.HI R79, RZ, 0x10, R46 ;
        /*74d0*/                   LDGSTS.E.BYPASS.128 [R230+0x5000], desc[UR16][R6.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*74e0*/                   IADD3 R78, P4, PT, R194, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*74f0*/                   SEL R85, R77, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7500*/                   IMAD.X R77, RZ, RZ, R123, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7510*/                   SEL R86, R86, RZ, !P2 ;
        /*7520*/                   LOP3.LUT P3, RZ, R79, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7530*/                   IMAD.X R79, RZ, RZ, R195, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7540*/                   ISETP.NE.U32.AND P4, PT, R85, RZ, PT ;
        /*7550*/                   LDGSTS.E.BYPASS.128 [R230+0x6000], desc[UR16][R76.64], P1 ;
        /*7560*/                   ISETP.NE.U32.AND P1, PT, R86, RZ, PT ;
        /*7570*/                   SHF.R.U32.HI R85, RZ, 0x10, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7580*/                   IADD3 R6, P6, PT, R92, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7590*/                   LOP3.LUT P5, RZ, R85, 0x1, RZ, 0xc0, !PT ;
        /*75a0*/                   SEL R85, RZ, 0x10, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*75b0*/                   IMAD.X R7, RZ, RZ, R93, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*75c0*/                   SHF.R.U32.HI R86, RZ, 0x18, R44 ;
        /*75d0*/                   LDGSTS.E.BYPASS.128 [R230+0x7000], desc[UR16][R78.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*75e0*/                   IADD3 R44, P6, PT, R128, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*75f0*/                   SEL R87, R85, RZ, !P2 ;
        /*7600*/                   LDGSTS.E.BYPASS.128 [R229+0x4000], desc[UR16][R6.64], P1 ;
        /*7610*/                   SEL R76, RZ, 0x10, !P5 ;
        /*7620*/                   SHF.R.U32.HI R77, RZ, 0x10, R62 ;
        /*7630*/                   LOP3.LUT P3, RZ, R45, 0x1, RZ, 0xc0, !PT ;
        /*7640*/                   SHF.R.U32.HI R93, RZ, 0x8, R45.reuse ;
        /*7650*/                   SHF.R.U32.HI R85, RZ, 0x18, R45.reuse ;
        /*7660*/                   SHF.R.U32.HI R92, RZ, 0x10, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7670*/                   IADD3 R6, P5, PT, R188, R0, RZ ;
        /*7680*/                   IMAD.X R45, RZ, RZ, R129, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7690*/                   ISETP.NE.U32.AND P4, PT, R87, RZ, PT ;
        /*76a0*/                   SEL R78, R76, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*76b0*/                   IADD3 R76, P1, PT, R208, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*76c0*/                   LOP3.LUT P6, RZ, R77, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*76d0*/                   IMAD.X R7, RZ, RZ, R189, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*76e0*/                   ISETP.NE.U32.AND P5, PT, R78, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*76f0*/                   IMAD.X R77, RZ, RZ, R209, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7700*/                   SEL R78, RZ, 0x10, !P6 ;
        /*7710*/                   LOP3.LUT P1, RZ, R86, 0x1, RZ, 0xc0, !PT ;
        /*7720*/                   LDGSTS.E.BYPASS.128 [R229+0x5000], desc[UR16][R44.64], P4 ;
        /*7730*/                   SHF.R.U32.HI R79, RZ, 0x18, R46 ;
        /*7740*/                   SEL R46, R78, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7750*/                   IADD3 R78, P6, PT, R94, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7760*/                   SEL R86, RZ, 0x10, !P1 ;
        /*7770*/                   LDGSTS.E.BYPASS.128 [R229+0x6000], desc[UR16][R6.64], P5 ;
        /*7780*/                   ISETP.NE.U32.AND P1, PT, R46, RZ, PT ;
        /*7790*/                   LOP3.LUT P4, RZ, R79, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*77a0*/                   IMAD.X R79, RZ, RZ, R95, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*77b0*/                   SHF.R.U32.HI R46, RZ, 0x18, R60 ;
        /*77c0*/                   SEL R60, R86, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*77d0*/                   IADD3 R86, P6, PT, R130, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*77e0*/                   SEL R94, RZ, 0x10, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*77f0*/                   IADD3 R44, P4, PT, R190, R0, RZ ;
        /*7800*/                   IMAD.X R87, RZ, RZ, R131, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7810*/                   LOP3.LUT P6, RZ, R46, 0x1, RZ, 0xc0, !PT ;
        /*7820*/                   LDGSTS.E.BYPASS.128 [R229+0x7000], desc[UR16][R76.64], P1 ;
        /*7830*/                   SHF.R.U32.HI R7, RZ, 0x18, R62 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7840*/                   IMAD.X R45, RZ, RZ, R191, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7850*/                   ISETP.NE.U32.AND P5, PT, R60, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7860*/                   IADD3 R6, P4, PT, R210, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7870*/                   SEL R46, RZ, 0x10, !P6 ;
        /*7880*/                   SEL R94, R94, RZ, !P2 ;
        /*7890*/                   LOP3.LUT P6, RZ, R7, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*78a0*/                   IMAD.X R7, RZ, RZ, R211, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*78b0*/                   ISETP.NE.U32.AND P1, PT, R94, RZ, PT ;
        /*78c0*/                   SEL R76, RZ, 0x10, !P6 ;
        /*78d0*/                   LDGSTS.E.BYPASS.128 [R228+0x4000], desc[UR16][R78.64], P5 ;
        /*78e0*/                   LOP3.LUT P4, RZ, R47, 0x1, RZ, 0xc0, !PT ;
        /*78f0*/                   SHF.R.U32.HI R94, RZ, 0x8, R47.reuse ;
        /*7900*/                   SHF.R.U32.HI R60, RZ, 0x18, R47.reuse ;
        /*7910*/                   SHF.R.U32.HI R62, RZ, 0x10, R47 ;
        /*7920*/                   SEL R47, R46, RZ, !P2 ;
        /*7930*/                   LDGSTS.E.BYPASS.128 [R228+0x5000], desc[UR16][R86.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7940*/                   IADD3 R46, P6, PT, R104, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7950*/                   SEL R76, R76, RZ, !P2 ;
        /*7960*/                   SEL R77, RZ, 0x10, !P3 ;
        /*7970*/                   ISETP.NE.U32.AND P5, PT, R47, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7980*/                   IMAD.X R47, RZ, RZ, R105, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7990*/                   ISETP.NE.U32.AND P3, PT, R76, RZ, PT ;
        /*79a0*/                   SEL R77, R77, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*79b0*/                   IADD3 R76, P6, PT, R180, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*79c0*/                   SEL R78, RZ, 0x10, !P4 ;
        /*79d0*/                   ISETP.NE.U32.AND P4, PT, R77, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*79e0*/                   IMAD.X R77, RZ, RZ, R181, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*79f0*/                   LOP3.LUT P6, RZ, R61, 0x1, RZ, 0xc0, !PT ;
        /*7a00*/                   LDGSTS.E.BYPASS.128 [R228+0x6000], desc[UR16][R44.64], P5 ;
        /*7a10*/                   SEL R79, R78, RZ, !P2 ;
        /*7a20*/                   SEL R86, RZ, 0x10, !P6 ;
        /*7a30*/                   LDGSTS.E.BYPASS.128 [R228+0x7000], desc[UR16][R6.64], P3 ;
        /*7a40*/                   ISETP.NE.U32.AND P3, PT, R79, RZ, PT ;
        /*7a50*/                   SEL R86, R86, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7a60*/                   IADD3 R78, P5, PT, R200, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7a70*/                   LDGSTS.E.BYPASS.128 [R225+0x4000], desc[UR16][R46.64], P4 ;
        /*7a80*/                   LOP3.LUT P6, RZ, R63, 0x1, RZ, 0xc0, !PT ;
        /*7a90*/                   ISETP.NE.U32.AND P4, PT, R86, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7aa0*/                   IMAD.X R79, RZ, RZ, R201, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ab0*/                   SEL R44, RZ, 0x10, !P6 ;
        /*7ac0*/                   LOP3.LUT P1, RZ, R93, 0x1, RZ, 0xc0, !PT ;
        /*7ad0*/                   LDGSTS.E.BYPASS.128 [R225+0x5000], desc[UR16][R76.64], P3 ;
        /*7ae0*/                   LOP3.LUT P5, RZ, R94, 0x1, RZ, 0xc0, !PT ;
        /*7af0*/                   SEL R44, R44, RZ, !P2 ;
        /*7b00*/                   SEL R7, RZ, 0x10, !P1 ;
        /*7b10*/                   SEL R46, RZ, 0x10, !P5 ;
        /*7b20*/                   LDGSTS.E.BYPASS.128 [R225+0x6000], desc[UR16][R78.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7b30*/                   IADD3 R6, P1, PT, R216, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7b40*/                   SHF.R.U32.HI R86, RZ, 0x8, R61 ;
        /*7b50*/                   ISETP.NE.U32.AND P3, PT, R44, RZ, PT ;
        /*7b60*/                   SEL R45, R7, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7b70*/                   IADD3 R44, P6, PT, R106, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7b80*/                   SEL R47, R46, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7b90*/                   IMAD.X R7, RZ, RZ, R217, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ba0*/                   LOP3.LUT P5, RZ, R86, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7bb0*/                   IADD3 R46, P4, PT, R182, R0.reuse, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7bc0*/                   ISETP.NE.U32.AND P1, PT, R45, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7bd0*/                   IMAD.X R45, RZ, RZ, R107, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7be0*/                   ISETP.NE.U32.AND P6, PT, R47, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7bf0*/                   IMAD.X R47, RZ, RZ, R183, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c00*/                   SEL R76, RZ, 0x10, !P5 ;
        /*7c10*/                   LDGSTS.E.BYPASS.128 [R225+0x7000], desc[UR16][R6.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7c20*/                   IADD3 R86, P4, PT, R202, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c30*/                   SEL R78, R76, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7c40*/                   IMAD.X R87, RZ, RZ, R203, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7c50*/                   ISETP.NE.U32.AND P4, PT, R78, RZ, PT ;
        /*7c60*/                   LDGSTS.E.BYPASS.128 [R224+0x4000], desc[UR16][R44.64], P1 ;
        /*7c70*/                   LDGSTS.E.BYPASS.128 [R224+0x5000], desc[UR16][R46.64], P6 ;
        /*7c80*/                   LDGSTS.E.BYPASS.128 [R224+0x6000], desc[UR16][R86.64], P4 ;
        /*7c90*/                   LDL.LU R87, [R1+0x48] ;
        /*7ca0*/                   SHF.R.U32.HI R77, RZ, 0x8, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7cb0*/                   IADD3 R76, P1, PT, R218, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7cc0*/                   LOP3.LUT P5, RZ, R77, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7cd0*/                   IMAD.X R77, RZ, RZ, R219, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ce0*/                   LOP3.LUT P1, RZ, R92, 0x1, RZ, 0xc0, !PT ;
        /*7cf0*/                   SEL R6, RZ, 0x10, !P5 ;
        /*7d00*/                   SEL R7, RZ, 0x10, !P1 ;
        /*7d10*/                   SEL R6, R6, RZ, !P2 ;
        /*7d20*/                   LOP3.LUT P5, RZ, R62, 0x1, RZ, 0xc0, !PT ;
        /*7d30*/                   SEL R7, R7, RZ, !P2 ;
        /*7d40*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, PT ;
        /*7d50*/                   SEL R62, RZ, 0x10, !P5 ;
        /*7d60*/                   ISETP.NE.U32.AND P5, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7d70*/                   IADD3 R78, P6, PT, R112, R0.reuse, RZ ;
        /*7d80*/                   IADD3 R6, P4, PT, R184, R0, RZ ;
        /*7d90*/                   IMAD.X R79, RZ, RZ, R113, P6 ;
        /*7da0*/                   IADD3 R44, P6, PT, R204, R0.reuse, RZ ;
        /*7db0*/                   IMAD.X R7, RZ, RZ, R185, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7dc0*/                   LOP3.LUT P4, RZ, R60, 0x1, RZ, 0xc0, !PT ;
        /*7dd0*/                   LDGSTS.E.BYPASS.128 [R224+0x7000], desc[UR16][R76.64], P1 ;
        /*7de0*/                   SHF.R.U32.HI R60, RZ, 0x10, R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7df0*/                   IMAD.X R45, RZ, RZ, R205, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e00*/                   SEL R62, R62, RZ, !P2 ;
        /*7e10*/                   LDGSTS.E.BYPASS.128 [R223+0x4000], desc[UR16][R78.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7e20*/                   IADD3 R8, P6, PT, R8, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e30*/                   LOP3.LUT P5, RZ, R60, 0x1, RZ, 0xc0, !PT ;
        /*7e40*/                   LOP3.LUT P3, RZ, R85, 0x1, RZ, 0xc0, !PT ;
        /*7e50*/                   ISETP.NE.U32.AND P1, PT, R62, RZ, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*7e60*/                   SHFL.BFLY PT, R79, R84, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e70*/                   SHF.R.U32.HI R86, RZ, 0x18, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7e80*/                   IMAD.X R9, RZ, RZ, R9, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7e90*/                   SHF.R.U32.HI R62, RZ, 0x10, R63 ;
        /*7ea0*/                   SEL R63, RZ, 0x10, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7eb0*/                   IADD3 R46, P6, PT, R114, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7ec0*/                   LDGSTS.E.BYPASS.128 [R223+0x5000], desc[UR16][R6.64], P1 ;
        /*7ed0*/                   SEL R77, RZ, 0x10, !P3 ;
        /*7ee0*/                   SHF.R.U32.HI R85, RZ, 0x18, R61 ;
        /*7ef0*/                   LOP3.LUT P3, RZ, R62, 0x1, RZ, 0xc0, !PT ;
        /*7f00*/                   SEL R78, RZ, 0x10, !P4 ;
        /*7f10*/                   SEL R63, R63, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7f20*/                   IADD3 R62, P4, PT, R206, R0, RZ ;
        /*7f30*/                   IMAD.X R47, RZ, RZ, R115, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7f40*/                   SEL R77, R77, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7f50*/                   IADD3 R60, P6, PT, R186, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7f60*/                   LOP3.LUT P5, RZ, R85, 0x1, RZ, 0xc0, !PT ;
        /*7f70*/                   SEL R76, RZ, 0x10, !P3 ;
        /*7f80*/                   ISETP.NE.U32.AND P3, PT, R63, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7f90*/                   IMAD.X R63, RZ, RZ, R207, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7fa0*/                   ISETP.NE.U32.AND P4, PT, R77, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*7fb0*/                   IMAD.X R61, RZ, RZ, R187, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*7fc0*/                   SEL R77, RZ, 0x10, !P5 ;
        /*7fd0*/                   SEL R76, R76, RZ, !P2 ;
        /*7fe0*/                   LOP3.LUT P6, RZ, R86, 0x1, RZ, 0xc0, !PT ;
        /*7ff0*/                   SEL R78, R78, RZ, !P2 ;
        /*8000*/                   SEL R77, R77, RZ, !P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*8010*/                   FADD R84, R84, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8020*/                   ISETP.NE.U32.AND P5, PT, R76, RZ, PT ;
        /*8030*/                   LDGSTS.E.BYPASS.128 [R223+0x6000], desc[UR16][R44.64], P3 ;
        /*8040*/                   SEL R76, RZ, 0x10, !P6 ;
        /*8050*/                   ISETP.NE.U32.AND P6, PT, R78, RZ, PT ;
        /*8060*/                   ISETP.NE.U32.AND P1, PT, R77, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8070*/                   IADD3 R249, PT, PT, R249, 0x20, RZ ;
        /*8080*/                   IMAD.U32 R6, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8090*/                   SEL R77, R76, RZ, !P2 ;
        /*80a0*/                   STL [R1+0x1c], R249 ;
        /*80b0*/                   ISETP.NE.U32.AND P2, PT, R77, RZ, PT ;
        /*80c0*/                   LDGSTS.E.BYPASS.128 [R223+0x7000], desc[UR16][R8.64], P5 ;
        /*80d0*/                   LDGSTS.E.BYPASS.128 [R252+0x4000], desc[UR16][R46.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*80e0*/                   IADD3 R76, P3, PT, R10, R0, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*80f0*/                   LDGSTS.E.BYPASS.128 [R252+0x5000], desc[UR16][R60.64], P6 ;
        /*8100*/                   LDGSTS.E.BYPASS.128 [R252+0x6000], desc[UR16][R62.64], P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8110*/                   ISETP.NE.U32.AND P1, PT, R6, UR5, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*8120*/                   IMAD.X R77, RZ, RZ, R11, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8130*/                   HMMA.16816.F32.BF16 R152, R16, R242, R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8140*/                   LDGSTS.E.BYPASS.128 [R252+0x7000], desc[UR16][R76.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8150*/                   IMAD.MOV.U32 R10, RZ, RZ, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8160*/                   HMMA.16816.F32.BF16 R20, R16.reuse, R250, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*8170*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*8180*/                   HMMA.16816.F32.BF16 R24, R16.reuse, R246, R24 ;
        /*8190*/                   HMMA.16816.F32.BF16 R36, R16.reuse, R238, R36 ;
        /*81a0*/                   HMMA.16816.F32.BF16 R52, R16.reuse, R234, R52 ;
        /*81b0*/                   HMMA.16816.F32.BF16 R116, R16.reuse, R226, R116 ;
        /*81c0*/                   HMMA.16816.F32.BF16 R124, R16.reuse, R214, R124 ;
        /*81d0*/                   HMMA.16816.F32.BF16 R164, R16, R198, R164 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 257
        /*81e0*/                   FFMA R87, R5, R87, R84 ;
        /*81f0*/                   STL [R1+0x48], R87 ;
        /*8200*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8210*/               @P1 BRA `(.L_x_1) ;
        /*8220*/                   BRA `(.L_x_2) ;
.L_x_0:
        /*8230*/                   LDL R2, [R1+0x54] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*8240*/                   CS2R R168, SRZ ;
        /*8250*/                   CS2R R152, SRZ ;
        /*8260*/                   CS2R R148, SRZ ;
        /*8270*/                   STL [R1+0x48], RZ ;
        /*8280*/                   CS2R R144, SRZ ;
        /*8290*/                   CS2R R140, SRZ ;
        /*82a0*/                   CS2R R136, SRZ ;
        /*82b0*/                   CS2R R132, SRZ ;
        /*82c0*/                   CS2R R12, SRZ ;
        /*82d0*/                   CS2R R20, SRZ ;
        /*82e0*/                   CS2R R32, SRZ ;
        /*82f0*/                   CS2R R48, SRZ ;
        /*8300*/                   CS2R R64, SRZ ;
        /*8310*/                   CS2R R80, SRZ ;
        /*8320*/                   CS2R R100, SRZ ;
        /*8330*/                   CS2R R172, SRZ ;
        /*8340*/                   CS2R R156, SRZ ;
        /*8350*/                   CS2R R24, SRZ ;
        /*8360*/                   CS2R R36, SRZ ;
        /*8370*/                   CS2R R52, SRZ ;
        /*8380*/                   CS2R R68, SRZ ;
        /*8390*/                   CS2R R88, SRZ ;
        /*83a0*/                   CS2R R108, SRZ ;
        /*83b0*/                   CS2R R176, SRZ ;
        /*83c0*/                   CS2R R160, SRZ ;
        /*83d0*/                   CS2R R28, SRZ ;
        /*83e0*/                   CS2R R40, SRZ ;
        /*83f0*/                   CS2R R56, SRZ ;
        /*8400*/                   CS2R R72, SRZ ;
        /*8410*/                   CS2R R96, SRZ ;
        /*8420*/                   CS2R R116, SRZ ;
        /*8430*/                   CS2R R124, SRZ ;
        /*8440*/                   CS2R R164, SRZ ;
        /*8450*/                   LOP3.LUT R2, R2, 0x18, RZ, 0xc0, !PT ;
        /*8460*/                   STL [R1+0x60], R2 ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 278
        /*8470*/                   LDC.64 R14, c[0x0][0x410] ;
        /*8480*/                   LDL.LU R22, [R1+0x54] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8490*/                   DEPBAR.LE SB0, 0x0 ;
        /*84a0*/                   LDL.LU R23, [R1+0x60] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*84b0*/                   LDC.64 R6, c[0x0][0x3d8] ;
        /*84c0*/                   LDL.LU R26, [R1+0x48] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*84d0*/                   IMAD R4, R15.reuse, UR22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 278
        /*84e0*/                   IMAD R2, R14, UR21, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*84f0*/                   IMAD R3, R15.reuse, 0x2, R4.reuse ;
        /*8500*/                   IMAD R5, R15, 0x3, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*8510*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8520*/                   LEA R8, P0, R2, R6, 0x1 ;
        /*8530*/                   IMAD.SHL.U32 R85, R3, 0x2, RZ ;
        /*8540*/                   IMAD.HI R6, R4, 0x2, RZ ;
        /*8550*/                   LEA.HI.X.SX32 R7, R2, R7, 0x1, P0 ;
        /*8560*/                   IADD3 R84, P0, P1, R0, R85, R8 ;
        /*8570*/                   IMAD.HI R2, R3, 0x2, RZ ;
        /*8580*/                   IMAD.SHL.U32 R3, R4, 0x2, RZ ;
        /*8590*/                   IADD3.X R85, PT, PT, RZ, R2, R7, P0, P1 ;
        /*85a0*/                   IADD3 R2, P0, P1, R0.reuse, R3, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*85b0*/                   LDG.E.128 R84, desc[UR16][R84.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*85c0*/                   IMAD.SHL.U32 R77, R5, 0x2, RZ ;
        /*85d0*/                   IADD3.X R3, PT, PT, RZ, R6, R7.reuse, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*85e0*/                   IMAD R6, R15, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*85f0*/                   IMAD.HI R5, R5, 0x2, RZ ;
        /*8600*/                   IADD3 R76, P0, P1, R0, R77, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8610*/                   LDG.E.128 R92, desc[UR16][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8620*/                   IMAD.SHL.U32 R61, R6.reuse, 0x2, RZ ;
        /*8630*/                   IADD3.X R77, PT, PT, RZ, R5, R7, P0, P1 ;
        /*8640*/                   IMAD.HI R6, R6, 0x2, RZ ;
        /*8650*/                   IADD3 R60, P0, P1, R0.reuse, R61, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8660*/                   IMAD R5, R15, 0x5, R4.reuse ;
        /*8670*/                   LDG.E.128 R76, desc[UR16][R76.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8680*/                   IADD3.X R61, PT, PT, RZ, R6, R7.reuse, P0, P1 ;
        /*8690*/                   IMAD.SHL.U32 R45, R5, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*86a0*/                   IMAD R6, R15, 0x6, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*86b0*/                   IMAD.HI R5, R5, 0x2, RZ ;
        /*86c0*/                   IADD3 R44, P0, P1, R0, R45, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*86d0*/                   LDG.E.128 R60, desc[UR16][R60.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*86e0*/                   IMAD.SHL.U32 R17, R6, 0x2, RZ ;
        /*86f0*/                   IADD3.X R45, PT, PT, RZ, R5, R7, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8700*/                   IMAD R4, R15, 0x7, R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8710*/                   IMAD.HI R6, R6, 0x2, RZ ;
        /*8720*/                   IADD3 R16, P0, P1, R0, R17, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8730*/                   LDG.E.128 R44, desc[UR16][R44.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8740*/                   IMAD.SHL.U32 R9, R4.reuse, 0x2, RZ ;
        /*8750*/                   IADD3.X R17, PT, PT, RZ, R6, R7, P0, P1 ;
        /*8760*/                   IMAD.HI R4, R4, 0x2, RZ ;
        /*8770*/                   IADD3 R8, P0, P1, R0, R9, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*8780*/                   LDG.E.128 R16, desc[UR16][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*8790*/                   IADD3.X R9, PT, PT, RZ, R4, R7, P0, P1 ;
        /*87a0*/                   LEA R4, P0, R15, R2, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*87b0*/                   LDG.E.128 R8, desc[UR16][R8.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 277
        /*87c0*/                   LEA.HI.X.SX32 R5, R15, R3, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*87d0*/                   LDC R3, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 279
        /*87e0*/                   LDG.E.128 R4, desc[UR16][R4.64] ;
        /*87f0*/                   IMAD.MOV.U32 R190, RZ, RZ, R22 ;
        /*8800*/                   IMAD.MOV.U32 R188, RZ, RZ, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*8810*/                   SHF.R.S32.HI R187, RZ, 0x2, R190 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8820*/                   FMNMX R2, R26, 9.999999682655225389e-21, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*8830*/                   IMAD.SHL.U32 R184, R188, 0x10, RZ ;
        /*8840*/                   SGXT R187, R187, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8850*/                   FSETP.GT.AND P0, PT, |R2|.reuse, 8.50705917302346158658e+37, PT ;
        /*8860*/                   FSETP.GEU.AND P1, PT, |R2|, 1.175494350822287508e-38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*8870*/                   LOP3.LUT R184, R184, 0x210, R187, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*8880*/                   LOP3.LUT R187, R190, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*8890*/                   IMAD R184, R187, 0x420, R184 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*88a0*/               @P0 FMUL R2, R2, 0.25 ;
        /*88b0*/               @P0 FMUL R3, R3, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 260
        /*88c0*/                   FSETP.GT.AND P0, PT, R26, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*88d0*/              @!P1 FMUL R2, R2, 16777216 ;
        /*88e0*/              @!P1 FMUL R3, R3, 16777216 ;
        /*88f0*/                   MUFU.RCP R2, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8900*/                   PRMT R129, R84, 0x7632, R129 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*8910*/                   FMUL R3, R2, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8920*/                   PRMT R134, R86.reuse, 0x7632, R134 ;
        /*8930*/                   IMAD.U32 R135, R86, 0x10000, RZ ;
        /*8940*/                   PRMT R131, R85, 0x7632, R131 ;
        /*8950*/                   IMAD.U32 R129, R129, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8960*/                   FMUL R71, R3, R133 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8970*/                   IMAD.U32 R133, R85, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8980*/                   FMUL R135, R135, -1.4426950216293334961 ;
        /*8990*/                   FMUL R129, R129, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*89a0*/                   IMAD.U32 R134, R134, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*89b0*/                   FMUL R133, R133, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*89c0*/                   IMAD.U32 R130, R84, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*89d0*/                   FSETP.GEU.AND P4, PT, R135, -126, PT ;
        /*89e0*/                   FMUL R134, R134, -1.4426950216293334961 ;
        /*89f0*/                   FSETP.GEU.AND P2, PT, R129, -126, PT ;
        /*8a00*/                   FMUL R130, R130, -1.4426950216293334961 ;
        /*8a10*/                   FSETP.GEU.AND P1, PT, R133, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8a20*/                   FMUL R48, R3.reuse, R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8a30*/                   FSETP.GEU.AND P6, PT, R134, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8a40*/                   FMUL R34, R3.reuse, R56 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8a50*/                   FSETP.GEU.AND P3, PT, R130, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8a60*/                   FMUL R66, R3, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8a70*/                   PRMT R85, R93, 0x7632, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8a80*/                   FMUL R136, R3, R136 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8a90*/                   FSEL R65, R48, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8aa0*/              @!P4 FMUL R135, R135, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8ab0*/                   FSEL R48, R34, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ac0*/              @!P2 FMUL R129, R129, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8ad0*/                   IMAD.U32 R34, R85, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ae0*/              @!P1 FMUL R133, R133, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8af0*/                   PRMT R82, R92, 0x7632, R82 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8b00*/              @!P6 FMUL R134, R134, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8b10*/                   IMAD.U32 R142, R60, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8b20*/                   MUFU.EX2 R129, R129 ;
        /*8b30*/              @!P3 FMUL R130, R130, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8b40*/                   FMUL R74, R3, R137 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8b50*/                   IMAD.U32 R128, R95, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8b60*/                   MUFU.EX2 R133, R133 ;
        /*8b70*/                   FMUL R142, R142, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8b80*/                   FMUL R23, R3, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8b90*/                   PRMT R137, R87, 0x7632, R137 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ba0*/                   MUFU.EX2 R85, R134 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8bb0*/                   IMAD.U32 R82, R82, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8bc0*/                   FMUL R52, R3, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8bd0*/                   IMAD.U32 R146, R61, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8be0*/                   MUFU.EX2 R135, R135 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8bf0*/                   IMAD.U32 R137, R137, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8c00*/              @!P2 FMUL R129, R129, R129 ;
        /*8c10*/                   FMUL R146, R146, -1.4426950216293334961 ;
        /*8c20*/                   MUFU.EX2 R130, R130 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8c30*/                   PRMT R80, R9.reuse, 0x7632, R80 ;
        /*8c40*/                   IMAD.U32 R102, R9, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8c50*/                   FSEL R9, R136, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8c60*/                   FMUL R136, R128, -1.4426950216293334961 ;
        /*8c70*/              @!P1 FMUL R133, R133, R133 ;
        /*8c80*/                   FMUL R128, R82, -1.4426950216293334961 ;
        /*8c90*/                   FSETP.GEU.AND P1, PT, R142, -126, PT ;
        /*8ca0*/                   FADD R82, R129, 1 ;
        /*8cb0*/                   FMUL R137, R137, -1.4426950216293334961 ;
        /*8cc0*/              @!P6 FMUL R85, R85, R85 ;
        /*8cd0*/              @!P4 FMUL R135, R135, R135 ;
        /*8ce0*/                   FSETP.GEU.AND P4, PT, R146, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8cf0*/                   FMUL R28, R3, R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8d00*/                   FSETP.GT.AND P6, PT, R82, 8.50705917302346158658e+37, PT ;
        /*8d10*/              @!P3 FMUL R130, R130, R130 ;
        /*8d20*/                   FSETP.GEU.AND P3, PT, R137, -126, PT ;
        /*8d30*/                   IMAD.MOV.U32 R2, RZ, RZ, 0x3e800000 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8d40*/                   FMUL R51, R3, R29 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8d50*/                   FADD R85, R85, 1 ;
        /*8d60*/              @!P1 FMUL R142, R142, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8d70*/                   FMUL R29, R3.reuse, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8d80*/                   FSEL R57, R52, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8d90*/                   FMUL R132, R3, R132 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8da0*/                   FSEL R52, R28, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8db0*/                   IMAD.U32 R84, R92, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8dc0*/                   FSEL R28, R2, 1, P6 ;
        /*8dd0*/               @P6 FMUL R82, R82, 0.25 ;
        /*8de0*/                   MUFU.EX2 R142, R142 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8df0*/                   PRMT R143, R61, 0x7632, R143 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8e00*/              @!P4 FMUL R146, R146, 0.5 ;
        /*8e10*/                   FSETP.GT.AND P6, PT, R85, 8.50705917302346158658e+37, PT ;
        /*8e20*/              @!P3 FMUL R137, R137, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8e30*/                   PRMT R99, R10.reuse, 0x7632, R99 ;
        /*8e40*/                   IMAD.U32 R103, R10, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8e50*/                   FMUL R70, R3, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8e60*/                   FSEL R10, R132, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8e70*/                   IMAD.U32 R143, R143, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8e80*/                   FMUL R13, R3.reuse, R32 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8e90*/                   FMUL R132, R84, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8ea0*/                   FMUL R32, R3, R108 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8eb0*/                   MUFU.EX2 R84, R137 ;
        /*8ec0*/                   FMUL R143, R143, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8ed0*/                   FMUL R152, R3, R152 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8ee0*/               @P6 FMUL R85, R85, 0.25 ;
        /*8ef0*/                   MUFU.EX2 R146, R146 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f00*/                   FSEL R56, R32, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8f10*/              @!P1 FMUL R142, R142, R142 ;
        /*8f20*/                   FSEL R32, R2, 1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8f30*/                   IMAD.U32 R90, R5, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8f40*/                   FSETP.GEU.AND P6, PT, R143, -126, PT ;
        /*8f50*/                   FADD R174, R135, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8f60*/                   PRMT R91, R5, 0x7632, R91 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8f70*/                   FMUL R26, R3.reuse, R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*8f80*/                   FSEL R5, R152, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8f90*/                   FADD R152, R142, 1 ;
        /*8fa0*/              @!P3 FMUL R84, R84, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*8fb0*/                   PRMT R139, R60, 0x7632, R139 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8fc0*/                   FMUL R177, R3.reuse, R177 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*8fd0*/              @!P4 FMUL R146, R146, R146 ;
        /*8fe0*/                   FSETP.GT.AND P3, PT, R174, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*8ff0*/                   FMUL R12, R3.reuse, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9000*/                   FSETP.GT.AND P4, PT, R152, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*9010*/                   FMUL R14, R3.reuse, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9020*/                   PRMT R123, R94, 0x7632, R123 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*9030*/                   FMUL R50, R3.reuse, R40 ;
        /*9040*/                   FMUL R20, R3.reuse, R20 ;
        /*9050*/                   FMUL R49, R3.reuse, R41 ;
        /*9060*/                   FMUL R43, R3.reuse, R97 ;
        /*9070*/                   FMUL R40, R3, R96 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9080*/                   IMAD.U32 R121, R78, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9090*/              @!P6 FMUL R143, R143, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*90a0*/                   IMAD.U32 R139, R139, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*90b0*/                   FMUL R15, R3.reuse, R64 ;
        /*90c0*/                   FMUL R25, R3.reuse, R25 ;
        /*90d0*/                   FMUL R41, R3, R117 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*90e0*/                   PRMT R96, R17.reuse, 0x7632, R96 ;
        /*90f0*/                   IMAD.U32 R97, R17, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*9100*/                   FMUL R64, R3, R101 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9110*/                   IMAD.U32 R123, R123, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*9120*/                   FMUL R31, R3, R109 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9130*/                   IMAD.U32 R117, R76, 0x10000, RZ ;
        /*9140*/                   PRMT R35, R77, 0x7632, R35 ;
        /*9150*/                   IMAD.U32 R101, R11, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9160*/                   FSEL R17, R26, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9170*/                   FMUL R139, R139, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9180*/                   PRMT R100, R11, 0x7632, R100 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9190*/                   FMUL R121, R121, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*91a0*/                   FSEL R26, R177, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*91b0*/                   FMUL R134, R123, -1.4426950216293334961 ;
        /*91c0*/                   FSETP.GEU.AND P2, PT, R132, -126, PT ;
        /*91d0*/                   MUFU.EX2 R177, R143 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*91e0*/                   FSEL R11, R12, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*91f0*/                   FMUL R123, R117, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9200*/                   FSEL R12, R20, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9210*/                   IMAD.U32 R117, R35, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9220*/                   FSEL R20, R25, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*9230*/                   FMUL R157, R3, R157 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9240*/                   FSEL R25, R31, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9250*/               @P3 FMUL R174, R174, 0.25 ;
        /*9260*/                   FSEL R31, R2, 1, P3 ;
        /*9270*/               @P4 FMUL R152, R152, 0.25 ;
        /*9280*/                   FSEL R35, R2, 1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9290*/                   IMAD.U32 R114, R62.reuse, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*92a0*/                   FSETP.GEU.AND P3, PT, R139, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*92b0*/                   IMAD.U32 R131, R131, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*92c0*/                   FSETP.GEU.AND P4, PT, R121, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*92d0*/                   FMUL R21, R3.reuse, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*92e0*/                   PRMT R118, R62, 0x7632, R118 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*92f0*/                   FMUL R22, R3.reuse, R81 ;
        /*9300*/                   FMUL R59, R3, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9310*/                   FSEL R62, R157, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*9320*/                   FMUL R169, R3.reuse, R169 ;
        /*9330*/                   FMUL R83, R3.reuse, R168 ;
        /*9340*/                   FMUL R153, R3.reuse, R153 ;
        /*9350*/                   FMUL R149, R3.reuse, R149 ;
        /*9360*/                   FMUL R148, R3.reuse, R148 ;
        /*9370*/                   FMUL R145, R3.reuse, R145 ;
        /*9380*/                   FMUL R144, R3.reuse, R144 ;
        /*9390*/                   FMUL R141, R3.reuse, R141 ;
        /*93a0*/                   FMUL R140, R3.reuse, R140 ;
        /*93b0*/                   FMUL R33, R3.reuse, R33 ;
        /*93c0*/                   FMUL R173, R3.reuse, R173 ;
        /*93d0*/                   FMUL R172, R3.reuse, R172 ;
        /*93e0*/                   FMUL R156, R3.reuse, R156 ;
        /*93f0*/                   FMUL R37, R3.reuse, R37 ;
        /*9400*/                   FMUL R24, R3.reuse, R36 ;
        /*9410*/                   FMUL R53, R3.reuse, R53 ;
        /*9420*/                   FMUL R27, R3.reuse, R69 ;
        /*9430*/                   FMUL R58, R3.reuse, R68 ;
        /*9440*/                   FMUL R30, R3.reuse, R89 ;
        /*9450*/                   FMUL R55, R3.reuse, R88 ;
        /*9460*/                   FMUL R176, R3.reuse, R176 ;
        /*9470*/                   FMUL R161, R3.reuse, R161 ;
        /*9480*/                   FMUL R54, R3.reuse, R160 ;
        /*9490*/                   FMUL R38, R3.reuse, R73 ;
        /*94a0*/                   FMUL R39, R3.reuse, R72 ;
        /*94b0*/                   FMUL R42, R3.reuse, R116 ;
        /*94c0*/                   FMUL R125, R3.reuse, R125 ;
        /*94d0*/                   FMUL R124, R3.reuse, R124 ;
        /*94e0*/                   FMUL R165, R3, R165 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*94f0*/                   IMAD.U32 R138, R87, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9500*/                   FADD R157, R146, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*9510*/                   FMUL R3, R3, R164 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9520*/                   FMUL R131, R131, -1.4426950216293334961 ;
        /*9530*/              @!P2 FMUL R132, R132, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9540*/                   PRMT R112, R63.reuse, 0x7632, R112 ;
        /*9550*/                   IMAD.U32 R113, R63, 0x10000, RZ ;
        /*9560*/                   PRMT R98, R16.reuse, 0x7632, R98 ;
        /*9570*/                   IMAD.U32 R104, R16, 0x10000, RZ ;
        /*9580*/                   PRMT R127, R95, 0x7632, R127 ;
        /*9590*/                   IMAD.U32 R86, R93, 0x10000, RZ ;
        /*95a0*/                   PRMT R111, R44, 0x7632, R111 ;
        /*95b0*/                   IMAD.U32 R126, R94, 0x10000, RZ ;
        /*95c0*/                   PRMT R109, R45.reuse, 0x7632, R109 ;
        /*95d0*/                   IMAD.U32 R36, R44, 0x10000, RZ ;
        /*95e0*/                   PRMT R107, R46.reuse, 0x7632, R107 ;
        /*95f0*/                   IMAD.U32 R110, R45, 0x10000, RZ ;
        /*9600*/                   PRMT R73, R19, 0x7632, R73 ;
        /*9610*/                   IMAD.U32 R108, R46, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9620*/                   FSEL R69, R21, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9630*/                   IMAD.U32 R75, R19, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9640*/                   FSEL R63, R22, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9650*/                   FMUL R138, R138, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9660*/                   FSEL R16, R23, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9670*/              @!P6 FMUL R177, R177, R177 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9680*/                   PRMT R122, R78, 0x7632, R122 ;
        /*9690*/                   IMAD.U32 R119, R77, 0x10000, RZ ;
        /*96a0*/                   PRMT R120, R76, 0x7632, R120 ;
        /*96b0*/                   IMAD.U32 R115, R79.reuse, 0x10000, RZ ;
        /*96c0*/                   PRMT R116, R79, 0x7632, R116 ;
        /*96d0*/                   IMAD.U32 R105, R47.reuse, 0x10000, RZ ;
        /*96e0*/                   PRMT R106, R47, 0x7632, R106 ;
        /*96f0*/                   IMAD.U32 R95, R18.reuse, 0x10000, RZ ;
        /*9700*/                   PRMT R67, R18, 0x7632, R67 ;
        /*9710*/                   IMAD.U32 R93, R8.reuse, 0x10000, RZ ;
        /*9720*/                   PRMT R81, R8, 0x7632, R81 ;
        /*9730*/                   IMAD.U32 R87, R4.reuse, 0x10000, RZ ;
        /*9740*/                   PRMT R94, R4, 0x7632, R94 ;
        /*9750*/                   IMAD.U32 R72, R6.reuse, 0x10000, RZ ;
        /*9760*/                   PRMT R92, R6, 0x7632, R92 ;
        /*9770*/                   IMAD.U32 R89, R7.reuse, 0x10000, RZ ;
        /*9780*/                   PRMT R88, R7, 0x7632, R88 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9790*/              @!P3 FMUL R139, R139, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*97a0*/                   FSEL R19, R156, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*97b0*/              @!P4 FMUL R121, R121, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*97c0*/                   FSEL R21, R37, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*97d0*/                   MUFU.EX2 R156, R132 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*97e0*/                   FSEL R60, R24, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*97f0*/                   IMAD.U32 R122, R122, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9800*/                   FSEL R22, R53, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9810*/                   MUFU.EX2 R179, R139 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9820*/                   FSEL R23, R27, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9830*/                   FMUL R122, R122, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9840*/                   FSEL R45, R38, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9850*/                   MUFU.EX2 R121, R121 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9860*/                   FSEL R46, R39, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9870*/                   FMUL R137, R36, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9880*/                   FSEL R44, R40, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9890*/                   IMAD.U32 R120, R120, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*98a0*/                   FSETP.GT.AND P6, PT, R157, 8.50705917302346158658e+37, PT ;
        /*98b0*/              @!P2 FMUL R156, R156, R156 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*98c0*/                   FSEL R4, R169, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*98d0*/                   FADD R178, R130, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*98e0*/                   FSEL R83, R83, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*98f0*/              @!P3 FMUL R179, R179, R179 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9900*/                   FSEL R78, R153, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9910*/                   FADD R156, R156, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9920*/                   FSEL R79, R149, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9930*/              @!P4 FMUL R121, R121, R121 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9940*/                   FSEL R6, R148, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9950*/                   FMUL R117, R117, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9960*/                   FSEL R76, R145, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9970*/               @P6 FMUL R157, R157, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9980*/                   FSEL R7, R144, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9990*/                   FADD R166, R121, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*99a0*/                   FSEL R8, R141, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*99b0*/                   FMUL R141, R86, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*99c0*/                   FSEL R77, R140, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*99d0*/                   FMUL R140, R126, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*99e0*/                   FSEL R74, R74, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*99f0*/                   FMUL R126, R119, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9a00*/                   FSEL R71, R71, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9a10*/                   FADD R84, R84, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9a20*/                   FSEL R70, R70, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9a30*/                   IMAD.U32 R129, R111, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9a40*/                   FSEL R68, R33, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9a50*/                   IMAD.U32 R111, R67, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9a60*/                   FSEL R13, R13, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9a70*/                   FMUL R135, R34, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9a80*/                   FSEL R14, R14, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9a90*/                   FMUL R139, R114, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9aa0*/                   FSEL R66, R66, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9ab0*/                   IMAD.U32 R114, R73, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9ac0*/                   FSEL R15, R15, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9ad0*/                   IMAD.U32 R127, R127, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9ae0*/                   FSEL R64, R64, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9af0*/                   FMUL R119, R95, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9b00*/                   FSEL R18, R173, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9b10*/                   FMUL R95, R87, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9b20*/                   FSEL R61, R172, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9b30*/                   IMAD.U32 R94, R94, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9b40*/                   FSEL R59, R59, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9b50*/                   IMAD.U32 R91, R91, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9b60*/                   FSEL R58, R58, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9b70*/                   FMUL R121, R93, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9b80*/                   FSEL R24, R30, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9b90*/                   IMAD.U32 R93, R92, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9ba0*/                   FSEL R55, R55, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9bb0*/                   IMAD.U32 R130, R109, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9bc0*/                   FSEL R53, R176, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9bd0*/                   FADD R176, R133, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9be0*/                   FSEL R27, R161, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9bf0*/                   FMUL R133, R115, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9c00*/                   FSEL R54, R54, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9c10*/                   IMAD.U32 R115, R96, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9c20*/                   FSEL R51, R51, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9c30*/                   FMUL R96, R94, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9c40*/                   FSEL R49, R49, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9c50*/                   FMUL R109, R105, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9c60*/                   FSEL R50, R50, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9c70*/                   IMAD.U32 R118, R118, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9c80*/                   FSEL R47, R29, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9c90*/                   FADD R179, R179, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9ca0*/                   FSEL R43, R43, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9cb0*/                   FMUL R118, R118, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9cc0*/                   FSEL R41, R41, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9cd0*/                   FADD R177, R177, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9ce0*/                   FSEL R42, R42, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9cf0*/                   FMUL R108, R108, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9d00*/                   FSEL R39, R125, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9d10*/                   IMAD.U32 R125, R112, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9d20*/                   FSEL R40, R124, RZ, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9d30*/                   IMAD.U32 R112, R98, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9d40*/                   FSEL R37, R165, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9d50*/                   FMUL R98, R120, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*9d60*/                   FSEL R38, R3, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9d70*/                   FMUL R120, R75, -1.4426950216293334961 ;
        /*9d80*/                   FSETP.GEU.AND P0, PT, R131, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9d90*/                   IMAD.U32 R124, R116, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9da0*/                   FSETP.GEU.AND P5, PT, R138, -126, PT ;
        /*9db0*/                   FMUL R116, R97, -1.4426950216293334961 ;
        /*9dc0*/                   FSEL R36, R2, 1, P6 ;
        /*9dd0*/                   FMUL R97, R91, -1.4426950216293334961 ;
        /*9de0*/                   FSETP.GEU.AND P6, PT, R122, -126, PT ;
        /*9df0*/                   FMUL R125, R125, -1.4426950216293334961 ;
        /*9e00*/                   FSETP.GEU.AND P2, PT, R123, -126, PT ;
        /*9e10*/                   FMUL R130, R130, -1.4426950216293334961 ;
        /*9e20*/                   FSETP.GEU.AND P3, PT, R128, -126, PT ;
        /*9e30*/                   FMUL R110, R110, -1.4426950216293334961 ;
        /*9e40*/                   FSETP.GEU.AND P4, PT, R98, -126, PT ;
        /*9e50*/              @!P0 FMUL R131, R131, 0.5 ;
        /*9e60*/                   FSETP.GEU.AND P1, PT, R136, -126, PT ;
        /*9e70*/              @!P5 FMUL R138, R138, 0.5 ;
        /*9e80*/                   FMUL R129, R129, -1.4426950216293334961 ;
        /*9e90*/                   MUFU.EX2 R86, R131 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9ea0*/                   IMAD.U32 R132, R107, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9eb0*/              @!P6 FMUL R122, R122, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9ec0*/                   IMAD.U32 R107, R106, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9ed0*/                   MUFU.EX2 R138, R138 ;
        /*9ee0*/              @!P2 FMUL R123, R123, 0.5 ;
        /*9ef0*/              @!P3 FMUL R128, R128, 0.5 ;
        /*9f00*/                   FMUL R132, R132, -1.4426950216293334961 ;
        /*9f10*/                   MUFU.EX2 R122, R122 ;
        /*9f20*/              @!P4 FMUL R98, R98, 0.5 ;
        /*9f30*/                   FMUL R131, R127, -1.4426950216293334961 ;
        /*9f40*/              @!P1 FMUL R136, R136, 0.5 ;
        /*9f50*/                   MUFU.EX2 R123, R123 ;
        /*9f60*/                   FMUL R127, R72, -1.4426950216293334961 ;
        /*9f70*/              @!P0 FMUL R86, R86, R86 ;
        /*9f80*/                   FSETP.GT.AND P0, PT, R178, 8.50705917302346158658e+37, PT ;
        /*9f90*/                   MUFU.EX2 R128, R128 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*9fa0*/                   IMAD.U32 R72, R88, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*9fb0*/              @!P5 FMUL R138, R138, R138 ;
        /*9fc0*/                   FSETP.GT.AND P5, PT, R176, 8.50705917302346158658e+37, PT ;
        /*9fd0*/                   FADD R86, R86, 1 ;
        /*9fe0*/                   MUFU.EX2 R98, R98 ;
        /*9ff0*/                   FSEL R3, R2, 1, P0 ;
        /*a000*/                   FADD R172, R138, 1 ;
        /*a010*/              @!P6 FMUL R122, R122, R122 ;
        /*a020*/                   FSETP.GT.AND P6, PT, R166, 8.50705917302346158658e+37, PT ;
        /*a030*/              @!P2 FMUL R123, R123, R123 ;
        /*a040*/                   FSETP.GEU.AND P2, PT, R126, -126, PT ;
        /*a050*/               @P0 FMUL R178, R178, 0.25 ;
        /*a060*/                   FSETP.GT.AND P0, PT, R86, 8.50705917302346158658e+37, PT ;
        /*a070*/              @!P3 FMUL R128, R128, R128 ;
        /*a080*/                   FSEL R29, R2, 1, P5 ;
        /*a090*/               @P5 FMUL R176, R176, 0.25 ;
        /*a0a0*/                   FSETP.GT.AND P5, PT, R172, 8.50705917302346158658e+37, PT ;
        /*a0b0*/                   FADD R164, R123, 1 ;
        /*a0c0*/                   FSETP.GT.AND P3, PT, R156, 8.50705917302346158658e+37, PT ;
        /*a0d0*/              @!P4 FMUL R98, R98, R98 ;
        /*a0e0*/                   FSETP.GEU.AND P4, PT, R117, -126, PT ;
        /*a0f0*/               @P6 FMUL R166, R166, 0.25 ;
        /*a100*/                   FSEL R30, R2, 1, P0 ;
        /*a110*/              @!P2 FMUL R126, R126, 0.5 ;
        /*a120*/                   FSEL R75, R2, 1, P6 ;
        /*a130*/               @P0 FMUL R86, R86, 0.25 ;
        /*a140*/                   FSETP.GT.AND P0, PT, R84, 8.50705917302346158658e+37, PT ;
        /*a150*/                   FADD R170, R128, 1 ;
        /*a160*/                   FSETP.GT.AND P6, PT, R164, 8.50705917302346158658e+37, PT ;
        /*a170*/               @P5 FMUL R172, R172, 0.25 ;
        /*a180*/                   FSEL R33, R2, 1, P5 ;
        /*a190*/                   MUFU.EX2 R162, R126 ;
        /*a1a0*/                   FSETP.GEU.AND P5, PT, R141, -126, PT ;
        /*a1b0*/               @P3 FMUL R156, R156, 0.25 ;
        /*a1c0*/                   FSEL R67, R2, 1, P3 ;
        /*a1d0*/                   FADD R180, R98, 1 ;
        /*a1e0*/                   FSETP.GT.AND P3, PT, R170, 8.50705917302346158658e+37, PT ;
        /*a1f0*/              @!P4 FMUL R117, R117, 0.5 ;
        /*a200*/                   FADD R173, R122, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*a210*/                   IMAD.U32 R122, R81, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a220*/               @P0 FMUL R84, R84, 0.25 ;
        /*a230*/                   FSEL R34, R2, 1, P0 ;
        /*a240*/               @P6 FMUL R164, R164, 0.25 ;
        /*a250*/                   FSEL R81, R2, 1, P6 ;
        /*a260*/                   MUFU.EX2 R117, R117 ;
        /*a270*/                   FSETP.GEU.AND P0, PT, R140, -126, PT ;
        /*a280*/              @!P5 FMUL R141, R141, 0.5 ;
        /*a290*/                   FSETP.GT.AND P6, PT, R180, 8.50705917302346158658e+37, PT ;
        /*a2a0*/              @!P2 FMUL R162, R162, R162 ;
        /*a2b0*/               @P3 FMUL R170, R170, 0.25 ;
        /*a2c0*/                   FSEL R73, R2, 1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*a2d0*/                   IMAD.U32 R123, R80, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a2e0*/                   FSETP.GT.AND P3, PT, R173, 8.50705917302346158658e+37, PT ;
        /*a2f0*/                   FADD R162, R162, 1 ;
        /*a300*/                   MUFU.EX2 R141, R141 ;
        /*a310*/                   FSEL R87, R2, 1, P6 ;
        /*a320*/                   FMUL R128, R89, -1.4426950216293334961 ;
        /*a330*/                   FSETP.GEU.AND P2, PT, R134, -126, PT ;
        /*a340*/              @!P0 FMUL R140, R140, 0.5 ;
        /*a350*/              @!P4 FMUL R117, R117, R117 ;
        /*a360*/               @P6 FMUL R180, R180, 0.25 ;
        /*a370*/                   FSETP.GT.AND P6, PT, R162, 8.50705917302346158658e+37, PT ;
        /*a380*/                   MUFU.EX2 R136, R136 ;
        /*a390*/                   FSETP.GEU.AND P4, PT, R131, -126, PT ;
        /*a3a0*/                   FADD R181, R117, 1 ;
        /*a3b0*/               @P3 FMUL R173, R173, 0.25 ;
        /*a3c0*/                   MUFU.EX2 R140, R140 ;
        /*a3d0*/                   FSEL R80, R2, 1, P3 ;
        /*a3e0*/              @!P5 FMUL R141, R141, R141 ;
        /*a3f0*/                   FSETP.GEU.AND P3, PT, R135, -126, PT ;
        /*a400*/              @!P2 FMUL R134, R134, 0.5 ;
        /*a410*/                   FSETP.GEU.AND P5, PT, R95, -126, PT ;
        /*a420*/                   FADD R161, R141, 1 ;
        /*a430*/                   FSEL R89, R2, 1, P6 ;
        /*a440*/               @P6 FMUL R162, R162, 0.25 ;
        /*a450*/                   FSETP.GT.AND P6, PT, R181, 8.50705917302346158658e+37, PT ;
        /*a460*/              @!P4 FMUL R131, R131, 0.5 ;
        /*a470*/                   MUFU.EX2 R134, R134 ;
        /*a480*/              @!P1 FMUL R136, R136, R136 ;
        /*a490*/                   FSEL R88, R2, 1, P6 ;
        /*a4a0*/              @!P0 FMUL R140, R140, R140 ;
        /*a4b0*/                   FMUL R126, R90, -1.4426950216293334961 ;
        /*a4c0*/              @!P3 FMUL R135, R135, 0.5 ;
        /*a4d0*/                   MUFU.EX2 R131, R131 ;
        /*a4e0*/                   FADD R159, R140, 1 ;
        /*a4f0*/              @!P5 FMUL R95, R95, 0.5 ;
        /*a500*/                   FMUL R98, R93, -1.4426950216293334961 ;
        /*a510*/                   FADD R154, R136, 1 ;
        /*a520*/                   MUFU.EX2 R135, R135 ;
        /*a530*/               @P6 FMUL R181, R181, 0.25 ;
        /*a540*/                   FSETP.GT.AND P6, PT, R161, 8.50705917302346158658e+37, PT ;
        /*a550*/              @!P2 FMUL R134, R134, R134 ;
        /*a560*/                   FSETP.GT.AND P1, PT, R159, 8.50705917302346158658e+37, PT ;
        /*a570*/                   MUFU.EX2 R95, R95 ;
        /*a580*/                   FSEL R90, R2, 1, P6 ;
        /*a590*/                   FADD R165, R134, 1 ;
        /*a5a0*/                   FSEL R92, R2, 1, P1 ;
        /*a5b0*/              @!P4 FMUL R131, R131, R131 ;
        /*a5c0*/                   FSETP.GEU.AND P4, PT, R96, -126, PT ;
        /*a5d0*/                   FMUL R105, R72, -1.4426950216293334961 ;
        /*a5e0*/                   FSETP.GEU.AND P0, PT, R127, -126, PT ;
        /*a5f0*/                   FADD R163, R131, 1 ;
        /*a600*/              @!P3 FMUL R135, R135, R135 ;
        /*a610*/               @P6 FMUL R161, R161, 0.25 ;
        /*a620*/                   FSETP.GT.AND P6, PT, R165, 8.50705917302346158658e+37, PT ;
        /*a630*/               @P1 FMUL R159, R159, 0.25 ;
        /*a640*/                   FSETP.GEU.AND P1, PT, R97, -126, PT ;
        /*a650*/              @!P5 FMUL R95, R95, R95 ;
        /*a660*/                   FSETP.GT.AND P5, PT, R163, 8.50705917302346158658e+37, PT ;
        /*a670*/                   FADD R168, R135, 1 ;
        /*a680*/                   FSETP.GEU.AND P3, PT, R126, -126, PT ;
        /*a690*/              @!P4 FMUL R96, R96, 0.5 ;
        /*a6a0*/                   FSEL R94, R2, 1, P6 ;
        /*a6b0*/                   FADD R131, R95, 1 ;
        /*a6c0*/                   FSETP.GT.AND P2, PT, R168, 8.50705917302346158658e+37, PT ;
        /*a6d0*/                   MUFU.EX2 R93, R96 ;
        /*a6e0*/                   FMUL R138, R113, -1.4426950216293334961 ;
        /*a6f0*/               @P6 FMUL R165, R165, 0.25 ;
        /*a700*/                   FSETP.GEU.AND P6, PT, R98, -126, PT ;
        /*a710*/              @!P1 FMUL R97, R97, 0.5 ;
        /*a720*/                   FSEL R91, R2, 1, P2 ;
        /*a730*/               @P5 FMUL R163, R163, 0.25 ;
        /*a740*/                   FMUL R113, R104, -1.4426950216293334961 ;
        /*a750*/              @!P3 FMUL R126, R126, 0.5 ;
        /*a760*/                   FSEL R96, R2, 1, P5 ;
        /*a770*/                   MUFU.EX2 R97, R97 ;
        /*a780*/                   FSETP.GEU.AND P5, PT, R133, -126, PT ;
        /*a790*/               @P2 FMUL R168, R168, 0.25 ;
        /*a7a0*/                   FSETP.GT.AND P2, PT, R154, 8.50705917302346158658e+37, PT ;
        /*a7b0*/                   MUFU.EX2 R126, R126 ;
        /*a7c0*/                   FMUL R104, R124, -1.4426950216293334961 ;
        /*a7d0*/              @!P6 FMUL R98, R98, 0.5 ;
        /*a7e0*/                   FSEL R95, R2, 1, P2 ;
        /*a7f0*/              @!P0 FMUL R127, R127, 0.5 ;
        /*a800*/              @!P4 FMUL R93, R93, R93 ;
        /*a810*/                   FSETP.GEU.AND P4, PT, R128, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*a820*/                   IMAD.U32 R124, R99, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a830*/                   MUFU.EX2 R98, R98 ;
        /*a840*/                   FMUL R136, R102, -1.4426950216293334961 ;
        /*a850*/              @!P5 FMUL R133, R133, 0.5 ;
        /*a860*/              @!P1 FMUL R97, R97, R97 ;
        /*a870*/                   FSETP.GEU.AND P1, PT, R139, -126, PT ;
        /*a880*/               @P2 FMUL R154, R154, 0.25 ;
        /*a890*/                   MUFU.EX2 R160, R133 ;
        /*a8a0*/                   FSETP.GT.AND P2, PT, R131, 8.50705917302346158658e+37, PT ;
        /*a8b0*/              @!P3 FMUL R126, R126, R126 ;
        /*a8c0*/                   FSETP.GEU.AND P3, PT, R105, -126, PT ;
        /*a8d0*/                   MUFU.EX2 R127, R127 ;
        /*a8e0*/                   FSEL R72, R2, 1, P2 ;
        /*a8f0*/              @!P4 FMUL R128, R128, 0.5 ;
        /*a900*/                   FMUL R134, R101, -1.4426950216293334961 ;
        /*a910*/              @!P6 FMUL R98, R98, R98 ;
        /*a920*/                   FSETP.GEU.AND P6, PT, R118, -126, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 276
        /*a930*/                   IMAD.U32 R133, R100, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*a940*/              @!P1 FMUL R139, R139, 0.5 ;
        /*a950*/                   MUFU.EX2 R128, R128 ;
        /*a960*/                   FMUL R135, R103, -1.4426950216293334961 ;
        /*a970*/              @!P5 FMUL R160, R160, R160 ;
        /*a980*/                   FSETP.GT.AND P5, PT, R179, 8.50705917302346158658e+37, PT ;
        /*a990*/               @P2 FMUL R131, R131, 0.25 ;
        /*a9a0*/                   FSETP.GEU.AND P2, PT, R104, -126, PT ;
        /*a9b0*/                   MUFU.EX2 R139, R139 ;
        /*a9c0*/              @!P3 FMUL R105, R105, 0.5 ;
        /*a9d0*/                   FSEL R100, R2, 1, P5 ;
        /*a9e0*/              @!P0 FMUL R127, R127, R127 ;
        /*a9f0*/              @!P6 FMUL R118, R118, 0.5 ;
        /*aa00*/                   MUFU.EX2 R99, R105 ;
        /*aa10*/                   FSETP.GEU.AND P0, PT, R138, -126, PT ;
        /*aa20*/                   FADD R160, R160, 1 ;
        /*aa30*/              @!P4 FMUL R128, R128, R128 ;
        /*aa40*/                   FMUL R117, R112, -1.4426950216293334961 ;
        /*aa50*/               @P5 FMUL R179, R179, 0.25 ;
        /*aa60*/                   FSETP.GT.AND P5, PT, R177, 8.50705917302346158658e+37, PT ;
        /*aa70*/              @!P2 FMUL R104, R104, 0.5 ;
        /*aa80*/                   MUFU.EX2 R118, R118 ;
        /*aa90*/              @!P1 FMUL R139, R139, R139 ;
        /*aaa0*/                   FSEL R102, R2, 1, P5 ;
        /*aab0*/                   FMUL R133, R133, -1.4426950216293334961 ;
        /*aac0*/                   FSETP.GT.AND P4, PT, R160, 8.50705917302346158658e+37, PT ;
        /*aad0*/                   MUFU.EX2 R104, R104 ;
        /*aae0*/                   FADD R155, R139, 1 ;
        /*aaf0*/              @!P3 FMUL R99, R99, R99 ;
        /*ab00*/                   FSETP.GEU.AND P3, PT, R125, -126, PT ;
        /*ab10*/              @!P0 FMUL R138, R138, 0.5 ;
        /*ab20*/                   FSEL R101, R2, 1, P4 ;
        /*ab30*/               @P5 FMUL R177, R177, 0.25 ;
        /*ab40*/                   FSETP.GT.AND P5, PT, R155, 8.50705917302346158658e+37, PT ;
        /*ab50*/                   FADD R186, R127, 1 ;
        /*ab60*/              @!P6 FMUL R118, R118, R118 ;
        /*ab70*/                   FSETP.GEU.AND P6, PT, R108, -126, PT ;
        /*ab80*/                   MUFU.EX2 R138, R138 ;
        /*ab90*/               @P4 FMUL R160, R160, 0.25 ;
        /*aba0*/                   FSETP.GEU.AND P4, PT, R110, -126, PT ;
        /*abb0*/              @!P2 FMUL R104, R104, R104 ;
        /*abc0*/                   FSETP.GEU.AND P2, PT, R137, -126, PT ;
        /*abd0*/              @!P3 FMUL R125, R125, 0.5 ;
        /*abe0*/                   FADD R175, R118, 1 ;
        /*abf0*/                   FADD R182, R104, 1 ;
        /*ac00*/                   FSEL R104, R2, 1, P5 ;
        /*ac10*/               @P5 FMUL R155, R155, 0.25 ;
        /*ac20*/                   FSETP.GEU.AND P5, PT, R130, -126, PT ;
        /*ac30*/                   MUFU.EX2 R125, R125 ;
        /*ac40*/                   FSETP.GT.AND P1, PT, R182, 8.50705917302346158658e+37, PT ;
        /*ac50*/              @!P6 FMUL R108, R108, 0.5 ;
        /*ac60*/              @!P0 FMUL R138, R138, R138 ;
        /*ac70*/                   FSETP.GEU.AND P0, PT, R129, -126, PT ;
        /*ac80*/              @!P4 FMUL R110, R110, 0.5 ;
        /*ac90*/              @!P2 FMUL R137, R137, 0.5 ;
        /*aca0*/                   FADD R153, R138, 1 ;
        /*acb0*/                   MUFU.EX2 R108, R108 ;
        /*acc0*/                   FSEL R103, R2, 1, P1 ;
        /*acd0*/                   FMUL R118, R107, -1.4426950216293334961 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*ace0*/                   F2FP.BF16.F32.PACK_AB R4, R4, R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*acf0*/              @!P5 FMUL R130, R130, 0.5 ;
        /*ad00*/                   MUFU.EX2 R137, R137 ;
        /*ad10*/               @P1 FMUL R182, R182, 0.25 ;
        /*ad20*/                   FSETP.GT.AND P1, PT, R175, 8.50705917302346158658e+37, PT ;
        /*ad30*/              @!P3 FMUL R125, R125, R125 ;
        /*ad40*/                   FSETP.GT.AND P3, PT, R153, 8.50705917302346158658e+37, PT ;
        /*ad50*/                   MUFU.EX2 R130, R130 ;
        /*ad60*/              @!P0 FMUL R129, R129, 0.5 ;
        /*ad70*/                   FADD R171, R125, 1 ;
        /*ad80*/                   FSEL R105, R2, 1, P1 ;
        /*ad90*/                   MUFU.EX2 R110, R110 ;
        /*ada0*/              @!P6 FMUL R108, R108, R108 ;
        /*adb0*/                   FSEL R106, R2, 1, P3 ;
        /*adc0*/                   FADD R126, R126, 1 ;
        /*add0*/                   MUFU.EX2 R129, R129 ;
        /*ade0*/              @!P2 FMUL R137, R137, R137 ;
        /*adf0*/               @P1 FMUL R175, R175, 0.25 ;
        /*ae00*/                   FSETP.GEU.AND P2, PT, R109, -126, PT ;
        /*ae10*/                   FADD R144, R108, 1 ;
        /*ae20*/                   FSETP.GT.AND P1, PT, R171, 8.50705917302346158658e+37, PT ;
        /*ae30*/               @P3 FMUL R153, R153, 0.25 ;
        /*ae40*/                   FSETP.GEU.AND P3, PT, R132, -126, PT ;
        /*ae50*/              @!P5 FMUL R130, R130, R130 ;
        /*ae60*/                   FSETP.GT.AND P5, PT, R144, 8.50705917302346158658e+37, PT ;
        /*ae70*/              @!P4 FMUL R110, R110, R110 ;
        /*ae80*/                   FADD R151, R137, 1 ;
        /*ae90*/                   FSETP.GEU.AND P4, PT, R118, -126, PT ;
        /*aea0*/                   FADD R150, R130, 1 ;
        /*aeb0*/                   FSEL R107, R2, 1, P1 ;
        /*aec0*/              @!P0 FMUL R129, R129, R129 ;
        /*aed0*/              @!P2 FMUL R109, R109, 0.5 ;
        /*aee0*/                   FSETP.GEU.AND P0, PT, R113, -126, PT ;
        /*aef0*/               @P1 FMUL R171, R171, 0.25 ;
        /*af00*/                   FSETP.GT.AND P1, PT, R151, 8.50705917302346158658e+37, PT ;
        /*af10*/              @!P3 FMUL R132, R132, 0.5 ;
        /*af20*/                   MUFU.EX2 R112, R109 ;
        /*af30*/               @P5 FMUL R144, R144, 0.25 ;
        /*af40*/                   FADD R149, R110, 1 ;
        /*af50*/                   FSEL R108, R2, 1, P1 ;
        /*af60*/                   MUFU.EX2 R158, R132 ;
        /*af70*/              @!P4 FMUL R118, R118, 0.5 ;
        /*af80*/                   FMUL R137, R115, -1.4426950216293334961 ;
        /*af90*/                   FSETP.GT.AND P6, PT, R149, 8.50705917302346158658e+37, PT ;
        /*afa0*/                   FADD R169, R129, 1 ;
        /*afb0*/                   FSEL R109, R2, 1, P5 ;
        /*afc0*/              @!P0 FMUL R113, R113, 0.5 ;
        /*afd0*/                   FSETP.GEU.AND P5, PT, R117, -126, PT ;
        /*afe0*/               @P1 FMUL R151, R151, 0.25 ;
        /*aff0*/                   FSETP.GEU.AND P1, PT, R116, -126, PT ;
        /*b000*/                   MUFU.EX2 R118, R118 ;
        /*b010*/              @!P2 FMUL R112, R112, R112 ;
        /*b020*/                   FSETP.GEU.AND P2, PT, R119, -126, PT ;
        /*b030*/                   FMUL R132, R111, -1.4426950216293334961 ;
        /*b040*/              @!P3 FMUL R158, R158, R158 ;
        /*b050*/                   MUFU.EX2 R115, R113 ;
        /*b060*/                   FSETP.GT.AND P3, PT, R150, 8.50705917302346158658e+37, PT ;
        /*b070*/               @P6 FMUL R149, R149, 0.25 ;
        /*b080*/                   FADD R158, R158, 1 ;
        /*b090*/                   FSEL R110, R2, 1, P6 ;
        /*b0a0*/              @!P5 FMUL R117, R117, 0.5 ;
        /*b0b0*/                   FSETP.GT.AND P6, PT, R169, 8.50705917302346158658e+37, PT ;
        /*b0c0*/              @!P1 FMUL R116, R116, 0.5 ;
        /*b0d0*/                   FADD R147, R112, 1 ;
        /*b0e0*/              @!P4 FMUL R118, R118, R118 ;
        /*b0f0*/                   FSETP.GT.AND P4, PT, R158, 8.50705917302346158658e+37, PT ;
        /*b100*/                   MUFU.EX2 R117, R117 ;
        /*b110*/              @!P2 FMUL R119, R119, 0.5 ;
        /*b120*/                   FSEL R112, R2, 1, P3 ;
        /*b130*/              @!P0 FMUL R115, R115, R115 ;
        /*b140*/                   MUFU.EX2 R125, R116 ;
        /*b150*/               @P3 FMUL R150, R150, 0.25 ;
        /*b160*/                   FSETP.GT.AND P3, PT, R147, 8.50705917302346158658e+37, PT ;
        /*b170*/                   FADD R141, R115, 1 ;
        /*b180*/                   MUFU.EX2 R119, R119 ;
        /*b190*/               @P6 FMUL R169, R169, 0.25 ;
        /*b1a0*/                   FSEL R111, R2, 1, P6 ;
        /*b1b0*/                   FADD R113, R118, 1 ;
        /*b1c0*/                   FSETP.GEU.AND P6, PT, R120, -126, PT ;
        /*b1d0*/               @P4 FMUL R158, R158, 0.25 ;
        /*b1e0*/              @!P5 FMUL R117, R117, R117 ;
        /*b1f0*/                   FSEL R115, R2, 1, P4 ;
        /*b200*/                   FMUL R130, R114, -1.4426950216293334961 ;
        /*b210*/                   FSETP.GT.AND P4, PT, R141, 8.50705917302346158658e+37, PT ;
        /*b220*/                   FADD R117, R117, 1 ;
        /*b230*/              @!P1 FMUL R125, R125, R125 ;
        /*b240*/                   FSETP.GT.AND P0, PT, R113, 8.50705917302346158658e+37, PT ;
        /*b250*/               @P3 FMUL R147, R147, 0.25 ;
        /*b260*/                   FSEL R114, R2, 1, P3 ;
        /*b270*/              @!P2 FMUL R119, R119, R119 ;
        /*b280*/                   FSETP.GT.AND P1, PT, R117, 8.50705917302346158658e+37, PT ;
        /*b290*/              @!P6 FMUL R120, R120, 0.5 ;
        /*b2a0*/                   FSETP.GEU.AND P3, PT, R137, -126, PT ;
        /*b2b0*/                   FADD R140, R119, 1 ;
        /*b2c0*/                   FSEL R118, R2, 1, P4 ;
        /*b2d0*/                   FMUL R129, R122, -1.4426950216293334961 ;
        /*b2e0*/               @P4 FMUL R141, R141, 0.25 ;
        /*b2f0*/                   FSETP.GEU.AND P4, PT, R130, -126, PT ;
        /*b300*/                   MUFU.EX2 R120, R120 ;
        /*b310*/                   FSEL R119, R2.reuse, 1, P1 ;
        /*b320*/               @P0 FMUL R113, R113, 0.25 ;
        /*b330*/                   FSEL R116, R2, 1, P0 ;
        /*b340*/                   FADD R145, R125, 1 ;
        /*b350*/               @P1 FMUL R117, R117, 0.25 ;
        /*b360*/                   FSETP.GT.AND P1, PT, R140, 8.50705917302346158658e+37, PT ;
        /*b370*/              @!P3 FMUL R137, R137, 0.5 ;
        /*b380*/                   FSETP.GEU.AND P0, PT, R132, -126, PT ;
        /*b390*/                   FMUL R125, R123, -1.4426950216293334961 ;
        /*b3a0*/                   FSEL R123, R2, 1, P1 ;
        /*b3b0*/                   FMUL R122, R124, -1.4426950216293334961 ;
        /*b3c0*/              @!P4 FMUL R130, R130, 0.5 ;
        /*b3d0*/                   MUFU.EX2 R137, R137 ;
        /*b3e0*/              @!P6 FMUL R120, R120, R120 ;
        /*b3f0*/                   FSETP.GEU.AND P5, PT, R121, -126, PT ;
        /*b400*/                   FADD R127, R128, 1 ;
        /*b410*/                   FSETP.GT.AND P6, PT, R145, 8.50705917302346158658e+37, PT ;
        /*b420*/                   MUFU.EX2 R130, R130 ;
        /*b430*/               @P1 FMUL R140, R140, 0.25 ;
        /*b440*/                   FSETP.GEU.AND P1, PT, R129, -126, PT ;
        /*b450*/              @!P0 FMUL R132, R132, 0.5 ;
        /*b460*/                   FADD R143, R120, 1 ;
        /*b470*/                   FSEL R120, R2, 1, P6 ;
        /*b480*/                   MUFU.RCP R152, R152 ;
        /*b490*/                   FSETP.GEU.AND P2, PT, R136, -126, PT ;
        /*b4a0*/                   FADD R93, R93, 1 ;
        /*b4b0*/              @!P3 FMUL R137, R137, R137 ;
        /*b4c0*/                   FSETP.GT.AND P3, PT, R143, 8.50705917302346158658e+37, PT ;
        /*b4d0*/              @!P5 FMUL R121, R121, 0.5 ;
        /*b4e0*/               @P6 FMUL R145, R145, 0.25 ;
        /*b4f0*/                   FSETP.GEU.AND P6, PT, R135, -126, PT ;
        /*b500*/                   MUFU.EX2 R132, R132 ;
        /*b510*/              @!P1 FMUL R129, R129, 0.5 ;
        /*b520*/              @!P4 FMUL R130, R130, R130 ;
        /*b530*/                   FSETP.GEU.AND P4, PT, R125, -126, PT ;
        /*b540*/                   MUFU.EX2 R138, R121 ;
        /*b550*/                   FSEL R124, R2, 1, P3 ;
        /*b560*/              @!P2 FMUL R136, R136, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b570*/                   F2FP.BF16.F32.PACK_AB R5, R78, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b580*/                   MUFU.EX2 R129, R129 ;
        /*b590*/               @P3 FMUL R143, R143, 0.25 ;
        /*b5a0*/                   FSETP.GEU.AND P3, PT, R122, -126, PT ;
        /*b5b0*/                   FADD R167, R137, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b5c0*/                   F2FP.BF16.F32.PACK_AB R6, R79, R6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b5d0*/              @!P6 FMUL R135, R135, 0.5 ;
        /*b5e0*/              @!P0 FMUL R132, R132, R132 ;
        /*b5f0*/                   FSETP.GEU.AND P0, PT, R134, -126, PT ;
        /*b600*/              @!P4 FMUL R125, R125, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b610*/                   F2FP.BF16.F32.PACK_AB R7, R76, R7 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b620*/              @!P5 FMUL R138, R138, R138 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b630*/                   F2FP.BF16.F32.PACK_AB R19, R62, R19 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b640*/                   MUFU.EX2 R139, R136 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b650*/                   F2FP.BF16.F32.PACK_AB R8, R8, R77 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b660*/                   STS.128 [R184+UR8], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b670*/                   F2FP.BF16.F32.PACK_AB R9, R74, R9 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b680*/              @!P1 FMUL R129, R129, R129 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b690*/                   F2FP.BF16.F32.PACK_AB R10, R71, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b6a0*/                   MUFU.EX2 R135, R135 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b6b0*/                   F2FP.BF16.F32.PACK_AB R11, R70, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b6c0*/              @!P0 FMUL R134, R134, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b6d0*/                   F2FP.BF16.F32.PACK_AB R16, R63, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b6e0*/                   MUFU.EX2 R125, R125 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b6f0*/                   LOP3.LUT R62, R184, 0x10, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b700*/              @!P3 FMUL R122, R122, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b710*/                   F2FP.BF16.F32.PACK_AB R12, R69, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b720*/                   MUFU.EX2 R134, R134 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b730*/                   F2FP.BF16.F32.PACK_AB R13, R68, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b740*/                   STS.128 [R62+UR8], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b750*/                   F2FP.BF16.F32.PACK_AB R14, R14, R65 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b760*/                   FADD R148, R132, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b770*/                   F2FP.BF16.F32.PACK_AB R15, R66, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b780*/                   IMAD.SHL.U32 R68, R190, 0x10, RZ ;
        /*b790*/                   LOP3.LUT R63, R184, 0x20, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b7a0*/                   FADD R132, R138, 1 ;
        /*b7b0*/                   FSETP.GEU.AND P5, PT, R133, -126, PT ;
        /*b7c0*/                   MUFU.EX2 R122, R122 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b7d0*/                   F2FP.BF16.F32.PACK_AB R17, R64, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b7e0*/                   STS.128 [R63+UR8], R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b7f0*/                   FSETP.GT.AND P1, PT, R167, 8.50705917302346158658e+37, PT ;
        /*b800*/              @!P2 FMUL R139, R139, R139 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b810*/                   F2FP.BF16.F32.PACK_AB R18, R18, R61 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b820*/              @!P6 FMUL R135, R135, R135 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b830*/                   LOP3.LUT R64, R184, 0x30, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b840*/              @!P4 FMUL R125, R125, R125 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b850*/                   F2FP.BF16.F32.PACK_AB R20, R20, R59 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b860*/                   FADD R146, R130, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b870*/                   F2FP.BF16.F32.PACK_AB R21, R21, R60 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b880*/                   STS.128 [R64+UR8], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b890*/                   F2FP.BF16.F32.PACK_AB R22, R22, R57 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b8a0*/              @!P5 FMUL R133, R133, 0.5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b8b0*/                   F2FP.BF16.F32.PACK_AB R23, R23, R58 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b8c0*/               @P1 FMUL R167, R167, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b8d0*/                   F2FP.BF16.F32.PACK_AB R24, R24, R55 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b8e0*/                   MUFU.EX2 R121, R133 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b8f0*/                   LOP3.LUT R12, R184, 0x40, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b900*/                   FADD R135, R135, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b910*/                   F2FP.BF16.F32.PACK_AB R25, R25, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b920*/                   IMAD.SHL.U32 R61, R188, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b930*/                   F2FP.BF16.F32.PACK_AB R26, R26, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b940*/                   STS.128 [R12+UR8], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b950*/                   F2FP.BF16.F32.PACK_AB R27, R27, R54 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b960*/                   FADD R125, R125, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b970*/                   LOP3.LUT R13, R184, 0x50, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b980*/              @!P0 FMUL R134, R134, R134 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b990*/                   F2FP.BF16.F32.PACK_AB R4, R51, R52 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b9a0*/                   FADD R130, R139, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b9b0*/                   F2FP.BF16.F32.PACK_AB R5, R49, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*b9c0*/                   STS.128 [R13+UR8], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b9d0*/                   F2FP.BF16.F32.PACK_AB R6, R47, R48 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*b9e0*/                   FADD R142, R129, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*b9f0*/                   F2FP.BF16.F32.PACK_AB R7, R45, R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ba00*/              @!P3 FMUL R122, R122, R122 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*ba10*/                   LOP3.LUT R14, R184, 0x60, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ba20*/              @!P5 FMUL R121, R121, R121 ;
        /*ba30*/                   FSEL R136, R2, 1, P1 ;
        /*ba40*/                   MUFU.RCP R15, R150 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*ba50*/                   LOP3.LUT R68, R68, 0x70, RZ, 0xc0, !PT ;
        /*ba60*/                   STS.128 [R14+UR8], R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ba70*/                   FSETP.GT.AND P2, PT, R148, 8.50705917302346158658e+37, PT ;
        /*ba80*/                   FADD R133, R134, 1 ;
        /*ba90*/                   FSETP.GT.AND P1, PT, R132, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*baa0*/                   IMAD R68, R188, 0x80, R68 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*bab0*/                   F2FP.BF16.F32.PACK_AB R8, R43, R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bac0*/                   FADD R122, R122, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*bad0*/                   F2FP.BF16.F32.PACK_AB R9, R41, R42 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bae0*/                   FADD R121, R121, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*baf0*/                   F2FP.BF16.F32.PACK_AB R10, R39, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bb00*/                   MUFU.RCP R157, R157 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 275
        /*bb10*/                   F2FP.BF16.F32.PACK_AB R11, R37, R38 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bb20*/                   FADD R97, R97, 1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*bb30*/                   LOP3.LUT R184, R184, 0x70, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bb40*/               @P2 FMUL R148, R148, 0.25 ;
        /*bb50*/                   FSETP.GT.AND P6, PT, R146, 8.50705917302346158658e+37, PT ;
        /*bb60*/               @P1 FMUL R132, R132, 0.25 ;
        /*bb70*/                   FSETP.GT.AND P0, PT, R135, 8.50705917302346158658e+37, PT ;
        /*bb80*/                   MUFU.RCP R4, R117 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*bb90*/                   LOP3.LUT R61, R68, R61, RZ, 0x3c, !PT ;
        /*bba0*/                   STS.128 [R184+UR8], R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bbb0*/                   FSETP.GT.AND P3, PT, R125, 8.50705917302346158658e+37, PT ;
        /*bbc0*/                   FADD R98, R98, 1 ;
        /*bbd0*/                   FSEL R137, R2.reuse, 1, P2 ;
        /*bbe0*/                   FMUL R112, R15, R112 ;
        /*bbf0*/                   FSEL R139, R2, 1, P1 ;
        /*bc00*/                   MUFU.RCP R134, R132 ;
        /*bc10*/                   FSETP.GT.AND P2, PT, R130, 8.50705917302346158658e+37, PT ;
        /*bc20*/               @P6 FMUL R146, R146, 0.25 ;
        /*bc30*/                   FSETP.GT.AND P1, PT, R142, 8.50705917302346158658e+37, PT ;
        /*bc40*/               @P0 FMUL R135, R135, 0.25 ;
        /*bc50*/                   FSEL R138, R2, 1, P6 ;
        /*bc60*/                   FMUL R152, R152, R35 ;
        /*bc70*/                   FSETP.GT.AND P6, PT, R133, 8.50705917302346158658e+37, PT ;
        /*bc80*/               @P3 FMUL R125, R125, 0.25 ;
        /*bc90*/                   FSETP.GT.AND P5, PT, R122, 8.50705917302346158658e+37, PT ;
        /*bca0*/                   FMUL R119, R4, R119 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*bcb0*/                   NOP ;
        /*bcc0*/                   LDSM.16.M88.4 R4, [R61+UR8+0x80] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bcd0*/                   FSEL R12, R2, 1, P3 ;
        /*bce0*/                   MUFU.RCP R129, R135 ;
        /*bcf0*/                   FSETP.GT.AND P3, PT, R121, 8.50705917302346158658e+37, PT ;
        /*bd00*/               @P2 FMUL R130, R130, 0.25 ;
        /*bd10*/               @P1 FMUL R142, R142, 0.25 ;
        /*bd20*/                   FSEL R132, R2, 1, P1 ;
        /*bd30*/               @P6 FMUL R133, R133, 0.25 ;
        /*bd40*/                   FSETP.GT.AND P1, PT, R126, 8.50705917302346158658e+37, PT ;
        /*bd50*/               @P5 FMUL R122, R122, 0.25 ;
        /*bd60*/                   FSETP.GT.AND P4, PT, R186, 8.50705917302346158658e+37, PT ;
        /*bd70*/                   MUFU.RCP R9, R146 ;
        /*bd80*/                   FSEL R135, R2.reuse, 1, P2 ;
        /*bd90*/                   FMUL R157, R157, R36 ;
        /*bda0*/                   FSETP.GT.AND P2, PT, R127, 8.50705917302346158658e+37, PT ;
        /*bdb0*/                   FADD R99, R99, 1 ;
        /*bdc0*/                   FSEL R14, R2.reuse, 1, P0 ;
        /*bdd0*/               @P3 FMUL R121, R121, 0.25 ;
        /*bde0*/                   FSEL R15, R2.reuse, 1, P5 ;
        /*bdf0*/                   MUFU.RCP R133, R133 ;
        /*be00*/                   FSEL R16, R2, 1, P6 ;
        /*be10*/               @P1 FMUL R126, R126, 0.25 ;
        /*be20*/                   FSETP.GT.AND P0, PT, R93, 8.50705917302346158658e+37, PT ;
        /*be30*/               @P4 FMUL R186, R186, 0.25 ;
        /*be40*/                   FSETP.GT.AND P5, PT, R97, 8.50705917302346158658e+37, PT ;
        /*be50*/                   FMUL R129, R129, R14 ;
        /*be60*/                   FSETP.GT.AND P6, PT, R98, 8.50705917302346158658e+37, PT ;
        /*be70*/               @P2 FMUL R127, R127, 0.25 ;
        /*be80*/                   MUFU.RCP R13, R142 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*be90*/                   LOP3.LUT R38, R61, 0x210, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bea0*/                   FMUL R138, R9, R138 ;
        /*beb0*/                   FSEL R18, R2.reuse, 1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*bec0*/                   LDSM.16.M88.4 R8, [R61+UR8+0x100] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bed0*/                   FSEL R21, R2, 1, P1 ;
        /*bee0*/                   FMUL R134, R134, R139 ;
        /*bef0*/               @P0 FMUL R93, R93, 0.25 ;
        /*bf00*/                   MUFU.RCP R35, R125 ;
        /*bf10*/               @P5 FMUL R97, R97, 0.25 ;
        /*bf20*/                   FMUL R133, R133, R16 ;
        /*bf30*/               @P6 FMUL R98, R98, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*bf40*/                   IMAD.U32 R42, R4.reuse, 0x10000, RZ ;
        /*bf50*/                   PRMT R39, R4, 0x7632, R39 ;
        /*bf60*/                   IMAD.U32 R44, R5.reuse, 0x10000, RZ ;
        /*bf70*/                   PRMT R41, R5, 0x7632, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bf80*/                   MUFU.RCP R36, R122 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*bf90*/                   IMAD.U32 R46, R6.reuse, 0x10000, RZ ;
        /*bfa0*/                   PRMT R43, R6, 0x7632, R43 ;
        /*bfb0*/                   IMAD.U32 R48, R7.reuse, 0x10000, RZ ;
        /*bfc0*/                   PRMT R45, R7, 0x7632, R45 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bfd0*/                   FMUL R132, R13, R132 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*bfe0*/                   LDSM.16.M88.4 R4, [R38+UR8+0x180] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*bff0*/                   FSEL R23, R2.reuse, 1, P4 ;
        /*c000*/                   MUFU.RCP R37, R121 ;
        /*c010*/                   FSEL R20, R2.reuse, 1, P2 ;
        /*c020*/                   FMUL R35, R35, R12 ;
        /*c030*/                   FSEL R24, R2.reuse, 1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c040*/                   IMAD.U32 R39, R39, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c050*/                   FSEL R26, R2.reuse, 1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c060*/                   IMAD.U32 R43, R43, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c070*/                   FSEL R25, R2, 1, P6 ;
        /*c080*/                   MUFU.RCP R126, R126 ;
        /*c090*/                   FSETP.GT.AND P3, PT, R99, 8.50705917302346158658e+37, PT ;
        /*c0a0*/                   FMUL R36, R36, R15 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c0b0*/                   IMAD.U32 R41, R41, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*c0c0*/                   LDSM.16.M88.4 R12, [R61+UR8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c0d0*/                   FSEL R2, R2, 1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c0e0*/                   IMAD.U32 R45, R45, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c0f0*/                   MUFU.RCP R128, R186 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*c100*/                   LDSM.16.M88.4 R60, [R61+UR8+0x180] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c110*/                   FMUL R37, R37, R18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c120*/                   PRMT R56, R9, 0x7632, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*c130*/                   LDSM.16.M88.4 R16, [R38+UR8+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c140*/                   PRMT R59, R10.reuse, 0x7632, R59 ;
        /*c150*/                   IMAD.U32 R65, R10, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c160*/                   MUFU.RCP R127, R127 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c170*/                   IMAD.U32 R58, R9, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c180*/                   FMUL R126, R126, R21 ;
        /*c190*/               @P3 FMUL R99, R99, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c1a0*/                   PRMT R64, R11.reuse, 0x7632, R64 ;
        /*c1b0*/                   IMAD.U32 R69, R11, 0x10000, RZ ;
        /*c1c0*/                   PRMT R55, R8.reuse, 0x7632, R55 ;
        /*c1d0*/                   IMAD.U32 R57, R8, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c1e0*/                   MUFU.RCP R93, R93 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c1f0*/                   IMAD.U32 R64, R64, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c200*/                   FMUL R128, R128, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c210*/                   IMAD.U32 R55, R55, 0x10000, RZ ;
        /*c220*/                   FMUL R152, R152, R57 ;
        /*c230*/                   FMUL R157, R157, R58 ;
        /*c240*/                   PRMT R78, R4.reuse, 0x7632, R78 ;
        /*c250*/                   IMAD.U32 R79, R4, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c260*/                   MUFU.RCP R97, R97 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c270*/                   IMAD.U32 R4, R7, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c280*/                   FMUL R127, R127, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c290*/                   PRMT R83, R6.reuse, 0x7632, R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*c2a0*/                   LDSM.16.M88.4 R20, [R38+UR8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c2b0*/                   IMAD.U32 R6, R6, 0x10000, RZ ;
        /*c2c0*/                   FMUL R79, R134, R79 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c2d0*/                   MUFU.RCP R98, R98 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c2e0*/                   FMUL R129, R129, R6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c2f0*/                   FMUL R93, R93, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c300*/                   IMAD.U32 R83, R83, 0x10000, RZ ;
        /*c310*/                   PRMT R10, R14.reuse, 0x7632, R10 ;
        /*c320*/                   IMAD.U32 R11, R14, 0x10000, RZ ;
        /*c330*/                   PRMT R9, R13, 0x7632, R9 ;
        /*c340*/                   IMAD.U32 R40, R15.reuse, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c350*/                   MUFU.RCP R130, R130 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c360*/                   PRMT R14, R15, 0x7632, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c370*/                   FMUL R97, R97, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c380*/                   PRMT R70, R60.reuse, 0x7632, R70 ;
        /*c390*/                   IMAD.U32 R77, R60, 0x10000, RZ ;
        /*c3a0*/                   PRMT R47, R16, 0x7632, R47 ;
        /*c3b0*/                   IMAD.U32 R52, R18.reuse, 0x10000, RZ ;
        /*c3c0*/                   PRMT R51, R18, 0x7632, R51 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c3d0*/                   MUFU.RCP R177, R177 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c3e0*/                   PRMT R49, R17.reuse, 0x7632, R49 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c3f0*/                   FMUL R98, R98, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c400*/                   IMAD.U32 R50, R17, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*c410*/                   LDSM.16.M88.4 R24, [R38+UR8+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c420*/                   PRMT R53, R19, 0x7632, R53 ;
        /*c430*/                   IMAD.U32 R13, R13, 0x10000, RZ ;
        /*c440*/                   PRMT R60, R61, 0x7632, R60 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c450*/                   MUFU.RCP R164, R164 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c460*/                   PRMT R8, R12, 0x7632, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c470*/                   FMUL R130, R130, R135 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c480*/                   FMUL R135, R133, R4 ;
        /*c490*/                   IMAD.U32 R38, R16, 0x10000, RZ ;
        /*c4a0*/                   PRMT R76, R63, 0x7632, R76 ;
        /*c4b0*/                   IMAD.U32 R4, R47, 0x10000, RZ ;
        /*c4c0*/                   PRMT R74, R62, 0x7632, R74 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c4d0*/                   MUFU.RCP R178, R178 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c4e0*/                   IMAD.U32 R12, R12, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c4f0*/                   FMUL R102, R177, R102 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c500*/                   IMAD.U32 R8, R8, 0x10000, RZ ;
        /*c510*/                   PRMT R18, R22, 0x7632, R18 ;
        /*c520*/                   IMAD.U32 R17, R20.reuse, 0x10000, RZ ;
        /*c530*/                   PRMT R15, R20, 0x7632, R15 ;
        /*c540*/                   IMAD.U32 R51, R51, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c550*/                   MUFU.RCP R189, R82 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c560*/                   PRMT R20, R23, 0x7632, R20 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c570*/                   FMUL R81, R164, R81 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c580*/                   IMAD.U32 R6, R15, 0x10000, RZ ;
        /*c590*/                   PRMT R16, R21.reuse, 0x7632, R16 ;
        /*c5a0*/                   IMAD.U32 R21, R21, 0x10000, RZ ;
        /*c5b0*/                   FMUL R81, R81, R38 ;
        /*c5c0*/                   FMUL R93, R93, R6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c5d0*/                   MUFU.RCP R165, R165 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c5e0*/                   PRMT R82, R5.reuse, 0x7632, R82 ;
        /*c5f0*/                   IMAD.U32 R5, R5, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c600*/                   FMUL R3, R178, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c610*/                   IMAD.U32 R6, R53, 0x10000, RZ ;
        /*c620*/                   FMUL R126, R126, R21 ;
        /*c630*/                   FMUL R130, R130, R5 ;
        /*c640*/                   IMAD.U32 R5, R56, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c650*/                   MUFU.RCP R180, R180 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c660*/                   FMUL R3, R3, R42 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c670*/                   FMUL R28, R189, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c680*/                   FMUL R102, R102, R5 ;
        /*c690*/                   IMAD.U32 R5, R10, 0x10000, RZ ;
        /*c6a0*/                   FMUL R36, R36, R83 ;
        /*c6b0*/                   FMUL R38, R28, R39 ;
        /*c6c0*/                   IMAD.U32 R71, R24, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c6d0*/                   MUFU.RCP R85, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c6e0*/                   IMAD.U32 R10, R59, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c6f0*/                   FMUL R94, R165, R94 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c700*/                   IMAD.U32 R16, R16, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*c710*/                   F2FP.BF16.F32.PACK_AB R134, R36, R129 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c720*/                   IMAD.U32 R49, R49, 0x10000, RZ ;
        /*c730*/                   FMUL R39, R94, R5 ;
        /*c740*/                   IMAD.U32 R5, R18, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c750*/                   MUFU.RCP R168, R168 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c760*/                   FMUL R97, R97, R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c770*/                   FMUL R87, R180, R87 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c780*/                   IMAD.U32 R61, R61, 0x10000, RZ ;
        /*c790*/                   IMAD.U32 R62, R62, 0x10000, RZ ;
        /*c7a0*/                   FMUL R42, R87, R4 ;
        /*c7b0*/                   IMAD.U32 R4, R9, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c7c0*/                   MUFU.RCP R66, R175 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c7d0*/                   IMAD.U32 R63, R63, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c7e0*/                   FMUL R32, R85, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c7f0*/                   IMAD.U32 R70, R70, 0x10000, RZ ;
        /*c800*/                   IMAD.U32 R74, R74, 0x10000, RZ ;
        /*c810*/                   FMUL R32, R32, R43 ;
        /*c820*/                   FMUL R43, R98, R5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c830*/                   MUFU.RCP R68, R171 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c840*/                   IMAD.U32 R82, R82, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c850*/                   FMUL R91, R168, R91 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c860*/                   FMUL R70, R119, R70 ;
        /*c870*/                   FMUL R35, R35, R82 ;
        /*c880*/                   FMUL R91, R91, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c890*/                   MUFU.RCP R144, R144 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 287
        /*c8a0*/                   LDC.64 R4, c[0x0][0x408] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c8b0*/                   FMUL R105, R66, R105 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c8c0*/                   PRMT R66, R26.reuse, 0x7632, R66 ;
        /*c8d0*/                   IMAD.U32 R26, R26, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*c8e0*/                   F2FP.BF16.F32.PACK_AB R133, R35, R130 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c8f0*/                   MUFU.RCP R147, R147 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c900*/                   IMAD.U32 R66, R66, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c910*/                   FMUL R107, R68, R107 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c920*/                   PRMT R68, R27.reuse, 0x7632, R68 ;
        /*c930*/                   IMAD.U32 R27, R27, 0x10000, RZ ;
        /*c940*/                   FMUL R64, R107, R64 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c950*/                   MUFU.RCP R185, R86 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c960*/                   IMAD.U32 R9, R68, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c970*/                   FMUL R109, R144, R109 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c980*/                   FMUL R109, R109, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c990*/                   MUFU.RCP R163, R163 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 287
        /*c9a0*/                   IMAD R4, R4, UR21, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c9b0*/                   FMUL R114, R147, R114 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*c9c0*/                   FMUL R114, R114, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c9d0*/                   MUFU.RCP R54, R169 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*c9e0*/                   LDC.64 R26, c[0x0][0x3c8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*c9f0*/                   FMUL R30, R185, R30 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ca00*/                   FMUL R30, R30, R41 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ca10*/                   MUFU.RCP R99, R99 ;
        /*ca20*/                   FMUL R96, R163, R96 ;
        /*ca30*/                   MUFU.RCP R174, R174 ;
        /*ca40*/                   FMUL R111, R54, R111 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ca50*/                   IMAD.U32 R54, R19, 0x10000, RZ ;
        /*ca60*/                   IMAD.U32 R19, R22, 0x10000, RZ ;
        /*ca70*/                   IMAD.U32 R22, R23, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ca80*/                   MUFU.RCP R183, R84 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ca90*/                   PRMT R23, R24, 0x7632, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*caa0*/                   FMUL R2, R99, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cab0*/                   PRMT R24, R25.reuse, 0x7632, R24 ;
        /*cac0*/                   FMUL R128, R128, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cad0*/                   LEA R26, P0, R4, R26, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cae0*/                   IMAD.U32 R25, R25, 0x10000, RZ ;
        /*caf0*/                   FMUL R127, R127, R22 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cb00*/                   MUFU.RCP R159, R159 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cb10*/                   PRMT R84, R7, 0x7632, R84 ;
        /*cb20*/                   IMAD.U32 R7, R14, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cb30*/                   FMUL R31, R174, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cb40*/                   FMUL R41, R96, R7 ;
        /*cb50*/                   IMAD.U32 R7, R20, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cb60*/                   MUFU.RCP R161, R161 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cb70*/                   FMUL R31, R31, R46 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cb80*/                   FMUL R34, R183, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cb90*/                   FMUL R28, R2, R7 ;
        /*cba0*/                   IMAD.U32 R2, R23, 0x10000, RZ ;
        /*cbb0*/                   IMAD.U32 R7, R24, 0x10000, RZ ;
        /*cbc0*/                   FMUL R34, R34, R45 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cbd0*/                   MUFU.RCP R182, R182 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cbe0*/                   IMAD.U32 R84, R84, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cbf0*/                   FMUL R92, R159, R92 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cc00*/                   FMUL R46, R111, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*cc10*/                   IMAD R2, R5, UR22, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cc20*/                   FMUL R45, R112, R7 ;
        /*cc30*/                   FMUL R84, R37, R84 ;
        /*cc40*/                   FMUL R92, R92, R11 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cc50*/                   MUFU.RCP R131, R131 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cc60*/                   IMAD.U32 R7, R60, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cc70*/                   FMUL R90, R161, R90 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cc80*/                   LEA.HI.X.SX32 R37, R4, R27, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cc90*/                   IMAD.U32 R11, R78, 0x10000, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*cca0*/                   F2FP.BF16.F32.PACK_AB R135, R84, R135 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*ccb0*/                   IMAD R4, R5.reuse, 0x2, R2.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ccc0*/                   FMUL R90, R90, R13 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ccd0*/                   MUFU.RCP R167, R167 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cce0*/                   IMAD.SHL.U32 R13, R2, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ccf0*/                   FMUL R103, R182, R103 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cd00*/                   FMUL R132, R132, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*cd10*/                   IMAD R11, R5, 0x6, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cd20*/                   FMUL R103, R103, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*cd30*/                   IMAD R6, R5.reuse, 0x3, R2.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cd40*/                   MUFU.RCP R156, R156 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*cd50*/                   IMAD R23, R5, 0x7, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cd60*/                   FMUL R72, R131, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cd70*/                   IMAD.SHL.U32 R19, R6, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*cd80*/                   F2FP.BF16.F32.PACK_AB R132, R132, R79 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cd90*/                   IMAD.HI R6, R6, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cda0*/                   FMUL R72, R72, R17 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cdb0*/                   MUFU.RCP R113, R113 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cdc0*/                   IMAD.SHL.U32 R17, R4.reuse, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cdd0*/                   FMUL R136, R167, R136 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cde0*/                   IMAD.HI R4, R4, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cdf0*/                   FMUL R136, R136, R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*ce00*/                   IMAD R7, R5, 0x4, R2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ce10*/                   MUFU.RCP R154, R154 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ce20*/                   IADD3 R16, P4, P5, R0, R17, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ce30*/                   FMUL R67, R156, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ce40*/                   IMAD.SHL.U32 R21, R7.reuse, 0x2, RZ ;
        /*ce50*/                   IMAD.HI R7, R7, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ce60*/                   FMUL R67, R67, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ce70*/                   IADD3 R12, P0, P1, R0.reuse, R13, R26.reuse ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*ce80*/                   MUFU.RCP R149, R149 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ce90*/                   IMAD.SHL.U32 R27, R23, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cea0*/                   FMUL R116, R113, R116 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*ceb0*/                   IADD3 R20, P2, P3, R0, R21, R26 ;
        /*cec0*/                   IADD3.X R17, PT, PT, RZ, R4, R37, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*ced0*/                   FMUL R47, R116, R9 ;
        /*cee0*/                   IMAD.U32 R9, R76, 0x10000, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cef0*/                   MUFU.RCP R170, R170 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cf00*/                   LEA R14, P4, R5, R12, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cf10*/                   FMUL R95, R154, R95 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cf20*/                   FMUL R154, R105, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 288
        /*cf30*/                   IMAD R10, R5, 0x5, R2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cf40*/                   FMUL R138, R138, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cf50*/                   IMAD.HI R2, R2, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cf60*/                   FMUL R40, R95, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cf70*/                   MUFU.RCP R176, R176 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cf80*/                   IADD3.X R21, PT, PT, RZ, R7, R37.reuse, P2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cf90*/                   FMUL R110, R149, R110 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cfa0*/                   IADD3.X R13, PT, PT, RZ, R2, R37.reuse, P0, P1 ;
        /*cfb0*/                   IMAD.SHL.U32 R9, R10, 0x2, RZ ;
        /*cfc0*/                   IADD3 R18, P0, P1, R0, R19, R26.reuse ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*cfd0*/                   FMUL R110, R110, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*cfe0*/                   IMAD.SHL.U32 R25, R11.reuse, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*cff0*/                   MUFU.RCP R172, R172 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d000*/                   IADD3.X R19, PT, PT, RZ, R6, R37, P0, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d010*/                   FMUL R73, R170, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d020*/                   IADD3 R22, P6, P5, R0.reuse, R9, R26.reuse ;
        /*d030*/                   IMAD.HI R2, R11, 0x2, RZ ;
        /*d040*/                   IADD3 R24, P0, P1, R0, R25, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d050*/                   FMUL R8, R73, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d060*/                   IADD3 R26, P2, P3, R0, R27, R26 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d070*/                   MUFU.RCP R166, R166 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d080*/                   LEA.HI.X.SX32 R15, R5, R13, 0x1, P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d090*/                   FMUL R29, R176, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d0a0*/                   F2FP.BF16.F32.PACK_AB R4, R8, R67 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d0b0*/                   IMAD.HI R0, R10, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d0c0*/                   F2FP.BF16.F32.PACK_AB R5, R91, R90 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d0d0*/                   FMUL R29, R29, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d0e0*/                   F2FP.BF16.F32.PACK_AB R6, R39, R92 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d0f0*/                   MUFU.RCP R162, R162 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d100*/                   F2FP.BF16.F32.PACK_AB R7, R41, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d110*/                   FMUL R33, R172, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d120*/                   F2FP.BF16.F32.PACK_AB R8, R93, R72 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d130*/                   IMAD.HI R27, R23, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d140*/                   F2FP.BF16.F32.PACK_AB R9, R97, R126 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d150*/                   FMUL R33, R33, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d160*/                   F2FP.BF16.F32.PACK_AB R10, R43, R128 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d170*/                   MUFU.RCP R160, R160 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d180*/                   F2FP.BF16.F32.PACK_AB R11, R28, R127 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d190*/                   FMUL R75, R166, R75 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d1a0*/                   F2FP.BF16.F32.PACK_AB R29, R30, R29 ;
        /*d1b0*/                   STG.E.128 desc[UR16][R12.64], R4 ;
        /*d1c0*/                   F2FP.BF16.F32.PACK_AB R30, R32, R31 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d1d0*/                   FMUL R75, R75, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d1e0*/                   F2FP.BF16.F32.PACK_AB R28, R38, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d1f0*/                   MUFU.RCP R173, R173 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d200*/                   F2FP.BF16.F32.PACK_AB R31, R34, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d210*/                   FMUL R89, R162, R89 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d220*/                   IADD3.X R23, PT, PT, RZ, R0, R37.reuse, P6, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d230*/                   STG.E.128 desc[UR16][R14.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d240*/                   IADD3.X R25, PT, PT, RZ, R2, R37.reuse, P0, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d250*/                   FMUL R89, R89, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 286
        /*d260*/                   IADD3.X R27, PT, PT, RZ, R27, R37, P2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d270*/                   MUFU.RCP R181, R181 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d280*/                   STG.E.128 desc[UR16][R16.64], R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d290*/                   FMUL R101, R160, R101 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d2a0*/                   FMUL R54, R101, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d2b0*/                   F2FP.BF16.F32.PACK_AB R5, R45, R110 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d2c0*/                   MUFU.RCP R155, R155 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d2d0*/                   F2FP.BF16.F32.PACK_AB R7, R47, R114 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d2e0*/                   FMUL R80, R173, R80 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d2f0*/                   F2FP.BF16.F32.PACK_AB R91, R103, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d300*/                   FMUL R80, R80, R51 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d310*/                   MUFU.RCP R153, R153 ;
        /*d320*/                   FMUL R88, R181, R88 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d330*/                   F2FP.BF16.F32.PACK_AB R90, R80, R75 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d340*/                   FMUL R44, R88, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d350*/                   F2FP.BF16.F32.PACK_AB R88, R42, R81 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d360*/                   MUFU.RCP R179, R179 ;
        /*d370*/                   FMUL R104, R155, R104 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d380*/                   F2FP.BF16.F32.PACK_AB R89, R44, R89 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d390*/                   FMUL R65, R104, R65 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d3a0*/                   MUFU.RCP R151, R151 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d3b0*/                   STG.E.128 desc[UR16][R18.64], R88 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d3c0*/                   FMUL R106, R153, R106 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d3d0*/                   F2FP.BF16.F32.PACK_AB R153, R102, R157 ;
        /*d3e0*/                   F2FP.BF16.F32.PACK_AB R154, R154, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d3f0*/                   FMUL R69, R106, R69 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d400*/                   MUFU.RCP R158, R158 ;
        /*d410*/                   FMUL R100, R179, R100 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d420*/                   F2FP.BF16.F32.PACK_AB R155, R64, R69 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d430*/                   FMUL R55, R100, R55 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d440*/                   MUFU.RCP R141, R141 ;
        /*d450*/                   FMUL R108, R151, R108 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d460*/                   F2FP.BF16.F32.PACK_AB R152, R55, R152 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d470*/                   FMUL R71, R108, R71 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d480*/                   MUFU.RCP R145, R145 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d490*/                   STG.E.128 desc[UR16][R20.64], R152 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d4a0*/                   FMUL R115, R158, R115 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d4b0*/                   F2FP.BF16.F32.PACK_AB R4, R46, R71 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d4c0*/                   FMUL R66, R115, R66 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d4d0*/                   MUFU.RCP R140, R140 ;
        /*d4e0*/                   FMUL R118, R141, R118 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d4f0*/                   F2FP.BF16.F32.PACK_AB R6, R66, R109 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d500*/                   FMUL R77, R118, R77 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d510*/                   MUFU.RCP R143, R143 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d520*/                   STG.E.128 desc[UR16][R22.64], R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d530*/                   FMUL R120, R145, R120 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d540*/                   F2FP.BF16.F32.PACK_AB R8, R70, R77 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d550*/                   FMUL R61, R120, R61 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d560*/                   MUFU.RCP R148, R148 ;
        /*d570*/                   FMUL R123, R140, R123 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d580*/                   F2FP.BF16.F32.PACK_AB R9, R136, R61 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d590*/                   FMUL R62, R123, R62 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d5a0*/                   FMUL R124, R143, R124 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d5b0*/                   FMUL R63, R124, R63 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 50
        /*d5c0*/                   FMUL R137, R148, R137 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d5d0*/                   F2FP.BF16.F32.PACK_AB R11, R138, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 284
        /*d5e0*/                   FMUL R137, R137, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 285
        /*d5f0*/                   F2FP.BF16.F32.PACK_AB R10, R137, R62 ;
        /*d600*/                   STG.E.128 desc[UR16][R24.64], R8 ;
        /*d610*/                   STG.E.128 desc[UR16][R26.64], R132 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*d620*/                   EXIT ;
.L_x_3:
        /*d630*/                   BRA `(.L_x_3);
        /*d640*/                   NOP;
        /*d650*/                   NOP;
        /*d660*/                   NOP;
        /*d670*/                   NOP;
        /*d680*/                   NOP;
        /*d690*/                   NOP;
        /*d6a0*/                   NOP;
        /*d6b0*/                   NOP;
        /*d6c0*/                   NOP;
        /*d6d0*/                   NOP;
        /*d6e0*/                   NOP;
        /*d6f0*/                   NOP;
.L_x_4:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
