// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/nvidia/ops/qsa.py
// PTX ptx/triton/_qsa_sparse_paged_gqa_splitk_kernel/fb0a759c.ptx
// PTX SHA-256 8cac99f8ad9426862ad66d40f9b8907109f827703f3081d5ed437bd01344fc36
// Resources are 94 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 37632 dynamic shared bytes/CTA at launch.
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
        /*0010*/                   S2UR UR12, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0020*/                   LDCU.64 UR4, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*0030*/                   S2R R0, SR_TID.X ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 140
        /*0040*/                   ACQBULK ;
        /*0050*/                   LDCU.64 UR10, c[0x0][0x358] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 137
        /*0060*/                   S2R R2, SR_CTAID.Y ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0070*/                   LDC R7, c[0x0][0x400] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*0080*/                   LDCU.64 UR6, c[0x0][0x3e0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0090*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*00a0*/                   LDC.64 R86, c[0x0][0x398] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*00b0*/                   IMAD.MOV.U32 R44, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*00c0*/                   LDCU.64 UR14, c[0x0][0x388] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*00d0*/                   IMAD.MOV.U32 R23, RZ, RZ, -0x1 ;
        /*00e0*/                   IMAD.MOV.U32 R37, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*00f0*/                   LDCU.64 UR16, c[0x0][0x390] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0100*/                   IMAD.MOV.U32 R43, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 193
        /*0110*/                   LDC R46, c[0x0][0x420] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0120*/                   ULEA UR4, UP0, UR12, UR4, 0x3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0130*/                   IMAD.MOV.U32 R42, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*0140*/                   LDCU UR13, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 147
        /*0150*/                   ULEA.HI.X UR5, UR12, UR5, URZ, 0x3, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 148
        /*0160*/                   IMAD.U32 R4, RZ, RZ, UR4 ;
        /*0170*/                   IMAD.U32 R5, RZ, RZ, UR5 ;
        /*0180*/                   LDG.E R4, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*0190*/                   SHF.R.U32.HI R60, RZ, 0x5, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*01a0*/                   IMAD.SHL.U32 R3, R2, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 156
        /*01b0*/                   UIMAD UR4, UR12, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*01c0*/                   LOP3.LUT R62, R0, 0x1f, RZ, 0xc0, !PT ;
        /*01d0*/                   SGXT.U32 R60, R60, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*01e0*/                   ULEA UR5, UP0, UR4, UR8, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*01f0*/                   LOP3.LUT R74, R0, 0x60, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0200*/                   IMAD.MOV.U32 R41, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0210*/                   LOP3.LUT R6, R60.reuse, R3, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0220*/                   ULEA.HI.X.SX32 UR4, UR4, UR9, 0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0230*/                   LOP3.LUT R3, R60, 0x4, R3, 0xfe, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0240*/                   IMAD.MOV.U32 R33, RZ, RZ, -0x1 ;
	// Read one grouped query per split. This load precedes the tile loop even when a split has no live tiles.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0250*/                   SHF.R.U32.HI R8, RZ, 0x1, R74 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0260*/                   IMAD R6, R6, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*0270*/                   LDCU UR8, c[0x0][0x3ec] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0280*/                   IMAD R3, R3, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0290*/                   LEA R12, P0, R6.reuse, UR5, 0x1 ;
	// Resolve request and live selected-token count. Physical-selection and logical-selection specializations have different addressing.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*02a0*/                   LDCU.64 UR6, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*02b0*/                   LEA R16, P1, R3.reuse, UR5, 0x1 ;
        /*02c0*/                   LEA.HI.X.SX32 R13, R6, UR4, 0x1, P0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*02d0*/                   IMAD.SHL.U32 R6, R62, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*02e0*/                   LEA.HI.X.SX32 R17, R3, UR4, 0x1, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*02f0*/                   IMAD.MOV.U32 R29, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*0300*/                   LDCU UR9, c[0x0][0x41c] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 155
        /*0310*/                   IMAD.WIDE.U32 R12, R6, 0x2, R12 ;
        /*0320*/                   IMAD.WIDE.U32 R16, R6, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 157
        /*0330*/                   LDG.E.128 R12, desc[UR10][R12.64] ;
        /*0340*/                   LDG.E.128 R16, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0350*/                   S2UR UR5, SR_CgaCtaId ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0360*/                   LOP3.LUT P0, RZ, R0, 0x60, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0370*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*0380*/                   S2R R3, SR_CTAID.Z ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0390*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*03a0*/                   ULEA UR5, UP0, UR12, UR6, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*03b0*/                   LEA R78, R62, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*03c0*/                   IMAD.SHL.U32 R73, R3, 0x20, RZ ;
        /*03d0*/                   LOP3.LUT R10, R73, 0x1f, R0, 0xf8, !PT ;
        /*03e0*/                   LOP3.LUT R36, R60.reuse, 0x8, R73.reuse, 0xfe, !PT ;
        /*03f0*/                   LOP3.LUT R22, R60.reuse, R73, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 141
        /*0400*/                   ULEA.HI.X UR6, UR12, UR7, URZ, 0x2, UP0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0410*/                   LOP3.LUT R38, R60, 0x10, R73.reuse, 0xfe, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0420*/                   IMAD.MOV.U32 R27, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0430*/                   IADD3 R4, PT, PT, R4, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0440*/                   IMAD.MOV.U32 R26, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0450*/                   LOP3.LUT R28, R60.reuse, 0x4, R73.reuse, 0xfe, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0460*/                   IMAD.MOV.U32 R25, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*0470*/                   IMNMX R4, RZ, R4, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0480*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0490*/                   LOP3.LUT R24, R60.reuse, 0xc, R73.reuse, 0xfe, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*04a0*/                   IMAD.MOV.U32 R32, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 242
        /*04b0*/                   SHF.R.U32.HI R5, RZ, 0x2, R4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*04c0*/                   IMAD.MOV.U32 R35, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*04d0*/                   LOP3.LUT R30, R60.reuse, 0x14, R73.reuse, 0xfe, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*04e0*/                   IMAD.MOV.U32 R39, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 138
        /*04f0*/                   IMNMX.U32 R5, R5, 0x200, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0500*/                   IMAD.MOV.U32 R68, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0510*/                   LOP3.LUT R34, R60, 0x1c, R73, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0520*/                   IMAD.MOV.U32 R58, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0530*/                   LDCU UR7, c[0x0][0x3e8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 244
        /*0540*/                   IMAD.SHL.U32 R83, R5, 0x4, RZ ;
        /*0550*/                   LOP3.LUT R5, R83, 0x3, R4, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*0560*/                   ISETP.GE.U32.AND P4, PT, R10, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 43
        /*0570*/                   IADD3 R5, PT, PT, R5, 0x1f, RZ ;
        /*0580*/                   SHF.R.U32.HI R80, RZ, 0x5, R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0590*/                   IMAD.SHL.U32 R5, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*05a0*/                   ISETP.GE.U32.AND P2, PT, R3, R80, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*05b0*/                   LOP3.LUT R82, R8, 0x7f0, R5, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*05c0*/                   IMAD R5, R7, UR12, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*05d0*/                   SEL R9, RZ, 0x4, P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*05e0*/                   SHF.R.U32.HI R7, RZ, 0x2, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*05f0*/                   STS.128 [R82+UR4+0x8000], R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0600*/                   SEL R9, R9, RZ, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0610*/                   LEA R86, P3, R5, R86, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0620*/                   IMNMX.U32 R7, R7, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0630*/              @!P0 ISETP.NE.U32.AND P1, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 186
        /*0640*/                   LEA.HI.X.SX32 R87, R5, R87, 0x2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0650*/                   IMAD.SHL.U32 R5, R3, 0x8, RZ ;
        /*0660*/                   LEA R20, P3, R7.reuse, R86, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*0670*/                   LOP3.LUT R81, R82, 0x840, RZ, 0x3c, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0680*/                   LEA.HI.X R21, R7, R87, RZ, 0x2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0690*/                   IMNMX.U32 R5, R5, 0x1ff, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*06a0*/                   STS.128 [R81+UR4+0x8000], R16 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*06b0*/                   SHF.R.U32.HI R7, RZ, 0x2, R36 ;
        /*06c0*/                   LEA R12, P5, R5, R86, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*06d0*/              @!PT LDS RZ, [RZ] ;
        /*06e0*/              @!PT LDS RZ, [RZ] ;
        /*06f0*/              @!PT LDS RZ, [RZ] ;
        /*0700*/              @!P0 LDGSTS.E [R78+0x9200], desc[UR10][R20.64], P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0710*/                   IMNMX.U32 R7, R7, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0720*/                   ISETP.LT.U32.AND P3, PT, R36, R83.reuse, !P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0730*/                   LDGDEPBAR ;
        /*0740*/                   ISETP.LT.U32.AND P1, PT, R22, R83, !P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0750*/                   LEA.HI.X R13, R5, R87, RZ, 0x2, P5 ;
        /*0760*/                   LEA R14, P5, R7, R86, 0x2 ;
        /*0770*/                   LEA.HI.X R15, R7, R87, RZ, 0x2, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0780*/               @P3 LDG.E R44, desc[UR10][R14.64] ;
        /*0790*/               @P1 LDG.E R23, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*07a0*/                   IMAD.U32 R17, RZ, RZ, UR6 ;
        /*07b0*/                   IMAD.U32 R16, RZ, RZ, UR5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*07c0*/               @P3 LDG.E R37, desc[UR10][R14.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*07d0*/                   SHF.R.U32.HI R5, RZ, 0x2, R38 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*07e0*/                   DEPBAR.LE SB0, 0x0 ;
        /*07f0*/                   IMNMX.U32 R5, R5, 0x1ff, PT ;
        /*0800*/               @P1 LDG.E R43, desc[UR10][R12.64] ;
        /*0810*/                   ISETP.LT.U32.AND P1, PT, R38, R83, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0820*/                   LDCU UR5, c[0x0][0x404] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0830*/                   LEA R18, P3, R5.reuse, R86, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0840*/                   LDG.E R17, desc[UR10][R16.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0850*/                   LEA.HI.X R19, R5, R87, RZ, 0x2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0860*/               @P1 LDG.E R42, desc[UR10][R18.64] ;
        /*0870*/               @P1 LDG.E R41, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*0880*/                   LOP3.LUT R12, R60, 0x18, R73, 0xfe, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0890*/                   SHF.R.U32.HI R5, RZ, 0x2, R12 ;
        /*08a0*/                   ISETP.LT.U32.AND P1, PT, R12, R83, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*08b0*/                   IMNMX.U32 R5, R5, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*08c0*/                   IMAD.MOV.U32 R16, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*08d0*/                   LEA R20, P3, R5, R86, 0x2 ;
        /*08e0*/                   LEA.HI.X R21, R5, R87, RZ, 0x2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*08f0*/               @P1 LDG.E R16, desc[UR10][R20.64] ;
        /*0900*/               @P1 LDG.E R33, desc[UR10][R20.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0910*/                   SHF.R.U32.HI R5, RZ, 0x2, R28 ;
        /*0920*/                   ISETP.LT.U32.AND P1, PT, R28, R83, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0930*/                   IMNMX.U32 R7, R5, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0940*/                   LEA R14, P3, R7, R86, 0x2 ;
        /*0950*/                   LEA.HI.X R15, R7, R87, RZ, 0x2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0960*/               @P1 LDG.E R29, desc[UR10][R14.64] ;
        /*0970*/               @P1 LDG.E R27, desc[UR10][R14.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0980*/                   SHF.R.U32.HI R5, RZ, 0x2, R24 ;
        /*0990*/                   ISETP.LT.U32.AND P3, PT, R24, R83, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*09a0*/                   IMNMX.U32 R9, R5, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*09b0*/                   SHF.R.U32.HI R5, RZ, 0x2, R30 ;
        /*09c0*/                   LEA R18, P5, R9, R86.reuse, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*09d0*/                   IMNMX.U32 R5, R5, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*09e0*/                   LEA.HI.X R19, R9, R87, RZ, 0x2, P5 ;
        /*09f0*/                   SHF.R.U32.HI R7, RZ, 0x2, R34 ;
        /*0a00*/                   LEA R14, P5, R5, R86, 0x2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0a10*/               @P3 LDG.E R26, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0a20*/                   IMNMX.U32 R7, R7, 0x1ff, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0a30*/                   LEA.HI.X R15, R5, R87, RZ, 0x2, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0a40*/               @P3 LDG.E R25, desc[UR10][R18.64] ;
        /*0a50*/                   ISETP.LT.U32.AND P1, PT, R30, R83.reuse, !P2 ;
        /*0a60*/                   ISETP.LT.U32.AND P3, PT, R34, R83, !P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 270
        /*0a70*/                   LEA R20, P5, R7, R86, 0x2 ;
        /*0a80*/                   LEA.HI.X R21, R7, R87, RZ, 0x2, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0a90*/               @P1 LDG.E R31, desc[UR10][R14.64] ;
        /*0aa0*/               @P1 LDG.E R32, desc[UR10][R14.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*0ab0*/                   ISETP.GE.U32.AND P1, PT, R36.reuse, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*0ac0*/                   IMAD.IADD R36, R36, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0ad0*/               @P3 LDG.E R35, desc[UR10][R20.64] ;
        /*0ae0*/               @P3 LDG.E R39, desc[UR10][R20.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*0af0*/                   LOP3.LUT R7, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0b00*/                   IMAD.SHL.U32 R11, R7, 0x10, RZ ;
        /*0b10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*0b20*/                   LOP3.LUT R84, R4, 0x3, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*0b30*/                   LDSM.16.M88 R18, [R11+UR4+0x9200] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*0b40*/                   ISETP.GE.U32.AND P5, PT, R22.reuse, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*0b50*/                   IMAD.IADD R22, R22, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 266
        /*0b60*/                   LOP3.LUT R79, R4, 0x7ffffffc, RZ, 0xc0, !PT ;
        /*0b70*/                   ISETP.LT.OR P6, PT, R36, R84, !P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*0b80*/                   IMAD.IADD R40, R79.reuse, 0x1, R22 ;
        /*0b90*/                   IMAD.IADD R36, R79.reuse, 0x1, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 152
        /*0ba0*/                   LOP3.LUT R15, R0, 0x3, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*0bb0*/                   IMAD.IADD R10, R10, 0x1, -R83 ;
        /*0bc0*/                   ISETP.LT.OR P3, PT, R22, R84, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 142
        /*0bd0*/                   IADD3 R14, PT, PT, R46, -0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0be0*/                   IMAD R18, R18, 0x4, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*0bf0*/               @P4 IMAD.IADD R18, R79, 0x1, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0c00*/                   IMAD.SHL.U32 R5, R44, 0x4, RZ ;
        /*0c10*/                   IMAD.SHL.U32 R23, R23, 0x4, RZ ;
        /*0c20*/                   LOP3.LUT R5, R5, R60.reuse, RZ, 0xfc, !PT ;
        /*0c30*/                   LOP3.LUT R23, R23, R60, RZ, 0xfc, !PT ;
        /*0c40*/                   IMAD.SHL.U32 R37, R37, 0x4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*0c50*/                   SEL R9, R5, R36, !P1 ;
        /*0c60*/                   SEL R23, R23, R40, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0c70*/                   LDC.64 R4, c[0x0][0x3a8] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0c80*/                   IMAD.SHL.U32 R43, R43, 0x4, RZ ;
        /*0c90*/              @!P1 LOP3.LUT R36, R37, R60, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0ca0*/                   IMNMX R23, R23, -0x1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 193
        /*0cb0*/                   ISETP.GE.AND P1, PT, R17, R46, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0cc0*/              @!P5 LOP3.LUT R40, R43, R60, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*0cd0*/                   SEL R23, R23, 0xffffffff, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*0ce0*/                   ISETP.GE.AND P5, PT, R10, R84, PT ;
        /*0cf0*/                   ISETP.GT.AND P1, PT, R17, -0x1, !P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0d00*/                   IMNMX R10, R9, -0x1, !PT ;
        /*0d10*/                   IMNMX R17, RZ, R17, !PT ;
        /*0d20*/                   IMNMX R9, R36, -0x1, !PT ;
        /*0d30*/                   IMNMX R36, RZ, R23, !PT ;
        /*0d40*/                   IMNMX R14, R17, R14, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*0d50*/                   SEL R10, R10, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0d60*/                   IMAD.HI.U32 R37, R36, 0x78787879, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*0d70*/                   SEL R43, R9, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0d80*/                   IMNMX R9, R18, -0x1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 205
        /*0d90*/                   IMAD R19, R14, UR5, RZ ;
        /*0da0*/                   ISETP.LT.U32.AND P6, PT, R23, 0x100100, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0db0*/                   IMAD.SHL.U32 R41, R41, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0dc0*/                   IMNMX R14, RZ, R10, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0dd0*/                   IMAD.MOV.U32 R59, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0de0*/                   SHF.R.U32.HI R37, RZ, 0x9, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0df0*/                   IMAD.MOV.U32 R50, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*0e00*/               @P4 SEL R9, R9, 0xffffffff, !P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0e10*/                   IMAD.MOV.U32 R51, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0e20*/                   LEA R4, P5, R19, R4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0e30*/                   IMAD.HI.U32 R17, R14, 0x78787879, RZ ;
        /*0e40*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 241
        /*0e50*/                   USHF.R.S32.HI UR6, URZ, 0x1f, UR7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0e60*/                   IMNMX.U32 R13, R37, 0x3c3, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0e70*/                   IMAD.SHL.U32 R33, R33, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0e80*/                   LEA.HI.X.SX32 R5, R19, R5, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0e90*/                   IMAD.MOV.U32 R48, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0ea0*/                   LEA R22, P5, R13, R4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0eb0*/                   LDCU UR5, c[0x0][0x3f0] ;
        /*0ec0*/                   IMNMX R66, RZ, R43, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0ed0*/                   SHF.R.U32.HI R17, RZ, 0x9, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0ee0*/                   LEA.HI.X R23, R13, R5, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0ef0*/                   IMAD.HI.U32 R65, R66, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0f00*/                   IMNMX.U32 R13, R17, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 206
        /*0f10*/                   P2R R67, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0f20*/               @P4 LDG.E R68, desc[UR10][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0f30*/                   LEA R20, P4, R13, R4, 0x2 ;
        /*0f40*/                   ISETP.LT.U32.AND P6, PT, R10, 0x100100, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*0f50*/                   SHF.R.U32.HI R65, RZ, 0x9, R65 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0f60*/                   LEA.HI.X R21, R13, R5, RZ, 0x2, P4 ;
        /*0f70*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*0f80*/                   IMNMX.U32 R19, R65, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0f90*/                   IMAD.MOV.U32 R13, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*0fa0*/                   LEA R18, P5, R19, R4, 0x2 ;
        /*0fb0*/                   LEA.HI.X R19, R19, R5, RZ, 0x2, P5 ;
        /*0fc0*/                   ISETP.LT.U32.AND P5, PT, R43, 0x100100, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*0fd0*/                   IMAD.SHL.U32 R43, R42, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*0fe0*/               @P4 LDG.E R13, desc[UR10][R20.64] ;
        /*0ff0*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*1000*/                   IMAD.IADD R23, R38, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*1010*/                   IMAD.IADD R45, R79, 0x1, R23 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1020*/               @P4 LDG.E R58, desc[UR10][R18.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*1030*/                   ISETP.GE.U32.AND P4, PT, R38, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1040*/                   LOP3.LUT R10, R43, R60, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*1050*/                   SEL R10, R10, R45, !P4 ;
        /*1060*/                   P2R R22, PR, RZ, 0x40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1070*/              @!P4 LOP3.LUT R45, R41, R60, RZ, 0xfc, !PT ;
        /*1080*/                   ISETP.LT.OR P6, PT, R23, R84, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1090*/                   IMNMX R45, R45, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*10a0*/                   SEL R45, R45, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*10b0*/                   IMNMX R63, RZ, R45, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*10c0*/                   IMAD.HI.U32 R64, R63, 0x78787879, RZ ;
        /*10d0*/                   SHF.R.U32.HI R64, RZ, 0x9, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*10e0*/                   IMNMX.U32 R19, R64, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 206
        /*10f0*/                   P2R R20, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1100*/                   LEA R18, P4, R19, R4, 0x2 ;
        /*1110*/                   ISETP.LT.U32.AND P6, PT, R45, 0x100100, P1 ;
        /*1120*/                   LEA.HI.X R19, R19, R5, RZ, 0x2, P4 ;
        /*1130*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*1140*/                   IMAD.IADD R21, R12, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*1150*/                   IMAD.IADD R41, R79, 0x1, R21 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1160*/                   IMAD.SHL.U32 R23, R16, 0x4, RZ ;
        /*1170*/                   LOP3.LUT R16, R23, R60, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*1180*/                   IMAD.IADD R23, R28, 0x1, -R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1190*/               @P4 LDG.E R59, desc[UR10][R18.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*11a0*/                   ISETP.GE.U32.AND P4, PT, R12, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*11b0*/                   SEL R16, R16, R41, !P4 ;
        /*11c0*/                   P2R R61, PR, RZ, 0x40 ;
        /*11d0*/                   ISETP.LT.OR P6, PT, R21, R84, !P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*11e0*/              @!P4 LOP3.LUT R41, R33, R60, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*11f0*/                   IMNMX R41, R41, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*1200*/                   SEL R41, R41, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1210*/                   IMNMX R55, RZ, R41, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*1220*/                   IMAD.HI.U32 R56, R55, 0x78787879, RZ ;
        /*1230*/                   SHF.R.U32.HI R56, RZ, 0x9, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1240*/                   IMNMX.U32 R19, R56, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 206
        /*1250*/                   P2R R12, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1260*/                   LEA R18, P4, R19, R4, 0x2 ;
        /*1270*/                   ISETP.LT.U32.AND P6, PT, R41, 0x100100, P1 ;
        /*1280*/                   LEA.HI.X R19, R19, R5, RZ, 0x2, P4 ;
        /*1290*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*12a0*/                   IMAD.SHL.U32 R29, R29, 0x4, RZ ;
        /*12b0*/                   LOP3.LUT R21, R29, R60, RZ, 0xfc, !PT ;
        /*12c0*/                   IMAD.SHL.U32 R29, R26, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*12d0*/               @P4 LDG.E R50, desc[UR10][R18.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*12e0*/                   ISETP.GE.U32.AND P4, PT, R28, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*12f0*/                   IMAD.IADD R38, R79, 0x1, R23 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1300*/                   IMAD.SHL.U32 R27, R27, 0x4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*1310*/                   SEL R21, R21, R38, !P4 ;
        /*1320*/                   P2R R49, PR, RZ, 0x40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1330*/              @!P4 LOP3.LUT R38, R27, R60, RZ, 0xfc, !PT ;
        /*1340*/                   ISETP.LT.OR P6, PT, R23, R84, !P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1350*/                   IMNMX R38, R38, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*1360*/                   SEL R38, R38, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1370*/                   IMNMX R53, RZ, R38, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*1380*/                   IMAD.HI.U32 R54, R53, 0x78787879, RZ ;
        /*1390*/                   SHF.R.U32.HI R54, RZ, 0x9, R54 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*13a0*/                   IMNMX.U32 R19, R54, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 206
        /*13b0*/                   P2R R23, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*13c0*/                   LEA R18, P4, R19.reuse, R4, 0x2 ;
        /*13d0*/                   ISETP.LT.U32.AND P6, PT, R38, 0x100100, P1 ;
        /*13e0*/                   LEA.HI.X R19, R19, R5, RZ, 0x2, P4 ;
        /*13f0*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*1400*/                   IMAD.IADD R27, R24, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*1410*/                   IMAD.IADD R28, R79, 0x1, R27 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1420*/                   IMAD.SHL.U32 R25, R25, 0x4, RZ ;
        /*1430*/                   LOP3.LUT R25, R25, R60, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1440*/               @P4 LDG.E R51, desc[UR10][R18.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*1450*/                   ISETP.GE.U32.AND P4, PT, R24, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*1460*/                   SEL R24, R25, R28, !P4 ;
        /*1470*/                   P2R R57, PR, RZ, 0x40 ;
        /*1480*/                   ISETP.LT.OR P6, PT, R27, R84, !P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1490*/              @!P4 LOP3.LUT R28, R29, R60, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*14a0*/                   IMNMX R28, R28, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*14b0*/                   SEL R29, R28, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*14c0*/                   IMNMX R26, RZ, R29, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*14d0*/                   IMAD.HI.U32 R27, R26, 0x78787879, RZ ;
        /*14e0*/                   SHF.R.U32.HI R27, RZ, 0x9, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*14f0*/                   IMNMX.U32 R19, R27, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 206
        /*1500*/                   P2R R25, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1510*/                   LEA R18, P4, R19, R4, 0x2 ;
        /*1520*/                   ISETP.LT.U32.AND P6, PT, R29, 0x100100, P1 ;
        /*1530*/                   LEA.HI.X R19, R19, R5, RZ, 0x2, P4 ;
        /*1540*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1550*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*1560*/                   IMAD.IADD R33, R30, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1570*/                   IMAD.SHL.U32 R41, R32, 0x4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*1580*/                   IMAD.IADD R32, R79, 0x1, R33 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1590*/                   LOP3.LUT R41, R41, R60, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*15a0*/               @P4 LDG.E R28, desc[UR10][R18.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*15b0*/                   ISETP.GE.U32.AND P4, PT, R30, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*15c0*/                   IMAD.SHL.U32 R31, R31, 0x4, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*15d0*/                   SEL R30, R41, R32, !P4 ;
        /*15e0*/                   P2R R29, PR, RZ, 0x40 ;
        /*15f0*/                   ISETP.LT.OR P6, PT, R33, R84, !P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1600*/              @!P4 LOP3.LUT R32, R31, R60, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1610*/                   IMNMX R32, R32, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*1620*/                   SEL R41, R32, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1630*/                   IMNMX R32, RZ, R41, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*1640*/                   IMAD.HI.U32 R33, R32, 0x78787879, RZ ;
        /*1650*/                   SHF.R.U32.HI R33, RZ, 0x9, R33 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1660*/                   IMNMX R40, R40, -0x1, !PT ;
        /*1670*/                   IMNMX.U32 R19, R33, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 206
        /*1680*/                   P2R R31, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1690*/                   LEA R18, P4, R19, R4, 0x2 ;
        /*16a0*/                   ISETP.LT.U32.AND P6, PT, R41, 0x100100, P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*16b0*/                   SEL R41, R40, 0xffffffff, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*16c0*/                   ISETP.GE.U32.AND P3, PT, R34.reuse, R83, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*16d0*/                   IMAD.IADD R40, R34, 0x1, -R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*16e0*/                   LEA.HI.X R19, R19, R5, RZ, 0x2, P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*16f0*/                   IMAD.SHL.U32 R39, R39, 0x4, RZ ;
        /*1700*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*1710*/                   IMAD.IADD R42, R79, 0x1, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1720*/                   IMAD.SHL.U32 R35, R35, 0x4, RZ ;
        /*1730*/                   LOP3.LUT R39, R39, R60, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1740*/                   IMAD.MOV.U32 R38, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 276
        /*1750*/                   SEL R39, R39, R42, !P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*1760*/              @!P3 LOP3.LUT R42, R35, R60, RZ, 0xfc, !PT ;
        /*1770*/                   P2R R52, PR, RZ, 0x40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1780*/               @P4 LDG.E R38, desc[UR10][R18.64] ;
        /*1790*/                   ISETP.LT.OR P6, PT, R40, R84, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*17a0*/                   IMNMX R18, R42, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*17b0*/                   SEL R34, R18, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*17c0*/                   IMNMX R43, RZ, R34, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*17d0*/                   IMAD.HI.U32 R44, R43, 0x78787879, RZ ;
        /*17e0*/                   SHF.R.U32.HI R44, RZ, 0x9, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*17f0*/                   IMNMX.U32 R19, R44, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 206
        /*1800*/                   ISETP.LT.U32.AND P4, PT, R34, 0x100100, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1810*/                   LEA R18, P3, R19.reuse, R4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1820*/                   IMNMX R46, RZ, R41, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1830*/                   LEA.HI.X R19, R19, R5, RZ, 0x2, P3 ;
        /*1840*/                   ISETP.LT.U32.AND P3, PT, R3, R80, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*1850*/                   IMAD.HI.U32 R47, R46, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1860*/                   IMAD.MOV.U32 R45, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*1870*/                   SHF.R.U32.HI R47, RZ, 0x9, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1880*/                   IMNMX.U32 R35, R47, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1890*/               @P3 LDG.E R45, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*18a0*/                   LEA R34, P3, R35, R4, 0x2 ;
        /*18b0*/                   LEA.HI.X R35, R35, R5, RZ, 0x2, P3 ;
        /*18c0*/                   ISETP.LT.U32.AND P3, PT, R41, 0x100100, P1 ;
        /*18d0*/                   P2R R42, PR, RZ, 0x40 ;
        /*18e0*/                   ISETP.LT.U32.AND P6, PT, R3, R80, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*18f0*/                   IMNMX R41, RZ, R68, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*1900*/                   IMAD.WIDE.U32 R18, R41, UR7, RZ ;
        /*1910*/                   IMAD R41, R41, UR6, R19 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1920*/               @P6 LDG.E R48, desc[UR10][R34.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1930*/                   LEA R19, P6, R18, UR14, 0x1 ;
        /*1940*/                   LEA.HI.X R41, R18, UR15, R41, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*1950*/                   IMAD R18, R37, -0x440, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*1960*/                   IMAD R18, R18, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1970*/                   LEA R34, P6, R18, R19, 0x1 ;
        /*1980*/                   LEA.HI.X.SX32 R35, R18, R41, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 202
        /*1990*/                   ISETP.GE.U32.AND P6, PT, R9, 0x100100, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*19a0*/                   IMNMX R9, RZ, R9, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*19b0*/                   IMAD.HI.U32 R9, R9, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*19c0*/                   SEL R18, RZ, 0x4, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*19d0*/                   SHF.R.U32.HI R9, RZ, 0x9, R9 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*19e0*/                   ISETP.GE.AND P6, PT, R68, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*19f0*/                   IMNMX.U32 R9, R9, 0x3c3, PT ;
	// Read K, then V, at selected physical addresses. Permuted addresses, shared-layout staging and wide accumulators increase resource pressure.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a00*/                   SEL R19, RZ, 0x10, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1a10*/                   LEA R40, P6, R9, R4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1a20*/                   SEL R18, R18, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*1a30*/                   LEA.HI.X R41, R9, R5, RZ, 0x2, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1a40*/                   ISETP.GT.AND P6, PT, R68, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1a50*/                   SEL R9, R18, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1a60*/                   SEL R36, R19, RZ, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1a70*/              @!P0 ISETP.NE.U32.AND P6, PT, R9, RZ, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*1a80*/                   IMAD R77, R15, 0x8, R74 ;
        /*1a90*/                   LDS.64 R18, [R77+UR4+0x9200] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1aa0*/              @!PT LDS RZ, [RZ] ;
        /*1ab0*/              @!PT LDS RZ, [RZ] ;
        /*1ac0*/              @!PT LDS RZ, [RZ] ;
        /*1ad0*/              @!P0 LDGSTS.E [R78+0x9280], desc[UR10][R40.64], P6 ;
        /*1ae0*/                   ISETP.NE.AND P6, PT, R67, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1af0*/                   IMAD R9, R2, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*1b00*/                   IADD3 R82, PT, PT, R82, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*1b10*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1b20*/                   SEL R36, R36, RZ, P6 ;
        /*1b30*/                   SEL R67, R36, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1b40*/                   IMAD.WIDE R34, R9, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1b50*/                   ISETP.NE.U32.AND P6, PT, R67, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1b60*/                   IMNMX R41, RZ, R58, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1b70*/                   IMAD.WIDE.U32 R36, R6, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*1b80*/                   IMAD.WIDE.U32 R34, R41, UR7, RZ ;
        /*1b90*/                   IMAD R41, R41, UR6, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1ba0*/                   LDGSTS.E.BYPASS.128 [R82], desc[UR10][R36.64], P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1bb0*/                   LEA R40, P6, R34, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*1bc0*/                   IMAD R35, R65, -0x440, R66 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1bd0*/                   LEA.HI.X R68, R34, UR15, R41, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1be0*/                   IMNMX R41, RZ, R59, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*1bf0*/                   IMAD R35, R35, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*1c00*/                   IMAD.WIDE.U32 R36, R41, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1c10*/                   LEA R34, P6, R35, R40, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*1c20*/                   IMAD R41, R41, UR6, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*1c30*/                   IMAD R37, R64, -0x440, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1c40*/                   LEA.HI.X.SX32 R35, R35, R68, 0x1, P6 ;
        /*1c50*/                   LEA R40, P6, R36, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*1c60*/                   IMAD R37, R37, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1c70*/                   LEA.HI.X R66, R36, UR15, R41, 0x1, P6 ;
        /*1c80*/                   LEA R36, P6, R37, R40, 0x1 ;
        /*1c90*/                   LEA.HI.X.SX32 R37, R37, R66, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1ca0*/                   ISETP.GE.AND P6, PT, R58, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1cb0*/                   SEL R40, RZ, 0x10, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1cc0*/                   ISETP.GE.AND P6, PT, R59, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1cd0*/                   SEL R41, RZ, 0x10, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1ce0*/                   ISETP.GT.AND P6, PT, R58, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1cf0*/                   SEL R40, R40, RZ, P6 ;
        /*1d00*/                   SEL R40, R40, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1d10*/                   ISETP.GT.AND P6, PT, R59, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1d20*/                   SEL R40, R40, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1d30*/                   IMAD.WIDE R34, R9, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1d40*/                   SEL R41, R41, RZ, P6 ;
        /*1d50*/                   ISETP.NE.U32.AND P5, PT, R40, RZ, PT ;
        /*1d60*/                   ISETP.NE.AND P6, PT, R61, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1d70*/                   IMAD.WIDE.U32 R34, R6, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1d80*/                   SEL R41, R41, RZ, P6 ;
        /*1d90*/                   SEL R41, R41, RZ, !P2 ;
        /*1da0*/                   ISETP.NE.AND P6, PT, R57, RZ, PT ;
        /*1db0*/                   LDGSTS.E.BYPASS.128 [R82+0x1000], desc[UR10][R34.64], P5 ;
        /*1dc0*/                   ISETP.NE.U32.AND P5, PT, R41, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1dd0*/                   IMNMX R57, RZ, R50, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1de0*/                   IMAD.WIDE R36, R9, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*1df0*/                   IMAD.WIDE.U32 R40, R57, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1e00*/                   IMAD.WIDE.U32 R36, R6, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*1e10*/                   IMAD R57, R57, UR6, R41 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*1e20*/                   IMNMX R41, RZ, R51, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*1e30*/                   IMAD R35, R56, -0x440, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1e40*/                   LDGSTS.E.BYPASS.128 [R82+0x2000], desc[UR10][R36.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1e50*/                   LEA R58, P5, R40.reuse, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*1e60*/                   IMAD R35, R35, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1e70*/                   LEA.HI.X R40, R40, UR15, R57, 0x1, P5 ;
        /*1e80*/                   LEA R34, P5, R35, R58, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*1e90*/                   IMAD.WIDE.U32 R36, R41, UR7, RZ ;
        /*1ea0*/                   IMAD R41, R41, UR6, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*1eb0*/                   IMAD R37, R54, -0x440, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1ec0*/                   LEA.HI.X.SX32 R35, R35, R40, 0x1, P5 ;
        /*1ed0*/                   LEA R40, P5, R36, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*1ee0*/                   IMAD R37, R37, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1ef0*/                   LEA.HI.X R56, R36, UR15, R41, 0x1, P5 ;
        /*1f00*/                   LEA R36, P5, R37, R40, 0x1 ;
        /*1f10*/                   LEA.HI.X.SX32 R37, R37, R56, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1f20*/                   ISETP.GE.AND P5, PT, R50, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1f30*/                   SEL R40, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1f40*/                   ISETP.GE.AND P5, PT, R51, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1f50*/                   SEL R41, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1f60*/                   ISETP.GT.AND P5, PT, R50, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1f70*/                   SEL R40, R40, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*1f80*/                   ISETP.GT.AND P5, PT, R51, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1f90*/                   SEL R41, R41, RZ, P5 ;
        /*1fa0*/                   ISETP.NE.AND P5, PT, R49, RZ, PT ;
        /*1fb0*/                   SEL R40, R40, RZ, P5 ;
        /*1fc0*/                   SEL R40, R40, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*1fd0*/                   IMAD.WIDE R34, R9, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*1fe0*/                   ISETP.NE.U32.AND P5, PT, R40, RZ, PT ;
        /*1ff0*/                   SEL R41, R41, RZ, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2000*/                   IMAD.WIDE.U32 R34, R6, 0x2, R34 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2010*/                   SEL R49, R41, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2020*/                   IMAD.WIDE R36, R9, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2030*/                   LDGSTS.E.BYPASS.128 [R82+0x3000], desc[UR10][R34.64], P5 ;
        /*2040*/                   ISETP.NE.U32.AND P5, PT, R49, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*2050*/                   IMNMX R49, RZ, R28, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2060*/                   IMAD.WIDE.U32 R40, R6, 0x2, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*2070*/                   IADD3 R81, PT, PT, R81, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*2080*/                   IMAD.WIDE.U32 R36, R49, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*2090*/                   IMAD R27, R27, -0x440, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*20a0*/                   LDGSTS.E.BYPASS.128 [R81], desc[UR10][R40.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*20b0*/                   IMAD R49, R49, UR6, R37 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*20c0*/                   LEA R34, P5, R36.reuse, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*20d0*/                   IMAD R27, R27, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*20e0*/                   IMNMX R37, RZ, R38, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*20f0*/                   LEA.HI.X R36, R36, UR15, R49, 0x1, P5 ;
        /*2100*/                   LEA R26, P5, R27, R34, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*2110*/                   IMAD.WIDE.U32 R34, R37, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*2120*/                   IMAD R33, R33, -0x440, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2130*/                   LEA.HI.X.SX32 R27, R27, R36, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*2140*/                   IMAD R37, R37, UR6, R35 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2150*/                   LEA R36, P5, R34, UR14, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*2160*/                   IMAD R33, R33, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2170*/                   LEA.HI.X R34, R34, UR15, R37, 0x1, P5 ;
        /*2180*/                   LEA R32, P5, R33, R36, 0x1 ;
        /*2190*/                   LEA.HI.X.SX32 R33, R33, R34, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*21a0*/                   ISETP.GE.AND P5, PT, R28, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*21b0*/                   SEL R34, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*21c0*/                   ISETP.GE.AND P5, PT, R38, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*21d0*/                   SEL R35, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*21e0*/                   ISETP.GT.AND P5, PT, R28, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*21f0*/                   SEL R34, R34, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2200*/                   ISETP.GT.AND P5, PT, R38, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2210*/                   SEL R35, R35, RZ, P5 ;
        /*2220*/                   ISETP.NE.AND P5, PT, R29, RZ, PT ;
        /*2230*/                   SEL R34, R34, RZ, P5 ;
        /*2240*/                   SEL R34, R34, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2250*/                   IMAD.WIDE R26, R9, 0x2, R26 ;
        /*2260*/                   ISETP.NE.AND P6, PT, R52, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2270*/                   ISETP.NE.U32.AND P5, PT, R34, RZ, PT ;
        /*2280*/                   SEL R35, R35, RZ, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2290*/                   IMAD.WIDE.U32 R26, R6, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*22a0*/                   SEL R35, R35, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*22b0*/                   IMAD.WIDE R32, R9, 0x2, R32 ;
        /*22c0*/                   ISETP.NE.AND P6, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*22d0*/                   LDGSTS.E.BYPASS.128 [R81+0x1000], desc[UR10][R26.64], P5 ;
        /*22e0*/                   ISETP.NE.U32.AND P5, PT, R35, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 217
        /*22f0*/                   IMNMX R23, RZ, R45, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2300*/                   IMAD.WIDE.U32 R32, R6, 0x2, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*2310*/                   IMAD.WIDE.U32 R28, R23.reuse, UR7, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*2320*/                   LDCU UR7, c[0x0][0x3fc] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*2330*/                   IMAD R23, R23, UR6, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2340*/                   LDGSTS.E.BYPASS.128 [R81+0x2000], desc[UR10][R32.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2350*/                   LEA R34, P5, R28, UR14, 0x1 ;
        /*2360*/                   LEA.HI.X R28, R28, UR15, R23, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*2370*/                   IMAD R23, R44, -0x440, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*2380*/                   IMAD R23, R23, UR8, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2390*/                   LDCU UR8, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*23a0*/                   LEA R26, P5, R23, R34, 0x1 ;
        /*23b0*/                   LEA.HI.X.SX32 R27, R23, R28, 0x1, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*23c0*/                   IMNMX R23, RZ, R48, !PT ;
        /*23d0*/                   USHF.R.S32.HI UR5, URZ, 0x1f, UR8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*23e0*/                   IMAD.WIDE.U32 R28, R23, UR8, RZ ;
        /*23f0*/                   IMAD R23, R23, UR5, R29 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2400*/                   LEA R32, P5, R28, UR16, 0x1 ;
        /*2410*/                   LEA.HI.X R34, R28, UR17, R23, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2420*/                   ISETP.GE.AND P5, PT, R45, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2430*/                   SEL R23, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2440*/                   ISETP.GT.AND P5, PT, R45, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2450*/                   SEL R23, R23, RZ, P5 ;
        /*2460*/                   SEL R23, R23, RZ, P4 ;
        /*2470*/                   SEL R23, R23, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*2480*/                   IMAD.WIDE R26, R9, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2490*/                   ISETP.NE.U32.AND P4, PT, R23, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*24a0*/                   IMAD R29, R47, -0x440, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*24b0*/                   IMAD.WIDE.U32 R26, R6, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*24c0*/                   IMAD R29, R29, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*24d0*/                   LEA R28, P5, R29.reuse, R32, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*24e0*/                   LDGSTS.E.BYPASS.128 [R81+0x3000], desc[UR10][R26.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*24f0*/                   ISETP.GE.AND P4, PT, R48, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2500*/                   LEA.HI.X.SX32 R29, R29, R34, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 232
        /*2510*/                   IMAD R23, R2, UR7, RZ ;
        /*2520*/                   ISETP.NE.AND P5, PT, R22, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*2530*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2540*/                   SEL R22, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2550*/                   ISETP.GT.AND P4, PT, R48, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2560*/                   SEL R22, R22, RZ, P4 ;
        /*2570*/                   SEL R22, R22, RZ, P3 ;
        /*2580*/                   SEL R22, R22, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2590*/                   IMAD.WIDE R28, R23, 0x2, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25a0*/                   ISETP.NE.U32.AND P3, PT, R22, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*25b0*/                   IMAD.WIDE.U32 R28, R6, 0x2, R28 ;
        /*25c0*/                   ISETP.NE.AND P4, PT, R20, RZ, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*25d0*/                   IMNMX R20, R24, -0x1, !PT ;
        /*25e0*/                   IMNMX R10, R10, -0x1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*25f0*/                   LDGSTS.E.BYPASS.128 [R82+0x4000], desc[UR10][R28.64], P3 ;
        /*2600*/                   ISETP.NE.AND P3, PT, R25, RZ, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*2610*/                   SEL R20, R20, 0xffffffff, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2620*/                   ISETP.GE.AND P3, PT, R13, UR9, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2630*/                   IMNMX R21, R21, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*2640*/                   SEL R22, R10, 0xffffffff, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2650*/                   SEL R10, RZ, 0x10, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2660*/                   IMNMX R25, RZ, R13, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2670*/                   ISETP.GT.AND P3, PT, R13, -0x1, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*2680*/                   SEL R21, R21, 0xffffffff, P6 ;
        /*2690*/                   ISETP.NE.AND P6, PT, R12, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*26a0*/                   IMAD.WIDE.U32 R12, R25, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*26b0*/                   SEL R24, R10, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*26c0*/                   IMAD R10, R17, -0x440, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*26d0*/                   IMAD R17, R25, UR5, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*26e0*/                   LEA R13, P3, R12, UR16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*26f0*/                   IMAD R10, R10, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2700*/                   SEL R24, R24, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2710*/                   LEA.HI.X R17, R12, UR17, R17, 0x1, P3 ;
        /*2720*/                   LEA R12, P3, R10, R13, 0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2730*/                   IMNMX R14, RZ, R22, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2740*/                   SEL R24, R24, RZ, !P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2750*/                   LEA.HI.X.SX32 R13, R10, R17, 0x1, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2760*/                   IMAD.HI.U32 R10, R14, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2770*/                   ISETP.NE.U32.AND P3, PT, R24, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2780*/                   IMAD.WIDE R12, R23, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2790*/                   SHF.R.U32.HI R25, RZ, 0x9, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*27a0*/                   IMNMX R16, R16, -0x1, !PT ;
        /*27b0*/                   IMNMX.U32 R17, R25, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*27c0*/                   IMAD.WIDE.U32 R12, R6, 0x2, R12 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*27d0*/                   SEL R10, R16, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*27e0*/                   LEA R16, P4, R17, R4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*27f0*/                   LDGSTS.E.BYPASS.128 [R82+0x5000], desc[UR10][R12.64], P3 ;
        /*2800*/                   ISETP.LT.U32.AND P3, PT, R22, 0x100100, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*2810*/                   LEA.HI.X R17, R17, R5, RZ, 0x2, P4 ;
        /*2820*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*2830*/                   IMAD.MOV.U32 R24, RZ, RZ, -0x1 ;
        /*2840*/               @P4 LDG.E R24, desc[UR10][R16.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2850*/                   IMNMX R22, RZ, R10, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*2860*/                   IMAD R26, R25, -0x440, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2870*/                   IMAD.HI.U32 R14, R22, 0x78787879, RZ ;
        /*2880*/                   SHF.R.U32.HI R29, RZ, 0x9, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2890*/                   IMNMX.U32 R14, R29, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*28a0*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*28b0*/                   ISETP.GE.AND P4, PT, R24.reuse, UR9, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*28c0*/                   IMNMX R27, RZ, R24, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*28d0*/                   SEL R25, RZ, 0x10, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*28e0*/                   ISETP.GT.AND P4, PT, R24, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*28f0*/                   IMAD.WIDE.U32 R12, R27, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2900*/                   SEL R25, R25, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2910*/                   IMAD R17, R27, UR5, R13 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2920*/                   LEA R13, P4, R12, UR16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*2930*/                   IMAD R24, R26, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2940*/                   LEA.HI.X R17, R12, UR17, R17, 0x1, P4 ;
        /*2950*/                   LEA R12, P4, R24.reuse, R13, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2960*/                   SEL R25, R25, RZ, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2970*/                   LEA.HI.X.SX32 R13, R24, R17, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*2980*/                   LEA R16, P4, R14, R4, 0x2 ;
        /*2990*/                   ISETP.LT.U32.AND P3, PT, R10, 0x100100, P1 ;
        /*29a0*/                   LEA.HI.X R17, R14, R5, RZ, 0x2, P4 ;
        /*29b0*/                   ISETP.LT.U32.AND P4, PT, R3, R80, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*29c0*/               @P4 LDG.E R28, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*29d0*/                   SEL R25, R25, RZ, !P2 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*29e0*/                   IMNMX R14, RZ, R21, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*29f0*/                   ISETP.NE.U32.AND P4, PT, R25, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a00*/                   IMAD.WIDE R12, R23, 0x2, R12 ;
        /*2a10*/                   ISETP.NE.AND P5, PT, R31, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2a20*/                   IMAD.HI.U32 R10, R14, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2a30*/                   IMAD.WIDE.U32 R12, R6, 0x2, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2a40*/                   SHF.R.U32.HI R27, RZ, 0x9, R10 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2a50*/                   IMNMX R30, R30, -0x1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2a60*/                   LDGSTS.E.BYPASS.128 [R82+0x6000], desc[UR10][R12.64], P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2a70*/                   IMNMX.U32 R10, R27, 0x3c3, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*2a80*/                   SEL R30, R30, 0xffffffff, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*2a90*/                   LEA R16, P5, R10, R4, 0x2 ;
        /*2aa0*/                   LEA.HI.X R17, R10, R5, RZ, 0x2, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2ab0*/                   IMNMX R31, RZ, R28, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2ac0*/                   IMAD.WIDE.U32 R24, R31, UR8, RZ ;
        /*2ad0*/                   IMAD R31, R31, UR5, R25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2ae0*/                   LEA R26, P4, R24, UR16, 0x1 ;
        /*2af0*/                   LEA.HI.X R24, R24, UR17, R31, 0x1, P4 ;
        /*2b00*/                   ISETP.LT.U32.AND P4, PT, R21, 0x100100, P1 ;
        /*2b10*/                   ISETP.LT.U32.AND P5, PT, R3, R80, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*2b20*/                   IMAD.MOV.U32 R31, RZ, RZ, -0x1 ;
        /*2b30*/               @P5 LDG.E R31, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*2b40*/                   IMAD R13, R29, -0x440, R22 ;
        /*2b50*/                   ISETP.NE.AND P6, PT, R42, RZ, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2b60*/                   IMNMX R10, R39, -0x1, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*2b70*/                   IMAD R13, R13, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2b80*/                   ISETP.GE.AND P5, PT, R28, UR9, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2b90*/                   IMNMX R21, RZ, R20, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*2ba0*/                   SEL R10, R10, 0xffffffff, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2bb0*/                   SEL R22, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2bc0*/                   LEA R12, P6, R13, R26, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*2bd0*/                   IMAD R27, R27, -0x440, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2be0*/                   IMAD.HI.U32 R14, R21, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2bf0*/                   LEA.HI.X.SX32 R13, R13, R24, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2c00*/                   SHF.R.U32.HI R14, RZ, 0x9, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2c10*/                   IMNMX R25, RZ, R31, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2c20*/                   ISETP.GE.AND P5, PT, R31, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2c30*/                   IMAD.WIDE.U32 R16, R25.reuse, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2c40*/                   SEL R24, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2c50*/                   ISETP.GT.AND P5, PT, R28, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2c60*/                   IMAD R25, R25, UR5, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2c70*/                   LEA R26, P6, R16, UR16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*2c80*/                   IMAD R17, R27, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2c90*/                   SEL R28, R22, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2ca0*/                   LEA.HI.X R32, R16, UR17, R25, 0x1, P6 ;
        /*2cb0*/                   LEA R16, P6, R17, R26, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2cc0*/                   ISETP.GT.AND P5, PT, R31, -0x1, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2cd0*/                   IMNMX.U32 R22, R14, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2ce0*/                   LEA.HI.X.SX32 R17, R17, R32, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2cf0*/                   SEL R34, R24, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*2d00*/                   LEA R24, P6, R22, R4, 0x2 ;
        /*2d10*/                   ISETP.LT.U32.AND P5, PT, R20, 0x100100, P1 ;
        /*2d20*/                   LEA.HI.X R25, R22, R5, RZ, 0x2, P6 ;
        /*2d30*/                   ISETP.LT.U32.AND P6, PT, R3, R80, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*2d40*/                   IMAD.MOV.U32 R20, RZ, RZ, -0x1 ;
        /*2d50*/               @P6 LDG.E R20, desc[UR10][R24.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2d60*/                   IMNMX R22, RZ, R30, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*2d70*/                   IMAD R26, R14, -0x440, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2d80*/                   IMAD.HI.U32 R14, R22, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*2d90*/                   IMAD R26, R26, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2da0*/                   SHF.R.U32.HI R31, RZ, 0x9, R14 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2db0*/                   IMNMX.U32 R14, R31, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2dc0*/                   SEL R32, R28, RZ, P3 ;
        /*2dd0*/                   ISETP.LT.U32.AND P3, PT, R30, 0x100100, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2de0*/                   ISETP.GE.AND P6, PT, R20, UR9, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2df0*/                   IMNMX R27, RZ, R20, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2e00*/                   SEL R29, RZ, 0x10, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2e10*/                   ISETP.GT.AND P6, PT, R20, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2e20*/                   IMAD.WIDE.U32 R20, R27, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2e30*/                   SEL R35, R29, RZ, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2e40*/                   IMAD R25, R27, UR5, R21 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2e50*/                   LEA R21, P6, R20, UR16, 0x1 ;
        /*2e60*/                   LEA.HI.X R25, R20, UR17, R25, 0x1, P6 ;
        /*2e70*/                   LEA R20, P6, R26, R21, 0x1 ;
        /*2e80*/                   LEA.HI.X.SX32 R21, R26, R25, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*2e90*/                   LEA R24, P6, R14, R4, 0x2 ;
        /*2ea0*/                   LEA.HI.X R25, R14, R5, RZ, 0x2, P6 ;
        /*2eb0*/                   ISETP.LT.U32.AND P6, PT, R3, R80, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*2ec0*/                   IMAD.MOV.U32 R26, RZ, RZ, -0x1 ;
        /*2ed0*/               @P6 LDG.E R26, desc[UR10][R24.64] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2ee0*/                   IMNMX R14, RZ, R10, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*2ef0*/                   IMAD.HI.U32 R28, R14, 0x78787879, RZ ;
        /*2f00*/                   SHF.R.U32.HI R29, RZ, 0x9, R28 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2f10*/                   IMNMX.U32 R24, R29, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2f20*/                   SEL R34, R34, RZ, P4 ;
        /*2f30*/                   ISETP.LT.U32.AND P4, PT, R10, 0x100100, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*2f40*/                   IMAD.MOV.U32 R28, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2f50*/                   ISETP.GE.AND P6, PT, R26, UR9, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 243
        /*2f60*/                   IMNMX R33, RZ, R26, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2f70*/                   SEL R30, RZ, 0x10, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*2f80*/                   ISETP.GT.AND P6, PT, R26, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2f90*/                   IMAD.WIDE.U32 R26, R33, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*2fa0*/                   SEL R30, R30, RZ, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*2fb0*/                   IMAD R33, R33, UR5, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*2fc0*/                   LEA R25, P6, R26, UR16, 0x1 ;
        /*2fd0*/                   LEA.HI.X R33, R26, UR17, R33, 0x1, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*2fe0*/                   LEA R26, P6, R24, R4, 0x2 ;
        /*2ff0*/                   LEA.HI.X R27, R24, R5, RZ, 0x2, P6 ;
        /*3000*/                   ISETP.LT.U32.AND P6, PT, R3, R80, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*3010*/               @P6 LDG.E R28, desc[UR10][R26.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*3020*/                   IMAD R10, R31, -0x440, R22 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*3030*/                   IMAD R10, R10, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3040*/                   SEL R35, R35, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*3050*/                   IMAD R22, R29, -0x440, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3060*/                   LEA R24, P5, R10, R25, 0x1 ;
        /*3070*/                   LEA.HI.X.SX32 R25, R10, R33, 0x1, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3080*/                   SEL R30, R30, RZ, P3 ;
        /*3090*/                   SEL R32, R32, RZ, !P2 ;
        /*30a0*/                   SEL R34, R34, RZ, !P2 ;
        /*30b0*/                   SEL R35, R35, RZ, !P2 ;
        /*30c0*/                   SEL R30, R30, RZ, !P2 ;
        /*30d0*/                   ISETP.NE.U32.AND P3, PT, R32, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*30e0*/                   IMAD.WIDE R12, R23, 0x2, R12 ;
        /*30f0*/                   IMAD.WIDE R16, R23, 0x2, R16 ;
        /*3100*/                   IMAD.WIDE R20, R23, 0x2, R20 ;
        /*3110*/                   IMAD.WIDE R24, R23, 0x2, R24 ;
        /*3120*/                   IMAD.WIDE.U32 R12, R6, 0x2, R12 ;
        /*3130*/                   IMAD.WIDE.U32 R16, R6.reuse, 0x2, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3140*/                   LDGSTS.E.BYPASS.128 [R82+0x7000], desc[UR10][R12.64], P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3150*/                   IMAD.WIDE.U32 R20, R6, 0x2, R20 ;
        /*3160*/                   IMAD.WIDE.U32 R24, R6, 0x2, R24 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3170*/                   CS2R R32, SRZ ;
        /*3180*/                   CS2R R36, SRZ ;
        /*3190*/                   CS2R R40, SRZ ;
        /*31a0*/                   IMAD.MOV.U32 R85, RZ, RZ, -0x1f528714 ;
        /*31b0*/                   CS2R R12, SRZ ;
        /*31c0*/                   IMAD.MOV.U32 R76, RZ, RZ, RZ ;
        /*31d0*/                   IMNMX R29, RZ, R28, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*31e0*/                   ISETP.GE.AND P6, PT, R28.reuse, UR9, PT ;
        /*31f0*/                   ISETP.GT.AND P5, PT, R28, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*3200*/                   IMAD.WIDE.U32 R26, R29, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3210*/                   SEL R10, RZ, 0x10, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*3220*/                   IMAD R29, R29, UR5, R27 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3230*/                   SEL R14, R10, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*3240*/                   IMAD R10, R22, UR13, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3250*/                   LEA R27, P6, R26, UR16, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3260*/                   SEL R14, R14, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3270*/                   LEA.HI.X R29, R26, UR17, R29, 0x1, P6 ;
        /*3280*/                   LEA R26, P4, R10, R27, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3290*/                   SEL R14, R14, RZ, !P2 ;
        /*32a0*/                   ISETP.NE.U32.AND P5, PT, R34, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*32b0*/                   LEA.HI.X.SX32 R27, R10, R29, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*32c0*/                   ISETP.NE.U32.AND P6, PT, R35, RZ, PT ;
        /*32d0*/                   ISETP.NE.U32.AND P2, PT, R30, RZ, PT ;
        /*32e0*/                   ISETP.NE.U32.AND P4, PT, R14, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*32f0*/                   IMAD.WIDE R26, R23, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3300*/                   LDGSTS.E.BYPASS.128 [R81+0x4000], desc[UR10][R16.64], P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3310*/                   IMAD.WIDE.U32 R26, R6, 0x2, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*3320*/                   LDGSTS.E.BYPASS.128 [R81+0x5000], desc[UR10][R20.64], P6 ;
        /*3330*/                   LDGSTS.E.BYPASS.128 [R81+0x6000], desc[UR10][R24.64], P2 ;
        /*3340*/                   LDGSTS.E.BYPASS.128 [R81+0x7000], desc[UR10][R26.64], P4 ;
        /*3350*/                   LDGDEPBAR ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3360*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3370*/                   ISETP.GE.U32.AND P2, PT, R3, R80, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3380*/                   CS2R R16, SRZ ;
        /*3390*/                   CS2R R20, SRZ ;
        /*33a0*/                   CS2R R24, SRZ ;
        /*33b0*/                   CS2R R28, SRZ ;
        /*33c0*/                   IMAD.SHL.U32 R10, R0, 0x8, RZ ;
        /*33d0*/              @!PT LDS RZ, [RZ] ;
        /*33e0*/              @!PT LDS RZ, [RZ] ;
        /*33f0*/              @!PT LDS RZ, [RZ] ;
        /*3400*/              @!P0 LDGSTS.E [R78+0x9200], desc[UR10][R86.64+0x7fc], !PT ;
        /*3410*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3420*/               @P2 BRA `(.L_x_0) ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3430*/                   LOP3.LUT R13, R11, R8, RZ, 0x3c, !PT ;
        /*3440*/                   IMAD R17, R74, 0x80, R11 ;
        /*3450*/                   LEA R8, R15.reuse, UR4, 0x5 ;
        /*3460*/                   IMAD.SHL.U32 R15, R15, 0x2, RZ ;
        /*3470*/                   LOP3.LUT R65, R0, 0x1c, RZ, 0xc0, !PT ;
        /*3480*/                   IMAD R62, R62, 0x200, R13 ;
        /*3490*/                   SHF.R.U32.HI R13, RZ, 0x2, R0 ;
        /*34a0*/                   LDC R75, c[0x0][0x3d0] ;
        /*34b0*/                   LEA.HI R74, R74, R15, RZ, 0x1e ;
        /*34c0*/                   IMAD.IADD R65, R65, 0x1, R8 ;
        /*34d0*/                   LOP3.LUT R13, R13, R0, RZ, 0xfc, !PT ;
        /*34e0*/                   IMAD.SHL.U32 R8, R0, 0x2, RZ ;
        /*34f0*/                   IADD3 R72, PT, PT, R74, 0x1, RZ ;
        /*3500*/                   IMAD.SHL.U32 R68, R7, 0x200, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*3510*/                   LOP3.LUT R15, R15, 0x2, RZ, 0xc0, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3520*/                   IMAD.SHL.U32 R13, R13, 0x2, RZ ;
        /*3530*/                   LOP3.LUT R11, R11, 0x30, R8.reuse, 0x78, !PT ;
        /*3540*/                   IMAD.SHL.U32 R6, R6, 0x2, RZ ;
        /*3550*/                   LOP3.LUT R17, R17, 0x30, R8.reuse, 0x78, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*3560*/                   IMAD R15, R18, 0x4, R15 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3570*/                   LOP3.LUT R63, R10, 0x30, R8, 0x48, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*3580*/                   IMAD.IADD R8, R73, 0x1, R74 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3590*/                   LOP3.LUT R70, R11, R68, RZ, 0xfc, !PT ;
        /*35a0*/                   IMAD.IADD R60, R60, 0x1, -R83.reuse ;
        /*35b0*/                   LOP3.LUT R13, R13, 0x30, R10, 0x48, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*35c0*/                   IMAD.IADD R10, R8.reuse, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 268
        /*35d0*/                   ISETP.GE.U32.AND P4, PT, R8, R83, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*35e0*/                   IMAD.MOV.U32 R85, RZ, RZ, -0x1f528714 ;
        /*35f0*/                   SHF.R.S32.HI R12, RZ, 0x1f, R9 ;
        /*3600*/                   IMAD.MOV.U32 R76, RZ, RZ, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*3610*/                   LOP3.LUT R11, R72, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3620*/                   CS2R R20, SRZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*3630*/                   IADD3 R8, PT, PT, -R83, R72, R73 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3640*/                   CS2R R24, SRZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3650*/                   LEA R64, R7, UR4, 0x6 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 278
        /*3660*/                   IMAD R18, R19, 0x4, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3670*/                   SHF.L.U64.HI R7, R9.reuse, 0x1, R12 ;
        /*3680*/                   IMAD.SHL.U32 R9, R9, 0x2, RZ ;
        /*3690*/                   ISETP.LT.OR P3, PT, R10, R84.reuse, !P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*36a0*/               @P4 IMAD.IADD R15, R79.reuse, 0x1, R10 ;
        /*36b0*/                   SHF.R.S32.HI R10, RZ, 0x1f, R23 ;
        /*36c0*/               @P4 IMAD.IADD R18, R79, 0x1, R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*36d0*/                   IADD3 R90, P5, P6, R6, UR14, R9 ;
        /*36e0*/                   IMAD.SHL.U32 R11, R23, 0x2, RZ ;
        /*36f0*/                   ISETP.LT.OR P2, PT, R8, R84, !P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3700*/                   IMAD.IADD R63, R64, 0x1, R63 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3710*/                   IMNMX R15, R15, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3720*/                   IMAD.IADD R64, R13, 0x1, R64 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3730*/                   IMNMX R18, R18, -0x1, !PT ;
        /*3740*/                   CS2R R12, SRZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3750*/                   LOP3.LUT R68, R17, R68, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3760*/                   CS2R R16, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3770*/                   IADD3.X R91, PT, PT, RZ, UR15, R7, P5, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3780*/                   CS2R R26, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3790*/                   SHF.L.U64.HI R8, R23, 0x1, R10 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*37a0*/                   IMAD.MOV.U32 R10, RZ, RZ, R3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*37b0*/                   IADD3 R88, P4, P5, R6, UR16, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*37c0*/                   CS2R R22, SRZ ;
        /*37d0*/                   ISETP.LT.U32.AND P3, PT, R15, 0x100100, P3 ;
        /*37e0*/                   CS2R R14, SRZ ;
        /*37f0*/                   ISETP.LT.U32.AND P2, PT, R18, 0x100100, P2 ;
        /*3800*/                   CS2R R18, SRZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*3810*/                   IADD3 R73, PT, PT, R73, 0x800, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3820*/                   CS2R R28, SRZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3830*/                   IADD3 R71, PT, PT, R80, -0x40, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3840*/                   CS2R R30, SRZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*3850*/                   LOP3.LUT R66, R0, 0x7c, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*3860*/                   CS2R R32, SRZ ;
        /*3870*/                   CS2R R34, SRZ ;
        /*3880*/                   CS2R R36, SRZ ;
        /*3890*/                   CS2R R38, SRZ ;
        /*38a0*/                   CS2R R40, SRZ ;
        /*38b0*/                   CS2R R42, SRZ ;
        /*38c0*/                   FMUL R75, R75, 1.4426950216293334961 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*38d0*/                   LOP3.LUT R61, R62, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*38e0*/                   LDCU UR7, c[0x0][0x41c] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*38f0*/                   LOP3.LUT R69, R70, 0x40, RZ, 0x3c, !PT ;
        /*3900*/                   LOP3.LUT R67, R68, 0x40, RZ, 0x3c, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*3910*/                   LDCU UR13, c[0x0][0x3f4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*3920*/                   IADD3.X R89, PT, PT, RZ, UR17, R8, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*3930*/                   LDCU UR18, c[0x0][0x3f8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*3940*/                   LDCU.64 UR14, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*3950*/                   LDCU.64 UR16, c[0x0][0x390] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*3960*/                   LDCU.64 UR8, c[0x0][0x3e8] ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*3970*/                   DEPBAR.LE SB0, 0x0 ;
        /*3980*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 202
        /*3990*/                   PLOP3.LUT P3, PT, P1, P3, PT, 0x80, 0x8 ;
        /*39a0*/                   PLOP3.LUT P2, PT, P1, P2, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*39b0*/                   LDSM.16.M88.4 R44, [R70+UR4+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*39c0*/                   LDSM.16.M88.4 R48, [R68+UR4] ;
	// Compute QK with tensor cores and update max, scale and exponentials for online softmax.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*39d0*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*39e0*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*39f0*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*3a00*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*3a10*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*3a20*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*3a30*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
        /*3a40*/                   HMMA.16816.F32.BF16 R52, R52, R48, RZ ;
        /*3a50*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3a60*/                   HMMA.16816.F32.BF16 R44, R44, R50, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3a70*/                   LDSM.16.M88.4 R48, [R69+UR4+0x8000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3a80*/                   LDSM.16.M88.4 R52, [R67+UR4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3a90*/                   IMAD.MOV.U32 R56, RZ, RZ, R48.reuse ;
        /*3aa0*/                   IMAD.MOV.U32 R57, RZ, RZ, R48 ;
        /*3ab0*/                   IMAD.MOV.U32 R58, RZ, RZ, R49 ;
        /*3ac0*/                   IMAD.MOV.U32 R59, RZ, RZ, R49 ;
        /*3ad0*/                   IMAD.MOV.U32 R48, RZ, RZ, R50.reuse ;
        /*3ae0*/                   IMAD.MOV.U32 R49, RZ, RZ, R50 ;
        /*3af0*/                   IMAD.MOV.U32 R50, RZ, RZ, R51 ;
        /*3b00*/                   HMMA.16816.F32.BF16 R44, R56, R52, R44 ;
        /*3b10*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3b20*/                   HMMA.16816.F32.BF16 R52, R48, R54, R44 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3b30*/                   LDSM.16.M88.4 R44, [R70+UR4+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3b40*/                   LDSM.16.M88.4 R48, [R68+UR4+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3b50*/                   IMAD.MOV.U32 R56, RZ, RZ, R44.reuse ;
        /*3b60*/                   IMAD.MOV.U32 R57, RZ, RZ, R44 ;
        /*3b70*/                   IMAD.MOV.U32 R58, RZ, RZ, R45 ;
        /*3b80*/                   IMAD.MOV.U32 R59, RZ, RZ, R45 ;
        /*3b90*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*3ba0*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*3bb0*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
        /*3bc0*/                   HMMA.16816.F32.BF16 R52, R56, R48, R52 ;
        /*3bd0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3be0*/                   HMMA.16816.F32.BF16 R48, R44, R50, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3bf0*/                   LDSM.16.M88.4 R44, [R69+UR4+0x8080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3c00*/                   LDSM.16.M88.4 R52, [R67+UR4+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3c10*/                   IMAD.MOV.U32 R56, RZ, RZ, R44.reuse ;
        /*3c20*/                   IMAD.MOV.U32 R57, RZ, RZ, R44 ;
        /*3c30*/                   IMAD.MOV.U32 R58, RZ, RZ, R45 ;
        /*3c40*/                   IMAD.MOV.U32 R59, RZ, RZ, R45 ;
        /*3c50*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*3c60*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*3c70*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
        /*3c80*/                   HMMA.16816.F32.BF16 R48, R56, R52, R48 ;
        /*3c90*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3ca0*/                   HMMA.16816.F32.BF16 R52, R44, R54, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3cb0*/                   LDSM.16.M88.4 R44, [R70+UR4+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3cc0*/                   LDSM.16.M88.4 R48, [R68+UR4+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3cd0*/                   IMAD.MOV.U32 R56, RZ, RZ, R44.reuse ;
        /*3ce0*/                   IMAD.MOV.U32 R57, RZ, RZ, R44 ;
        /*3cf0*/                   IMAD.MOV.U32 R58, RZ, RZ, R45 ;
        /*3d00*/                   IMAD.MOV.U32 R59, RZ, RZ, R45 ;
        /*3d10*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*3d20*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*3d30*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
        /*3d40*/                   HMMA.16816.F32.BF16 R52, R56, R48, R52 ;
        /*3d50*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3d60*/                   HMMA.16816.F32.BF16 R48, R44, R50, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3d70*/                   LDSM.16.M88.4 R44, [R69+UR4+0x8100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3d80*/                   LDSM.16.M88.4 R52, [R67+UR4+0x100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3d90*/                   IMAD.MOV.U32 R56, RZ, RZ, R44.reuse ;
        /*3da0*/                   IMAD.MOV.U32 R57, RZ, RZ, R44 ;
        /*3db0*/                   IMAD.MOV.U32 R58, RZ, RZ, R45 ;
        /*3dc0*/                   IMAD.MOV.U32 R59, RZ, RZ, R45 ;
        /*3dd0*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*3de0*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*3df0*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
        /*3e00*/                   HMMA.16816.F32.BF16 R48, R56, R52, R48 ;
        /*3e10*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3e20*/                   HMMA.16816.F32.BF16 R52, R44, R54, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3e30*/                   LDSM.16.M88.4 R44, [R70+UR4+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3e40*/                   LDSM.16.M88.4 R48, [R68+UR4+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3e50*/                   IMAD.MOV.U32 R56, RZ, RZ, R44.reuse ;
        /*3e60*/                   IMAD.MOV.U32 R57, RZ, RZ, R44 ;
        /*3e70*/                   IMAD.MOV.U32 R58, RZ, RZ, R45 ;
        /*3e80*/                   IMAD.MOV.U32 R59, RZ, RZ, R45 ;
        /*3e90*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*3ea0*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*3eb0*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
        /*3ec0*/                   HMMA.16816.F32.BF16 R52, R56, R48, R52 ;
        /*3ed0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*3ee0*/                   HMMA.16816.F32.BF16 R48, R44, R50, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*3ef0*/                   LDSM.16.M88.4 R44, [R69+UR4+0x8180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*3f00*/                   LDSM.16.M88.4 R52, [R67+UR4+0x180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3f10*/                   IMAD.MOV.U32 R56, RZ, RZ, R44.reuse ;
        /*3f20*/                   IMAD.MOV.U32 R57, RZ, RZ, R44 ;
        /*3f30*/                   IMAD.MOV.U32 R58, RZ, RZ, R45 ;
        /*3f40*/                   IMAD.MOV.U32 R59, RZ, RZ, R45 ;
        /*3f50*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*3f60*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*3f70*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
        /*3f80*/                   HMMA.16816.F32.BF16 R48, R56, R52, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*3f90*/                   LDS.64 R52, [R77+UR4+0x9280] ;
        /*3fa0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 241
        /*3fb0*/                   HMMA.16816.F32.BF16 R44, R44, R54, R48 ;
        /*3fc0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 245
        /*3fd0*/                   FMUL R44, R75.reuse, R44 ;
        /*3fe0*/                   FMUL R45, R75, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*3ff0*/                   SEL R52, R52, 0xffffffff, P3 ;
        /*4000*/                   SEL R53, R53, 0xffffffff, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*4010*/                   ISETP.GE.AND P4, PT, R52.reuse, UR7, PT ;
        /*4020*/                   ISETP.GE.AND P5, PT, R53, UR7, PT ;
        /*4030*/                   ISETP.GT.AND P4, PT, R52, -0x1, !P4 ;
        /*4040*/                   ISETP.GT.AND P5, PT, R53, -0x1, !P5 ;
        /*4050*/                   PLOP3.LUT P4, PT, P3, P4, PT, 0x80, 0x8 ;
        /*4060*/                   PLOP3.LUT P5, PT, P2, P5, PT, 0x80, 0x8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 246
        /*4070*/                   FSEL R47, R44, -1.00000002004087734272e+20, P4 ;
        /*4080*/                   FSEL R45, R45, -1.00000002004087734272e+20, P5 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4090*/                   FMNMX R44, R47, R45, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*40a0*/                   SHFL.BFLY PT, R49, R44, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*40b0*/                   FMNMX R49, R44, R49, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*40c0*/                   SHFL.BFLY PT, R46, R49, 0x1, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*40d0*/                   FMNMX R51, R49, R46, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*40e0*/                   STS [R66+UR4+0x9000], R51 ;
        /*40f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*4100*/                   LDS R46, [R65+0x9000] ;
        /*4110*/                   SHFL.BFLY PT, R53, R46, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 170
        /*4120*/                   FMNMX R48, R46, R53, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 191
        /*4130*/                   SHFL.BFLY PT, R56, R48, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 247
        /*4140*/                   FMNMX3 R56, R85, R48, R56, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4150*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4160*/                   FADD R52, R47, -R56.reuse ;
        /*4170*/                   FADD R53, R45, -R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*4180*/                   FADD R57, -R56, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 250
        /*4190*/                   MUFU.EX2 R52, R52 ;
        /*41a0*/                   MUFU.EX2 R53, R53 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 248
        /*41b0*/                   MUFU.EX2 R57, R57 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 249
        /*41c0*/                   FSEL R58, R52, RZ, P4 ;
        /*41d0*/                   FSEL R55, R53, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*41e0*/                   F2FP.BF16.F32.PACK_AB R59, R55, R58 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*41f0*/                   FADD R58, R58, R55 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4200*/                   FMUL R12, R57.reuse, R12 ;
        /*4210*/                   FMUL R13, R57.reuse, R13 ;
        /*4220*/                   FMUL R14, R57.reuse, R14 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4230*/                   STSM.16.M88 [R64+0x9000], R59 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4240*/                   FMUL R15, R57.reuse, R15 ;
        /*4250*/                   FMUL R16, R57.reuse, R16 ;
        /*4260*/                   FMUL R17, R57.reuse, R17 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4270*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4280*/                   FMUL R18, R57.reuse, R18 ;
        /*4290*/                   FMUL R19, R57.reuse, R19 ;
        /*42a0*/                   FMUL R20, R57.reuse, R20 ;
        /*42b0*/                   FMUL R21, R57.reuse, R21 ;
        /*42c0*/                   FMUL R22, R57.reuse, R22 ;
        /*42d0*/                   FMUL R23, R57.reuse, R23 ;
        /*42e0*/                   FMUL R24, R57.reuse, R24 ;
        /*42f0*/                   FMUL R25, R57.reuse, R25 ;
        /*4300*/                   FMUL R26, R57.reuse, R26 ;
        /*4310*/                   FMUL R27, R57.reuse, R27 ;
        /*4320*/                   FMUL R28, R57.reuse, R28 ;
        /*4330*/                   FMUL R29, R57.reuse, R29 ;
        /*4340*/                   FMUL R30, R57.reuse, R30 ;
        /*4350*/                   FMUL R31, R57.reuse, R31 ;
        /*4360*/                   FMUL R32, R57.reuse, R32 ;
        /*4370*/                   FMUL R33, R57.reuse, R33 ;
        /*4380*/                   FMUL R34, R57.reuse, R34 ;
        /*4390*/                   FMUL R35, R57.reuse, R35 ;
        /*43a0*/                   FMUL R36, R57.reuse, R36 ;
        /*43b0*/                   FMUL R37, R57.reuse, R37 ;
        /*43c0*/                   FMUL R38, R57.reuse, R38 ;
        /*43d0*/                   FMUL R39, R57.reuse, R39 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*43e0*/                   SHFL.BFLY PT, R59, R58, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*43f0*/                   FMUL R40, R57.reuse, R40 ;
        /*4400*/                   FMUL R41, R57.reuse, R41 ;
        /*4410*/                   FMUL R42, R57.reuse, R42 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4420*/                   LDSM.16.M88.4 R44, [R63+0x9000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 255
        /*4430*/                   FMUL R43, R57, R43 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4440*/                   LDSM.16.MT88.4 R48, [R62+UR4+0x4000] ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4450*/                   FADD R59, R58, R59 ;
	// Compute PV with tensor cores and rescale the accumulated values using the new running maximum.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4460*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*4470*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*4480*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*4490*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*44a0*/                   HMMA.16816.F32.BF16 R12, R52, R48, R12 ;
        /*44b0*/                   IMAD.MOV.U32 R52, RZ, RZ, R46.reuse ;
        /*44c0*/                   IMAD.MOV.U32 R53, RZ, RZ, R46 ;
        /*44d0*/                   IMAD.MOV.U32 R54, RZ, RZ, R47.reuse ;
        /*44e0*/                   IMAD.MOV.U32 R55, RZ, RZ, R47 ;
        /*44f0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*4500*/                   HMMA.16816.F32.BF16 R12, R52, R50, R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4510*/                   LDSM.16.MT88.4 R48, [R61+UR4+0x4000] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4520*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*4530*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*4540*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*4550*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*4560*/                   HMMA.16816.F32.BF16 R16, R52, R48, R16 ;
        /*4570*/                   IMAD.MOV.U32 R52, RZ, RZ, R46.reuse ;
        /*4580*/                   IMAD.MOV.U32 R53, RZ, RZ, R46 ;
        /*4590*/                   IMAD.MOV.U32 R54, RZ, RZ, R47.reuse ;
        /*45a0*/                   IMAD.MOV.U32 R55, RZ, RZ, R47 ;
        /*45b0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*45c0*/                   HMMA.16816.F32.BF16 R16, R52, R50, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*45d0*/                   LDSM.16.MT88.4 R48, [R62+UR4+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*45e0*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*45f0*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*4600*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*4610*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*4620*/                   HMMA.16816.F32.BF16 R20, R52, R48, R20 ;
        /*4630*/                   IMAD.MOV.U32 R52, RZ, RZ, R46.reuse ;
        /*4640*/                   IMAD.MOV.U32 R53, RZ, RZ, R46 ;
        /*4650*/                   IMAD.MOV.U32 R54, RZ, RZ, R47.reuse ;
        /*4660*/                   IMAD.MOV.U32 R55, RZ, RZ, R47 ;
        /*4670*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*4680*/                   HMMA.16816.F32.BF16 R20, R52, R50, R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4690*/                   LDSM.16.MT88.4 R48, [R61+UR4+0x4080] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*46a0*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*46b0*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*46c0*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*46d0*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*46e0*/                   HMMA.16816.F32.BF16 R24, R52, R48, R24 ;
        /*46f0*/                   IMAD.MOV.U32 R52, RZ, RZ, R46.reuse ;
        /*4700*/                   IMAD.MOV.U32 R53, RZ, RZ, R46 ;
        /*4710*/                   IMAD.MOV.U32 R54, RZ, RZ, R47.reuse ;
        /*4720*/                   IMAD.MOV.U32 R55, RZ, RZ, R47 ;
        /*4730*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*4740*/                   HMMA.16816.F32.BF16 R24, R52, R50, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4750*/                   LDSM.16.MT88.4 R48, [R62+UR4+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4760*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*4770*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*4780*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*4790*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*47a0*/                   HMMA.16816.F32.BF16 R28, R52, R48, R28 ;
        /*47b0*/                   IMAD.MOV.U32 R52, RZ, RZ, R46.reuse ;
        /*47c0*/                   IMAD.MOV.U32 R53, RZ, RZ, R46 ;
        /*47d0*/                   IMAD.MOV.U32 R54, RZ, RZ, R47.reuse ;
        /*47e0*/                   IMAD.MOV.U32 R55, RZ, RZ, R47 ;
        /*47f0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*4800*/                   HMMA.16816.F32.BF16 R28, R52, R50, R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4810*/                   LDSM.16.MT88.4 R48, [R61+UR4+0x4100] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4820*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*4830*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*4840*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*4850*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*4860*/                   HMMA.16816.F32.BF16 R32, R52, R48, R32 ;
        /*4870*/                   IMAD.MOV.U32 R52, RZ, RZ, R46.reuse ;
        /*4880*/                   IMAD.MOV.U32 R53, RZ, RZ, R46 ;
        /*4890*/                   IMAD.MOV.U32 R54, RZ, RZ, R47.reuse ;
        /*48a0*/                   IMAD.MOV.U32 R55, RZ, RZ, R47 ;
        /*48b0*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*48c0*/                   HMMA.16816.F32.BF16 R32, R52, R50, R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*48d0*/                   LDSM.16.MT88.4 R48, [R62+UR4+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*48e0*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*48f0*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*4900*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*4910*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
        /*4920*/                   HMMA.16816.F32.BF16 R36, R52, R48, R36 ;
        /*4930*/                   IMAD.MOV.U32 R52, RZ, RZ, R46.reuse ;
        /*4940*/                   IMAD.MOV.U32 R53, RZ, RZ, R46 ;
        /*4950*/                   IMAD.MOV.U32 R54, RZ, RZ, R47.reuse ;
        /*4960*/                   IMAD.MOV.U32 R55, RZ, RZ, R47 ;
        /*4970*/                   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
        /*4980*/                   HMMA.16816.F32.BF16 R36, R52, R50, R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4990*/                   LDSM.16.MT88.4 R48, [R61+UR4+0x4180] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*49a0*/                   IMAD.MOV.U32 R52, RZ, RZ, R44.reuse ;
        /*49b0*/                   IMAD.MOV.U32 R53, RZ, RZ, R44 ;
        /*49c0*/                   IMAD.MOV.U32 R54, RZ, RZ, R45.reuse ;
        /*49d0*/                   IMAD.MOV.U32 R55, RZ, RZ, R45 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*49e0*/                   IMAD.IADD R44, R60, 0x1, R73 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*49f0*/                   IMAD.IADD R45, R79, 0x1, R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4a00*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*4a10*/                   ISETP.GE.U32.AND P2, PT, R44, R84, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4a20*/                   IMNMX R45, R45, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*4a30*/                   SEL R45, R45, 0xffffffff, !P2 ;
        /*4a40*/                   ISETP.LT.U32.AND P2, PT, R45, 0x100100, P1 ;
        /*4a50*/                   ISETP.LT.AND P4, PT, R10, R71, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4a60*/                   HMMA.16816.F32.BF16 R40, R52, R48, R40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4a70*/                   SHFL.BFLY PT, R52, R59, 0x1, 0x1f ;
        /*4a80*/                   IMNMX R48, RZ, R45, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*4a90*/                   IMAD.HI.U32 R49, R48, 0x78787879, RZ ;
        /*4aa0*/                   SHF.R.U32.HI R49, RZ, 0x9, R49 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4ab0*/                   IMNMX.U32 R44, R49, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*4ac0*/                   LEA R54, P3, R44, R4, 0x2 ;
        /*4ad0*/                   LEA.HI.X R55, R44, R5, RZ, 0x2, P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4ae0*/                   FADD R85, R59, R52 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4af0*/                   IMAD.MOV.U32 R52, RZ, RZ, -0x1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4b00*/                   STS [R66+UR4+0x9000], R85 ;
        /*4b10*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4b20*/                   IMAD.MOV.U32 R53, RZ, RZ, -0x1 ;
        /*4b30*/               @P4 LDG.E R52, desc[UR10][R54.64] ;
        /*4b40*/               @P4 LDG.E R53, desc[UR10][R54.64] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4b50*/                   IMAD.MOV.U32 R44, RZ, RZ, R46.reuse ;
        /*4b60*/                   IMAD.MOV.U32 R45, RZ, RZ, R46 ;
        /*4b70*/                   IMAD.MOV.U32 R46, RZ, RZ, R47 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 201
        /*4b80*/                   IMAD R49, R49, -0x440, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 253
        /*4b90*/                   IMAD.MOV.U32 R85, RZ, RZ, R56 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 252
        /*4ba0*/                   HMMA.16816.F32.BF16 R40, R44, R50, R40 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*4bb0*/                   LOP3.LUT R44, R73, 0x1f, R0, 0xf8, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4bc0*/                   LDS R50, [R65+0x9000] ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*4bd0*/                   IMAD.IADD R44, R44, 0x1, -R83 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*4be0*/                   IMAD.IADD R45, R79, 0x1, R44 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 275
        /*4bf0*/                   ISETP.GE.U32.AND P3, PT, R44, R84, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c00*/                   IMNMX R45, R45, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*4c10*/                   SEL R45, R45, 0xffffffff, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 202
        /*4c20*/                   ISETP.GE.U32.AND P3, PT, R45, 0x100100, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4c30*/                   IMNMX R45, RZ, R45, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4c40*/                   SEL R44, RZ, 0x4, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*4c50*/                   ISETP.GE.AND P3, PT, R10, R71, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*4c60*/                   IMAD.HI.U32 R45, R45, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4c70*/                   SEL R44, R44, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 200
        /*4c80*/                   SHF.R.U32.HI R45, RZ, 0x9, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4c90*/                   SEL R44, R44, RZ, !P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4ca0*/                   IMNMX.U32 R45, R45, 0x3c3, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4cb0*/              @!P0 ISETP.NE.U32.AND P4, PT, R44, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 204
        /*4cc0*/                   LEA R46, P5, R45, R4, 0x2 ;
        /*4cd0*/                   LEA.HI.X R47, R45, R5, RZ, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 203
        /*4ce0*/              @!PT LDS RZ, [RZ] ;
        /*4cf0*/              @!PT LDS RZ, [RZ] ;
        /*4d00*/              @!PT LDS RZ, [RZ] ;
        /*4d10*/              @!P0 LDGSTS.E [R78+0x9280], desc[UR10][R46.64], P4 ;
        /*4d20*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 231
        /*4d30*/                   IMAD R46, R49, UR18, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4d40*/                   IMNMX R51, RZ, R52, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 215
        /*4d50*/                   IMAD.WIDE.U32 R44, R51, UR8, RZ ;
        /*4d60*/                   IMAD R51, R51, UR6, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*4d70*/                   LEA R54, P4, R44, UR14, 0x1 ;
        /*4d80*/                   LEA.HI.X R58, R44, UR15, R51, 0x1, P4 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4d90*/                   IMNMX R51, RZ, R53, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 230
        /*4da0*/                   IMAD.WIDE.U32 R44, R51, UR13, RZ ;
        /*4db0*/                   IMAD R45, R51, UR5, R45 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*4dc0*/                   LEA R48, P4, R44, UR16, 0x1 ;
        /*4dd0*/                   LEA.HI.X R45, R44, UR17, R45, 0x1, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 216
        /*4de0*/                   IMAD R44, R49, UR9, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4df0*/                   SHFL.BFLY PT, R49, R50, 0x2, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*4e00*/                   IMAD.SHL.U32 R51, R44.reuse, 0x2, RZ ;
        /*4e10*/                   IMAD.HI R47, R44, 0x2, RZ ;
        /*4e20*/                   IADD3 R51, P4, P5, R9, R51, R54 ;
        /*4e30*/                   IADD3.X R47, PT, PT, R7, R47, R58, P4, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*4e40*/                   ISETP.GE.AND P5, PT, R52.reuse, UR7, PT ;
        /*4e50*/                   ISETP.GT.AND P4, PT, R52, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*4e60*/                   IMAD.SHL.U32 R52, R46.reuse, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4e70*/                   SEL R44, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*4e80*/                   IMAD.HI R46, R46, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*4e90*/                   ISETP.GE.AND P5, PT, R53, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4ea0*/                   SEL R44, R44, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 210
        /*4eb0*/                   ISETP.GT.AND P4, PT, R53, -0x1, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*4ec0*/                   FADD R49, R50, R49 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4ed0*/                   SEL R44, R44, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4ee0*/                   SEL R53, RZ, 0x10, P5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4ef0*/                   SEL R44, R44, RZ, !P3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*4f00*/                   SHFL.BFLY PT, R50, R49, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4f10*/                   SEL R53, R53, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*4f20*/                   IADD3 R55, P5, P6, R11, R52, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4f30*/                   ISETP.NE.U32.AND P4, PT, R44, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4f40*/                   SEL R53, R53, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*4f50*/                   IADD3.X R45, PT, PT, R8, R46, R45, P5, P6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*4f60*/                   IADD3 R46, P2, PT, R6.reuse, R51, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4f70*/                   SEL R53, R53, RZ, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*4f80*/                   IADD3 R44, P3, PT, R6, R55, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 214
        /*4f90*/                   IMAD.X R47, RZ, RZ, R47, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*4fa0*/                   ISETP.NE.U32.AND P2, PT, R53, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*4fb0*/                   LOP3.LUT R48, R73, R74, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 229
        /*4fc0*/                   IMAD.X R45, RZ, RZ, R45, P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*4fd0*/                   LDGSTS.E.BYPASS.128 [R82], desc[UR10][R46.64], P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*4fe0*/                   IADD3 R53, PT, PT, R10, 0x40, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*4ff0*/                   IMAD.IADD R48, R48, 0x1, -R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5000*/                   LDGSTS.E.BYPASS.128 [R82+0x1000], desc[UR10][R90.64], !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*5010*/                   ISETP.GE.U32.AND P4, PT, R53, R80, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*5020*/                   FADD R50, R49, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5030*/                   LDGSTS.E.BYPASS.128 [R82+0x2000], desc[UR10][R90.64], !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 257
        /*5040*/                   FFMA R76, R57, R76, R50 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5050*/                   LDGSTS.E.BYPASS.128 [R82+0x3000], desc[UR10][R90.64], !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*5060*/                   LOP3.LUT R46, R73, R72, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*5070*/                   IMAD.IADD R47, R79, 0x1, R48 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 177
        /*5080*/                   LEA R73, R10, 0x1000, 0x5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5090*/                   LDGSTS.E.BYPASS.128 [R81], desc[UR10][R90.64], !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*50a0*/                   IMAD.MOV.U32 R10, RZ, RZ, 0x40 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 274
        /*50b0*/                   IMAD.IADD R46, R46, 0x1, -R83 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*50c0*/                   LDGSTS.E.BYPASS.128 [R81+0x1000], desc[UR10][R90.64], !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*50d0*/                   IMNMX R47, R47, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 279
        /*50e0*/                   IMAD.IADD R51, R79, 0x1, R46 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*50f0*/                   LDGSTS.E.BYPASS.128 [R81+0x2000], desc[UR10][R90.64], !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 202
        /*5100*/                   ISETP.GE.U32.AND P3, PT, R47, 0x100100, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5110*/                   LDGSTS.E.BYPASS.128 [R81+0x3000], desc[UR10][R90.64], !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*5120*/                   IMNMX R51, R51, -0x1, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 281
        /*5130*/                   ISETP.LT.U32.AND P3, PT, R48, R84, !P3 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 213
        /*5140*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5150*/                   LDGSTS.E.BYPASS.128 [R82+0x4000], desc[UR10][R44.64], P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 202
        /*5160*/                   ISETP.GE.U32.AND P2, PT, R51, 0x100100, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*5170*/                   LDGSTS.E.BYPASS.128 [R82+0x5000], desc[UR10][R88.64], !PT ;
        /*5180*/                   ISETP.LT.U32.AND P2, PT, R46, R84, !P2 ;
        /*5190*/                   LDGSTS.E.BYPASS.128 [R82+0x6000], desc[UR10][R88.64], !PT ;
        /*51a0*/                   LDGSTS.E.BYPASS.128 [R82+0x7000], desc[UR10][R88.64], !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*51b0*/              @!P0 IMAD.MOV.U32 R44, RZ, RZ, R86 ;
        /*51c0*/              @!P0 IMAD.MOV.U32 R45, RZ, RZ, R87 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 228
        /*51d0*/                   LDGSTS.E.BYPASS.128 [R81+0x4000], desc[UR10][R88.64], !PT ;
        /*51e0*/                   LDGSTS.E.BYPASS.128 [R81+0x5000], desc[UR10][R88.64], !PT ;
        /*51f0*/                   LDGSTS.E.BYPASS.128 [R81+0x6000], desc[UR10][R88.64], !PT ;
        /*5200*/                   LDGSTS.E.BYPASS.128 [R81+0x7000], desc[UR10][R88.64], !PT ;
        /*5210*/                   LDGDEPBAR ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*5220*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*5230*/              @!PT LDS RZ, [RZ] ;
        /*5240*/              @!PT LDS RZ, [RZ] ;
        /*5250*/              @!PT LDS RZ, [RZ] ;
        /*5260*/              @!P0 LDGSTS.E [R78+0x9200], desc[UR10][R44.64+0x7fc], !PT ;
        /*5270*/                   LDGDEPBAR ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*5280*/              @!P4 BRA `(.L_x_1) ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*5290*/                   FMNMX R6, R76, 9.999999682655225389e-21, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*52a0*/                   IMAD.MOV.U32 R8, RZ, RZ, 0x3dc6b27f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*52b0*/                   LDC R11, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*52c0*/                   DEPBAR.LE SB0, 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*52d0*/                   IADD3 R4, PT, PT, R6, -0x3f3504f3, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 154
        /*52e0*/                   IMAD.SHL.U32 R15, R0, 0x10, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 176
        /*52f0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*5300*/                   ISETP.GE.U32.AND P1, PT, R6, 0x7f800000, PT ;
        /*5310*/                   LOP3.LUT R5, R4, 0xff800000, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*5320*/                   FSETP.GT.AND P0, PT, |R6|, 8.50705917302346158658e+37, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*5330*/                   LDC.64 R34, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*5340*/                   FSETP.GEU.AND P2, PT, |R6|.reuse, 1.175494350822287508e-38, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*5350*/                   IMAD.IADD R4, R6, 0x1, -R5 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*5360*/                   LDCU.64 UR6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*5370*/                   FADD R7, R4, -1 ;
        /*5380*/                   FFMA.FTZ R4, R7, R8, -0.16845393180847167969 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*5390*/               @P0 FMUL R11, R11, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*53a0*/                   FFMA.FTZ R4, R7, R4, 0.1716887056827545166 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*53b0*/              @!P2 FMUL R11, R11, 16777216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*53c0*/                   FFMA.FTZ R4, R7, R4, -0.17900948226451873779 ;
        /*53d0*/                   FFMA.FTZ R4, R7, R4, 0.20512372255325317383 ;
        /*53e0*/                   FFMA.FTZ R4, R7, R4, -0.24046532809734344482 ;
        /*53f0*/                   FFMA.FTZ R4, R7, R4, 0.28857114911079406738 ;
        /*5400*/                   FFMA.FTZ R4, R7, R4, -0.36067417263984680176 ;
        /*5410*/                   FFMA.FTZ R4, R7, R4, 0.48089820146560668945 ;
        /*5420*/                   FFMA.FTZ R4, R7, R4, -0.72134751081466674805 ;
        /*5430*/                   FMUL R4, R7, R4 ;
        /*5440*/                   FMUL R8, R7.reuse, R4 ;
        /*5450*/                   I2FP.F32.S32 R4, R5 ;
        /*5460*/               @P1 IMAD.MOV.U32 R5, RZ, RZ, 0x7f800000 ;
        /*5470*/                   FFMA.FTZ R7, R7, 1.4426950216293334961, R8 ;
	//## File "/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py", line 269
        /*5480*/                   IMAD.SHL.U32 R8, R0, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*5490*/                   FFMA.FTZ R4, R4, 1.1920928955078125e-07, RZ ;
        /*54a0*/                   FADD R4, R4, R7 ;
        /*54b0*/               @P1 FFMA.FTZ R4, R6.reuse, R5, +INF  ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*54c0*/               @P0 FMUL R6, R6, 0.25 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*54d0*/                   IMAD.SHL.U32 R5, R0.reuse, 0x100, RZ ;
        /*54e0*/                   LOP3.LUT R7, R0, 0x1, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 296
        /*54f0*/                   FADD R85, R4, R85 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*5500*/              @!P2 FMUL R6, R6, 16777216 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*5510*/                   SHF.R.S32.HI R4, RZ, 0x6, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5520*/                   LOP3.LUT R5, R5, 0xc00, RZ, 0xc0, !PT ;
        /*5530*/                   IMAD.MOV R10, RZ, RZ, -R7 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*5540*/                   SGXT R4, R4, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*5550*/                   MUFU.RCP R6, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5560*/                   LOP3.LUT R9, R5, 0xf0, R8, 0xf8, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*5570*/                   IMAD.SHL.U32 R5, R0, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*5580*/                   SHF.R.U32.HI R8, RZ, 0x3, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5590*/                   LOP3.LUT R9, R9, 0x60, R0, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 260
        /*55a0*/                   FSETP.GT.AND P1, PT, R76, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*55b0*/                   SGXT.U32 R8, R8, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*55c0*/                   LOP3.LUT R9, R9, 0x1008, R10, 0xf8, !PT ;
        /*55d0*/                   LOP3.LUT R4, R4, 0x420, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*55e0*/                   LOP3.LUT R8, R8, 0x1c, R5, 0xf8, !PT ;
	// Multi-split specializations store FP32 partial values plus log2 normalizers for a second launch. Empty splits emit neutral partials.
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 294
        /*55f0*/                   SEL R85, R85, 0xff800000, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 265
        /*5600*/                   FMUL R6, R6, R11 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5610*/                   LOP3.LUT R7, R9, 0x8, RZ, 0x3c, !PT ;
        /*5620*/                   LOP3.LUT R11, R4, 0x370, R15, 0x78, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 268
        /*5630*/                   FMUL R41, R6.reuse, R41 ;
        /*5640*/                   FMUL R40, R6.reuse, R40 ;
        /*5650*/                   FMUL R37, R6.reuse, R37 ;
        /*5660*/                   FMUL R36, R6.reuse, R36 ;
        /*5670*/                   FMUL R33, R6.reuse, R33 ;
        /*5680*/                   FMUL R32, R6.reuse, R32 ;
        /*5690*/                   FMUL R29, R6.reuse, R29 ;
        /*56a0*/                   FMUL R28, R6.reuse, R28 ;
        /*56b0*/                   FMUL R25, R6.reuse, R25 ;
        /*56c0*/                   FMUL R24, R6.reuse, R24 ;
        /*56d0*/                   FMUL R21, R6.reuse, R21 ;
        /*56e0*/                   FMUL R20, R6.reuse, R20 ;
        /*56f0*/                   FMUL R12, R6.reuse, R12 ;
        /*5700*/                   FMUL R13, R6.reuse, R13 ;
        /*5710*/                   FMUL R17, R6.reuse, R17 ;
        /*5720*/                   FMUL R6, R6, R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*5730*/                   SEL R20, R20, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*5740*/                   SHFL.IDX PT, R4, R85, R8, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*5750*/                   SEL R12, R12, RZ, P1 ;
        /*5760*/                   SEL R13, R13, RZ, P1 ;
        /*5770*/                   SEL R21, R21, RZ, P1 ;
        /*5780*/                   SEL R28, R28, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5790*/                   STS.64 [R9+UR4], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*57a0*/                   SEL R29, R29, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 299
        /*57b0*/                   LDC R8, c[0x0][0x418] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*57c0*/                   SEL R36, R36, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*57d0*/                   STS.64 [R9+UR4+0x100], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*57e0*/                   SEL R37, R37, RZ, P1 ;
        /*57f0*/                   SEL R16, R6, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5800*/                   STS.64 [R9+UR4+0x200], R28 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*5810*/                   SEL R17, R17, RZ, P1 ;
        /*5820*/                   SEL R24, R24, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5830*/                   STS.64 [R9+UR4+0x300], R36 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*5840*/                   SEL R25, R25, RZ, P1 ;
        /*5850*/                   SEL R32, R32, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5860*/                   STS.64 [R7+UR4], R16 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*5870*/                   SEL R33, R33, RZ, P1 ;
        /*5880*/                   SEL R40, R40, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5890*/                   STS.64 [R7+UR4+0x100], R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 266
        /*58a0*/                   SEL R41, R41, RZ, P1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*58b0*/                   LOP3.LUT R6, R11, 0x8, R0.reuse, 0xf8, !PT ;
        /*58c0*/                   STS.64 [R7+UR4+0x200], R32 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*58d0*/                   SHF.R.U32.HI R29, RZ, 0x6, R0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 299
        /*58e0*/                   IMAD R3, R3, R8, UR12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*58f0*/                   LOP3.LUT R26, R6.reuse, 0x1008, RZ, 0x3c, !PT ;
        /*5900*/                   STS.64 [R7+UR4+0x300], R40 ;
        /*5910*/                   LOP3.LUT R27, R6, 0x840, RZ, 0x3c, !PT ;
        /*5920*/                   LOP3.LUT R28, R6, 0x1848, RZ, 0x3c, !PT ;
        /*5930*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 153
        /*5940*/                   IMAD.SHL.U32 R24, R2, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*5950*/                   LOP3.LUT P0, RZ, R0, 0x78, RZ, 0xc0, !PT ;
        /*5960*/                   IMAD.SHL.U32 R2, R2, 0x20, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 150
        /*5970*/                   LOP3.LUT R33, R0, 0x7, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 159
        /*5980*/                   SGXT.U32 R0, R29, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 302
        /*5990*/                   LEA R31, P3, R3, R24, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*59a0*/                   IMAD.SHL.U32 R29, R33, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 158
        /*59b0*/                   LOP3.LUT R5, R5, 0xfc, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 302
        /*59c0*/                   LOP3.LUT R7, R31, 0x2, R0.reuse, 0xfe, !PT ;
        /*59d0*/                   LEA.HI.X.SX32 R32, R3, RZ, 0x4, P3 ;
        /*59e0*/                   LOP3.LUT R25, R31, 0x4, R0, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*59f0*/                   LDS.64 R8, [R6+UR4] ;
        /*5a00*/                   LDS.64 R10, [R26+UR4] ;
        /*5a10*/                   LDS.64 R12, [R27+UR4] ;
        /*5a20*/                   LDS.64 R14, [R28+UR4] ;
        /*5a30*/                   LDS.64 R16, [R6+UR4+0x80] ;
        /*5a40*/                   LDS.64 R18, [R26+UR4+0x80] ;
        /*5a50*/                   LDS.64 R20, [R27+UR4+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*5a60*/                   LEA R6, P4, R3, R34, 0x6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5a70*/                   LDS.64 R22, [R28+UR4+0x80] ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 302
        /*5a80*/                   LOP3.LUT R26, R31, R0, RZ, 0xfc, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*5a90*/                   LEA.HI.X.SX32 R30, R3, R35, 0x6, P4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 302
        /*5aa0*/                   LOP3.LUT R27, R31, 0x6, R0, 0xfe, !PT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*5ab0*/                   IMAD.HI.U32 R0, R24, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*5ac0*/                   LEA R24, P5, R25, UR6, 0xa ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*5ad0*/                   IADD3 R28, P1, P2, R29, R2, R6 ;
        /*5ae0*/                   IMAD.HI.U32 R29, R33, 0x4, RZ ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*5af0*/                   LEA R2, P3, R26, UR6, 0xa ;
        /*5b00*/                   LEA R6, P4, R7, UR6, 0xa ;
        /*5b10*/                   LEA.HI.X R3, R26, UR7, R32.reuse, 0xa, P3 ;
        /*5b20*/                   LEA R26, P3, R27, UR6, 0xa ;
        /*5b30*/                   LEA.HI.X R7, R7, UR7, R32, 0xa, P4 ;
        /*5b40*/                   IMAD.WIDE.U32 R2, R5, 0x4, R2 ;
        /*5b50*/                   LEA.HI.X R25, R25, UR7, R32.reuse, 0xa, P5 ;
        /*5b60*/                   LEA.HI.X R27, R27, UR7, R32, 0xa, P3 ;
        /*5b70*/                   IMAD.WIDE.U32 R6, R5, 0x4, R6 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 309
        /*5b80*/                   IADD3.X R29, PT, PT, R29, R0, R30, P1, P2 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5b90*/                   STG.E.128 desc[UR10][R2.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*5ba0*/                   IMAD.WIDE.U32 R24, R5, 0x4, R24 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5bb0*/                   STG.E.128 desc[UR10][R6.64], R12 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 301
        /*5bc0*/                   IMAD.WIDE.U32 R26, R5, 0x4, R26 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 300
        /*5bd0*/                   STG.E.128 desc[UR10][R24.64], R16 ;
        /*5be0*/                   STG.E.128 desc[UR10][R26.64], R20 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 308
        /*5bf0*/              @!P0 STG.E desc[UR10][R28.64], R4 ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 314
        /*5c00*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/nvidia/ops/qsa.py", line 89
        /*5c10*/                   EXIT ;
.L_x_2:
        /*5c20*/                   BRA `(.L_x_2);
        /*5c30*/                   NOP;
        /*5c40*/                   NOP;
        /*5c50*/                   NOP;
        /*5c60*/                   NOP;
        /*5c70*/                   NOP;
        /*5c80*/                   NOP;
        /*5c90*/                   NOP;
        /*5ca0*/                   NOP;
        /*5cb0*/                   NOP;
        /*5cc0*/                   NOP;
        /*5cd0*/                   NOP;
        /*5ce0*/                   NOP;
        /*5cf0*/                   NOP;
.L_x_3:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
