// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/qsa_indexer.py
// PTX ptx/triton/_build_qsa_metadata_kernel/64dcd9a2.ptx
// PTX SHA-256 24bed59d4a7d740037a725ac34cc042f1386573fdb3b8f875c2f742bbe52eaf6
// Resources are 23 registers/thread, 0 stack bytes/thread and 0 static shared bytes/CTA.
// Triton reserves 0 dynamic shared bytes/CTA at launch.
// Builds token-to-request IDs, logical positions, compressed visibility and cache slots. The compressed owner also emits (request, work-in-request) pairs for fused K prepare.
//
// Source phases
//   L243  Read the live terminal token offset from the device so captured graphs can replay a smaller batch.
//   L253  Binary-search request boundaries. Each iteration depends on the request index selected by the previous load.
//   L278  Convert logical positions and sequence lengths to compressed-block visibility.
//   L289  Select the ring or compressed cache slot rule at compile time.
//   L337  Optional work-item path. Every work CTA repeats the request-count prefix scan.
//   L355  Prefix sum of work contributed by each request, with dummy requests masked.
//   L364  Search the prefix array for each output work item. Cross-warp dynamic gather can lower to shared memory and CTA barriers.
//   L380  Write work owner and offset, or sentinel values for capacity padding.

	.target	sm_110a

	.elftype	@"ET_EXEC"


//--------------------- .text._build_qsa_metadata_kernel --------------------------
	.section	.text._build_qsa_metadata_kernel,"ax",@progbits
	.align	128
        .global         _build_qsa_metadata_kernel
        .type           _build_qsa_metadata_kernel,@function
        .size           _build_qsa_metadata_kernel,(.L_x_20 - _build_qsa_metadata_kernel)
        .other          _build_qsa_metadata_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_build_qsa_metadata_kernel:
.text._build_qsa_metadata_kernel:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 210
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	// Read the live terminal token offset from the device so captured graphs can replay a smaller batch.
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 243
        /*0010*/                   LDCU UR7, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 237
        /*0020*/                   ACQBULK ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 243
        /*0030*/                   LDCU.64 UR8, c[0x0][0x380] ;
        /*0040*/                   LDCU.64 UR10, c[0x0][0x358] ;
        /*0050*/                   USHF.L.U32 UR6, UR7, 0x2, URZ ;
        /*0060*/                   UIMAD.WIDE UR4, UR7, 0x4, URZ ;
        /*0070*/                   UIADD3 UR6, UP0, UPT, UR6, UR8, URZ ;
        /*0080*/                   UIADD3.X UR5, UPT, UPT, UR5, UR9, URZ, UP0, !UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 244
        /*0090*/                   IMAD.U32 R2, RZ, RZ, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 246
        /*00a0*/                   S2R R0, SR_TID.X ;
	// Binary-search request boundaries. Each iteration depends on the request index selected by the previous load.
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*00b0*/                   LDCU UR4, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 244
        /*00c0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        /*00d0*/                   LDG.E R3, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*00e0*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 245
        /*00f0*/                   S2R R5, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0100*/                   UISETP.GE.AND UP0, UPT, UR4, 0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 246
        /*0110*/                   LOP3.LUT R0, R0, 0x7f, RZ, 0xc0, !PT ;
        /*0120*/                   IMAD R0, R5, 0x80, R0 ;
        /*0130*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0140*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*0150*/                   IADD3 R5, PT, PT, R3.reuse, -0x1, RZ ;
        /*0160*/                   IMAD.MOV.U32 R4, RZ, RZ, RZ ;
        /*0170*/                   IADD3 R2, PT, PT, R3, 0x1, RZ ;
        /*0180*/                   UISETP.GT.U32.AND UP1, UPT, UR4, -0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 245
        /*0190*/                   IMNMX R5, R0, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*01a0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*01b0*/                   BRA.U UP1, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*01c0*/                   UMOV UR5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*01d0*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*01e0*/                   USHF.L.U32 UR5, UR5, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*01f0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0200*/                   IADD3 R9, PT, PT, R4, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0210*/                   ISETP.GE.AND P1, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0220*/                   LEA R6, P0, R9, UR8, 0x2 ;
        /*0230*/                   LEA.HI.X.SX32 R7, R9, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0240*/               @P1 BRA `(.L_x_2) ;
        /*0250*/                   LDG.E R8, desc[UR10][R6.64] ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*0260*/                   ISETP.GT.AND P0, PT, R8, R5, PT ;
        /*0270*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0280*/              @!P1 SEL R4, R9, R4, !P0 ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0290*/                   UIADD3 UR5, UPT, UPT, UR4, 0x1, URZ ;
        /*02a0*/                   UISETP.GT.AND UP1, UPT, UR5, 0x3, UPT ;
        /*02b0*/                   BRA.U !UP1, `(.L_x_3) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*02c0*/                   LDCU UR7, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*02d0*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*02e0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*02f0*/                   UMOV UR6, 0x1 ;
.L_x_12:
        /*0300*/                   USHF.L.U32 UR5, UR6, UR4, URZ ;
        /*0310*/                   IMAD.MOV.U32 R8, RZ, RZ, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0320*/                   BSSY.RECONVERGENT B0, `(.L_x_4) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0330*/                   IMAD.MOV.U32 R4, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0340*/                   IADD3 R9, PT, PT, R8, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0350*/                   ISETP.GE.AND P1, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0360*/                   LEA R6, P0, R9, UR8, 0x2 ;
        /*0370*/                   LEA.HI.X.SX32 R7, R9, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0380*/               @P1 BRA `(.L_x_5) ;
        /*0390*/                   LDG.E R4, desc[UR10][R6.64] ;
.L_x_5:
        /*03a0*/                   NOP ;
        /*03b0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*03c0*/                   ISETP.GT.AND P0, PT, R4, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*03d0*/                   UIADD3 UR5, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*03e0*/                   BSSY.RECONVERGENT B0, `(.L_x_6) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*03f0*/              @!P1 SEL R8, R9, R8, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0400*/                   USHF.L.U32 UR5, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0410*/                   IMAD.MOV.U32 R4, RZ, RZ, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0420*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0430*/                   IADD3 R9, PT, PT, R4, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0440*/                   ISETP.GE.AND P1, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0450*/                   LEA R6, P0, R9, UR8, 0x2 ;
        /*0460*/                   LEA.HI.X.SX32 R7, R9, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0470*/               @P1 BRA `(.L_x_7) ;
        /*0480*/                   LDG.E R8, desc[UR10][R6.64] ;
.L_x_7:
        /*0490*/                   NOP ;
        /*04a0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*04b0*/                   UIADD3 UR5, UPT, UPT, UR4, -0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*04c0*/                   ISETP.GT.AND P0, PT, R8, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*04d0*/                   BSSY.RECONVERGENT B0, `(.L_x_8) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*04e0*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*04f0*/                   USHF.L.U32 UR5, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0500*/              @!P1 SEL R4, R9, R4, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0510*/                   IADD3 R9, PT, PT, R4, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0520*/                   ISETP.GE.AND P1, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0530*/                   LEA R6, P0, R9, UR8, 0x2 ;
        /*0540*/                   LEA.HI.X.SX32 R7, R9, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0550*/               @P1 BRA `(.L_x_9) ;
        /*0560*/                   LDG.E R8, desc[UR10][R6.64] ;
.L_x_9:
        /*0570*/                   NOP ;
        /*0580*/                   BSYNC.RECONVERGENT B0 ;
.L_x_8:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0590*/                   UIADD3 UR5, UPT, UPT, UR4, -0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*05a0*/                   ISETP.GT.AND P0, PT, R8, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*05b0*/                   BSSY.RECONVERGENT B0, `(.L_x_10) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*05c0*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*05d0*/                   USHF.L.U32 UR5, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*05e0*/              @!P1 SEL R4, R9, R4, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*05f0*/                   IADD3 R9, PT, PT, R4, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0600*/                   ISETP.GE.AND P1, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0610*/                   LEA R6, P0, R9, UR8, 0x2 ;
        /*0620*/                   LEA.HI.X.SX32 R7, R9, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0630*/               @P1 BRA `(.L_x_11) ;
        /*0640*/                   LDG.E R8, desc[UR10][R6.64] ;
.L_x_11:
        /*0650*/                   NOP ;
        /*0660*/                   BSYNC.RECONVERGENT B0 ;
.L_x_10:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0670*/                   UIADD3 UR4, UPT, UPT, UR4, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*0680*/                   ISETP.GT.AND P0, PT, R8, R5, PT ;
        /*0690*/                   UISETP.GT.AND UP1, UPT, UR4, 0x2, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*06a0*/              @!P1 SEL R4, R9, R4, !P0 ;
        /*06b0*/                   BRA.U UP1, `(.L_x_12) ;
.L_x_3:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*06c0*/                   UIADD3 UR5, UPT, UPT, UR4, 0x1, URZ ;
        /*06d0*/                   UISETP.GT.AND UP1, UPT, UR5, 0x1, UPT ;
        /*06e0*/                   BRA.U !UP1, `(.L_x_13) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*06f0*/                   UMOV UR5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0700*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0710*/                   USHF.L.U32 UR6, UR5, UR4, URZ ;
        /*0720*/                   IADD3 R9, PT, PT, R4, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0730*/                   ISETP.GE.AND P1, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0740*/                   LEA R6, P0, R9, UR8, 0x2 ;
        /*0750*/                   LEA.HI.X.SX32 R7, R9, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0760*/              @!P1 LDG.E R8, desc[UR10][R6.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0770*/                   UIADD3 UR6, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0780*/                   BSSY.RECONVERGENT B0, `(.L_x_14) ;
        /*0790*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*07a0*/                   USHF.L.U32 UR4, UR5, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*07b0*/                   IMAD.MOV.U32 R6, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*07c0*/                   ISETP.GT.AND P0, PT, R8, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*07d0*/                   SEL R9, R9, R4, !P0 ;
        /*07e0*/                   SEL R4, R9, R4, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*07f0*/                   IADD3 R11, PT, PT, R4, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0800*/                   ISETP.GE.AND P1, PT, R11.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0810*/                   LEA R8, P0, R11, UR8, 0x2 ;
        /*0820*/                   LEA.HI.X.SX32 R9, R11, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0830*/               @P1 BRA `(.L_x_15) ;
        /*0840*/                   LDG.E R6, desc[UR10][R8.64] ;
.L_x_15:
        /*0850*/                   NOP ;
        /*0860*/                   BSYNC.RECONVERGENT B0 ;
.L_x_14:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*0870*/                   ISETP.GT.AND P0, PT, R6, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0880*/                   UIADD3 UR4, UPT, UPT, UR6, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0890*/              @!P1 SEL R4, R11, R4, !P0 ;
.L_x_13:
        /*08a0*/                   UISETP.NE.U32.OR UP0, UPT, UR4, -0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*08b0*/                   LDCU UR6, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*08c0*/                   LDCU.64 UR8, c[0x0][0x380] ;
        /*08d0*/                   BRA.U !UP0, `(.L_x_0) ;
.L_x_18:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*08e0*/                   UMOV UR5, 0x1 ;
        /*08f0*/                   IMAD.MOV.U32 R8, RZ, RZ, R4 ;
        /*0900*/                   USHF.L.U32 UR5, UR5, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0910*/                   BSSY.RECONVERGENT B0, `(.L_x_16) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0920*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0930*/                   IMAD.MOV.U32 R4, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0940*/                   IADD3 R9, PT, PT, R8, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0950*/                   ISETP.GE.AND P1, PT, R9.reuse, UR6, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0960*/                   LEA R6, P0, R9, UR8, 0x2 ;
        /*0970*/                   LEA.HI.X.SX32 R7, R9, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0980*/               @P1 BRA `(.L_x_17) ;
        /*0990*/                   LDG.E R4, desc[UR10][R6.64] ;
.L_x_17:
        /*09a0*/                   NOP ;
        /*09b0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_16:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*09c0*/                   UISETP.NE.U32.AND UP0, UPT, UR4, -0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*09d0*/                   ISETP.GT.AND P0, PT, R4, R5, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*09e0*/              @!P1 SEL R8, R9, R8, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*09f0*/                   IMAD.MOV.U32 R4, RZ, RZ, R8 ;
        /*0a00*/                   BRA.U UP0, `(.L_x_18) ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 263
        /*0a10*/                   LDC.64 R6, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 248
        /*0a20*/                   ISETP.GE.AND P1, PT, R0, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 264
        /*0a30*/                   IMAD.MOV.U32 R5, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 247
        /*0a40*/                   LDCU UR4, c[0x0][0x3c4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 265
        /*0a50*/                   IMAD.MOV.U32 R18, RZ, RZ, RZ ;
        /*0a60*/                   LDC.64 R8, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 297
        /*0a70*/                   LDC.64 R12, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 263
        /*0a80*/                   IMAD.WIDE R14, R4, 0x4, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 285
        /*0a90*/                   LDC.64 R10, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 264
        /*0aa0*/              @!P1 LDG.E R5, desc[UR10][R14.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 265
        /*0ab0*/                   IMAD.WIDE R16, R4, 0x4, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 269
        /*0ac0*/                   LDC.64 R6, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 265
        /*0ad0*/              @!P1 LDG.E R18, desc[UR10][R16.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 274
        /*0ae0*/                   LDC.64 R8, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 293
        /*0af0*/                   IADD3 R20, PT, PT, R0.reuse, 0x8, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 247
        /*0b00*/                   ISETP.GE.AND P2, PT, R0, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 297
        /*0b10*/                   IMAD.WIDE R12, R4.reuse, 0x4, R12 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 270
        /*0b20*/                   SEL R17, R4, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 296
        /*0b30*/                   IMAD.MOV.U32 R14, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 266
        /*0b40*/                   IADD3 R2, PT, PT, R18, R0, -R5 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 267
        /*0b50*/                   SEL R2, R2, 0xffffffff, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 292
        /*0b60*/                   ISETP.GT.AND P0, PT, R2, -0x1, PT ;
        /*0b70*/                   ISETP.GE.AND P0, PT, R20, R5, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 281
        /*0b80*/                   IADD3 R5, PT, PT, R2, 0x1, RZ ;
        /*0b90*/                   ISETP.LT.AND P0, PT, R0.reuse, R3, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 274
        /*0ba0*/                   IMNMX R18, R5, R18, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 269
        /*0bb0*/                   IMAD.WIDE R4, R0.reuse, 0x4, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 273
        /*0bc0*/                   SHF.R.S32.HI R3, RZ, 0x1f, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 274
        /*0bd0*/                   IMNMX R19, RZ, R18, !PT ;
        /*0be0*/                   IMAD.WIDE R6, R0.reuse, 0x8, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 268
        /*0bf0*/              @!P2 STG.E desc[UR10][R4.64], R17 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 285
        /*0c00*/                   IMAD.WIDE R8, R0, 0x4, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 273
        /*0c10*/              @!P2 STG.E.64 desc[UR10][R6.64], R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 285
        /*0c20*/              @!P2 STG.E desc[UR10][R8.64], R19 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 296
        /*0c30*/               @P0 LDG.E R14, desc[UR10][R12.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 304
        /*0c40*/                   SHF.R.S32.HI R11, RZ, 0x1f, R2 ;
        /*0c50*/                   LEA.HI R15, R11, R2, RZ, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 331
        /*0c60*/                   LDC.64 R10, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 304
        /*0c70*/                   LOP3.LUT R15, R15, 0xfffffff8, RZ, 0xc0, !PT ;
        /*0c80*/                   IMAD.IADD R15, R2, 0x1, -R15 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 303
        /*0c90*/                   IMAD R15, R14.reuse, 0x8, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 302
        /*0ca0*/                   ISETP.GT.AND P1, PT, R14, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 330
        /*0cb0*/                   SHF.R.S32.HI R4, RZ, 0x1f, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 332
        /*0cc0*/                   SEL R5, R15, 0xffffffff, P1 ;
        /*0cd0*/                   SEL R2, R4, 0xffffffff, P1 ;
        /*0ce0*/                   SEL R4, R5, 0xffffffff, P0 ;
        /*0cf0*/                   SEL R5, R2, 0xffffffff, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 331
        /*0d00*/                   IMAD.WIDE R2, R0, 0x8, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 330
        /*0d10*/              @!P2 STG.E.64 desc[UR10][R2.64], R4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 394
        /*0d20*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 210
        /*0d30*/                   EXIT ;
.L_x_19:
        /*0d40*/                   BRA `(.L_x_19);
        /*0d50*/                   NOP;
        /*0d60*/                   NOP;
        /*0d70*/                   NOP;
        /*0d80*/                   NOP;
        /*0d90*/                   NOP;
        /*0da0*/                   NOP;
        /*0db0*/                   NOP;
        /*0dc0*/                   NOP;
        /*0dd0*/                   NOP;
        /*0de0*/                   NOP;
        /*0df0*/                   NOP;
.L_x_20:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
