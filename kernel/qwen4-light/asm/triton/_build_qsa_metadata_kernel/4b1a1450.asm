// Rebuilt Triton capture for SM110a
// Source py/vllm/models/qwen4_exp/common/qsa_indexer.py
// PTX ptx/triton/_build_qsa_metadata_kernel/4b1a1450.ptx
// PTX SHA-256 93382bbc777bb327d0e3af190b66e63ae8731497d0a4e9baf4650c292c5b14f1
// Resources are 32 registers/thread, 0 stack bytes/thread and 1024 static shared bytes/CTA.
// Triton reserves 16 dynamic shared bytes/CTA at launch.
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
        .size           _build_qsa_metadata_kernel,(.L_x_28 - _build_qsa_metadata_kernel)
        .other          _build_qsa_metadata_kernel,@"STO_CUDA_ENTRY STV_DEFAULT"
_build_qsa_metadata_kernel:
.text._build_qsa_metadata_kernel:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 210
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	// Read the live terminal token offset from the device so captured graphs can replay a smaller batch.
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 243
        /*0010*/                   LDCU UR7, c[0x0][0x3c8] ;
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
        /*00b0*/                   LDCU UR4, c[0x0][0x3d4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 244
        /*00c0*/                   IMAD.U32 R3, RZ, RZ, UR5 ;
        /*00d0*/                   LDG.E R12, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*00e0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 245
        /*00f0*/                   S2R R10, SR_CTAID.X ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0100*/                   UISETP.GE.AND UP0, UPT, UR4, 0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 246
        /*0110*/                   LOP3.LUT R11, R0, 0x7f, RZ, 0xc0, !PT ;
        /*0120*/                   IMAD R13, R10, 0x80, R11 ;
        /*0130*/                   BRA.U !UP0, `(.L_x_0) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0140*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
        /*0150*/                   IADD3 R4, PT, PT, R12.reuse, -0x1, RZ ;
        /*0160*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
        /*0170*/                   IADD3 R2, PT, PT, R12, 0x1, RZ ;
        /*0180*/                   UISETP.GT.U32.AND UP1, UPT, UR4, -0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 245
        /*0190*/                   IMNMX R3, R13, R4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*01a0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*01b0*/                   BRA.U UP1, `(.L_x_1) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*01c0*/                   UMOV UR5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*01d0*/                   IMAD.MOV.U32 R6, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*01e0*/                   USHF.L.U32 UR5, UR5, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*01f0*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0200*/                   IADD3 R8, PT, PT, R9, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0210*/                   ISETP.GE.AND P1, PT, R8.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0220*/                   LEA R4, P0, R8, UR8, 0x2 ;
        /*0230*/                   LEA.HI.X.SX32 R5, R8, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0240*/               @P1 BRA `(.L_x_2) ;
        /*0250*/                   LDG.E R6, desc[UR10][R4.64] ;
.L_x_2:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*0260*/                   ISETP.GT.AND P0, PT, R6, R3, PT ;
        /*0270*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0280*/              @!P1 SEL R9, R8, R9, !P0 ;
.L_x_1:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0290*/                   UIADD3 UR5, UPT, UPT, UR4, 0x1, URZ ;
        /*02a0*/                   UISETP.GT.AND UP1, UPT, UR5, 0x3, UPT ;
        /*02b0*/                   BRA.U !UP1, `(.L_x_3) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*02c0*/                   LDCU UR7, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*02d0*/                   LDCU.64 UR8, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*02e0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*02f0*/                   UMOV UR6, 0x1 ;
.L_x_12:
        /*0300*/                   USHF.L.U32 UR5, UR6, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0310*/                   BSSY.RECONVERGENT B0, `(.L_x_4) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0320*/                   IMAD.MOV.U32 R6, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0330*/                   IADD3 R8, PT, PT, R9, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0340*/                   ISETP.GE.AND P1, PT, R8.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0350*/                   LEA R4, P0, R8, UR8, 0x2 ;
        /*0360*/                   LEA.HI.X.SX32 R5, R8, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0370*/               @P1 BRA `(.L_x_5) ;
        /*0380*/                   LDG.E R6, desc[UR10][R4.64] ;
.L_x_5:
        /*0390*/                   NOP ;
        /*03a0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_4:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*03b0*/                   ISETP.GT.AND P0, PT, R6, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*03c0*/                   UIADD3 UR5, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*03d0*/                   BSSY.RECONVERGENT B0, `(.L_x_6) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*03e0*/              @!P1 SEL R9, R8, R9, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*03f0*/                   USHF.L.U32 UR5, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0400*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0410*/                   IMAD.MOV.U32 R6, RZ, RZ, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0420*/                   IADD3 R7, PT, PT, R6, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0430*/                   ISETP.GE.AND P1, PT, R7.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0440*/                   LEA R4, P0, R7, UR8, 0x2 ;
        /*0450*/                   LEA.HI.X.SX32 R5, R7, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0460*/               @P1 BRA `(.L_x_7) ;
        /*0470*/                   LDG.E R8, desc[UR10][R4.64] ;
.L_x_7:
        /*0480*/                   NOP ;
        /*0490*/                   BSYNC.RECONVERGENT B0 ;
.L_x_6:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*04a0*/                   UIADD3 UR5, UPT, UPT, UR4, -0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*04b0*/                   ISETP.GT.AND P0, PT, R8, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*04c0*/                   BSSY.RECONVERGENT B0, `(.L_x_8) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*04d0*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*04e0*/                   USHF.L.U32 UR5, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*04f0*/              @!P1 SEL R6, R7, R6, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0500*/                   IADD3 R7, PT, PT, R6, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0510*/                   ISETP.GE.AND P1, PT, R7.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0520*/                   LEA R4, P0, R7, UR8, 0x2 ;
        /*0530*/                   LEA.HI.X.SX32 R5, R7, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0540*/               @P1 BRA `(.L_x_9) ;
        /*0550*/                   LDG.E R8, desc[UR10][R4.64] ;
.L_x_9:
        /*0560*/                   NOP ;
        /*0570*/                   BSYNC.RECONVERGENT B0 ;
.L_x_8:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0580*/                   UIADD3 UR5, UPT, UPT, UR4, -0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*0590*/                   ISETP.GT.AND P0, PT, R8, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*05a0*/                   BSSY.RECONVERGENT B0, `(.L_x_10) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*05b0*/                   IMAD.MOV.U32 R8, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*05c0*/                   USHF.L.U32 UR5, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*05d0*/              @!P1 SEL R6, R7, R6, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*05e0*/                   IADD3 R7, PT, PT, R6, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*05f0*/                   ISETP.GE.AND P1, PT, R7.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0600*/                   LEA R4, P0, R7, UR8, 0x2 ;
        /*0610*/                   LEA.HI.X.SX32 R5, R7, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0620*/               @P1 BRA `(.L_x_11) ;
        /*0630*/                   LDG.E R8, desc[UR10][R4.64] ;
.L_x_11:
        /*0640*/                   NOP ;
        /*0650*/                   BSYNC.RECONVERGENT B0 ;
.L_x_10:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0660*/                   UIADD3 UR4, UPT, UPT, UR4, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*0670*/                   ISETP.GT.AND P0, PT, R8, R3, PT ;
        /*0680*/                   UISETP.GT.AND UP1, UPT, UR4, 0x2, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0690*/              @!P1 SEL R6, R7, R6, !P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*06a0*/                   IMAD.MOV.U32 R9, RZ, RZ, R6 ;
        /*06b0*/                   BRA.U UP1, `(.L_x_12) ;
.L_x_3:
        /*06c0*/                   UIADD3 UR5, UPT, UPT, UR4, 0x1, URZ ;
        /*06d0*/                   UISETP.GT.AND UP1, UPT, UR5, 0x1, UPT ;
        /*06e0*/                   BRA.U !UP1, `(.L_x_13) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*06f0*/                   UMOV UR5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0700*/                   IMAD.MOV.U32 R6, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0710*/                   USHF.L.U32 UR6, UR5, UR4, URZ ;
        /*0720*/                   IADD3 R8, PT, PT, R9, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0730*/                   ISETP.GE.AND P1, PT, R8.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0740*/                   LEA R4, P0, R8, UR8, 0x2 ;
        /*0750*/                   LEA.HI.X.SX32 R5, R8, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0760*/              @!P1 LDG.E R6, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0770*/                   UIADD3 UR6, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0780*/                   BSSY.RECONVERGENT B0, `(.L_x_14) ;
        /*0790*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*07a0*/                   USHF.L.U32 UR4, UR5, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*07b0*/                   IMAD.MOV.U32 R4, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*07c0*/                   ISETP.GT.AND P0, PT, R6, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*07d0*/                   SEL R6, R8, R9, !P0 ;
        /*07e0*/                   SEL R9, R6, R9, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*07f0*/                   IADD3 R8, PT, PT, R9, UR4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0800*/                   ISETP.GE.AND P1, PT, R8.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0810*/                   LEA R6, P0, R8, UR8, 0x2 ;
        /*0820*/                   LEA.HI.X.SX32 R7, R8, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0830*/               @P1 BRA `(.L_x_15) ;
        /*0840*/                   LDG.E R4, desc[UR10][R6.64] ;
.L_x_15:
        /*0850*/                   NOP ;
        /*0860*/                   BSYNC.RECONVERGENT B0 ;
.L_x_14:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*0870*/                   ISETP.GT.AND P0, PT, R4, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0880*/                   UIADD3 UR4, UPT, UPT, UR6, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*0890*/              @!P1 SEL R9, R8, R9, !P0 ;
.L_x_13:
        /*08a0*/                   UISETP.NE.U32.OR UP0, UPT, UR4, -0x1, UP0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*08b0*/                   LDCU UR6, c[0x0][0x3c8] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*08c0*/                   LDCU.64 UR8, c[0x0][0x380] ;
        /*08d0*/                   BRA.U !UP0, `(.L_x_0) ;
.L_x_18:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*08e0*/                   UMOV UR5, 0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*08f0*/                   UMOV UR7, UR6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0900*/                   USHF.L.U32 UR5, UR5, UR4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0910*/                   BSSY.RECONVERGENT B0, `(.L_x_16) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*0920*/                   UIADD3 UR4, UPT, UPT, UR4, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0930*/                   IMAD.MOV.U32 R6, RZ, RZ, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 254
        /*0940*/                   IADD3 R8, PT, PT, R9, UR5, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 255
        /*0950*/                   ISETP.GE.AND P1, PT, R8.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 257
        /*0960*/                   LEA R4, P0, R8, UR8, 0x2 ;
        /*0970*/                   LEA.HI.X.SX32 R5, R8, UR9, 0x2, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 256
        /*0980*/               @P1 BRA `(.L_x_17) ;
        /*0990*/                   LDG.E R6, desc[UR10][R4.64] ;
.L_x_17:
        /*09a0*/                   NOP ;
        /*09b0*/                   BSYNC.RECONVERGENT B0 ;
.L_x_16:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 253
        /*09c0*/                   UISETP.NE.U32.AND UP0, UPT, UR4, -0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 261
        /*09d0*/                   ISETP.GT.AND P0, PT, R6, R3, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 262
        /*09e0*/              @!P1 SEL R9, R8, R9, !P0 ;
        /*09f0*/                   BRA.U UP0, `(.L_x_18) ;
.L_x_0:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 263
        /*0a00*/                   LDC.64 R2, c[0x0][0x380] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 248
        /*0a10*/                   ISETP.GE.AND P1, PT, R13, R12, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 264
        /*0a20*/                   IMAD.MOV.U32 R8, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 247
        /*0a30*/                   LDCU UR4, c[0x0][0x3cc] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 265
        /*0a40*/                   IMAD.MOV.U32 R24, RZ, RZ, RZ ;
        /*0a50*/                   LDC.64 R4, c[0x0][0x388] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 316
        /*0a60*/                   LDC.64 R14, c[0x0][0x398] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 269
        /*0a70*/                   LDC.64 R18, c[0x0][0x3a0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 263
        /*0a80*/                   IMAD.WIDE R6, R9.reuse, 0x4, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 336
        /*0a90*/                   LDCU UR9, c[0x0][0x3d0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 264
        /*0aa0*/              @!P1 LDG.E R8, desc[UR10][R6.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 265
        /*0ab0*/                   IMAD.WIDE R22, R9.reuse, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 274
        /*0ac0*/                   LDC.64 R20, c[0x0][0x3a8] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 265
        /*0ad0*/              @!P1 LDG.E R24, desc[UR10][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 316
        /*0ae0*/                   IMAD R7, R9, 0xf10, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 285
        /*0af0*/                   LDC.64 R16, c[0x0][0x3b0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 316
        /*0b00*/                   IADD3 R22, P3, PT, R7, R14, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 317
        /*0b10*/                   IMAD R26, R9, 0x3c4, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 247
        /*0b20*/                   ISETP.GE.AND P2, PT, R13, UR4, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 316
        /*0b30*/                   LEA.HI.X.SX32 R26, R26, R15, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 269
        /*0b40*/                   IMAD.WIDE R18, R13, 0x4, R18 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 274
        /*0b50*/                   IMAD.WIDE R20, R13, 0x8, R20 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 266
        /*0b60*/                   IADD3 R8, PT, PT, R24, R13, -R8 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 267
        /*0b70*/                   SEL R8, R8, 0xffffffff, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 281
        /*0b80*/                   IADD3 R27, PT, PT, R8, 0x1, RZ ;
        /*0b90*/                   SHF.R.S32.HI R6, RZ, 0x1f, R27 ;
        /*0ba0*/                   LEA.HI R23, R6, R27, RZ, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0bb0*/                   LDC.64 R6, c[0x0][0x390] ;
        /*0bc0*/                   IMNMX R14, RZ, R8, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 281
        /*0bd0*/                   SHF.R.S32.HI R25, RZ, 0x1f, R24 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 312
        /*0be0*/                   LOP3.LUT P0, RZ, R27, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 270
        /*0bf0*/                   SEL R27, R9, RZ, !P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 308
        /*0c00*/                   IMAD.HI.U32 R9, R14, 0x78787879, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 281
        /*0c10*/                   LEA.HI R25, R25, R24, RZ, 0x2 ;
        /*0c20*/                   ISETP.LT.U32.AND P0, PT, R8, 0x100100, !P0 ;
        /*0c30*/                   SHF.R.S32.HI R24, RZ, 0x2, R25 ;
        /*0c40*/                   SHF.R.S32.HI R23, RZ, 0x2, R23 ;
        /*0c50*/                   ISETP.LT.AND P0, PT, R13, R12, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 308
        /*0c60*/                   SHF.R.U32.HI R15, RZ, 0x9, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0c70*/                   IMNMX R23, R23, R24, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 316
        /*0c80*/                   LEA R22, P3, R15, R22, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 285
        /*0c90*/                   IMAD.WIDE R24, R13, 0x4, R16 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 273
        /*0ca0*/                   SHF.R.S32.HI R9, RZ, 0x1f, R8 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0cb0*/                   IMNMX R29, RZ, R23, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 315
        /*0cc0*/                   IMAD.MOV.U32 R12, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 316
        /*0cd0*/                   LEA.HI.X R23, R15, R26, RZ, 0x2, P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 268
        /*0ce0*/              @!P2 STG.E desc[UR10][R18.64], R27 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0cf0*/                   IMAD.MOV.U32 R16, RZ, RZ, -0x1 ;
        /*0d00*/                   IMAD.MOV.U32 R17, RZ, RZ, -0x1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 273
        /*0d10*/              @!P2 STG.E.64 desc[UR10][R20.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 285
        /*0d20*/              @!P2 STG.E desc[UR10][R24.64], R29 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0d30*/                   IMAD.WIDE R18, R13, 0x8, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 315
        /*0d40*/               @P0 LDG.E R12, desc[UR10][R22.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0d50*/              @!P1 LDG.E.64 R16, desc[UR10][R18.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 307
        /*0d60*/                   SHF.R.U32.HI R15, RZ, 0x2, R14 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 327
        /*0d70*/                   IMAD.HI.U32 R6, R15, 0x1e1e1e1f, RZ ;
        /*0d80*/                   SHF.R.U32.HI R14, RZ, 0x5, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 331
        /*0d90*/                   LDC.64 R6, c[0x0][0x3b8] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 327
        /*0da0*/                   IMAD R9, R14, -0x110, R15 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 331
        /*0db0*/                   IMAD.WIDE R6, R13, 0x8, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 326
        /*0dc0*/                   IMAD R9, R12, 0x110, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0dd0*/                   ISETP.GT.U32.AND P1, PT, R16, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 330
        /*0de0*/                   SHF.R.S32.HI R8, RZ, 0x1f, R9 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 324
        /*0df0*/                   ISETP.GT.AND.EX P1, PT, R17, -0x1, PT, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 332
        /*0e00*/                   SEL R9, R9, 0xffffffff, P0 ;
        /*0e10*/                   SEL R14, R8, 0xffffffff, P0 ;
        /*0e20*/                   SEL R8, R9, 0xffffffff, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 322
        /*0e30*/                   ISETP.GT.AND P0, PT, R12, -0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 332
        /*0e40*/                   SEL R9, R14, 0xffffffff, P1 ;
        /*0e50*/                   SEL R8, R8, 0xffffffff, P0 ;
        /*0e60*/                   SEL R9, R9, 0xffffffff, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 335
        /*0e70*/                   IMAD.SHL.U32 R12, R10, 0x100, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 330
        /*0e80*/              @!P2 STG.E.64 desc[UR10][R6.64], R8 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 336
        /*0e90*/                   ISETP.GE.AND P0, PT, R12, UR9, PT ;
	// Optional work-item path. Every work CTA repeats the request-count prefix scan.
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 337
        /*0ea0*/               @P0 BRA `(.L_x_19) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 340
        /*0eb0*/                   LOP3.LUT R7, R0, 0x3, RZ, 0xc0, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 342
        /*0ec0*/                   IMAD.MOV.U32 R0, RZ, RZ, RZ ;
	// Search the prefix array for each output work item. Cross-warp dynamic gather can lower to shared memory and CTA barriers.
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*0ed0*/                   LDCU UR6, c[0x0][0x3d8] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 345
        /*0ee0*/                   IMAD.MOV.U32 R9, RZ, RZ, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 341
        /*0ef0*/                   ISETP.GE.AND P1, PT, R7.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 343
        /*0f00*/                   IMAD.WIDE.U32 R2, R7, 0x4, R2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 348
        /*0f10*/                   IMAD.MOV.U32 R6, RZ, RZ, RZ ;
        /*0f20*/                   IMAD.WIDE.U32 R4, R7, 0x4, R4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 342
        /*0f30*/              @!P1 LDG.E R0, desc[UR10][R2.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 345
        /*0f40*/              @!P1 LDG.E R9, desc[UR10][R2.64+0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 348
        /*0f50*/              @!P1 LDG.E R6, desc[UR10][R4.64] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*0f60*/                   S2UR UR5, SR_CgaCtaId ;
        /*0f70*/                   UISETP.GT.AND UP0, UPT, UR6, URZ, UPT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 343
        /*0f80*/                   ISETP.GT.U32.AND P2, PT, R7, 0x1, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*0f90*/                   UMOV UR4, 0x400 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 358
        /*0fa0*/                   PRMT R10, R11, 0x6540, R10 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*0fb0*/                   ULEA UR4, UR5, UR4, 0x18 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 349
        /*0fc0*/                   IMAD.IADD R9, R9, 0x1, -R0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 350
        /*0fd0*/                   IMAD.IADD R0, R6, 0x1, -R9 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 351
        /*0fe0*/                   SHF.R.S32.HI R15, RZ, 0x1f, R6 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 354
        /*0ff0*/                   ISETP.GT.AND P0, PT, R9, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 351
        /*1000*/                   SHF.R.S32.HI R13, RZ, 0x1f, R0 ;
        /*1010*/                   LEA.HI R6, R15, R6, RZ, 0x2 ;
        /*1020*/                   LEA.HI R13, R13, R0, RZ, 0x2 ;
        /*1030*/                   SHF.R.S32.HI R13, RZ, 0x2, R13 ;
        /*1040*/                   LEA.HI.SX32 R6, R6, -R13, 0x1e ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1050*/                   IMNMX R6, R6, 0x1, !PT ;
	// Prefix sum of work contributed by each request, with dummy requests masked.
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 355
        /*1060*/                   SEL R6, R6, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 343
        /*1070*/                   ISETP.NE.U32.AND P0, PT, R7, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 355
        /*1080*/                   SEL R6, R6, RZ, !P1 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*1090*/                   SHFL.BFLY PT, R3, R6, 0x2, 0x1f ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 343
        /*10a0*/                   SHFL.UP PT, R0, R6, 0x1, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*10b0*/                   IMAD.IADD R4, R6, 0x1, R3 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 343
        /*10c0*/                   SEL R3, R0, RZ, P0 ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 293
        /*10d0*/                   SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 358
        /*10e0*/                   LOP3.LUT R0, R10, 0x80, RZ, 0xfc, !PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 343
        /*10f0*/                   IMAD.IADD R3, R6, 0x1, R3 ;
        /*1100*/                   SHFL.UP PT, R2, R3, 0x2, RZ ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 263
        /*1110*/                   IMAD.IADD R5, R4, 0x1, R5 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1120*/                   IMNMX R5, R5, UR9, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 343
        /*1130*/                   SEL R2, R2, RZ, P2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 360
        /*1140*/                   ISETP.GT.AND P0, PT, R5.reuse, R10, PT ;
        /*1150*/                   ISETP.GT.AND P1, PT, R5, R0, PT ;
	//## File "/usr/local/lib/python3.14/dist-packages/triton/language/standard.py", line 343
        /*1160*/                   IMAD.IADD R2, R3, 0x1, R2 ;
        /*1170*/                   BRA.U !UP0, `(.L_x_20) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1180*/                   UIADD3 UR5, UPT, UPT, UR6, -0x1, URZ ;
        /*1190*/                   LEA R3, R7, UR4, 0x2 ;
        /*11a0*/                   CS2R R4, SRZ ;
        /*11b0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x80, 0x8 ;
        /*11c0*/                   UISETP.GT.U32.AND UP1, UPT, UR5, -0x1, UPT ;
        /*11d0*/                   BRA.U UP1, `(.L_x_21) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*11e0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*11f0*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1200*/                   UMOV UR6, 0x1 ;
        /*1210*/                   USHF.L.U32 UR6, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1220*/                   UIADD3 UR5, UPT, UPT, UR5, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*1230*/                   IADD3 R6, PT, PT, R5, UR6, RZ ;
        /*1240*/                   IADD3 R9, PT, PT, R4, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1250*/                   LEA R8, R6.reuse, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1260*/                   ISETP.GE.AND P2, PT, R6, UR7, PT ;
        /*1270*/                   ISETP.GE.AND P3, PT, R9, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1280*/                   STS [R3], R2 ;
        /*1290*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*12a0*/                   LDS R11, [R8+-0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*12b0*/                   ISETP.GT.AND P4, PT, R11, R10, PT ;
        /*12c0*/                   ISETP.GT.AND P5, PT, R11, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*12d0*/                   SEL R6, R6, R5.reuse, !P4 ;
        /*12e0*/                   SEL R9, R9, R4.reuse, !P5 ;
        /*12f0*/               @P0 SEL R5, R6, R5, !P2 ;
        /*1300*/               @P1 SEL R4, R9, R4, !P3 ;
.L_x_21:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1310*/                   UIADD3 UR6, UPT, UPT, UR5, 0x1, URZ ;
        /*1320*/                   UISETP.GT.AND UP1, UPT, UR6, 0x3, UPT ;
        /*1330*/                   BRA.U !UP1, `(.L_x_22) ;
        /*1340*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
.L_x_23:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1350*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1360*/                   UMOV UR8, 0x1 ;
        /*1370*/                   USHF.L.U32 UR6, UR8, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*1380*/                   IADD3 R6, PT, PT, R5, UR6, RZ ;
        /*1390*/                   IADD3 R9, PT, PT, R4, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*13a0*/                   UIADD3 UR6, UPT, UPT, UR5, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*13b0*/                   LEA R8, R6.reuse, UR4, 0x2 ;
        /*13c0*/                   LEA R12, R9, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*13d0*/                   USHF.L.U32 UR6, UR8, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*13e0*/                   ISETP.GE.AND P2, PT, R6, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*13f0*/                   STS [R3], R2 ;
        /*1400*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1410*/                   LDS R11, [R8+-0x4] ;
        /*1420*/                   LDS R13, [R12+-0x4] ;
        /*1430*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1440*/                   STS [R3], R2 ;
        /*1450*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*1460*/                   ISETP.GT.AND P3, PT, R11, R10, PT ;
        /*1470*/                   ISETP.GT.AND P4, PT, R13, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*1480*/                   SEL R6, R6, R5.reuse, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1490*/                   ISETP.GE.AND P3, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*14a0*/                   SEL R9, R9, R4.reuse, !P4 ;
        /*14b0*/               @P0 SEL R5, R6, R5, !P2 ;
        /*14c0*/               @P1 SEL R4, R9, R4, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*14d0*/                   IADD3 R6, PT, PT, R5, UR6, RZ ;
        /*14e0*/                   IADD3 R9, PT, PT, R4, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*14f0*/                   UIADD3 UR6, UPT, UPT, UR5, -0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1500*/                   LEA R8, R6.reuse, UR4, 0x2 ;
        /*1510*/                   LEA R12, R9, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1520*/                   USHF.L.U32 UR6, UR8, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1530*/                   ISETP.GE.AND P2, PT, R6, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1540*/                   LDS R11, [R8+-0x4] ;
        /*1550*/                   LDS R13, [R12+-0x4] ;
        /*1560*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1570*/                   STS [R3], R2 ;
        /*1580*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*1590*/                   ISETP.GT.AND P3, PT, R11, R10, PT ;
        /*15a0*/                   ISETP.GT.AND P4, PT, R13, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*15b0*/                   SEL R6, R6, R5.reuse, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*15c0*/                   ISETP.GE.AND P3, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*15d0*/                   SEL R9, R9, R4.reuse, !P4 ;
        /*15e0*/               @P0 SEL R5, R6, R5, !P2 ;
        /*15f0*/               @P1 SEL R4, R9, R4, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*1600*/                   IADD3 R6, PT, PT, R5, UR6, RZ ;
        /*1610*/                   IADD3 R9, PT, PT, R4, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1620*/                   UIADD3 UR6, UPT, UPT, UR5, -0x3, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1630*/                   LEA R8, R6.reuse, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1640*/                   UIADD3 UR5, UPT, UPT, UR5, -0x4, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1650*/                   LEA R12, R9, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1660*/                   USHF.L.U32 UR6, UR8, UR6, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1670*/                   ISETP.GE.AND P2, PT, R6, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1680*/                   LDS R11, [R8+-0x4] ;
        /*1690*/                   UISETP.GT.AND UP1, UPT, UR5, 0x2, UPT ;
        /*16a0*/                   LDS R13, [R12+-0x4] ;
        /*16b0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*16c0*/                   STS [R3], R2 ;
        /*16d0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*16e0*/                   ISETP.GT.AND P3, PT, R11, R10, PT ;
        /*16f0*/                   ISETP.GT.AND P4, PT, R13, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*1700*/                   SEL R6, R6, R5.reuse, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1710*/                   ISETP.GE.AND P3, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*1720*/                   SEL R9, R9, R4.reuse, !P4 ;
        /*1730*/               @P0 SEL R5, R6, R5, !P2 ;
        /*1740*/               @P1 SEL R4, R9, R4, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*1750*/                   IADD3 R6, PT, PT, R5, UR6, RZ ;
        /*1760*/                   IADD3 R9, PT, PT, R4, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1770*/                   LEA R8, R6.reuse, UR4, 0x2 ;
        /*1780*/                   LEA R12, R9, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1790*/                   ISETP.GE.AND P2, PT, R6, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*17a0*/                   LDS R11, [R8+-0x4] ;
        /*17b0*/                   LDS R13, [R12+-0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*17c0*/                   ISETP.GT.AND P3, PT, R11, R10, PT ;
        /*17d0*/                   ISETP.GT.AND P4, PT, R13, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*17e0*/                   SEL R6, R6, R5.reuse, !P3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*17f0*/                   ISETP.GE.AND P3, PT, R9.reuse, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*1800*/                   SEL R9, R9, R4.reuse, !P4 ;
        /*1810*/               @P0 SEL R5, R6, R5, !P2 ;
        /*1820*/               @P1 SEL R4, R9, R4, !P3 ;
        /*1830*/                   BRA.U UP1, `(.L_x_23) ;
.L_x_22:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1840*/                   UIADD3 UR6, UPT, UPT, UR5, 0x1, URZ ;
        /*1850*/                   UISETP.GT.AND UP1, UPT, UR6, 0x1, UPT ;
        /*1860*/                   BRA.U !UP1, `(.L_x_24) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1870*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1880*/                   UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0x40, 0x4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1890*/                   UMOV UR6, 0x1 ;
        /*18a0*/                   USHF.L.U32 UR8, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*18b0*/                   IADD3 R8, PT, PT, R5, UR8, RZ ;
        /*18c0*/                   IADD3 R13, PT, PT, R4, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*18d0*/                   UIADD3 UR8, UPT, UPT, UR5, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*18e0*/                   LEA R12, R8.reuse, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*18f0*/                   UIADD3 UR5, UPT, UPT, UR5, -0x2, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1900*/                   LEA R6, R13.reuse, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1910*/                   USHF.L.U32 UR6, UR6, UR8, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1920*/                   ISETP.GE.AND P4, PT, R8, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1930*/                   STS [R3], R2 ;
        /*1940*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1950*/                   ISETP.GE.AND P5, PT, R13, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1960*/                   LDS R9, [R12+-0x4] ;
        /*1970*/                   LDS R11, [R6+-0x4] ;
        /*1980*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1990*/                   STS [R3], R2 ;
        /*19a0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*19b0*/                   ISETP.GT.AND P2, PT, R9, R10, PT ;
        /*19c0*/                   ISETP.GT.AND P3, PT, R11, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*19d0*/                   SEL R8, R8, R5.reuse, !P2 ;
        /*19e0*/                   SEL R9, R13, R4.reuse, !P3 ;
        /*19f0*/               @P0 SEL R5, R8, R5, !P4 ;
        /*1a00*/               @P1 SEL R4, R9, R4, !P5 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*1a10*/                   IADD3 R6, PT, PT, R5, UR6, RZ ;
        /*1a20*/                   IADD3 R9, PT, PT, R4, UR6, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1a30*/                   LEA R8, R6.reuse, UR4, 0x2 ;
        /*1a40*/                   LEA R12, R9.reuse, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1a50*/                   ISETP.GE.AND P2, PT, R6, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1a60*/                   LDS R11, [R8+-0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1a70*/                   ISETP.GE.AND P3, PT, R9, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1a80*/                   LDS R13, [R12+-0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*1a90*/                   ISETP.GT.AND P4, PT, R11, R10, PT ;
        /*1aa0*/                   ISETP.GT.AND P5, PT, R13, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*1ab0*/                   SEL R6, R6, R5.reuse, !P4 ;
        /*1ac0*/                   SEL R9, R9, R4.reuse, !P5 ;
        /*1ad0*/               @P0 SEL R5, R6, R5, !P2 ;
        /*1ae0*/               @P1 SEL R4, R9, R4, !P3 ;
.L_x_24:
        /*1af0*/                   UISETP.NE.U32.OR UP0, UPT, UR5, -0x1, UP0 ;
        /*1b00*/                   BRA.U !UP0, `(.L_x_25) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1b10*/                   UMOV UR6, 0x1 ;
.L_x_26:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1b20*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 365
        /*1b30*/                   USHF.L.U32 UR8, UR6, UR5, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1b40*/                   UIADD3 UR5, UPT, UPT, UR5, -0x1, URZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*1b50*/                   IADD3 R13, PT, PT, R4, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1b60*/                   UISETP.NE.U32.AND UP0, UPT, UR5, -0x1, UPT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 366
        /*1b70*/                   IADD3 R6, PT, PT, R5, UR8, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1b80*/                   LEA R11, R13.reuse, UR4, 0x2 ;
        /*1b90*/                   LEA R8, R6.reuse, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 367
        /*1ba0*/                   ISETP.GE.AND P4, PT, R6, UR7, PT ;
        /*1bb0*/                   ISETP.GE.AND P5, PT, R13, UR7, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 368
        /*1bc0*/                   STS [R3], R2 ;
        /*1bd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1be0*/                   LDS R9, [R8+-0x4] ;
        /*1bf0*/                   LDS R11, [R11+-0x4] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 369
        /*1c00*/                   ISETP.GT.AND P2, PT, R9, R10, PT ;
        /*1c10*/                   ISETP.GT.AND P3, PT, R11, R0, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 370
        /*1c20*/                   SEL R6, R6, R5.reuse, !P2 ;
        /*1c30*/                   SEL R9, R13, R4.reuse, !P3 ;
        /*1c40*/               @P0 SEL R5, R6, R5, !P4 ;
        /*1c50*/               @P1 SEL R4, R9, R4, !P5 ;
        /*1c60*/                   BRA.U UP0, `(.L_x_26) ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 364
        /*1c70*/                   BRA `(.L_x_25) ;
.L_x_20:
        /*1c80*/                   CS2R R4, SRZ ;
.L_x_25:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 359
        /*1c90*/                   ISETP.GE.AND P2, PT, R0, UR9, PT ;
        /*1ca0*/                   ISETP.GE.AND P3, PT, R10, UR9, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 375
        /*1cb0*/                   PREEXIT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 377
        /*1cc0*/                   LEA R11, R7, UR4, 0x2 ;
        /*1cd0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1ce0*/                   IADD3 R3, PT, PT, R5.reuse, -0x1, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 381
        /*1cf0*/                   IMAD.SHL.U32 R8, R10, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 378
        /*1d00*/                   ISETP.NE.U32.AND P4, PT, R5, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 377
        /*1d10*/                   IMNMX R6, RZ, R3, !PT ;
        /*1d20*/                   IADD3 R3, PT, PT, R4, -0x1, RZ ;
        /*1d30*/                   LEA R6, R6, UR4, 0x2 ;
        /*1d40*/                   IMNMX R3, RZ, R3, !PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 378
        /*1d50*/                   ISETP.NE.U32.AND P5, PT, R4, RZ, PT ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 377
        /*1d60*/                   LEA R7, R3, UR4, 0x2 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 381
        /*1d70*/                   LDCU.64 UR4, c[0x0][0x3c0] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 382
        /*1d80*/                   SEL R5, R5, 0xffffffff, P0 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 377
        /*1d90*/                   STS [R11], R2 ;
        /*1da0*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*1db0*/                   LDS R6, [R6] ;
        /*1dc0*/                   LDS R7, [R7] ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 378
        /*1dd0*/                   SEL R3, R6, RZ, P4 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 381
        /*1de0*/                   IMAD.SHL.U32 R6, R0, 0x2, RZ ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 379
        /*1df0*/                   IMAD.IADD R9, R10.reuse, 0x1, -R3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 378
        /*1e00*/                   SEL R3, R7, RZ, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 381
        /*1e10*/                   LEA R10, P4, R10, UR4, 0x3 ;
        /*1e20*/                   LEA R2, P5, R0.reuse, UR4, 0x3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 379
        /*1e30*/                   IMAD.IADD R0, R0, 0x1, -R3 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 381
        /*1e40*/                   LEA.HI.X.SX32 R11, R8, UR5, 0x2, P4 ;
        /*1e50*/                   LEA.HI.X.SX32 R3, R6, UR5, 0x2, P5 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 382
        /*1e60*/                   SEL R7, R4, 0xffffffff, P1 ;
	// Write work owner and offset, or sentinel values for capacity padding.
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 380
        /*1e70*/              @!P3 STG.E desc[UR10][R10.64], R5 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 387
        /*1e80*/                   SEL R9, R9, 0xffffffff, P0 ;
        /*1e90*/                   SEL R13, R0, 0xffffffff, P1 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 380
        /*1ea0*/              @!P2 STG.E desc[UR10][R2.64], R7 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 385
        /*1eb0*/              @!P3 STG.E desc[UR10][R10.64+0x4], R9 ;
        /*1ec0*/               @P2 EXIT ;
        /*1ed0*/                   STG.E desc[UR10][R2.64+0x4], R13 ;
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 210
        /*1ee0*/                   EXIT ;
.L_x_19:
	//## File "py/vllm/models/qwen4_exp/common/qsa_indexer.py", line 394
        /*1ef0*/                   PREEXIT ;
        /*1f00*/                   EXIT ;
.L_x_27:
        /*1f10*/                   BRA `(.L_x_27);
        /*1f20*/                   NOP;
        /*1f30*/                   NOP;
        /*1f40*/                   NOP;
        /*1f50*/                   NOP;
        /*1f60*/                   NOP;
        /*1f70*/                   NOP;
        /*1f80*/                   NOP;
        /*1f90*/                   NOP;
        /*1fa0*/                   NOP;
        /*1fb0*/                   NOP;
        /*1fc0*/                   NOP;
        /*1fd0*/                   NOP;
        /*1fe0*/                   NOP;
        /*1ff0*/                   NOP;
.L_x_28:


//--------------------- SYMBOLS --------------------------

	.type		.nv.reservedSmem.offset0,@object
	.size		.nv.reservedSmem.offset0,0x4
	.type		.nv.reservedSmem.cap,@object
	.size		.nv.reservedSmem.cap,0x4
